"""Agent states, and the agent host with a fake runner."""

import asyncio
import gc
import subprocess
import sys

import pytest
from _basics import until
from opentelemetry.trace import StatusCode

import flowgentic.host
from flowgentic import _agents
from flowgentic.host import (
    Agent,
    AgentHost,
    AgentState,
    AgentStates,
    Collector,
    Finished,
    Interrupted,
    Stagger,
    Suspended,
    register_pending,
)

FAST = Stagger(batch=10, interval_s=0.0)


def test_states_count_and_time(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(_agents.time, "monotonic", lambda: now[0])
    states = AgentStates(["a", "b"])
    states.enter("a", AgentState.WORKING)
    now[0] += 2
    states.enter("b", AgentState.MODEL_REQUEST)
    now[0] += 3
    assert states.counts()[AgentState.WORKING] == 1
    seconds = states.agent_seconds()
    assert seconds[AgentState.WORKING] == 5
    assert seconds[AgentState.MODEL_REQUEST] == 3
    assert seconds[AgentState.PENDING] == 2
    assert states.by_category() == {"working": 5, "waiting": 0, "model_request": 3}


async def test_activities_nest_and_overlap():
    states = AgentStates(["a"])

    async def agent():
        _agents.set_current_agent("a", states)
        with _agents.activity(AgentState.TOOL_WAIT):
            assert states.state("a") == AgentState.TOOL_WAIT
            with _agents.activity(AgentState.TOOL_CALL):  # a second call, at once
                assert states.state("a") == AgentState.TOOL_CALL
            assert states.state("a") == AgentState.TOOL_WAIT
        assert states.state("a") == AgentState.WORKING

    await asyncio.create_task(agent())
    assert _agents.current_agent() is None  # set in the agent's task only


def test_activity_outside_a_host_does_nothing():
    with _agents.activity(AgentState.MODEL_REQUEST):
        assert _agents.current_agent() is None


class FakeRunner:
    """Each agent sleeps; agents named ``s*`` suspend once on a task, ``x*``
    raise, ``h*`` stop on a foreign interrupt."""

    def __init__(self, sleep: float = 0.01):
        self.sleep = sleep
        self.live = 0
        self.most = 0
        self.starts: list[float] = []

    async def start(self, agent):
        self.live += 1
        self.most = max(self.most, self.live)
        self.starts.append(asyncio.get_running_loop().time())
        try:
            await asyncio.sleep(self.sleep)
            if agent.id.startswith("x"):
                raise ValueError("bad agent")
            if agent.id.startswith("h"):
                return Interrupted(("ask a human",))
            if agent.id.startswith("s"):
                future = asyncio.get_running_loop().create_future()
                asyncio.get_running_loop().call_later(0.05, future.set_result, 7)
                register_pending(f"task-{agent.id}", future)
                return Suspended((("i1", f"task-{agent.id}"),))
            return Finished({"agent": agent.id})
        finally:
            self.live -= 1

    async def resume(self, agent, done):
        assert done == {"i1": {"flowgentic_done": f"task-{agent.id}"}}
        return Finished({"agent": agent.id, "resumed": True})


def done_future(value=None) -> asyncio.Future:
    future = asyncio.get_running_loop().create_future()
    future.set_result(value)
    return future


class WaitsOnPre:
    """Each agent suspends on the task registered for it as ``pre/<id>``."""

    async def start(self, agent):
        return Suspended((("i1", f"pre/{agent.id}"),))

    async def resume(self, agent, done):
        return Finished(done)


class NoProgress:
    """A runner that suspends again on the same ended task at every resume:
    a runner's bug, which would keep the event loop busy for good."""

    def __init__(self):
        self.resumes = 0

    async def start(self, agent):
        register_pending(f"stuck/{agent.id}", done_future(1))
        return Suspended((("i1", f"stuck/{agent.id}"),))

    async def resume(self, agent, done):
        self.resumes += 1
        if self.resumes > 5_000:  # bounds the test if the host does not stop it
            raise AssertionError("the host kept resuming")
        return Suspended((("i1", f"stuck/{agent.id}"),))


async def test_a_runner_that_suspends_again_on_ended_tasks_fails_its_agent():
    """Rather than resume it at once for ever, the host fails the agent after
    100 suspensions in a row on the same tasks, all already ended."""
    runner = NoProgress()
    report = await asyncio.wait_for(AgentHost(runner).run([Agent("a0", None)]), 10)
    (result,) = report.agents
    assert result.status == "failed"
    assert "already ended" in result.error and "stuck/a0" in result.error
    assert runner.resumes == 100


async def test_a_task_registered_before_the_run_is_found_after_it_ends():
    # Submitted up front, outside any agent, by code that keeps no reference
    # to the future: the task ends before its agent asks for it.
    for i in range(3):
        register_pending(f"pre/a{i}", done_future(i))
    gc.collect()
    host = AgentHost(WaitsOnPre(), stagger=FAST, collector=None)
    report = await host.run([Agent(f"a{i}", None) for i in range(3)])
    assert report.outcomes == {"done": 3}, report.agents[0].error
    # Each became its agent's, and was released when the agent ended.
    assert all(_agents.pending(f"pre/a{i}") is None for i in range(3))


async def test_a_registration_no_agent_takes_is_released_when_the_run_ends():
    future = done_future()
    register_pending("pre/unused", future)
    await AgentHost(FakeRunner(), stagger=FAST, collector=None).run([Agent("a1", None)])
    assert _agents.pending("pre/unused") is None


async def test_overlapping_runs_hold_registrations_until_the_last_ends():
    go = asyncio.Event()

    class Later(WaitsOnPre):
        async def start(self, agent):
            await go.wait()
            return await super().start(agent)

    later = AgentHost(Later(), stagger=FAST, collector=None)
    b = asyncio.create_task(later.run([Agent("b", None)]))
    await asyncio.sleep(0.01)
    register_pending("pre/b", done_future())
    # Another host's run ends while b's is in progress, before b asks.
    await AgentHost(FakeRunner(), stagger=FAST, collector=None).run([Agent("a1", None)])
    go.set()
    report = await b
    assert report.outcomes == {"done": 1}, report.agents[0].error


async def test_an_agents_registration_lasts_until_the_agent_ends():
    seen = {}

    class Registers(FakeRunner):
        async def start(self, agent):
            future = asyncio.get_running_loop().create_future()
            future.set_result(None)
            register_pending(f"task-{agent.id}", future)
            del future
            gc.collect()
            seen[agent.id] = _agents.pending(f"task-{agent.id}") is not None
            return Finished(None)

    # Registered earlier under the same key outside an agent, and still held:
    # the agent's own registration replaces it.
    earlier = asyncio.get_running_loop().create_future()
    register_pending("task-a", earlier)
    await AgentHost(Registers(), stagger=FAST, collector=None).run([Agent("a", None)])
    assert seen == {"a": True}
    assert _agents.pending("task-a") is None


async def test_a_forgotten_registration_is_gone_from_both_registries():
    # As of a task withdrawn before it started: outside an agent, none took it.
    register_pending("withdrawn/outside", done_future())
    _agents.forget_pending("withdrawn/outside")
    assert _agents.pending("withdrawn/outside") is None

    seen = {}

    class Forgets(FakeRunner):
        async def start(self, agent):
            key = f"withdrawn/{agent.id}"
            register_pending(key, done_future())
            _agents.forget_pending(key)
            seen[agent.id] = (_agents.pending(key), _agents.registered(key))
            return Finished(None)

    report = await AgentHost(Forgets(), stagger=FAST, collector=None).run([Agent("a", None)])
    assert report.outcomes == {"done": 1}, report.agents[0].error
    assert seen == {"a": (None, None)}


async def test_live_agents_stay_under_the_cap():
    runner = FakeRunner()
    host = AgentHost(runner, max_live_agents=10, stagger=FAST, collector=None)
    report = await host.run(Agent(f"a{i}", None) for i in range(50))
    assert report.finished == 50
    assert runner.most <= 10


async def test_starts_are_staggered():
    runner = FakeRunner(sleep=0.3)
    host = AgentHost(runner, stagger=Stagger(batch=5, interval_s=0.1), collector=None)
    await host.run(Agent(f"a{i}", None) for i in range(15))
    t = sorted(runner.starts)
    assert t[4] - t[0] < 0.05  # one batch together
    assert t[5] - t[4] > 0.08 and t[10] - t[9] > 0.08  # batches apart


async def test_agents_after_the_first_wave_are_not_staggered():
    runner = FakeRunner(sleep=0.01)
    host = AgentHost(
        runner,
        max_live_agents=2,
        stagger=Stagger(batch=1, interval_s=0.3),
        collector=None,
    )
    report = await host.run(Agent(f"a{i}", None) for i in range(8))
    t = sorted(runner.starts)
    assert report.finished == 8
    assert t[1] - t[0] > 0.25  # the first wave, two agents, is staggered
    # The six later agents start as slots free, not 0.3 s apart (1.8 s in all).
    assert t[-1] - t[1] < 0.2


def nothing_left_frozen() -> bool:
    """Whether, after a full collection, nothing is frozen but what CPython
    moves there itself: 3.12 parks some of its own objects in the permanent
    generation at each full collection."""
    gc.collect()
    frozen = gc.get_freeze_count()
    gc.unfreeze()
    gc.collect()
    return frozen == gc.get_freeze_count()


async def test_collector_is_tuned_during_a_run_and_restored():
    before = gc.get_threshold()
    gc.collect()  # as the host does: CPython 3.12 then has some objects frozen
    frozen_before = gc.get_freeze_count()
    seen = {}

    class Probe(FakeRunner):
        async def start(self, agent):
            await asyncio.sleep(0.05)
            seen["threshold"] = gc.get_threshold()[0]
            seen["frozen"] = gc.get_freeze_count()
            return Finished(None)

    report = await AgentHost(Probe(), stagger=FAST).run([Agent("a", None)])
    freeze = report.collector["freeze"]
    assert seen["threshold"] == 100_000 and seen["frozen"] > frozen_before
    assert freeze.keys() == {"at_s", "call_s", "frozen_before", "frozen"}
    assert freeze["frozen_before"] == frozen_before and freeze["frozen"] > frozen_before
    assert gc.get_threshold() == before
    # Everything is thawed, what was frozen before the host included.
    assert nothing_left_frozen()


@pytest.mark.parametrize("threshold", [0, -1])
def test_a_collector_threshold_below_one_is_refused(threshold):
    # 0 would turn automatic collection off; below 0, CPython collects at
    # nearly every allocation.
    with pytest.raises(ValueError, match="threshold"):
        Collector(threshold=threshold)


async def test_collector_is_restored_when_a_run_is_cancelled():
    before = gc.get_threshold()
    host = AgentHost(FakeRunner(sleep=10), stagger=FAST)
    task = asyncio.create_task(host.run([Agent("a", None)]))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert gc.get_threshold() == before and nothing_left_frozen()


async def test_suspend_failure_and_foreign_interrupt():
    outputs = {}
    host = AgentHost(
        FakeRunner(),
        stagger=FAST,
        collector=None,
        on_done=lambda result, output: outputs.__setitem__(result.id, output),
    )
    states_seen = []

    async def watch():
        for _ in range(20):
            states_seen.append(host.states.state("s1"))
            await asyncio.sleep(0.005)

    report, _ = await asyncio.gather(
        host.run([Agent("s1", None), Agent("x1", None), Agent("h1", None), Agent("a1", None)]),
        watch(),
    )
    by_id = {a.id: a for a in report.agents}
    assert by_id["s1"].status == "done" and by_id["s1"].suspensions == 1
    assert outputs["s1"] == {"agent": "s1", "resumed": True}
    assert AgentState.TOOL_WAIT in states_seen
    assert by_id["x1"].status == "failed" and "bad agent" in by_id["x1"].error
    assert by_id["h1"].status == "interrupted" and by_id["h1"].interrupts == ("ask a human",)
    assert by_id["a1"].status == "done"
    assert report.errors == {"ValueError": 1}
    assert set(host.states.counts().items()) >= {(AgentState.DONE, 4)}
    assert report.loop_lag["samples"] >= 0


async def test_a_suspended_agent_waits_until_it_resumes_whatever_its_runner_left_running():
    """The host counts a suspended agent as ``TOOL_WAIT`` until it resumes,
    and as ``WORKING`` once it has. A call its runner left running, as a
    LangGraph ``ToolNode`` leaves a reply's other calls when one suspends,
    changes neither when it ends."""
    loop = asyncio.get_running_loop()
    other_call_may_end = asyncio.Event()
    seen = {}

    class LeavesACallRunning(FakeRunner):
        async def start(self, agent):
            async def other_call():
                with _agents.activity(AgentState.TOOL_WAIT):
                    await other_call_may_end.wait()

            self.other = asyncio.ensure_future(other_call())  # the agent's context
            self.task = loop.create_future()
            register_pending("task-a", self.task)
            return Suspended((("i1", "task-a"),))

        async def resume(self, agent, done):
            seen["resumed"] = host.states.state(agent.id)
            return Finished(None)

    runner = LeavesACallRunning()
    host = AgentHost(runner, stagger=FAST, collector=None)
    run = asyncio.ensure_future(host.run([Agent("a", None)]))
    await until(lambda: hasattr(runner, "task") and host.states.state("a") == AgentState.TOOL_WAIT)
    other_call_may_end.set()
    await runner.other
    assert host.states.state("a") == AgentState.TOOL_WAIT
    runner.task.set_result(1)
    report = await run
    assert report.agents[0].status == "done" and seen["resumed"] == AgentState.WORKING


async def test_a_task_this_process_never_submitted_fails_the_agent():
    class Lost(FakeRunner):
        async def start(self, agent):
            return Suspended((("i1", "nowhere"),))

    report = await AgentHost(Lost(), stagger=FAST, collector=None).run([Agent("a", None)])
    assert report.agents[0].status == "failed"
    assert "did not submit" in report.agents[0].error


def points(reader, name: str) -> list:
    """The data points of metric ``name`` in the reader's latest collection."""
    data = reader.get_metrics_data()
    out = []
    for resource in data.resource_metrics if data else []:
        for scope in resource.scope_metrics:
            for metric in scope.metrics:
                if metric.name == name:
                    out.extend(metric.data.data_points)
    return out


def metric_data(reader, name: str):
    """The data of metric ``name`` in a new collection, or ``None``."""
    data = reader.get_metrics_data()
    for resource in data.resource_metrics if data else []:
        for scope in resource.scope_metrics:
            for metric in scope.metrics:
                if metric.name == name:
                    return metric.data
    return None


def by_state(data) -> dict[str, float]:
    return {
        p.attributes["flowgentic.agent.state"]: p.value
        for p in (data.data_points if data else [])
    }


class Sleeps:
    def __init__(self, sleep: float):
        self.sleep = sleep

    async def start(self, agent):
        await asyncio.sleep(self.sleep)
        return Finished(None)


async def test_the_agents_gauge_counts_only_live_runs(metric_reader):
    def agents():
        return by_state(metric_data(metric_reader, "flowgentic.agents"))

    gc.collect()  # forget the states of earlier tests' hosts
    before = agents()
    slow = AgentHost(Sleeps(10), max_live_agents=10, stagger=FAST, collector=None)
    run = asyncio.create_task(slow.run_indexed(range(1_000), lambda i: None))
    await asyncio.sleep(0.05)
    during = agents()
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    quick = AgentHost(Sleeps(0), stagger=FAST, collector=None)
    await quick.run([Agent(str(i), None) for i in range(50)])
    after = agents()

    assert during["pending"] - before.get("pending", 0) == 990
    assert during["working"] - before.get("working", 0) == 10
    # Both runs have ended: neither host's agents are counted any more.
    for state in ("pending", "working", "done"):
        assert after.get(state, 0) == before.get(state, 0), state


async def test_agent_time_is_a_counter_that_grows_across_runs(metric_reader):
    def working():
        data = metric_data(metric_reader, "flowgentic.agent.time")
        assert type(data).__name__ == "Sum" and data.is_monotonic
        return by_state(data).get("working", 0.0)

    host = AgentHost(Sleeps(0.1), stagger=FAST, collector=None)
    before = working()
    await host.run([Agent("a", None), Agent("b", None)])
    first = working()
    await host.run([Agent("c", None)])  # a new run does not reset the total
    second = working()
    del host
    gc.collect()  # nor does a host that is gone
    last = working()

    assert first - before >= 0.18
    assert second - first >= 0.09
    assert last >= second


def agent_spans(exporter) -> dict:
    """The host's ``invoke_agent`` spans, by agent id."""
    return {
        s.attributes["gen_ai.agent.id"]: s
        for s in exporter.get_finished_spans()
        if s.name == "invoke_agent"
    }


async def test_a_failed_agents_span_is_an_error_with_its_exception(span_exporter):
    await AgentHost(FakeRunner(), stagger=FAST, collector=None).run(
        [Agent("x1", None), Agent("a1", None)]
    )
    spans = agent_spans(span_exporter)
    failed, done = spans["x1"], spans["a1"]
    assert failed.status.status_code is StatusCode.ERROR
    assert failed.status.description == "ValueError: bad agent"
    assert failed.attributes["error.type"] == "ValueError"
    (event,) = failed.events
    assert event.name == "exception"
    assert event.attributes["exception.type"] == "ValueError"
    assert done.status.status_code is StatusCode.UNSET and not done.events
    assert "error.type" not in done.attributes


async def test_a_cancelled_agents_span_is_an_error_without_an_exception(span_exporter):
    class Runner:
        async def start(self, agent):
            await asyncio.sleep(10)

    host = AgentHost(Runner(), stagger=FAST, collector=None)
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.1):
            await host.run([Agent("c1", None)])
    span = agent_spans(span_exporter)["c1"]
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes["error.type"] == "CancelledError"
    assert not span.events


def test_the_host_exports_the_names_its_docs_present():
    assert set(flowgentic.host.__all__) == {
        "Agent",
        "AgentHost",
        "AgentResult",
        "AgentState",
        "AgentStates",
        "Collector",
        "Finished",
        "HostReport",
        "Interrupted",
        "QueueFull",
        "Runner",
        "Slots",
        "Stagger",
        "StateNotSaved",
        "Suspended",
        "activity",
        "current_agent",
        "register_pending",
        "wait",
    }
    assert not hasattr(flowgentic.host, "CATEGORY")


def test_collecting_metrics_while_the_collector_runs_does_not_deadlock():
    # An SDK's reader holds an instrument's lock while it builds a data point,
    # and may allocate there; a collection that starts then must not record
    # into that instrument. In a fresh interpreter, with a timeout: a deadlock
    # wedges the process.
    code = """
import asyncio, faulthandler, gc
from opentelemetry import metrics
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader

faulthandler.dump_traceback_later(20, exit=True)
reader = InMemoryMetricReader()
metrics.set_meter_provider(MeterProvider(metric_readers=[reader]))
from flowgentic.host import Agent, AgentHost, Finished

def pauses():
    data = reader.get_metrics_data()
    return sum(
        p.count
        for r in data.resource_metrics for s in r.scope_metrics for m in s.metrics
        if m.name == "flowgentic.host.gc.pause" for p in m.data.data_points
    )

class Runner:
    async def start(self, agent):
        gc.collect(0)
        await asyncio.sleep(0.25)  # the host records the pause
        threshold = gc.get_threshold()
        gc.set_threshold(1)  # a collection at almost every allocation
        try:
            return Finished(pauses())
        finally:
            gc.set_threshold(*threshold)

seen = []
host = AgentHost(Runner(), collector=None, on_done=lambda r, out: seen.append(out))
report = asyncio.run(host.run([Agent("a", None)]))
assert report.finished == 1, report.agents
assert seen[0] >= 1, seen
"""
    run = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
    )
    assert run.returncode == 0, run.stderr[-3000:]


async def test_overlapping_hosts_record_each_measurement_once(metric_reader):
    def count(name):
        return sum(p.count for p in points(metric_reader, name))

    release = asyncio.Event()

    class Waiting:
        async def start(self, agent):
            await release.wait()
            return Finished(None)

    gc_before = count("flowgentic.host.gc.pause")
    lag_before = count("flowgentic.host.loop.lag")
    enabled = gc.isenabled()
    gc.disable()  # this test's collections only
    try:
        runs = [
            asyncio.create_task(
                AgentHost(Waiting(), stagger=FAST, collector=None).run([Agent(k, None)])
            )
            for k in ("a", "b")
        ]
        await asyncio.sleep(0.05)
        for _ in range(5):
            gc.collect(0)
        await asyncio.sleep(0.5)
        gc.collect(0)  # after the last lag sample, most likely: recorded at the end
        release.set()
        a, b = await asyncio.gather(*runs)
    finally:
        if enabled:
            gc.enable()

    # Each host's report has every pause of its run; the metric has each once.
    assert a.collector["pauses"] == b.collector["pauses"] == 6
    assert count("flowgentic.host.gc.pause") - gc_before == 6
    # One timer for the loop: its samples are recorded once, not once per host.
    lags = a.loop_lag["samples"], b.loop_lag["samples"]
    assert min(lags) >= 3
    assert max(lags) <= count("flowgentic.host.loop.lag") - lag_before < sum(lags)


async def test_the_host_records_agents_spans_and_its_own_health(
    span_exporter, log_exporter, metric_reader
):
    runner = FakeRunner(sleep=0.25)  # long enough for a few 100 ms lag samples
    host = AgentHost(runner, stagger=FAST)
    run = asyncio.create_task(host.run([Agent("s1", None), Agent("a1", None)]))
    await asyncio.sleep(0.1)
    working = by_state(metric_data(metric_reader, "flowgentic.agents"))["working"]
    await run

    spans = agent_spans(span_exporter)
    assert spans.keys() == {"s1", "a1"}
    assert spans["s1"].attributes["gen_ai.operation.name"] == "invoke_agent"
    assert spans["s1"].status.status_code is StatusCode.UNSET
    events = [r.log_record for r in log_exporter.get_finished_logs()]
    suspends = [e for e in events if e.event_name == "flowgentic.agent.suspend"]
    assert [e.attributes["gen_ai.agent.id"] for e in suspends] == ["s1"]
    assert suspends[0].attributes["flowgentic.agent.suspend.waits"] == 1

    assert working >= 2  # read while the run was live
    time_by_state = {
        p.attributes["flowgentic.agent.state"]: p for p in points(metric_reader, "flowgentic.agent.time")
    }
    assert time_by_state["tool_wait"].attributes["flowgentic.agent.category"] == "waiting"
    assert time_by_state["tool_wait"].value > 0
    assert points(metric_reader, "flowgentic.host.loop.lag")[0].count > 0


async def test_duplicate_ids_fail_before_any_agent_starts():
    runner = FakeRunner()
    host = AgentHost(runner, collector=None)
    with pytest.raises(ValueError, match="unique"):
        await host.run([Agent("same", 1), Agent("same", 2)])
    assert not runner.starts


async def test_one_cancelled_agent_and_callback_failure_leave_peers_running():
    class Runner(FakeRunner):
        async def start(self, agent):
            register_pending(agent.id, asyncio.get_running_loop().create_future())
            if agent.id == "cancel":
                raise asyncio.CancelledError()
            return Finished(None)

    def on_done(result, _output):
        if result.id == "callback":
            raise ValueError("callback failed")

    host = AgentHost(Runner(), on_done=on_done, collector=None)
    report = await host.run([Agent(key, None) for key in ("cancel", "callback", "ok")])
    assert report.finished == 1 and report.errors == {"CancelledError": 1, "ValueError": 1}
    # A CancelledError the runner raises, while the host is not cancelled, is a failure.
    assert report.agents[0].status == "failed"
    assert all(_agents.pending(result.id) is None for result in report.agents)
    await host.run([Agent("again", None)])
    assert host.states.counts()[AgentState.DONE] == 1


async def test_a_failing_on_done_keeps_the_agents_own_error():
    def on_done(result, _output):
        raise RuntimeError("sink down")

    host = AgentHost(FakeRunner(), on_done=on_done, stagger=FAST, collector=None)
    report = await host.run([Agent("x1", None), Agent("a1", None)])
    failed, done = report.agents
    assert failed.status == "failed" and failed.error == "ValueError: bad agent"
    assert failed.callback_error == "RuntimeError: sink down"
    assert done.status == "failed" and done.error is None
    assert done.callback_error == "RuntimeError: sink down"
    assert report.errors == {"ValueError": 1, "RuntimeError": 1}
    assert report.outcomes == {"failed": 2}


async def test_cancelling_the_host_ends_live_agents_as_cancelled():
    seen = []

    class Runner:
        async def start(self, agent):
            await asyncio.sleep(10)
            return Finished(None)

    host = AgentHost(
        Runner(),
        max_live_agents=3,
        stagger=FAST,
        collector=None,
        on_done=lambda result, _output: seen.append((result.status, result.error)),
    )
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.1):
            await host.run_indexed(range(10), lambda i: i)
    assert seen == [("cancelled", None)] * 3
    counts = host.states.counts()
    # The three live agents ended; the seven that never started stay pending.
    assert counts[AgentState.DONE] == 3 and counts[AgentState.PENDING] == 7
    assert not host.states._state


async def test_one_agent_task_cancelled_from_outside_leaves_the_host_running():
    seen = []

    class Runner:
        async def start(self, agent):
            if agent.id == "victim":
                asyncio.get_running_loop().call_soon(asyncio.current_task().cancel)
                await asyncio.sleep(10)
            return Finished(None)

    host = AgentHost(
        Runner(),
        stagger=FAST,
        collector=None,
        on_done=lambda result, _output: seen.append((result.id, result.status)),
    )
    report = await host.run([Agent("victim", None), Agent("ok", None)])
    assert report.outcomes == {"cancelled": 1, "done": 1}
    assert sorted(seen) == [("ok", "done"), ("victim", "cancelled")]


async def test_overlapping_hosts_restore_process_collector():
    before = gc.get_threshold()
    first, second = asyncio.Event(), asyncio.Event()

    class Waiting:
        async def start(self, agent):
            await agent.input.wait()
            return Finished(None)

    async def launch(key, threshold, event):
        host = AgentHost(Waiting(), collector=Collector(threshold=threshold))
        task = asyncio.create_task(host.run([Agent(key, event)]))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        return task

    a = await launch("a", 100_001, first)
    b = await launch("b", 100_002, second)
    try:
        first.set()
        await a
        assert gc.get_threshold()[0] == 100_002 and gc.get_freeze_count() > 0
    finally:
        second.set()
        await b
    assert gc.get_threshold() == before and nothing_left_frozen()


def test_host_freezes_over_a_frozen_generation_and_thaws_it_all():
    # In a fresh interpreter whose permanent generation is not empty when the
    # host starts, as on CPython 3.12: cycles the host froze must not leak.
    code = """
import asyncio, gc, weakref
from flowgentic.host import Agent, AgentHost, Finished

class Node:
    pass

cycles = []

class Runner:
    async def start(self, agent):
        a, b = Node(), Node()  # a reference cycle, alive when the host freezes
        a.other, b.other = b, a
        cycles.append(weakref.ref(a))
        await asyncio.sleep(0.05)
        return Finished(None)

gc.freeze()
before = gc.get_freeze_count()
report = asyncio.run(AgentHost(Runner()).run([Agent(str(i), None) for i in range(10)]))
freeze = report.collector["freeze"]
assert freeze["frozen_before"] == before > 0, freeze
assert freeze["frozen"] > before, freeze
assert gc.get_freeze_count() < before, gc.get_freeze_count()
gc.collect()
alive = sum(ref() is not None for ref in cycles)
assert alive == 0, f"{alive} of 10 cycles the host froze were never collected"
"""
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-3000:]


def test_pending_seconds_start_when_the_agent_is_added(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(_agents.time, "monotonic", lambda: now[0])
    states = AgentStates()
    now[0] += 10
    states.add("a")
    now[0] += 2
    assert states.agent_seconds()[AgentState.PENDING] == 2


async def test_indexed_run_bounds_inputs_and_retains_only_aggregate_outcomes():
    built, completed = [], []
    host = None

    def make_input(i):
        built.append(i)
        assert len(built) - len(completed) <= 3
        return i

    class Runner:
        async def start(self, agent):
            assert agent.id == f"job-{agent.input}"
            assert len(host.states._state) <= 3
            await asyncio.sleep(0)
            if agent.input == 12:
                raise ValueError("bad")
            if agent.input == 14:
                return Interrupted(("ask",))
            return Finished(agent.input)

    host = AgentHost(Runner(), max_live_agents=3, stagger=FAST, collector=None,
                     on_done=lambda result, output: completed.append(result.id))
    report = await host.run_indexed(range(10, 30, 2), make_input, id_prefix="job-")
    assert sorted(completed) == [f"job-{i}" for i in range(10, 30, 2)]
    assert report.agents == [] and report.finished == 8
    assert report.outcomes == {"done": 8, "failed": 1, "interrupted": 1}
    assert report.errors == {"ValueError": 1}
    assert host.states.counts()[AgentState.DONE] == 10
    assert not host.states._state


async def test_indexed_input_failure_cancels_live_tasks_and_releases_host():
    started, stopped = asyncio.Event(), asyncio.Event()

    class Runner:
        async def start(self, agent):
            if agent.id == "0":
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    stopped.set()
            return Finished(None)

    def inputs(i):
        if i == 2:
            raise ValueError("input failure")

    host = AgentHost(Runner(), max_live_agents=2, collector=None, stagger=FAST)
    with pytest.raises(ValueError, match="input failure"):
        await host.run_indexed(range(3), inputs)
    assert started.is_set() and stopped.is_set()
    assert (await host.run_indexed(range(0), inputs)).finished == 0
