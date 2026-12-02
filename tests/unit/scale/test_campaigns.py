"""Campaigns: agents that leave one process and resume in another, from a
store that outlives both. Each test runs two allocations one after the other,
on one ``FileStore``: each a RHAPSODY session, a runtime, a runner and a host
of its own, as two batch jobs would have. One runs the first allocation in a
process of its own, killed while its agents wait. The stores and the record
come first."""

import asyncio
import pickle
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from _basics import (
    FAST,
    RUNS,
    ScriptedTransport,
    broken,
    collect,
    count,
    dict_calls_then_answer,
    inputs,
    simulate,
    thread_session,
    tool_results,
    transport,
    until,
)

from flowgentic.campaign import AgentRecord, Campaign
from flowgentic.host import Agent, AgentHost, AgentState, Finished, Suspended
from flowgentic.loop import Interrupt, Interruption, LoopOutput, LoopRunner
from flowgentic.store import MISSING, FileStore, MemoryStore
from flowgentic.tools import ToolRuntime, task_tool

HERE = Path(__file__).resolve().parent

# While on, long_sim runs until its allocation ends; off, it returns at once.
SLOW = {"on": False}
# Set as an allocation ends: the simulations still running end with it.
GONE = threading.Event()


@pytest.fixture(autouse=True)
def fresh():
    RUNS.clear()
    SLOW["on"] = False
    GONE.clear()
    yield
    SLOW["on"] = False
    GONE.set()


def long_sim(x: float) -> dict:
    """A simulation that may outlast its allocation."""
    count("long_sim")
    while SLOW["on"]:
        if GONE.wait(0.01):
            # Its node is gone: the session has cancelled the task by the time
            # this returns, and what it returns goes nowhere.
            time.sleep(0.2)
            return {"lost": True}
    count("long_sim ended")
    return {"y": 2 * x}


async def end(allocation) -> None:
    """End an allocation: its RHAPSODY session, and the tasks it still runs."""
    GONE.set()
    try:
        await allocation.session.close()
    finally:
        GONE.clear()


class Paused(ScriptedTransport):
    """Makes its tool calls, then waits for ``answer`` before it answers
    with their results: an agent resumed from its tasks, in a model call."""

    def __init__(self, *calls):
        super().__init__(dict_calls_then_answer(*calls))
        self.answer = threading.Event()
        self.waiting = 0

    async def complete(self, messages, tools=None, **kwargs):
        if tool_results(messages):
            self.waiting += 1
            while not self.answer.is_set():
                await asyncio.sleep(0.01)
        return await super().complete(messages, tools, **kwargs)


async def allocation(store, model, tools, name="screen", **host_kwargs):
    """One batch job's Flowgentic, on the campaign ``name`` in ``store``."""
    campaign = Campaign(store, name)
    session = await thread_session()
    runtime = ToolRuntime(session, campaign=campaign)
    tasks = []
    runtime.add_listener(tasks.append)
    runner = LoopRunner(model, tools, runtime=runtime, store=campaign.store)
    outputs, results = {}, {}

    def done(result, output):
        outputs[result.id] = output
        results[result.id] = result

    host = AgentHost(runner, stagger=FAST, campaign=campaign, on_done=done, **host_kwargs)
    return SimpleNamespace(
        campaign=campaign,
        session=session,
        runtime=runtime,
        runner=runner,
        host=host,
        model=model,
        outputs=outputs,
        results=results,
        tasks=tasks,
    )


def answer(output: LoopOutput) -> str:
    return output.messages[-1]["content"]


# --- stores --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "key",
    [
        "plain",
        "campaign/a/agents/agent-1",
        "dots.in.it/.hidden/..",
        "spaces and ünïcode/%25 and %",
        "a//b/",
        "~tilde~",
    ],
)
def test_a_file_store_keeps_any_key_in_a_file_of_its_own(tmp_path, key):
    store = FileStore(tmp_path / "s", fsync=False)
    store.put(key, {"v": [1, 2]})
    assert store.get(key) == {"v": [1, 2]} and store.contains(key)
    assert store.keys() == [key]
    path = store.path(key)
    assert path.is_file() and tmp_path / "s" in path.parents
    assert not any(p.startswith(".") for p in path.relative_to(tmp_path / "s").parts)
    store.delete(key)
    store.delete(key)  # a missing key is no error
    assert not store.contains(key) and store.get(key, None) is None and store.keys() == []
    with pytest.raises(KeyError):
        store.get(key)


def test_a_file_store_lists_by_prefix_and_a_key_may_start_another(tmp_path):
    store = FileStore(tmp_path, fsync=False)
    for key in ("a", "a/b", "a/b/c", "ab", "b/a", "a/bc"):
        store.put(key, key)
    assert store.keys() == ["a", "a/b", "a/b/c", "a/bc", "ab", "b/a"]
    assert store.keys("a/") == ["a/b", "a/b/c", "a/bc"]
    assert store.keys("a/b") == ["a/b", "a/b/c", "a/bc"]
    assert store.keys("a/b/") == ["a/b/c"]
    assert store.keys("a") == ["a", "a/b", "a/b/c", "a/bc", "ab"]
    assert store.keys("c") == [] and store.keys("c/d/") == []
    assert [store.get(k) for k in store.keys()] == store.keys()
    # A put on its way, and files that are not the store's, are not keys.
    (tmp_path / "a" / ".x.tmp").write_bytes(b"part of a value")
    (tmp_path / "a" / "README").write_text("not a key")
    assert store.keys("a/") == ["a/b", "a/b/c", "a/bc"]


def test_a_file_store_put_replaces_whole_and_a_failed_put_leaves_the_old_value(tmp_path):
    store = FileStore(tmp_path)  # with fsync
    store.put("k", "old")

    class Unpicklable:
        def __reduce__(self):
            raise TypeError("cannot pickle this")

    with pytest.raises(TypeError):
        store.put("k", Unpicklable())
    assert store.get("k") == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["k~"]  # no file left behind
    store.put("k", "new")
    assert store.get("k") == "new"
    # Another FileStore on the directory, as in another process, reads it.
    assert FileStore(tmp_path).get("k") == "new"


def test_a_memory_store_lists_by_prefix():
    store = MemoryStore()
    for key in ("b", "a/1", "a/2"):
        store.put(key, 1)
    assert store.keys() == ["a/1", "a/2", "b"] and store.keys("a/") == ["a/1", "a/2"]


# --- the record ----------------------------------------------------------------------


async def test_a_campaign_takes_the_next_epoch_and_queues_only_new_agents(tmp_path):
    store = FileStore(tmp_path, fsync=False)
    first = Campaign(store, "c")
    assert await first.meta() is None and not first.opened
    assert await first.open() == 1
    assert await first.add([Agent("a/1", {"x": 1}), Agent("b", "go")]) == 2
    assert await first.add([Agent("b", "other"), Agent("c", None)]) == 1
    second = Campaign(FileStore(tmp_path, fsync=False), "c")
    assert await second.open() == 2
    meta = await second.meta()
    assert meta["epoch"] == 2 and meta["owner"] == second.owner and meta["name"] == "c"
    records = await second.agents()
    assert [(r.id, r.status, r.input, r.epoch) for r in records] == [
        ("a/1", "queued", {"x": 1}, 1),
        ("b", "queued", "go", 1),
        ("c", "queued", None, 1),
    ]
    assert await second.record("a/1") == records[0] and await second.record("z") is None
    assert not records[0].ended
    # Its keys stay under its own prefix; the runner's state under state/.
    second.store.put("loop/a", 1)
    assert store.keys("campaign/c/state/") == ["campaign/c/state/loop/a"]
    assert second.store.keys() == ["loop/a"]
    with pytest.raises(ValueError):
        Campaign(store, "a/b")


async def test_a_campaign_lists_agents_only_in_a_store_that_lists_keys():
    class NoListing:
        def get(self, key, default=None):
            return default

    with pytest.raises(TypeError, match="cannot list its keys"):
        await Campaign(NoListing(), "c").agents()


async def test_an_agents_record_writes_land_in_the_order_they_were_made(tmp_path):
    """Writes of one agent's record are tasks of their own, each after the
    one before: a caller that stops waiting does not reorder them."""

    class Slow(FileStore):
        def put(self, key, value):
            if value.get("status") == "suspended":
                threading.Event().wait(0.2)  # the first write is slow
            super().put(key, value)

    campaign = Campaign(Slow(tmp_path, fsync=False), "c")
    agent = Agent("a", "go")
    first = campaign.suspended(agent, Suspended((("c1", "a/k"),)), 1)  # not awaited
    output = LoopOutput([{"role": "assistant", "content": "done"}], None, 1)
    result = SimpleNamespace(status="done", suspensions=1, error=None, interrupts=())
    await campaign.ended(agent, result, output)
    assert first.done()  # the slow write landed first
    await campaign.flush()
    record = await campaign.record("a")
    assert record.status == "done" and record.ended and record.output == output


async def test_an_output_that_cannot_be_pickled_is_left_out_of_the_record(tmp_path):
    campaign = Campaign(FileStore(tmp_path, fsync=False), "c")
    result = SimpleNamespace(status="done", suspensions=0, error=None, interrupts=())
    await campaign.ended(Agent("a", "go"), result, threading.Lock())
    record = await campaign.record("a")
    assert record.status == "done" and record.output is None


# --- leaving, with or without a campaign --------------------------------------------


async def test_agents_that_leave_keep_their_state_and_their_tasks(tmp_path):
    """``stop(leave=True)`` is not a cancel: the agents are ``left``, not
    ``cancelled``, ``on_done`` gets none of them, the runner keeps their
    states, and their tasks are left to the session."""
    SLOW["on"] = True
    store = MemoryStore()
    session = await thread_session()
    runtime = ToolRuntime(session)
    runner = LoopRunner(
        transport(("long_sim", {"x": 1.0})), [task_tool(long_sim, suspend=True)], runtime=runtime, store=store
    )
    ended = {}
    host = AgentHost(runner, stagger=FAST, max_live_agents=3, on_done=collect(ended))
    await host.start()
    futures = [host.submit(a) for a in inputs(5)]
    await until(lambda: runner.stats()["suspensions"] == 3)
    report = await host.stop(leave=True)
    assert report.outcomes == {"left": 5}
    results = [f.result()[0] for f in futures]
    assert [r.status for r in results] == ["left"] * 5
    assert [r.t_start > 0 for r in results] == [True] * 3 + [False] * 2  # 2 never started
    assert ended == {}
    assert store.keys() == [f"loop/agent-{i}" for i in range(3)]
    assert runner.stats()["store_deletes"] == 0
    assert RUNS["long_sim"] == 3 and "long_sim ended" not in RUNS
    SLOW["on"] = False
    await until(lambda: RUNS.get("long_sim ended") == 3)  # nothing cancelled them
    await session.close()


async def test_a_stop_that_does_not_leave_still_cancels_and_deletes(tmp_path):
    SLOW["on"] = True
    first = await allocation(FileStore(tmp_path, fsync=False), transport(("long_sim", {"x": 1.0})), [task_tool(long_sim, suspend=True)])
    await first.host.start()
    for agent in inputs(2):
        first.host.submit(agent)
    await until(lambda: first.host.states.counts()[AgentState.TOOL_WAIT] == 2)
    report = await first.host.stop(drain=False)
    await end(first)
    assert report.outcomes == {"cancelled": 2}
    assert [r.status for r in await first.campaign.agents()] == ["cancelled", "cancelled"]
    assert first.campaign.store.keys() == []


# --- two allocations -----------------------------------------------------------------


async def test_agents_left_while_their_tasks_run_resume_in_the_next_allocation(tmp_path):
    """The first allocation ends while the agents' simulations run: the
    session's end cancels them, so nothing is kept of them. The next
    allocation resumes each agent from its state, and runs its simulation
    again, under the same uid, once."""
    store = FileStore(tmp_path, fsync=False)
    tool = task_tool(long_sim, suspend=True)
    SLOW["on"] = True
    first = await allocation(store, transport(("long_sim", {"x": 1.0})), [tool])
    await first.host.start()
    futures = [first.host.submit(a) for a in inputs(4)]
    await until(lambda: first.host.states.counts()[AgentState.TOOL_WAIT] == 4)
    report = await first.host.stop(leave=True)
    await end(first)  # the allocation ends, and its tasks with it
    await until(lambda: len(first.tasks) == 4)
    assert report.outcomes == {"left": 4} and first.outputs == {}
    assert {f.result()[0].status for f in futures} == {"left"}
    records = await first.campaign.agents()
    assert [(r.status, r.suspensions, r.epoch) for r in records] == [("suspended", 1, 1)] * 4
    assert all(len(r.waits) == 1 and r.waits[0].startswith(f"{r.id}/") for r in records)
    assert {t.outcome for t in first.tasks} == {"cancelled"}
    assert store.keys("campaign/screen/tasks/") == []  # nothing kept of a cancelled task
    assert RUNS["long_sim"] == 4 and "long_sim ended" not in RUNS

    SLOW["on"] = False
    second = await allocation(store, transport(("long_sim", {"x": 1.0})), [tool])
    report = await second.host.run(inputs(4))
    await second.session.close()
    assert report.outcomes == {"done": 4}
    assert all('{"y": 2.0}' in answer(out) for out in second.outputs.values())
    assert RUNS["long_sim"] == 8 and RUNS["long_sim ended"] == 4  # once more each
    assert second.runtime.stats()["submitted"] == 4 and second.runtime.stats()["recalled"] == 0
    assert {t.uid for t in second.tasks} == {t.uid for t in first.tasks}  # the same uids
    assert len(second.model.calls) == 4  # one each, for the answer
    records = await second.campaign.agents()
    # One suspension in each allocation: on the same task, run twice.
    assert [(r.status, r.suspensions, r.epoch) for r in records] == [("done", 2, 2)] * 4
    assert [r.output == second.outputs[r.id] for r in records] == [True] * 4
    assert second.campaign.store.keys() == []  # each state went at its agent's end


@pytest.mark.parametrize("fn", [simulate, broken], ids=["ok", "failed"])
async def test_a_task_that_ended_before_its_allocation_did_is_not_run_again(tmp_path, fn):
    """The agents' tasks end, their outcomes go to the campaign, and the
    agents, resumed, are in their next model call when the allocation ends.
    The next allocation resumes them from their last suspension: each finds
    its task's outcome, a value or the task's own error, and runs nothing; only
    the model call is made again."""
    store = FileStore(tmp_path, fsync=False)
    tool = task_tool(fn, suspend=True)
    first = await allocation(store, Paused((fn.__name__, {"x": 1.0})), [tool])
    await first.host.start()
    for agent in inputs(3):
        first.host.submit(agent)
    await until(lambda: first.model.waiting == 3)
    report = await first.host.stop(leave=True)
    first.model.answer.set()
    await end(first)
    assert report.outcomes == {"left": 3}
    assert len(store.keys("campaign/screen/tasks/")) == 3
    assert [r.status for r in await first.campaign.agents()] == ["suspended"] * 3
    assert RUNS[fn.__name__] == 3

    second = await allocation(store, transport((fn.__name__, {"x": 1.0})), [tool])
    report = await second.host.run(inputs(3))
    await second.session.close()
    assert report.outcomes == {"done": 3}
    assert RUNS[fn.__name__] == 3  # not run again
    stats = second.runtime.stats()
    assert (stats["submitted"], stats["recalled"], stats["repeats"]) == (0, 3, 3)
    assert second.tasks == []  # no task, so no record of one
    expected = '{"y": 2.0}' if fn is simulate else "broken failed: ValueError: no convergence at 1.0"
    for output in second.outputs.values():
        assert answer(output) == expected
        assert [m["content"] for m in tool_results(output.messages)] == [expected]
    assert len(second.model.calls) == 3  # the model calls since the suspension, again
    assert all(r.suspensions == 1 for r in second.results.values())  # none here


async def test_the_next_allocation_runs_only_the_agents_that_have_not_ended(tmp_path):
    """Agents that ended are not run again: their futures and ``on_done`` get
    the recorded result and output. A cancelled agent stays cancelled. An
    agent queued but never started starts, from its recorded input, when the
    next allocation knows only the campaign's records."""
    store = FileStore(tmp_path, fsync=False)
    tool = task_tool(long_sim, suspend=True)

    def by_input(messages):
        if messages[0]["content"] == "quick":
            return "quick answer"
        return dict_calls_then_answer(("long_sim", {"x": 1.0}))(messages)

    # With 3 slots: slow-0, slow-1 and doomed start; slow-2 waits for a slot.
    agents = [Agent("quick-0", "quick"), Agent("quick-1", "quick"), Agent("slow-0", "slow"), Agent("slow-1", "slow")]
    agents += [Agent("doomed", "slow"), Agent("slow-2", "slow")]
    SLOW["on"] = True
    first = await allocation(store, ScriptedTransport(by_input), [tool], max_live_agents=3)
    await first.host.start()
    assert await first.campaign.add(agents) == 6
    quick = [first.host.submit(a) for a in agents[:2]]
    await asyncio.wait(quick)
    futures = {a.id: first.host.submit(a) for a in agents[2:]}
    await until(lambda: first.host.states.counts()[AgentState.TOOL_WAIT] == 3)  # slow-0, slow-1, doomed
    futures["doomed"].cancel()  # its caller cancels it
    # slow-2 takes its slot, and suspends.
    await until(lambda: RUNS["long_sim"] == 4 and first.host.states.counts()[AgentState.TOOL_WAIT] == 3)
    report = await first.host.stop(leave=True)
    await end(first)
    assert report.outcomes == {"done": 2, "cancelled": 1, "left": 3}
    statuses = {r.id: r.status for r in await first.campaign.agents()}
    assert statuses == {
        "quick-0": "done",
        "quick-1": "done",
        "doomed": "cancelled",
        "slow-0": "suspended",
        "slow-1": "suspended",
        "slow-2": "suspended",
    }
    assert RUNS["long_sim"] == 4

    SLOW["on"] = False
    second = await allocation(store, ScriptedTransport(by_input), [tool])
    known = [Agent(r.id, None) for r in await second.campaign.agents()]  # no list of its own
    report = await second.host.run(known)
    await second.session.close()
    assert report.outcomes == {"done": 5, "cancelled": 1}
    recorded = {i for i, r in second.results.items() if r.recorded}
    assert recorded == {"quick-0", "quick-1", "doomed"}
    assert answer(second.outputs["quick-0"]) == "quick answer"  # from the record
    assert second.results["doomed"].status == "cancelled" and second.outputs["doomed"] is None
    assert RUNS["long_sim"] == 7  # slow-0, -1 and -2 once more; not doomed
    for i in range(3):
        assert '{"y": 2.0}' in answer(second.outputs[f"slow-{i}"])
    assert {i: r.suspensions for i, r in second.results.items() if i.startswith("slow")} == {
        "slow-0": 2,
        "slow-1": 2,
        "slow-2": 2,
    }
    assert {r.status for r in await second.campaign.agents()} == {"done", "cancelled"}


async def test_agents_of_a_process_killed_while_they_wait_resume_in_another(tmp_path):
    """The first allocation is a process of its own, killed with ``SIGKILL``
    while its agents wait on their simulations: no leave, no cleanup. A new
    process resumes the agents from their last suspension."""
    n = 3
    process = subprocess.Popen(
        [sys.executable, str(HERE / "campaign_process.py"), str(tmp_path), str(n)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        line = await asyncio.wait_for(asyncio.to_thread(process.stdout.readline), 60)
        assert line.strip() == "suspended", process.stderr.read()[-3000:]
    finally:
        process.send_signal(signal.SIGKILL)
        process.wait(10)
    store = FileStore(tmp_path)
    records = await Campaign(store, "killed").agents()
    assert [(r.status, r.epoch) for r in records] == [("suspended", 1)] * n

    second = await allocation(store, transport(("long_sim", {"x": 1.0})), [task_tool(long_sim, suspend=True)], name="killed")
    report = await second.host.run(inputs(n))
    await second.session.close()
    assert report.outcomes == {"done": n}
    assert RUNS["long_sim"] == n  # this process's runs; the killed one's were lost
    assert all('{"y": 2.0}' in answer(out) for out in second.outputs.values())
    assert [r.status for r in await second.campaign.agents()] == ["done"] * n


async def test_an_ended_agents_record_needs_no_runner_state(tmp_path):
    """A record of an ended agent, read in a process whose runner never ran
    it, is enough: the runner is not asked."""

    class Untouched:
        async def start(self, agent):
            raise AssertionError("an ended agent ran again")

        resume = start

    store = FileStore(tmp_path, fsync=False)
    campaign = Campaign(store, "c")
    result = SimpleNamespace(status="failed", suspensions=2, error="ValueError: x", interrupts=())
    await campaign.ended(Agent("a", "go"), result, None)
    ended = {}
    host = AgentHost(Untouched(), stagger=FAST, campaign=campaign, on_done=collect(ended))
    report = await host.run([Agent("a", "go")])
    assert report.outcomes == {"failed": 1} and ended == {"a": None}
    (r,) = report.agents
    assert (r.status, r.error, r.suspensions, r.recorded) == ("failed", "ValueError: x", 2, True)


def ask_a_human(question: str) -> str:
    """Ask a human."""
    raise Interrupt({"question": question})


async def test_an_interrupted_agents_record_keeps_what_an_answer_resumes_from(tmp_path):
    """The record of an agent stopped for a human keeps its interruptions: the
    value, the tool call and its id, the history and the model calls, which
    the runner deletes from its own state."""
    store = FileStore(tmp_path, fsync=False)
    first = await allocation(store, transport(("ask_a_human", {"question": "go on?"})), [ask_a_human])
    report = await first.host.run(inputs(1))
    await end(first)
    assert report.outcomes == {"interrupted": 1}
    record = await Campaign(FileStore(tmp_path, fsync=False), "screen").record("agent-0")
    (stop,) = record.interrupts
    assert record.status == "interrupted" and record.ended and isinstance(stop, Interruption)
    assert stop.value == {"question": "go on?"} and stop.tool_call["id"] == "call-0"
    assert stop.model_calls == 1 and stop.messages[-1]["tool_calls"][0]["id"] == "call-0"
    assert first.campaign.store.keys() == []  # nothing in the runner's state


async def test_an_agent_whose_record_cannot_be_read_fails_and_its_record_stays(tmp_path):
    """A store that fails to read an agent's record fails the agent, which
    did not run: its end is not recorded, so a later run runs it."""

    class Away(FileStore):
        away = True

        def get(self, key, default=MISSING):
            if self.away and "/agents/" in key:
                raise OSError("the filesystem is away")
            return super().get(key, default)

    class Answers:
        def __init__(self):
            self.runs = 0

        async def start(self, agent):
            self.runs += 1
            return Finished("ran")

        resume = start

    store = Away(tmp_path, fsync=False)
    runner = Answers()
    report = await AgentHost(runner, stagger=FAST, campaign=Campaign(store, "c")).run([Agent("a", "go")])
    assert report.outcomes == {"failed": 1} and "the filesystem is away" in report.agents[0].error
    assert runner.runs == 0 and store.keys("campaign/c/agents/") == []
    store.away = False
    report = await AgentHost(runner, stagger=FAST, campaign=Campaign(store, "c")).run([Agent("a", "go")])
    assert report.outcomes == {"done": 1} and runner.runs == 1


def test_records_are_plain_dicts_a_later_version_can_read(tmp_path):
    """What the store holds is a dict, not a class of this version."""
    store = FileStore(tmp_path, fsync=False)

    async def write():
        campaign = Campaign(store, "c")
        await campaign.open()
        await campaign.add([Agent("a", "go")])

    asyncio.run(write())
    data = pickle.loads(store.path("campaign/c/agents/a").read_bytes())
    assert data == {"status": "queued", "input": "go", "v": 1, "epoch": 1, "updated": data["updated"]}
    assert AgentRecord("a").status == "queued"
