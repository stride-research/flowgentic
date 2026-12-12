"""Calls to other agents as a tool kind, on Flowgentic's loop, with the
in-process transport: keys and resumes, suspended and held calls, the hop
limit, deadlines and cancels, records, admission, and the trace."""

import asyncio
import time

import pytest
from _basics import FAST, ScriptedTransport, reply, until
from pydantic import BaseModel

from flowgentic.host import Agent, AgentHost, Slots, Stagger, Suspended
from flowgentic.loop import LoopRunner
from flowgentic.store import MemoryStore
from flowgentic.tools import (
    AgentCall,
    AgentCallRecord,
    AgentReply,
    Incoming,
    InProcessAgents,
    TaskInfo,
    ToolRuntime,
    ToolSetupError,
    agent_tool,
    incoming,
)

SERVE = Stagger(batch=1_000, interval_s=0.0)


def chain(messages):
    """An agent whose input is ``chain:b,c``: it calls ``b`` with ``chain:c``,
    and answers ``via b: <b's reply>``; with an empty chain, it answers
    ``end``. Every agent of the tests runs it."""
    first = messages[0]["content"]
    rest = first.removeprefix("chain:")
    results = [m for m in messages if m["role"] == "tool"]
    if results:
        return reply(f"via {rest.split(',')[0]}: {results[-1]['content']}")
    if not rest:
        return reply("end")
    callee, _, after = rest.partition(",")
    return reply(
        calls=[("c1", "call_agent", {"agent_id": callee, "message": f"chain:{after}"})]
    )


class Recording(MemoryStore):
    """A store that keeps a copy of each state put."""

    def __init__(self):
        super().__init__()
        self.puts = []

    def put(self, key, value):
        self.puts.append((key, value))
        super().put(key, value)


class Agents:
    """Agents that call each other in one process: a host for the agents a
    test starts and a serving host for called runs, two hosts in one process, one
    runtime and one runner for both."""

    def __init__(
        self,
        *,
        suspend=False,
        deadline_s=None,
        max_hops=8,
        order=None,
        script=chain,
        latency_s=0.0,
        model=None,
    ):
        self.tool = agent_tool(suspend=suspend, deadline_s=deadline_s)
        self.model = model or ScriptedTransport(script, latency_s=latency_s)
        self.store = Recording()
        self.serving = AgentHost(None, stagger=SERVE)
        self.transport = InProcessAgents(self.serving)
        self.runtime = ToolRuntime(
            agents=self.transport, max_hops=max_hops, order=order
        )
        self.records: list[AgentCallRecord] = []
        self.runtime.add_listener(self.records.append)
        self.runner = LoopRunner(
            self.model, [self.tool], runtime=self.runtime, store=self.store
        )
        self.serving.runner = self.runner
        self.outputs = {}
        self.called = {}
        self.serving.on_done = lambda r, out: self.called.__setitem__(r.id, (r, out))

    def host(self):
        return AgentHost(
            self.runner,
            stagger=FAST,
            on_done=lambda r, out: self.outputs.__setitem__(r.id, out),
        )

    async def run(self, *agents):
        async with self.serving:
            return await self.host().run(list(agents))

    def answer(self, agent_id):
        return self.outputs[agent_id].messages[-1]["content"]


# --- keys, held and suspended calls ------------------------------------------------


async def test_a_held_call_waits_in_memory_and_reads_the_reply():
    agents = Agents()
    report = await agents.run(Agent("a", "chain:b"))

    assert report.finished == 1
    assert agents.answer("a") == "via b: end"
    assert agents.runner.suspensions == 0  # held: nothing saved
    assert agents.transport.stats()["sent"] == 1
    assert [r.id.split(":")[0] for r, _ in agents.called.values()] == ["b"]
    assert agents.runtime.stats()["agent_calls"] == 1
    assert agents.runtime.stats()["agent_completed"] == 1


async def test_a_suspended_call_saves_its_task_id_and_is_sent_once():
    """The caller suspends once its call is sent, with the callee's task id in
    its saved state. On resume the loop makes the call again: the runtime
    finds it by its key, and nothing is sent twice."""
    agents = Agents(suspend=True)
    report = await agents.run(Agent("a", "chain:b"), Agent("x", "chain:y"))

    assert report.finished == 2
    assert agents.answer("a") == "via b: end"
    assert agents.answer("x") == "via y: end"
    assert agents.runner.suspensions == 2
    assert all(a.suspensions == 1 for a in report.agents)
    assert agents.transport.stats()["sent"] == 2  # one message per call
    assert agents.runtime.stats()["agent_repeats"] == 2  # each resume found its call
    saved = dict(agents.store.puts)["loop/a"]
    [(key, call)] = saved["agent_tasks"].items()
    record = next(r for r in agents.records if r.caller == "a")
    assert key == record.info.key and call == {"task_id": record.task_id, "deadline_s": None}
    assert list(agents.store.keys()) == []  # deleted when the agents ended


async def test_a_call_made_again_with_its_key_sends_nothing():
    agents = Agents()
    args = {"agent_id": "b", "message": "chain:"}
    async with agents.serving:
        first = agents.runtime.call_agent(agents.tool, "a", "c1", args, scope="s")
        again = agents.runtime.call_agent(agents.tool, "a", "c1", args, scope="s")
        assert again is first
        done = await first
        later = agents.runtime.call_agent(agents.tool, "a", "c1", args, scope="s")
        assert later.done() and later.result() == done
        other = await agents.runtime.call_agent(agents.tool, "a", "c1", args, scope="t")
    assert done.ok and other.ok and done.task_id != other.task_id
    assert agents.transport.stats()["sent"] == 2  # a new scope is a new call
    assert agents.runtime.stats()["agent_repeats"] == 2
    assert [r.info.key for r in agents.records] == ["a/s/c1", "a/t/c1"]


async def test_the_transport_answers_a_repeated_key_with_its_task():
    """An endpoint answers a repeated message id with the task it has: a caller
    that crashed between sending and saving sends nothing twice."""
    agents = Agents()
    call = AgentCall("b", "chain:", key="a/c1")
    async with agents.serving:
        first = await agents.transport.send(call)
        again = await agents.transport.send(call)
        assert again.task_id == first.task_id and not again.ended
        done = await agents.transport.fetch(call, first.task_id)
        assert (await agents.transport.send(call)) == done
    assert done == AgentReply("completed", "end", first.task_id)
    assert agents.transport.stats() == {
        "sent": 1,
        "repeats": 2,
        "cancelled": 0,
        "retained": 1,
    }


async def test_a_resume_in_another_process_fetches_the_reply_by_task_id():
    """The agent suspends in one runner, and resumes in another, with a runtime
    of its own, as in another process: the runtime has no call under the key,
    so it fetches the reply by the task id the state saved, and sends nothing."""
    agents = Agents(suspend=True)
    async with agents.serving:
        step = await agents.runner.start(Agent("a", "chain:b"))
        assert isinstance(step, Suspended)
        await until(lambda: agents.transport.stats()["retained"] == 1)  # its reply is in

        runtime = ToolRuntime(agents=agents.transport)
        records = []
        runtime.add_listener(records.append)
        runner = LoopRunner(
            agents.model, [agents.tool], runtime=runtime, store=agents.store
        )
        done = {rid: {"flowgentic_done": key} for rid, key in step.waits}
        final = await runner.resume(Agent("a", "chain:b"), done)

    assert final.output.messages[-1]["content"] == "via b: end"
    assert agents.transport.stats()["sent"] == 1  # never sent again
    [record] = records
    assert record.outcome == "completed" and record.t_send is None
    assert record.task_id == agents.records[0].task_id


async def test_a_resumed_call_keeps_what_was_left_of_its_deadline():
    """A suspended caller saves the seconds its call has left, not a time on
    its loop's clock; a resume by task id is bounded by them, and gives up
    and cancels the callee's task at the end."""
    agents = Agents(suspend=True, deadline_s=60.0)
    slow_callees(agents, 30.0)
    async with agents.serving:
        await agents.runner.start(Agent("a", "chain:b"))
        [(key, call)] = dict(agents.store.puts)["loop/a"]["agent_tasks"].items()
        assert 50.0 < call["deadline_s"] <= 60.0

        runtime = ToolRuntime(agents=agents.transport)
        args = {"agent_id": "b", "message": "chain:"}
        out = await runtime.call_agent(agents.tool, "a", "c1", args, task_id=call["task_id"], deadline_s=0.2)
        await until(lambda: agents.called)
    assert out.status == "timeout" and out.task_id == call["task_id"]
    assert agents.transport.stats()["sent"] == 1
    assert agents.transport.stats()["cancelled"] == 1


async def test_a_loop_resume_bounds_its_call_by_the_saved_seconds_left():
    """LoopRunner.resume gives the runtime the seconds the state saved: the
    call resumed in a fresh runtime times out by them, not by the tool's own
    deadline, and its callee's task is cancelled."""
    agents = Agents(suspend=True, deadline_s=60.0)
    slow_callees(agents, 30.0)
    async with agents.serving:
        step = await agents.runner.start(Agent("a", "chain:b"))
        assert isinstance(step, Suspended)
        state = agents.store.get("loop/a")
        [call] = state["agent_tasks"].values()
        call["deadline_s"] = 0.3
        agents.store.put("loop/a", state)

        runtime = ToolRuntime(agents=agents.transport)
        records = []
        runtime.add_listener(records.append)
        runner = LoopRunner(agents.model, [agents.tool], runtime=runtime, store=agents.store)
        t = time.monotonic()
        done = {rid: {"flowgentic_done": key} for rid, key in step.waits}
        again = await runner.resume(Agent("a", "chain:b"), done)
        assert isinstance(again, Suspended)  # fetching by task id, it suspends again
        await until(lambda: records)
        assert time.monotonic() - t < 5.0
        done = {rid: {"flowgentic_done": key} for rid, key in again.waits}
        final = await runner.resume(Agent("a", "chain:b"), done)
        await until(lambda: agents.called)

    [record] = records
    assert record.outcome == "timeout" and record.deadline_s <= 0.3
    assert record.task_id == call["task_id"] and record.t_send is None
    assert "call_agent failed: timeout" in final.output.messages[-1]["content"]
    assert agents.transport.stats()["sent"] == 1
    assert agents.transport.stats()["cancelled"] == 1


async def test_a_task_no_longer_kept_is_lost():
    agents = Agents()
    reply_ = await agents.transport.fetch(AgentCall("b", "hi", key="k"), "no-such-task")
    assert reply_.status == "lost"
    runtime = ToolRuntime(agents=agents.transport)
    out = await runtime.call_agent(
        agents.tool, "a", "c1", {"agent_id": "b", "message": "hi"}, task_id="gone"
    )
    assert out.status == "lost"
    assert agents.transport.stats()["sent"] == 0


# --- the hop limit and deadlines ------------------------------------------------


async def test_a_call_past_the_hop_limit_is_not_sent_and_the_model_reads_why():
    agents = Agents(max_hops=2)
    report = await agents.run(Agent("a", "chain:b,c,d"))

    assert report.finished == 1
    answer = agents.answer("a")
    assert answer.startswith("via b: via c: ")
    assert (
        "call_agent failed: failed: not sent: 2 calls came before it in its chain, and the limit is 2"
        in answer
    )
    assert sorted(
        (r.caller.split(":")[0], r.callee, r.hops, r.outcome) for r in agents.records
    ) == [
        ("a", "b", 0, "completed"),
        ("b", "c", 1, "completed"),
        ("c", "d", 2, "refused"),
    ]
    refused = next(r for r in agents.records if r.outcome == "refused")
    assert refused.t_send is None and refused.task_id is None
    assert agents.transport.stats()["sent"] == 2
    assert agents.runtime.stats()["agent_refused"] == 1


async def test_a_called_run_carries_its_hops_and_what_is_left_of_its_deadline():
    agents = Agents(deadline_s=30.0)
    report = await agents.run(Agent("a", "chain:b,c"))

    assert report.finished == 1
    a_b = next(r for r in agents.records if r.callee == "b")
    b_c = next(r for r in agents.records if r.callee == "c")
    assert (a_b.hops, b_c.hops) == (0, 1)
    assert b_c.caller.startswith("b:")  # the caller's run id
    assert 0 < b_c.deadline_s < a_b.deadline_s <= 30.0


async def test_a_call_gets_no_more_than_its_run_has_left():
    """In a called run, a call carries the run's hop count plus one, and at
    most what is left of the run's deadline, even under a longer tool
    deadline."""
    agents = Agents(deadline_s=600.0)
    came = Incoming(caller="z:t1", hops=3, deadline=asyncio.get_running_loop().time() + 5.0)

    async def in_run():
        assert incoming() is came
        return await agents.runtime.call_agent(
            agents.tool, "b:t1", "c1", {"agent_id": "c", "message": "chain:"}
        )

    async with agents.serving:
        out = await came.context().run(asyncio.ensure_future, in_run())
    assert out.ok
    [record] = agents.records
    assert record.hops == 4
    assert 4.0 < record.deadline_s <= 5.0
    assert incoming() is None  # nothing leaks into the test's own context


async def test_a_call_whose_run_has_no_time_left_is_not_sent():
    agents = Agents()
    came = Incoming(hops=1, deadline=asyncio.get_running_loop().time() - 1.0)
    out = await came.context().run(
        agents.runtime.call_agent,
        agents.tool,
        "b",
        "c1",
        {"agent_id": "c", "message": "hi"},
    )
    assert out.status == "timeout"
    assert agents.records[0].outcome == "timeout" and agents.records[0].t_send is None
    assert agents.transport.stats()["sent"] == 0


def slow_callees(agents, seconds):
    """Make the serving host's called runs take ``seconds`` to answer."""
    slow = ScriptedTransport(lambda messages: reply("too late"), latency_s=seconds)
    agents.serving.runner = LoopRunner(
        slow, [], runtime=agents.runtime, store=agents.store
    )


async def test_a_caller_past_its_deadline_cancels_its_call():
    agents = Agents(deadline_s=0.3)
    slow_callees(agents, 30.0)
    t = time.monotonic()
    report = await agents.run(Agent("a", "chain:b"))

    assert report.finished == 1
    assert time.monotonic() - t < 10.0
    assert "call_agent failed: timeout: the call's deadline passed" in agents.answer(
        "a"
    )
    [record] = agents.records
    assert record.outcome == "timeout" and record.task_id is not None
    assert record.reply.status == "timeout"
    assert agents.transport.stats()["cancelled"] == 1
    assert agents.runtime.stats()["agent_cancels"] == 1
    assert agents.runtime.stats()["agent_timeouts"] == 1
    [(result, _)] = agents.called.values()
    assert result.status == "cancelled"  # the callee's run stopped


async def test_a_caller_whose_host_stops_leaves_its_call_running():
    """A host's stop is no give-up: the caller may resume from its saved task
    id, so its call runs on, and its reply is kept."""
    agents = Agents()
    slow_callees(agents, 0.3)
    host = agents.host()
    async with agents.serving:
        await host.start()
        host.submit(Agent("a", "chain:b"))
        await until(lambda: agents.transport.stats()["sent"] == 1)
        await host.stop(drain=False)
        await until(lambda: agents.records)
    [(result, _)] = agents.called.values()
    assert result.status == "done"
    assert agents.transport.stats()["cancelled"] == 0
    [record] = agents.records
    assert record.outcome == "completed" and record.reply.text == "too late"


async def test_a_sent_call_stopped_from_outside_is_not_cancelled_at_the_callee():
    """As when the event loop ends with calls out: the call's task is
    cancelled, but the callee's task runs on."""
    agents = Agents()
    slow_callees(agents, 0.3)
    args = {"agent_id": "b", "message": "hi"}
    async with agents.serving:
        job = agents.runtime.call_agent(agents.tool, "a", "c1", args)
        await agents.runtime.sent("a/c1")
        job.cancel()
        await asyncio.wait({job})
        await until(lambda: agents.called)
    assert job.cancelled()
    [(result, _)] = agents.called.values()
    assert result.status == "done"
    assert agents.transport.stats()["cancelled"] == 0
    assert agents.records[0].outcome == "canceled"
    # The same key again finds the call stopped; with its saved task id, the
    # runtime fetches the reply instead.
    assert agents.runtime.call_agent(agents.tool, "a", "c1", args).cancelled()
    task_id = agents.records[0].task_id
    again = await agents.runtime.call_agent(agents.tool, "a", "c1", args, task_id=task_id)
    assert again.ok and again.text == "too late"
    assert agents.transport.stats()["sent"] == 1


class SlowEnd(ScriptedTransport):
    """The chain's model, slow for the agent at the chain's end."""

    async def complete(self, messages, tools=None, **kwargs):
        if messages[0]["content"] == "chain:":
            await asyncio.sleep(30)
        return await super().complete(messages, tools, **kwargs)


async def test_a_cancel_passes_down_a_chain_of_calls():
    """a calls b, which calls c. a's call is cancelled, as A2A's CancelTask
    does: the transport gives b's run up, which cancels b's own call, so c's
    run is cancelled too, and each caller reads that its call was."""
    agents = Agents(model=SlowEnd(chain))
    host = agents.host()
    async with agents.serving:
        await host.start()
        host.submit(Agent("a", "chain:b,c"))
        await until(lambda: agents.transport.stats()["sent"] == 2)
        [(key, task_id)] = [(k, t) for k, t in agents.transport._by_key.items() if k.startswith("a/")]
        await agents.transport.cancel(AgentCall("b", "chain:c", key=key), task_id)
        await until(lambda: len(agents.called) == 2 and "a" in agents.outputs and len(agents.records) == 2)
        await host.stop()
    assert sorted((r.id.split(":")[0], r.status) for r, _ in agents.called.values()) == [
        ("b", "cancelled"),
        ("c", "cancelled"),
    ]
    assert agents.transport.stats()["cancelled"] == 2
    assert sorted((r.callee, r.outcome) for r in agents.records) == [("b", "canceled"), ("c", "canceled")]
    assert agents.answer("a") == "via b: call_agent failed: canceled"


async def test_a_run_given_up_cancels_the_calls_it_sends_after():
    agents = Agents()
    slow_callees(agents, 30.0)
    came = Incoming(caller="z:t1")
    came.give_up()
    assert came.given_up
    async with agents.serving:
        out = await came.context().run(
            agents.runtime.call_agent, agents.tool, "b:t1", "c1", {"agent_id": "c", "message": "hi"}
        )
    assert out.status == "canceled"
    assert agents.transport.stats()["cancelled"] == 1


# --- calls among one host's agents: a group for called runs ---------------------


class Watching(ScriptedTransport):
    """The chain's model. At each turn it notes the most agents live in each of
    ``host``'s groups, as the host counts them, and any moment a group held
    more than its cap. On a count of its own, apart from the host's, it keeps
    the most agents of each group in a model call at once: the batch's, whose
    input is ``top``, and the called runs."""

    def __init__(self, host, top):
        super().__init__(chain, latency_s=0.01)
        self.host = host
        self.top = top
        self.most = {}
        self.over = []
        self.now = {None: 0, "called": 0}
        self.most_in_calls = {None: 0, "called": 0}

    async def complete(self, messages, tools=None, **kwargs):
        for name in (None, *self.host.groups):
            slots = self.host.slots(name)
            self.most[name] = max(self.most.get(name, 0), slots.live)
            if slots.live > slots.cap:
                self.over.append((name, slots))
        group = None if messages[0]["content"] == self.top else "called"
        self.now[group] += 1
        self.most_in_calls[group] = max(self.most_in_calls[group], self.now[group])
        try:
            return await super().complete(messages, tools, **kwargs)
        finally:
            self.now[group] -= 1


class OneHost:
    """One host whose agents call one another, as a server's batch and its
    A2A called runs do: the batch, submitted with input ``top``, has 2 slots
    (the default group), and the called runs, sent to ``group``, 2 more
    ("called")."""

    def __init__(self, top, *, suspend, count_suspended, group="called"):
        self.top = top
        self.host = AgentHost(
            None,
            max_live_agents=2,
            groups={"called": 2},
            count_suspended=count_suspended,
            stagger=None,
            collector=None,
            on_done=lambda r, out: self.ended.append(r),
        )
        self.model = Watching(self.host, top)
        self.transport = InProcessAgents(self.host, group=group)
        self.runtime = ToolRuntime(agents=self.transport)
        self.records = []
        self.runtime.add_listener(self.records.append)
        self.host.runner = LoopRunner(
            self.model,
            [agent_tool(suspend=suspend)],
            runtime=self.runtime,
            store=MemoryStore(),
        )
        self.ended = []

    def batch(self, n=6):
        return [self.host.submit(Agent(f"a{i}", self.top)) for i in range(n)]

    async def ends(self, futures):
        """The batch's results; a test that would wait for good fails."""
        return await asyncio.wait_for(asyncio.gather(*futures), timeout=10)

    async def stop_stuck(self, futures, calls):
        """Stop a host whose agents wait for good, and wait for its ``calls``
        calls to end: the batch never ended before."""
        assert not any(f.done() for f in futures)
        await self.close()
        await until(lambda: len(self.records) == calls)

    async def close(self):
        """Stop the host, unless it has stopped: a test's cleanup."""
        if self.host._session is not None:
            await self.host.stop(drain=False)

    def ends_within_the_caps(self):
        """Every group held its cap at some point and never more, as the host
        counts its agents and on the model's own count."""
        assert self.model.most == {None: 2, "called": 2} and not self.model.over
        assert self.model.most_in_calls == {None: 2, "called": 2}


async def test_chains_of_calls_end_when_suspended_callers_give_back_their_slots():
    """a calls b, which calls c: six such chains in one host. Each caller
    suspends once its call is sent and gives its slot back, so the chains
    end, and no group ever holds more than its cap. The calls fill the
    "called" group, apart from the batch."""
    one = OneHost("chain:b,c", suspend=True, count_suspended=False)
    async with one.host:
        results = await one.ends(one.batch())

    assert [out.messages[-1]["content"] for _, out in results] == ["via b: via c: end"] * 6
    assert all(r.suspensions == 1 for r, _ in results)
    assert one.transport.stats() == {"sent": 12, "repeats": 0, "cancelled": 0, "retained": 12}
    assert sorted({(r.id[0], r.group) for r in one.ended}) == [
        ("a", None),
        ("b", "called"),
        ("c", "called"),
    ]
    one.ends_within_the_caps()
    assert [r.outcome for r in one.records] == ["completed"] * 12


async def test_chains_of_calls_stick_when_suspended_callers_keep_their_slots():
    """The same chains on a host whose suspended agents keep their slots: the
    a's fill the batch's slots and the b's the "called" group while they
    wait, so the c's wait for good."""
    one = OneHost("chain:b,c", suspend=True, count_suspended=True)
    await one.host.start()
    try:
        futures = one.batch()
        await until(lambda: one.transport.stats()["sent"] == 4)
        assert one.host.slots() == Slots(cap=2, live=2, suspended=0, resuming=0, waiting=4)
        assert one.host.slots("called") == Slots(cap=2, live=2, suspended=0, resuming=0, waiting=2)
        await one.stop_stuck(futures, calls=4)
    finally:
        await one.close()


@pytest.mark.parametrize("group", ["called", None], ids=["called-group", "batch-group"])
async def test_held_calls_one_level_deep_need_a_group_for_called_runs(group):
    """Callers that wait for their calls in place fill the batch's slots.
    Their calls end in a group of their own, and wait for good behind the
    batch otherwise. Called runs that wait in place for calls of their own
    are not covered: they hold their group's slots, given back or not."""
    one = OneHost("chain:b", suspend=False, count_suspended=False, group=group)
    await one.host.start()
    try:
        futures = one.batch()
        if group is None:
            await until(lambda: one.transport.stats()["sent"] == 2)
            assert one.host.slots() == Slots(cap=2, live=2, suspended=0, resuming=0, waiting=6)
            await one.stop_stuck(futures, calls=2)
            return
        results = await one.ends(futures)
    finally:
        await one.close()
    assert [out.messages[-1]["content"] for _, out in results] == ["via b: end"] * 6
    assert all(r.suspensions == 0 for r, _ in results)
    one.ends_within_the_caps()


async def test_a_transport_to_a_group_the_host_does_not_have_is_refused():
    """A group the host lacks is refused when the transport is made, and a
    call sent once the host has dropped it is rejected."""
    with pytest.raises(ValueError, match="no group 'called'"):
        InProcessAgents(AgentHost(None), group="called")
    one = OneHost("chain:b", suspend=False, count_suspended=False)
    one.host.groups = {}  # read as the host starts
    async with one.host:
        [(result, out)] = await one.ends(one.batch(1))
    assert out.messages[-1]["content"].startswith("via b: call_agent failed: rejected")
    assert [r.outcome for r in one.records] == ["rejected"]
    assert one.transport.stats()["sent"] == 0


# --- records and admission ------------------------------------------------------


async def test_each_call_ends_in_a_record():
    agents = Agents()
    t0 = time.time()
    await agents.run(Agent("a", "chain:b"))

    [record] = agents.records
    assert isinstance(record, AgentCallRecord)
    assert (record.caller, record.callee, record.hops, record.outcome) == ("a", "b", 0, "completed")
    assert record.ok and record.reply == AgentReply("completed", "end", record.task_id)
    assert record.info.tool == "call_agent" and record.info.call_id == "c1"
    assert record.info.args == {"agent_id": "b", "message": "chain:"}
    assert (
        t0
        <= record.t_commit
        <= record.t_submit
        <= record.t_admit
        <= record.t_send
        <= record.t_end
    )


async def test_calls_are_admitted_by_the_runtime_order():
    class OneAtATime:
        def __init__(self):
            self.slot = asyncio.Semaphore(1)
            self.seen: list[TaskInfo] = []
            self.live = self.most = 0

        async def admit(self, info):
            await self.slot.acquire()
            self.seen.append(info)
            self.live += 1
            self.most = max(self.most, self.live)

        def done(self, info):
            self.live -= 1
            self.slot.release()

    order = OneAtATime()
    agents = Agents(order=order)
    report = await agents.run(*[Agent(f"a{i}", "chain:b") for i in range(5)])

    assert report.finished == 5
    assert order.most == 1 and order.live == 0
    assert {i.tool for i in order.seen} == {"call_agent"}
    assert {i.kwargs["agent_id"] for i in order.seen} == {"b"}
    assert all(r.t_admit is not None for r in agents.records)


async def test_a_call_its_order_refuses_is_not_sent():
    class Budget:
        async def admit(self, info):
            raise RuntimeError("no budget left")

        def done(self, info):
            raise AssertionError("not admitted")

    agents = Agents(order=Budget())
    await agents.run(Agent("a", "chain:b"))

    assert "not sent: refused: RuntimeError: no budget left" in agents.answer("a")
    [record] = agents.records
    assert record.outcome == "refused" and record.t_admit is None
    assert agents.transport.stats()["sent"] == 0


# --- set up, and the trace ------------------------------------------------------


async def test_an_agent_tool_needs_a_transport():
    with pytest.raises(ValueError, match="needs a ToolRuntime with a transport"):
        LoopRunner(ScriptedTransport(chain), [agent_tool()], runtime=ToolRuntime())
    with pytest.raises(ToolSetupError):
        ToolRuntime().call_agent(
            agent_tool(), "a", "c1", {"agent_id": "b", "message": "hi"}
        )
    with pytest.raises(ValueError, match="deadline_s"):
        agent_tool(deadline_s=0)

    class Ask(BaseModel):
        question: str

    with pytest.raises(ValueError, match=r"lacks \['agent_id', 'message'\]"):
        ToolRuntime(agents=InProcessAgents(None)).check(agent_tool(args_schema=Ask))

    class Send(BaseModel):
        agent_id: str
        message: str

    ToolRuntime(agents=InProcessAgents(None)).check(agent_tool(args_schema=Send))
    with pytest.raises(ValueError, match=r"lacks \['conversation'\]"):
        ToolRuntime(agents=InProcessAgents(None)).check(
            agent_tool(args_schema=Send, conversations=True)
        )
    with pytest.raises(ValueError, match="status"):
        AgentReply("done")


async def test_a_callee_the_transport_refuses_is_rejected_and_a_full_host_is_busy():
    agents = Agents()
    agents.transport.accepts = lambda agent_id: agent_id != "secret"
    agents.serving.max_live_agents, agents.serving.max_queued = 1, 0
    slow_callees(agents, 0.3)
    calls = {"agent_id": "b", "message": "hi"}
    async with agents.serving:
        rejected = await agents.runtime.call_agent(
            agents.tool, "a", "c1", {**calls, "agent_id": "secret"}
        )
        first = agents.runtime.call_agent(agents.tool, "a", "c2", calls)
        busy = await agents.runtime.call_agent(agents.tool, "a", "c3", calls)
        assert (await first).ok
    assert rejected.status == "rejected" and rejected.task_id is None
    assert busy.status == "busy"
    lost = await agents.transport.send(AgentCall("b", "hi", key="k9"))
    assert lost.status == "lost"  # the serving host has stopped
    assert [r.outcome for r in agents.records] == ["rejected", "busy", "completed"]


async def test_the_callee_runs_in_the_callers_trace(span_exporter):
    agents = Agents()
    await agents.run(Agent("a", "chain:b"))

    spans = span_exporter.get_finished_spans()
    call = next(s for s in spans if s.name == "execute_tool call_agent")
    assert call.attributes["flowgentic.tool.kind"] == "agent"
    assert call.attributes["flowgentic.tool.callee"] == "b"
    assert call.attributes["flowgentic.tool.hops"] == 0
    assert call.attributes["flowgentic.tool.outcome"] == "completed"
    callee = next(
        s
        for s in spans
        if s.name == "invoke_agent" and s.attributes["gen_ai.agent.id"].startswith("b:")
    )
    assert callee.parent.span_id == call.context.span_id
    assert callee.context.trace_id == call.context.trace_id


async def test_a_transport_that_raises_fails_the_call_and_one_set_up_wrong_fails_the_agent():
    class Broken:
        def __init__(self, error):
            self.error = error

        async def send(self, call):
            raise self.error

        async def fetch(self, call, task_id):
            raise AssertionError("never sent")

        async def cancel(self, call, task_id):
            raise AssertionError("never sent")

    args = {"agent_id": "b", "message": "hi"}
    runtime = ToolRuntime(agents=Broken(ConnectionError("refused by peer")))
    out = await runtime.call_agent(agent_tool(), "a", "c1", args)
    assert out == AgentReply("failed", "ConnectionError: refused by peer")

    tool = agent_tool()
    runtime = ToolRuntime(agents=Broken(ToolSetupError("no client started")))
    runner = LoopRunner(ScriptedTransport(chain), [tool], runtime=runtime)
    host = AgentHost(runner, stagger=FAST)
    report = await host.run([Agent("a", "chain:b")])
    assert report.agents[0].status == "failed"
    assert "ToolSetupError: no client started" in report.agents[0].error


async def test_a_task_past_retention_is_lost_and_never_sent_again():
    agents = Agents()
    agents.transport.retained = 1
    args = {"agent_id": "b", "message": "chain:"}
    async with agents.serving:
        first = await agents.runtime.call_agent(agents.tool, "a", "c1", args)
        await agents.runtime.call_agent(agents.tool, "a", "c2", args)
        runtime = ToolRuntime(agents=agents.transport)
        resumed = await runtime.call_agent(agents.tool, "a", "c1", args, task_id=first.task_id)
        # an ended task is cancelled: nothing happens
        await agents.transport.cancel(AgentCall("b", "chain:", key="a/c2"), agents.records[1].task_id)
    assert first.ok and resumed.status == "lost"
    assert agents.transport.stats()["sent"] == 2
    assert agents.transport.stats()["cancelled"] == 0


async def test_the_runtime_keeps_the_latest_task_id_of_a_call():
    """A transport that sends a call again to a callee that restarted gives it
    a new task id; the record and the call's reply hold the latest."""

    class Restarting:
        async def send(self, call):
            return AgentReply("working", task_id="t1")

        async def fetch(self, call, task_id):
            assert task_id == "t1"
            return AgentReply("completed", "done", "t2")

        async def cancel(self, call, task_id):
            raise AssertionError("not given up")

    runtime = ToolRuntime(agents=Restarting())
    records = []
    runtime.add_listener(records.append)
    out = await runtime.call_agent(agent_tool(), "a", "c1", {"agent_id": "b", "message": "hi"})
    assert out.task_id == "t2" and records[0].task_id == "t2"
    assert (await runtime.sent("a/c1")) == "t2"


async def test_a_transport_that_fails_after_the_send_cancels_the_task():
    """A fetch that raises, as a status read that times out, ends the call;
    the runtime gives it up and cancels the callee's task, so that it does
    not run on for no one."""

    class Flaky:
        def __init__(self, error):
            self.error = error
            self.cancelled = []

        async def send(self, call):
            return AgentReply("working", task_id="t1")

        async def fetch(self, call, task_id):
            raise self.error

        async def cancel(self, call, task_id):
            self.cancelled.append(task_id)

    args = {"agent_id": "b", "message": "hi"}
    for error, status in (
        (TimeoutError("endpoint slow"), "timeout"),
        (ConnectionError("connection lost"), "failed"),
    ):
        transport = Flaky(error)
        runtime = ToolRuntime(agents=transport)
        out = await runtime.call_agent(agent_tool(), "a", "c1", args)
        await until(lambda: runtime.stats()["agent_cancels"] == 1)
        assert out.status == status and out.task_id == "t1"
        assert transport.cancelled == ["t1"]


async def test_a_cancel_that_hangs_holds_no_call_past_its_deadline():
    """At the deadline, the runtime cancels the callee's task in the
    background: the caller reads the timeout at once."""
    release = asyncio.Event()

    class HangingCancel:
        cancels = 0

        async def send(self, call):
            return AgentReply("working", task_id="t1")

        async def fetch(self, call, task_id):
            await asyncio.sleep(3600)

        async def cancel(self, call, task_id):
            self.cancels += 1
            await release.wait()

    transport = HangingCancel()
    runtime = ToolRuntime(agents=transport)
    t = time.monotonic()
    out = await asyncio.wait_for(
        runtime.call_agent(
            agent_tool(deadline_s=0.2), "a", "c1", {"agent_id": "b", "message": "hi"}
        ),
        5.0,
    )
    assert out.status == "timeout" and time.monotonic() - t < 2.0
    await until(lambda: transport.cancels == 1)  # asked, and still out
    assert runtime.stats()["agent_cancels"] == 0
    release.set()
    await until(lambda: runtime.stats()["agent_cancels"] == 1)
