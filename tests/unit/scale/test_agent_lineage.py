"""The lineage of called runs: a called run carries its caller's run id, the
agent id it was called by, its conversation, its hop count and its call's key
into its result, its ``on_done`` and its ``invoke_agent`` span, which joins
its caller's trace; a run that no call started carries none of them. Trace
context written into a transport's dict reads back."""

import asyncio
import sys
from dataclasses import replace

import pytest
from _basics import ScriptedTransport, reply
from opentelemetry import trace

from flowgentic.host import Agent, AgentHost, AgentResult, Finished, Interrupted
from flowgentic.loop import LoopRunner
from flowgentic.store import MemoryStore
from flowgentic.tools import (
    Incoming,
    InProcessAgents,
    ToolRuntime,
    agent_tool,
    incoming,
    read_trace,
    write_trace,
)

LINEAGE = (
    "flowgentic.agent.caller",
    "gen_ai.agent.name",
    "gen_ai.conversation.id",
    "flowgentic.agent.hops",
    "flowgentic.agent.call.key",
)
NONE = (None, None, None, 0, None)


def lineage(result):
    return (
        result.caller,
        result.callee,
        result.conversation,
        result.hops,
        result.call_key,
    )


def on_span(span):
    """The lineage's attributes a span carries."""
    return {k: span.attributes[k] for k in LINEAGE if k in span.attributes}


def chain(messages):
    """An agent whose input is ``chain:b,c``: it calls ``b`` with ``chain:c``,
    and answers ``via b: <b's reply>``; with an empty chain, it answers
    ``end``. One whose input is ``twice:b`` calls ``b`` twice at once."""
    first = messages[0]["content"]
    results = [m for m in messages if m["role"] == "tool"]
    if first.startswith("twice:"):
        callee = first.removeprefix("twice:")
        if results:
            return reply(" + ".join(m["content"] for m in results))
        message = {"agent_id": callee, "message": "chain:"}
        return reply(calls=[("c1", "call_agent", message), ("c2", "call_agent", message)])
    rest = first.removeprefix("chain:")
    if results:
        return reply(f"via {rest.split(',')[0]}: {results[-1]['content']}")
    if not rest:
        return reply("end")
    callee, _, after = rest.partition(",")
    return reply(
        calls=[("c1", "call_agent", {"agent_id": callee, "message": f"chain:{after}"})]
    )


class InConversation(InProcessAgents):
    """Sends each call in a conversation with its callee, as a transport that
    carries A2A's context id does."""

    async def send(self, call):
        return await super().send(replace(call, conversation=f"talk-{call.agent_id}"))


class OneHost:
    """One host whose agents call one another, as a server's batch and its
    called runs do: callers suspend and give back their slots, and called
    runs have a group of their own."""

    def __init__(self):
        self.ended = {}
        self.host = AgentHost(
            None,
            max_live_agents=2,
            groups={"called": 2},
            count_suspended=False,
            stagger=None,
            collector=None,
            on_done=lambda r, out: self.ended.__setitem__(r.id, r),
        )
        self.transport = InConversation(self.host, group="called")
        self.runtime = ToolRuntime(agents=self.transport)
        self.records = []
        self.runtime.add_listener(self.records.append)
        self.host.runner = LoopRunner(
            ScriptedTransport(chain),
            [agent_tool(suspend=True)],
            runtime=self.runtime,
            store=MemoryStore(),
        )

    def runs_of(self, agent_id):
        """The results of the runs of ``agent_id`` that calls started."""
        return [r for r in self.ended.values() if r.id.startswith(f"{agent_id}:")]


def runs(spans):
    """The ``invoke_agent`` spans, by agent id."""
    return {s.attributes["gen_ai.agent.id"]: s for s in spans if s.name == "invoke_agent"}


def parent_of(span, spans):
    return next(s for s in spans if s.context.span_id == span.parent.span_id)


def ancestors(span, spans):
    """The span ids above ``span``, nearest first."""
    out = []
    while span.parent is not None:
        out.append(span.parent.span_id)
        span = parent_of(span, spans)
    return out


async def test_a_chain_of_calls_carries_its_lineage(span_exporter):
    """a calls b, which calls c, in one host. Each called run's result, as
    on_done and its future receive it, and its span name its caller's run,
    the agent it was called as, its conversation, its hop count and its
    call's key, which match its caller's call record; the whole chain is one
    trace."""
    one = OneHost()
    async with one.host:
        result, out = await asyncio.wait_for(
            one.host.submit(Agent("a", "chain:b,c")), timeout=10
        )

    assert out.messages[-1]["content"] == "via b: via c: end"
    a, [b], [c] = one.ended["a"], one.runs_of("b"), one.runs_of("c")
    a_b, b_c = sorted(one.records, key=lambda r: r.hops)
    assert result is a
    assert lineage(a) == NONE
    assert lineage(b) == ("a", "b", "talk-b", 0, a_b.info.key)
    assert lineage(c) == (b.id, "c", "talk-c", 1, b_c.info.key)
    assert (b.group, c.group) == ("called", "called")
    # Each call's record and the run it started agree.
    for record, run in ((a_b, b), (b_c, c)):
        assert (record.caller, record.callee, record.hops) == (run.caller, run.callee, run.hops)
        assert run.id == f"{run.callee}:{record.task_id}"

    spans = span_exporter.get_finished_spans()
    by_id = runs(spans)
    assert on_span(by_id["a"]) == {}
    for run in (b, c):
        span = by_id[run.id]
        assert [span.attributes[k] for k in LINEAGE] == list(lineage(run))
        # Under its caller's call, which is under its caller's run.
        call = parent_of(span, spans)
        assert call.name == "execute_tool call_agent"
        assert call.attributes["flowgentic.tool.hops"] == run.hops
        assert by_id[run.caller].context.span_id in ancestors(call, spans)
    assert {s.context.trace_id for s in spans} == {by_id["a"].context.trace_id}


async def test_two_calls_to_one_agent_join_their_records_by_key():
    """a calls b twice at once: the two runs share their caller, callee,
    conversation and hop count, and each joins its own call record by the
    call's key."""
    one = OneHost()
    async with one.host:
        _, out = await asyncio.wait_for(one.host.submit(Agent("a", "twice:b")), timeout=10)

    assert out.messages[-1]["content"] == "end + end"
    bs = one.runs_of("b")
    assert len(bs) == 2
    assert {lineage(b)[:4] for b in bs} == {("a", "b", "talk-b", 0)}
    by_key = {r.info.key: r for r in one.records}
    assert len(by_key) == 2
    assert sorted(by_key) == sorted(b.call_key for b in bs)
    for b in bs:
        assert b.id == f"b:{by_key[b.call_key].task_id}"


async def test_a_run_that_no_call_started_has_no_lineage(span_exporter):
    """Runs that nobody called, submitted or run, get None and 0, and spans
    without the lineage's attributes."""
    one = OneHost()
    async with one.host:
        submitted, _ = await one.host.submit(Agent("a", "chain:"))
    report = await AgentHost(one.host.runner, stagger=None, collector=None).run(
        [Agent("x", "chain:")]
    )

    [ran] = report.agents
    assert lineage(submitted) == lineage(ran) == lineage(AgentResult("y")) == NONE
    by_id = runs(span_exporter.get_finished_spans())
    assert set(by_id) == {"a", "x"}
    assert [on_span(span) for span in by_id.values()] == [{}, {}]


async def test_the_trace_helpers_round_trip_a_carrier(span_exporter):
    """write_trace writes the current trace context into a new dict, or into
    the transport's own, replacing what it held, and read_trace gives it
    back, from the dict or its pairs: a span started in it is a child of the
    writer's span, whatever span is current where it is read. A carrier with
    no trace context, or with none readable, starts a trace of its own; with
    no span current, nothing is written."""
    tracer = trace.get_tracer("test")
    metadata = {"other": "kept", "traceparent": "stale"}
    with tracer.start_as_current_span("send") as send:
        carrier = write_trace()
        assert write_trace(metadata) is metadata
    assert "traceparent" in carrier
    assert metadata == {"other": "kept", **carrier}
    assert write_trace() == {}
    assert write_trace(metadata) == {"other": "kept"}  # no span: no stale context

    served = []
    with tracer.start_as_current_span("elsewhere") as elsewhere:
        for readable in (carrier, list(carrier.items())):
            with tracer.start_as_current_span("serve", context=read_trace(readable)) as serve:
                served.append(serve)
        for unreadable in ({}, {"traceparent": 7}, {"traceparent": "not one"}):
            with tracer.start_as_current_span("alone", context=read_trace(unreadable)) as alone:
                pass
            assert alone.parent is None
            assert alone.context.trace_id not in {
                elsewhere.get_span_context().trace_id,
                send.get_span_context().trace_id,
            }
    assert len(served) == 2
    for serve in served:
        assert serve.parent.span_id == send.get_span_context().span_id
        assert serve.context.trace_id == send.get_span_context().trace_id


class Serving:
    """A runner whose agent ``delegate`` submits ``d`` to its own host and
    returns its result; ``fail`` fails, ``ask`` asks a question; any other
    agent returns the call it reads with ``incoming()``."""

    def __init__(self):
        self.host = None

    async def start(self, agent):
        if agent.input == "delegate":
            return Finished(await self.host.submit(Agent("d", "work")))
        if agent.input == "fail":
            raise RuntimeError("it broke")
        if agent.input == "ask":
            return Interrupted(("which one?",))
        return Finished(incoming())

    async def resume(self, agent, done):  # pragma: no cover - never suspends
        raise AssertionError


def serving_host():
    serving = Serving()
    host = AgentHost(serving, stagger=None, collector=None)
    serving.host = host
    return host


async def test_a_run_served_from_a_transports_own_message_carries_its_lineage(
    span_exporter,
):
    """A transport across processes writes the trace context into its own
    message and builds Incoming from what the message carries, as A2A's
    agent id, context id, message id and metadata. The run it serves takes
    the lineage, and its span joins the sender's trace. An agent that run
    submits itself reads the same call, for its own calls, but is not a
    called run."""
    tracer = trace.get_tracer("test")
    with tracer.start_as_current_span("send") as send:
        message = {
            "agent_id": "b",
            "context_id": "talk-1",
            "message_id": "m-1",
            "caller": "a",
            "hops": 2,
            "trace": write_trace(),
        }

    host = serving_host()
    came = Incoming(
        caller=message["caller"],
        hops=message["hops"],
        trace=message["trace"],
        agent_id=message["agent_id"],
        conversation=message["context_id"],
        key=message["message_id"],
    )
    async with host:
        b, (d, d_read) = await came.context().run(host.submit, Agent("b:t1", "delegate"))
        # The serving side may submit the same run again for the same call.
        again, _ = await came.context().run(host.submit, Agent("b:t1", "work"))

    assert lineage(b) == lineage(again) == ("a", "b", "talk-1", 2, "m-1")
    assert lineage(d) == NONE
    assert d_read is came  # its own calls carry the call's hops, deadline and give-up
    by_id = runs(span_exporter.get_finished_spans())
    assert [by_id["b:t1"].attributes[k] for k in LINEAGE] == ["a", "b", "talk-1", 2, "m-1"]
    assert by_id["b:t1"].parent.span_id == send.get_span_context().span_id
    assert on_span(by_id["d"]) == {}


async def test_a_call_that_carries_no_caller_nor_conversation(span_exporter, caplog):
    """A transport that names the agent but carries no caller, conversation
    or key, or empty ones, as an A2A client of another kind: the run's callee
    is the agent the call named, whatever its run id, and its span carries
    only what the call carried, with no warning for the rest."""
    host = serving_host()
    came = Incoming(caller="", agent_id="b", conversation="", key="")
    async with host:
        result, _ = await came.context().run(host.submit, Agent("run-7", "work"))

    assert lineage(result) == (None, "b", None, 0, None)
    span = runs(span_exporter.get_finished_spans())["run-7"]
    assert on_span(span) == {"gen_ai.agent.name": "b", "flowgentic.agent.hops": 0}
    assert not [r for r in caplog.records if r.name.startswith("opentelemetry")]


async def test_a_call_that_carries_only_its_hop_count(span_exporter):
    """A call that carries a hop count and nothing else is still a call: its
    run's span carries the count."""
    host = serving_host()
    async with host:
        result, _ = await Incoming(hops=2).context().run(host.submit, Agent("run-8", "work"))

    assert lineage(result) == (None, None, None, 2, None)
    span = runs(span_exporter.get_finished_spans())["run-8"]
    assert on_span(span) == {"flowgentic.agent.hops": 2}


async def test_called_runs_that_fail_or_ask_keep_their_lineage(span_exporter):
    host = serving_host()
    failing = Incoming(caller="a", hops=1, agent_id="b", conversation="t1", key="m-1")
    asking = Incoming(caller="a", hops=1, agent_id="c", conversation="t2", key="m-2")
    async with host:
        failed, _ = await failing.context().run(host.submit, Agent("b:1", "fail"))
        asked, _ = await asking.context().run(host.submit, Agent("c:1", "ask"))

    assert (failed.status, failed.error) == ("failed", "RuntimeError: it broke")
    assert (asked.status, asked.interrupts) == ("interrupted", ("which one?",))
    assert lineage(failed) == ("a", "b", "t1", 1, "m-1")
    assert lineage(asked) == ("a", "c", "t2", 1, "m-2")
    by_id = runs(span_exporter.get_finished_spans())
    assert [by_id["b:1"].attributes[k] for k in LINEAGE] == list(lineage(failed))
    assert [by_id["c:1"].attributes[k] for k in LINEAGE] == list(lineage(asked))


@pytest.mark.skipif(sys.version_info < (3, 12), reason="eager tasks need Python 3.12")
async def test_the_lineage_is_on_the_span_of_a_run_started_eagerly(span_exporter):
    """Under an eager task factory, a run's task takes its first step, and
    opens its span, inside create_task: its lineage is there already."""
    loop = asyncio.get_running_loop()
    before = loop.get_task_factory()
    loop.set_task_factory(asyncio.eager_task_factory)
    try:
        host = serving_host()
        came = Incoming(caller="a", hops=1, agent_id="b", conversation="t", key="m-1")
        async with host:
            result, _ = await came.context().run(host.submit, Agent("b:1", "work"))
    finally:
        loop.set_task_factory(before)

    assert lineage(result) == ("a", "b", "t", 1, "m-1")
    span = runs(span_exporter.get_finished_spans())["b:1"]
    assert [span.attributes[k] for k in LINEAGE] == list(lineage(result))


def test_incoming_checks_what_a_transport_gives_it():
    """A hop count is an int of 0 or more; the ids are strings, an empty one
    being None; the trace is kept as a dict, from pairs too."""
    for hops in ("2", -1, True, 1.0, None):
        with pytest.raises(ValueError, match="hops"):
            Incoming(hops=hops)
    for name in ("caller", "agent_id", "conversation", "key"):
        with pytest.raises(TypeError, match=name):
            Incoming(**{name: 5})
        assert getattr(Incoming(**{name: ""}), name) is None
    assert Incoming(trace=None).trace == {}
    assert Incoming(trace=[("traceparent", "00-x")]).trace == {"traceparent": "00-x"}
    assert Incoming("a:t", 3, None, {}, "b", "talk", "m-1") == Incoming(
        caller="a:t", hops=3, agent_id="b", conversation="talk", key="m-1"
    )


class Waits:
    """A runner whose agents wait until the test lets them end."""

    def __init__(self):
        self.go = asyncio.Event()

    async def start(self, agent):
        await self.go.wait()
        return Finished(None)

    async def resume(self, agent, done):  # pragma: no cover - never suspends
        raise AssertionError


async def test_a_called_run_withdrawn_before_it_starts_keeps_its_lineage():
    """A called run still waiting for a slot when its host stops ends as
    cancelled, with its lineage."""
    host = AgentHost(Waits(), max_live_agents=1, stagger=None, collector=None)
    await host.start()
    try:
        host.submit(Agent("first", None))
        came = Incoming(caller="a", hops=1, agent_id="b", conversation="talk-1", key="m-1")
        future = came.context().run(host.submit, Agent("b:t1", None))
        await asyncio.sleep(0)
    finally:
        await host.stop(drain=False)

    result, _ = await future
    assert result.status == "cancelled" and result.t_start == 0.0
    assert lineage(result) == ("a", "b", "talk-1", 1, "m-1")


async def test_a_called_run_cancelled_before_its_first_step_keeps_its_lineage():
    """A called run that has its slot, but has not run yet, when its host
    stops ends as cancelled, with its lineage."""
    host = AgentHost(Waits(), max_live_agents=2, stagger=None, collector=None)
    await host.start()
    try:
        came = Incoming(caller="a", hops=1, agent_id="b", conversation="talk-1", key="m-1")
        future = came.context().run(host.submit, Agent("b:t1", None))
        await asyncio.sleep(0)
        assert host.slots().live == 1  # admitted: its task exists, not yet run
    finally:
        await host.stop(drain=False)

    result, _ = await future
    assert result.status == "cancelled" and result.t_start == 0.0
    assert lineage(result) == ("a", "b", "talk-1", 1, "m-1")


async def test_a_chain_through_langgraph_callers_and_callees(span_exporter):
    """g, a LangGraph agent nobody called, calls b on the loop, which calls c,
    a LangGraph agent, which calls d on the loop: each called run names its
    caller's run, its agent, its hop count and its call's key, in one
    trace."""
    from _support import Scripted, calls_then_answer, react_graph
    from langchain_core.messages import HumanMessage

    from flowgentic.langgraph import GraphRunner, KeyValueSaver, bind_tools

    ended = {}

    def keep(result, output):
        ended[result.id] = result

    loop_host = AgentHost(None, stagger=None, collector=None, on_done=keep)
    graph_host = AgentHost(None, stagger=None, collector=None, on_done=keep)
    to_loop = InProcessAgents(loop_host)
    to_graph = InProcessAgents(
        graph_host, input=lambda call: {"messages": [HumanMessage(call.message)]}
    )
    records = []

    def runtime(transport):
        runtime = ToolRuntime(agents=transport)
        runtime.add_listener(records.append)
        return runtime

    def on_loop(messages):  # b calls c; d answers
        if messages[0]["content"] != "to-c":
            return reply("d-end")
        results = [m for m in messages if m["role"] == "tool"]
        if results:
            return reply(f"b<{results[-1]['content']}>")
        return reply(calls=[("x1", "call_agent", {"agent_id": "c", "message": "to-d"})])

    loop_host.runner = LoopRunner(
        ScriptedTransport(on_loop),
        [agent_tool(suspend=True)],
        runtime=runtime(to_graph),
        store=MemoryStore(),
    )

    def graph(callee, message, transport):
        script = calls_then_answer(("call_agent", {"agent_id": callee, "message": message}))
        return react_graph(
            Scripted(script=script),
            bind_tools(runtime(transport), [agent_tool(suspend=True)]),
            KeyValueSaver(MemoryStore()),
        )

    graph_host.runner = GraphRunner(graph("d", "end", to_loop))
    top = AgentHost(
        GraphRunner(graph("b", "to-c", to_loop)), stagger=None, collector=None, on_done=keep
    )
    async with loop_host, graph_host:
        report = await asyncio.wait_for(
            top.run([Agent("g", {"messages": [HumanMessage("go")]})]), timeout=20
        )

    assert report.finished == 1
    key = {r.callee: r.info.key for r in records}
    [b] = [r for r in ended.values() if r.id.startswith("b:")]
    [c] = [r for r in ended.values() if r.id.startswith("c:")]
    [d] = [r for r in ended.values() if r.id.startswith("d:")]
    assert lineage(ended["g"]) == NONE
    assert lineage(b) == ("g", "b", None, 0, key["b"])
    assert lineage(c) == (b.id, "c", None, 1, key["c"])
    assert lineage(d) == (c.id, "d", None, 2, key["d"])
    by_id = runs(span_exporter.get_finished_spans())
    for run in (b, c, d):
        assert on_span(by_id[run.id]) == {
            k: v for k, v in zip(LINEAGE, lineage(run), strict=True) if v is not None
        }
    assert len({s.context.trace_id for s in by_id.values()}) == 1
