"""The lineage of called runs: a called run carries its caller's run id, the
agent id it was called by, its conversation and its hop count into its
result, its ``on_done`` and its ``invoke_agent`` span, which joins its
caller's trace; a run that no call started carries none of them. Trace
context written into a transport's dict reads back."""

import asyncio
from dataclasses import replace

from _basics import ScriptedTransport, reply
from opentelemetry import trace

from flowgentic.host import Agent, AgentHost, AgentResult, Finished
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
)


def lineage(result):
	return (result.caller, result.callee, result.conversation, result.hops)


def chain(messages):
	"""An agent whose input is ``chain:b,c``: it calls ``b`` with ``chain:c``,
	and answers ``via b: <b's reply>``; with an empty chain, it answers
	``end``."""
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

	def run_of(self, agent_id):
		"""The result of the one run of ``agent_id`` that a call started."""
		[result] = [r for r in self.ended.values() if r.id.startswith(f"{agent_id}:")]
		return result


def runs(spans):
	"""The ``invoke_agent`` spans, by agent id."""
	return {
		s.attributes["gen_ai.agent.id"]: s for s in spans if s.name == "invoke_agent"
	}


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
	the agent it was called as, its conversation and its hop count, which
	match its caller's call record; the whole chain is one trace."""
	one = OneHost()
	async with one.host:
		result, out = await asyncio.wait_for(
			one.host.submit(Agent("a", "chain:b,c")), timeout=10
		)

	assert out.messages[-1]["content"] == "via b: via c: end"
	a, b, c = one.ended["a"], one.run_of("b"), one.run_of("c")
	assert result is a
	assert lineage(a) == (None, None, None, 0)
	assert lineage(b) == ("a", "b", "talk-b", 0)
	assert lineage(c) == (b.id, "c", "talk-c", 1)
	assert (b.group, c.group) == ("called", "called")
	# Each call's record and the run it started agree.
	a_b, b_c = sorted(one.records, key=lambda r: r.hops)
	assert (a_b.caller, a_b.callee, a_b.hops) == (b.caller, b.callee, b.hops)
	assert (b_c.caller, b_c.callee, b_c.hops) == (c.caller, c.callee, c.hops)
	assert (b.id, c.id) == (f"b:{a_b.task_id}", f"c:{b_c.task_id}")

	spans = span_exporter.get_finished_spans()
	by_id = runs(spans)
	assert not set(LINEAGE) & set(by_id["a"].attributes)
	for run in (b, c):
		span = by_id[run.id]
		assert [span.attributes[k] for k in LINEAGE] == list(lineage(run))
		# Under its caller's call, which is under its caller's run.
		call = parent_of(span, spans)
		assert call.name == "execute_tool call_agent"
		assert call.attributes["flowgentic.tool.hops"] == run.hops
		assert by_id[run.caller].context.span_id in ancestors(call, spans)
	assert {s.context.trace_id for s in spans} == {by_id["a"].context.trace_id}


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
	assert (
		lineage(submitted)
		== lineage(ran)
		== lineage(AgentResult("y"))
		== (None, None, None, 0)
	)
	by_id = runs(span_exporter.get_finished_spans())
	assert set(by_id) == {"a", "x"}
	assert not any(set(LINEAGE) & set(span.attributes) for span in by_id.values())


async def test_the_trace_helpers_round_trip_a_carrier(span_exporter):
	"""write_trace writes the current trace context into a new dict, or into
	the transport's own, replacing what it held, and read_trace gives it
	back: a span started in it is a child of the writer's span, whatever
	span is current where it is read. A carrier with no trace context, or
	with none readable, starts a trace of its own; with no span current,
	nothing is written."""
	tracer = trace.get_tracer("test")
	metadata = {"other": "kept", "traceparent": "stale"}
	with tracer.start_as_current_span("send") as send:
		carrier = write_trace()
		assert write_trace(metadata) is metadata
	assert "traceparent" in carrier
	assert metadata == {"other": "kept", **carrier}
	assert write_trace() == {}
	assert write_trace(metadata) == {"other": "kept"}  # no span: no stale context

	with tracer.start_as_current_span("elsewhere") as elsewhere:
		with tracer.start_as_current_span(
			"serve", context=read_trace(carrier)
		) as serve:
			pass
		for unreadable in ({}, {"traceparent": 7}, {"traceparent": "not one"}):
			with tracer.start_as_current_span(
				"alone", context=read_trace(unreadable)
			) as alone:
				pass
			assert alone.parent is None
			assert alone.context.trace_id not in {
				elsewhere.get_span_context().trace_id,
				send.get_span_context().trace_id,
			}
	assert serve.parent.span_id == send.get_span_context().span_id
	assert serve.context.trace_id == send.get_span_context().trace_id


class Serving:
	"""A runner whose agent ``delegate`` submits ``d`` to its own host and
	returns its result; any other agent returns the call it reads with
	``incoming()``."""

	def __init__(self):
		self.host = None

	async def start(self, agent):
		if agent.input == "delegate":
			return Finished(await self.host.submit(Agent("d", "work")))
		return Finished(incoming())

	async def resume(self, agent, done):  # pragma: no cover - never suspends
		raise AssertionError


async def test_a_run_served_from_a_transports_own_message_carries_its_lineage(
	span_exporter,
):
	"""A transport across processes writes the trace context into its own
	message and builds Incoming from what the message carries, as A2A's
	agent id, context id and metadata. The run it serves takes the lineage,
	and its span joins the sender's trace. An agent that run submits itself
	reads the same call, for its own calls, but is not a called run."""
	tracer = trace.get_tracer("test")
	with tracer.start_as_current_span("send") as send:
		message = {"agent_id": "b", "context_id": "talk-1", "caller": "a", "hops": 2}
		message["trace"] = write_trace()

	serving = Serving()
	host = AgentHost(serving, stagger=None, collector=None)
	serving.host = host
	came = Incoming(
		caller=message["caller"],
		hops=message["hops"],
		trace=message["trace"],
		agent_id=message["agent_id"],
		conversation=message["context_id"],
	)
	async with host:
		b, (d, d_read) = await came.context().run(
			host.submit, Agent("b:t1", "delegate")
		)
		# The serving side may submit the same run again for the same call.
		again, _ = await came.context().run(host.submit, Agent("b:t1", "work"))

	assert lineage(b) == lineage(again) == ("a", "b", "talk-1", 2)
	assert lineage(d) == (None, None, None, 0)
	assert d_read is came  # its own calls carry the call's hops, deadline and give-up
	by_id = runs(span_exporter.get_finished_spans())
	assert [by_id["b:t1"].attributes[k] for k in LINEAGE] == ["a", "b", "talk-1", 2]
	assert by_id["b:t1"].parent.span_id == send.get_span_context().span_id
	assert not set(LINEAGE) & set(by_id["d"].attributes)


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
		came = Incoming(caller="a", hops=1, agent_id="b", conversation="talk-1")
		future = came.context().run(host.submit, Agent("b:t1", None))
		await asyncio.sleep(0)
	finally:
		await host.stop(drain=False)

	result, _ = await future
	assert result.status == "cancelled" and result.t_start == 0.0
	assert lineage(result) == ("a", "b", "talk-1", 1)


async def test_a_called_run_cancelled_before_its_first_step_keeps_its_lineage():
	"""A called run that has its slot, but has not run yet, when its host
	stops ends as cancelled, with its lineage."""
	host = AgentHost(Waits(), max_live_agents=2, stagger=None, collector=None)
	await host.start()
	try:
		came = Incoming(caller="a", hops=1, agent_id="b", conversation="talk-1")
		future = came.context().run(host.submit, Agent("b:t1", None))
		await asyncio.sleep(0)
		assert host.slots().live == 1  # admitted: its task exists, not yet run
	finally:
		await host.stop(drain=False)

	result, _ = await future
	assert result.status == "cancelled" and result.t_start == 0.0
	assert lineage(result) == ("a", "b", "talk-1", 1)


async def test_a_call_that_carries_no_caller_nor_conversation(span_exporter, caplog):
	"""A transport that names the agent but carries no caller and no
	conversation, as an A2A client of another kind: the run has a callee and
	no caller, and its span only the attributes the call carried, with no
	warning for the others."""
	serving = Serving()
	host = AgentHost(serving, stagger=None, collector=None)
	serving.host = host
	async with host:
		result, _ = (
			await Incoming(agent_id="b")
			.context()
			.run(host.submit, Agent("b:t1", "work"))
		)

	assert lineage(result) == (None, "b", None, 0)
	span = runs(span_exporter.get_finished_spans())["b:t1"]
	assert {k: span.attributes[k] for k in LINEAGE if k in span.attributes} == {
		"gen_ai.agent.name": "b",
		"flowgentic.agent.hops": 0,
	}
	assert not [r for r in caplog.records if r.name.startswith("opentelemetry")]
