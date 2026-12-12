"""A2AAgents: Flowgentic's agent tools calling other agents over A2A, through
a2a-hpc's client, to Flowgentic agents behind a real loopback endpoint: keys
and repeats, held and suspended calls, fetches from another process, deadlines
and cancels, what a call carries down a chain, and how replies read."""

from __future__ import annotations

import asyncio
import contextlib
from functools import partial

import pytest
from _basics import FAST, ScriptedTransport, reply, until
from _loopback import Later, a2a_api, loopback

api = a2a_api()  # skips the module without a2a-hpc

from flowgentic.a2a import DEADLINE_PASSED, A2AAgents, FlowgenticAgents  # noqa: E402
from flowgentic.host import Agent, AgentHost, Stagger, Suspended  # noqa: E402
from flowgentic.loop import LoopRunner  # noqa: E402
from flowgentic.store import MemoryStore  # noqa: E402
from flowgentic.tools import (  # noqa: E402
	AgentCall,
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
	"""Agents that call each other over A2A in one process: a host for the
	agents a test starts, and a serving host, behind a loopback endpoint, for
	the called runs; one runtime and one runner for both, whose transport is
	``A2AAgents`` over one a2a-hpc client."""

	def __init__(
		self, *, suspend=False, deadline_s=None, max_hops=8, script=chain, model=None,
		latency_s=0.0, client=None, conversations=False, adapter=None, **serving,
	):
		self.client = client or Later()
		self.transport = A2AAgents(self.client, conversations=conversations)
		self.tool = agent_tool(suspend=suspend, deadline_s=deadline_s)
		self.model = model or ScriptedTransport(script, latency_s=latency_s)
		self.store = Recording()
		self.runtime = ToolRuntime(agents=self.transport, max_hops=max_hops)
		self.records = []
		self.runtime.add_listener(self.records.append)
		self.runner = LoopRunner(
			self.model, [self.tool], runtime=self.runtime, store=self.store
		)
		self.called = {}
		serving.setdefault("stagger", SERVE)
		self.serving = AgentHost(
			self.runner,
			collector=None,
			on_done=lambda r, out: self.called.__setitem__(r.id, (r, out)),
			**serving,
		)
		self.agents = FlowgenticAgents(self.serving, **(adapter or {}))
		self.outputs = {}

	@contextlib.asynccontextmanager
	async def serve(self):
		async with loopback(self.agents) as (ep, client):
			if isinstance(self.client, Later):
				self.client.client = client
			self.ep, self.a2a = ep, client
			yield self

	def host(self):
		return AgentHost(
			self.runner,
			stagger=FAST,
			on_done=lambda r, out: self.outputs.__setitem__(r.id, out),
		)

	async def run(self, *agents):
		async with self.serve():
			return await self.host().run(list(agents))

	def answer(self, agent_id):
		return self.outputs[agent_id].messages[-1]["content"]

	def callee_runs(self):
		return sorted((r.id.split(":")[0], r.status) for r, _ in self.called.values())


def slow_callees(agents, seconds):
	"""Make the serving host's called runs take ``seconds`` to answer."""
	slow = ScriptedTransport(lambda messages: reply("too late"), latency_s=seconds)
	agents.serving.runner = LoopRunner(
		slow, [], runtime=agents.runtime, store=agents.store
	)


# --- held and suspended calls, keys ------------------------------------------------


async def test_a_held_call_waits_and_reads_the_reply():
	agents = Agents()
	report = await agents.run(Agent("a", "chain:b"))

	assert report.finished == 1
	assert agents.answer("a") == "via b: end"
	assert agents.runner.suspensions == 0
	assert agents.transport.stats()["sent"] == 1
	[(result, _)] = agents.called.values()
	[record] = agents.records
	assert result.id.startswith(f"b:{record.task_id}:")
	assert (result.caller, result.callee, result.hops) == ("a", "b", 0)
	assert result.call_key == record.info.key
	assert record.outcome == "completed" and record.task_id.startswith("e0.")


async def test_a_suspended_call_saves_its_task_id_and_is_sent_once():
	agents = Agents(suspend=True, latency_s=0.2)  # replies come after the send
	report = await agents.run(Agent("a", "chain:b"), Agent("x", "chain:y"))

	assert report.finished == 2
	assert agents.answer("a") == "via b: end"
	assert agents.answer("x") == "via y: end"
	assert agents.runner.suspensions == 2
	assert agents.transport.stats()["sent"] == 2  # one message per call
	assert agents.runtime.stats()["agent_repeats"] == 2  # each resume found its call
	saved = dict(agents.store.puts)["loop/a"]
	[(key, call)] = saved["agent_tasks"].items()
	record = next(r for r in agents.records if r.caller == "a")
	assert key == record.info.key and call["task_id"] == record.task_id
	assert len(agents.called) == 2  # one run per call


async def test_send_returns_once_the_endpoint_has_the_task():
	"""``send`` returns ``working`` with the task's id, the same again for the
	same key, and the reply once the call has ended; ``fetch`` waits for it."""
	agents = Agents(latency_s=0.3)
	call = AgentCall("b", "chain:", key="a/c1")
	async with agents.serve():
		first = await agents.transport.send(call)
		again = await agents.transport.send(call)
		done = await agents.transport.fetch(call, first.task_id)
		after = await agents.transport.send(call)
	assert first.status == again.status == "working"
	assert again.task_id == first.task_id and first.task_id.startswith("e0.")
	assert done.status == "completed" and done.text == "end"
	assert done.task_id == first.task_id
	assert done.conversation is None  # the transport was not told callees keep them
	assert after == done
	assert agents.transport.stats() == {
		"sent": 1,
		"repeats": 2,
		"attached": 0,
		"cancelled": 0,
		"out": 0,
	}
	assert len(agents.called) == 1


async def test_a_resume_in_another_process_fetches_by_task_id():
	"""A transport of its own, as in another process: an ended task's reply
	comes from GetTask; a running one is sent again under its key, which the
	endpoint answers with that task (a2a-hpc's repeats), so it never runs
	twice; one the endpoint does not keep, or that no endpoint of the table
	owns, is lost."""
	agents = Agents(latency_s=0.5)
	ended = AgentCall("b", "chain:", key="a/c1")
	running = AgentCall("b", "chain:", key="a/c2")
	async with agents.serve():
		other = A2AAgents(agents.a2a)
		sent = await agents.transport.send(ended)
		done = await agents.transport.fetch(ended, sent.task_id)
		assert await other.fetch(ended, sent.task_id) == done

		sent = await agents.transport.send(running)
		attached = await other.fetch(running, sent.task_id)
		assert attached.status == "completed" and attached.task_id == sent.task_id

		gone = await other.fetch(AgentCall("b", "x", key="k"), "e0." + "f" * 32)
		nowhere = await other.fetch(AgentCall("b", "x", key="k"), "e9." + "f" * 32)
	assert (gone.status, nowhere.status) == ("lost", "lost")
	assert other.stats()["sent"] == 0 and other.stats()["attached"] == 1
	assert len(agents.called) == 2  # the attached call ran once


async def test_the_latest_task_id_is_kept():
	"""A resubmission to an endpoint that restarted gives the call a new task:
	``on_task`` fires again, and the reply names the latest."""

	class Resubmitted(Later):
		async def call(self, *args, on_task, **kwargs):
			on_task("e0." + "0" * 32)  # the task on the endpoint before it restarted
			return await self.client.call(*args, on_task=on_task, **kwargs)

	agents = Agents(latency_s=0.2, client=Resubmitted())
	call = AgentCall("b", "chain:", key="a/c1")
	async with agents.serve():
		first = await agents.transport.send(call)
		done = await agents.transport.fetch(call, first.task_id)
	assert first.task_id == "e0." + "0" * 32
	assert done.status == "completed" and done.task_id != first.task_id
	assert agents.transport._out["a/c1"].task_id == done.task_id


# --- what a call carries ----------------------------------------------------------------


async def test_a_call_carries_its_caller_hops_trace_and_deadline():
	seen = {}

	def script(messages):
		seen[messages[0]["content"]] = incoming()
		return reply("end")

	agents = Agents(script=script, conversations=True)
	trace = {"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"}
	call = AgentCall(
		"b", "hi", key="top/c1", caller="top:t1", hops=2, deadline_s=20.0, trace=trace,
		conversation="conv-1",
	)
	async with agents.serve():
		sent = await agents.transport.send(call)
		done = await agents.transport.fetch(call, sent.task_id)
		loop_now = asyncio.get_running_loop().time()
	came = seen["hi"]
	assert (came.caller, came.hops, came.trace) == ("top:t1", 2, trace)
	assert (came.agent_id, came.key, came.conversation) == ("b", "top/c1", "conv-1")
	assert 0 < came.deadline - loop_now <= 20.0
	assert done.conversation == "conv-1"


async def test_a_chain_of_calls_passes_on_hops_and_what_is_left_of_its_deadline():
	agents = Agents(deadline_s=30.0)
	report = await agents.run(Agent("a", "chain:b,c"))

	assert report.finished == 1
	assert agents.answer("a") == "via b: via c: end"
	a_b = next(r for r in agents.records if r.callee == "b")
	b_c = next(r for r in agents.records if r.callee == "c")
	assert (a_b.hops, b_c.hops) == (0, 1)
	assert b_c.caller.startswith("b:")  # the caller's run id
	# b's call has what is left of a's deadline. a2a-hpc sends the time left
	# rounded to the millisecond, and does not subtract transit: a callee's
	# deadline is a little late, never early, so b's may outlast a's by that.
	assert 0 < b_c.deadline_s < a_b.deadline_s + 0.001
	assert a_b.deadline_s <= 30.0
	c_run = next(r for r, _ in agents.called.values() if r.id.startswith("c:"))
	assert c_run.caller == b_c.caller and c_run.hops == 1


async def test_the_hop_limit_holds_across_endpoints():
	agents = Agents(max_hops=1)
	report = await agents.run(Agent("a", "chain:b,c"))

	assert report.finished == 1
	assert "not sent: 1 calls came before it in its chain" in agents.answer("a")
	assert agents.transport.stats()["sent"] == 1


# --- deadlines and cancels -------------------------------------------------------------


async def test_a_caller_past_its_deadline_ends_its_call():
	agents = Agents(deadline_s=0.3)
	slow_callees(agents, 30.0)
	report = await agents.run(Agent("a", "chain:b"))

	assert report.finished == 1
	assert "call_agent failed: timeout" in agents.answer("a")
	[record] = agents.records
	assert record.outcome == "timeout" and record.task_id is not None
	assert agents.callee_runs() == [("b", "cancelled")]  # the callee's run stopped


async def test_a_wait_stopped_from_outside_leaves_the_callee_running():
	"""As when the event loop ends with calls out: the runtime's call is
	cancelled, but the callee's task runs on, and its reply is fetched later
	by the saved task id."""
	agents = Agents()
	slow_callees(agents, 0.3)
	args = {"agent_id": "b", "message": "hi"}
	async with agents.serve():
		job = agents.runtime.call_agent(agents.tool, "a", "c1", args)
		task_id = await agents.runtime.sent("a/c1")
		job.cancel()
		await asyncio.wait({job})
		await until(lambda: agents.called)
		runtime = ToolRuntime(agents=agents.transport)
		again = await runtime.call_agent(agents.tool, "a", "c1", args, task_id=task_id)
	assert job.cancelled()
	assert agents.callee_runs() == [("b", "done")]
	assert again.ok and again.text == "too late"
	assert agents.transport.stats()["sent"] == 1
	assert agents.transport.stats()["cancelled"] == 0


async def test_a_send_cancelled_from_outside_and_sent_again_after_its_id_came_goes_on():
	"""As when a run leaves its host before the endpoint had its call's task,
	and resumes: the runtime holds the call never sent, and sends it again
	under its key, which finds the task still running."""

	class SlowAccept(Later):
		async def call(self, *args, on_task, **kwargs):
			loop = asyncio.get_running_loop()
			late = lambda task_id: loop.call_later(0.3, on_task, task_id)  # noqa: E731
			return await self.client.call(*args, on_task=late, **kwargs)

	agents = Agents(client=SlowAccept())
	slow_callees(agents, 0.6)
	call = AgentCall("b", "hi", key="a/c1")
	async with agents.serve():
		first = asyncio.ensure_future(agents.transport.send(call))
		await until(lambda: agents.agents.in_flight == 1)
		first.cancel()
		await asyncio.wait({first})
		await until(lambda: agents.transport._out["a/c1"].task_id is not None)
		again = await agents.transport.send(call)
		done = await agents.transport.fetch(call, again.task_id)
	assert first.cancelled() and again.status == "working"
	assert done.status == "completed" and done.text == "too late"
	assert agents.callee_runs() == [("b", "done")]
	assert agents.transport.stats()["cancelled"] == 0


class SlowEnd(ScriptedTransport):
	"""The chain's model, slow for the agent at the chain's end."""

	async def complete(self, messages, tools=None, **kwargs):
		if messages[0]["content"] == "chain:":
			await asyncio.sleep(30)
		return await super().complete(messages, tools, **kwargs)


async def test_a_cancel_passes_down_a_chain_of_calls():
	"""a calls b, which calls c, each over A2A. A2A's CancelTask on a's call
	gives b's run up, which cancels b's own call, so c's run is cancelled
	too, and each caller reads that its call was."""
	agents = Agents(model=SlowEnd(chain))
	host = agents.host()
	async with agents.serve():
		await host.start()
		host.submit(Agent("a", "chain:b,c"))
		await until(lambda: agents.transport.stats()["sent"] == 2)
		await until(lambda: all(o.task_id for o in agents.transport._out.values()))
		[(key, out)] = [(k, o) for k, o in agents.transport._out.items() if k.startswith("a/")]
		await agents.transport.cancel(AgentCall("b", "chain:c", key=key), out.task_id)
		await until(lambda: len(agents.called) == 2 and "a" in agents.outputs)
		await until(lambda: len(agents.records) == 2)
		await host.stop()
	assert agents.callee_runs() == [("b", "cancelled"), ("c", "cancelled")]
	assert sorted((r.callee, r.outcome) for r in agents.records) == [
		("b", "canceled"),
		("c", "canceled"),
	]
	assert agents.answer("a") == "via b: call_agent failed: canceled"
	assert agents.transport.stats()["cancelled"] == 2


class HeldIds(Later):
	"""Calls to ``agent`` are accepted at once, but their caller hears the
	task's id only once ``release`` is set."""

	def __init__(self, agent):
		super().__init__()
		self.agent = agent
		self.release = asyncio.Event()
		self._held = set()

	async def call(self, agent_id, *args, on_task, **kwargs):
		if agent_id == self.agent:
			on_task = partial(self._hold, on_task)
		return await self.client.call(agent_id, *args, on_task=on_task, **kwargs)

	def _hold(self, on_task, task_id):
		async def later():
			await self.release.wait()
			on_task(task_id)

		job = asyncio.get_running_loop().create_task(later())
		self._held.add(job)
		job.add_done_callback(self._held.discard)


async def test_a_cancel_passes_down_a_chain_while_a_send_waits_for_its_id():
	"""b is given up while its call to c waits for c's task id: the runtime
	cancels c's task once the send returns it."""
	agents = Agents(model=SlowEnd(chain), client=HeldIds("c"))
	call = AgentCall("b", "chain:c", key="x/1")
	async with agents.serve():
		sent = await agents.transport.send(call)
		await until(lambda: agents.agents.in_flight == 2)
		[out] = [o for k, o in agents.transport._out.items() if k != "x/1"]
		await agents.transport.cancel(call, sent.task_id)
		await until(lambda: agents.callee_runs()[:1] == [("b", "cancelled")])
		assert out.task_id is None and not out.job.done()  # still waiting
		agents.client.release.set()
		await until(lambda: len(agents.called) == 2)
	assert agents.callee_runs() == [("b", "cancelled"), ("c", "cancelled")]
	assert agents.transport.stats()["cancelled"] == 2


async def test_cancel_is_quiet_for_a_task_that_ended_or_is_not_kept():
	agents = Agents()
	call = AgentCall("b", "chain:", key="a/c1")
	async with agents.serve():
		sent = await agents.transport.send(call)
		await agents.transport.fetch(call, sent.task_id)
		await agents.transport.cancel(call, sent.task_id)  # ended
		await agents.transport.cancel(call, "e0." + "f" * 32)  # not kept
		await agents.transport.cancel(call, "e9." + "f" * 32)  # no such endpoint
	assert agents.transport.stats()["cancelled"] == 0


# --- how replies read --------------------------------------------------------------------


@pytest.mark.parametrize(
	("message", "status", "text"),
	[
		("ask", "input_required", "which size?"),
		("fail", "failed", "RuntimeError: asked to fail"),
	],
)
async def test_a_callees_question_or_failure_reads_as_its_status(message, status, text):
	from flowgentic.loop import Interrupt

	def ask(question: str) -> str:
		"""Ask the caller a question."""
		raise Interrupt(question)

	def script(messages):
		said = messages[0]["content"]
		if said == "fail":
			raise RuntimeError("asked to fail")
		return reply(calls=[("q1", "ask", {"question": "which size?"})])

	agents = Agents()
	agents.serving.runner = LoopRunner(ScriptedTransport(script), [ask], store=agents.store)
	call = AgentCall("b", message, key="a/c1")
	async with agents.serve():
		sent = await agents.transport.send(call)
		done = await agents.transport.fetch(call, sent.task_id)
	assert done.status == status and text in done.text


async def test_a_full_host_reads_as_busy_and_an_agent_not_served_as_rejected():
	agents = Agents(max_live_agents=1, max_queued=0)
	slow_callees(agents, 0.5)
	agents.agents._accepts = lambda agent_id: agent_id != "stranger"
	async with agents.serve():
		first = await agents.transport.send(AgentCall("b", "hi", key="a/c1"))
		await until(lambda: agents.agents.in_flight == 1)
		call = AgentCall("c", "hi", key="a/c2")
		busy = await agents.transport.fetch(call, (await agents.transport.send(call)).task_id)
		stranger = await agents.transport.send(AgentCall("stranger", "hi", key="a/c3"))
		await agents.transport.fetch(AgentCall("b", "hi", key="a/c1"), first.task_id)
	assert busy.status == "busy"
	assert stranger.status == "rejected" and stranger.task_id is None


class Raising:
	"""A client whose calls raise ``exc``."""

	def __init__(self, exc):
		self.exc = exc

	async def call(self, *args, on_task=None, **kwargs):
		raise self.exc


@pytest.mark.parametrize(
	("exc", "status", "task_id"),
	[
		(api.EndpointBusy("refused until the deadline"), "busy", None),
		(api.EndpointLost("unreachable"), "lost", None),
		(api.CallTimeout("no reply", "e0.1"), "timeout", "e0.1"),
		(TimeoutError(), "timeout", None),
		(LookupError("no entry for the agent"), "rejected", None),
		(ValueError("bad content"), "rejected", None),
	],
)
async def test_the_clients_errors_read_as_statuses(exc, status, task_id):
	transport = A2AAgents(Raising(exc))
	out = await transport.send(AgentCall("b", "hi", key="k"))
	assert (out.status, out.task_id) == (status, task_id)


async def test_a_client_not_started_is_a_setup_error():
	client = api.AgentClient(api.Table([api.Entry("e0", http="http://127.0.0.1:9")]))
	transport = A2AAgents(client)
	with pytest.raises(ToolSetupError, match="a2a-hpc client"):
		await transport.send(AgentCall("b", "hi", key="k"))
	with pytest.raises(TypeError):  # anything else is the transport's own bug
		await A2AAgents(Raising(TypeError("bug"))).send(AgentCall("b", "hi", key="k"))


def test_the_transports_bounds_are_checked():
	for kwargs in ({"request_s": 0}, {"poll_s": 0}, {"retained": -1}):
		with pytest.raises(ValueError):
			A2AAgents(Raising(None), **kwargs)


async def test_ended_calls_past_retention_are_forgotten():
	agents = Agents()
	agents.transport.retained = 1
	calls = [AgentCall("b", "chain:", key=f"a/c{i}") for i in range(3)]
	async with agents.serve():
		for call in calls:
			sent = await agents.transport.send(call)
			await agents.transport.fetch(call, sent.task_id)
	assert list(agents.transport._out) == ["a/c2"]


async def test_a_suspended_caller_resumes_in_a_runner_of_its_own():
	"""The agent suspends in one runner and resumes in another, with a runtime
	and a transport of its own, as in another process: the reply is fetched by
	the task id its state saved, and nothing is sent again."""
	agents = Agents(suspend=True, latency_s=0.2)
	async with agents.serve():
		step = await agents.runner.start(Agent("a", "chain:b"))
		assert isinstance(step, Suspended)
		await until(lambda: agents.called)
		transport = A2AAgents(agents.a2a)
		runtime = ToolRuntime(agents=transport)
		records = []
		runtime.add_listener(records.append)
		runner = LoopRunner(agents.model, [agents.tool], runtime=runtime, store=agents.store)
		done = {rid: {"flowgentic_done": key} for rid, key in step.waits}
		step = await runner.resume(Agent("a", "chain:b"), done)
		assert isinstance(step, Suspended)  # fetching by task id, it suspends again
		await until(lambda: records)
		done = {rid: {"flowgentic_done": key} for rid, key in step.waits}
		final = await runner.resume(Agent("a", "chain:b"), done)
	assert final.output.messages[-1]["content"] == "via b: end"
	[record] = records
	assert record.outcome == "completed" and record.t_send is None  # fetched, not sent
	assert transport.stats()["sent"] == 0 and agents.transport.stats()["sent"] == 1


# --- fixes from review: give-ups, resubmissions, errors after acceptance --------------


class Spy(Later):
	"""A client that keeps the keywords of each call."""

	def __init__(self):
		super().__init__()
		self.calls = []

	async def call(self, *args, **kwargs):
		self.calls.append(kwargs)
		return await self.client.call(*args, **kwargs)


async def test_no_call_cancels_its_callee_when_its_wait_is_dropped():
	"""Every call, a fetch's re-send included, goes with cancel_on_give_up off,
	whatever the client's setting."""
	agents = Agents(latency_s=0.3, client=Spy())
	call = AgentCall("b", "chain:", key="a/c1")
	async with agents.serve():
		sent = await agents.transport.send(call)
		await A2AAgents(agents.client).fetch(call, sent.task_id)  # attaches: a re-send
		await agents.transport.fetch(call, sent.task_id)
	assert len(agents.client.calls) == 2
	assert all(kw["cancel_on_give_up"] is False for kw in agents.client.calls)
	assert all(kw["message_id"] == "a/c1" for kw in agents.client.calls)


class Resubmitted(Later):
	"""A call that an endpoint accepted as ``e0.000...`` before it restarted:
	``on_task`` fires with that id, then with the live task's."""

	async def call(self, *args, on_task, **kwargs):
		on_task("e0." + "0" * 32)
		return await self.client.call(*args, on_task=on_task, **kwargs)


async def test_a_give_up_cancels_the_calls_latest_task():
	"""The runtime knows the first task id; the transport, the latest. A
	cancel by the first cancels the live task too."""
	agents = Agents(client=Resubmitted())
	slow_callees(agents, 30.0)
	call = AgentCall("b", "hi", key="a/c1")
	async with agents.serve():
		first = await agents.transport.send(call)
		await until(lambda: agents.agents.in_flight == 1)
		await until(lambda: agents.transport._out["a/c1"].task_id != first.task_id)
		await agents.transport.cancel(call, first.task_id)
		done = await agents.transport.fetch(call, first.task_id)
	assert first.task_id == "e0." + "0" * 32
	assert done.status == "canceled" and done.task_id != first.task_id
	assert agents.callee_runs() == [("b", "cancelled")]
	assert agents.transport.stats()["cancelled"] == 1  # the old one was not found


class Restarting:
	"""A client whose call is accepted as ``e0.t1`` and, once ``restart`` is
	set, resubmitted as ``e0.t2``; it never answers. It records the tasks
	cancelled, and fails the cancel of those in ``failing``."""

	def __init__(self, failing=()):
		self.restart = asyncio.Event()
		self.cancels = []
		self.failing = set(failing)

	async def call(self, *args, on_task, **kwargs):
		on_task("e0.t1")
		await self.restart.wait()
		on_task("e0.t2")
		await asyncio.Event().wait()

	async def cancel(self, task_id, **kwargs):
		self.cancels.append(task_id)
		if task_id in self.failing:
			raise OSError(f"could not cancel {task_id}")


async def stop(transport, key):
	"""Stop a call that a fake client never answers."""
	job = transport._out[key].job
	job.cancel()
	with contextlib.suppress(asyncio.CancelledError):
		await job


async def test_a_task_id_that_comes_after_a_give_up_is_cancelled_as_it_comes():
	client = Restarting()
	transport = A2AAgents(client)
	call = AgentCall("b", "hi", key="a/c1")
	sent = await transport.send(call)
	await transport.cancel(call, sent.task_id)
	assert client.cancels == ["e0.t1"]
	client.restart.set()
	await until(lambda: client.cancels == ["e0.t1", "e0.t2"])
	await stop(transport, "a/c1")


async def test_a_cancel_that_fails_for_one_task_still_cancels_the_other():
	client = Restarting(failing={"e0.t2"})
	transport = A2AAgents(client)
	call = AgentCall("b", "hi", key="a/c1")
	sent = await transport.send(call)
	client.restart.set()
	await until(lambda: transport._out["a/c1"].task_id == "e0.t2")
	with pytest.raises(OSError, match="e0.t2"):
		await transport.cancel(call, sent.task_id)
	assert client.cancels == ["e0.t2", "e0.t1"]
	await stop(transport, "a/c1")


class Accepting:
	"""A client whose call is accepted as ``e0.t1`` once ``accept`` is set,
	and never answers; it records the tasks cancelled."""

	def __init__(self):
		self.accept = asyncio.Event()
		self.calls = 0
		self.cancels = []

	async def call(self, *args, on_task, **kwargs):
		self.calls += 1
		await self.accept.wait()
		on_task("e0.t1")
		await asyncio.Event().wait()

	async def cancel(self, task_id, **kwargs):
		self.cancels.append(task_id)


async def test_a_send_given_up_at_its_deadline_cancels_the_task_when_its_id_comes():
	client = Accepting()
	transport = A2AAgents(client)
	with pytest.raises(TimeoutError):
		async with asyncio.timeout(0.1):  # as the runtime gives a call up
			await transport.send(AgentCall("b", "hi", key="a/c1", deadline_s=0.1))
	client.accept.set()
	await until(lambda: client.cancels == ["e0.t1"])
	await stop(transport, "a/c1")


async def test_a_send_cancelled_from_outside_leaves_its_task_to_run_on():
	"""Not given up: as when the event loop ends, or the run leaves its host.
	The call sent again under its key, after the id came, attaches to it."""
	client = Accepting()
	transport = A2AAgents(client)
	call = AgentCall("b", "hi", key="a/c1", deadline_s=30.0)
	sending = asyncio.ensure_future(transport.send(call))
	await until(lambda: client.calls == 1)
	sending.cancel()
	await asyncio.wait({sending})
	client.accept.set()
	await until(lambda: transport._out["a/c1"].task_id == "e0.t1")
	await asyncio.sleep(0.05)
	again = await transport.send(call)
	assert (again.status, again.task_id) == ("working", "e0.t1")
	assert client.cancels == [] and client.calls == 1
	await stop(transport, "a/c1")


async def test_a_send_given_up_then_sent_again_before_its_id_came_goes_on():
	client = Accepting()
	transport = A2AAgents(client)
	with pytest.raises(TimeoutError):
		async with asyncio.timeout(0.1):
			await transport.send(AgentCall("b", "hi", key="a/c1", deadline_s=0.1))
	again = asyncio.ensure_future(transport.send(AgentCall("b", "hi", key="a/c1")))
	await asyncio.sleep(0.05)
	client.accept.set()
	assert (await again).task_id == "e0.t1"
	await asyncio.sleep(0.05)
	assert client.cancels == [] and client.calls == 1
	await stop(transport, "a/c1")


async def test_a_send_given_up_while_another_waits_leaves_the_task_to_it():
	client = Accepting()
	transport = A2AAgents(client)
	other = asyncio.ensure_future(transport.send(AgentCall("b", "hi", key="a/c1")))
	with pytest.raises(TimeoutError):
		async with asyncio.timeout(0.1):
			await transport.send(AgentCall("b", "hi", key="a/c1", deadline_s=0.1))
	client.accept.set()
	assert (await other).task_id == "e0.t1"
	await asyncio.sleep(0.05)
	assert client.cancels == [] and client.calls == 1
	await stop(transport, "a/c1")


async def test_a_send_given_up_as_its_id_comes_cancels_the_task_at_once():
	class AcceptAndGiveUp:
		def __init__(self):
			self.cancels = []
			self.sender = None

		async def call(self, *args, on_task, **kwargs):
			await asyncio.sleep(0)
			on_task("e0.t1")
			self.sender.cancel()  # in the same step: the send has the id
			await asyncio.Event().wait()

		async def cancel(self, task_id, **kwargs):
			self.cancels.append(task_id)

	client = AcceptAndGiveUp()
	transport = A2AAgents(client)
	call = AgentCall("b", "hi", key="a/c1", deadline_s=0.0)  # at its deadline
	client.sender = asyncio.ensure_future(transport.send(call))
	await asyncio.wait({client.sender})
	assert client.sender.cancelled()
	await until(lambda: client.cancels == ["e0.t1"])
	await stop(transport, "a/c1")


def sdk_error(name):
	"""An exception class named as the a2a-sdk's, in its module, as the
	transport knows them; the SDK itself is not imported."""
	base = type("A2AError", (Exception,), {"__module__": "a2a.utils.errors"})
	return type(name, (base,), {"__module__": "a2a.client.errors"})


async def test_an_error_after_the_endpoint_had_the_task_fails_the_call():
	class LateError(Later):
		async def call(self, *args, **kwargs):
			await self.client.call(*args, **kwargs)
			raise sdk_error("InternalError")("the final GetTask failed")

	agents = Agents(client=LateError())
	call = AgentCall("b", "chain:", key="a/c1")
	async with agents.serve():
		sent = await agents.transport.send(call)
		done = await agents.transport.fetch(call, sent.task_id)
	assert done.status == "failed" and "InternalError" in done.text
	assert done.task_id is not None and done.task_id == agents.transport._out["a/c1"].task_id


@pytest.mark.parametrize(
	("exc", "status"),
	[
		(sdk_error("A2AClientTimeoutError")("no connection"), "lost"),
		(sdk_error("InvalidParamsError")("not served here"), "rejected"),
		(RuntimeError("endpoint e0 answered without a task"), "failed"),
	],
)
async def test_errors_before_the_endpoint_had_the_task(exc, status):
	out = await A2AAgents(Raising(exc)).send(AgentCall("b", "hi", key="k"))
	assert (out.status, out.task_id) == (status, None)


async def test_a_send_cancelled_early_and_sent_again_goes_on():
	"""A send cancelled before the endpoint had the task, as the runtime may
	then send the call afresh under its key: the call goes on, and its task is
	not cancelled."""

	class SlowAccept(Later):
		async def call(self, *args, on_task, **kwargs):
			loop = asyncio.get_running_loop()
			late = lambda task_id: loop.call_later(0.3, on_task, task_id)  # noqa: E731
			return await self.client.call(*args, on_task=late, **kwargs)

	agents = Agents(client=SlowAccept())
	slow_callees(agents, 0.5)
	call = AgentCall("b", "hi", key="a/c1")
	async with agents.serve():
		first = asyncio.ensure_future(agents.transport.send(call))
		await until(lambda: agents.agents.in_flight == 1)
		first.cancel()
		await asyncio.wait({first})
		again = await agents.transport.send(call)
		done = await agents.transport.fetch(call, again.task_id)
	assert again.status == "working"
	assert done.status == "completed" and done.text == "too late"
	assert agents.transport.stats()["cancelled"] == 0


async def test_a_reply_names_a_conversation_only_when_callees_keep_them():
	agents = Agents(conversations=True)
	call = AgentCall("b", "chain:", key="a/c1", conversation="conv-1")
	async with agents.serve():
		sent = await agents.transport.send(call)
		named = await agents.transport.fetch(call, sent.task_id)
		other = A2AAgents(agents.a2a)  # not told: as from a callee that keeps none
		unnamed = await other.fetch(call, sent.task_id)
	assert named.conversation == "conv-1"
	assert unnamed.status == "completed" and unnamed.conversation is None


async def test_a_callee_that_gives_up_at_the_deadline_reads_as_timeout():
	"""A run still waiting for a slot near its caller's deadline is dropped,
	never started, and the callee says so before the deadline: the caller reads
	``timeout``, with the callee's words."""
	agents = Agents(max_live_agents=1, adapter={"start_margin_s": 0.3})
	slow_callees(agents, 1.0)
	async with agents.serve():
		first = await agents.transport.send(AgentCall("b", "hi", key="a/c1"))
		await until(lambda: agents.agents.in_flight == 1)
		call = AgentCall("c", "hi", key="a/c2", deadline_s=0.8)
		sent = await agents.transport.send(call)
		late = await agents.transport.fetch(call, sent.task_id)
		await agents.transport.fetch(AgentCall("b", "hi", key="a/c1"), first.task_id)
		await asyncio.sleep(0.2)
	assert late.status == "timeout" and late.text == DEADLINE_PASSED
	assert agents.callee_runs() == [("b", "done")]  # c never started


class SlowGet(Later):
	"""A client whose first ``slow`` GetTasks time out."""

	def __init__(self, slow):
		super().__init__()
		self.slow = slow
		self.asked = 0

	async def get_task(self, *args, **kwargs):
		self.asked += 1
		if self.asked <= self.slow:
			raise TimeoutError("slow")
		return await self.client.get_task(*args, **kwargs)


async def test_a_fetch_elsewhere_asks_a_slow_endpoint_again_until_the_deadline():
	agents = Agents()
	call = AgentCall("b", "chain:", key="a/c1")
	async with agents.serve():
		sent = await agents.transport.send(call)
		done = await agents.transport.fetch(call, sent.task_id)
		slow = SlowGet(2)
		slow.client = agents.a2a
		again = await A2AAgents(slow, poll_s=0.05).fetch(call, sent.task_id)
		never = SlowGet(10**6)
		never.client = agents.a2a
		bounded = AgentCall("b", "chain:", key="a/c1", deadline_s=0.3)
		t = asyncio.get_running_loop().time()
		# Bounded here too, so a fetch that ignores the deadline fails at once.
		fetching = A2AAgents(never, poll_s=0.05).fetch(bounded, sent.task_id)
		timeout = await asyncio.wait_for(fetching, 5.0)
		took = asyncio.get_running_loop().time() - t
	assert (again.status, again.text, slow.asked) == ("completed", done.text, 3)
	assert timeout.status == "timeout" and took < 2.0


async def test_a_run_that_left_its_host_reads_as_lost():
	"""As in one process: the run went to resume elsewhere, and this caller
	will not get its reply."""
	agents = Agents(adapter={"owns_host": False})
	slow_callees(agents, 30.0)
	call = AgentCall("b", "hi", key="a/c1")
	async with agents.serve():
		await agents.serving.start()
		sent = await agents.transport.send(call)
		await until(lambda: agents.agents.in_flight == 1)
		await agents.serving.stop(leave=True)
		left = await agents.transport.fetch(call, sent.task_id)
	assert left.status == "lost" and "left its host" in left.text
