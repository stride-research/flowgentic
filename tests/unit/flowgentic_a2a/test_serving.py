"""FlowgenticAgents: Flowgentic agents that other agents call over A2A, behind
a real loopback a2a-hpc endpoint. The calls here come from a2a-hpc's client
itself; ``test_transport`` makes them from Flowgentic's agent tools."""

from __future__ import annotations

import asyncio
import time

import pytest
from _basics import reply, until
from _loopback import a2a_api, loopback

api = a2a_api()  # skips the module without a2a-hpc

from flowgentic.a2a import (  # noqa: E402
	BUSY,
	DEADLINE_PASSED,
	FlowgenticAgents,
	_wire,
	message_input,
	message_text,
	run_id,
)
from flowgentic.host import AgentHost, Collector, Stagger, current_agent  # noqa: E402
from flowgentic.loop import Interrupt, LoopRunner  # noqa: E402
from flowgentic.store import MemoryStore  # noqa: E402
from flowgentic.tools import Conversations, incoming  # noqa: E402


class Echo:
	"""A scripted model: answers ``<run id>: <text>``; ``sleep:<s>`` waits
	first, ``fail`` raises, ``ask`` calls the ``ask`` tool and answers ``made
	it <answer>``. ``seen`` answers every user message of its conversation.
	It counts the model calls running at once, and when each started, and
	keeps each run's ``Incoming``."""

	def __init__(self) -> None:
		self.live = self.most = 0
		self.starts: list[float] = []
		self.came: dict[str, object] = {}

	async def complete(self, messages, tools=None, **kwargs):
		last = messages[-1]
		if last["role"] == "tool":
			return reply(f"made it {last['content']}")
		users = [m["content"] for m in messages if m["role"] == "user"]
		text = users[-1]
		self.came[current_agent()] = incoming()
		self.starts.append(time.monotonic())
		self.live += 1
		self.most = max(self.most, self.live)
		try:
			if text.startswith("sleep:"):
				await asyncio.sleep(float(text.split(":", 1)[1]))
			if text == "fail":
				raise RuntimeError("asked to fail")
			if text == "ask":
				return reply(calls=[("q1", "ask", {"question": "which file?"})])
			if text.startswith("seen"):
				return reply("seen: " + " | ".join(users))
			return reply(f"{current_agent()}: {text}")
		finally:
			self.live -= 1


def ask(question: str) -> str:
	"""Ask the caller a question."""
	raise Interrupt(question)


def host_of(model, *, store=None, **kwargs) -> AgentHost:
	cap = kwargs.setdefault("max_live_agents", 1_000)
	kwargs.setdefault("stagger", Stagger(batch=cap, interval_s=0.0))
	kwargs.setdefault("collector", None)
	runner = LoopRunner(model, [ask], store=store or MemoryStore())
	return AgentHost(runner, **kwargs)


def serving(model, *, max_waiting=None, group=None, **kwargs) -> FlowgenticAgents:
	return FlowgenticAgents(
		host_of(model, **kwargs),
		accepts=lambda agent_id: agent_id.startswith("agent-"),
		max_waiting=max_waiting,
		group=group,
	)


def replies(task) -> list[str]:
	return [p.text for a in task.artifacts for p in a.parts]


# --- answers, failures, questions ---------------------------------------------------


async def test_a_flowgentic_agent_answers_a_call():
	async with loopback(serving(Echo())) as (_, client):
		task = await client.call("agent-1", "hello")
	assert _wire.state(task) == "COMPLETED"
	(text,) = replies(task)
	# one run per message: <agent id>:<task id>:<message id>
	run, _, said = text.rpartition(": ")
	assert said == "hello"
	assert run.startswith(f"agent-1:{task.id}:") and len(run.split(":")) == 3


@pytest.mark.parametrize(
	("text", "state", "said"),
	[
		("fail", "FAILED", "RuntimeError: asked to fail"),
		("ask", "INPUT_REQUIRED", "which file?"),
	],
)
async def test_failures_and_questions_become_task_states(text, state, said):
	async with loopback(serving(Echo())) as (_, client):
		task = await client.call("agent-2", text)
	assert _wire.state(task) == state
	assert said in _wire.status_text(task)
	assert replies(task) == []


async def test_an_agent_not_served_here_is_refused():
	async with loopback(serving(Echo())) as (_, client):
		with pytest.raises(Exception) as caught:
			await client.call("stranger", "hello")
	assert _wire.sdk_error(caught.value, "A2AError")


async def test_two_messages_to_one_agent_run_side_by_side():
	model = Echo()
	async with loopback(serving(model)) as (_, client):
		tasks = await asyncio.gather(
			*(client.call("agent-1", "sleep:0.2") for _ in range(2))
		)
	assert [_wire.state(t) for t in tasks] == ["COMPLETED"] * 2
	assert model.most == 2


# --- busy, the deadline, CancelTask --------------------------------------------------


async def test_a_full_host_rejects_the_task_as_busy():
	model = Echo()
	agents = serving(model, max_live_agents=1, max_queued=0)
	async with loopback(agents) as (_, client):
		first = asyncio.ensure_future(client.call("agent-1", "sleep:0.5"))
		await until(lambda: model.live == 1)
		second = await client.call("agent-2", "hello")
		assert _wire.state(await first) == "COMPLETED"
	assert _wire.state(second) == "REJECTED"
	assert _wire.status_text(second) == BUSY
	assert agents.busy == 1 and len(model.starts) == 1


async def test_cancel_task_cancels_the_run():
	model = Echo()
	agents = serving(model)
	ids: list[str] = []
	async with loopback(agents) as (ep, client):
		job = asyncio.ensure_future(
			client.call("agent-1", "sleep:30", on_task=ids.append, cancel_on_give_up=False)
		)
		await until(lambda: ids and model.live == 1)
		await client.cancel(ids[-1])
		task = await asyncio.wait_for(job, 10)
	assert _wire.state(task) == "CANCELED"
	assert ep.summary()["agents"]["outcomes"] == {"cancelled": 1}
	assert agents.in_flight == 0


async def test_a_run_ends_at_its_callers_deadline():
	model = Echo()
	agents = serving(model)
	ids: list[str] = []
	async with loopback(agents) as (ep, client):
		with pytest.raises(TimeoutError):
			await client.call(
				"agent-1",
				"sleep:30",
				deadline_s=0.3,
				on_task=ids.append,
				cancel_on_give_up=False,  # the callee gives up by itself
			)

		async def failed():
			return _wire.state(await client.get_task(ids[-1])) == "FAILED"

		end = time.monotonic() + 5
		while not await failed():
			assert time.monotonic() < end
			await asyncio.sleep(0.05)
		task = await client.get_task(ids[-1])
	assert _wire.status_text(task) == DEADLINE_PASSED
	assert agents.expired == 1
	assert ep.summary()["agents"]["outcomes"] == {"cancelled": 1}


async def test_a_run_still_waiting_at_its_callers_deadline_never_starts():
	model = Echo()
	agents = serving(model, max_live_agents=1)
	async with loopback(agents) as (_, client):
		first = asyncio.ensure_future(client.call("agent-1", "sleep:0.8"))
		await until(lambda: model.live == 1)
		try:  # it waits behind the first for its slot, and is dropped
			late = await client.call(
				"agent-2", "hello", deadline_s=0.3, cancel_on_give_up=False
			)
		except TimeoutError:  # the callee's answer came after the deadline
			pass
		else:  # it came just before
			assert _wire.state(late) == "FAILED"
			assert _wire.status_text(late) == DEADLINE_PASSED
		assert _wire.state(await first) == "COMPLETED"
		await asyncio.sleep(0.2)  # it would have started once the first ended
	assert len(model.starts) == 1
	assert agents.expired == 1 and agents.in_flight == 0


async def test_pressure_counts_the_runs_waiting_for_a_slot():
	model = Echo()
	agents = serving(model, max_live_agents=1, max_waiting=1)
	async with loopback(agents) as (_, client):
		assert agents.pressure() == 0.0
		jobs = [
			asyncio.ensure_future(client.call(f"agent-{i}", "sleep:0.3")) for i in range(2)
		]
		await until(lambda: agents.in_flight == 2)
		assert agents.pressure() == 1.0  # one live, one waiting: a third waits too long
		await asyncio.gather(*jobs)
		assert agents.pressure() == 0.0 and agents.in_flight == 0


# --- groups, lineage ------------------------------------------------------------------


async def test_called_runs_take_the_slots_of_their_group():
	model = Echo()
	agents = serving(model, group="called", groups={"called": 2})
	host = agents.host
	async with loopback(agents) as (_, client):
		job = asyncio.ensure_future(client.call("agent-1", "sleep:0.3"))
		await until(lambda: model.live == 1)
		assert host.slots("called").live == 1 and host.slots(None).live == 0
		assert _wire.state(await job) == "COMPLETED"
	with pytest.raises(ValueError):
		FlowgenticAgents(host_of(Echo()), group="called")  # a group the host lacks


async def test_a_called_run_knows_its_call_and_names_its_caller():
	"""What the caller sent, through a2a-hpc's CallMeta: the run's Incoming
	and its AgentResult name the caller, the hop count, the conversation (the
	context id) and the key (the message's id)."""
	model = Echo()
	results = {}
	agents = serving(model, on_done=lambda r, out: results.__setitem__(r.id, r))
	trace = {"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"}
	meta = api.CallMeta(caller="top:t1", hops=2, trace=trace)
	async with loopback(agents) as (_, client):
		task = await client.call(
			"agent-1", "hello", context_id="conv-1", message_id="k1", meta=meta, deadline_s=20
		)
		[came] = model.came.values()
		left = came.deadline - asyncio.get_running_loop().time()
	[result] = results.values()
	assert result.id == f"agent-1:{task.id}:k1"
	assert (result.caller, result.callee, result.hops) == ("top:t1", "agent-1", 2)
	assert (result.conversation, result.call_key) == ("conv-1", "k1")
	assert came.trace == trace and came.key == "k1" and came.agent_id == "agent-1"
	assert 0 < left <= 20


# --- the host: started, stopped, the collector ---------------------------------------


async def test_the_endpoint_starts_the_host_and_drains_it_at_stop():
	agents = serving(Echo())
	async with loopback(agents) as (ep, client):
		await client.call("agent-1", "hello")
		await client.call("agent-2", "fail")
	summary = ep.summary()["agents"]
	assert summary["outcomes"] == {"done": 1, "failed": 1}
	assert summary["errors"] == {"RuntimeError": 1}
	with pytest.raises(RuntimeError):  # stopped
		agents.host.submit(agents._agent("x", "hi"))


async def test_a_host_the_application_owns_is_left_to_it():
	agents = FlowgenticAgents(host_of(Echo()), owns_host=False)
	async with loopback(agents) as (ep, client):
		task = await client.call("agent-1", "hello")
		assert "agents' host" in _wire.status_text(task)  # not started: it fails
		async with agents.host:
			task = await client.call("agent-1", "hello")
			assert _wire.state(task) == "COMPLETED"
	assert ep.summary()["agents"] == {"expired": 0, "busy": 0, "in_flight": 0}


@pytest.mark.parametrize(
	("collector", "owns"),
	[(None, False), (Collector(freeze=True), True), (Collector(freeze=False), False)],
)
def test_a_host_that_freezes_the_collector_owns_it(collector, owns):
	agents = FlowgenticAgents(host_of(Echo(), collector=collector))
	assert agents.owns_collector is owns


# --- conversations ---------------------------------------------------------------------


def test_a_question_that_is_not_text_is_asked_as_json():
	from flowgentic.a2a.adapter import _question

	asked = _question((Interrupt("which file?"), Interrupt({"pick": ["a", "é"]})))
	assert asked == 'which file? | {"pick": ["a", "é"]}'


def conversing(model, **kwargs):
	host = host_of(model, **kwargs)
	registry = Conversations(host.runner, idle_s=60.0, max_saved=10)
	return FlowgenticAgents(host, conversations=registry), registry


async def test_a_conversations_turn_has_no_input_by_default():
	"""The runner then gives the agent the message's text: a question's
	answer, or a new user message."""
	host = host_of(Echo())
	registry = Conversations(host.runner, idle_s=60.0, max_saved=10)
	agents = FlowgenticAgents(host, conversations=registry)
	submitted = []
	submit = host.submit

	def spy(agent, **kwargs):
		submitted.append(agent.input)
		return submit(agent, **kwargs)

	host.submit = spy
	async with loopback(agents) as (_, client):
		task = await client.call("agent-1", "seen 1")
	await registry.aclose()
	(turn,) = submitted
	assert (turn.message, turn.input) == ("seen 1", None)
	assert replies(task) == ["seen: seen 1"]


async def test_input_for_makes_the_input_of_a_conversations_turn():
	def input_for(request):
		said = "seen, made of " + message_text(request)
		return {"messages": [{"role": "user", "content": said}]}

	host = host_of(Echo())
	registry = Conversations(host.runner, idle_s=60.0, max_saved=10)
	agents = FlowgenticAgents(host, conversations=registry, input_for=input_for)
	async with loopback(agents) as (_, client):
		task = await client.call("agent-1", "hello")
	await registry.aclose()
	assert replies(task) == ["seen: seen, made of hello"]


async def test_a_conversation_goes_on_from_message_to_message():
	agents, registry = conversing(Echo())
	async with loopback(agents) as (_, client):
		first = await client.call("agent-1", "seen 1")
		again = await client.call("agent-1", "seen 2", context_id=first.context_id)
		fresh = await client.call("agent-1", "seen 3", context_id="new-here")
		other = await client.call("agent-1", "seen 4")
	await registry.aclose()
	assert replies(first) == ["seen: seen 1"]
	assert replies(again) == ["seen: seen 1 | seen 2"]
	# A context id not kept here starts a conversation under that id.
	assert replies(fresh) == ["seen: seen 3"] and fresh.context_id == "new-here"
	assert replies(other) == ["seen: seen 4"] and other.context_id != first.context_id
	assert registry.stats()["started"] == 3


async def test_an_answer_resumes_the_step_that_asked():
	agents, registry = conversing(Echo())
	async with loopback(agents) as (_, client):
		asked = await client.call("agent-1", "ask")
		answered = await client.call("agent-1", "large", context_id=asked.context_id)
	await registry.aclose()
	assert _wire.state(asked) == "INPUT_REQUIRED"
	assert _wire.status_text(asked) == "which file?"
	assert replies(answered) == ["made it large"]


async def test_a_message_to_a_conversation_whose_turn_runs_is_busy():
	model = Echo()
	agents, registry = conversing(model)
	async with loopback(agents) as (_, client):
		first = await client.call("agent-1", "seen 1")
		job = asyncio.ensure_future(
			client.call("agent-1", "sleep:0.5", context_id=first.context_id)
		)
		await until(lambda: model.live == 1)
		second = await client.call("agent-1", "seen 2", context_id=first.context_id)
		assert _wire.state(await job) == "COMPLETED"
	await registry.aclose()
	assert _wire.state(second) == "REJECTED"
	assert _wire.status_text(second).startswith(BUSY)
	assert agents.busy == 1


def test_the_conversations_must_be_the_hosts():
	host = host_of(Echo())
	registry = Conversations(LoopRunner(Echo(), []), idle_s=60.0, max_saved=10)
	with pytest.raises(ValueError, match="runner"):
		FlowgenticAgents(host, conversations=registry)


# --- the request's parts ---------------------------------------------------------------


class _Part:
	def __init__(self, text=None):
		self.text = text

	def HasField(self, name):
		return name == "text" and self.text is not None


class _Request:
	def __init__(self, parts, message_id="m1"):
		self.agent_id, self.task_id = "agent-1", "e0.1"
		self.message = type("M", (), {"parts": parts, "message_id": message_id})()


def test_a_messages_text_parts_reach_the_agent_one_per_line():
	request = _Request([_Part("Summarise this:"), _Part(), _Part("the text")])
	assert message_text(request) == "Summarise this:\nthe text"
	assert message_input(request) == {
		"messages": [{"role": "user", "content": "Summarise this:\nthe text"}]
	}
	assert run_id(request) == "agent-1:e0.1:m1"
	assert run_id(_Request([], message_id="")) == "agent-1:e0.1"


# --- from the review: paths the tests above left open ---------------------------------


async def test_the_hosts_cap_holds_while_every_call_is_answered():
	model = Echo()
	async with loopback(serving(model, max_live_agents=2)) as (_, client):
		tasks = await asyncio.gather(
			*(client.call(f"agent-{i}", "sleep:0.1") for i in range(6))
		)
	assert [_wire.state(t) for t in tasks] == ["COMPLETED"] * 6
	assert model.most == 2


async def test_a_run_given_up_at_its_deadline_gives_its_own_calls_up():
	model = Echo()
	async with loopback(serving(model)) as (_, client):
		with pytest.raises(TimeoutError):
			await client.call(
				"agent-1", "sleep:30", deadline_s=0.3, cancel_on_give_up=False
			)
		[came] = model.came.values()
		await until(lambda: came.given_up)


class _Updater:
	"""What a2a-hpc's handler gives: here, a record of how the task ended."""

	def __init__(self):
		self.ended = []

	def new_agent_message(self, parts):
		return type("M", (), {"parts": _Parts()})()

	async def failed(self, message):
		self.ended.append(("failed", message.parts.texts))


class _Parts(list):
	@property
	def texts(self):
		return [p.text for p in self]

	def add(self, text):
		self.append(_Part(text))


async def test_a_message_whose_deadline_passed_on_the_way_never_runs():
	model = Echo()
	agents = serving(model)
	request = _Request([_Part("hello")])
	request.deadline = asyncio.get_running_loop().time() - 1.0
	updater = _Updater()
	await agents.handle(request, updater)
	assert updater.ended == [("failed", [DEADLINE_PASSED])]
	assert agents.expired == 1 and model.starts == []


class _Host:
	"""A host whose slots a test sets."""

	def __init__(self, **slots):
		from flowgentic.host import Slots

		self.runner = None
		self.collector = None
		self.set(**slots)
		self._slots = Slots

	def set(self, cap=2, live=0, suspended=0, resuming=0, waiting=0):
		from flowgentic.host import Slots

		self.now = Slots(cap, live, suspended, resuming, waiting)

	def slots(self, group=None):
		return self.now


@pytest.mark.parametrize(
	("slots", "pressure"),
	[
		({"live": 1, "waiting": 5}, 0.0),  # a slot is free
		({"live": 2, "waiting": 0}, 0.0),  # all taken, none waiting
		({"live": 2, "waiting": 2}, 1.0),  # all taken, max_waiting waiting
		({"live": 2, "resuming": 2}, 1.0),  # resuming runs wait for slots too
		({"live": 2, "waiting": 1, "resuming": 1}, 1.0),
		({"live": 2, "suspended": 9, "waiting": 1}, 0.0),  # suspended hold none
	],
)
def test_pressure_reads_the_groups_slots(slots, pressure):
	host = _Host()
	agents = FlowgenticAgents(host, max_waiting=2)
	host.set(cap=2, **slots)
	assert agents.pressure() == pressure


async def test_a_full_host_releases_the_conversation_it_refused():
	model = Echo()
	agents, registry = conversing(model, max_live_agents=1, max_queued=0)
	async with loopback(agents) as (_, client):
		job = asyncio.ensure_future(client.call("agent-1", "sleep:0.5", context_id="a"))
		await until(lambda: model.live == 1)
		refused = await client.call("agent-1", "seen 1", context_id="b")
		assert _wire.state(await job) == "COMPLETED"
		after = await client.call("agent-1", "seen 2", context_id="b")
	await registry.aclose()
	assert _wire.state(refused) == "REJECTED" and _wire.status_text(refused) == BUSY
	assert replies(after) == ["seen: seen 2"]  # not locked: a new conversation


async def test_a_conversation_that_expires_as_a_message_comes_starts_afresh():
	"""Kept when the message comes, expired when its turn begins: the
	conversation starts afresh under the same id."""
	model = Echo()
	agents, registry = conversing(model)
	begin = registry.begin
	lost = []

	async def expiring(agent, conv, *, new=False):
		if not new and not lost:  # it expires now, before its sweep
			registry.idle_s = 0.0
			try:
				return await begin(agent, conv, new=new)
			except Exception as exc:
				lost.append((conv, getattr(exc, "status", None)))
				raise
			finally:
				registry.idle_s = 60.0
		return await begin(agent, conv, new=new)

	async with loopback(agents) as (_, client):
		first = await client.call("agent-1", "seen 1")
		registry.begin = expiring
		again = await client.call("agent-1", "seen 2", context_id=first.context_id)
	await registry.aclose()
	assert lost == [(first.context_id, "lost")]
	assert replies(again) == ["seen: seen 2"]  # afresh, under the same id
	assert again.context_id == first.context_id
