"""Flowgentic agents that other agents call over A2A: ``FlowgenticAgents``.

An a2a-hpc endpoint gives each A2A message for the agents it serves to an
``Agents`` object. ``FlowgenticAgents(host)`` is one: it runs each message as
an agent of ``host``, a Flowgentic ``AgentHost``, with ``host.submit``, and
turns how the agent ended into the A2A task's state. A message is a run of its
own, under the id ``<agent id>:<task id>:<message id>`` (``run_id``), so two
messages to one agent run side by side.

- **Groups.** ``group="called"`` submits the runs to the host's group of that
  name (``AgentHost(groups={"called": n})``), so they never wait behind the
  host's other agents, as a batch's, for a slot.
- **Lineage.** Each run is submitted in a ``flowgentic.tools.Incoming`` made
  from the message: its caller, hop count and trace (a2a-hpc's
  ``CallMeta``), its deadline, the agent it named, its conversation (the
  context id) and its key (the message's id). The run's own calls then carry
  one hop more, the same trace and at most its time left; its
  ``invoke_agent`` span joins its caller's trace; its ``AgentResult`` names
  its caller (``caller``, ``callee``, ``conversation``, ``hops``,
  ``call_key``).
- **Giving up.** A2A's CancelTask cancels the run, and so does the caller's
  deadline: the run's own calls are given up first (``Incoming.give_up``), so
  a cancel passes down a chain of calls. A run that has not started
  ``start_margin_s`` before the deadline never starts: nobody would read its
  answer. An endpoint that stops cancels its runs the same way: a handler
  cannot tell a stop from a CancelTask.
- **Busy.** A message whose group already holds its cap and the host's
  ``max_queued`` agents waiting is rejected as ``BUSY``, at once: nothing ran,
  and the caller may send it again. ``pressure()`` tells the endpoint's load
  shedding to refuse new messages before that, once ``max_waiting`` runs wait
  for a slot of the group.
- **Conversations.** With ``conversations``, a ``Conversations`` registry
  made with the host's runner, a message is a turn of its conversation, A2A's
  context id: its run goes on from where the conversation's last turn left
  it, and an answer to a question the agent asked resumes the step that asked
  (``flowgentic.tools.conversations``). A2A gives every message a context id,
  and the endpoint makes one for a message that names none, so a context id
  this side does not keep starts a new conversation under that id, whether it
  is new or has expired here. A message to a conversation whose turn is
  running, or a new one past the registry's bound, is rejected as ``BUSY``.
  Without a registry, every message runs afresh, and its context id only
  labels its lineage.

The endpoint starts the host before it serves and drains it when it stops,
unless ``owns_host=False``: the application then starts the host before the
endpoint, and stops it after, and keeps its full report.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable, Iterable
from functools import partial
from typing import TYPE_CHECKING, Any

from flowgentic.a2a import _wire
from flowgentic.tools.agents import Incoming, output_text
from flowgentic.tools.conversations import ConversationRefused, Conversations

if TYPE_CHECKING:
	from a2a_hpc.api import AgentRequest

__all__ = [
	"BUSY",
	"DEADLINE_PASSED",
	"FlowgenticAgents",
	"message_input",
	"message_text",
	"run_id",
]

log = logging.getLogger(__name__)

# What a reject and an expired run say. a2a-hpc's own Flowgentic adapter says
# the same, so a caller reads both alike: ``A2AAgents`` takes a reject that
# starts with ``BUSY`` as ``busy``, and a failure that says
# ``DEADLINE_PASSED`` as ``timeout``.
BUSY = "busy, retry later"
DEADLINE_PASSED = "the caller's deadline passed before the agent finished"
# What a run that left its host says: ``A2AAgents`` reads it as ``lost``, as a
# caller in one process does.
_LEFT = "the agent left its host, to resume elsewhere"

# The key of a Flowgentic task's interrupt value in a LangGraph run
# (``flowgentic.langgraph.PENDING_KEY``): a task's, not a question.
_PENDING = "flowgentic_pending"


def message_text(request: AgentRequest) -> str:
	"""The message's text parts, one per line."""
	return "\n".join(_wire.texts(request.message.parts))


def message_input(request: AgentRequest) -> dict:
	"""The default input of a called agent: ``{"messages": [{"role": "user",
	"content": <text>}]}``. Flowgentic's ``LoopRunner`` takes it, and so does a
	LangGraph graph whose state is ``MessagesState``. A graph with another state
	needs its own ``input_for``."""
	return {"messages": [{"role": "user", "content": message_text(request)}]}


def run_id(request: AgentRequest) -> str:
	"""The Flowgentic id of the run that answers ``request``:
	``<agent id>:<task id>:<message id>``, or ``<agent id>:<task id>`` for a
	message with no id. Each message, a follow-up on a task included, is a run
	of its own."""
	base = f"{request.agent_id}:{request.task_id}"
	mid = request.message.message_id
	return f"{base}:{mid}" if mid else base


def _question(interrupts: tuple) -> str:
	"""What an interrupted run asks: its interrupts' values, as text, a value
	that is not a string as JSON, and several joined by `` | ``. A LangGraph
	run that asks while its tasks run stops on both: the tasks' interrupts are
	Flowgentic's, not questions."""
	values = [getattr(i, "value", i) for i in interrupts]
	values = [v for v in values if not (isinstance(v, dict) and _PENDING in v)]
	if not values:
		return "the agent needs input"
	return " | ".join(
		v if isinstance(v, str) else json.dumps(v, default=str, ensure_ascii=False)
		for v in values
	)


class FlowgenticAgents:
	"""Flowgentic agents that can be called over A2A: an a2a-hpc ``Agents``
	whose agents run in ``host``. See the module's docstring.

	- ``accepts(agent_id)``: which agent ids this process serves; all by
	  default.
	- ``input_for(request)``: the run's input, from the a2a-hpc
	  ``AgentRequest``; ``message_input`` by default. With ``conversations``,
	  what it makes is the ``Turn``'s ``input``, and by default the turn has
	  none: the runner gives the agent the message's text.
	- ``reply_for(output)``: the reply, as a string or as A2A parts, from what
	  the runner returned: its text by default
	  (``flowgentic.tools.agents.output_text``).
	- ``group``: the host's group of slots for the runs; ``None``, the default
	  group. The host must have it.
	- ``max_waiting``: how many runs may wait for a slot of the group before
	  ``pressure()`` asks the endpoint to refuse new messages; by default the
	  group's cap, so a call waits about one run at most.
	- ``start_margin_s``: a run still waiting for a slot this long before its
	  caller's deadline is dropped then.
	- ``owns_host``: whether the endpoint starts the host and drains it at its
	  stop (``True``), or the application does (``False``).
	- ``conversations``: a ``Conversations`` registry made with the host's
	  runner, to keep conversations; the application closes it
	  (``aclose()``) after the endpoint and the host have stopped.

	A run's end becomes the task's: done, a ``reply`` artifact (completed);
	interrupted, input-required with what it asks; failed, failed with its
	error; cancelled, canceled. A run that leaves its host
	(``stop(leave=True)``) fails the task: it cannot answer from another
	process."""

	def __init__(
		self,
		host: Any,
		*,
		accepts: Callable[[str], bool] | None = None,
		input_for: Callable[[AgentRequest], Any] | None = None,
		reply_for: Callable[[Any], str | Iterable[Any]] | None = None,
		group: str | None = None,
		max_waiting: int | None = None,
		start_margin_s: float = 0.05,
		owns_host: bool = True,
		conversations: Conversations | None = None,
	) -> None:
		from flowgentic.host import Agent, AgentState, QueueFull

		self._api = _wire.api()
		self._agent, self._pending, self._queue_full = (
			Agent,
			AgentState.PENDING,
			QueueFull,
		)
		cap = host.slots(group).cap  # ValueError for a group the host does not have
		if conversations is not None and host.runner is not conversations.runner:
			raise ValueError(
				"the conversations' runner is not the host's: make the registry "
				"with the runner that runs the called agents"
			)
		if max_waiting is not None and max_waiting < 0:
			raise ValueError("max_waiting must be None or at least 0")
		self.host = host
		self.group = group
		self._accepts = accepts or (lambda _agent_id: True)
		self.input_for = input_for  # None: message_input, or no Turn input
		self.reply_for = reply_for or output_text
		self.max_waiting = cap if max_waiting is None else max_waiting
		self.start_margin_s = max(0.0, start_margin_s)
		self.owns_host = owns_host
		self.conversations = conversations
		self.in_flight = 0  # runs submitted and not ended: live or waiting
		self.expired = 0  # runs given up at their caller's deadline
		self.busy = 0  # messages rejected as busy
		self._started = False

	@property
	def owns_collector(self) -> bool:
		"""Whether the host tunes and freezes the process's collector, as with
		Flowgentic's default ``Collector()``: the endpoint then leaves it
		alone. A host with ``collector=None``, or ``Collector(freeze=False)``,
		leaves it to the endpoint's setting."""
		collector = getattr(self.host, "collector", None)
		return collector is not None and bool(getattr(collector, "freeze", False))

	def pressure(self) -> float:
		"""1.0, refuse new messages, once every slot of the group is taken and
		``max_waiting`` runs wait for one, to start or to resume; else 0.0.
		Read from the host's slots, so the host's other agents in the group, and
		suspended runs that resume, count too."""
		s = self.host.slots(self.group)
		full = s.live >= s.cap and s.waiting + s.resuming >= self.max_waiting
		return 1.0 if full else 0.0

	def get(self, agent_id: str) -> FlowgenticAgents | None:
		return self if self._accepts(agent_id) else None

	async def start(self) -> None:
		"""Start the host, if this owns it. The endpoint calls it before it
		serves."""
		if self.owns_host:
			await self.host.start()
		self._started = True

	async def stop(self) -> dict | None:
		"""The endpoint has cancelled the runs still going: drain the host, if
		this owns it, and summarize. Without the host, only this adapter's own
		counts."""
		if not self._started:
			return None
		self._started = False
		counts = {"expired": self.expired, "busy": self.busy}
		if not self.owns_host:
			return {**counts, "in_flight": self.in_flight}
		report = await self.host.stop(drain=True)
		return {
			"outcomes": dict(report.outcomes),
			"errors": dict(report.errors),
			"states": report.states,
			**counts,
		}

	async def handle(self, request: AgentRequest, updater: Any) -> None:
		"""Run one message, and report its end with ``updater``."""
		loop = asyncio.get_running_loop()
		if request.deadline is not None and request.deadline <= loop.time():
			self.expired += 1  # nobody waits for its answer: never start it
			await updater.failed(_wire.say(updater, DEADLINE_PASSED))
			return
		meta = self._api.CallMeta.of(request)
		context_id = request.context_id or None
		came = Incoming(
			caller=meta.caller,
			hops=meta.hops,
			deadline=request.deadline,
			trace=dict(meta.trace),
			agent_id=request.agent_id,
			conversation=context_id,
			key=request.message.message_id,
		)
		rid = run_id(request)
		conversation: tuple[str, str] | None = None
		if self.conversations is not None and context_id is not None:
			try:
				named = await self._begin(request.agent_id, context_id)
			except ConversationRefused as exc:
				if exc.status == "busy":
					self.busy += 1
					text = f"{BUSY}: {exc.text}"
				else:
					text = exc.text
				await updater.reject(_wire.say(updater, text))
				return
			conversation = (request.agent_id, named)
		try:
			if conversation is not None:
				turn_input = None if self.input_for is None else self.input_for(request)
				agent_input = self.conversations.turn(
					*conversation, message_text(request), turn_input
				)
			else:
				agent_input = (self.input_for or message_input)(request)
			kwargs = {} if self.group is None else {"group": self.group}
			future = came.context().run(
				self.host.submit, self._agent(rid, agent_input), **kwargs
			)
		except self._queue_full:
			self._release(conversation)
			self.busy += 1
			await updater.reject(_wire.say(updater, BUSY))
			return
		except RuntimeError as exc:  # the host is not running, or stops
			self._release(conversation)
			await updater.failed(_wire.say(updater, f"the agents' host: {exc}"))
			return
		except BaseException:
			self._release(conversation)
			raise
		self.in_flight += 1
		future.add_done_callback(self._ended)
		if conversation is not None:
			future.add_done_callback(partial(self._turn_ended, conversation))
		expired = False

		def expire() -> None:
			nonlocal expired
			if not future.done():
				expired = True
				self.expired += 1
				came.give_up()  # the run's own calls first
				future.cancel()  # a waiting run never starts; a live one ends

		def expire_waiting() -> None:
			# A slot freed at the deadline, as by a caller that gave up, would
			# otherwise start this run after its own caller had given up.
			try:
				waiting = self.host.states.state(rid) == self._pending
			except KeyError:  # not tracked any more: it ended
				waiting = False
			if waiting:
				expire()

		timers = []
		if request.deadline is not None:
			timers.append(loop.call_at(request.deadline, expire))
			if self.start_margin_s > 0:
				timers.append(
					loop.call_at(request.deadline - self.start_margin_s, expire_waiting)
				)
		try:
			result, output = await asyncio.shield(future)
		except asyncio.CancelledError:
			task = asyncio.current_task()
			if expired and not (task is not None and task.cancelling()):
				await updater.failed(_wire.say(updater, DEADLINE_PASSED))
				return
			# A2A's CancelTask, or the endpoint stopping: give the run's calls
			# up, then end the run.
			came.give_up()
			future.cancel()
			raise
		finally:
			for timer in timers:
				timer.cancel()
		status = result.status
		if status == "done":
			reply = self.reply_for(output)
			parts = (
				_wire.text_parts(updater, reply)
				if isinstance(reply, str)
				else list(reply)
			)
			await updater.add_artifact(parts, name="reply")
		elif status == "interrupted":
			await updater.requires_input(
				_wire.say(updater, _question(result.interrupts))
			)
		elif status == "cancelled":
			await updater.cancel()
		elif status == "left":
			await updater.failed(_wire.say(updater, _LEFT))
		else:
			error = result.error or result.callback_error or "the agent failed"
			await updater.failed(_wire.say(updater, error))

	async def _begin(self, agent_id: str, context_id: str) -> str:
		"""Take the conversation's lock for a message: go on with one kept
		here, or start one under the context id. One that expires as the
		message comes starts afresh too."""
		registry = self.conversations
		new = (agent_id, context_id) not in registry
		try:
			return await registry.begin(agent_id, context_id, new=new)
		except ConversationRefused as exc:
			if exc.status != "lost" or new or registry.closed:
				raise
			return await registry.begin(agent_id, context_id, new=True)

	def _release(self, conversation: tuple[str, str] | None) -> None:
		if conversation is not None:
			self.conversations.release(*conversation)

	def _ended(self, _future: asyncio.Future) -> None:
		self.in_flight -= 1

	def _turn_ended(
		self, conversation: tuple[str, str], future: asyncio.Future
	) -> None:
		# The runner saved the turn's state if the run ended done, or
		# interrupted, asking.
		status = None if future.cancelled() else future.result()[0].status
		self.conversations.end(
			*conversation,
			kept=status in ("done", "interrupted"),
			asked=status == "interrupted",
		)
