"""Calls to other agents, as a tool kind.

``agent_tool()`` declares a tool that the model calls as ``call_agent(agent_id,
message)``: it sends ``message`` to the agent ``agent_id``, wherever that agent
runs, and returns its reply. It runs on a ``ToolRuntime`` given a transport,
``ToolRuntime(agents=transport)``, beside task and MCP tools:

- **Keyed.** A call is keyed as a task call is: by the agent, the framework's
  step that made it and the tool call's id. The key is the message's id. A
  call made again with the same key, as LangGraph does when it resumes an
  agent, gets the first call's reply and sends nothing: a resume or a retry
  never sends a second message.
- **Suspended or held.** ``suspend=True`` suspends the caller while its call is
  out, as a task tool does: it suspends once the call is sent, so that its
  saved state holds the call's task id, and on resume it reads the reply. A
  resume that finds no reply in the runtime, as in another process, fetches it
  by that task id. Held, the agent waits in memory and reads the reply at once.
- **A hop limit.** Each call carries a hop count, the calls before it in its
  chain: 0 from an agent that no call started, and a called run's calls carry
  its own plus one. A call with ``max_hops`` calls before it is not sent, and
  the model reads a failed reply. It bounds a chain's depth, not its breadth:
  the runtime's ``TaskOrder`` bounds the calls an agent makes at once.
- **The caller's deadline.** A called run's calls get at most what is left of
  its own deadline, and a tool's ``deadline_s`` bounds each call. A call
  carries the seconds it has left when sent, not a time, so clocks on different
  nodes do not matter.
- **Cancel on a give-up only.** The runtime cancels a sent call at its
  deadline, and when the caller's own run is given up by its caller
  (``Incoming.give_up``), so a cancel passes down a chain of calls. Dropping a
  wait never cancels a sent call: not a suspension, not a host's stop, not
  the end of the event loop. Such a call runs on, as a started task does, and
  a caller that resumes from its saved task id finds its reply.
- **A record per call** (``AgentCallRecord``), through the runtime's
  ``add_listener``; **admission** by the runtime's ``TaskOrder``; and an
  ``execute_tool`` span, whose trace context goes with the call.

The transport is a protocol of three calls, ``AgentTransport``: ``send``,
``fetch`` and ``cancel``. Flowgentic's core ships one, ``InProcessAgents``,
which runs each call as an agent of a host in the same process; it needs no
network. A transport across processes, such as A2A's, is an extra's.

A called run learns of the call that started it from ``Incoming``: the code
that serves calls submits the run to its host in ``Incoming.context()``, and
the run's own calls read it with ``incoming()``. The host records the run's
lineage from it: its caller's run id, the agent id it was called by, its
conversation and its hop count go into its ``AgentResult`` and its
``invoke_agent`` span, which joins the caller's trace. ``write_trace`` and
``read_trace`` write a trace context into the dict a transport carries, and
read it back.

A call may go on with a conversation (``AgentCall.conversation``): its callee
then goes on from where the conversation's last message left it, as its
reply's ``conversation`` names it. An agent tool made with
``conversations=True`` lets the model name one. See
``flowgentic.tools.conversations``.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import uuid
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, Protocol, get_args

from opentelemetry import context as otel_context
from pydantic import BaseModel, Field

from flowgentic import _agents, _telemetry
from flowgentic._agents import _incoming
from flowgentic.tools.conversations import ConversationRefused, Conversations

if TYPE_CHECKING:
	from flowgentic.tools import TaskInfo

__all__ = [
	"AgentArgs",
	"AgentCall",
	"AgentCallRecord",
	"AgentReply",
	"AgentTool",
	"AgentTransport",
	"ConversationArgs",
	"InProcessAgents",
	"Incoming",
	"agent_tool",
	"incoming",
	"read_trace",
	"write_trace",
]

log = logging.getLogger(__name__)

ReplyStatus = Literal[
	"working",
	"completed",
	"input_required",
	"failed",
	"rejected",
	"canceled",
	"busy",
	"lost",
	"timeout",
]
STATUSES: frozenset[str] = frozenset(get_args(ReplyStatus))


# --- what goes over a transport ------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AgentReply:
	"""What a transport says of a call.

	``status``:

	- ``working``: the callee has the task, which has not ended yet;
	- ``completed``: the callee answered, with ``text``;
	- ``input_required``: the callee asks for input or authorization, in ``text``;
	- ``failed``: the callee failed, or the transport did, or it was never sent;
	- ``rejected``: the callee refused the call;
	- ``canceled``: the call's task was cancelled;
	- ``busy``: the callee's side refused the call for now, so nothing ran;
	- ``lost``: the callee's side is gone, or no longer keeps the task;
	- ``timeout``: the caller's deadline passed.

	``input_required`` stands for A2A's input-required and auth-required. A
	call never sent, past its hop limit or refused by its order, is
	``failed``; one with no time left to send it, ``timeout``.

	``task_id``: the callee's task, once it has one. ``data``: the transport's
	own parts of the reply, if any. ``conversation``: the conversation the
	call went on with, or started, when the callee's side keeps
	conversations: a caller sends it with its next message to go on."""

	status: ReplyStatus
	text: str = ""
	task_id: str | None = None
	data: Any = None
	conversation: str | None = None

	def __post_init__(self) -> None:
		if self.status not in STATUSES:
			raise ValueError(
				f"a reply's status is one of {sorted(STATUSES)}, not {self.status!r}"
			)

	@property
	def ended(self) -> bool:
		"""Whether the call has ended, or asks for input: anything but
		``working``."""
		return self.status != "working"

	@property
	def ok(self) -> bool:
		"""Whether the callee answered."""
		return self.status == "completed"


@dataclass(frozen=True, slots=True)
class AgentCall:
	"""One call to another agent, as the runtime gives it to a transport.

	``agent_id``: the callee. ``key``: the call's key, which a transport uses as
	the message's id: the same key again is the same call. ``caller``: the
	caller's run id. ``hops``: the calls before this one in its chain, 0 from
	an agent that no call started. ``deadline_s``: the
	seconds the call had left when the runtime built it, or ``None`` for no
	deadline. ``trace``: the trace context of the call's ``execute_tool`` span,
	a W3C carrier. ``conversation``: the conversation the message goes on
	with, as a reply named it, or ``None`` for a new one."""

	agent_id: str
	message: str
	key: str
	caller: str | None = None
	hops: int = 0
	deadline_s: float | None = None
	trace: Mapping[str, str] = field(default_factory=dict)
	conversation: str | None = None


class AgentTransport(Protocol):
	"""How a ``ToolRuntime`` reaches other agents.

	Every call takes the ``AgentCall`` it is about. None of them raises for a
	call's own failure: each says so in its reply's status."""

	async def send(self, call: AgentCall) -> AgentReply:
		"""Send the call, and return once the callee has it: a reply with its
		``task_id``, ``working`` or already ended. Refused or unreachable:
		``busy``, ``rejected`` or ``lost``, with no task id.

		A call whose ``key`` was sent before gets that call's task, and nothing
		runs again, but only while the callee's side keeps the task, as an
		A2A endpoint keeps ended tasks for a while, in memory. Past that, or
		after the callee's side restarts, the same key runs the call again: a
		call is delivered at least once, so a callee with side effects must
		allow for a second run. That is why a resume fetches by task id, and
		never sends again.

		A ``send`` cancelled before it returns, at the call's deadline or when
		its caller's run is given up, must undo itself: the runtime has no task
		id to cancel, so if the callee may already have the message, the
		transport cancels that task itself, by the call's key."""
		...

	async def fetch(self, call: AgentCall, task_id: str) -> AgentReply:
		"""The reply of the call's task, once the task has ended or asks for
		input: wait for it. From any process that can reach the callee; a task
		the callee's side no longer keeps is ``lost``, and is never sent again.
		The reply's ``task_id`` is the task's latest: a transport that sends a
		call again to a callee's side that restarted may give it a new one.
		Cancelling ``fetch`` only stops the wait: the task runs on, until
		``cancel``."""
		...

	async def cancel(self, call: AgentCall, task_id: str) -> None:
		"""Cancel the call's task; nothing if it has ended or is not kept.
		The runtime calls it when the caller gives the call up: at the call's
		deadline, or when the caller's own run is given up by its caller
		(``Incoming.give_up``), or when the transport fails the call after it
		was sent. Never when the caller suspends or stops waiting. The runtime
		runs it in the background, so a cancel that hangs holds no caller; a
		transport bounds its own."""
		...


# --- the tool --------------------------------------------------------------------


DESCRIPTION = "Send a message to another agent by its id; returns its reply."
CONVERSING = (
	"Send a message to another agent by its id; returns its reply and the "
	"conversation it belongs to. Leave conversation out to start a new "
	"conversation; to go on with one, as to answer the agent's question, give "
	"the conversation its reply named."
)


class AgentArgs(BaseModel):
	"""The arguments the model gives a call to another agent."""

	agent_id: str = Field(description="The id of the agent to send the message to.")
	message: str = Field(description="The message to send.")


class ConversationArgs(AgentArgs):
	"""The arguments of a call that may go on with a conversation."""

	conversation: str | None = Field(
		default=None,
		description="The conversation to go on with, as the agent's last reply "
		"named it; leave it out to start a new one.",
	)


@dataclass(frozen=True, slots=True)
class AgentTool:
	"""A tool that sends a message to another agent and returns its reply
	(``ToolRuntime.call_agent``). See the module's docstring.

	``suspend``: whether the caller suspends while its call is out: a bool, or
	a function of the caller's id and the call's arguments, asked again when
	the agent resumes, so it must give the same answer for the same call.
	``deadline_s``: the most seconds a call may take, from when the runtime
	gets it; a called run's calls also get no more than its own deadline has
	left. ``None``, the default, sets no deadline of the tool's own.
	``args_schema``: a pydantic model of the arguments the model sees, with an
	``agent_id`` and a ``message``; ``AgentArgs`` by default. A model of the
	application's own can narrow them, such as to the agents it may call.
	``output(reply)``: what the model reads of a completed reply, its text by
	default. Any other reply reaches the model as the call's failure, with its
	status and text. ``conversations``: whether the model may go on with a
	conversation: its arguments then take an optional ``conversation``
	(``ConversationArgs``; an ``args_schema`` of the application's own needs
	the field), and what it reads of a reply names the reply's conversation,
	after the text, so that it can answer a question the callee asked
	(``input_required``) in the same conversation. With ``output``, a
	completed reply is what ``output`` makes of it, and the reply has its
	``conversation``."""

	name: str = "call_agent"
	description: str = DESCRIPTION
	suspend: bool | Callable[[str, dict[str, Any]], bool] = False
	deadline_s: float | None = None
	args_schema: Any = AgentArgs
	output: Callable[[AgentReply], Any] | None = None
	conversations: bool = False

	def __post_init__(self) -> None:
		if self.deadline_s is not None and not self.deadline_s > 0:
			raise ValueError(
				f"agent tool {self.name}: deadline_s is {self.deadline_s}, not more "
				"than 0 seconds"
			)

	def suspends(self, agent_id: str, args: dict[str, Any]) -> bool:
		"""Whether this call suspends its agent."""
		if callable(self.suspend):
			return bool(self.suspend(agent_id, args))
		return self.suspend

	def reads(
		self, reply: AgentReply, args: Mapping[str, Any] | None = None
	) -> tuple[bool, Any]:
		"""What the model reads of ``reply``, and whether it is the call's
		result (``True``) or its failure. ``args``: the call's arguments, by
		which a model that named a conversation the callee did not go on with
		is told so. ``output`` may raise, as for a task tool: the model then
		reads its error."""
		note = ""
		named = (args or {}).get("conversation") if self.conversations else None
		if self.conversations and reply.conversation is not None:
			note = f"\n(conversation: {reply.conversation})"
		elif named and reply.status in ("completed", "input_required"):
			note = (
				f"\n(conversation {named} was not kept there: the agent started "
				"afresh, with no conversation)"
			)
		if reply.ok:
			if self.output is not None:
				return True, self.output(reply)
			return True, reply.text + note
		said = f": {reply.text}" if reply.text else ""
		if reply.status == "input_required":
			if self.conversations and reply.conversation is not None:
				note = (
					f"\n(conversation: {reply.conversation}; answer in this "
					"conversation)"
				)
			return False, f"{self.name}: the agent asks for input{said}"[
				: 500 - len(note)
			] + note
		return False, f"{self.name} failed: {reply.status}{said}"[
			: 500 - len(note)
		] + note


def agent_tool(
	*,
	name: str = "call_agent",
	description: str | None = None,
	suspend: bool | Callable[[str, dict[str, Any]], bool] = False,
	deadline_s: float | None = None,
	args_schema: Any = None,
	output: Callable[[AgentReply], Any] | None = None,
	conversations: bool = False,
) -> AgentTool:
	"""Declare a tool that calls other agents. See ``AgentTool`` for the
	options."""
	return AgentTool(
		name=name,
		description=description or (CONVERSING if conversations else DESCRIPTION),
		suspend=suspend,
		deadline_s=deadline_s,
		args_schema=args_schema or (ConversationArgs if conversations else AgentArgs),
		output=output,
		conversations=conversations,
	)


# --- the record ------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AgentCallRecord:
	"""One call to another agent, for a runtime's listeners.

	``info`` names the caller (``info.agent_id``, also ``caller``), the tool
	call (``info.call_id``) and the call's key (``info.key``), as a task's
	record does. ``callee``, ``hops`` and ``deadline_s`` are what the call
	carried, and ``task_id`` the callee's task, once it had one.

	``outcome`` is the reply's status, or ``refused`` for a call never sent:
	past the hop limit, or refused by the runtime's order. ``reply`` is the
	reply, ``None`` for a call stopped from outside (``canceled``), as by the
	end of the event loop.

	Times are ``time.time()`` in the caller's process. ``t_commit``: when the
	caller committed to the call, as for a task (``TaskRecord``).
	``t_submit``: when the runtime got the call. ``t_admit``: when its order
	admitted it. ``t_send``: when the callee had it, as the transport's
	``send`` returned; ``None`` for a call never sent, and for one resumed by
	its task id, which this runtime did not send. ``t_end``: when the runtime
	had the reply, or gave the call up."""

	info: TaskInfo
	callee: str
	hops: int
	t_submit: float
	t_end: float
	outcome: str
	reply: AgentReply | None = None
	task_id: str | None = None
	deadline_s: float | None = None
	t_commit: float | None = None
	t_admit: float | None = None
	t_send: float | None = None

	@property
	def caller(self) -> str:
		"""The calling agent's id."""
		return self.info.agent_id

	@property
	def ok(self) -> bool:
		"""Whether the callee answered."""
		return self.outcome == "completed"


# --- the called side -------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Incoming:
	"""The call that started a called run, as that run's own calls and its
	host see it.

	``caller``: the caller's run id. ``hops``: the call's hop count, the calls
	before it in its chain, so the run's own calls carry one more: an ``int``
	of 0 or more, else ``ValueError``. ``deadline``: when the call must end,
	on the clock of the event loop the run is on (``loop.time()``), or
	``None``. ``trace``: the caller's trace context, a W3C carrier
	(``write_trace``), kept as a dict. ``agent_id``: the agent the call named,
	the run's logical agent, as distinct from the run's own id.
	``conversation``: the conversation the call's message continues. ``key``:
	the call's key, the message's id (``AgentCall.key``), which joins the run
	to its caller's call record. They mirror ``AgentCall``'s fields, and a
	transport across processes sets them from what its message carries, as
	A2A's agent id, context id, message id and metadata. Each of
	``caller``, ``agent_id``, ``conversation`` and ``key`` is a string, or
	``None`` when the message carried none: an empty string is ``None``, and
	anything else is a ``TypeError``.

	The code that serves calls submits the called run to its host in
	``context()``, as ``incoming.context().run(host.submit, agent)``, with
	``group="called"`` for a host that gives called runs a group of their own:
	``AgentHost.submit`` runs the agent in a copy of the caller's context, so
	its own calls find this one there (``incoming()``), its spans join the
	caller's trace, and its host records its lineage in its ``AgentResult``
	(``caller``, ``callee``, ``conversation``, ``hops`` and ``call_key``, as
	the caller's call record names them) and on its ``invoke_agent`` span. The lineage is the first run's to start in the
	call's context: an agent that the run submits to a host itself inherits
	the call for its own calls (their hop count, deadline and give-up), but
	is not a called run, so its result and span name no caller. When the
	run's caller gives the call up, as with A2A's CancelTask, the serving code
	calls ``give_up()`` before it cancels the run."""

	caller: str | None = None
	hops: int = 0
	deadline: float | None = None
	trace: Mapping[str, str] = field(default_factory=dict)
	agent_id: str | None = None
	conversation: str | None = None
	key: str | None = None
	# The run's calls that are out, by key: how to cancel each; and whether
	# the run was given up.
	_out: dict[str, Callable[[], None]] = field(
		default_factory=dict, init=False, repr=False, compare=False
	)
	_gave_up: list[bool] = field(
		default_factory=lambda: [False], init=False, repr=False, compare=False
	)
	# The id of the run the call started: the first to start in its context.
	_run: list[str | None] = field(
		default_factory=lambda: [None], init=False, repr=False, compare=False
	)

	def __post_init__(self) -> None:
		hops = self.hops
		if isinstance(hops, bool) or not isinstance(hops, int) or hops < 0:
			raise ValueError(f"a call's hops are an int of 0 or more, not {hops!r}")
		for name in ("caller", "agent_id", "conversation", "key"):
			value = getattr(self, name)
			if value == "":
				object.__setattr__(self, name, None)
			elif value is not None and not isinstance(value, str):
				raise TypeError(f"a call's {name} is a string or None, not {value!r}")
		object.__setattr__(self, "trace", dict(self.trace or {}))

	@classmethod
	def of(cls, call: AgentCall) -> Incoming:
		"""What a call tells the run it starts, as it arrives: its deadline is
		the seconds it carries from now, on the running loop's clock."""
		deadline = None
		if call.deadline_s is not None:
			deadline = asyncio.get_running_loop().time() + call.deadline_s
		return cls(
			caller=call.caller,
			hops=call.hops,
			deadline=deadline,
			trace=dict(call.trace),
			agent_id=call.agent_id,
			conversation=call.conversation,
			key=call.key,
		)

	def left(self) -> float | None:
		"""The seconds the call has left now, on the running loop's clock, or
		``None`` with no deadline."""
		if self.deadline is None:
			return None
		return self.deadline - asyncio.get_running_loop().time()

	def context(self) -> contextvars.Context:
		"""A copy of the current context, with this call in it and its trace
		context current: submit the called run in it."""
		ctx = contextvars.copy_context()
		ctx.run(_enter, self)
		return ctx

	def give_up(self) -> None:
		"""The run's caller gave the call up: cancel the calls the run has
		out, and those it sends from now on, so the cancel passes down the
		chain. Call it when cancelling a run for its caller, not when its host
		stops: a stopped run's calls run on."""
		self._gave_up[0] = True
		out = list(self._out.values())
		self._out.clear()
		for cancel in out:
			cancel()

	@property
	def given_up(self) -> bool:
		"""Whether the run's caller gave the call up."""
		return self._gave_up[0]

	def _watch(self, key: str, cancel: Callable[[], None]) -> None:
		"""Note a call the run has out: ``cancel()`` cancels it."""
		if self._gave_up[0]:
			cancel()
		else:
			self._out[key] = cancel

	def _unwatch(self, key: str) -> None:
		self._out.pop(key, None)

	def _started(self, run_id: str) -> bool:
		"""Whether the run ``run_id``, starting in this call's context, is the
		run the call started: the first to start in it, or that run again."""
		if self._run[0] is None:
			self._run[0] = run_id
		return self._run[0] == run_id


def _enter(call: Incoming) -> None:
	_incoming.set(call)
	if call.trace:
		otel_context.attach(read_trace(call.trace))


def incoming() -> Incoming | None:
	"""The call that started the current run, or ``None`` for a run no call
	started."""
	return _agents.incoming()


# --- trace context over a transport ------------------------------------------------


def write_trace(carrier: dict[str, str] | None = None) -> dict[str, str]:
	"""Write the current trace context into ``carrier``, a new dict by
	default, and return it, as the process's propagators write it: by
	default, W3C trace context (``traceparent``, and ``tracestate`` if any)
	and baggage, if any. What they wrote into ``carrier`` before goes first.

	A transport carries it with a message, as the runtime fills
	``AgentCall.trace`` from the call's ``execute_tool`` span. With no span
	current, as with no OpenTelemetry SDK, it writes no trace context."""
	return _telemetry.inject_context(carrier)


def read_trace(carrier: Mapping[str, object]) -> otel_context.Context:
	"""The trace context in a carrier that ``write_trace`` wrote, as an
	OpenTelemetry context: a span started in it, as with
	``tracer.start_as_current_span(name, context=read_trace(carrier))``,
	joins the writer's trace, under the span that was current there. A carrier
	with no readable trace context gives a context with no span, in which a
	span starts a trace of its own.

	A called run needs neither: ``Incoming.context()`` makes the trace in
	``Incoming.trace`` current for it. A transport reads a carrier for spans of
	its own, such as the serving side's around a message."""
	return _telemetry.extract_context(carrier)


# --- the in-process transport ----------------------------------------------------

# The key of a Flowgentic task's interrupt value in a LangGraph run
# (``flowgentic.langgraph.PENDING_KEY``), which this module does not import.
_PENDING = "flowgentic_pending"


def output_text(output: Any) -> str:
	"""A finished agent's answer as text: a string as it is; the last
	message's content of a ``LoopOutput``, or of a LangGraph state's
	``messages``; a structured answer, or anything else, as JSON."""
	if isinstance(output, str):
		return output
	structured = getattr(output, "structured_response", None)
	if structured is not None:
		dump = getattr(structured, "model_dump_json", None)
		return dump() if callable(dump) else json.dumps(structured, default=str)
	messages = getattr(output, "messages", None)
	if messages is None and isinstance(output, Mapping):
		messages = output.get("messages")
	if messages:
		last = messages[-1]
		content = (
			last.get("content")
			if isinstance(last, Mapping)
			else getattr(last, "content", None)
		)
		if isinstance(content, str):
			return content
		if content is not None:
			return json.dumps(content, default=str)
	return json.dumps(output, default=str)


class _Task:
	__slots__ = ("came", "conversation", "future", "key", "reply")

	def __init__(
		self,
		key: str,
		future: asyncio.Future,
		came: Incoming,
		conversation: tuple[str, str] | None = None,
	) -> None:
		self.key = key
		self.future: asyncio.Future | None = future
		self.came: Incoming | None = came
		self.reply: AgentReply | None = None
		self.conversation = conversation  # the callee's id and the conversation's


class InProcessAgents:
	"""A transport to agents that a host in this process runs: each call is a
	run of its own in ``host``, a started ``AgentHost``, made with
	``host.submit``. For tests, and for agents that call each other in one
	process. It needs no network.

	A called run's id is the callee's id and the task's, ``<agent>:<task>``,
	and its input the message, or what ``input(call)`` makes of the call: a
	LangGraph callee takes a state, such as
	``{"messages": [HumanMessage(call.message)]}``. It runs in
	``Incoming.context()``, so its own
	calls carry its hop count and what is left of its deadline, and its
	``invoke_agent`` span is a child of the caller's ``execute_tool`` span.

	``group``: the host's group of slots that called runs go to (``None``,
	the default group). The host must have it when the transport is made,
	and as it runs: one that started without it rejects the calls. A host
	whose agents call one another gives its called runs a group of their own
	(``AgentHost(groups={"called": n})``), so callers cannot hold every slot
	their calls need. A called run that calls in turn holds its group's
	slot while it waits, so chains of calls also need callers that suspend
	(``agent_tool(suspend=True)``) on a host with ``count_suspended=False``,
	under its ``max_suspended``. Called runs that wait for their own calls in
	place keep their slots, and can still fill their group and wait for good.

	``accepts(agent_id)``: whether an agent id can be called; one it refuses
	gets ``rejected``. ``text(output)``: a finished run's answer, as text
	(``output_text`` by default). A run that fails, is interrupted or is
	cancelled replies ``failed``, ``input_required`` (the interrupts' values,
	as text) or ``canceled``; one that leaves its host (``stop(leave=True)``),
	``lost``, as one whose host is not running. A host that refuses the run with ``QueueFull``
	makes the reply ``busy``; one not running, ``lost``; one without
	``group``, ``rejected``. ``cancel`` gives the
	run up (``Incoming.give_up``), then cancels it.

	The transport keeps the replies of the last ``retained`` ended tasks, as
	an endpoint keeps finished tasks; an older one is ``lost``. A run is not
	cancelled at its deadline here: its caller cancels it when it gives the
	call up.

	``conversations``: a ``Conversations`` registry, made with the host's
	runner, to keep conversations (see ``flowgentic.tools.conversations``).
	Each call is then a turn of its conversation: a new one when the call
	names none. The run's input is a ``Turn``, which carries what ``input``
	makes of the call; the reply names the conversation. A second message to
	a conversation whose turn is running is ``busy``, as is a new
	conversation past the registry's bound; one that names a conversation
	the registry does not keep is ``lost``. Without a registry, a call that
	names a conversation is ``rejected``."""

	def __init__(
		self,
		host: Any,
		*,
		group: str | None = None,
		accepts: Callable[[str], bool] | None = None,
		input: Callable[[AgentCall], Any] | None = None,
		text: Callable[[Any], str] | None = None,
		retained: int = 10_000,
		conversations: Conversations | None = None,
	) -> None:
		if retained < 1:
			raise ValueError("retained must be at least 1")
		groups = getattr(host, "groups", None)
		if group is not None and groups is not None and group not in groups:
			raise ValueError(f"the host has no group {group!r}")
		runner = getattr(host, "runner", None)
		if (
			conversations is not None
			and runner is not None
			and runner is not conversations.runner
		):
			raise ValueError(
				"the conversations' runner is not the host's: make the registry "
				"with the runner that runs the called agents"
			)
		from flowgentic.host import Agent, QueueFull

		self._agent, self._queue_full = Agent, QueueFull
		self.host = host
		self.group = group
		self.accepts = accepts
		self.input = input
		self.text = text or output_text
		self.retained = retained
		self.conversations = conversations
		self._sending: dict[str, asyncio.Future] = {}  # keys taking a conversation
		self._tasks: dict[str, _Task] = {}
		self._by_key: dict[str, str] = {}
		self._ended: OrderedDict[str, None] = OrderedDict()
		self.sent = 0
		self.repeats = 0
		self.cancelled = 0

	async def send(self, call: AgentCall) -> AgentReply:
		task_id = self._by_key.get(call.key)
		if task_id is not None:
			self.repeats += 1
			return self._now(task_id)
		if self.accepts is not None and not self.accepts(call.agent_id):
			return AgentReply(
				"rejected", f"agent {call.agent_id!r} cannot be called here"
			)
		message = call.message if self.input is None else self.input(call)
		if self.conversations is None:
			# Every call runs afresh; a conversation it names only labels its
			# lineage, and the reply names none, as none is kept.
			return self._submit(call, message, None)
		if self.host.runner is not self.conversations.runner:
			return AgentReply(
				"rejected",
				"the conversations' runner is not the host's",
				conversation=call.conversation,
			)
		# A send of the same key that is taking its conversation: wait for it,
		# and this is that call again.
		while (first := self._sending.get(call.key)) is not None:
			await asyncio.wait({first})
			task_id = self._by_key.get(call.key)
			if task_id is not None:
				self.repeats += 1
				return self._now(task_id)
		sending = asyncio.get_running_loop().create_future()
		self._sending[call.key] = sending
		try:
			try:
				named = await self.conversations.begin(call.agent_id, call.conversation)
			except ConversationRefused as exc:
				return AgentReply(exc.status, exc.text, conversation=call.conversation)
			turn = self.conversations.turn(
				call.agent_id,
				named,
				call.message,
				None if self.input is None else message,
			)
			return self._submit(call, turn, (call.agent_id, named))
		finally:
			del self._sending[call.key]
			sending.set_result(None)

	def _submit(
		self, call: AgentCall, message: Any, conversation: tuple[str, str] | None
	) -> AgentReply:
		"""Submit the call's run; with a conversation, whose lock this send
		holds, free it if the run never starts."""
		named = None if conversation is None else conversation[1]
		refused: AgentReply | None = None
		try:
			task_id = uuid.uuid4().hex
			agent = self._agent(f"{call.agent_id}:{task_id}", message)
			# The run's call names its conversation, a new one's id included:
			# its lineage carries it.
			came = Incoming.of(
				call if named is None else replace(call, conversation=named)
			)
			kwargs = {} if self.group is None else {"group": self.group}
			try:
				future = came.context().run(self.host.submit, agent, **kwargs)
			except self._queue_full as exc:
				refused = AgentReply("busy", str(exc), conversation=named)
			except RuntimeError as exc:  # not running, or stopping
				refused = AgentReply("lost", str(exc), conversation=named)
			except ValueError as exc:  # the host has no such group
				refused = AgentReply("rejected", str(exc), conversation=named)
		except BaseException:
			if conversation is not None:
				self.conversations.release(*conversation)
			raise
		if refused is not None:
			if conversation is not None:
				self.conversations.release(*conversation)
			return refused
		self.sent += 1
		self._tasks[task_id] = _Task(call.key, future, came, conversation)
		self._by_key[call.key] = task_id
		future.add_done_callback(partial(self._ended_run, task_id))
		return AgentReply("working", task_id=task_id, conversation=named)

	async def fetch(self, call: AgentCall, task_id: str) -> AgentReply:
		task = self._tasks.get(task_id)
		if task is None:
			return self._lost(task_id)
		if task.reply is None:
			# Never cancels the run: a caller that gives the call up says so
			# with cancel.
			await asyncio.wait({task.future})
		return self._now(task_id)

	async def cancel(self, call: AgentCall, task_id: str) -> None:
		task = self._tasks.get(task_id)
		if task is not None and task.reply is None and not task.future.done():
			self.cancelled += 1
			task.came.give_up()  # the run's own calls go first
			task.future.cancel()  # the host cancels the run

	def _now(self, task_id: str) -> AgentReply:
		task = self._tasks.get(task_id)
		if task is None:
			return self._lost(task_id)
		if task.reply is not None:
			return task.reply
		if task.future.done():
			return self._reply(task_id, task.future, task.conversation)
		return AgentReply(
			"working",
			task_id=task_id,
			conversation=None if task.conversation is None else task.conversation[1],
		)

	@staticmethod
	def _lost(task_id: str) -> AgentReply:
		return AgentReply("lost", f"task {task_id} is not kept here", task_id=task_id)

	def _ended_run(self, task_id: str, future: asyncio.Future) -> None:
		task = self._tasks.get(task_id)
		if task is None:
			return
		task.reply = self._reply(task_id, future, task.conversation)
		task.future = task.came = None  # keeps the reply, not the run's output
		if task.conversation is not None and self.conversations is not None:
			# The runner saved the turn's state if the run ended done or
			# interrupted, asking.
			status = None if future.cancelled() else future.result()[0].status
			self.conversations.end(
				*task.conversation,
				kept=status in ("done", "interrupted"),
				asked=status == "interrupted",
			)
		self._ended[task_id] = None
		while len(self._ended) > self.retained:
			old, _ = self._ended.popitem(last=False)
			gone = self._tasks.pop(old, None)
			if gone is not None and self._by_key.get(gone.key) == old:
				del self._by_key[gone.key]

	def _reply(
		self,
		task_id: str,
		future: asyncio.Future,
		conversation: tuple[str, str] | None = None,
	) -> AgentReply:
		named = None if conversation is None else conversation[1]
		reply = partial(AgentReply, task_id=task_id, conversation=named)
		if future.cancelled():
			return reply("canceled")
		result, output = future.result()
		if result.status == "done":
			try:
				text = self.text(output)
			except Exception as exc:  # the callee's answer, unreadable
				return reply("failed", f"reply unreadable: {type(exc).__name__}: {exc}")
			return reply("completed", text)
		if result.status == "interrupted":
			values = [getattr(i, "value", i) for i in result.interrupts]
			# A LangGraph run that asks while its tasks run stops on both: the
			# tasks' interrupts are Flowgentic's, not questions.
			values = [v for v in values if not (isinstance(v, dict) and _PENDING in v)]
			question = " | ".join(v if isinstance(v, str) else repr(v) for v in values)
			return reply("input_required", question)
		if result.status == "cancelled":
			return reply("canceled")
		if result.status == "left":  # its host stopped, to resume it elsewhere
			return reply("lost", f"task {task_id} left its host")
		return reply("failed", result.error or result.status)

	def stats(self) -> dict:
		"""Runs submitted, calls sent again with a key already sent, runs
		cancelled by their callers, and replies kept."""
		return {
			"sent": self.sent,
			"repeats": self.repeats,
			"cancelled": self.cancelled,
			"retained": len(self._ended),
		}
