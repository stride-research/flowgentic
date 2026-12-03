"""Where an agent's tools run.

A tool declares where it runs by how it is made:

- **Inline:** any tool of the agent's framework, such as a LangChain ``@tool``.
  It runs in the agent's process: an ``async`` tool on its event loop, any
  other in a thread pool. For short Python.
- **Task:** ``task_tool(fn)``. ``fn`` runs as a function task: compute the
  agent waits for, such as a simulation. It runs in the agent process's
  RHAPSODY session, or, in an AsyncFlow application, as an AsyncFlow task on a
  named backend of the application's engine.
- **Service:** ``mcp_tool(name, ...)``. The call goes to the tool service
  (``flowgentic.tools.service``), one process that calls MCP tools for many
  agent processes through a supervised pool of clients
  (``flowgentic.tools.mcp``).
- **Agent:** ``agent_tool()``. The call sends a message to another agent,
  through the runtime's transport, and returns its reply
  (``flowgentic.tools.agents``).

The declarations are framework-neutral; each framework's adapter turns them
into its own tools (``flowgentic.langgraph.bind_tools`` for LangGraph).

A ``ToolRuntime`` runs them for one agent process. A task or service call is
keyed by the agent, the framework's step that made the call (its ``scope``,
LangGraph's task id) and the tool call's id, so a call made again with the
same key, as a framework does when it resumes an agent, gets the first call's
result and runs nothing, while a later step that reuses a call id, as a model
server that numbers its calls per message does, makes a new call. The runtime
keeps the outcomes of the last ``retained`` finished tasks; the tool service
keeps its own answers.

A task may also **suspend** its agent: the agent's state is saved and dropped
while the task runs, and the agent host resumes it when the task ends.

When tasks reach RHAPSODY or AsyncFlow is a policy: ``TaskOrder``.
``Immediate()`` submits each task at once. Another policy can hold tasks and
release them in an order of its choosing, such as a campaign's priorities, or
refuse them, as a budget does. Where each one runs, such as on which GPU, the
runtime's ``place`` may choose, task by task.

Each task ends in a ``TaskRecord``, its decision record: the agent and the tool
call that asked for it, its uid in RHAPSODY or AsyncFlow, and when the agent
committed to it, when it was submitted, started and ended.

In a campaign (``flowgentic.campaign``), a task's outcome outlives the process:
the runtime keeps it in the campaign before the agent is told, and a runner
that resumes an agent another process saved has the runtime ``recall`` the
agent's pending calls, so a task that ended there is found, not run again. A
model call that a later process makes again, as for an agent restarted from
its input, finds the tasks the same call made before by their tool and
arguments (``recall_turn``), though the model server gave the calls new ids.

Task tools need the ``rhapsody`` extra when they run on a session, and the
``asyncflow`` extra on an engine; declaring them, MCP tools, agent tools and
the agent processes' side of the tool service need no extra.
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
import logging
import re
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from pydantic import BaseModel
from pydantic_core import PydanticSerializationError, to_jsonable_python

from flowgentic import _agents, _rhapsody, _telemetry
from flowgentic._agents import TaskCancelled, ToolSetupError
from flowgentic.tools.agents import (
	AgentArgs,
	AgentCall,
	AgentCallRecord,
	AgentReply,
	AgentTool,
	AgentTransport,
	ConversationArgs,
	Incoming,
	InProcessAgents,
	_incoming,
	agent_tool,
	incoming,
	read_trace,
	write_trace,
)
from flowgentic.tools.conversations import (
	ConversationRefused,
	ConversationRunner,
	Conversations,
	Turn,
)

__all__ = [
	"AgentArgs",
	"AgentCall",
	"AgentCallRecord",
	"AgentReply",
	"AgentTool",
	"AgentTransport",
	"ConversationArgs",
	"ConversationRefused",
	"ConversationRunner",
	"Conversations",
	"Immediate",
	"InProcessAgents",
	"Incoming",
	"McpTool",
	"TaskCancelled",
	"TaskInfo",
	"TaskOrder",
	"TaskRecord",
	"TaskTool",
	"ToolRuntime",
	"ToolSetupError",
	"Turn",
	"agent_tool",
	"incoming",
	"mcp_tool",
	"read_trace",
	"task_tool",
	"write_trace",
]

if TYPE_CHECKING:
	from radical.asyncflow import WorkflowEngine

	from flowgentic.campaign import Campaign

log = logging.getLogger(__name__)

# The fields a task tool may give a task on an AsyncFlow engine: its backend's
# name, and the backend's own fields, AsyncFlow's ``task_description``.
_ENGINE_FIELDS = frozenset({"backend", "task_backend_specific_kwargs"})

# What a task uid keeps as it is; every other character is escaped.
_ESCAPED = re.compile(r"[^A-Za-z0-9-]")


def _escape(match: re.Match) -> str:
	c = match.group()
	if c == "/":
		return "."
	if c == "_":
		return "__"
	return f"_x{ord(c):x}_"


def _read_outcome(job: asyncio.Future) -> None:
	# The runtime reports each task's outcome itself: in its records and spans,
	# and to each call that asks. A failure that no call read, as when its agent
	# was stopped, is no error for asyncio to log.
	if not job.cancelled():
		job.exception()


class _Failed:
	"""What the runtime keeps of a task that failed: its exception, and the
	traceback it ended with. Each raise of the exception adds its caller's
	frames to the traceback, so each repeat starts again from this one."""

	__slots__ = ("error", "traceback")

	def __init__(self, error: BaseException) -> None:
		self.error = error
		self.traceback = error.__traceback__


class _Sent:
	"""How far an agent call got: the callee's task id, and when the callee
	had the call."""

	__slots__ = ("t_send", "task_id")

	def __init__(self, task_id: str | None) -> None:
		self.task_id = task_id
		self.t_send: float | None = None


# What the runtime keeps of a task cancelled once its order had admitted it.
_CANCELLED = object()
# No outcome to keep: the task never ended as a task does.
_NOTHING = object()


def _done(kept: Any, loop: asyncio.AbstractEventLoop) -> asyncio.Future:
	"""A future on ``loop`` that has already ended with the outcome the runtime
	kept: the task's value, its exception, or its cancellation."""
	future = loop.create_future()
	if kept is _CANCELLED:
		future.cancel()
	elif isinstance(kept, _Failed):
		# The same exception for every repeat, with the traceback the task
		# ended with, not one grown by the callers that raised it before.
		future.set_exception(kept.error.with_traceback(kept.traceback))
		_read_outcome(future)
	else:
		future.set_result(kept)
	return future


def _lost(tool: TaskTool, error: Exception) -> bool:
	"""Whether ``error`` means its run's worker was lost, as the tool's
	``retry_on`` says. A ``retry_on`` that raises, or that returns an awaitable,
	as an ``async`` callable does, says no, with a warning."""
	if tool.retry_on is None:
		return False
	try:
		lost = tool.retry_on(error)
	except Exception:
		log.warning(
			"retry_on of task tool %s failed on %s; the task is not run again",
			tool.name,
			type(error).__name__,
			exc_info=True,
		)
		return False
	if inspect.isawaitable(lost):
		if inspect.iscoroutine(lost):
			lost.close()  # never awaited: no warning of its own
		log.warning(
			"retry_on of task tool %s returned an awaitable, not a bool; it must "
			"be synchronous, so the task is not run again",
			tool.name,
		)
		return False
	return bool(lost)


def _over(fields: dict[str, Any], placed: Mapping[str, Any]) -> dict[str, Any]:
	"""A tool's task fields with a placement's over them: the backend's own
	fields key by key, any other field whole."""
	if not isinstance(placed, Mapping):
		raise ValueError(
			f"a placement gives a task's fields: a dict, not {type(placed).__name__}"
		)
	out = {**fields, **placed}
	specific = placed.get("task_backend_specific_kwargs")
	if isinstance(specific, Mapping):
		own = fields.get("task_backend_specific_kwargs")
		out["task_backend_specific_kwargs"] = {
			**(own if isinstance(own, Mapping) else {}),
			**specific,
		}
	return out


def _adopt(key: str, job: asyncio.Future) -> None:
	"""A task or call found by its key, running or ended, that another run of
	the agent made, as the run of a conversation's answer finds those of the
	run that asked: register it for the current agent too, so that it can
	suspend on it (``register_pending``), as a LangGraph tool does again on a
	resume, ended or not."""
	if _agents.current_agent() is not None and _agents.registered(key) is None:
		_agents.register_pending(key, job)


def _canonical(args: Mapping[str, Any]) -> str | None:
	"""``args`` as JSON with sorted keys, pydantic models and the like in
	their JSON form, and sets sorted, to compare a remade call's arguments
	with a kept task's (``ToolRuntime.recall_turn``); ``None`` for arguments
	with no JSON form, which match nothing. Values with the same JSON form are
	the same: an enum and its value, a model and a dict of its fields, a set
	and a sorted list, a date and its ISO string."""
	try:
		return json.dumps(to_jsonable_python(_sets_sorted(dict(args))), sort_keys=True)
	except (TypeError, ValueError, RecursionError, PydanticSerializationError):
		return None


def _sets_sorted(value: Any) -> Any:
	"""``value`` with each set in it, models' and dataclasses' included, as a
	list sorted by its items' JSON: a set's own order changes with each
	process's hash seed."""
	if isinstance(value, BaseModel):
		value = value.model_dump()
	elif dataclasses.is_dataclass(value) and not isinstance(value, type):
		value = dataclasses.asdict(value)
	if isinstance(value, Mapping):
		return {k: _sets_sorted(v) for k, v in value.items()}
	if isinstance(value, (list, tuple)):
		return [_sets_sorted(v) for v in value]
	if isinstance(value, (set, frozenset)):
		items = [_sets_sorted(v) for v in value]
		return sorted(
			items, key=lambda v: json.dumps(to_jsonable_python(v), sort_keys=True)
		)
	return value


def _key_part(value: str) -> str:
	# A part of a key holds no "/", so the parts of a key are always the same.
	return str(value).replace("%", "%25").replace("/", "%2F")


# --- declarations ------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TaskTool:
	"""A tool that runs ``fn`` as a function task, on a RHAPSODY session or an
	AsyncFlow engine (``ToolRuntime``).

	``suspend``: whether the agent suspends while the task runs: a bool, or a
	function of the agent's id and the call's arguments. It is asked again when
	the agent resumes, so it must give the same answer for the same call.
	``task``: fields added to the task's description. ``backend`` names the
	backend to run on, of the session or of the engine, and
	``task_backend_specific_kwargs`` holds that backend's own fields, such as
	resources. On a session any field of a RHAPSODY ``ComputeTask`` may be
	given; on an engine only these two.

	What the model sees can differ from what the worker runs:
	``args_schema`` (a pydantic model) gives the arguments the model sees, by
	default ``fn``'s parameters; ``prepare(agent_id, call_id, args)`` returns the
	keyword arguments ``fn`` is called with, adding what the model must not see,
	such as where to write a result; ``output(value)`` turns ``fn``'s result
	into what the model reads.

	A task whose worker was lost, such as one the kernel killed for its memory,
	can run again: ``retry_on(error)`` says whether a run's error means that,
	and ``retries`` how many times the task runs again, at most. Only the
	application can tell a lost worker by its backend's error, so Flowgentic
	recognises none itself. ``retry_on`` only tells: it must be synchronous
	and fast, as it runs on the agents' event loop, and the runtime decides
	whether a lost run runs again, which the task's order may refuse
	(``TaskOrder``'s ``again``). The task runs again under the
	call's same future, so its agent, suspended or waiting, sees only the
	last run's outcome. Each run gets the same keyword arguments, as
	``prepare`` made them once, so ``fn`` must be safe to run again with them:
	a lost worker may have left a partial output, or may still be running.
	"""

	fn: Callable[..., Any]
	name: str
	description: str
	suspend: bool | Callable[[str, dict[str, Any]], bool] = False
	task: dict[str, Any] = field(default_factory=dict)
	args_schema: Any = None
	prepare: Callable[[str, str, dict[str, Any]], dict[str, Any]] | None = None
	output: Callable[[Any], Any] | None = None
	retries: int = 0
	retry_on: Callable[[Exception], bool] | None = None

	def __post_init__(self) -> None:
		if self.retries < 0:
			raise ValueError(
				f"task tool {self.name}: retries is {self.retries}, not 0 or more"
			)
		if self.retries and self.retry_on is None:
			raise ValueError(
				f"task tool {self.name}: retries needs retry_on, which says which "
				"errors mean a lost worker"
			)
		if self.retry_on is not None and (
			inspect.iscoroutinefunction(self.retry_on)
			or inspect.iscoroutinefunction(getattr(self.retry_on, "__call__", None))
		):
			raise ValueError(
				f"task tool {self.name}: retry_on must be synchronous, a test of "
				"an error for a lost worker, not async"
			)

	def suspends(self, agent_id: str, args: dict[str, Any]) -> bool:
		"""Whether this call suspends its agent."""
		if callable(self.suspend):
			return bool(self.suspend(agent_id, args))
		return self.suspend


def task_tool(
	fn: Callable[..., Any] | None = None,
	*,
	suspend: bool | Callable[[str, dict[str, Any]], bool] = False,
	name: str | None = None,
	description: str | None = None,
	args_schema: Any = None,
	prepare: Callable[[str, str, dict[str, Any]], dict[str, Any]] | None = None,
	output: Callable[[Any], Any] | None = None,
	retries: int = 0,
	retry_on: Callable[[Exception], bool] | None = None,
	**task: Any,
) -> Any:
	"""Declare ``fn`` a task tool; usable as ``@task_tool`` or
	``@task_tool(suspend=True)``. ``fn`` must be importable by the workers: a
	top-level function. It may be ``async def``: the worker runs it on an event
	loop of its own, to its end. See ``TaskTool`` for the options, such as
	``backend="compute"``."""

	def make(f: Callable[..., Any]) -> TaskTool:
		return TaskTool(
			fn=f,
			name=name or f.__name__,
			description=description or (f.__doc__ or "").strip() or f.__name__,
			suspend=suspend,
			task=dict(task),
			args_schema=args_schema,
			prepare=prepare,
			output=output,
			retries=retries,
			retry_on=retry_on,
		)

	return make(fn) if fn is not None else make


@dataclass(frozen=True, slots=True)
class McpTool:
	"""A tool on an MCP server, called through the tool service.

	``args_schema``: a pydantic model of the tool's arguments. ``idempotent``:
	whether the tool can safely run twice, as a lookup can; only then does the
	service send a call again after its connection was lost.
	"""

	name: str
	description: str
	args_schema: Any
	idempotent: bool = False


def mcp_tool(
	name: str, *, description: str, args_schema: Any, idempotent: bool = False
) -> McpTool:
	"""Declare an MCP tool by name. See ``McpTool`` for the options."""
	return McpTool(
		name=name,
		description=description,
		args_schema=args_schema,
		idempotent=idempotent,
	)


# --- order of tasks ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TaskInfo:
	"""What an order policy, or a placement, knows about a task: the model's
	arguments, and the keyword arguments ``fn`` will be called with.

	For a placement (``ToolRuntime(place=...)``), which places each run of a
	task: ``attempt``, which run this is, from 1, and for a run again after a
	lost worker (``TaskTool.retries``), the run before's fields, as placed
	(``lost_on``: its ``backend`` and ``task_backend_specific_kwargs``, such
	as its GPU), and its error (``lost_error``), so that a placement can avoid
	where the worker was lost. An order's ``admit`` and ``done`` see the first
	run's; its ``again``, if it has one, the run's it is asked about."""

	key: str
	agent_id: str
	call_id: str
	tool: str
	args: dict[str, Any]
	kwargs: dict[str, Any]
	attempt: int = 1
	lost_on: dict[str, Any] | None = None
	lost_error: str | None = None


@dataclass(frozen=True, slots=True)
class TaskRecord:
	"""One task, for listeners: its decision record.

	``info`` names the agent (``info.agent_id``) and the tool call that asked
	for the task (``info.call_id``). ``outcome`` is ``ok``, ``error`` (the task
	failed), ``lost`` (it failed with an error its tool's ``retry_on`` takes for
	a lost worker), ``refused`` (the order policy refused it) or ``cancelled``;
	with the task's value or error. A task that runs again after a lost worker
	has one record for each run, the same ``info``, and its run's ``attempt``,
	from 1: each run's own ``uid``, admission, start, finish and end, and the
	call's ``t_commit`` and ``t_submit``.

	Times are ``time.time()``, in the agent's process, in this order.
	``t_commit``: when the agent committed to the call: when the model reply
	that made the call (by its id) reached the agent, if the model runs through
	a ``flowgentic.fleet.Fleet``, or through ``flowgentic.loop``'s transport, and
	the agent in an ``AgentHost``; otherwise
	``t_submit``. If one agent's parallel branches get replies that reuse a
	call id, each such call is dated by the latest of them. ``t_submit``: when
	the runtime got the call. ``t_admit``: when
	the order policy admitted the task and the runtime submitted it to RHAPSODY
	or AsyncFlow, and for a run again, when the runtime submitted that run;
	``None`` if it never was. ``t_start``: on an engine, when
	the backend reported the task running, as AsyncFlow's ``TaskStarted``
	event in the telemetry the runtime was given says, if the event arrived
	before the task's record was made; otherwise ``None``, as on a session.
	RHAPSODY's thread and process pools report a task running when they hand
	it to the pool, which runs it once a worker is free. ``t_finish``: on an engine, when
	the agent's process saw AsyncFlow resolve the task, one pass of the event
	loop after AsyncFlow's own end event; ``None`` on a session. ``t_end``: when
	the runtime saw the task end, before its agent is told.

	``uid``: the task's uid in AsyncFlow, which sets it when the runtime calls
	the task, or in RHAPSODY (``ToolRuntime.uid(info.key)``), once the session
	has accepted the task; ``None`` if neither has it. It joins the record to
	AsyncFlow's telemetry: a start that arrived too late is there. ``backend``:
	the backend the task was for: the tool's, else the runtime's, else, on an
	engine, the engine's default, and on a session the one the session sent it
	to, once it accepted the task.
	"""

	info: TaskInfo
	t_submit: float
	t_admit: float | None
	t_end: float
	outcome: str
	value: Any = None
	error: str | None = None
	uid: str | None = None
	backend: str | None = None
	t_commit: float | None = None
	t_start: float | None = None
	t_finish: float | None = None
	attempt: int = 1

	@property
	def ok(self) -> bool:
		"""Whether the task returned a value."""
		return self.outcome == "ok"


class TaskOrder(Protocol):
	"""When, and whether, tasks reach RHAPSODY or AsyncFlow, and calls to
	other agents reach their transport.

	A call to another agent is admitted as a task is, with a ``TaskInfo``
	whose ``tool`` is the agent tool's name and whose ``args`` and ``kwargs``
	are the call's ``agent_id`` and ``message``, so an order can bound the
	calls in flight. It is never run again, so ``again`` is not asked. A call
	holds its admission until it ends, so an order that bounds the calls in
	flight on a runtime whose called runs call in turn can fill up with
	callers that wait on calls it will not admit: in a chain ``a -> b -> c``
	on one runtime, ``b``'s call needs a second admission while ``a``'s holds
	the first. Give such an order room for the chain's depth, or bound the
	calls of each caller (``info.agent_id``) instead.

	An order may also have ``again(info) -> bool``, synchronous, asked before
	each run again of a task whose worker was lost (``TaskTool.retries``), with
	that run's ``TaskInfo`` (its ``attempt``, ``lost_on`` and ``lost_error``).
	It returns ``False`` to refuse the run, as a budget shared by many tasks
	does, such as a population's: the task then ends with the lost run's
	error, and that run's record says ``lost``. It is not asked for a task's
	first run, which ``admit`` decides, nor once the tool's ``retries`` are
	spent. Without it, every run again the tool's ``retries`` allows goes
	ahead. One that raises, or returns an awaitable, refuses, with a warning.
	"""

	async def admit(self, info: TaskInfo) -> None:
		"""Return when the task may be submitted, or raise to refuse it: the
		agent reads the error, as it reads a failed task's."""
		...

	def done(self, info: TaskInfo) -> None:
		"""An admitted task has ended. Not called for a refused task."""
		...


class Immediate:
	"""Submit every task at once, in the order agents ask."""

	async def admit(self, info: TaskInfo) -> None:
		return None

	def done(self, info: TaskInfo) -> None:
		return None


# --- the runtime -------------------------------------------------------------------


class ToolRuntime:
	"""Runs task and service tools for one agent process.

	Task tools run on ``session``, a RHAPSODY ``Session``, or on ``engine``, an
	AsyncFlow ``WorkflowEngine``: the application's own, so that the tasks its
	agents ask for are tasks of the application, beside those of its workflow.
	Not both. ``backend``: the name of the session's or the engine's backend
	that task tools run on, unless a tool names its own; by default the
	session's or the engine's default. ``telemetry``: on an engine, the
	telemetry ``engine.start_telemetry()`` returned, from which each task's
	record takes its start; the engine's ``shutdown()`` does not stop it, so
	the application does, after. ``service``: a started
	``flowgentic.tools.service.ToolServiceClient``, for MCP tools. ``order``:
	when tasks are submitted, ``Immediate()`` by default. ``place``: where
	each task runs, below. ``retained``: of how many ended tasks the outcome is
	kept, for repeat safety: the value, the exception, or that the task was
	cancelled, not the asyncio task.

	``place(info)`` is called with each task's ``TaskInfo`` once its order has
	admitted it, just before the runtime submits it, and returns fields to add
	to the tool's own, or ``None``: a ``backend``, or the backend's own fields
	in ``task_backend_specific_kwargs``, which go over the tool's key by key,
	such as the GPU a call runs on. ``task_backend_specific_kwargs=None``
	drops all the tool's backend fields, and none can drop one of them;
	``backend=None`` gives the runtime's backend, not the tool's. The fields
	are checked as a tool's are, and a ``place`` that raises, or fields the
	session or engine cannot take, fail the task with ``ToolSetupError``,
	which fails its agent: a placement set up wrong is a runtime set up
	wrong, not a call's error for the model to read. Each run it places, a
	task's first and each run again after a lost worker
	(``TaskTool.retries``), ends in one record (``add_listener``), so a
	placement by load can count a run when it places it, and again when the
	run's record arrives: when the runtime has seen the run end, which for a
	cancelled task is before its worker stops.

	On an engine, AsyncFlow 0.7 and 0.8 keep each task, with its value, or its
	exception and the frames it passed through, until the engine shuts down; a task
	still running then ends with ``TaskCancelled``, as on a session that
	closes.

	A runtime set up wrong for a tool, such as one naming a backend the session
	or engine lacks, is refused when the tool is bound (``check``), and with
	``ToolSetupError``, a ``RuntimeError``, when the tool is called.

	A task asked for by an agent the host runs is registered for the host
	(``flowgentic.host.register_pending``) until that agent ends, so the host
	can resume the agent when the task ends, and the agent finds the task when
	it resumes, even once more than ``retained`` tasks have ended since.

	Agent tools (``agent_tool``) send their calls through ``agents``, a
	transport (``flowgentic.tools.agents.AgentTransport``), such as
	``InProcessAgents``. ``max_hops``: the most calls a chain may hold. A
	call carries the calls before it in its chain, its hop count: 0 from an
	agent that no call started, and a called run's own plus one. One with
	``max_hops`` before it is not sent, and the model reads a failed reply.
	Calls are keyed, admitted by ``order``, kept and registered as tasks are,
	and each ends in an ``AgentCallRecord``.

	``campaign``: a ``flowgentic.campaign.Campaign``, whose store keeps each
	task's outcome for another process. A task that returned, or that raised an
	error of its own, has its outcome put there, under its key, before its
	agent is told; the put waits on the store, off the event loop. A task
	cancelled, as by its session's end with its allocation, refused by its
	order, lost with its worker, or placed wrong is not kept: it runs again in
	the process that resumes its agent, under the same uid. ``recall`` reads a
	kept outcome back.
	"""

	def __init__(
		self,
		session: Any = None,
		service: Any = None,
		*,
		engine: WorkflowEngine | None = None,
		backend: str | None = None,
		telemetry: Any = None,
		order: TaskOrder | None = None,
		place: Callable[[TaskInfo], Mapping[str, Any] | None] | None = None,
		retained: int = 100_000,
		agents: AgentTransport | None = None,
		max_hops: int = 8,
		campaign: Campaign | None = None,
	) -> None:
		if retained < 1:
			raise ValueError("retained must be at least 1")
		if max_hops < 1:
			raise ValueError("max_hops must be at least 1")
		if session is not None and engine is not None:
			raise ValueError(
				"a ToolRuntime runs task tools on a RHAPSODY session or on an "
				"AsyncFlow engine, not both"
			)
		if telemetry is not None and engine is None:
			raise ValueError(
				"telemetry gives the start of tasks on an AsyncFlow engine: a "
				"ToolRuntime with telemetry needs an engine"
			)
		self._starts = None
		if engine is not None:
			from flowgentic import _asyncflow

			_asyncflow.check_engine(engine)
			if backend is not None:
				_asyncflow.check_backend(engine, backend)
			if telemetry is not None:
				_asyncflow.check_telemetry(engine, telemetry)
				self._starts = _asyncflow.starts(telemetry)
		elif session is not None and backend is not None:
			_rhapsody.check_backend(session, backend)
		self.session = session
		self.service = service
		self.engine = engine
		self.backend = backend
		self.telemetry = telemetry
		self.order = order or Immediate()
		self.place = place
		self.retained = retained
		self.campaign = campaign
		self._on_engine: dict[tuple[Callable[..., Any], str | None], Callable] = {}
		# The tasks still running; then, once each has ended, its outcome: the
		# value itself, a _Failed, or _CANCELLED. An asyncio task kept after it
		# ends costs more, and Python walks every Task alive in the process
		# (asyncio.all_tasks), as asyncio.run does each time it ends.
		self._jobs: dict[str, asyncio.Future] = {}
		self._ended: OrderedDict[str, Any] = OrderedDict()
		self._loop: asyncio.AbstractEventLoop | None = None  # of the last task
		self.submitted = 0
		self.repeats = 0
		self.failed = 0
		self.refused = 0
		self.lost = 0
		self.retries = 0
		self.agents = agents
		self.max_hops = max_hops
		# Each agent call's task id, for the caller that suspends once it is
		# sent, and its deadline on the loop's clock; dropped when it ends.
		self._sent: dict[str, asyncio.Future] = {}
		self._ends: dict[str, float] = {}
		# Cancels of callees' tasks sent off as their callers' runs were given up.
		self._cancelling: set[asyncio.Task] = set()
		self.agent_calls = 0
		self.agent_repeats = 0
		self.agent_completed = 0
		self.agent_refused = 0
		self.agent_timeouts = 0
		self.agent_cancels = 0
		self.recalled = 0  # outcomes read back from the campaign
		self._listeners: list[Callable[[TaskRecord | AgentCallRecord], None]] = []

	def add_listener(
		self, listener: Callable[[TaskRecord | AgentCallRecord], None]
	) -> None:
		"""Call ``listener(record)`` as each task ends, before its agent is
		told: a ``TaskRecord``, or an ``AgentCallRecord`` for a call to
		another agent. A listener's error is logged and does not change the
		task's."""
		self._listeners.append(listener)

	@staticmethod
	def key(agent_id: str, call_id: str, scope: str = "") -> str:
		"""The key of one tool call: ``agent/scope/call``, or ``agent/call``
		without a scope.

		``scope`` names the framework's step that made the call, within which
		the call's id is unique and which is the same when the step runs again
		on resume: LangGraph's task id. A ``/`` or ``%`` in a part is written
		``%2F`` or ``%25``, so different calls never share a key."""
		parts = (agent_id, scope, call_id) if scope else (agent_id, call_id)
		return "/".join(_key_part(p) for p in parts)

	@staticmethod
	def uid(key: str, attempt: int = 1) -> str:
		"""The RHAPSODY task uid of a key: ``flowgentic.`` and the key, with
		``/`` written ``.``, ``_`` written ``__`` and any character other than
		a letter, a digit or ``-`` written ``_x<hex>_``. A task that runs again
		after a lost worker has a uid for each run: from the second run on,
		``_r<attempt>`` follows. Different keys, or runs, never share a uid."""
		uid = "flowgentic." + _ESCAPED.sub(_escape, key)
		return uid if attempt == 1 else f"{uid}_r{attempt}"

	def submit(
		self,
		tool: TaskTool,
		agent_id: str,
		call_id: str,
		args: dict[str, Any],
		*,
		scope: str = "",
	) -> asyncio.Future:
		"""The future of the task for this call: a new task, or the one already
		submitted under the same key, or, once that one has ended, a new future,
		already done, with its outcome. ``scope``: see ``key``.

		A failed task's exception is kept for as long as its outcome is, and
		with it its traceback, whose frames keep their locals, the call's
		arguments among them. Each repeat raises the same exception with the
		traceback the task ended with. Read it with ``exception()`` rather than
		raise it in a framework's code, whose frames its traceback would then
		keep until the next repeat.

		On an engine, ``submit`` must run on the engine's event loop, where
		AsyncFlow registers tasks: anywhere else it raises ``ToolSetupError``, as
		a runtime set up wrong does."""
		if self.engine is not None:
			from flowgentic import _asyncflow

			_asyncflow.check_loop(self.engine)
		key = self.key(agent_id, call_id, scope)
		job = self._jobs.get(key)
		if job is None:
			kept = self._ended.get(key, _NOTHING)
			if kept is not _NOTHING:
				self.repeats += 1
				job = _done(kept, self._loop_now())
				_adopt(key, job)
				return job
			# Dropped from the runtime's ended tasks, but still registered by the
			# agent asking: an agent resuming after other tasks ended finds it.
			job = _agents.registered(key)
		if job is not None:
			self.repeats += 1
			_adopt(key, job)
			return job
		t_submit = time.time()
		if self.session is None and self.engine is None:
			raise ToolSetupError(
				"task tools need a ToolRuntime with a RHAPSODY session or an "
				"AsyncFlow engine"
			)
		try:
			fields, on_engine = self._placed(tool)
		except ValueError as exc:
			# Set up wrong, as without a session: the agent fails, rather than
			# tell its model that the call failed.
			raise ToolSetupError(f"task tool {tool.name}: {exc}") from exc
		kwargs = (
			dict(args)
			if tool.prepare is None
			else tool.prepare(agent_id, call_id, dict(args))
		)
		info = TaskInfo(
			key=key,
			agent_id=agent_id,
			call_id=call_id,
			tool=tool.name,
			args=dict(args),
			kwargs=kwargs,
		)
		committed = _agents.reply_time(agent_id, call_id)
		within = None
		if self.engine is not None:
			from flowgentic import _asyncflow

			# The workflow scope or block the caller runs in, which the task's
			# own context below drops: AsyncFlow labels the task with it, and
			# cancels it with the block.
			within = _asyncflow.workflow(self.engine)
		# An asyncio task keeps the context it was created in, and the runtime
		# keeps ended tasks: in the caller's context, a kept task would keep the
		# framework's run, and with it the agent's whole state.
		self._loop = asyncio.get_running_loop()
		job = self._loop.create_task(
			self._run(tool, info, fields, on_engine, t_submit, committed, within),
			context=_agents.task_context(),
		)
		self._jobs[key] = job
		if _agents.current_agent() is not None:
			_agents.register_pending(key, job)  # released when the agent ends
		# Until its order admits it, a task that no call waits for any more is
		# withdrawn: it never reaches RHAPSODY.
		_agents.withdrawable(job, lambda: self._forget(key, job, cancel=True))
		job.add_done_callback(_read_outcome)
		self.submitted += 1
		return job

	async def recall(
		self,
		tool: TaskTool,
		agent_id: str,
		call_id: str,
		args: dict[str, Any],
		*,
		scope: str = "",
	) -> bool:
		"""Read back the outcome the campaign kept of this call's task, ended in
		another process, so that ``submit`` returns it and runs nothing. Whether
		it did. A call this process knows already, or one the campaign kept for
		another tool or other arguments under the same key, is left alone: the
		call then runs as ``submit`` runs it. So is one whose outcome the
		campaign cannot read: the error is logged."""
		key = self.key(agent_id, call_id, scope)
		if self.campaign is None or self._known(key):
			return False
		try:
			kept = await self.campaign.task_outcome(key)
			if kept is None or self._known(key):  # or submitted meanwhile
				return False
			same = kept.tool == tool.name and kept.args == dict(args)
		except Exception as exc:
			log.warning(
				"could not read task %s's outcome from campaign %s (%s: %s); it "
				"runs again",
				key,
				self.campaign.name,
				type(exc).__name__,
				exc,
			)
			return False
		if not same:
			log.warning(
				"the campaign kept task %s for another call (%s); it runs again",
				key,
				kept.tool,
			)
			return False
		self._ended[key] = kept.value if kept.ok else _Failed(kept.error)
		while len(self._ended) > self.retained:
			self._ended.popitem(last=False)
		self.recalled += 1
		return True

	async def kept_turns(self, agent_id: str, token: str) -> dict[int, list[str]]:
		"""The keys of the tasks whose outcomes the campaign keeps, of the
		agent's turns under ``token`` in every process (a scope
		``<token>.<epoch>-<turn>``, ``Campaign.take_token``), by turn: what the
		agent's model calls, made again, may find (``recall_turn``). Empty
		without a campaign, in a store that cannot list its keys, or when the
		listing fails, which is logged."""
		if self.campaign is None:
			return {}
		agent = _key_part(agent_id)
		try:
			keys = await self.campaign.task_keys(f"{agent}/{_key_part(token)}.")
		except Exception as exc:
			log.warning(
				"could not list agent %s's tasks in campaign %s (%s: %s); its "
				"model calls made again run their tasks again",
				agent_id,
				self.campaign.name,
				type(exc).__name__,
				exc,
			)
			return {}
		turns: dict[int, list[str]] = {}
		for key in keys:
			scope = key[len(agent) + 1 :].split("/", 1)[0]
			epoch, _, turn = scope[len(_key_part(token)) + 1 :].partition("-")
			if epoch.isdigit() and turn.isdigit():
				turns.setdefault(int(turn), []).append(key)
		return turns

	async def recall_turn(
		self,
		agent_id: str,
		scope: str,
		calls: Sequence[tuple[TaskTool, str, dict[str, Any]]],
		kept: Sequence[str] | None = None,
	) -> int:
		"""Read back, for a model call made again in another process, the
		outcomes the campaign kept of the tasks the same call made there.
		``scope`` is the call's turn here; ``calls`` are the reply's task calls,
		each its tool, its id and its arguments; ``kept`` the keys of the tasks
		the same turn made before, as ``kept_turns`` lists them, else those
		under ``scope``. How many it read back.

		The kept tasks are a multiset: each call this process does not know
		gets the outcome of a kept task of the same tool and the same
		arguments, compared as JSON with sorted keys, so that ``submit``
		returns it and runs nothing; each kept task goes to one call at most.
		A kept task with the call's id goes first, then the kept tasks in the
		order they ended, the earliest process's first: identical calls take
		them in that order. A model server that gives each reply's calls new
		ids still finds them. Arguments with no JSON form match nothing, and
		their call runs. A kept outcome may be the task's own error, which
		``submit`` then returns, as ``recall`` does. An outcome the campaign
		cannot read is logged, and its call runs."""
		if self.campaign is None or not calls:
			return 0
		wanted = [
			(self.key(agent_id, call_id, scope), tool, _canonical(args))
			for tool, call_id, args in calls
		]
		wanted = [w for w in wanted if w[2] is not None and not self._known(w[0])]
		if not wanted:
			return 0
		if kept is None:
			prefix = f"{_key_part(agent_id)}/{_key_part(scope)}/"
			try:
				kept = await self.campaign.task_keys(prefix)
			except Exception as exc:
				log.warning(
					"could not list the tasks of agent %s's turn %s in campaign %s "
					"(%s: %s); its calls run again",
					agent_id,
					scope,
					self.campaign.name,
					type(exc).__name__,
					exc,
				)
				return 0
		outcomes = await asyncio.gather(
			*(self.campaign.task_outcome(k) for k in kept), return_exceptions=True
		)
		free: list = []
		for k, outcome in zip(kept, outcomes, strict=True):
			if isinstance(outcome, BaseException):
				log.warning(
					"could not read task %s's outcome from campaign %s (%s: %s); "
					"a call it would answer runs again",
					k,
					self.campaign.name,
					type(outcome).__name__,
					outcome,
				)
			elif outcome is not None:
				free.append((outcome, _canonical(outcome.args)))
		free.sort(key=lambda kept: (kept[0].epoch, kept[0].t_end, kept[0].key))
		matched: list[tuple[str, Any]] = []

		def take(key: str, tool: TaskTool, args: str, same_id: bool) -> bool:
			call = key.rsplit("/", 1)[-1]
			for i, (outcome, kept_args) in enumerate(free):
				if same_id and outcome.key.rsplit("/", 1)[-1] != call:
					continue
				if outcome.tool == tool.name and kept_args == args:
					matched.append((key, free.pop(i)[0]))
					return True
			return False

		rest = [w for w in wanted if not take(*w, same_id=True)]
		for w in rest:
			take(*w, same_id=False)
		n = 0
		for key, outcome in matched:
			if self._known(key):  # submitted meanwhile
				continue
			self._ended[key] = outcome.value if outcome.ok else _Failed(outcome.error)
			n += 1
		while len(self._ended) > self.retained:
			self._ended.popitem(last=False)
		self.recalled += n
		return n

	def _known(self, key: str) -> bool:
		"""Whether this process has the task of ``key``, running or ended."""
		return (
			key in self._jobs
			or key in self._ended
			or _agents.registered(key) is not None
		)

	async def _keep(
		self, info: TaskInfo, uid: str | None, value: Any = None, error: Any = None
	) -> None:
		"""Put the task's outcome in the campaign, if the runtime has one. The
		task has ended: a cancel meanwhile stops the wait, not the put, and
		the task's outcome stands."""
		if self.campaign is None:
			return
		put = self.campaign.keep_task(info.key, info, uid, value, error)
		try:
			await asyncio.shield(put)
		except asyncio.CancelledError:
			pass

	def _loop_now(self) -> asyncio.AbstractEventLoop:
		"""The running event loop, else, as when ``submit`` is called again for
		an ended task from code that runs on none, the loop of the last task."""
		try:
			return asyncio.get_running_loop()
		except RuntimeError:
			if self._loop is None:  # pragma: no cover: an ended task had a loop
				raise
			return self._loop

	def check(self, tool: TaskTool | AgentTool) -> None:
		"""Raise ``ValueError`` if this runtime cannot run ``tool``'s tasks: a
		backend its session or engine lacks, or, on an engine, a field AsyncFlow
		cannot take; or, for an agent tool, no transport, or arguments without
		an ``agent_id`` and a ``message``, and a ``conversation`` for one made
		with ``conversations=True``. A framework's adapter
		calls it when it binds the tool (``flowgentic.langgraph.bind_tools``
		does), so that a runtime set up wrong fails before any agent runs."""
		if isinstance(tool, AgentTool):
			if self.agents is None:
				raise ValueError(
					f"agent tool {tool.name} needs a ToolRuntime with a transport "
					"(agents=...)"
				)
			fields = getattr(tool.args_schema, "model_fields", {})
			needed = {"agent_id", "message"} | (
				{"conversation"} if tool.conversations else set()
			)
			missing = needed - set(fields)
			if missing:
				raise ValueError(
					f"agent tool {tool.name}: its args_schema needs the fields "
					f"{', '.join(sorted(needed))}; it lacks {sorted(missing)}"
				)
			return
		self._placed(tool)

	def _placed(
		self, tool: TaskTool, placed: Mapping[str, Any] | None = None
	) -> tuple[
		dict[str, Any],
		Callable[..., asyncio.Future] | None,
	]:
		"""The fields of ``tool``'s tasks, with those ``placed`` gives one task
		and the runtime's backend, and on an engine how to submit them: ``tool``'s
		function, registered once per backend. ``ValueError`` as ``check`` says."""
		fields = dict(tool.task)
		if placed:
			fields = _over(fields, placed)
		own = fields.pop("backend", None)  # None names no backend
		backend = own if own is not None else self.backend
		if backend is not None:
			fields["backend"] = backend
		if fields.get("task_backend_specific_kwargs", {}) is None:
			del fields["task_backend_specific_kwargs"]  # as none given
		specific = fields.get("task_backend_specific_kwargs", {})
		if not isinstance(specific, dict):
			raise ValueError(
				"task_backend_specific_kwargs holds the backend's own fields: a "
				f"dict, not {type(specific).__name__}"
			)
		if self.engine is None:
			if self.session is not None and own is not None:
				_rhapsody.check_backend(self.session, own)  # the runtime's: at init
			return fields, None
		from flowgentic import _asyncflow

		extra = set(fields) - _ENGINE_FIELDS
		if extra:
			raise ValueError(
				f"a task on an AsyncFlow engine takes the fields "
				f"{sorted(_ENGINE_FIELDS)} only, not {sorted(extra)}"
			)
		submit = self._on_engine.get((tool.fn, backend))
		if submit is None:
			submit = _asyncflow.function_task(self.engine, tool.fn, backend=backend)
			self._on_engine[(tool.fn, backend)] = submit
		return fields, submit

	def _place(
		self, tool: TaskTool, info: TaskInfo
	) -> tuple[dict[str, Any], Callable[..., asyncio.Future] | None]:
		"""``_placed`` for one task, with the fields ``place`` gives it.

		``ToolSetupError`` if ``place`` raises, or gives fields the session or
		engine cannot take: a placement set up wrong fails the agent, as a tool
		set up wrong does, rather than tell its model that the call failed."""
		try:
			placed = self.place(info)
		except Exception as exc:
			raise ToolSetupError(
				f"task tool {tool.name}: place failed for {info.key}: "
				f"{type(exc).__name__}: {exc}"
			) from exc
		try:
			return self._placed(tool, placed)
		except ValueError as exc:
			raise ToolSetupError(f"task tool {tool.name}, as placed: {exc}") from exc

	def _forget(self, key: str, job: asyncio.Future, *, cancel: bool = False) -> None:
		"""Forget a task that never reached RHAPSODY, so that the call made
		again submits it afresh; ``cancel`` it too. For an agent call: forget
		it, and cancel it, which cancels its callee's task once sent."""
		if self._jobs.get(key) is job:
			del self._jobs[key]
			sent = self._sent.pop(key, None)
			if sent is not None and not sent.done():
				sent.set_result(None)
		if _agents.pending(key) is job or _agents.registered(key) is job:
			_agents.forget_pending(key)
		if cancel:
			job.cancel()

	async def _run(
		self,
		tool: TaskTool,
		info: TaskInfo,
		fields: dict[str, Any],
		on_engine: Callable[..., asyncio.Future] | None,
		t_submit: float,
		committed: float | None,
		within: str | None,
	) -> Any:
		t = time.monotonic()
		t_admit: float | None = None
		value: Any = None
		error: str | None = None
		outcome = "error"
		kept: Any = _NOTHING
		uid: str | None = None
		attempt = 1
		backend: str | None = fields.get("backend")
		finish = None
		if on_engine is not None:
			from flowgentic import _asyncflow

			backend = backend or _asyncflow.default_backend(self.engine)
		with _telemetry.tracer.start_as_current_span(
			f"{_telemetry.EXECUTE_TOOL} {tool.name}",
			attributes={
				_telemetry.GEN_AI_OPERATION_NAME: _telemetry.EXECUTE_TOOL,
				_telemetry.GEN_AI_TOOL_NAME: tool.name,
				_telemetry.GEN_AI_TOOL_CALL_ID: info.call_id,
				_telemetry.TOOL_KIND: "task",
			},
		) as span:
			try:
				try:
					await self.order.admit(info)
				except Exception:
					outcome = "refused"
					self.refused += 1
					raise
				t_admit = time.time()
				_agents.withdrawable(asyncio.current_task(), None)
				try:
					run = info  # what each run's placement knows
					while True:  # once, and again for each run whose worker was lost
						if self.place is not None:
							fields, on_engine = self._place(tool, run)
							backend = fields.get("backend")
							if on_engine is not None:
								backend = backend or _asyncflow.default_backend(
									self.engine
								)
						if attempt > 1:  # placed, so this run will be submitted
							self.retries += 1
							_telemetry.TOOL_RETRIES.add(
								1,
								{
									_telemetry.GEN_AI_TOOL_NAME: tool.name,
									_telemetry.TOOL_KIND: "task",
								},
							)
						try:
							if on_engine is None:
								named = self.uid(info.key, attempt)

								def submitted(sent_to: str | None) -> None:
									nonlocal uid, backend
									uid = named  # once the session has accepted it
									backend = sent_to or backend

								value = await _rhapsody.run_function(
									self.session,
									tool.fn,
									info.kwargs,
									uid=named,
									on_submitted=submitted,
									**fields,
								)
							else:
								future = on_engine(
									info.kwargs,
									fields.get("task_backend_specific_kwargs") or {},
									within,
								)
								uid = _asyncflow.uid(future)
								finish = _asyncflow.Finish(future)
								if self._starts is not None:
									self._starts.add(uid)
								value = await _asyncflow.result(future)
							break
						except TaskCancelled:
							raise
						except Exception as exc:
							if not _lost(tool, exc):
								raise
							outcome = "lost"
							# Its last run, or no one wants its outcome any more:
							# its agent has ended and no call waits for it.
							if attempt > tool.retries or _agents.unwanted(
								asyncio.current_task()
							):
								raise
							error = f"{type(exc).__name__}: {exc}"
							next_run = dataclasses.replace(
								info,
								attempt=attempt + 1,
								lost_on=fields,
								lost_error=error,
							)
							if not self._again(next_run):  # its order refuses
								raise
							# This run's worker was lost: its record, then a new run,
							# still under the agent's future and the order's admission.
							self.lost += 1
							self._tell(
								self._record(
									info,
									(t_submit, t_admit, committed),
									"lost",
									None,
									error,
									uid,
									backend,
									finish,
									attempt,
								)
							)
							span.add_event(
								_telemetry.TOOL_RETRY_EVENT,
								{
									_telemetry.TOOL_ATTEMPT: attempt,
									_telemetry.ERROR_TYPE: type(exc).__qualname__,
								},
							)
							log.info(
								"task %s lost its worker on run %d of %d (%s): "
								"running it again",
								info.key,
								attempt,
								tool.retries + 1,
								error,
							)
							attempt, run = attempt + 1, next_run
							outcome, error = "error", None
							uid = finish = None
							t_admit = time.time()
				finally:
					self.order.done(info)
				outcome = "ok"
				kept = value
				await self._keep(info, uid, value=value)
				return value
			except asyncio.CancelledError:
				outcome = "cancelled"
				error = "CancelledError"
				kept = _CANCELLED
				if t_admit is None:  # withdrawn, or cancelled before admission
					self._forget(info.key, asyncio.current_task())
				raise
			except TaskCancelled as exc:
				outcome = "cancelled"
				error = f"TaskCancelled: {exc}"
				kept = _Failed(exc)
				raise
			except Exception as exc:
				if outcome in ("error", "lost"):
					self.failed += 1
				if outcome == "lost":
					self.lost += 1
				error = f"{type(exc).__name__}: {exc}"
				kept = _Failed(exc)
				span.set_attribute(_telemetry.ERROR_TYPE, type(exc).__qualname__)
				if outcome == "error" and not isinstance(exc, ToolSetupError):
					await self._keep(info, uid, error=exc)  # the task's own error
				raise
			finally:
				# No local holds the task: a failed task's exception keeps this
				# frame, in its traceback, for as long as the runtime keeps it.
				_agents.withdrawable(asyncio.current_task(), None)
				span.set_attribute(_telemetry.TOOL_OUTCOME, outcome)
				if tool.retry_on is not None:
					span.set_attribute(_telemetry.TOOL_ATTEMPTS, attempt)
				if t_admit is not None or outcome != "cancelled":
					self._end(info.key, asyncio.current_task(), kept)
				self._tell(
					self._record(
						info,
						(t_submit, t_admit, committed),
						outcome,
						value,
						error,
						uid,
						backend,
						finish,
						attempt,
					)
				)
				_telemetry.TOOL_DURATION.record(
					time.monotonic() - t,
					{
						_telemetry.GEN_AI_TOOL_NAME: tool.name,
						_telemetry.TOOL_KIND: "task",
						_telemetry.TOOL_OUTCOME: outcome,
					},
				)

	def _again(self, run: TaskInfo) -> bool:
		"""Whether the order lets a lost task run again (``TaskOrder.again``):
		yes for an order without ``again``."""
		again = getattr(self.order, "again", None)
		if again is None:
			return True
		try:
			yes = again(run)
		except Exception:
			log.warning(
				"the task order's again failed on %s; the task is not run again",
				run.key,
				exc_info=True,
			)
			return False
		if inspect.isawaitable(yes):
			if inspect.iscoroutine(yes):
				yes.close()  # never awaited: no warning of its own
			log.warning(
				"the task order's again returned an awaitable, not a bool; it must "
				"be synchronous, so task %s is not run again",
				run.key,
			)
			return False
		if not yes:
			log.info(
				"task %s lost its worker on run %d: its order refuses a run again",
				run.key,
				run.attempt - 1,
			)
		return bool(yes)

	def _record(
		self,
		info: TaskInfo,
		times: tuple[float, float | None, float | None],
		outcome: str,
		value: Any,
		error: str | None,
		uid: str | None,
		backend: str | None,
		finish: Any,
		attempt: int,
	) -> TaskRecord:
		"""The record of one run of a task, ending now. ``times``: when the
		runtime got the call, when it submitted this run, and when the agent
		committed to the call, if known."""
		t_submit, t_admit, committed = times
		t_start = None
		if self._starts is not None and uid is not None:
			t_start = self._starts.pop(uid)
		return TaskRecord(
			info,
			t_submit,
			t_admit,
			time.time(),
			outcome,
			value,
			error,
			uid=uid,
			backend=backend,
			t_commit=t_submit if committed is None else committed,
			t_start=t_start,
			t_finish=None if finish is None else finish.time,
			attempt=attempt,
		)

	def _tell(self, record: TaskRecord) -> None:
		for listener in self._listeners:
			try:
				listener(record)
			except Exception:
				log.warning(
					"a task listener failed on %s", record.info.key, exc_info=True
				)

	def _end(self, key: str, job: asyncio.Future, kept: Any) -> None:
		"""The task ``job`` has ended: keep its outcome, not the task, among the
		last ``retained``."""
		if self._jobs.get(key) is job:
			del self._jobs[key]
		if kept is _NOTHING:  # stopped by the interpreter, not ended as a task
			return
		self._ended[key] = kept
		while len(self._ended) > self.retained:
			self._ended.popitem(last=False)

	async def call_service(
		self,
		tool: McpTool,
		agent_id: str,
		call_id: str,
		args: dict[str, Any],
		*,
		scope: str = "",
	) -> Any:
		"""Call an MCP tool through the tool service, with the call's key as its
		uid; a repeated key gets the service's kept answer. ``scope``: see
		``key``. ``ToolSetupError`` means the runtime is set up wrong: no service
		client, or one not started."""
		if self.service is None:
			raise ToolSetupError(
				"MCP tools need a ToolRuntime with a tool service client"
			)
		t = time.monotonic()
		outcome = "error"
		with _telemetry.tracer.start_as_current_span(
			f"{_telemetry.EXECUTE_TOOL} {tool.name}",
			attributes={
				_telemetry.GEN_AI_OPERATION_NAME: _telemetry.EXECUTE_TOOL,
				_telemetry.GEN_AI_TOOL_NAME: tool.name,
				_telemetry.GEN_AI_TOOL_CALL_ID: call_id,
				_telemetry.TOOL_KIND: "service",
			},
		) as span:
			try:
				value = await self.service.call(
					self.key(agent_id, call_id, scope),
					tool.name,
					args,
					idempotent=tool.idempotent,
				)
				outcome = "ok"
				return value
			except asyncio.CancelledError:
				outcome = "cancelled"
				raise
			except Exception as exc:
				span.set_attribute(_telemetry.ERROR_TYPE, type(exc).__qualname__)
				raise
			finally:
				span.set_attribute(_telemetry.TOOL_OUTCOME, outcome)
				_telemetry.TOOL_DURATION.record(
					time.monotonic() - t,
					{
						_telemetry.GEN_AI_TOOL_NAME: tool.name,
						_telemetry.TOOL_KIND: "service",
						_telemetry.TOOL_OUTCOME: outcome,
					},
				)

	def stats(self) -> dict:
		"""Tasks submitted, asked for again, failed and refused; runs whose
		worker was lost, and runs again after one; how many ended tasks'
		outcomes are kept, agent calls' included; and how many were recalled
		from a campaign. With a transport, also agent calls made, made again,
		answered, refused (never sent), timed out, and those whose tasks the
		runtime cancelled at the callee."""
		out = {
			"submitted": self.submitted,
			"repeats": self.repeats,
			"failed": self.failed,
			"refused": self.refused,
			"lost": self.lost,
			"retries": self.retries,
			"retained": len(self._ended),
			"recalled": self.recalled,
		}
		if self.agents is not None:
			out.update(
				agent_calls=self.agent_calls,
				agent_repeats=self.agent_repeats,
				agent_completed=self.agent_completed,
				agent_refused=self.agent_refused,
				agent_timeouts=self.agent_timeouts,
				agent_cancels=self.agent_cancels,
			)
		return out

	# --- calls to other agents ---------------------------------------------------

	def call_agent(
		self,
		tool: AgentTool,
		agent_id: str,
		call_id: str,
		args: dict[str, Any],
		*,
		scope: str = "",
		task_id: str | None = None,
		deadline_s: float | None = None,
	) -> asyncio.Future:
		"""The future of the reply, an ``AgentReply``, to this call of an agent
		tool: a new call, or the one already made under the same key, or, once
		that one has ended, a new future, already done, with its reply.
		``scope``: see ``key``; the key is the message's id.

		``task_id``: the callee's task for this call, as its caller saved it
		with its state, for a resume that finds no call under the key, as in
		another process: the runtime then fetches that task's reply and sends
		nothing. ``deadline_s``, with it: the seconds the call had left when
		its caller saved it (``left``), which bound the resumed call in place
		of the tool's own.

		The future ends with a reply, whatever the call's fate: a failure,
		a refusal and a timeout are replies too. A call whose every wait is
		cancelled before its order admits it is withdrawn: never sent. Once
		admitted, it runs on whoever waits, as a started task does; the
		runtime cancels the callee's task only when the caller gives the call
		up: at its deadline, or when the caller's run is given up
		(``Incoming.give_up``). ``ToolSetupError`` with no transport;
		``ValueError`` for arguments without an ``agent_id`` and a
		``message``.

		The call's hop count and deadline come from the call that started the
		current run, if one did (``incoming()``), read here, in the caller's
		context. With a tool made with ``conversations=True``, the arguments'
		``conversation``, if any, is the conversation the call goes on with."""
		key = self.key(agent_id, call_id, scope)
		job = self._jobs.get(key)
		if job is None:
			kept = self._ended.get(key, _NOTHING)
			if kept is _CANCELLED and task_id is not None:
				# Stopped from outside, as by the end of an event loop, while
				# its task ran on: a resume with that task's id fetches it.
				del self._ended[key]
			elif kept is not _NOTHING:
				self.agent_repeats += 1
				job = _done(kept, self._loop_now())
				_adopt(key, job)
				return job
			job = _agents.registered(key)
		if job is not None:
			self.agent_repeats += 1
			_adopt(key, job)
			return job
		if self.agents is None:
			raise ToolSetupError(
				f"agent tool {tool.name} needs a ToolRuntime with a transport "
				"(agents=...)"
			)
		try:
			callee, message = str(args["agent_id"]), str(args["message"])
		except KeyError as exc:
			raise ValueError(
				f"agent tool {tool.name}: a call names an agent_id and a message, "
				f"not {sorted(args)}"
			) from exc
		# A tool that lets the model go on with a conversation: the one named,
		# or a new one.
		conversation = args.get("conversation") if tool.conversations else None
		conversation = str(conversation) if conversation else None
		t_submit = time.time()
		self._loop = asyncio.get_running_loop()
		came = _incoming.get()
		hops = 0 if came is None else came.hops + 1
		own = deadline_s if task_id is not None else tool.deadline_s
		limits = [
			s for s in (own, None if came is None else came.left()) if s is not None
		]
		end = self._loop.time() + min(limits) if limits else None
		info = TaskInfo(
			key=key,
			agent_id=agent_id,
			call_id=call_id,
			tool=tool.name,
			args=dict(args),
			kwargs={
				"agent_id": callee,
				"message": message,
				**({} if conversation is None else {"conversation": conversation}),
			},
		)
		committed = _agents.reply_time(agent_id, call_id)
		self._sent[key] = self._loop.create_future()
		if end is not None:
			self._ends[key] = end
		job = self._loop.create_task(
			self._call_agent(
				tool,
				info,
				(hops, came),
				end,
				task_id,
				(t_submit, committed),
			),
			context=_agents.task_context(),
		)
		self._jobs[key] = job
		if _agents.current_agent() is not None:
			_agents.register_pending(key, job)  # released when the agent ends
		# Until its order admits it, a call that no one waits for any more is
		# withdrawn: it is never sent.
		_agents.withdrawable(job, lambda: self._forget(key, job, cancel=True))
		job.add_done_callback(_read_outcome)
		self.agent_calls += 1
		return job

	def knows(self, key: str) -> bool:
		"""Whether the runtime has a task or an agent call under ``key``:
		running, or ended with its outcome kept. A framework's adapter asks
		before it looks up what a caller saved of a call (its task id), which
		a resume in a fresh runtime needs."""
		return (
			key in self._jobs
			or key in self._ended
			or _agents.registered(key) is not None
		)

	def sent(self, key: str) -> asyncio.Future:
		"""A future of the callee's task id for the agent call under ``key``,
		once the call is sent; ``None`` if it ended without a task. Done already
		for a call that has ended, and, with ``None``, for one the runtime does
		not know. A caller that suspends awaits it, so that its saved state
		holds the task id."""
		future = self._sent.get(key)
		if future is not None:
			return future
		kept = self._ended.get(key)
		future = self._loop_now().create_future()
		future.set_result(kept.task_id if isinstance(kept, AgentReply) else None)
		return future

	def left(self, key: str) -> float | None:
		"""The seconds the agent call under ``key`` has left of its deadline,
		while it runs; ``None`` with no deadline, or once it has ended. A caller
		that suspends saves them with its state, with the task id: a deadline
		on one process's clock means nothing on another's."""
		end = self._ends.get(key)
		return None if end is None else max(0.0, end - self._loop_now().time())

	def _note_sent(self, key: str, task_id: str | None) -> None:
		future = self._sent.get(key)
		if future is not None and not future.done():
			future.set_result(task_id)

	async def _call_agent(
		self,
		tool: AgentTool,
		info: TaskInfo,
		chain: tuple[int, Incoming | None],
		end: float | None,
		task_id: str | None,
		times: tuple[float, float | None],
	) -> AgentReply:
		"""One call to another agent, to its reply: hop limit, admission,
		send, fetch, and the deadline over all three. ``chain``: the call's hop
		count, and the call that started the caller's run, if one did."""
		hops, came = chain
		t = time.monotonic()
		loop = asyncio.get_running_loop()
		t_submit, committed = times
		callee = info.kwargs["agent_id"]
		t_admit: float | None = None
		sent = _Sent(task_id)
		reply: AgentReply | None = None
		outcome = "failed"
		kept: Any = _NOTHING
		call: AgentCall | None = None
		with _telemetry.tracer.start_as_current_span(
			f"{_telemetry.EXECUTE_TOOL} {tool.name}",
			attributes={
				_telemetry.GEN_AI_OPERATION_NAME: _telemetry.EXECUTE_TOOL,
				_telemetry.GEN_AI_TOOL_NAME: tool.name,
				_telemetry.GEN_AI_TOOL_CALL_ID: info.call_id,
				_telemetry.TOOL_KIND: "agent",
				_telemetry.TOOL_CALLEE: callee,
				_telemetry.TOOL_HOPS: hops,
			},
		) as span:
			try:
				if hops >= self.max_hops:
					outcome = "refused"
					reply = AgentReply(
						"failed",
						f"not sent: {hops} calls came before it in its chain, and "
						f"the limit is {self.max_hops}",
					)
				elif end is not None and end <= loop.time():
					outcome = "timeout"
					reply = AgentReply(
						"timeout", "not sent: no time was left of the caller's deadline"
					)
				else:
					try:
						async with asyncio.timeout_at(end):
							try:
								await self.order.admit(info)
							except Exception as exc:
								outcome = "refused"
								reply = AgentReply(
									"failed",
									f"not sent: refused: {type(exc).__name__}: {exc}"[
										:500
									],
								)
							else:
								t_admit = time.time()
								# Admitted: it runs on, whoever waits.
								_agents.withdrawable(asyncio.current_task(), None)
								try:
									call = AgentCall(
										agent_id=callee,
										message=info.kwargs["message"],
										key=info.key,
										caller=info.agent_id,
										hops=hops,
										deadline_s=(
											None
											if end is None
											else max(0.0, end - loop.time())
										),
										trace=_telemetry.inject_context(),
										conversation=info.kwargs.get("conversation"),
									)
									reply = await self._exchange(call, sent, came)
								finally:
									self.order.done(info)
					except TimeoutError:
						reply = AgentReply(
							"timeout", "the call's deadline passed", sent.task_id
						)
						if call is not None:
							# In the background: a cancel that hangs must not hold
							# the call, and its caller, past the deadline.
							self._cancel_later(call, sent.task_id)
					if outcome != "refused":
						outcome = reply.status
				kept = reply
				return reply
			except asyncio.CancelledError:
				outcome = "canceled"
				if sent.task_id is not None:
					# Stopped from outside, as by the end of the event loop: the
					# callee's task runs on, and a caller that resumes from its
					# saved task id finds its reply.
					kept = _CANCELLED
				else:
					# Never sent: a call made again sends afresh.
					self._forget(info.key, asyncio.current_task())
				raise
			except Exception as exc:  # a transport set up wrong, or an order's done
				kept = _Failed(exc)
				span.set_attribute(_telemetry.ERROR_TYPE, type(exc).__qualname__)
				raise
			finally:
				_agents.withdrawable(asyncio.current_task(), None)
				if came is not None:
					came._unwatch(info.key)
				self._note_sent(info.key, sent.task_id)
				self._sent.pop(info.key, None)
				self._ends.pop(info.key, None)
				if outcome == "completed":
					self.agent_completed += 1
				elif outcome == "refused":
					self.agent_refused += 1
				elif outcome == "timeout":
					self.agent_timeouts += 1
				span.set_attribute(_telemetry.TOOL_OUTCOME, outcome)
				if outcome not in ("completed", "input_required") and not isinstance(
					kept, _Failed
				):
					span.set_attribute(_telemetry.ERROR_TYPE, outcome)
				self._end(info.key, asyncio.current_task(), kept)
				self._tell(
					AgentCallRecord(
						info,
						callee,
						hops,
						t_submit,
						time.time(),
						outcome,
						reply=reply,
						task_id=sent.task_id,
						deadline_s=None if call is None else call.deadline_s,
						t_commit=t_submit if committed is None else committed,
						t_admit=t_admit,
						t_send=sent.t_send,
					)
				)
				_telemetry.TOOL_DURATION.record(
					time.monotonic() - t,
					{
						_telemetry.GEN_AI_TOOL_NAME: tool.name,
						_telemetry.TOOL_KIND: "agent",
						_telemetry.TOOL_OUTCOME: outcome,
					},
				)

	async def _exchange(
		self, call: AgentCall, sent: _Sent, came: Incoming | None
	) -> AgentReply:
		"""Send the call, unless its task is known, then fetch its reply. What
		was sent goes in ``sent`` as it happens, for a call given up midway; a
		call sent from a run that its own caller gives up is cancelled (``came``).
		A transport that raises fails the call, but for ``ToolSetupError``,
		which fails the agent; once the call has a task, the runtime gives it
		up and cancels the task in the background, so that the callee does not
		run on for no one."""
		try:
			if sent.task_id is None:
				reply = await self.agents.send(call)
				sent.t_send = time.time()
				sent.task_id = reply.task_id
				self._note_sent(call.key, sent.task_id)
				if reply.ended:
					return reply
				if sent.task_id is None:
					return AgentReply(
						"failed", "the transport gave the call no task id"
					)
			else:
				self._note_sent(call.key, sent.task_id)
			if came is not None:
				came._watch(call.key, lambda: self._cancel_later(call, sent.task_id))
			reply = await self.agents.fetch(call, sent.task_id)
			if reply.task_id is not None:
				sent.task_id = reply.task_id  # sent again to a restarted callee
			return reply
		except ToolSetupError:
			raise
		except TimeoutError as exc:
			self._cancel_later(call, sent.task_id)
			return AgentReply("timeout", str(exc) or "timed out", sent.task_id)
		except Exception as exc:
			log.debug("agent call %s failed in its transport", call.key, exc_info=True)
			self._cancel_later(call, sent.task_id)
			return AgentReply(
				"failed", f"{type(exc).__name__}: {exc}"[:500], sent.task_id
			)

	async def _cancel_remote(self, call: AgentCall, task_id: str) -> None:
		"""Cancel the callee's task of a call its caller gave up. A cancel
		that raises is logged at debug level: most often the task has just
		ended, which a transport may report as an error."""
		try:
			await self.agents.cancel(call, task_id)
		except Exception:
			log.debug(
				"could not cancel task %s of agent call %s",
				task_id,
				call.key,
				exc_info=True,
			)
		else:
			self.agent_cancels += 1

	def _cancel_later(self, call: AgentCall, task_id: str | None) -> None:
		"""Cancel the callee's task in the background, if the call has one:
		at the call's deadline, when its transport fails it, or when the
		caller's run was given up."""
		if task_id is None:
			return
		task = asyncio.get_running_loop().create_task(
			self._cancel_remote(call, task_id)
		)
		self._cancelling.add(task)
		task.add_done_callback(self._cancelling.discard)
