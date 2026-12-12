"""Flowgentic's own agent loop: a runner for the agent host, on OpenAI-format
messages, without LangChain or LangGraph.

``LoopRunner(model, tools)`` runs tool-calling agents in a
``flowgentic.host.AgentHost``. The model replies; the tool calls of its reply
run, all at once; their results go back to the model; and so on until the
model answers. It is the agent that ``GraphRunner`` runs with a ReAct graph,
written as a ``while`` loop. ``GraphRunner`` stays, for graphs and for what
LangGraph adds: streaming, middleware, human-in-the-loop resumes.

- **Messages** are OpenAI Chat Completions dicts: ``role``, ``content``,
  ``tool_calls`` with JSON-string arguments, ``tool_call_id``. The output's
  messages, the state a suspension saves and ``trim`` all use them.
- **The model** is a ``flowgentic.fleet.Fleet``, which routes and admits each
  call by agent, or a transport (``flowgentic.fleet.Transport``), such as
  ``HTTPTransport``. Each model call is a GenAI ``chat`` span with its usage.
  A LangChain chat model, or the fleet's ``FleetChatModel``, is accepted too,
  through LangChain's adapter (``flowgentic.langchain``).
- **Tools** are ``flowgentic.tools`` declarations, which run on a
  ``ToolRuntime`` (task tools as RHAPSODY tasks, MCP tools through the tool
  service), and inline tools: plain functions, ``async`` or not, which run in
  the agent's process. A LangChain tool runs inline through the adapter. A
  tool's JSON schema comes from its pydantic ``args_schema``, or from the
  function's signature through pydantic. The calls of one reply run
  concurrently.
- **Suspension.** A task tool that suspends makes the loop save the agent's
  state, its messages and its count of model calls, to a ``KeyValueStore``
  with one put, and return ``Suspended``. The host awaits the task; the loop
  reads the state back with one get and goes on. The entry is deleted when the
  agent ends, however it ends, so the store holds the agents that are
  suspended or running since a suspension. A suspended agent holds no memory
  in the process. The store's calls run off the event loop: a slow store, as
  a store across nodes with one node slow, holds only the agents that wait for
  it, not every agent of the process. The runner awaits a store's own async
  calls (``AsyncKeyValueStore``: ``RadexStore``'s wait only for the manager
  they need), and runs a store's other calls on threads of its own, so such
  a store must be safe to call from several threads. A store that bounds its
  calls, as ``RadexStore`` does, bounds the agents' waits. An agent that ends
  by itself waits for its state to go, off the event loop. One that is
  cancelled, or that its host ends while it is suspended, has its state
  deleted on the event loop before its host returns, as in 0.7.0, and the
  loop waits for one call of the store at most: ``RadexStore`` tries a sync
  call on the loop once. The exception is a put that was still on its way
  when the agent was cancelled: it goes on, and its delete follows in the
  background. A new run of the same agent id waits until what an earlier run
  left on its way has ended, and a process that ends meanwhile awaits
  ``runner.aclose()``. An agent that leaves its process
  (``AgentHost.stop(leave=True)``) keeps its state, to resume in another;
  with a durable store, as a campaign's (``flowgentic.campaign``), so does an
  agent whose process is killed.
- **Resuming elsewhere.** A runner resumes an agent another runner saved, in
  this process or one that has ended: ``rebuild``, if given, first rebuilds
  its messages, once; then its pending calls are made again under their
  saved keys, after the runtime recalls those whose tasks ended
  (``ToolRuntime.recall``); and the turns after them take a token of this
  run's.
- **Ids across processes.** An agent whose host records it in a campaign,
  on the runtime's own ``Campaign`` object, has its turns keyed by the
  campaign's token for the agent and the process's epoch
  (``Campaign.take_token``), rather than by a token of the runner's. An agent
  that starts again from its input in a later process, or resumes from an
  earlier state than the process before reached, makes its model calls again
  under the same turn numbers: each reply's task calls find the tasks the
  same turn ran in any earlier process, by tool and arguments
  (``ToolRuntime.recall_turn``), whatever ids the model server gives the
  calls this time, and run only those it does not find. The epoch keeps a
  key from naming two calls of different processes, as one server's call
  ids, numbered per reply, would. The runner lists the agent's kept tasks
  once per run, from the campaign's second process on. A second run of an
  agent id in one process, as one resubmitted after it left a host, takes a
  token of its own, as does a conversation's turn: its calls never meet
  another run's, and find nothing kept.
- **Repeat safety.** A task or MCP call is keyed by the agent, the turn (the
  number of the model call that made it) and the call's id. On resume the
  suspended task is found again, not run again; a later turn that reuses a call
  id, as a server that numbers its calls per reply does, makes a new call.
- **Calls to other agents.** An agent tool (``flowgentic.tools.agent_tool``)
  sends a message to another agent through the runtime's transport, keyed in
  the same way, so a resume never sends it again. One that suspends waits
  until its call is sent, then suspends: the state it saves holds the
  callee's task id and the seconds the call has left, under ``agent_tasks``,
  and a resume that finds no reply in the runtime fetches it by that id.
- **Errors go to the model.** A tool that raises, arguments its schema
  refuses, a tool that does not exist, arguments that are not valid JSON, a
  failed task or MCP call: each becomes a tool result that says so. A runtime
  set up wrong, without the session or the service client a tool needs, fails
  the agent instead.
- **A limit on model calls.** ``max_model_calls`` counts over the agent's whole
  run, suspensions included; the call past it fails the agent with
  ``ModelCallLimitExceeded``.
- **Structured answers.** With ``response_format``, a pydantic model, the model
  answers by calling a tool of that model's name, on its own in its reply; the
  arguments are validated, and a refusal goes back to the model. A plain reply
  that parses as the model's JSON is accepted too; any other plain reply is
  answered with a request to call the tool.
- **Trimming.** ``trim(messages)``, a function or a coroutine function, is
  called before each model call. What it returns is the agent's history from
  then on: what the model sees, what a suspension saves, what the output
  holds. It must keep each tool call with its result.
- **Rebuilding.** ``rebuild(messages)``, a function or a coroutine function,
  is called once when the runner resumes an agent from a state another
  runner saved, in an earlier process or in this one: after a wait across
  processes no KV cache survives, so the first model call pays its whole
  prompt again. What it returns is the agent's history from then on: what
  the model sees, what a suspension saves, what the output holds. It must
  keep each tool call with its result, and the last reply's calls, which the
  agent resumes on. None by default: the history stays whole.
  ``prune_results`` keeps the task, every reply and the last reply's
  results, and drops the content of older tool results; a tool the model
  calls again for a dropped result runs again, under its new turn.
- **Each call's arguments.** ``model_kwargs`` is a dict that goes with every
  model call, or a function, or a coroutine function, of the agent's id and
  its messages that returns one call's: as a thinking budget for an agent's
  decision calls. It is called once per model call, after ``trim``, with the
  history the call sends without the system prompt, which it must not change.
- **An inbox.** ``inbox``, a function or a coroutine function of the agent's
  id, is called before each model call, before ``trim``. The messages it
  returns, strings as user messages, join the agent's history there: how a
  person steers an agent while it runs. It returns each message once; one
  that raises fails the agent's run. An inbox that may give a message again,
  as one that gives its messages at least once across processes, gives it as
  ``InboxMessage(key, message)``: the agent takes each key once. The keys it
  has taken go with its history: in its saved state, in its output
  (``LoopOutput.read``) and in each ``Interruption``, and an input
  ``{"messages": [...], "read": [...]}`` starts a run with them. A message
  whose key the history holds already is left out.
- **Interrupts.** An inline tool that raises ``Interrupt(value)`` stops its
  agent: the host ends it as interrupted, with an ``Interruption`` that holds
  the value, the call and the history. The store keeps nothing of it, but in
  a conversation. When
  the same reply's task tools suspend, the agent suspends first; once the
  tasks have ended, the interrupting tool is called again, and stops it then,
  with the tasks' results in the history.
- **Conversations.** An agent whose input is a ``Turn``
  (``flowgentic.tools.conversations``), as a transport that keeps
  conversations gives a called run, runs one message of a conversation. The
  loop reads the conversation's state, its messages, from the store with one
  get, under ``conversation_key(agent, conversation)``; it goes on from there
  with the message as a user message, or from the start with none saved. When
  the turn ends, finished or interrupted, it puts the state back with one put,
  before the run ends. A turn that fails or is cancelled leaves the state as
  the last turn left it. A turn that suspends saves its own state, as any
  agent does, between. If the last turn was interrupted, the message is the
  answer: it becomes the result of the tool call that raised ``Interrupt``,
  and the agent goes on from there, rather than from a new user message,
  which a server would refuse while a call has no result. The reply's other
  calls all have their results by then, as an agent suspends on its tasks
  before an interrupt stops it; another call that raised ``Interrupt`` runs
  again, and asks again. ``max_model_calls`` counts the calls of each
  message, an answer included, on its own.
  ``forget(agent, conversation)`` deletes the state.
- **Accounting and telemetry.** The agent's states are counted as the host's
  other parts count them: model calls (through the fleet, or around a
  transport's call), waits on tasks, calls to the tool service, inline tools
  as working. Task and MCP calls are ``execute_tool`` spans under the agent's
  ``invoke_agent`` span, and each suspension is the host's
  ``flowgentic.agent.suspend`` event.

An agent's input is a string, a message (a dict with a ``role``), a list of
messages or a dict with ``messages``, as a LangGraph graph's input; LangChain
messages are converted. Anything else fails the agent with ``TypeError``.
``Agent.config`` is not read. A finished agent's output is a ``LoopOutput``.
The runner never changes the caller's messages.
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import itertools
import json
import logging
import os
import sys
import time
import typing
import uuid
import weakref
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import MISSING, dataclass, fields
from functools import partial
from typing import Any

from opentelemetry.trace import Status, StatusCode
from pydantic import BaseModel, ValidationError, create_model

from flowgentic import _agents, _telemetry
from flowgentic._agents import AgentState, ModelCallLimitExceeded, ToolSetupError
from flowgentic.fleet import Fleet, Reply, _as_transport, _complete
from flowgentic.fleet._transport import _sendable
from flowgentic.host import (
	Agent,
	Finished,
	Interrupted,
	StateNotSaved,
	Step,
	Suspended,
)
from flowgentic.store import KeyValueStore, MemoryStore
from flowgentic.tools import AgentTool, McpTool, TaskTool, ToolRuntime, Turn
from flowgentic.tools.conversations import TurnOrder, conversation_key

__all__ = [
	"DROPPED",
	"InboxMessage",
	"Interrupt",
	"Interruption",
	"LoopOutput",
	"LoopRunner",
	"ModelCallLimitExceeded",
	"prune_results",
]

log = logging.getLogger(__name__)

# What the model reads when a call fails, as LangGraph's ToolNode words it.
ERROR = "Error: {error}\n Please fix your mistakes."
NOT_A_TOOL = "Error: {name} is not a valid tool, try one of [{names}]."
ANSWERED = "Answer recorded."
NOT_RUN = "Error: this call was not run: the conversation went on without its result."

Trim = Callable[[list[dict]], Sequence[dict] | Awaitable[Sequence[dict]]]
Rebuild = Trim

DROPPED = (
	"[This result was left out when the agent resumed in a new process; your "
	"replies after it used it.]"
)
"""What ``prune_results`` leaves of an older tool result."""


def prune_results(messages: list[dict]) -> list[dict]:
	"""A ``rebuild`` for ``LoopRunner``: ``messages`` with the content of
	each tool result before the last model reply replaced by ``DROPPED``. The
	task, every reply, and the results of the last reply's calls, which the
	agent resumes on, are kept whole, and each tool call keeps a result."""
	last = max(
		(i for i, m in enumerate(messages) if m.get("role") == "assistant"),
		default=-1,
	)
	return [
		{**m, "content": DROPPED}
		if i < last and m.get("role") == "tool" and m.get("content") != DROPPED
		else m
		for i, m in enumerate(messages)
	]


Inbox = Callable[[str], Sequence[Any] | Awaitable[Sequence[Any]]]
ModelKwargs = Callable[
	[str, list[dict]], Mapping[str, Any] | Awaitable[Mapping[str, Any]]
]


@dataclass(frozen=True, slots=True)
class InboxMessage:
	"""A message an inbox gives with a key of its own, such as the command
	that sent it: the agent takes it once, however often the inbox gives it.
	``message`` is any message the inbox could give alone: a string, as a user
	message, or a message."""

	key: str
	message: Any


@dataclass(frozen=True, slots=True)
class LoopOutput:
	"""A finished agent's output: its messages, the validated answer when the
	runner has a ``response_format``, its model calls, and the keys of the
	inbox's messages its history holds (``InboxMessage``)."""

	messages: list[dict]
	structured_response: Any = None
	model_calls: int = 0
	read: tuple[str, ...] = ()

	def __setstate__(self, state: Sequence[Any]) -> None:
		_set_state(self, state)


@dataclass(frozen=True, slots=True)
class Interruption:
	"""Why an agent stopped: the value its tool raised ``Interrupt`` with, the
	tool call (in the reply's ``tool_calls`` format), the agent's messages
	then, in which that call has no result, and the keys of the inbox's
	messages they hold (``InboxMessage``)."""

	value: Any
	tool_call: dict
	messages: list[dict]
	model_calls: int
	read: tuple[str, ...] = ()

	def __setstate__(self, state: Sequence[Any]) -> None:
		_set_state(self, state)


def _set_state(obj: object, state: Sequence[Any]) -> None:
	"""Set a frozen dataclass's fields from its pickled ``state``, their
	values in order: the fields a pickle made before they were added lacks
	take their defaults."""
	for i, f in enumerate(fields(obj)):
		if i < len(state):
			value = state[i]
		elif f.default is not MISSING:
			value = f.default
		elif f.default_factory is not MISSING:
			value = f.default_factory()
		else:
			raise TypeError(f"a pickled {type(obj).__name__} lacks {f.name}")
		object.__setattr__(obj, f.name, value)


class Interrupt(Exception):  # noqa: N818  # a signal, as LangGraph's interrupt
	"""Raised by an inline tool to stop its agent; the host ends the agent as
	interrupted, with an ``Interruption`` that carries ``value``."""

	def __init__(self, value: object = None) -> None:
		super().__init__(value)
		self.value = value


@dataclass(frozen=True, slots=True)
class _Call:
	"""One tool call of a reply. ``args`` is ``None`` when the model's
	arguments did not parse, and ``error`` says why."""

	id: str
	name: str
	args: dict | None
	error: str | None
	raw: dict


@dataclass(frozen=True, slots=True)
class _Inline:
	"""A function the loop runs in the agent's process."""

	name: str
	description: str
	schema: Any
	fn: Callable[..., Any]
	with_call_id: bool = False  # called with ``_call_id``, the call's id
	is_async: bool = True  # else run in a thread, off the event loop


class _Result:
	"""What one tool call gave: a result for the model (an error or not), a task
	to wait on, an interrupt, or a structured answer."""

	__slots__ = ("message", "error", "wait", "interrupt", "answer", "call")

	def __init__(
		self,
		message: dict | None = None,
		error: bool = False,
		wait: tuple[str, str] | None = None,
		interrupt: Interrupt | None = None,
		answer: BaseModel | None = None,
		call: dict | None = None,
	) -> None:
		self.message = message
		self.error = error
		self.wait = wait
		self.interrupt = interrupt
		self.answer = answer
		self.call = call  # a call to another agent that suspends: what to save


# The state ``LoopRunner.saved`` read, for the resume that follows it in the
# same task: (runner, task, agent id, state). A task started meanwhile copies
# the context, but is not the task that read it.
_READ: contextvars.ContextVar[tuple[Any, Any, str, dict] | None] = (
	contextvars.ContextVar("flowgentic_loop_read", default=None)
)


class LoopRunner:
	"""Runs tool-calling agents; see the module's docstring.

	``model``: a ``Fleet``, a transport, or a LangChain chat model.
	``tools``: ``task_tool`` and ``mcp_tool`` declarations, which need
	``runtime``, and inline tools. ``store``: where suspended agents' state
	goes, a ``MemoryStore`` by default; each agent's key is ``key_prefix`` and
	its id. ``system_prompt`` goes first in every model call and is never saved
	or trimmed. ``model_kwargs`` go with every model call, such as
	``max_tokens``; given as a function of the agent's id and its messages,
	they are that function's for each call. With a fleet, ``reserve`` and
	``meta`` among them are the fleet's (``Fleet.ainvoke``). ``response_format``,
	``max_model_calls``, ``trim``, ``rebuild`` and ``inbox``: see the module's
	docstring.
	``store_threads``: the threads that call a store without async calls, off
	the event loop, up to that many calls at once: such a store must be safe to
	call from several threads (``KeyValueStore``). 0 calls it on the event loop,
	one call at a time, as for a store whose calls never wait.
	``conversation_prefix``: the start of the keys of conversations' states
	(``conversation_key``).
	"""

	def __init__(
		self,
		model: object,
		tools: Iterable[object] = (),
		*,
		runtime: ToolRuntime | None = None,
		store: KeyValueStore | None = None,
		system_prompt: str | None = None,
		response_format: type[BaseModel] | None = None,
		max_model_calls: int = 25,
		trim: Trim | None = None,
		rebuild: Rebuild | None = None,
		model_kwargs: Mapping[str, Any] | ModelKwargs | None = None,
		key_prefix: str = "loop/",
		store_threads: int = 8,
		inbox: Inbox | None = None,
		conversation_prefix: str = "conversation/",
	) -> None:
		if max_model_calls < 1:
			raise ValueError("max_model_calls must be at least 1")
		if store_threads < 0:
			raise ValueError("store_threads must be 0 or more")
		if not (
			model_kwargs is None
			or isinstance(model_kwargs, Mapping)
			or callable(model_kwargs)
		):
			raise TypeError(
				"model_kwargs is a dict, or a function of the agent's id and "
				f"messages that returns one, not {type(model_kwargs).__name__}"
			)
		fleet = model if isinstance(model, Fleet) else getattr(model, "fleet", None)
		self._fleet: Fleet | None = fleet if isinstance(fleet, Fleet) else None
		self._transport = None if self._fleet is not None else _as_transport(model)
		self.runtime = runtime
		self.store = store if store is not None else MemoryStore()
		self.system_prompt = system_prompt
		self.response_format = response_format
		self.max_model_calls = max_model_calls
		self.trim = trim
		self.rebuild = rebuild
		self.inbox = inbox
		self.model_kwargs: dict | ModelKwargs = (
			model_kwargs
			if callable(model_kwargs) and not isinstance(model_kwargs, Mapping)
			else dict(model_kwargs or {})
		)
		self.key_prefix = key_prefix
		self.conversation_prefix = conversation_prefix
		self._turns = TurnOrder()
		# In each task's turn, with the number of the agent's run, so that two
		# runners in one process, whose agents may share ids and call ids, never
		# share a task, through a runtime or the host's registrations; nor two
		# runs of one agent id, as a server's for two messages. In full: an agent
		# call's key is its message's id at a callee that many processes reach,
		# whose agents may share ids too.
		self._token = uuid.uuid4().hex
		self._runs = itertools.count()
		self._system = (
			None
			if system_prompt is None
			else {"role": "system", "content": system_prompt}
		)

		self._tools: dict[str, TaskTool | McpTool | AgentTool | _Inline] = {}
		self._arg_schemas: dict[str, Any] = {}
		schemas: list[dict] = []
		for tool in tools:
			if isinstance(tool, (TaskTool, McpTool, AgentTool)):
				if runtime is None:
					raise ValueError(
						f"{tool.name} is a task, MCP or agent tool: the runner needs "
						"a ToolRuntime (runtime=...)"
					)
				if isinstance(tool, (TaskTool, AgentTool)):
					runtime.check(tool)  # set up wrong: fails here, not in an agent
				schema = tool.args_schema
				if schema is None and isinstance(tool, TaskTool):
					schema = _signature_schema(tool.name, tool.fn)
				name, description, runs = tool.name, tool.description, tool
			else:
				runs = _inline(tool)
				name, description, schema = runs.name, runs.description, runs.schema
			if name in self._tools:
				raise ValueError(f"two tools are named {name!r}")
			self._tools[name] = runs
			self._arg_schemas[name] = schema
			schemas.append(_tool_schema(name, description, schema))
		self._answer: str | None = None
		if response_format is not None:
			self._answer = response_format.__name__
			if self._answer in self._tools:
				raise ValueError(
					f"a tool is named {self._answer!r}, as the response format is"
				)
			description = (response_format.__doc__ or "").strip() or self._answer
			schemas.append(_tool_schema(self._answer, description, response_format))
		self.tool_schemas: list[dict] = schemas

		self._saved: set[str] = set()  # agents with an entry in the store
		# Sync inline tools run on the runner's own threads: the event loop's
		# default executor also resolves host names for the model's
		# connections, which slow tools queued there would hold up.
		self._threads = min(32, (os.cpu_count() or 1) + 4)
		self._executor: ThreadPoolExecutor | None = None
		self._finalizer: weakref.finalize | None = None
		# The store's calls run on threads of their own, off the event loop: a
		# call that waits on a slow store holds one agent, not the process's.
		self._store_threads = store_threads
		self._store_executor: ThreadPoolExecutor | None = None
		self._store_finalizer: weakref.finalize | None = None
		# The puts and deletes of an agent's state that may outlive the task that
		# awaits them, by agent id: a put that a cancel left on its store thread,
		# its delete, and a delete that a cancel left. The next run of the id
		# waits until there are none (``_settled``), and so does ``aclose``.
		self._in_flight: dict[str, set[asyncio.Future]] = {}
		self.model_calls = 0
		self.tool_calls = 0
		self.tool_errors = 0
		self.suspensions = 0
		self.interrupts = 0
		self.store_puts = 0
		self.store_gets = 0
		self.store_deletes = 0
		self.delete_failures = 0
		self.deletes_left = 0

	def key(self, agent_id: str) -> str:
		"""The store key of an agent's saved state."""
		return f"{self.key_prefix}{agent_id}"

	def conversation_key(self, agent_id: str, conversation: str) -> str:
		"""The store key of a conversation's state: ``conversation_prefix``,
		the agent's id and the conversation's, with ``/`` between them, and
		each ``/`` or ``%`` in them written ``%2F`` or ``%25``."""
		return conversation_key(self.conversation_prefix, agent_id, conversation)

	# --- the Runner protocol ---------------------------------------------------------

	async def start(self, agent: Agent) -> Step:
		"""Run the agent from its input until it ends, suspends or stops; a
		``Turn`` from its conversation's state."""
		self._take_read(agent.id)
		await self._settled(agent.id)
		if isinstance(agent.input, Turn):
			_agents.set_conversation(agent.input.conversation)
			return await self._turn(agent.id, agent.input)
		messages = _answer_skipped(_messages(agent.input))
		stable = self._stable_token(agent.id)
		token = stable or f"{self._token}-{next(self._runs)}"
		return await self._run(
			agent.id, messages, 0, token, replay=stable, read=_read_of(agent.input)
		)

	def _stable_token(self, agent_id: str) -> str | None:
		"""The campaign's token for the agent's turns in this run
		(``Campaign.take_token``): only if its host records it in the campaign
		the runtime keeps, and no earlier run of the agent in this process
		took it."""
		campaign = _agents.campaign()
		if campaign is None or campaign is not getattr(self.runtime, "campaign", None):
			return None
		return campaign.take_token(agent_id)

	async def _turn(self, agent_id: str, turn: Turn) -> Step:
		"""One message of a conversation: its state read back, the message
		added, or given as the answer the last turn asked for, and the loop
		run on."""
		key = self.conversation_key(turn.agent_id, turn.conversation)
		await self._turns.enter(key, agent_id)  # a cancelled turn's run ends first
		await self._settled(_conversation(key))  # and a put it left on its way
		state = None
		if turn.last != "new":  # a new one has nothing saved
			state = await self._stored("get", key, None)
			self.store_gets += 1
		said = turn.message if turn.input is None else turn.input
		token = f"{self._token}-{next(self._runs)}"
		if state is None:
			return await self._run(
				agent_id, _answer_skipped(_messages(said)), 0, token, turn=turn
			)
		messages = state["messages"]
		read = list(state.get("read") or ())
		asking = state.get("asking") or ()
		if asking and not turn.answers:
			# A new request, not the answer: each question goes unanswered.
			messages.extend(
				{"role": "tool", "tool_call_id": call_id, "content": NOT_ANSWERED}
				for call_id in asking
			)
			asking = ()
		if not asking:
			messages.extend(_answer_skipped(_messages(said)))
			return await self._run(agent_id, messages, 0, token, turn=turn, read=read)
		# The answer: the result of the call that asked, and the agent goes on
		# from there, with the model calls of a message of its own. The reply's
		# other calls have their results, but those that asked too, which run
		# again and ask.
		messages.append(
			{"role": "tool", "tool_call_id": asking[0], "content": _text(turn.message)}
		)
		i, made, _ = _pending(messages)
		_order(messages, i, made)
		return await self._run(agent_id, messages, 0, token, turn=turn, read=read)

	async def forget(self, agent_id: str, conversation: str) -> None:
		"""Delete a conversation's state, once its last turn's run has ended,
		and a put a cancelled turn left on its way; nothing if it has none."""
		key = self.conversation_key(agent_id, conversation)
		await self._turns.ended(key)
		await self._settled(_conversation(key))
		await self._stored("delete", key)
		self.store_deletes += 1

	async def resume(self, agent: Agent, done: dict[str, Any]) -> Step:
		"""Read the agent's state back and run it on; its tasks have ended."""
		if isinstance(agent.input, Turn):
			_agents.set_conversation(agent.input.conversation)
		state = self._take_read(agent.id)
		# A state ``saved`` read starts a run of its own; any other resume goes
		# on with the run that suspended.
		new_run = state is not None
		if state is None:
			await self._settled(agent.id)
			state = await self._stored("get", self.key(agent.id), None)
			self.store_gets += 1
		if state is None:
			raise RuntimeError(
				f"agent {agent.id!r} has no saved state under {self.key(agent.id)!r}: "
				"if another runner uses this store, and its agents can have the "
				"same ids, give each runner its own key_prefix"
			)
		# Its state is in the store, whichever runner saved it; its tasks are
		# keyed by the token saved with it.
		self._saved.add(agent.id)
		token = state.get("token", self._token)
		# A state saved without its runner's token: the run's token begins with it.
		other = state.get("runner", token.split("-", 1)[0]) != self._token
		fresh = replay = None
		if other or new_run:
			# Saved by another runner, maybe in a process that has ended, or by an
			# earlier run of this one: what its pending tasks gave may be in the
			# runtime's campaign, and the turns from here on take this run's
			# token, so that their keys never meet those of turns an earlier run
			# in this process made after it saved this state. In a campaign it
			# is the agent's own, and the turns find the tasks they ran before.
			if not isinstance(agent.input, Turn):
				replay = self._stable_token(agent.id)
			fresh = replay or f"{self._token}-{next(self._runs)}"
		return await self._run(
			agent.id,
			state["messages"],
			state["model_calls"],
			token,
			state.get("agent_tasks") or {},
			agent.input if isinstance(agent.input, Turn) else None,
			fresh=fresh,
			other=other,
			replay=replay,
			read=list(state.get("read") or ()),
		)

	async def discard(self, agent_id: str) -> None:
		"""Delete the agent's saved state, if the store holds one, so that it
		starts from its input: a host with a campaign does so for an agent
		reopened to start again (``AgentRecord.restart``)."""
		_READ.set(None)
		await self._settled(agent_id)
		await self._stored("delete", self.key(agent_id))
		self.store_deletes += 1

	async def saved(self, agent_id: str) -> bool:
		"""Whether the store holds the agent's state, saved at its last
		suspension, by this runner or by another on the same store: a host
		with a campaign resumes the agent if so, and starts it if not. It
		reads the state, and the ``resume`` or ``start`` that follows it in
		the same task takes it: a store that fails, fails here, before the
		agent runs. The state read stays in the task's context, for that
		call only."""
		_READ.set(None)
		await self._settled(agent_id)
		state = await self._stored("get", self.key(agent_id), None)
		self.store_gets += 1
		if state is None:
			return False
		_READ.set((self, asyncio.current_task(), agent_id, state))
		return True

	def _take_read(self, agent_id: str) -> dict | None:
		"""The state ``saved`` read for this agent in this task, once."""
		read = _READ.get()
		if read is None:
			return None
		_READ.set(None)
		runner, task, read_id, state = read
		mine = runner is self and task is asyncio.current_task() and read_id == agent_id
		return state if mine else None

	def close(self) -> None:
		"""End the threads that run sync inline tools and call the store, once
		their calls end; a later run makes new ones. They end, too, when the
		runner is collected.

		A put that a cancelled agent left on its way, and its delete, are not
		waited for, which a sync call on the event loop cannot do: they are counted
		in ``deletes_left`` and logged, and go on. ``await aclose()`` waits for
		them first."""
		self._leave_behind()
		self._close_pools()

	async def aclose(self, timeout: float = 30.0) -> None:
		"""``close``, after waiting up to ``timeout`` seconds for the puts that
		cancelled agents left on their way, and the deletes that follow them, to
		end. An agent cancelled while its state goes in leaves that put on its
		store thread, and a loop that ends first, as ``asyncio.run`` does when its
		main task returns, cancels those of a store with async calls. What is still
		on its way after ``timeout`` is counted in ``deletes_left``, not in
		``delete_failures``, and logged once; it goes on on its thread."""
		end = time.monotonic() + timeout
		self._leave_behind(keep=asyncio.get_running_loop())
		while self._in_flight and (left := end - time.monotonic()) > 0:
			calls = {c for calls in self._in_flight.values() for c in calls}
			await asyncio.wait(calls, timeout=left)
		self.close()

	def _leave_behind(
		self,
		keep: asyncio.AbstractEventLoop | None = None,
		agent_id: str | None = None,
	) -> None:
		"""Count the calls still on their way as left, once each, and stop tracking
		them: all of them (of one agent, with ``agent_id``), or, with ``keep``,
		those of loops other than that one, which have ended and will never
		report back."""
		gone = 0
		for aid in [agent_id] if agent_id is not None else list(self._in_flight):
			calls = self._in_flight.get(aid)
			if not calls:
				continue
			out = {c for c in calls if keep is None or c.get_loop() is not keep}
			calls -= out
			gone += len(out)
			if not calls:
				del self._in_flight[aid]
		if gone:
			self._left(gone)

	def _left(self, n: int) -> None:
		"""``n`` of an agent's puts or deletes did not report back before the
		runner closed or its loop ended: the state may still be in the store. Left,
		not failed: they may yet end."""
		self.deletes_left += n
		log.log(
			logging.WARNING if self.deletes_left == n else logging.DEBUG,
			"%d puts or deletes of agents' state were still on their way when the "
			"runner closed or its loop ended; the state may stay in the store "
			"(``await runner.aclose()`` waits for them)",
			n,
		)

	def _close_pools(self) -> None:
		finalizer, self._finalizer, self._executor = self._finalizer, None, None
		if finalizer is not None:
			finalizer()  # shuts the pool down, without waiting, once
		finalizer, self._store_finalizer = self._store_finalizer, None
		self._store_executor = None
		if finalizer is not None:
			finalizer()

	def _pool(self) -> ThreadPoolExecutor:
		if self._executor is None:
			self._executor = ThreadPoolExecutor(
				max_workers=self._threads, thread_name_prefix="flowgentic-inline"
			)
			self._finalizer = weakref.finalize(
				self, self._executor.shutdown, wait=False
			)
		return self._executor

	def _store_pool(self) -> ThreadPoolExecutor:
		if self._store_executor is None:
			self._store_executor = ThreadPoolExecutor(
				max_workers=self._store_threads, thread_name_prefix="flowgentic-store"
			)
			self._store_finalizer = weakref.finalize(
				self, self._store_executor.shutdown, wait=False
			)
		return self._store_executor

	def _store_call(self, name: str, *args: Any) -> asyncio.Future:
		"""The store's call ``name(*args)``, begun now, as a future of this loop:
		the store's own async call (``aget`` for ``get``) if it has one, else
		the call on the runner's store threads."""
		acall = getattr(self.store, "a" + name, None)
		if acall is not None:
			return asyncio.ensure_future(acall(*args))
		return asyncio.get_running_loop().run_in_executor(
			self._store_pool(), partial(getattr(self.store, name), *args)
		)

	def _store_waits(self, name: str) -> bool:
		"""Whether the store's call ``name`` is awaited, not made on the loop."""
		return bool(self._store_threads) or hasattr(self.store, "a" + name)

	async def _stored(self, name: str, *args: Any) -> Any:
		"""The store's call ``name(*args)``, off the event loop unless the store
		has no async call and ``store_threads`` is 0."""
		if not self._store_waits(name):
			return getattr(self.store, name)(*args)
		return await self._store_call(name, *args)

	def stats(self) -> dict:
		"""Model calls, tool calls and their errors, suspensions, interrupts, and
		the calls made to the store: the deletes that failed (``delete_failures``),
		and those still on their way when the runner closed or its loop ended
		(``deletes_left``)."""
		return {
			"model_calls": self.model_calls,
			"tool_calls": self.tool_calls,
			"tool_errors": self.tool_errors,
			"suspensions": self.suspensions,
			"interrupts": self.interrupts,
			"store_puts": self.store_puts,
			"store_gets": self.store_gets,
			"store_deletes": self.store_deletes,
			"delete_failures": self.delete_failures,
			"deletes_left": self.deletes_left,
		}

	# --- the loop --------------------------------------------------------------------

	async def _run(
		self,
		agent_id: str,
		messages: list[dict],
		calls: int,
		token: str,
		tasks: Mapping[str, dict] | None = None,
		turn: Turn | None = None,
		*,
		fresh: str | None = None,
		other: bool = False,
		replay: str | None = None,
		read: list[str] | None = None,
	) -> Step:
		"""Run the agent from its messages. ``turn``: a conversation's, whose
		state is put as the run ends (``_keep``). ``fresh``: for a new run of
		a saved state, the token of the turns after its pending calls.
		``other``: another runner saved the state: ``rebuild`` rebuilds it, and
		the runtime recalls its pending calls (``ToolRuntime.recall``).
		``replay``: the campaign's token for the agent and this process's
		epoch, which its turns take: its model calls find the tasks the same
		turns ran in earlier processes. ``read``: the keys of the inbox's
		messages the history holds (``InboxMessage``), which the run adds to."""
		read = [] if read is None else read
		try:
			if other:
				if self.rebuild is not None:
					messages = await self._rebuilt(messages)
				await self._recall(agent_id, messages, calls, token)
			kept = None
			if replay is not None:
				campaign = getattr(self.runtime, "campaign", None)
				if campaign is not None and campaign.epoch > 1:
					kept = (
						await self.runtime.kept_turns(
							agent_id, replay.rsplit(".", 1)[0]
						)
						or None
					)
			step = await self._loop(
				agent_id, messages, calls, token, tasks or {}, read, fresh, kept
			)
			if turn is not None and not isinstance(step, Suspended):
				await self._keep(turn, step)
		except StateNotSaved:
			# Its last saved state stays, for the process it resumes in.
			self._saved.discard(agent_id)
			self._tell_fleet(agent_id)
			raise
		except Exception:
			await self._finish(agent_id)
			raise
		except BaseException:
			# Cancelled: its host does not wait for the store.
			self._end(agent_id)
			raise
		if not isinstance(step, Suspended):
			await self._finish(agent_id)
		return step

	async def _loop(
		self,
		agent_id: str,
		messages: list[dict],
		calls: int,
		token: str,
		tasks: Mapping[str, dict],
		read: list[str],
		fresh: str | None = None,
		kept: dict[int, list[str]] | None = None,
	) -> Step:
		"""Run the agent's turns. ``read``: the keys of the inbox's messages
		the history holds, which the inbox adds to. ``fresh``: the token of the
		turns after the pending calls, for a new run of a saved state.
		``kept``: the keys of the tasks the campaign keeps of the turns to
		come, by turn, which their calls may find again
		(``ToolRuntime.recall_turn``)."""
		i, made, pending = _pending(messages)
		while True:
			if pending:
				step = await self._tools_turn(
					agent_id, messages, calls, token, i, made, pending, tasks, read
				)
				tasks = {}  # the task ids saved for the calls that suspended
				if step is not None:
					return step
			if fresh is not None:
				token, fresh = fresh, None
			if calls >= self.max_model_calls:
				raise ModelCallLimitExceeded(
					f"agent {agent_id!r} reached its limit of {calls} model calls "
					"without an answer"
				)
			if self.inbox is not None:
				messages.extend(await self._inboxed(agent_id, read))
			if self.trim is not None:
				messages = await self._trimmed(messages)
			reply = await self._ask(agent_id, messages)
			calls += 1
			self.model_calls += 1
			messages.append(reply.message())
			i, made = len(messages) - 1, _calls_of(reply, messages[-1])
			pending = made
			if kept:
				# This turn's kept tasks, if any; earlier turns' will not come again.
				here = kept.pop(calls, None)
				for n in [n for n in kept if n < calls]:
					del kept[n]
				if here and made:
					await self._found_again(agent_id, f"{token}-{calls}", made, here)
			if made:
				continue
			if self._answer is None:
				return Finished(LoopOutput(messages, None, calls, tuple(read)))
			answer = self._parse(reply)
			if answer is not None:
				return Finished(LoopOutput(messages, answer, calls, tuple(read)))
			nudge = f"Answer by calling the {self._answer} tool, on its own."
			messages.append({"role": "user", "content": nudge})

	async def _inboxed(self, agent_id: str, read: list[str]) -> list[dict]:
		"""The messages the inbox holds for the agent, as OpenAI-format
		messages, but those whose key ``read`` holds (``InboxMessage``): the
		others' keys join it."""
		out = self.inbox(agent_id)
		if inspect.isawaitable(out):
			out = await out
		if isinstance(out, (str, InboxMessage)):  # one message
			out = [out]
		if not out:
			return []
		taken = []
		for item in out:
			if not isinstance(item, InboxMessage):
				taken.append(item)
			elif item.key not in read:
				read.append(item.key)
				taken.append(item.message)
		return _messages(taken) if taken else []

	async def _rebuilt(self, messages: list[dict]) -> list[dict]:
		out = self.rebuild(messages)
		if inspect.isawaitable(out):
			out = await out
		return list(out)

	async def _found_again(
		self, agent_id: str, scope: str, made: list[_Call], kept: list[str]
	) -> None:
		"""Have the runtime read back, for a model call made again, what the
		campaign kept of the tasks the same turn made before: its task calls
		with the same tool and arguments run nothing."""
		calls = []
		for call in made:
			tool = self._tools.get(call.name)
			if not isinstance(tool, TaskTool) or call.args is None:
				continue
			try:
				args = _validate(self._arg_schemas[call.name], call.args)
			except ValidationError:
				continue  # the call fails, without a task
			calls.append((tool, call.id, args))
		if calls:
			await self.runtime.recall_turn(agent_id, scope, calls, kept)

	async def _trimmed(self, messages: list[dict]) -> list[dict]:
		out = self.trim(messages)
		if inspect.isawaitable(out):
			out = await out
		return list(out)

	async def _ask(self, agent_id: str, messages: list[dict]) -> Reply:
		kwargs = self.model_kwargs
		if not isinstance(kwargs, dict):
			kwargs = await self._call_kwargs(agent_id, messages)
		sent = messages if self._system is None else [self._system, *messages]
		tools = self.tool_schemas or None
		if self._fleet is not None:
			# the fleet notes the reply's tool calls for the tasks' records
			return await self._fleet.ainvoke(agent_id, sent, tools=tools, **kwargs)
		with _agents.activity(AgentState.MODEL_REQUEST):
			reply = await _complete(self._transport, sent, tools, kwargs)
		# when the agent committed to the reply's tool calls
		_agents.note_reply(
			agent_id, time.time(), [c.id for c in reply.tool_calls if c.id]
		)
		return reply

	async def _call_kwargs(self, agent_id: str, messages: list[dict]) -> dict:
		"""One model call's keywords, from the runner's ``model_kwargs``
		function."""
		out = self.model_kwargs(agent_id, messages)
		if inspect.isawaitable(out):
			out = await out
		if not isinstance(out, Mapping):
			raise TypeError(
				f"model_kwargs returned {type(out).__name__}: give a dict of the "
				"model call's keywords"
			)
		return dict(out)

	def _parse(self, reply: Reply) -> BaseModel | None:
		try:
			return self.response_format.model_validate_json(reply.content)
		except ValidationError:
			return None

	async def _tools_turn(
		self,
		agent_id: str,
		messages: list[dict],
		calls: int,
		token: str,
		i: int,
		made: list[_Call],
		pending: list[_Call],
		saved: Mapping[str, dict],
		read: list[str],
	) -> Step | None:
		scope = f"{token}-{calls}"  # the same when the agent resumes
		alone = len(made) == 1
		if len(pending) == 1:
			results = [await self._call(agent_id, scope, pending[0], alone, saved)]
		else:
			tasks = [
				asyncio.ensure_future(self._call(agent_id, scope, call, alone, saved))
				for call in pending
			]
			try:
				results = await asyncio.gather(*tasks)
			except BaseException:
				# One call failed the agent: stop the others.
				for task in tasks:
					task.cancel()
				await asyncio.gather(*tasks, return_exceptions=True)
				raise
		waits: list[tuple[str, str]] = []
		sent: dict[str, dict] = {}  # the calls to other agents that wait
		stops: list[Interruption] = []
		answer = None
		for call, result in zip(pending, results, strict=True):
			if result.message is not None:
				messages.append(result.message)
				self.tool_calls += 1
				if result.error:
					self.tool_errors += 1
			if result.wait is not None:
				waits.append(result.wait)
				if result.call is not None:
					sent[result.wait[1]] = result.call
			if result.interrupt is not None:
				stops.append(
					Interruption(
						result.interrupt.value, call.raw, messages, calls, tuple(read)
					)
				)
			if result.answer is not None:
				answer = result.answer
		_order(messages, i, made)
		if waits:
			# Tasks first: an agent never ends interrupted with tasks in flight.
			# Its interrupted calls have no result yet, so they run again once
			# the tasks have ended, and stop it then.
			await self._save(agent_id, messages, calls, token, sent, read)
			return Suspended(tuple(waits))
		if stops:
			self.interrupts += 1
			return Interrupted(tuple(stops))
		if answer is not None:
			return Finished(LoopOutput(messages, answer, calls, tuple(read)))
		return None

	# --- one tool call ---------------------------------------------------------------

	async def _call(
		self,
		agent_id: str,
		scope: str,
		call: _Call,
		alone: bool,
		saved: Mapping[str, dict],
	) -> _Result:
		if call.args is None:
			error = call.error or "not valid JSON"
			return _error(
				call,
				ERROR.format(
					error=f"the arguments of {call.name} are not valid: {error}"
				),
			)
		if call.name == self._answer:
			return self._answer_call(call, alone)
		tool = self._tools.get(call.name)
		if tool is None:
			names = ", ".join([*self._tools, *([self._answer] if self._answer else [])])
			return _error(call, NOT_A_TOOL.format(name=call.name, names=names))
		try:
			args = _validate(self._arg_schemas[call.name], call.args)
		except ValidationError as exc:
			return _error(call, ERROR.format(error=f"ValidationError: {exc}"))
		if isinstance(tool, TaskTool):
			return await self._task(agent_id, scope, call, tool, args)
		if isinstance(tool, McpTool):
			return await self._service(agent_id, scope, call, tool, args)
		if isinstance(tool, AgentTool):
			return await self._agent_call(agent_id, scope, call, tool, args, saved)
		return await self._inline(call, tool, args)

	async def _inline(self, call: _Call, tool: _Inline, args: dict) -> _Result:
		"""Run an inline tool in an ``execute_tool`` span, as a task's and an
		MCP tool's calls are."""
		t = time.monotonic()
		outcome = "error"
		with _telemetry.tracer.start_as_current_span(
			f"{_telemetry.EXECUTE_TOOL} {tool.name}",
			attributes={
				_telemetry.GEN_AI_OPERATION_NAME: _telemetry.EXECUTE_TOOL,
				_telemetry.GEN_AI_TOOL_NAME: tool.name,
				_telemetry.GEN_AI_TOOL_CALL_ID: call.id,
				_telemetry.TOOL_KIND: "inline",
			},
		) as span:
			try:
				kwargs = {**args, "_call_id": call.id} if tool.with_call_id else args
				if tool.is_async:
					out = tool.fn(**kwargs)
				else:
					# A sync tool runs in a thread, with the agent's context, as
					# LangChain's ToolNode runs one: on the event loop it would
					# hold every agent of the process while it runs.
					run = partial(contextvars.copy_context().run, tool.fn, **kwargs)
					out = await asyncio.get_running_loop().run_in_executor(
						self._pool(), run
					)
				if inspect.isawaitable(out):
					out = await out
				outcome = "ok"
			except Interrupt as stop:
				outcome = "interrupted"
				stop.__traceback__ = None  # keeps no frame of the tool's run
				return _Result(interrupt=stop)
			except asyncio.CancelledError:
				outcome = "cancelled"
				raise
			except ValidationError as exc:
				_failed(span, exc)
				return _error(call, ERROR.format(error=f"ValidationError: {exc}"))
			except Exception as exc:  # the model reads what went wrong
				_failed(span, exc)
				return _error(call, ERROR.format(error=repr(exc)))
			finally:
				span.set_attribute(_telemetry.TOOL_OUTCOME, outcome)
				_telemetry.TOOL_DURATION.record(
					time.monotonic() - t,
					{
						_telemetry.GEN_AI_TOOL_NAME: tool.name,
						_telemetry.TOOL_KIND: "inline",
						_telemetry.TOOL_OUTCOME: outcome,
					},
				)
		return _ok(call, out)

	async def _task(
		self, agent_id: str, scope: str, call: _Call, tool: TaskTool, args: dict
	) -> _Result:
		try:
			# Asked before the task is submitted, so a suspend that raises
			# submits nothing.
			suspends = tool.suspends(agent_id, args)
			job = self.runtime.submit(tool, agent_id, call.id, args, scope=scope)
		except ToolSetupError:
			raise  # set up wrong, such as without a session: the agent fails
		except Exception as exc:  # a prepare or suspend that raises: the model reads it
			return _error(call, ERROR.format(error=repr(exc)))
		if not job.done():
			if suspends:
				return _Result(
					wait=(call.id, self.runtime.key(agent_id, call.id, scope))
				)
			with _agents.activity(AgentState.TOOL_WAIT):
				# Withdraws a task not admitted yet if the agent is stopped.
				await _agents.wait((job,))
		if job.cancelled():
			return _error(call, f"{tool.name} failed: its task was cancelled")
		error = job.exception()
		if isinstance(error, ToolSetupError):  # placed wrong: the agent fails
			raise ToolSetupError(str(error)) from error
		if error is not None:
			return _error(
				call, f"{tool.name} failed: {type(error).__name__}: {error}"[:500]
			)
		try:
			value = job.result()
			if tool.output is not None:
				value = tool.output(value)
		except Exception as exc:
			return _error(call, ERROR.format(error=repr(exc)))
		return _ok(call, value)

	async def _service(
		self, agent_id: str, scope: str, call: _Call, tool: McpTool, args: dict
	) -> _Result:
		with _agents.activity(AgentState.TOOL_CALL):
			try:
				value = await self.runtime.call_service(
					tool, agent_id, call.id, args, scope=scope
				)
			except ToolSetupError:
				raise  # set up wrong: no service client, or one not started
			except Exception as exc:  # the model reads the failure
				return _error(
					call, f"{tool.name} failed: {type(exc).__name__}: {exc}"[:500]
				)
		return _ok(call, value)

	async def _agent_call(
		self,
		agent_id: str,
		scope: str,
		call: _Call,
		tool: AgentTool,
		args: dict,
		saved: Mapping[str, dict],
	) -> _Result:
		"""A call to another agent. Suspending, the agent waits until the call is
		sent, then suspends with the callee's task id and the seconds the call
		has left, which its saved state keeps; resumed, it reads the reply, or
		the runtime fetches it by that task id. Held, it waits for the reply in
		memory."""
		key = self.runtime.key(agent_id, call.id, scope)
		kept = saved.get(key) or {}
		try:
			suspends = tool.suspends(agent_id, args)
			job = self.runtime.call_agent(
				tool,
				agent_id,
				call.id,
				args,
				scope=scope,
				task_id=kept.get("task_id"),
				deadline_s=kept.get("deadline_s"),
			)
		except ToolSetupError:
			raise  # no transport: the agent fails
		except Exception as exc:  # a suspend that raises: the model reads it
			return _error(call, ERROR.format(error=repr(exc)))
		if not job.done():
			with _agents.activity(AgentState.TOOL_WAIT):
				if suspends:
					sent = self.runtime.sent(key)
					await _agents.wait((job,), until=sent)
					if not job.done():
						out = {
							"task_id": sent.result(),
							"deadline_s": self.runtime.left(key),
						}
						return _Result(wait=(call.id, key), call=out)
				else:
					# Withdraws a call not admitted yet if the agent is stopped.
					await _agents.wait((job,))
		if job.cancelled():
			return _error(call, f"{tool.name} failed: its call was cancelled")
		error = job.exception()
		if isinstance(error, ToolSetupError):  # the transport set up wrong
			raise ToolSetupError(str(error)) from error
		if error is not None:  # pragma: no cover - a call ends with a reply
			return _error(call, f"{tool.name} failed: {type(error).__name__}: {error}")
		try:
			ok, value = tool.reads(job.result(), args)
		except Exception as exc:
			return _error(call, ERROR.format(error=repr(exc)))
		return _ok(call, value) if ok else _error(call, value)

	def _answer_call(self, call: _Call, alone: bool) -> _Result:
		if not alone:
			return _error(
				call,
				ERROR.format(
					error=f"{self._answer} gives the final answer: call it on its "
					"own, once the other tools' results are in"
				),
			)
		try:
			answer = self.response_format.model_validate(call.args)
		except ValidationError as exc:
			return _error(call, ERROR.format(error=f"ValidationError: {exc}"))
		return _Result(_result(call, ANSWERED), answer=answer)

	# --- state -----------------------------------------------------------------------

	async def _save(
		self,
		agent_id: str,
		messages: list[dict],
		calls: int,
		token: str,
		sent: Mapping[str, dict] | None = None,
		read: list[str] | None = None,
	) -> None:
		await self._settled(agent_id)
		_READ.set(None)  # a state ``saved`` read is older than this one
		state = {
			"messages": messages,
			"model_calls": calls,
			"token": token,
			"runner": self._token,
		}
		if read:
			# The keys of the inbox's messages the history holds: a resume that
			# is given one again leaves it out.
			state["read"] = list(read)
		if sent:
			# The calls to other agents, by key: the callee's task id and the
			# seconds left. A resume that finds no reply in the runtime fetches
			# it by its task id, rather than send again.
			state["agent_tasks"] = dict(sent)
		key = self.key(agent_id)
		try:
			if not self._store_waits("put"):
				self.store.put(key, state)
			else:
				put = self._store_call("put", key, state)
				try:
					await asyncio.shield(put)
				except asyncio.CancelledError:
					# Ended while its state went in: the state goes once it is in,
					# and a new run of this id waits until it has (``_settled``).
					# One that leaves the process keeps it, to resume elsewhere.
					then = self._put_kept if _agents.leaving() else self._put_after_end
					self._track(agent_id, put, then)
					raise
		except Exception as exc:
			if not _agents.durable():
				raise
			# In a campaign, the state saved before stands: the agent leaves,
			# to resume from it, rather than fail for the store's error.
			raise StateNotSaved(
				f"could not save agent {agent_id}'s state ({type(exc).__name__}: {exc})"
			) from exc
		self.store_puts += 1
		self.suspensions += 1
		self._saved.add(agent_id)
		# An agent the host cancels or fails while it waits never comes back
		# here: its state goes when the host ends it.
		_agents.at_agent_end(agent_id, partial(self._abandoned, agent_id))

	async def _recall(
		self, agent_id: str, messages: list[dict], calls: int, token: str
	) -> None:
		"""Have the runtime read back what its campaign kept of the agent's
		pending task calls (``ToolRuntime.recall``): a task that ended in the
		process that saved the agent is then found, not run again."""
		if self.runtime is None or getattr(self.runtime, "campaign", None) is None:
			return
		scope = f"{token}-{calls}"
		recalls = []
		for call in _pending(messages)[2]:
			tool = self._tools.get(call.name)
			if not isinstance(tool, TaskTool) or call.args is None:
				continue
			try:
				args = _validate(self._arg_schemas[call.name], call.args)
			except ValidationError:
				continue  # the call fails again, without a task
			recalls.append(
				self.runtime.recall(tool, agent_id, call.id, args, scope=scope)
			)
		await asyncio.gather(*recalls)

	async def _keep(self, turn: Turn, step: Step) -> None:
		"""Put a conversation's state as its turn ended: its messages, and, for
		a turn interrupted, the calls that asked, which the next message
		answers. A put left on its way by a cancel lands: a later turn, and
		``forget``, wait for it."""
		if isinstance(step, Interrupted):
			stops = step.interrupts
			state = {
				"messages": stops[0].messages,
				"asking": [stop.tool_call.get("id") for stop in stops],
			}
			read = stops[0].read
		else:
			state = {"messages": step.output.messages}
			read = step.output.read
		if read:
			state["read"] = list(read)
		key = self.conversation_key(turn.agent_id, turn.conversation)
		if not self._store_waits("put"):
			self.store.put(key, state)
		else:
			put = self._store_call("put", key, state)
			try:
				await asyncio.shield(put)
			except asyncio.CancelledError:
				self._track(_conversation(key), put, _taken)
				raise
		self.store_puts += 1

	def _abandoned(self, agent_id: str) -> None:
		if agent_id in self._saved:
			self._end(agent_id)

	def _end(self, agent_id: str) -> None:
		"""The agent makes no more calls: delete its state, and tell the fleet. For
		an agent that was cancelled, or that its host ended while it was suspended.

		The delete is a sync call on the event loop, as in 0.7.0, so that the
		state is gone when the host returns, whatever ends the process next: a
		sync caller cannot wait for a call on a thread. The loop waits for one call
		of the store at most: ``RadexStore`` makes a sync call on a loop's thread
		once, and a store of your own bounds its own. A delete off the loop, in the
		background, would hold neither the loop nor the host, but it would leave
		the state in the store when the host returned, and a process that ended
		next would lose the delete.
		A put that is still on its way is not this state: ``_save`` follows it with
		a delete of its own, in the background. In a campaign the state goes once
		its host has recorded the end, as in ``_finish``."""
		try:
			if agent_id in self._saved:
				self._saved.discard(agent_id)
				if _agents.leaving():
					# Not ended: its host stopped it to resume in another process,
					# which reads this state back.
					return
				if _agents.durable() and _agents.at_agent_end(
					agent_id, partial(self._delete, agent_id)
				):
					return  # once its host has recorded the end
				try:
					self.store.delete(self.key(agent_id))
					self.store_deletes += 1
				except Exception as exc:
					self._delete_failed(agent_id, exc)
		finally:
			self._tell_fleet(agent_id)

	async def _finish(self, agent_id: str) -> None:
		"""The agent ended by itself, finished or failed: delete its state off the
		event loop, then tell the fleet. If this task is cancelled meanwhile, the
		delete goes on all the same, and the fleet is told once. An agent that
		leaves its host meanwhile has ended all the same: its end stands, and
		the cancel is not raised, so that its host records the end rather than
		a leave that its deleted state could not resume from. In a campaign the
		state goes once its host has recorded the end (``_agents.durable``)."""
		try:
			if agent_id in self._saved:
				self._saved.discard(agent_id)
				if _agents.durable() and _agents.at_agent_end(
					agent_id, partial(self._delete, agent_id)
				):
					return
				call = self._delete(agent_id)
				if call is not None:
					# ``wait`` neither cancels the call with this task, nor raises its
					# error: ``_deleted`` takes it.
					try:
						await asyncio.wait({call})
					except asyncio.CancelledError:
						if not _agents.leaving():
							raise
		finally:
			self._tell_fleet(agent_id)

	def _tell_fleet(self, agent_id: str) -> None:
		if self._fleet is not None:
			self._fleet.agent_done(agent_id)

	def _delete(self, agent_id: str) -> asyncio.Future | None:
		"""Begin deleting the key of the agent's state, now, off the event loop
		unless the store's calls are made on it. ``_deleted`` counts it when it
		ends, whoever waits. A store whose call raises at once, before it returns
		anything to wait for, has failed to delete: counted, and nothing else is
		skipped."""
		key = self.key(agent_id)
		try:
			if not self._store_waits("delete"):
				self.store.delete(key)
				self.store_deletes += 1
				return None
			call = self._store_call("delete", key)
		except Exception as exc:
			self._delete_failed(agent_id, exc)
			return None
		self._track(agent_id, call, self._deleted)
		return call

	def _track(
		self,
		agent_id: str,
		call: asyncio.Future,
		then: Callable[[str, asyncio.Future, bool], None],
	) -> None:
		"""Note a put or delete of the agent's state that may outlive its caller,
		and call ``then(agent_id, call, left)`` when it ends: ``left`` says that it
		was counted in ``deletes_left``, when the runner closed or its loop ended."""
		self._in_flight.setdefault(agent_id, set()).add(call)
		call.add_done_callback(partial(self._ended, agent_id, then))

	def _ended(
		self,
		agent_id: str,
		then: Callable[[str, asyncio.Future, bool], None],
		call: asyncio.Future,
	) -> None:
		calls = self._in_flight.get(agent_id)
		tracked = calls is not None and call in calls
		if tracked:
			calls.discard(call)
			if not calls:
				del self._in_flight[agent_id]
		then(agent_id, call, not tracked)

	async def _settled(self, agent_id: str) -> None:
		"""Wait until what an earlier run of this id left on its way to the store
		has ended. The host frees an agent's id when its task ends, with a put
		that was cancelled, or a delete, still on a store thread: a new run of the
		id that saved its state meanwhile would find it replaced by the old put, or
		deleted by the old delete. Only a run of the same id waits, and only for
		its own predecessor's calls. A put that was cancelled is followed by its
		delete, which joins the calls before this looks again. Calls of a loop that
		has ended, as ``asyncio.run`` ends one, will never report back: they are
		left, not waited for."""
		if agent_id not in self._in_flight:
			return
		loop = asyncio.get_running_loop()
		while True:
			self._leave_behind(keep=loop, agent_id=agent_id)
			calls = self._in_flight.get(agent_id)
			if not calls:
				return
			await asyncio.wait(set(calls))

	def _deleted(self, agent_id: str, call: asyncio.Future, left: bool) -> None:
		if call.cancelled():
			# Its loop ended first, as ``asyncio.run`` ends when its main task
			# returns: whether the state went is not known. Left, not failed.
			if not left:
				self._left(1)
		elif (error := call.exception()) is None:
			self.store_deletes += 1
		elif isinstance(error, Exception):
			self._delete_failed(agent_id, error)

	def _put_after_end(self, agent_id: str, put: asyncio.Future, left: bool) -> None:
		"""A put its agent left running when it was cancelled has ended: delete the
		state it put. A put that failed put none, as for an agent that is still
		running: it is not deleted, and nobody awaits it, so its error is taken
		here. A put that was cancelled, with its loop, is left."""
		if put.cancelled():
			if not left:
				self._left(1)
		elif put.exception() is None:
			self._delete(agent_id)

	def _put_kept(self, agent_id: str, put: asyncio.Future, left: bool) -> None:
		"""A put its agent left running when it left the process has ended: the
		state stays, for the process the agent resumes in."""
		if put.cancelled():
			return  # with its loop: whether it went in is not known
		error = put.exception()
		if error is not None:
			log.warning(
				"could not save agent %s's state as it left the process (%s: %s): "
				"it resumes from the state saved before, if any",
				agent_id,
				type(error).__name__,
				error,
			)

	def _delete_failed(self, agent_id: str, exc: BaseException) -> None:
		# The agent's own outcome stands; only its state stays behind.
		self.delete_failures += 1
		log.log(
			logging.WARNING if self.delete_failures == 1 else logging.DEBUG,
			"could not delete agent %s's state (%s: %s); it stays in the store",
			agent_id,
			type(exc).__name__,
			exc,
		)


NOT_ANSWERED = (
	"not answered: the caller sent a new request in this conversation instead"
)


def _conversation(key: str) -> Any:
	"""A conversation's key, as the runner tracks the puts its turns leave on
	their way, beside agents' ids: never equal to one."""
	return ("conversation", key)


def _taken(_key: str, call: asyncio.Future, _left: bool) -> None:
	"""A conversation's put that its turn left on its way has ended: take its
	error, which nobody awaits."""
	if not call.cancelled():
		call.exception()


def _text(value: object) -> str:
	"""A message's content as text: a string as it is, anything else as JSON."""
	if isinstance(value, str):
		return value
	return json.dumps(value, default=str, ensure_ascii=False)


# --- messages ------------------------------------------------------------------------

_ROLES = {"human": "user", "ai": "assistant"}


def _messages(value: object) -> list[dict]:
	"""An agent's input as a new list of OpenAI-format messages."""
	if isinstance(value, dict) and "messages" in value:
		value = value["messages"]
	if (
		isinstance(value, (str, dict))
		or _role_and_content(value)
		or not isinstance(value, Iterable)
		or _is_langchain(value, "langchain_core.messages", "BaseMessage")
	):
		value = [value]
	out: list[dict] = []
	for m in value:
		if isinstance(m, str):
			out.append({"role": "user", "content": m})
		elif isinstance(m, dict) and "role" in m:
			out.append(m)
		elif isinstance(m, tuple) and len(m) == 2:
			out.append({"role": _ROLES.get(m[0], m[0]), "content": m[1]})
		elif _is_langchain(m, "langchain_core.messages", "BaseMessage"):
			from flowgentic.langchain import to_openai_messages

			out.extend(to_openai_messages([m]))
		else:
			raise TypeError(f"not a message: {m!r}")
	return out


def _read_of(value: object) -> list[str]:
	"""The keys of the inbox's messages an input history holds: its
	``read``, for an input ``{"messages": [...], "read": [...]}``."""
	if isinstance(value, dict) and "messages" in value:
		read = value.get("read")
		if isinstance(read, (list, tuple)):
			return [k for k in read if isinstance(k, str)]
	return []


def _answer_skipped(messages: list[dict]) -> list[dict]:
	"""An input history with a result for each tool call that a later message
	moved past without one, saying the call was not run: a server requires a
	result for every call, and a history cut there is still a conversation
	the agent can go on with. Calls followed by nothing but tool results stay
	pending: the loop runs them first, as when an agent resumes."""
	if not any(m.get("tool_calls") for m in messages if isinstance(m, dict)):
		return messages
	out: list[dict] = []
	i, n = 0, len(messages)
	while i < n:
		m = messages[i]
		out.append(m)
		i += 1
		calls = m.get("tool_calls") if m.get("role") == "assistant" else None
		if not calls:
			continue
		j = i
		while j < n and messages[j].get("role") == "tool":
			out.append(messages[j])
			j += 1
		if j < n:  # the conversation went on
			answered = {x.get("tool_call_id") for x in messages[i:j]}
			out.extend(
				{"role": "tool", "tool_call_id": c.get("id"), "content": NOT_RUN}
				for c in calls
				if c.get("id") not in answered
			)
		i = j
	return out


def _role_and_content(value: object) -> bool:
	"""Whether ``value`` is one message as a ``(role, content)`` tuple, as
	LangGraph reads one."""
	return isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], str)


def _failed(span: Any, exc: BaseException) -> None:  # noqa: ANN401  # a span
	"""Mark an inline tool's span failed, as a task's is: its error's type,
	status ERROR and the exception."""
	span.set_attribute(_telemetry.ERROR_TYPE, type(exc).__qualname__)
	span.record_exception(exc)
	span.set_status(Status(StatusCode.ERROR, f"{type(exc).__name__}: {exc}"[:200]))


def _calls_of(reply: Reply, message: dict) -> list[_Call]:
	"""A reply's tool calls, those whose arguments did not parse included."""
	raw = {c["id"]: c for c in message.get("tool_calls") or ()}
	calls = [_Call(c.id, c.name, c.args, None, raw[c.id]) for c in reply.tool_calls]
	calls.extend(
		_Call(c.id, c.name, None, f"{c.error}: {c.arguments}", raw[c.id])
		for c in reply.invalid_tool_calls
	)
	return calls


def _pending(messages: list[dict]) -> tuple[int, list[_Call], list[_Call]]:
	"""The last reply's index, its calls, and those with no result yet, read
	from the messages, as when an agent resumes."""
	for i in range(len(messages) - 1, -1, -1):
		m = messages[i]
		if m.get("role") != "assistant":
			continue
		made = []
		for c in m.get("tool_calls") or ():
			function = c.get("function") or {}
			try:
				args = json.loads(function.get("arguments") or "{}")
			except ValueError as exc:
				args, error = None, f"not valid JSON: {exc}"
			else:
				error = None
				if not isinstance(args, dict):
					args, error = None, "not a JSON object"
			made.append(_Call(c["id"], function.get("name") or "", args, error, c))
		if not made:
			return i, [], []
		after = messages[i + 1 :]
		if any(x.get("role") != "tool" for x in after):
			# The conversation moved past these calls, as when a user's message
			# follows them in an input history: none is pending.
			return i, made, []
		answered = {x.get("tool_call_id") for x in after}
		return i, made, [c for c in made if c.id not in answered]
	return -1, [], []


def _order(messages: list[dict], i: int, made: list[_Call]) -> None:
	"""Put the results after reply ``i`` in the order of its calls: a resumed
	call's result arrives after the others'."""
	order = {c.id: n for n, c in enumerate(made)}
	last = len(order)
	messages[i + 1 :] = sorted(
		messages[i + 1 :], key=lambda m: order.get(m.get("tool_call_id"), last)
	)


def _result(call: _Call, content: str) -> dict:
	return {"role": "tool", "tool_call_id": call.id, "content": content}


def _error(call: _Call, content: str) -> _Result:
	return _Result(_result(call, content), error=True)


def _ok(call: _Call, value: object) -> _Result:
	text = (
		value
		if isinstance(value, str)
		else json.dumps(value, default=str, ensure_ascii=False)
	)
	text = _sendable(text)  # a lone surrogate, as its escape
	return _Result(_result(call, text))


# --- tools ---------------------------------------------------------------------------


def _is_langchain(obj: object, module: str, name: str) -> bool:
	"""Whether ``obj`` is an instance of LangChain's ``module.name``, without
	importing LangChain: if it is not loaded, nothing is one."""
	loaded = sys.modules.get(module)
	cls = getattr(loaded, name, None)
	return cls is not None and isinstance(obj, cls)


def _inline(tool: object) -> _Inline:
	"""An inline tool: a LangChain tool, through the adapter, or a callable,
	whose ``name``, ``description`` and ``args_schema`` attributes are used if
	it has them, and otherwise its name, docstring and signature."""
	if _is_langchain(tool, "langchain_core.tools", "BaseTool"):
		from flowgentic.langchain import inline_tool

		tool = inline_tool(tool)
	if not callable(tool):
		raise TypeError(f"not a tool: {tool!r}")
	name = getattr(tool, "name", None) or getattr(tool, "__name__", None)
	if not isinstance(name, str):
		raise TypeError(f"not a tool: {tool!r}: give it a name")
	description = getattr(tool, "description", None)
	if not isinstance(description, str):
		description = inspect.getdoc(tool) or name
	schema = getattr(tool, "args_schema", None)
	if schema is None:
		schema = _signature_schema(name, tool)
	with_call_id = getattr(tool, "takes_call_id", False) is True
	is_async = inspect.iscoroutinefunction(tool) or inspect.iscoroutinefunction(
		getattr(tool, "__call__", None)
	)
	return _Inline(name, description, schema, tool, with_call_id, is_async)


def _signature_schema(name: str, fn: Callable[..., Any]) -> type[BaseModel]:
	"""A pydantic model of ``fn``'s parameters, from its signature and type
	hints; ``*args`` and ``**kwargs`` are left out."""
	target = fn if inspect.isfunction(fn) or inspect.ismethod(fn) else fn.__call__
	try:
		hints = typing.get_type_hints(target)
	except Exception:  # unresolvable annotations: no types
		hints = {}
	fields: dict[str, Any] = {}
	for p in inspect.signature(fn).parameters.values():
		if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
			continue
		annotation = hints.get(p.name, Any)
		fields[p.name] = (annotation, ... if p.default is p.empty else p.default)
	return create_model(name, **fields)


def _tool_schema(name: str, description: str, schema: object) -> dict:
	"""A tool as the model sees it: OpenAI's function tool, its parameters
	from a pydantic model (titles dropped, as LangChain drops them) or a JSON
	schema as it is."""
	if isinstance(schema, type) and issubclass(schema, BaseModel):
		parameters = schema.model_json_schema()
		parameters.pop("title", None)
		for prop in (parameters.get("properties") or {}).values():
			if isinstance(prop, dict):
				prop.pop("title", None)
	elif isinstance(schema, dict):
		parameters = schema
	else:
		parameters = {"type": "object", "properties": {}}
	return {
		"type": "function",
		"function": {
			"name": name,
			"description": description,
			"parameters": parameters,
		},
	}


def _validate(schema: object, args: dict) -> dict:
	"""``args`` checked against a pydantic schema, as a LangChain tool checks
	them: the arguments given, by their fields' names (one given under its
	alias included), as the schema made them. A schema that is not a pydantic
	model leaves them as they are."""
	if not (isinstance(schema, type) and issubclass(schema, BaseModel)):
		return dict(args)
	model = schema.model_validate(args)
	given = model.model_fields_set
	return {k: getattr(model, k) for k in type(model).model_fields if k in given}
