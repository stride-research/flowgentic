"""Agents that run in an engine behind RHAPSODY's agent contract (experimental).

``RemoteRunner`` is a runner for ``flowgentic.host.AgentHost`` whose agents run
in an engine behind RHAPSODY's engine-neutral agent contract
(``rhapsody.backends.agents``), such as Dragon's agents
(``dragon.ai.agent.batch``). The engine runs each agent's model calls and tool
calls, and keeps its conversation while it lives. Flowgentic owns the agent:
its id, its conversation, and its place in a campaign.

- **Start and stop.** The runner builds each agent's ``AgentSpec`` with the
  caller's factory, ``spec(agent)``, and starts the agent on the session's
  agent backend before its first turn. Settings only one engine has, such as
  ``DragonAgentOptions`` in ``AgentSpec.options``, pass through as given. The
  runner stops the agent when it ends, however it ends. So the host's
  ``max_live_agents`` caps the live agents, and with them the engine's open
  sessions.
- **Turns.** Each turn is one ``AITask(agent_id=...)``, sent through the
  RHAPSODY ``Session``. The agent's input is the first turn's prompt; then
  ``then(agent_id, record)`` gives the next prompt, or None to end the agent.
  One turn of an agent is in flight at a time.
- **Keys and uids.** A turn's key, ``<token>/<n>``, is the same for every send
  of the turn, in every process that resumes the agent: n counts the agent's
  turns from 0, and the token is taken when the agent starts afresh, the
  campaign's (``Campaign.take_token``) in a campaign. A send's uid is
  ``flowgentic.turn/<key>``, with ``_r<k>`` for the k-th send again of the
  turn through the same ``Session``: after a restart, or when the agent runs
  again in this process. A ``Session`` attaches a task with a uid it holds to
  that task, and gives it that task's outcome, and a send again must run.
- **The store.** After each turn that ends DONE, unless it suspended, the
  agent's state goes to the store, with one put: its token, its turns, each
  with its input and the messages the engine added
  (``TurnResult.new_messages``), and its restarts.
  A campaign's store (``Campaign.store``) keeps it across processes. The state
  is deleted when the agent finishes or is cancelled, kept when it leaves its
  process, and, in a campaign, kept when it fails, unless ``keep_failed`` is
  False. In a campaign, a put that fails makes the agent leave, from the last
  state saved. The store's calls run off the event loop, as ``LoopRunner``'s do.
- **Usage.** Each turn's ``task["usage"]`` (RHAPSODY's ``USAGE_KEYS``) goes in
  its record, and in ``stats()``'s sums. Its ``model_calls`` are added to the
  host's count of the agent's model requests, after the turn. A campaign's
  bound on them (``max_model_calls``) is checked before each turn, so one
  turn can go past it.
- **Restarts.** A turn that failed as its session ended
  (``TurnResult.session_ended``, or an agent the backend reports DEAD) makes
  the runner start the agent again from its conversation,
  ``AgentSpec.initial_messages``, and send the turn again, up to
  ``max_restarts`` times in a run. A turn that ended DONE and ended its
  session is kept, and the agent starts again before its next turn, if
  ``then`` gives one. An engine that cannot start
  from a history refuses it (the contract's D5), as Dragon's does until its
  ``AgentSpec`` takes one: the agent then fails with ``SessionEnded``. In a
  campaign, an agent whose state the runner holds resumes in a later process
  from its conversation in the same way.
- **Cancel and leave.** A run can be cancelled at any await. An engine may not
  cancel a running turn (D6), so the runner does not wait for it: it stops
  the agent in the background, and ``aclose`` waits for those stops. A new
  start of the same id waits for its earlier stop.

The conversation the runner keeps, and starts an agent again from, is
``AgentSpec.initial_messages``, then each turn's input as a user message and
its ``new_messages``, which is the form ``initial_messages`` takes. An
engine's ``new_messages`` that start with the turn's prompt have it dropped.

Flowgentic's own tools reach the agents through a ``ToolBridge``: it serves a
``ToolRuntime``'s task tools, MCP tools and inline tools over MCP, one URL per
agent, which the agent's spec names (``bridge.server(agent.id)``), and runs
each call as the agent, keyed by the agent's turn in flight. It needs the
``mcp`` extra.

A turn may end answered, failed, or suspended on tool calls for the owner to
run (the contract's D3). This runner does not run such calls yet, so a turn
that suspends fails its agent. RHAPSODY's Dragon backend never suspends a
turn: Dragon runs an agent's tools inside the turn.

RHAPSODY's agent contract is in no release yet, and this module follows it:
install it with ``pip install "flowgentic[rhapsody]" -r
requirements-rhapsody-agents.txt``. Importing this module imports nothing from
RHAPSODY: the caller builds the ``AgentSpec`` objects, and making a runner
checks that RHAPSODY's agent contract imports, and says how to install it if
not.
"""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import inspect
import itertools
import logging
import time
import uuid
import weakref
from collections.abc import Awaitable, Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import Any

from opentelemetry.trace import Status, StatusCode

from flowgentic import _agents, _rhapsody, _telemetry
from flowgentic.host import Agent, Finished, StateNotSaved, Step
from flowgentic.loop import _set_state
from flowgentic.remote import _bridge
from flowgentic.remote._bridge import ToolBridge, _InFlight
from flowgentic.store import KeyValueStore, MemoryStore

__all__ = [
	"AgentNotStarted",
	"RemoteOutput",
	"RemoteRunner",
	"SessionEnded",
	"ToolBridge",
	"TurnEvent",
	"TurnFailed",
	"TurnLimitExceeded",
	"TurnRecord",
]

log = logging.getLogger(__name__)

# The version of the state the runner puts in the store.
_VERSION = 1

# The usage keys whose values the runner sums, of RHAPSODY's USAGE_KEYS.
_SUMMED = ("prompt_tokens", "output_tokens", "cached_prompt_tokens", "model_calls")

Then = Callable[[str, "TurnRecord"], "str | None | Awaitable[str | None]"]
OnTurn = Callable[["TurnEvent"], None]
Rebuild = Callable[[list[dict]], Sequence[dict] | Awaitable[Sequence[dict]]]
SpecFactory = Callable[[Agent], Any]

# The sends of each turn key through a session, by session, until the turn is
# saved: a send again takes a uid the session does not hold.
_SENDS: weakref.WeakKeyDictionary[Any, dict[str, int]] = weakref.WeakKeyDictionary()

# The state ``saved`` read, for the ``resume`` that follows it in the same task.
_READ: contextvars.ContextVar[tuple | None] = contextvars.ContextVar(
	"flowgentic_remote_read", default=None
)


# --- what a run gives -----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TurnRecord:
	"""One turn of an agent that ended DONE, as the runner keeps it.

	``n``: the agent's turn, from 0, over every start and process. ``key``:
	the turn's key, the same for every send of it. ``uid``: the uid of the
	send that ended DONE. ``input``: the turn's prompt. ``answer``: the
	agent's answer. ``new_messages``: what the turn added to the conversation
	after its prompt. ``usage``: the turn's ``task["usage"]``, as RHAPSODY's
	``USAGE_KEYS``, or None. ``elapsed``: the seconds the engine took.
	``engine_turn``: the engine's count of turns since this start of the
	agent (``TurnResult.turn``), which keys nothing.
	"""

	n: int
	key: str
	uid: str
	input: str
	answer: str | None
	new_messages: tuple[dict, ...] = ()
	usage: dict | None = None
	elapsed: float = 0.0
	engine_turn: int = 0

	def messages(self) -> list[dict]:
		"""The turn's part of the conversation: its prompt as a user message,
		then its ``new_messages``."""
		return [{"role": "user", "content": self.input}, *self.new_messages]

	def __setstate__(self, state: Sequence[Any]) -> None:
		_set_state(self, state)


@dataclass(frozen=True, slots=True)
class RemoteOutput:
	"""A finished agent's output: the last turn's answer, and every turn."""

	answer: str | None
	turns: tuple[TurnRecord, ...] = ()

	@property
	def messages(self) -> list[dict]:
		"""The conversation of its turns, as ``AgentSpec.initial_messages``
		takes one, without the spec's own starting messages."""
		return [message for turn in self.turns for message in turn.messages()]

	def __setstate__(self, state: Sequence[Any]) -> None:
		_set_state(self, state)


@dataclass(frozen=True, slots=True)
class TurnEvent:
	"""One send of a turn, as it ended: what ``on_turn`` receives, once per send.

	``state`` is ``"DONE"`` or ``"FAILED"``. ``result`` is the engine's live
	``TurnResult``, None for a turn the engine did not run (refused, or
	failed before or outside the engine). ``record`` is the turn's
	``TurnRecord``, for a DONE turn. ``usage`` is ``task["usage"]``.
	``exception`` is the task's exception, for a FAILED turn. A turn that
	suspended on tool calls (D3) is FAILED here, with its ``TurnResult`` in
	``result`` and ``exception`` None. ``elapsed_s`` are the seconds from the
	send to its end, as the runner saw them.
	``session_ended``: the agent's session ended with the send, whether it
	ended DONE or FAILED. ``resend``: 0 for the turn's first send through the
	session, k for its k-th send again.
	"""

	agent_id: str
	n: int
	key: str
	uid: str
	state: str
	result: Any = None
	record: TurnRecord | None = None
	usage: Mapping[str, Any] | None = None
	exception: BaseException | None = None
	elapsed_s: float = 0.0
	session_ended: bool = False
	resend: int = 0


# --- errors -----------------------------------------------------------------------


class AgentNotStarted(RuntimeError):  # noqa: N818  # what happened, as StateNotSaved
	"""An agent did not start: its spec factory raised, its spec names another
	agent, or the agent backend reported it not started. ``cause`` is the
	exception, such as the backend's ``NotImplementedError`` for a field it
	cannot honour."""

	def __init__(
		self,
		message: str,
		*,
		agent_id: str | None = None,
		cause: BaseException | None = None,
	) -> None:
		super().__init__(message)
		self.agent_id = agent_id
		self.cause = cause

	def __reduce__(self) -> tuple:
		# The cause may hold the engine's objects: a pickled error keeps its text.
		state = {
			**self.__dict__,
			"cause": None if self.cause is None else repr(self.cause),
		}
		return (type(self), self.args, state)


class TurnFailed(RuntimeError):  # noqa: N818  # what happened
	"""A turn ended FAILED: in the engine, with the agent's session going on,
	or before or outside it. ``record`` is None; ``result`` is the engine's
	``TurnResult``, if it ran the turn; ``cause`` is ``task["exception"]``."""

	def __init__(
		self,
		message: str,
		*,
		agent_id: str | None = None,
		key: str | None = None,
		uid: str | None = None,
		result: Any = None,  # noqa: ANN401  # the engine's TurnResult
		cause: BaseException | None = None,
	) -> None:
		super().__init__(message)
		self.agent_id = agent_id
		self.key = key
		self.uid = uid
		self.result = result
		self.cause = cause
		self.record: TurnRecord | None = None

	def __reduce__(self) -> tuple:
		# The engine's TurnResult is RHAPSODY's, and the cause may hold the
		# engine's objects: a pickled error keeps their text only.
		state = {
			**self.__dict__,
			"result": None,
			"cause": None if self.cause is None else repr(self.cause),
		}
		return (type(self), self.args, state)


class SessionEnded(TurnFailed):
	"""The agent's session ended in a turn, and the runner could not start it
	again: no restarts were left, or the engine refused its conversation
	(the contract's D5), as Dragon's does until its ``AgentSpec`` takes one.
	``cause`` says why."""


class TurnLimitExceeded(RuntimeError):  # noqa: N818  # as ModelCallLimitExceeded
	"""``then`` asked for more turns than the runner's ``max_turns``."""


# --- the runner -------------------------------------------------------------------


@dataclass(slots=True)
class _Run:
	"""One run of an agent in this process."""

	agent: Agent
	token: str
	turns: list[TurnRecord]
	restarts: int = 0  # over every process, as the state keeps them
	restarted: int = 0  # in this run
	stored: bool = False  # the store may hold its state
	ended: bool = False  # its last turn, DONE, ended its session
	in_flight: str | None = None  # the key of its turn not saved yet

	def state(self) -> dict:
		return {
			"version": _VERSION,
			"token": self.token,
			"turns": [_record_dict(turn) for turn in self.turns],
			"restarts": self.restarts,
		}


class RemoteRunner:
	"""Runs agents in an engine behind RHAPSODY's agent contract; see the
	module's docstring.

	``session``: a RHAPSODY ``Session`` that holds the agent backend named
	``backend``. ``spec(agent)``: the agent's ``AgentSpec``, whose
	``agent_id`` is ``agent.id``; called at each start of the agent, so a
	restart calls it again. ``store``: where each agent's state goes, a
	``MemoryStore`` by default, under ``key_prefix`` and its id: runners that
	share a store need prefixes of their own. ``then(agent_id, record)``, a
	function or a coroutine function: the next turn's prompt after the turn
	``record``, or None to end the agent; None by default, one turn per
	agent. ``on_turn(event)``: called once per send, as it ends, before
	``then``. ``max_turns``: the most turns of an agent, over every process.
	``max_restarts``: the most restarts of an agent in a run. ``rebuild``: a
	function, or a coroutine function, of the conversation an agent starts
	again from, called once per restart: what it returns is what the agent
	starts from. ``stop_timeout``: the seconds an ended agent's running turn
	may take, passed to ``stop_agents``; None is the backend's default.
	``keep_failed``: keep a failed agent's state, in a campaign.
	``store_threads``: as ``LoopRunner``'s.
	"""

	def __init__(
		self,
		session: Any,  # noqa: ANN401  # a RHAPSODY Session
		spec: SpecFactory,
		*,
		backend: str = "agents",
		store: KeyValueStore | None = None,
		key_prefix: str = "remote/",
		then: Then | None = None,
		on_turn: OnTurn | None = None,
		max_turns: int = 20,
		max_restarts: int = 3,
		rebuild: Rebuild | None = None,
		stop_timeout: float | None = 30.0,
		keep_failed: bool = True,
		store_threads: int = 8,
	) -> None:
		if not callable(spec):
			raise TypeError(
				"spec is a function of the agent that returns its AgentSpec"
			)
		if max_turns < 1:
			raise ValueError("max_turns must be at least 1")
		if max_restarts < 0:
			raise ValueError("max_restarts must be 0 or more")
		if stop_timeout is not None and stop_timeout < 0:
			raise ValueError("stop_timeout must be 0 or more, or None")
		if store_threads < 0:
			raise ValueError("store_threads must be 0 or more")
		_rhapsody.ai_task()  # RHAPSODY's agent contract, or how to install it
		self.session = session
		self.backend = backend
		self._agents = _rhapsody.agent_backend(session, backend)
		self._sends = _sends_of(session)
		self.spec = spec
		self.store = store if store is not None else MemoryStore()
		self.key_prefix = key_prefix
		self.then = then
		self.on_turn = on_turn
		self.max_turns = max_turns
		self.max_restarts = max_restarts
		self.rebuild = rebuild
		self.stop_timeout = stop_timeout
		self.keep_failed = keep_failed
		self._token = uuid.uuid4().hex
		self._runs = itertools.count()
		# Agents this runner started that it has not begun to stop.
		self._live: set[str] = set()
		# Starts, stops and store calls that may outlive the run that began them,
		# by agent id: a new run of the id waits for them (``_settled``), and so
		# does ``aclose``.
		self._pending: dict[str, set[asyncio.Future]] = {}
		# Each agent's send in flight: its turn's key, its uid, the agent's
		# context, and the tool calls of its turn (``ToolBridge``), which live
		# as long as the turn's count of sends.
		self._in_turn: dict[str, _InFlight] = {}
		# The stops on their way, by agent id.
		self._stopping: dict[str, asyncio.Future] = {}
		self._store_threads = store_threads
		self._store_executor: ThreadPoolExecutor | None = None
		self._store_finalizer: weakref.finalize | None = None
		self.agents_started = 0
		self.start_failures = 0
		self.agents_stopped = 0
		self.stop_failures = 0
		self.unstopped: dict[str, str] = {}
		self.turns_sent = 0
		self.turns_done = 0
		self.turns_failed = 0
		self.sessions_ended = 0
		self.restarts = 0
		self.resends = 0
		self.usage = dict.fromkeys(_SUMMED, 0)
		self.usage_partial = 0
		self.store_puts = 0
		self.store_gets = 0
		self.store_deletes = 0
		self.delete_failures = 0

	def key(self, agent_id: str) -> str:
		"""The store key of an agent's state."""
		return f"{self.key_prefix}{agent_id}"

	def turn_in_flight(self, agent_id: str) -> str | None:
		"""The key of the agent's turn in flight, or None."""
		flight = self._in_turn.get(agent_id)
		return None if flight is None else flight.key

	def _send_in_flight(self, agent_id: str) -> _InFlight | None:
		"""The agent's send in flight, for the tool bridge: its turn's key, its
		uid, the agent's context, and its turn's tool calls; or None."""
		return self._in_turn.get(agent_id)

	def _flight(self, agent_id: str, key: str, uid: str) -> _InFlight:
		"""The send in flight of turn ``key``, made in the agent's task: its
		context holds the agent and the send's span."""
		calls = _bridge.turn_calls(agent_id, key)
		return _InFlight(key, uid, _agents.task_context(), calls)

	# --- the Runner protocol ---------------------------------------------------------

	async def start(self, agent: Agent) -> Step:
		"""Start the agent from its input, and run its turns until it ends."""
		_READ.set(None)
		prompt = _first_prompt(agent.input)
		await self._settled(agent.id)
		run = _Run(agent, self._fresh_token(agent.id), [])
		return await self._run(run, prompt)

	async def resume(self, agent: Agent, done: dict[str, Any]) -> Step:
		"""Go on with an agent whose state the store holds, saved by this
		runner or another, in this process or an earlier one: start it from
		its conversation and send the turn that was in flight, which ``then``
		gives again from the last turn. ``done`` is not read: the runner never
		suspends an agent. An agent the store holds no state of starts from
		its input."""
		state = self._take_read(agent.id)
		await self._settled(agent.id)
		if state is None:
			state = await self._stored("get", self.key(agent.id), None)
			self.store_gets += 1
		if state is None:
			return await self.start(agent)
		run = _run_of(agent, state)
		return await self._run(run, None if run.turns else _first_prompt(agent.input))

	async def saved(self, agent_id: str) -> bool:
		"""Whether the store holds the agent's state. It reads the state, and
		the ``resume`` that follows in the same task takes it."""
		_READ.set(None)
		await self._settled(agent_id)
		state = await self._stored("get", self.key(agent_id), None)
		self.store_gets += 1
		if state is None:
			return False
		_READ.set((self, asyncio.current_task(), agent_id, state))
		return True

	async def discard(self, agent_id: str) -> None:
		"""Delete the agent's state, so that it starts from its input."""
		_READ.set(None)
		await self._settled(agent_id)
		await self._stored("delete", self.key(agent_id))
		self.store_deletes += 1

	def _take_read(self, agent_id: str) -> dict | None:
		read = _READ.get()
		if read is None:
			return None
		_READ.set(None)
		runner, task, read_id, state = read
		mine = runner is self and task is asyncio.current_task() and read_id == agent_id
		return state if mine else None

	def _fresh_token(self, agent_id: str) -> str:
		"""The token of a run that starts afresh: the campaign's for the agent
		and this process's epoch, given once per agent and campaign object
		(``Campaign.take_token``), when its host records it in a campaign;
		else the runner's own, with the run's number."""
		campaign = _agents.campaign()
		take = getattr(campaign, "take_token", None)
		token = take(agent_id) if take is not None and _agents.durable() else None
		return token or f"{self._token}-{next(self._runs)}"

	# --- a run --------------------------------------------------------------------

	async def _run(self, run: _Run, prompt: str | None) -> Step:
		"""Run the agent's turns from ``prompt``; None goes on from its last
		turn, with the prompt ``then`` gives after it."""
		agent_id = run.agent.id
		outcome = "failed"
		try:
			if prompt is None:
				prompt = await self._next(agent_id, run.turns[-1])
				if prompt is None:
					# It had ended, but its end was not recorded before its process did.
					outcome = "finished"
					return Finished(_output(run))
			self._check_turns(run)
			await self._start_agent(run)
			while True:
				record = await self._turn(run, prompt)
				prompt = await self._next(agent_id, record)
				if prompt is None:
					break
			outcome = "finished"
			return Finished(_output(run))
		except asyncio.CancelledError:
			outcome = "left" if _agents.leaving() else "cancelled"
			raise
		except StateNotSaved:
			# Its host makes it leave: the state its last put saved stands.
			outcome = "left"
			raise
		finally:
			await self._end(run, outcome)

	async def _end(self, run: _Run, outcome: str) -> None:
		"""Stop the agent and keep or delete its state, as the run ended. A run
		that is cancelled or leaves stops its agent in the background, at once
		(``stop_agents`` with a timeout of 0); one that ended by itself waits
		for the stop, so its slot is held until the engine's session closes."""
		agent_id = run.agent.id
		self._in_turn.pop(agent_id, None)
		if outcome in ("cancelled", "left"):
			self._stop(agent_id, 0.0)
			await self._dispose(run, outcome)
			return
		stop = self._stop(agent_id, self.stop_timeout)
		try:
			if stop is not None:
				await asyncio.wait({stop})  # its outcome is counted in ``_stopped``
		except asyncio.CancelledError:
			if _agents.leaving():
				# Its host records it as left, not ended: its state stands, and
				# the next process finds it ended (``then`` gives None) or goes on.
				outcome = "left"
			raise
		finally:
			await self._dispose(run, outcome)

	async def _dispose(self, run: _Run, outcome: str) -> None:
		"""Keep or delete the agent's state, as its run ended. In a campaign, a
		state to delete goes once the host has recorded the end, so a process
		killed in between finds the state or the end."""
		agent_id = run.agent.id
		keep = outcome == "left" or (
			outcome == "failed" and self.keep_failed and _agents.durable()
		)
		key = run.in_flight  # a turn whose save failed is in flight still
		if keep:
			if key is not None:  # a later run here may send it again
				_bridge.keep_turn_calls(agent_id, key)
			return
		if key is not None:
			# No run sends it again: a new run takes a new token.
			self._sends.pop(key, None)
			_bridge.drop_turn_calls(agent_id, key)
		if not run.stored:
			return
		if _agents.durable() and _agents.at_agent_end(
			agent_id, partial(self._delete_later, agent_id)
		):
			return
		delete = self._delete_later(agent_id)
		if outcome in ("finished", "failed"):
			try:
				await asyncio.wait({delete})
			except asyncio.CancelledError:
				if not _agents.leaving():
					raise

	# --- the agent on its backend ----------------------------------------------------

	async def _start_agent(self, run: _Run) -> None:
		"""Start the agent on the backend: from ``spec(agent)``, and, once it
		has a conversation, from that."""
		agent = run.agent
		await self._settled(agent.id)
		try:
			spec = self.spec(agent)
			if inspect.isawaitable(spec):
				spec = await spec
		except Exception as exc:
			self.start_failures += 1
			raise AgentNotStarted(
				f"agent {agent.id!r} did not start: its spec factory raised "
				f"{type(exc).__name__}: {exc}",
				agent_id=agent.id,
				cause=exc,
			) from exc
		spec_id = getattr(spec, "agent_id", None)
		if spec_id != agent.id:
			self.start_failures += 1
			raise AgentNotStarted(
				f"agent {agent.id!r} did not start: its spec names agent {spec_id!r}",
				agent_id=agent.id,
				cause=ValueError(f"the spec's agent_id is {spec_id!r}"),
			)
		if run.turns:
			try:
				spec = dataclasses.replace(
					spec, initial_messages=await self._history(spec, run)
				)
			except Exception as exc:
				self.start_failures += 1
				raise AgentNotStarted(
					f"agent {agent.id!r} did not start from its conversation: "
					f"{type(exc).__name__}: {exc}",
					agent_id=agent.id,
					cause=exc,
				) from exc
		starting = asyncio.ensure_future(self._agents.start_agents([spec]))
		self._track(agent.id, starting)
		try:
			failed = await asyncio.shield(starting)
		except asyncio.CancelledError:
			# The start goes on; the agent is stopped once it has started.
			starting.add_done_callback(partial(self._stop_if_started, agent.id))
			raise
		except Exception as exc:  # the specs refused as a whole (D4)
			self.start_failures += 1
			raise AgentNotStarted(
				f"agent {agent.id!r} did not start: {type(exc).__name__}: {exc}",
				agent_id=agent.id,
				cause=exc,
			) from exc
		error = (failed or {}).get(agent.id)
		if error is not None:
			self.start_failures += 1
			raise AgentNotStarted(
				f"agent {agent.id!r} did not start: {type(error).__name__}: {error}",
				agent_id=agent.id,
				cause=error,
			)
		self.agents_started += 1
		self._live.add(agent.id)

	async def _history(self, spec: Any, run: _Run) -> list[dict]:  # noqa: ANN401  # an AgentSpec
		history = list(getattr(spec, "initial_messages", None) or ())
		for turn in run.turns:
			history.extend(turn.messages())
		if self.rebuild is not None:
			rebuilt = self.rebuild(history)
			if inspect.isawaitable(rebuilt):
				rebuilt = await rebuilt
			history = list(rebuilt)
		return history

	def _stop_if_started(self, agent_id: str, starting: asyncio.Future) -> None:
		if starting.cancelled() or starting.exception() is not None:
			return
		if agent_id not in (starting.result() or {}):
			self.agents_started += 1
			self._live.add(agent_id)
			self._stop(agent_id, 0.0)

	def _stop(self, agent_id: str, timeout: float | None) -> asyncio.Future | None:
		"""Begin stopping the agent, if this runner started it and has not
		begun to stop it; the stop is tracked, and counted when it ends."""
		if agent_id not in self._live:
			return None
		self._live.discard(agent_id)
		stop = asyncio.ensure_future(
			self._agents.stop_agents([agent_id], timeout=timeout)
		)
		self._track(agent_id, stop)
		self._stopping[agent_id] = stop
		stop.add_done_callback(partial(self._stopped, agent_id))
		return stop

	def _stopped(self, agent_id: str, stop: asyncio.Future) -> None:
		if self._stopping.get(agent_id) is stop:
			del self._stopping[agent_id]
		if stop.cancelled():
			why = "its stop was cancelled"
		elif (exc := stop.exception()) is not None:
			why = f"{type(exc).__name__}: {exc}"
		elif (error := (stop.result() or {}).get(agent_id)) is not None:
			why = f"{type(error).__name__}: {error}"
		else:
			self.agents_stopped += 1
			self.unstopped.pop(agent_id, None)
			return
		self.stop_failures += 1
		self.unstopped[agent_id] = why
		log.warning("could not stop agent %s: %s", agent_id, why)

	# --- turns --------------------------------------------------------------------

	async def _turn(self, run: _Run, prompt: str) -> TurnRecord:
		"""Send the agent's next turn until it ends DONE, starting the agent
		again after a session that ended, while restarts are left."""
		agent_id = run.agent.id
		self._check_turns(run)
		n = len(run.turns)
		key = run.in_flight = f"{run.token}/{n}"
		if run.ended:
			# Its last turn ended DONE and ended its session: start it again
			# before this turn's first send.
			await self._start_again(run, key)
		while True:
			_agents.check_bound()
			resend = self._sends.get(key, 0)
			uid = f"flowgentic.turn/{key}" + (f"_r{resend}" if resend else "")
			self._sends[key] = resend + 1
			if resend:
				self.resends += 1
			end, elapsed = await self._send(agent_id, prompt, key, uid)
			result = end.result
			if result is None and isinstance(end.exception, _agents.TaskCancelled):
				# The session closed, or RHAPSODY cancelled the turn: no restart.
				self.turns_failed += 1
				self._event(run, end, n, key, uid, resend, elapsed)
				raise end.exception
			if end.state == "DONE" and not _suspended(result):
				record = _record(n, key, uid, prompt, end)
				run.turns.append(record)
				await self._save(run)
				run.in_flight = None
				self._sends.pop(key, None)  # saved: no run sends it again
				_bridge.drop_turn_calls(agent_id, key)
				self.turns_done += 1
				# A turn may end DONE and end the agent's session with it: the
				# next turn, if ``then`` gives one, starts the agent again first.
				run.ended = bool(getattr(result, "session_ended", False))
				if run.ended:
					self.sessions_ended += 1
				self._event(
					run,
					end,
					n,
					key,
					uid,
					resend,
					elapsed,
					record=record,
					ended=run.ended,
				)
				return record
			self.turns_failed += 1
			ended = self._session_ended(agent_id, result)
			self._event(run, end, n, key, uid, resend, elapsed, ended=ended)
			if not ended:
				raise _turn_failed(TurnFailed, agent_id, key, uid, end)
			self.sessions_ended += 1
			await self._start_again(run, key, uid, end)

	async def _start_again(
		self,
		run: _Run,
		key: str,
		uid: str | None = None,
		end: _rhapsody.TurnEnd | None = None,
	) -> None:
		"""Start the agent again from its conversation, as its session ended:
		in the turn ``key``, whose send ``uid`` ended as ``end``, or, with no
		``end``, with its last turn, which ended DONE."""
		agent_id = run.agent.id
		where = (
			f"in turn {key}"
			if end is not None
			else f"with its last turn, before turn {key}"
		)
		if run.restarted >= self.max_restarts:
			more = f"; no restarts left (max_restarts={self.max_restarts})"
			if end is not None:
				raise _turn_failed(SessionEnded, agent_id, key, uid, end, more)
			raise SessionEnded(
				f"agent {agent_id!r}'s session ended {where}{more}",
				agent_id=agent_id,
				key=key,
			)
		# Its session has ended: the stop closes what the backend keeps of it,
		# so that its id may start again, and keeps starts and stops paired.
		stop = self._stop(agent_id, 0.0)
		if stop is not None:
			await asyncio.wait({stop})
		try:
			await self._start_agent(run)
		except AgentNotStarted as exc:
			raise SessionEnded(
				f"agent {agent_id!r}'s session ended {where} and it could not start "
				f"again from its conversation: {exc.cause!r}",
				agent_id=agent_id,
				key=key,
				uid=uid,
				result=None if end is None else end.result,
				cause=exc.cause,
			) from exc
		run.ended = False
		run.restarted += 1
		run.restarts += 1
		self.restarts += 1

	def _check_turns(self, run: _Run) -> None:
		n = len(run.turns)
		if n >= self.max_turns:
			raise TurnLimitExceeded(
				f"agent {run.agent.id!r} asked for turn {n + 1}, past max_turns="
				f"{self.max_turns}"
			)

	async def _send(
		self, agent_id: str, prompt: str, key: str, uid: str
	) -> tuple[_rhapsody.TurnEnd, float]:
		"""Send one turn, in its span, and return how it ended and the seconds
		it took."""
		self.turns_sent += 1
		t = time.monotonic()
		with _telemetry.tracer.start_as_current_span(
			_telemetry.TURN,
			attributes={
				_telemetry.GEN_AI_AGENT_ID: agent_id,
				_telemetry.TURN_KEY: key,
				_telemetry.TASK_UID: uid,
				_telemetry.TASK_BACKEND: self.backend,
			},
		) as span:
			# In the span: the tool bridge's calls of the turn are its children.
			self._in_turn[agent_id] = self._flight(agent_id, key, uid)
			try:
				end = await _rhapsody.run_turn(
					self.session,
					prompt,
					agent_id=agent_id,
					backend=self.backend,
					uid=uid,
				)
			except _agents.TaskCancelled as exc:
				# The session closed: the turn ends FAILED, for the listener too.
				end = _rhapsody.TurnEnd("FAILED", None, None, None, exc)
			finally:
				flight = self._in_turn.pop(agent_id, None)
				if flight is not None:
					_bridge.end_send(flight)  # no turn reads its calls now
			usage = end.usage if isinstance(end.usage, Mapping) else None
			ran = end.result is not None  # the engine ran the turn
			self._count(usage, ran)
			if usage is not None:
				_usage_attributes(span, usage)
			if ran:
				span.set_attribute(_telemetry.TURN_USAGE_PARTIAL, _partial(usage))
			if end.state != "DONE" or _suspended(end.result):
				error = end.exception or RuntimeError("the turn suspended")
				span.set_attribute(_telemetry.ERROR_TYPE, type(error).__qualname__)
				span.set_status(Status(StatusCode.ERROR, f"{error}"[:200]))
		return end, time.monotonic() - t

	def _count(self, usage: Mapping[str, Any] | None, ran: bool) -> None:
		"""Sum the usage of a send; one the engine ran with no usage, or a
		partial one, counts in ``usage_partial``."""
		if usage is None:
			self.usage_partial += ran
			return
		for name in _SUMMED:
			value = usage.get(name)
			if isinstance(value, (int, float)) and not isinstance(value, bool):
				self.usage[name] += value
		if usage.get("partial"):
			self.usage_partial += 1
		calls = usage.get("model_calls")
		if isinstance(calls, int) and not isinstance(calls, bool):
			_agents.add_model_calls(calls)

	def _session_ended(self, agent_id: str, result: Any) -> bool:  # noqa: ANN401
		if getattr(result, "session_ended", False):
			return True
		state = self._agents.agent_state(agent_id)
		return getattr(state, "value", state) == "DEAD"

	def _event(
		self,
		run: _Run,
		end: _rhapsody.TurnEnd,
		n: int,
		key: str,
		uid: str,
		resend: int,
		elapsed: float,
		*,
		record: TurnRecord | None = None,
		ended: bool = False,
	) -> None:
		if self.on_turn is None:
			return
		self.on_turn(
			TurnEvent(
				agent_id=run.agent.id,
				n=n,
				key=key,
				uid=uid,
				state="DONE" if record is not None else "FAILED",
				result=end.result,
				record=record,
				usage=end.usage,
				exception=end.exception,
				elapsed_s=elapsed,
				session_ended=ended,
				resend=resend,
			)
		)

	async def _next(self, agent_id: str, record: TurnRecord) -> str | None:
		"""The next turn's prompt, from ``then``; None ends the agent."""
		if self.then is None:
			return None
		prompt = self.then(agent_id, record)
		if inspect.isawaitable(prompt):
			prompt = await prompt
		if prompt is None:
			return None
		if not isinstance(prompt, str) or not prompt:
			raise TypeError(
				f"then returned {type(prompt).__name__} for agent {agent_id!r}: "
				"a turn's prompt is a non-empty string, or None to end the agent"
			)
		return prompt

	# --- the store ----------------------------------------------------------------

	async def _save(self, run: _Run) -> None:
		"""Put the agent's state, with one put. In a campaign a put that fails
		raises ``StateNotSaved``: the host makes the agent leave, and its next
		process sends the turn again."""
		agent_id = run.agent.id
		key, state = self.key(agent_id), run.state()
		run.stored = True
		try:
			if not self._store_waits("put"):
				self.store.put(key, state)
			else:
				put = self._store_call("put", key, state)
				self._track(agent_id, put)
				await asyncio.shield(put)
		except asyncio.CancelledError:
			raise  # the put goes on, tracked; the run's end waits for it
		except Exception as exc:
			if not _agents.durable():
				raise
			raise StateNotSaved(
				f"could not save agent {agent_id}'s state ({type(exc).__name__}: {exc})"
			) from exc
		self.store_puts += 1

	def _delete_later(self, agent_id: str) -> asyncio.Future:
		"""Delete the agent's state once the calls of its id on their way have
		ended, in the background; tracked."""
		delete = asyncio.ensure_future(self._delete_after(agent_id))
		self._track(agent_id, delete)
		return delete

	async def _delete_after(self, agent_id: str) -> None:
		await self._settled(agent_id, skip=asyncio.current_task())
		try:
			await self._stored("delete", self.key(agent_id))
		except Exception as exc:
			self.delete_failures += 1
			log.warning(
				"could not delete agent %s's state (%s: %s); it stays in the store",
				agent_id,
				type(exc).__name__,
				exc,
			)
		else:
			self.store_deletes += 1

	def _store_pool(self) -> ThreadPoolExecutor:
		if self._store_executor is None:
			self._store_executor = ThreadPoolExecutor(
				max_workers=self._store_threads, thread_name_prefix="flowgentic-store"
			)
			self._store_finalizer = weakref.finalize(
				self, self._store_executor.shutdown, wait=False
			)
		return self._store_executor

	def _store_call(self, name: str, *args: Any) -> asyncio.Future:  # noqa: ANN401
		acall = getattr(self.store, "a" + name, None)
		if acall is not None:
			return asyncio.ensure_future(acall(*args))
		return asyncio.get_running_loop().run_in_executor(
			self._store_pool(), partial(getattr(self.store, name), *args)
		)

	def _store_waits(self, name: str) -> bool:
		return bool(self._store_threads) or hasattr(self.store, "a" + name)

	async def _stored(self, name: str, *args: Any) -> Any:  # noqa: ANN401  # a stored value
		if not self._store_waits(name):
			return getattr(self.store, name)(*args)
		return await self._store_call(name, *args)

	# --- what outlives a run ------------------------------------------------------

	def _track(self, agent_id: str, call: asyncio.Future) -> None:
		self._pending.setdefault(agent_id, set()).add(call)
		call.add_done_callback(partial(self._untrack, agent_id))

	def _untrack(self, agent_id: str, call: asyncio.Future) -> None:
		calls = self._pending.get(agent_id)
		if calls is not None:
			calls.discard(call)
			if not calls:
				del self._pending[agent_id]
		if not call.cancelled():
			call.exception()  # each caller reads it, or ``_stopped`` counts it

	async def _settled(self, agent_id: str, skip: asyncio.Future | None = None) -> None:
		"""Wait until the starts, stops and store calls of this id that are on
		their way have ended: a new run of an id waits for what an earlier run
		left. Calls of a loop that has ended are left, not waited for."""
		loop = asyncio.get_running_loop()
		while True:
			calls = {
				call
				for call in self._pending.get(agent_id, ())
				if call is not skip and call.get_loop() is loop and not call.done()
			}
			if not calls:
				return
			await asyncio.wait(calls)

	def stats(self) -> dict:
		"""What the runner did: agents started, not started, stopped and not
		stopped (``unstopped``, by id, with why), turns sent, done and failed,
		sessions that ended, restarts and sends again, the turns' usage summed,
		turns the engine ran whose usage was partial or missing, and the
		store's calls."""
		return {
			"agents_started": self.agents_started,
			"start_failures": self.start_failures,
			"agents_stopped": self.agents_stopped,
			"stop_failures": self.stop_failures,
			"unstopped": dict(self.unstopped),
			"turns_sent": self.turns_sent,
			"turns_done": self.turns_done,
			"turns_failed": self.turns_failed,
			"sessions_ended": self.sessions_ended,
			"restarts": self.restarts,
			"resends": self.resends,
			**self.usage,
			"usage_partial": self.usage_partial,
			"store_puts": self.store_puts,
			"store_gets": self.store_gets,
			"store_deletes": self.store_deletes,
			"delete_failures": self.delete_failures,
		}

	async def aclose(self, timeout: float = 30.0) -> None:
		"""Wait up to ``timeout`` seconds for the starts, stops and store calls
		on their way, then stop every agent this runner started that is still
		live, and wait for those stops within the same time. What did not stop
		is in ``stats()``: ``unstopped``, by agent id. It does not raise for
		them, and may be awaited while its caller is being cancelled."""
		end = time.monotonic() + timeout
		loop = asyncio.get_running_loop()

		async def drain() -> None:
			# Until every call has ended and its callbacks have run: a call
			# that ends untracks itself, then is counted (``_stopped``).
			while (left := end - time.monotonic()) > 0:
				calls = [
					c
					for calls in self._pending.values()
					for c in calls
					if c.get_loop() is loop
				]
				if not calls:
					return
				waiting = {c for c in calls if not c.done()}
				if waiting:
					await asyncio.wait(waiting, timeout=left)
				else:
					await asyncio.sleep(0)

		await drain()
		for agent_id in sorted(self._live):
			self._stop(agent_id, 0.0)
		await drain()
		for agent_id, stop in self._stopping.items():
			if stop.get_loop() is loop and not stop.done():
				self.unstopped[agent_id] = (
					f"its stop was still on its way after {timeout} s"
				)
		self.close()

	def close(self) -> None:
		"""End the store's threads, once their calls end."""
		finalizer, self._store_finalizer = self._store_finalizer, None
		self._store_executor = None
		if finalizer is not None:
			finalizer()


# --- helpers ----------------------------------------------------------------------


def _sends_of(session: Any) -> dict[str, int]:  # noqa: ANN401  # a RHAPSODY Session
	"""The sends of each turn key through ``session``, shared by its runners;
	a runner's own for a session that cannot be weakly referenced."""
	try:
		sends = _SENDS.get(session)
		if sends is None:
			sends = _SENDS[session] = {}
	except TypeError:
		return {}
	return sends


def _first_prompt(value: object) -> str:
	"""The first turn's prompt, from an agent's input: a string, or a list that
	holds one user message with string content."""
	if isinstance(value, str) and value:
		return value
	if (
		isinstance(value, list)
		and len(value) == 1
		and isinstance(value[0], Mapping)
		and value[0].get("role") == "user"
		and isinstance(value[0].get("content"), str)
		and value[0]["content"]
	):
		return value[0]["content"]
	raise TypeError(
		"a remote agent's input is a non-empty string, or a list that holds one "
		f"user message with string content, not {type(value).__name__}"
	)


def _suspended(result: Any) -> bool:  # noqa: ANN401  # a TurnResult
	"""Whether the engine's turn stopped on tool calls for the owner to run,
	which this runner does not run yet."""
	return bool(getattr(result, "pending_tool_calls", None))


def _partial(usage: Mapping[str, Any] | None) -> bool:
	return usage is None or bool(usage.get("partial"))


def _usage_attributes(span: Any, usage: Mapping[str, Any]) -> None:  # noqa: ANN401  # a span
	for attribute, name in (
		(_telemetry.GEN_AI_USAGE_INPUT_TOKENS, "prompt_tokens"),
		(_telemetry.GEN_AI_USAGE_OUTPUT_TOKENS, "output_tokens"),
		(_telemetry.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS, "cached_prompt_tokens"),
		(_telemetry.TURN_MODEL_CALLS, "model_calls"),
	):
		value = usage.get(name)
		if isinstance(value, int) and not isinstance(value, bool):
			span.set_attribute(attribute, value)


def _new_messages(result: Any, prompt: str) -> tuple[dict, ...]:  # noqa: ANN401
	"""The turn's ``new_messages``, as plain dicts, without a leading user
	message that is the turn's prompt."""
	messages = [dict(m) for m in getattr(result, "new_messages", None) or ()]
	if (
		messages
		and messages[0].get("role") == "user"
		and messages[0].get("content") == prompt
	):
		messages = messages[1:]
	return tuple(messages)


def _record(
	n: int, key: str, uid: str, prompt: str, end: _rhapsody.TurnEnd
) -> TurnRecord:
	result = end.result
	answer = getattr(result, "answer", None) if result is not None else None
	if answer is None and isinstance(end.response, str):
		answer = end.response
	elapsed = getattr(result, "elapsed", 0.0)
	turn = getattr(result, "turn", 0)
	return TurnRecord(
		n=n,
		key=key,
		uid=uid,
		input=prompt,
		answer=answer,
		new_messages=_new_messages(result, prompt),
		usage=dict(end.usage) if isinstance(end.usage, Mapping) else None,
		elapsed=float(elapsed) if isinstance(elapsed, (int, float)) else 0.0,
		engine_turn=turn if isinstance(turn, int) else 0,
	)


def _record_dict(record: TurnRecord) -> dict:
	return {
		"n": record.n,
		"key": record.key,
		"uid": record.uid,
		"input": record.input,
		"answer": record.answer,
		"new_messages": [dict(m) for m in record.new_messages],
		"usage": None if record.usage is None else dict(record.usage),
		"elapsed": record.elapsed,
		"engine_turn": record.engine_turn,
	}


def _run_of(agent: Agent, state: Mapping[str, Any]) -> _Run:
	"""The run of an agent that goes on from its saved state."""
	version = state.get("version")
	if version != _VERSION:
		raise ValueError(
			f"agent {agent.id!r}'s saved state is of version {version!r}; this "
			f"runner reads version {_VERSION}"
		)
	turns = [
		TurnRecord(
			n=t["n"],
			key=t["key"],
			uid=t["uid"],
			input=t["input"],
			answer=t.get("answer"),
			new_messages=tuple(t.get("new_messages") or ()),
			usage=t.get("usage"),
			elapsed=t.get("elapsed", 0.0),
			engine_turn=t.get("engine_turn", 0),
		)
		for t in state.get("turns") or ()
	]
	return _Run(
		agent, state["token"], turns, restarts=state.get("restarts", 0), stored=True
	)


def _output(run: _Run) -> RemoteOutput:
	turns = tuple(run.turns)
	return RemoteOutput(answer=turns[-1].answer if turns else None, turns=turns)


def _turn_failed(
	kind: type[TurnFailed],
	agent_id: str,
	key: str,
	uid: str,
	end: _rhapsody.TurnEnd,
	more: str = "",
) -> TurnFailed:
	result = end.result
	if _suspended(result):
		why = (
			"it suspended on tool calls for the owner to run, which this runner "
			"does not run yet"
		)
	else:
		cause = end.exception
		why = "no reason given" if cause is None else f"{type(cause).__name__}: {cause}"
	error = kind(
		f"turn {key} of agent {agent_id!r} (uid {uid}) failed: {why}{more}",
		agent_id=agent_id,
		key=key,
		uid=uid,
		result=result,
		cause=end.exception,
	)
	if end.exception is not None:
		error.__cause__ = end.exception
	return error
