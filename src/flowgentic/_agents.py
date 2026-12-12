"""Which agent a coroutine works for, what it is doing, and the tasks it waits on.

The agent host sets a context variable in each agent's task. asyncio copies the
context into the tasks a framework creates for the agent's nodes and tool
calls, so the fleet and the tools reach the agent through it, without being
passed anything. Outside a host they find no agent and record nothing, so they
work without one.

An agent may run several tool calls at once. Each call opens an activity, and
the agent's state is the most telling of its open activities, so concurrent
calls never undo each other's state.

The registry of pending tasks is how a suspended agent is resumed: a task tool
registers the future of each task it submits under the task's key, and the host
awaits that future while the agent is suspended.
"""

from __future__ import annotations

import asyncio
import threading
import time
import weakref
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import Context, ContextVar
from enum import IntEnum
from typing import TYPE_CHECKING

from opentelemetry import context as otel_context

if TYPE_CHECKING:
	from flowgentic.tools.agents import Incoming


class ModelCallLimitExceeded(RuntimeError):  # noqa: N818
	"""An agent needed more model calls than its bound allows: its runner's
	``max_model_calls`` for one run, or its campaign's over all its runs."""


# Public, and pickled, as ``flowgentic.loop.ModelCallLimitExceeded``, where it
# was defined before campaigns bounded calls too.
ModelCallLimitExceeded.__module__ = "flowgentic.loop"


class AgentState(IntEnum):
	"""What an agent is doing."""

	PENDING = 0
	"""Not started."""
	WORKING = 1
	"""In the agent process: the framework's own steps and inline tools."""
	TOOL_CALL = 2
	"""A call running in the tool service, such as an MCP tool."""
	MODEL_QUEUED = 3
	"""Waiting for its model replica to admit a request."""
	MODEL_REQUEST = 4
	"""A request in flight at a model server."""
	TOOL_WAIT = 5
	"""Waiting for a task, queued or running, suspended or not."""
	DONE = 6
	"""Finished, failed, interrupted or cancelled."""


CATEGORY: dict[AgentState, str] = {
	AgentState.WORKING: "working",
	AgentState.TOOL_CALL: "working",
	AgentState.MODEL_QUEUED: "waiting",
	AgentState.TOOL_WAIT: "waiting",
	AgentState.MODEL_REQUEST: "model_request",
}
"""The three categories reported for a campaign: working, waiting, and making a
model request."""

# With several activities open, the agent's state is the first of these.
_PRECEDENCE = (
	AgentState.TOOL_CALL,
	AgentState.MODEL_REQUEST,
	AgentState.MODEL_QUEUED,
	AgentState.TOOL_WAIT,
)
# The states an activity can open: an agent with none open is working, and the
# host alone makes it pending or done.
_ACTIVITIES = frozenset(_PRECEDENCE)

_N = len(AgentState)

# Every AgentStates in the process, for the telemetry's observable gauges.
_all_states: weakref.WeakSet[AgentStates] = weakref.WeakSet()

# Agent-seconds in each state, added up over every AgentStates the process has
# had, for the telemetry's counter: unlike a run's own, they only grow, through
# new runs and after a host is gone.
_process_lock = threading.Lock()
_process_seconds = [0.0] * _N
_process_has_states = False  # no agent metrics in a process that never had any


class AgentStates:
	"""How many agents are in each state, and the agent-seconds spent in each.

	``enter`` is called on the event loop and costs O(1). ``counts``,
	``agent_seconds`` and ``by_category`` may be read from another thread, such
	as a sampler or a metrics exporter.
	"""

	def __init__(self, agents: Iterable[str] = ()) -> None:
		self._state: dict[str, AgentState] = {}
		self._counts = [0] * _N
		self._seconds = [0.0] * _N
		self._t = time.monotonic()
		self._lock = threading.Lock()
		self._running = False
		for agent in agents:
			self.add(agent)
		global _process_has_states
		_process_has_states = True
		_all_states.add(self)

	def _begin_run(self, ids: Iterable[str], *, pending: int | None = None) -> None:
		with self._lock:
			if self._running:
				raise RuntimeError("these agent states already track an active run")
			self._advance(time.monotonic())  # the process's total, before the reset
			self._state = dict.fromkeys(ids, AgentState.PENDING)
			self._counts = [0] * _N
			self._counts[AgentState.PENDING] = (
				len(self._state) if pending is None else pending
			)
			self._seconds = [0.0] * _N
			self._t = time.monotonic()
			self._running = True

	def _end_run(self) -> None:
		# Agents that never started, in a run that failed or was cancelled,
		# stay pending in the run's report. The telemetry stops counting them.
		with self._lock:
			self._advance(time.monotonic())
			self._t = None
			self._running = False

	def _admit(self, agent: str) -> None:
		# The indexed run counted all pending agents at startup.
		with self._lock:
			self._state[agent] = AgentState.PENDING

	def _retire(self, agent: str) -> None:
		with self._lock:
			del self._state[agent]

	def add(self, agent: str) -> None:
		"""Count a new agent, as pending."""
		with self._lock:
			if agent in self._state:
				return
			self._advance(time.monotonic())
			self._state[agent] = AgentState.PENDING
			self._counts[AgentState.PENDING] += 1

	def enter(self, agent: str, state: AgentState) -> AgentState:
		"""Move ``agent`` to ``state``; return the state it was in."""
		old = self._state[agent]
		if old != state:
			with self._lock:
				self._advance(time.monotonic())
				self._counts[old] -= 1
				self._counts[state] += 1
				self._state[agent] = state
		return old

	def state(self, agent: str) -> AgentState:
		return self._state[agent]

	def _advance(self, now: float) -> None:
		if self._t is None:
			return
		dt = now - self._t
		if dt > 0:
			with _process_lock:
				for s, c in enumerate(self._counts):
					if c:
						self._seconds[s] += c * dt
						_process_seconds[s] += c * dt
			self._t = now

	def _live_counts(self) -> list[int] | None:
		"""Agents in each state now, by the state's value, or ``None`` once a
		host's run on these states has ended: the telemetry counts live agents
		only."""
		with self._lock:
			return None if self._t is None else list(self._counts)

	def counts(self) -> dict[AgentState, int]:
		"""Agents in each state now."""
		with self._lock:
			return {AgentState(s): c for s, c in enumerate(self._counts)}

	def agent_seconds(self) -> dict[AgentState, float]:
		"""Agent-seconds spent in each state so far."""
		with self._lock:
			self._advance(time.monotonic())
			return {AgentState(s): v for s, v in enumerate(self._seconds)}

	def by_category(self) -> dict[str, float]:
		"""Agent-seconds working, waiting and making a model request."""
		out = {"working": 0.0, "waiting": 0.0, "model_request": 0.0}
		for state, seconds in self.agent_seconds().items():
			category = CATEGORY.get(state)
			if category is not None:
				out[category] += seconds
		return out

	def summary(self) -> dict:
		"""Agent-seconds by state and by category, and each category's share."""
		seconds = self.agent_seconds()
		categories = self.by_category()
		active = sum(categories.values())
		return {
			"agent_seconds": {s.name.lower(): round(v, 3) for s, v in seconds.items()},
			"agent_seconds_by_category": {
				k: round(v, 3) for k, v in categories.items()
			},
			"share_by_category": {
				k: (round(v / active, 4) if active else None)
				for k, v in categories.items()
			},
		}


def process_agent_seconds() -> dict[AgentState, float]:
	"""Agent-seconds spent in each state by every agent the process has had,
	through every run, up to now; empty in a process that never counted agents."""
	if not _process_has_states:
		return {}
	for states in list(_all_states):
		with states._lock:
			states._advance(time.monotonic())
	with _process_lock:
		return {AgentState(s): v for s, v in enumerate(_process_seconds)}


class _Agent:
	"""The context variable's value: one live agent, with its open activities."""

	__slots__ = (
		"id",
		"states",
		"host",
		"_open",
		"registered",
		"finished",
		"at_end",
		"replies",
		"conversation",
		"leaving",
		"durable",
		"campaign",
		"model_calls",
		"calls_before",
	)

	def __init__(
		self, agent_id: str, states: AgentStates, host: object | None = None
	) -> None:
		self.id = agent_id
		self.states = states
		# A token of the host's period that runs the agent: a host tells its own
		# agents by it, never the host itself, which a task kept after the agent
		# would keep alive.
		self.host = host
		self.finished = False
		self.replies: dict[str, float] = {}
		self.conversation: str | None = None
		self._open = [0] * _N
		self.registered: dict[str, asyncio.Future] = {}
		self.at_end: list[Callable[[], None]] = []
		# Its host stops it to resume elsewhere: not a cancel (``leaving``).
		self.leaving = False
		# Its host records its end in a campaign (``durable``), this one.
		self.durable = False
		self.campaign: object | None = None
		# The model requests its runner reported: one per MODEL_REQUEST opened.
		self.model_calls = 0
		# Its campaign's count of its model requests before this run.
		self.calls_before = 0

	def open(self, state: AgentState) -> None:
		if state == AgentState.MODEL_REQUEST:
			self._check_bound()
			self.model_calls += 1
		self._open[state] += 1
		self._update()

	def _check_bound(self) -> None:
		"""Refuse a model request past the campaign's bound on the agent's
		model calls over all its runs (``max_model_calls``), read at each
		request, so that a change applies to agents that run."""
		limit = getattr(self.campaign, "limit", None)
		bound = None if limit is None else limit("max_model_calls")
		made = self.calls_before + self.model_calls
		if bound is not None and made >= bound:
			raise ModelCallLimitExceeded(
				f"agent {self.id!r} has made {made} model calls in all its runs, "
				f"its campaign's bound (max_model_calls={bound})"
			)

	def close(self, state: AgentState) -> None:
		self._open[state] -= 1
		self._update()

	def _update(self) -> None:
		if self.finished:
			return
		for state in _PRECEDENCE:
			if self._open[state]:
				self.states.enter(self.id, state)
				return
		self.states.enter(self.id, AgentState.WORKING)


_current: ContextVar[_Agent | None] = ContextVar("flowgentic_agent", default=None)


def set_current_agent(
	agent_id: str, states: AgentStates, host: object | None = None
) -> _Agent:
	"""Make ``agent_id`` the current task's agent, and return its record. The
	host calls it in each agent's own task, so it reaches that agent's nodes
	and tools only; ``host`` is the token of the host's period that runs it."""
	agent = _Agent(agent_id, states, host)
	_current.set(agent)
	return agent


def check_bound() -> None:
	"""Refuse a model request of the current agent past its campaign's bound
	on its model calls (``ModelCallLimitExceeded``), before the request waits
	for admission; outside an agent, nothing."""
	agent = _current.get()
	if agent is not None:
		agent._check_bound()


def add_model_calls(n: int) -> None:
	"""Count ``n`` model requests of the current agent that ran elsewhere, as an
	engine's turn reports them (``flowgentic.remote``): its host adds them to
	the agent's ``model_calls``, and its campaign's record, as those its
	runner reported one by one. No activity opens, and the campaign's bound is
	not checked here: ``check_bound`` does that before the next turn. Outside
	an agent, or for ``n`` of 0 or less, nothing."""
	agent = _current.get()
	if agent is not None and n > 0:
		agent.model_calls += n


def leaving() -> bool:
	"""Whether the current agent is leaving its process rather than ending: its
	host stops it, with ``stop(leave=True)``, so that it resumes in another
	process from what its runner saved. A runner keeps such an agent's state,
	where a cancel would delete it, and leaves its tasks and calls running.
	Only while the current task is being cancelled: a ``CancelledError`` that
	a tool raises of its own accord fails the agent, which then ends."""
	agent = _current.get()
	if agent is None or not agent.leaving:
		return False
	try:
		task = asyncio.current_task()
	except RuntimeError:  # no event loop runs
		return False
	return task is not None and task.cancelling() > 0


def durable() -> bool:
	"""Whether the current agent's host records it in a campaign. Its end is
	recorded before what ``at_agent_end`` registered runs: a runner that
	deletes an ended agent's state there leaves no gap in which a process
	killed would find neither the state nor the end."""
	agent = _current.get()
	return agent is not None and agent.durable


def campaign() -> object | None:
	"""The campaign whose host runs the current agent and records it
	(``flowgentic.campaign.Campaign``); ``None`` outside such an agent."""
	agent = _current.get()
	return None if agent is None else agent.campaign


def agent_of(host: object) -> _Agent | None:
	"""The current agent, if the host's period ``host`` runs it, ended or not."""
	agent = _current.get()
	return agent if agent is not None and agent.host is host else None


def current_agent() -> str | None:
	"""The id of the agent the current coroutine works for, or ``None``
	outside the agents an ``AgentHost`` runs.

	The host sets it in each agent's task, and the tasks started from there
	inherit it. A worker thread sees it only when started with
	``asyncio.to_thread`` or in a copied context
	(``contextvars.copy_context().run``), as ``LoopRunner`` and ``GraphRunner``
	run sync inline tools; ``loop.run_in_executor`` alone does not carry it. So
	an inline tool, sync or async, reads its agent here under either runner."""
	agent = _current.get()
	return None if agent is None else agent.id


def set_conversation(conversation: str | None) -> None:
	"""Name the conversation the current agent's run is a turn of: a runner
	calls it when it runs a conversation's message. The run's model calls
	through a fleet name it as their ``gen_ai.conversation.id``."""
	agent = _current.get()
	if agent is not None:
		agent.conversation = conversation


def current_conversation() -> str | None:
	"""The conversation the current agent's run is a turn of, or ``None``."""
	agent = _current.get()
	return None if agent is None else agent.conversation


def note_reply(agent_id: str, t: float, call_ids: Iterable[str]) -> None:
	"""Note that a model reply reached the agent ``agent_id`` at ``t``
	(``time.time()``), with tool calls ``call_ids``, if the current task runs that
	agent: the time the agent committed to each of those calls. Kept until the
	agent ends."""
	agent = _current.get()
	if agent is not None and agent.id == agent_id:
		for call_id in call_ids:
			agent.replies[call_id] = t


def reply_time(agent_id: str, call_id: str) -> float | None:
	"""When the model reply that made the tool call ``call_id`` reached the agent
	``agent_id``, if the current task runs that agent and the reply was noted."""
	agent = _current.get()
	if agent is None or agent.id != agent_id:
		return None
	return agent.replies.get(call_id)


@contextmanager
def activity(state: AgentState) -> Iterator[None]:
	"""Count the current agent as in ``state`` for the duration of the block.

	``state`` is ``TOOL_CALL``, ``MODEL_REQUEST``, ``MODEL_QUEUED`` or
	``TOOL_WAIT``; any other is a ``ValueError``: an agent with no activity open
	is ``WORKING``, and the host alone makes it ``PENDING`` or ``DONE``.
	Activities nest and overlap, as the concurrent calls of one reply do: the
	agent's state is the most telling of those open, in that order. Outside an
	agent the block runs and nothing is counted."""
	if state not in _ACTIVITIES:
		raise ValueError(
			f"an activity is TOOL_CALL, MODEL_REQUEST, MODEL_QUEUED or TOOL_WAIT, "
			f"not {AgentState(state).name}"
		)
	agent = _current.get()
	if agent is None:
		yield
		return
	agent.open(state)
	try:
		yield
	finally:
		agent.close(state)


# --- tasks agents wait on --------------------------------------------------------


class TaskCancelled(Exception):
	"""RHAPSODY or AsyncFlow cancelled the task, or its session closed or its
	engine shut down before the task ended."""


class ToolSetupError(RuntimeError):
	"""A tool's runtime is set up wrong: no session, engine or service client a
	tool needs, a service client not started, a backend the session or engine
	lacks, a task tool called off its engine's event loop. It fails the agent,
	rather than tell its model that the call failed; any other error of a
	tool, a ``RuntimeError`` of its own included, reaches the model."""


def task_context() -> Context:
	"""A context for a task an agent asks for: the agent and the trace context,
	and nothing else of the caller's.

	An asyncio task keeps the context it was created in for as long as the task
	is kept, after it ends too. A tool runs inside its framework's run, whose
	context variables reach the agent's whole state (LangChain's run
	configuration reaches LangGraph's channels), so a task kept for repeat
	safety would keep that state alive for the rest of a campaign."""
	agent = _current.get()
	trace_context = otel_context.get_current()
	ctx = Context()
	ctx.run(_enter_task_context, agent, trace_context)
	return ctx


def _enter_task_context(
	agent: _Agent | None, trace_context: otel_context.Context
) -> None:
	_current.set(agent)
	otel_context.attach(trace_context)


# The call that started the current run, if a call did: set by the code that
# serves calls (``Incoming.context()``), and read by the run's own calls and by
# the host that runs it, which records the run's lineage.
_incoming: ContextVar[Incoming | None] = ContextVar("flowgentic_incoming", default=None)


def incoming(context: Context | None = None) -> Incoming | None:
	"""The call that started the run of the current context, or of
	``context``; ``None`` for a run that no call started."""
	return _incoming.get() if context is None else context.get(_incoming)


# Agents' registrations, made in an agent's task or taken by an agent that waits
# on them, held until the host releases them when the agent ends.
_pending: dict[str, asyncio.Future] = {}
# Registrations made outside an agent, as before a run, by code that may keep no
# reference to the future: held until an agent takes one, or until no host run
# is in progress any more.
_unowned: dict[str, asyncio.Future] = {}
_unowned_lock = threading.Lock()
_host_runs = 0


def register_pending(key: str, future: asyncio.Future) -> None:
	"""Record the future of a submitted task under its key.

	In an agent's task, the registration lasts until the host ends the agent.
	Outside one, as before a run, the first agent that waits on it takes it,
	and it lasts until that agent ends. One that no agent takes is released
	when a host run ends and no other is in progress. A registration made
	outside an agent with no host run after it is held for the life of the
	process."""
	agent = _current.get()
	with _unowned_lock:
		if agent is None:
			_unowned[key] = future
			return
		_unowned.pop(key, None)  # an agent's registration replaces another's
	_pending[key] = future
	agent.registered[key] = future


def take_pending(key: str) -> asyncio.Future | None:
	"""The future of the task submitted under ``key``, for the current agent to
	wait on: its own registration first, then the process's. Two hosts in one
	process can run agents with the same id, so a key's latest registration
	in the process may be another host's agent's. One registered outside an
	agent becomes this agent's, released when it ends."""
	agent = _current.get()
	if agent is not None:
		own = agent.registered.get(key)
		if own is not None:
			return own
	future = _pending.get(key)
	if future is not None or agent is None:
		return pending(key)
	with _unowned_lock:
		future = _unowned.pop(key, None)
	if future is not None:
		_pending[key] = future
		agent.registered[key] = future
	return future


def begin_host_run() -> None:
	"""Count a host run in progress, for the registrations made outside agents."""
	global _host_runs
	with _unowned_lock:
		_host_runs += 1


def end_host_run() -> None:
	"""Count a host run ended. When none is in progress any more, release the
	registrations made outside agents that no agent took."""
	global _host_runs
	with _unowned_lock:
		_host_runs -= 1
		if not _host_runs:
			_unowned.clear()


def release_pending() -> None:
	"""Release this agent's task registrations when the runner finishes, and
	call what ``at_agent_end`` registered for it."""
	agent = _current.get()
	if agent is not None:
		agent.finished = True
		for key, future in agent.registered.items():
			if _pending.get(key) is future:
				_pending.pop(key)
		agent.registered.clear()
		# A task kept after it ends, as by a caller, keeps the context it ran
		# in, which holds this record: the replies' times go now, as the
		# registrations do.
		agent.replies.clear()
		at_end, agent.at_end = agent.at_end, []
		for callback in at_end:
			callback()


def at_agent_end(agent_id: str, callback: Callable[[], None]) -> bool:
	"""Call ``callback`` when the host ends the agent ``agent_id``, however it
	ends, if the current task runs that agent in a host. Whether it will."""
	agent = _current.get()
	if agent is None or agent.id != agent_id or agent.finished:
		return False
	agent.at_end.append(callback)
	return True


def forget_pending(key: str) -> None:
	"""Forget the registration under ``key``, as of a task withdrawn before it
	started: the current agent's, or one made outside an agent that none took."""
	_pending.pop(key, None)
	with _unowned_lock:
		_unowned.pop(key, None)
	agent = _current.get()
	if agent is not None:
		agent.registered.pop(key, None)


def pending(key: str) -> asyncio.Future | None:
	"""The future of the task submitted under ``key`` in this process."""
	future = _pending.get(key)
	return _unowned.get(key) if future is None else future


def registered(key: str) -> asyncio.Future | None:
	"""The future the current agent registered under ``key``, until it ends."""
	agent = _current.get()
	return None if agent is None else agent.registered.get(key)


# How many waits each future has, and how to withdraw a future whose maker can
# still take it back, such as a task its order has not admitted yet.
_waits: dict[asyncio.Future, int] = {}
_withdraw: dict[asyncio.Future, Callable[[], None]] = {}


def withdrawable(future: asyncio.Future, withdraw: Callable[[], None] | None) -> None:
	"""Call ``withdraw()`` if every wait on ``future`` is cancelled before it
	ends; ``None`` says it can no longer be withdrawn."""
	if withdraw is None:
		_withdraw.pop(future, None)
	else:
		_withdraw[future] = withdraw


def unwanted(future: asyncio.Future) -> bool:
	"""Whether no one wants ``future``'s outcome any more: the agent of the
	current context, which asked for it, has ended, and no wait (``wait``) is
	on it. Always ``False`` outside an agent, whose caller may hold it."""
	agent = _current.get()
	return agent is not None and agent.finished and future not in _waits


def withdraw_unwaited(future: asyncio.Future) -> None:
	"""Withdraw ``future`` if it can still be (``withdrawable``) and no wait
	is on it: for an agent stopped before it waited on its task."""
	if not future.done() and future not in _waits:
		withdraw = _withdraw.pop(future, None)
		if withdraw is not None:
			withdraw()


async def wait(
	futures: Iterable[asyncio.Future], *, until: asyncio.Future | None = None
) -> None:
	"""Wait for ``futures`` to end, without raising their exceptions: read each
	one's outcome from it afterwards. With ``until``, return as soon as it
	ends, too, as a call to another agent that suspends its caller once the
	call is sent does.

	Several waits may share a future, as calls made again with one key share
	their task. A future whose last wait is cancelled before it ends is
	withdrawn if it still can be (``withdrawable``), as a ``ToolRuntime``'s
	task that its order has not admitted yet is: it never starts. Otherwise it
	runs on. A wait that returns, at ``until`` too, withdraws nothing. Count
	the agent as waiting with ``activity(AgentState.TOOL_WAIT)`` around the
	wait."""
	futures = [f for f in futures if not f.done()]
	if not futures or (until is not None and until.done()):
		return
	for future in futures:
		_waits[future] = _waits.get(future, 0) + 1
	returned = False
	try:
		if until is None:
			await asyncio.wait(futures)
		else:
			left = set(futures)
			while left and not until.done():
				_, left = await asyncio.wait(
					{*left, until}, return_when=asyncio.FIRST_COMPLETED
				)
				left.discard(until)
		returned = True
	finally:
		for future in futures:
			left_waits = _waits[future] - 1
			if left_waits:
				_waits[future] = left_waits
				continue
			del _waits[future]
			if not returned and not future.done():
				withdraw = _withdraw.pop(future, None)
				if withdraw is not None:
					withdraw()
