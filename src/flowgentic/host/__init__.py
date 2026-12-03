"""The agent host: runs many agents in one process, at HPC scale.

An ``AgentHost`` runs agents of any framework through a ``Runner``, the small
adapter each framework provides (``flowgentic.langgraph.GraphRunner`` for
LangGraph). It runs a fixed set of agents with ``run`` or ``run_indexed``, or
takes agents one at a time, as they arrive, between ``start`` and ``stop``,
or in an ``async with host:`` block: ``submit`` gives it one more and returns
a future of how it ended. It owns
what makes thousands of agents in one Python process work:

- **The collector.** CPython's cyclic collector, at its default settings,
  spends most of a busy agent process's time scanning the agents' live
  objects. The host raises its first threshold while it runs, and freezes the
  objects that exist once its first agents have started, or, when it takes
  agents with ``submit``, as it starts, so later collections skip them.
  It restores the threshold when ``run`` returns or ``stop`` ends the host, and
  unfreezes when the last host that froze ends.
- **A cap on live agents.** At most ``max_live_agents`` agents are live at
  once, suspended ones included; more are accepted, and each starts as soon as
  a live one ends, in the order they came. The cap bounds the event loop's lag
  and the collector's pauses. ``max_queued`` bounds the agents ``submit``
  accepts beyond it. The cap may change while the host runs: raised, its new
  slots go to the agents waiting to resume, then to those waiting to start;
  lowered, it ends no live agent, and the next starts once fewer are live.
- **Groups of slots.** ``groups={"called": 64}`` gives the agents submitted
  with ``group="called"`` 64 slots and a queue of their own, beside the
  ``max_live_agents`` of the default group: they never wait for the default
  group's slots, behind its queue or its stagger. A server whose agents call
  one another puts the called runs in a group of their own, so that callers
  that fill the cap never wait for runs that cannot start.
- **Suspended agents may give back their slots.** With
  ``count_suspended=False``, an agent that suspends holds no slot while its
  tasks run. Once its tasks have ended, it takes the next free slot of its
  group, before any agent starts. So agents that call agents that call in
  turn never fill the slots with callers. At most ``max_suspended`` agents
  hold no slot at once: one that suspends past that keeps its slot, as with
  the defaults, so calls can deadlock again, and the host logs a warning.
- **Staggered starts.** ``run`` and ``run_indexed`` start their first wave,
  up to the cap, in batches, so its agents do not all reach their first model
  call or their first suspension at the same moment. Later agents are not
  staggered. A started host starts each agent as it comes, unless it is given
  a ``Stagger``: a server's messages come when they come, and the fleet's
  admission, set, keeps every burst's model calls under the servers' caps. The
  stagger is the default group's; the other groups' agents start as they come.
- **Suspension.** When an agent's runner reports that the agent waits on tasks,
  the host holds no state of the agent's, only its id and the tasks' futures:
  the framework keeps the state in its checkpoint. The host awaits the tasks and
  resumes the agent. Whatever submits a task registers its future under the
  task's key with ``register_pending``, and the runner names those keys.
- **Accounting.** ``AgentStates`` counts the agents in each state, from which a
  campaign reports how many agents are working, waiting, and making model
  requests. One agent's failure never stops the others. When ``run`` is
  cancelled, or ``stop(drain=False)`` called, each live agent ends as
  ``cancelled``.
- **Leaving.** ``stop(leave=True)`` ends the host without ending its agents,
  as at the end of an allocation: each live agent leaves as ``left``, its
  runner keeps its saved state, and its tasks are not cancelled for it, so it
  can resume in another process. Agents not started yet are withdrawn as
  ``left``.
- **Campaigns.** With a ``flowgentic.campaign.Campaign``, the host reads each
  agent's record before the agent runs: one that ended in an earlier process
  is not run again, and its future and ``on_done`` get the recorded result
  (``recorded``) and output; one whose runner saved its state (``saved``)
  resumes from it; any other starts. The host writes the record at each
  suspension and at the end, ``left`` excepted. Any cancel nobody asked for
  makes its agents leave: a host that fails, a ``run`` or ``stop`` cancelled
  from outside, an ``async with`` block that raises, an event loop that ends
  with the host running. Only ``stop(drain=False)`` and a caller that cancels
  an agent's future end agents as ``cancelled``, which the record keeps as
  their end.

A runner of the application's own, such as one whose code, not a model, picks
each step, uses what Flowgentic's runners use: ``current_agent()``, the agent
the current coroutine works for, which an inline tool reads too;
``activity(state)``, which counts that agent in a state for a block; ``wait``,
for the tasks of a ``ToolRuntime``; and ``register_pending``.
"""

from __future__ import annotations

import asyncio
import contextvars
import gc
import logging
import operator
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, Protocol

from opentelemetry.trace import Status, StatusCode

from flowgentic import _agents, _telemetry
from flowgentic._agents import (
	AgentState,
	AgentStates,
	activity,
	current_agent,
	register_pending,
	wait,
)
from flowgentic.host._probes import CollectorPauses, LoopLag

if TYPE_CHECKING:
	from types import TracebackType

	from flowgentic.campaign import Campaign
	from flowgentic.tools.agents import Incoming

__all__ = [
	"Agent",
	"AgentHost",
	"AgentResult",
	"AgentState",
	"AgentStates",
	"Collector",
	"Finished",
	"HostReport",
	"Interrupted",
	"QueueFull",
	"Runner",
	"Slots",
	"Stagger",
	"StateNotSaved",
	"Suspended",
	"activity",
	"current_agent",
	"register_pending",
	"wait",
]

log = logging.getLogger(__name__)

# Suspensions in a row on the same tasks, all already ended, after which the
# host fails the agent: its runner makes no progress.
_STALLS = 100


def _by_caller(held: Any) -> bool:
	"""Whether the agent ``held`` in a session's tasks was cancelled by its
	caller, through its future: a ``_Submitted`` whose future is cancelled."""
	return isinstance(held, _Submitted) and held.future.cancelled()


def _from_record(record: Any, result: AgentResult) -> Any:  # noqa: ANN401
	"""Fill ``result`` from the campaign's record of an agent that ended in an
	earlier process; its recorded output."""
	result.status = record.status
	result.error = record.error
	result.callback_error = record.callback_error
	result.interrupts = record.interrupts
	result.suspensions = record.suspensions
	result.model_calls = record.model_calls
	result.recorded = True
	return record.output


@dataclass(frozen=True, slots=True)
class Agent:
	"""One agent to run: its id (the thread id, for LangGraph), its input, and
	run configuration merged over the host's."""

	id: str
	input: Any
	config: dict | None = None


@dataclass(frozen=True, slots=True)
class Finished:
	"""The agent ended; ``output`` is what its framework returned."""

	output: Any


@dataclass(frozen=True, slots=True)
class Suspended:
	"""The agent waits on tasks: pairs of (resume id, task key). Each key names
	a future registered with ``register_pending`` in this process."""

	waits: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class Interrupted:
	"""The agent stopped for a reason the host cannot resolve, such as a
	human-in-the-loop interrupt."""

	interrupts: tuple[Any, ...]


Step = Finished | Suspended | Interrupted


class StateNotSaved(RuntimeError):
	"""A runner could not save an agent's state as the agent suspended, as when
	its store fails for a moment. The agent fails; in a campaign it leaves
	instead, and resumes from its last durable point in the next process."""


class Runner(Protocol):
	"""How a host drives one framework's agents.

	A runner may also have ``async saved(agent_id) -> bool``: whether it holds
	the agent's state from a suspension, maybe another process's. A host with
	a campaign resumes such an agent, with no tasks done, and starts every
	other; with no ``saved``, it starts them all. An agent reopened by the
	answers to its interrupts (``AgentRecord.answers``) is resumed with them
	as ``done``, by interrupt id: ``GraphRunner`` resumes its kept thread with
	them. And ``async discard(agent_id)``: delete that state, for an agent
	reopened to start again (``AgentRecord.restart``). ``LoopRunner`` and
	``GraphRunner`` have both."""

	async def start(self, agent: Agent) -> Step:
		"""Run the agent from its input until it ends, suspends or stops."""
		...

	async def resume(self, agent: Agent, done: dict[str, Any]) -> Step:
		"""Resume a suspended agent. ``done`` maps each resume id to a marker
		that its task has ended; the task's outcome is read from the task."""
		...


@dataclass(frozen=True, slots=True)
class Collector:
	"""The cyclic collector's settings while a host runs.

	The first threshold rises to ``threshold`` (CPython's default is 700), and
	with ``freeze`` the objects alive once the first agents have started, or
	when a host that takes agents with ``submit`` starts, are moved out of the
	collector's reach. When the last host that froze ends, every frozen
	object is moved back, those frozen before it included (CPython 3.12 parks
	some of its own objects there): CPython cannot thaw only part of them, and
	reference cycles left frozen would never be freed. An application that
	keeps objects of its own frozen passes ``freeze=False``. The defaults were
	measured on CPython 3.12. ``threshold`` must be at least 1: CPython takes 0
	to turn automatic collection off, and collects at nearly every allocation
	below 0.
	"""

	threshold: int = 100_000
	freeze: bool = True

	def __post_init__(self) -> None:
		if self.threshold < 1:
			raise ValueError("a collector's threshold must be at least 1")


@dataclass(frozen=True, slots=True)
class Stagger:
	"""Start the first wave of agents, up to the host's cap, ``batch`` at a
	time, ``interval_s`` seconds apart. ``run`` and ``run_indexed`` use
	``Stagger()`` unless the host is given another stagger, or ``None``."""

	batch: int = 100
	interval_s: float = 0.5

	def __post_init__(self) -> None:
		if self.batch < 1 or self.interval_s < 0:
			raise ValueError("a stagger needs batch >= 1 and interval_s >= 0")


@dataclass(slots=True)
class AgentResult:
	"""How one agent's run ended. Its output goes to ``on_done``, not here.

	``error`` is the agent's own error. ``callback_error`` is the error
	``on_done`` raised for this agent, which also makes the agent ``failed``.
	``group`` is the group of slots the agent ran in: ``None`` for the
	default group. ``left``: the agent left the host, to resume in another
	process (``stop(leave=True)``); ``on_done`` does not receive it.
	``recorded``: the agent had ended in an earlier process, and its
	campaign's record gave this result; nothing ran. ``suspensions`` counts
	those of every process, in a campaign. ``model_calls`` counts the model
	requests its runner reported (``activity(MODEL_REQUEST)``, as
	``LoopRunner`` and a fleet report each request): of this run, or, in a
	campaign, of every run and process, as its record keeps them
	(``AgentRecord.model_calls``).

	A run that another agent called carries its lineage, from the call that
	started it (``flowgentic.tools.Incoming``): ``caller``, the caller's run
	id; ``callee``, the agent id the call named, the run's logical agent, as
	distinct from its own ``id``; ``conversation``, the conversation the
	call's message continues, if any; ``hops``, the call's hop count, the
	calls before it in its chain; and ``call_key``, the call's key, the
	message's id. They are named as in the caller's call record
	(``AgentCallRecord``), whose ``caller``, ``callee``, ``hops`` and
	``info.key`` they match, so that the record and the run it started join
	on the key, even for two calls of one caller to one agent. Each is
	``None`` when the transport carried none: a called run has a ``callee``
	when its transport names the agent it called (``Incoming.agent_id``), as
	``InProcessAgents`` does. A run that no call started has ``None`` for
	each, and 0 hops, as has a run that such a run called directly: only the
	second has a ``callee``.
	"""

	id: str
	status: str = "pending"  # done, failed, interrupted, cancelled or left
	error: str | None = None
	t_start: float = 0.0
	t_end: float = 0.0
	suspensions: int = 0
	interrupts: tuple[Any, ...] = ()
	callback_error: str | None = None
	group: str | None = None
	recorded: bool = False
	model_calls: int = 0
	caller: str | None = None
	callee: str | None = None
	conversation: str | None = None
	hops: int = 0
	call_key: str | None = None


def _lineage(result: AgentResult, came: Incoming | None) -> None:
	"""Copy into ``result`` the lineage of the call that started its run, if
	one did. ``came`` is the call in the run's context, which an agent that a
	called run submits inherits: only the run the call started takes its
	lineage."""
	if came is not None and came._started(result.id):
		result.caller, result.callee = came.caller, came.agent_id
		result.conversation, result.hops = came.conversation, came.hops
		result.call_key = came.key


def _lineage_attributes(result: AgentResult) -> dict[str, Any]:
	"""A called run's lineage, as its ``invoke_agent`` span's attributes:
	those that are set, and the hop count with them. None for a run that no
	call started."""
	attributes = {
		_telemetry.AGENT_CALLER: result.caller,
		_telemetry.GEN_AI_AGENT_NAME: result.callee,
		_telemetry.GEN_AI_CONVERSATION_ID: result.conversation,
		_telemetry.AGENT_CALL_KEY: result.call_key,
	}
	attributes = {k: v for k, v in attributes.items() if v is not None}
	if attributes or result.hops:
		attributes[_telemetry.AGENT_HOPS] = result.hops
	return attributes


@dataclass(frozen=True, slots=True)
class Slots:
	"""A group's slots and its agents, as ``AgentHost.slots`` reads them.

	``live`` agents hold a slot: working, or suspended while they keep it; there
	are at most ``cap``. ``suspended`` agents gave back their slots and wait on
	their tasks, and ``resuming`` ones, whose tasks have ended, wait for a slot
	to resume in: both stay 0 unless the host has ``count_suspended=False``.
	``waiting`` agents have not started yet. Each agent counts in one of them
	at a time: a resuming agent given a slot is ``live`` from then on.
	"""

	cap: int
	live: int
	suspended: int
	resuming: int
	waiting: int


@dataclass(slots=True)
class HostReport:
	"""What a run did, and what it cost the process."""

	agents: list[AgentResult]
	states: dict
	loop_lag: dict
	collector: dict
	wall_s: float
	errors: dict[str, int] = field(default_factory=dict)
	outcomes: dict[str, int] = field(default_factory=dict)

	@property
	def finished(self) -> int:
		if self.outcomes:
			return self.outcomes.get("done", 0)
		return sum(1 for a in self.agents if a.status == "done")


class QueueFull(Exception):  # noqa: N818  # as asyncio.QueueFull
	"""``AgentHost.submit`` refused an agent: its group holds its cap plus
	``max_queued`` agents already, live or waiting to start
	(``max_live_agents + max_queued`` for the default group). A server answers
	"busy, retry later" rather than pile the work up."""


class _Submitted:
	"""An agent given to ``submit``: its future, the context it runs in and its
	group, and its task and result once it starts. ``agent`` is ``None`` once it
	is withdrawn."""

	__slots__ = ("agent", "context", "future", "group", "result", "task")

	def __init__(
		self,
		agent: Agent,
		future: asyncio.Future,
		context: contextvars.Context,
		group: _Group,
	) -> None:
		self.agent: Agent | None = agent
		self.future = future
		self.context: contextvars.Context | None = context
		self.group = group
		self.result: AgentResult | None = None
		self.task: asyncio.Task | None = None


class _Group:
	"""One group of a period's slots: its cap, the agents submitted to it that
	wait to start, and how many of its agents hold a slot or gave theirs back."""

	__slots__ = (
		"admitted",
		"cap",
		"last_admit",
		"live",
		"name",
		"queue",
		"resumers",
		"resuming",
		"suspended",
	)

	def __init__(self, name: str | None, cap: int) -> None:
		self.name = name
		self.cap = cap
		# Submitted agents waiting to start, by id, in the order they came: one
		# withdrawn leaves at once.
		self.queue: OrderedDict[str, _Submitted] = OrderedDict()
		self.live = 0  # agents that hold a slot, suspended ones that kept it too
		self.suspended = 0  # agents that gave back their slot, their tasks running
		self.resuming = 0  # agents whose tasks have ended, waiting for a slot
		# The resuming agents' turns, by task, in the order their tasks ended: a
		# slot that frees passes to the first, through its future, before any
		# agent starts. One cancelled leaves at once.
		self.resumers: OrderedDict[asyncio.Task, asyncio.Future] = OrderedDict()
		self.admitted = 0  # agents started, for the stagger
		self.last_admit = 0.0


def _whole(value: object, what: str) -> int:
	"""``value`` as an ``int``: any integer type, ``numpy``'s too, but not a
	``bool``, a float or a string."""
	if not isinstance(value, bool):
		try:
			return operator.index(value)
		except TypeError:
			pass
	raise TypeError(f"{what} is a whole number, not {value!r}")


def _checked_groups(groups: Mapping[str, int] | None) -> dict[str, int]:
	"""``groups`` as a dict, once its names and caps are checked."""
	if groups is None:
		return {}
	# A dict first: an ABC's first isinstance check frees objects of its caches,
	# which a frozen generation may hold.
	if not isinstance(groups, dict) and not isinstance(groups, Mapping):
		raise TypeError(
			f"groups maps each group's name to its cap, as a dict, not {groups!r}"
		)
	out: dict[str, int] = {}
	for name, cap in groups.items():
		if not isinstance(name, str):
			raise TypeError(f"a group's name is a string, not {name!r}")
		if not name:
			raise ValueError("a group's name must not be empty")
		n = _whole(cap, f"group {name!r}'s cap")
		if n < 1:
			raise ValueError(f"group {name!r} needs at least 1 slot, not {n}")
		out[name] = n
	return out


def _checked_bound(count_suspended: bool, max_suspended: int | None) -> int | None:
	"""``max_suspended``, once checked against ``count_suspended``."""
	if max_suspended is None:
		return None
	if count_suspended:
		raise ValueError(
			"max_suspended bounds the suspended agents that give back their "
			"slots: it needs count_suspended=False"
		)
	n = _whole(max_suspended, "max_suspended")
	if n < 0:
		raise ValueError("max_suspended must be None or at least 0")
	return n


# Where a period's agents come from: run's list, run_indexed's range, submit.
_RUN, _INDEXED, _SERVED = "run", "indexed", "served"
# AgentHost's default stagger: Stagger() for run and run_indexed, none for a
# started host.
_BY_MODE = "by_mode"


class _Session:
	"""One period of a host's work: from ``start``, or ``run``, to its end."""

	__slots__ = (
		"bounded",
		"closed",
		"collect",
		"default",
		"dispatcher",
		"dispatching",
		"draining",
		"ended",
		"ending",
		"errors",
		"finished",
		"freeze",
		"groups",
		"handles",
		"ids",
		"lag",
		"leaving",
		"left",
		"loop",
		"mode",
		"named",
		"outcomes",
		"owner",
		"pauses",
		"report",
		"results",
		"source",
		"stagger",
		"stopping",
		"t0",
		"tasks",
		"token",
		"unslotted",
		"wake",
	)

	def __init__(
		self,
		loop: asyncio.AbstractEventLoop,
		mode: str,
		source: Iterator[Agent] | None,
		count: int,
		cap: int,
		groups: Mapping[str, int],
	) -> None:
		self.loop = loop
		self.mode = mode
		self.stagger: Stagger | None = None  # the host's, for this mode
		# run's and run_indexed's agents, taken as slots free, and how many are left
		self.source = source
		self.left = count
		# The default group, whose agents run takes too, and the named ones.
		self.default = _Group(None, cap)
		self.named = tuple(_Group(name, n) for name, n in groups.items())
		self.groups: dict[str | None, _Group] = {None: self.default}
		self.groups.update((g.name, g) for g in self.named)
		# The agents' tasks that hold no slot: suspended, or waiting to resume.
		self.unslotted: set[asyncio.Task] = set()
		self.bounded = False  # max_suspended has made an agent keep its slot
		# The ids of the agents live or waiting, in every group.
		self.ids: set[str] = set()
		# The live agents' tasks, each with its result, or its submission; and
		# each started one's record in flowgentic._agents, to mark it leaving.
		self.tasks: dict[asyncio.Task, AgentResult | _Submitted] = {}
		self.handles: dict[asyncio.Task, _agents._Agent] = {}
		self.leaving = False  # stop(leave=True): the agents leave, not end
		self.ending = False  # stop(drain=False): the agents end, as cancelled
		self.results: list[AgentResult] = []  # run's, one per agent started
		self.outcomes: Counter[str] = Counter()
		self.errors: Counter[str] = Counter()
		# Set when a slot frees, an agent comes, or the host closes.
		self.wake = asyncio.Event()
		self.closed = mode != _SERVED  # submit refuses agents
		self.stopping = False
		# stop(drain=True) waits: submit takes agents from this period's agents
		# still, so that one that delegates to another ends as it would have.
		self.draining = False
		self.dispatching = True
		self.ended = False
		# Every agent has ended, or the error that stops the host.
		self.finished: asyncio.Future = loop.create_future()
		self.report: asyncio.Future = loop.create_future()  # for a second stop
		self.freeze: dict | None = None
		self.token: object | None = None
		self.lag = LoopLag()
		self.pauses = CollectorPauses()
		self.t0 = 0.0
		self.dispatcher: asyncio.Task | None = None
		self.collect: Callable[[asyncio.Task], None] | None = None
		# What this period's agents carry, so that the host knows its own.
		self.owner = object()

	def waiting(self) -> bool:
		"""Whether an agent waits to start, in any group."""
		return bool(self.left or self.default.queue) or any(g.queue for g in self.named)


# CPython shares its thresholds and permanent generation across event loops.
_collector_lock = threading.RLock()
_thresholds: dict[object, int] = {}
_original_thresholds: tuple[int, int, int]
_freeze_owners: set[object] = set()
_frozen_before = 0  # the permanent generation's size when the first owner froze


class AgentHost:
	"""Runs agents through ``runner``; see the module's docstring.

	``stagger`` is ``"by_mode"`` by default: ``run`` and ``run_indexed``
	stagger their first wave with ``Stagger()``, and a started host starts
	each agent as it comes. A ``Stagger`` given applies in every mode, and
	``None`` starts every agent as it comes in every mode. ``host.stagger``
	holds what was given; each run, or each ``start``, reads it as it begins.

	``max_live_agents`` is the default group's cap. ``groups`` names more
	groups of slots, each with its cap: ``submit(agent, group=name)`` gives an
	agent to one, and its agents never wait for another group's slots. Each
	group's agents start in the order they came; the stagger is the default
	group's alone. ``host.groups`` holds the groups given; each run, or each
	``start``, reads it as it begins.

	``count_suspended`` is ``True`` by default: a suspended agent keeps its
	slot. With ``False``, it gives the slot back while its tasks run, and
	takes its group's next free slot once they have ended, before any agent
	starts. ``max_suspended`` bounds the agents of every group that hold no
	slot at once, those waiting to resume included; past it, an agent that
	suspends keeps its slot, and the host logs a warning, once each run or
	``start``. ``None``, the default, sets no bound. Both are read as each
	agent suspends, and checked as each run, or each ``start``, begins.
	"""

	def __init__(
		self,
		runner: Runner,
		*,
		max_live_agents: int = 5_000,
		stagger: Stagger | Literal["by_mode"] | None = "by_mode",
		collector: Collector | None = Collector(),
		on_done: Callable[[AgentResult, Any], None] | None = None,
		states: AgentStates | None = None,
		max_queued: int | None = None,
		groups: Mapping[str, int] | None = None,
		count_suspended: bool = True,
		max_suspended: int | None = None,
		campaign: Campaign | None = None,
	) -> None:
		if max_queued is not None and max_queued < 0:
			raise ValueError("max_queued must be None or at least 0")
		self._session: _Session | None = None
		self.runner = runner
		self.max_live_agents = max_live_agents
		self.stagger = stagger
		self._stagger_for(_RUN)  # refuses anything but a Stagger, "by_mode" or None
		self.collector = collector
		self.on_done = on_done
		# the application may pass its own, to sample it while agents run
		self.states = states if states is not None else AgentStates()
		self.max_queued = max_queued
		self.groups = _checked_groups(groups)
		self.count_suspended = count_suspended
		self.max_suspended = _checked_bound(count_suspended, max_suspended)
		self.campaign = campaign

	@property
	def max_live_agents(self) -> int:
		"""The default group's cap on live agents. A running host applies a
		new one at once, and takes it only on its event loop (``RuntimeError``
		from another thread). Raised, its new slots go to the agents waiting
		to resume, then to those waiting to start; lowered, it ends no live
		agent."""
		return self._max_live_agents

	@max_live_agents.setter
	def max_live_agents(self, value: int) -> None:
		if value < 1:
			raise ValueError("max_live_agents must be at least 1")
		# A subclass may set it before AgentHost.__init__ runs.
		s = getattr(self, "_session", None)
		if s is not None:
			try:
				loop = asyncio.get_running_loop()
			except RuntimeError:
				loop = None
			if loop is not s.loop:
				raise RuntimeError(
					"set max_live_agents on the event loop the host runs on"
				)
		self._max_live_agents = value
		if s is not None:
			g = s.default
			g.cap = value
			# Resuming agents take a free slot before any agent starts.
			while g.live < g.cap and g.resumers:
				_, turn = g.resumers.popitem(last=False)
				g.resuming -= 1
				if not turn.done():  # one cancelled may still be there
					g.live += 1
					turn.set_result(None)
			s.wake.set()

	async def run(self, agents: Iterable[Agent]) -> HostReport:
		"""Run every agent to its end, and report."""
		work = list(agents)
		if len({a.id for a in work}) != len(work):
			raise ValueError("agent ids must be unique within a run")
		await self._open_campaign()
		session = self._open(_RUN, iter(work), len(work), (a.id for a in work))
		return await self._close(session, drain=True)

	async def run_indexed(
		self,
		indices: range,
		input_for: Callable[[int], Any],
		*,
		id_prefix: str = "",
	) -> HostReport:
		"""Run a range of unique IDs with inputs built on admission.

		The agent ID is the prefix followed by its decimal index. The report
		keeps aggregate outcomes; on_done receives each individual result.
		Only admitted agents have a per-ID state entry in this mode.
		"""
		if not isinstance(indices, range):
			raise TypeError("indices must be a range")
		agents = (Agent(f"{id_prefix}{i}", input_for(i)) for i in indices)
		await self._open_campaign()
		session = self._open(_INDEXED, agents, len(indices))
		return await self._close(session, drain=True)

	# --- agents on demand --------------------------------------------------------

	async def start(self) -> None:
		"""Start taking agents one at a time, with ``submit``, until ``stop``.

		The host tunes the collector, starts its probes, and begins its
		accounting period, as ``run`` does. It freezes the objects alive now,
		after the full collection it starts with, so that no agent's request
		waits for the freeze; ``run`` freezes once its first wave has started.
		It runs one period at a time: ``start``, ``run`` or ``run_indexed``
		while it runs raise ``RuntimeError``. ``async with host:`` starts it and
		stops it at the block's end, so an error between the two cannot leave
		the collector tuned. A host with a campaign opens it first, unless this
		process has."""
		if self._session is not None:
			raise RuntimeError("this host is running already")
		await self._open_campaign()
		self._open(_SERVED, None, 0)

	async def _open_campaign(self) -> None:
		if self.campaign is not None and not self.campaign.opened:
			await self.campaign.open()
		kept = getattr(getattr(self.runner, "runtime", None), "campaign", None)
		if self.campaign is not None and kept is not None and kept is not self.campaign:
			log.warning(
				"the runner's ToolRuntime has a Campaign object other than the "
				"host's: give both the same one, so that the runtime keeps tasks "
				"under the epoch the host opened, and the agents' calls are keyed "
				"by the campaign's tokens"
			)

	async def __aenter__(self) -> AgentHost:
		"""``start`` the host."""
		await self.start()
		return self

	async def __aexit__(
		self,
		exc_type: type[BaseException] | None,
		exc: BaseException | None,
		tb: TracebackType | None,
	) -> None:
		"""``stop`` the host, if the block has not: draining it, or, when the
		block raised, cancelling its agents (``stop(drain=False)``); with a
		campaign, making them leave (``stop(leave=True)``), so that the next
		allocation resumes them."""
		s = self._session
		if s is not None and s.mode == _SERVED:
			if exc_type is not None and self.campaign is not None:
				await self.stop(leave=True)
			else:
				await self.stop(drain=exc_type is None)

	def submit(
		self, agent: Agent, *, group: str | None = None
	) -> asyncio.Future[tuple[AgentResult, Any]]:
		"""Give the started host one more agent, and return at once.

		The future resolves to ``(result, output)``, what ``on_done``
		receives, when the agent ends, whether it finished, failed, was
		interrupted or was cancelled: an agent's error is in ``result.error``,
		never raised. The agent starts as soon as a slot of its ``group`` is
		free (``None``, the default group, or one named in ``groups``), after
		the agents submitted to that group before it. It runs in a copy of the
		caller's context, as a task ``asyncio.create_task`` makes there.

		Cancelling the future cancels the agent: one still waiting never
		starts, and one live ends as ``cancelled``. Call ``submit`` on the
		host's event loop. It raises ``RuntimeError`` before ``start`` and once
		``stop`` is called, ``ValueError`` for a group the host does not have,
		or if an agent with the same id is live or waiting in any group (an id
		may be used again once its agent has ended), and ``QueueFull`` when
		``max_queued`` agents already wait for a slot of the group.
		While ``stop()`` drains, the host's own agents may still submit, so
		that an agent that delegates to another ends as it would have."""
		s = self._session
		if s is None:
			raise RuntimeError("this host is not running: await host.start() first")
		if s.closed:
			if s.mode != _SERVED:
				raise RuntimeError(
					"this host runs a fixed set of agents (run or run_indexed)"
				)
			if not (s.draining and _agents.agent_of(s.owner) is not None):
				raise RuntimeError(
					"this host is stopping"
					if s.stopping
					else "this host's own task has ended: stop the host"
				)
		loop = asyncio.get_running_loop()
		if loop is not s.loop:
			raise RuntimeError("submit agents on the event loop the host runs on")
		g = s.groups.get(group)
		if g is None:
			raise ValueError(f"this host has no group {group!r}")
		if agent.id in s.ids:
			raise ValueError(
				f"agent {agent.id!r} is live or waiting in this host already"
			)
		if (
			self.max_queued is not None
			and len(g.queue) + g.live >= g.cap + self.max_queued
		):
			raise QueueFull(
				f"{g.live} agents live and {len(g.queue)} waiting: the host holds "
				f"at most max_live_agents + max_queued = {g.cap + self.max_queued}"
				if g is s.default
				else f"{g.live} agents live and {len(g.queue)} waiting in group "
				f"{g.name!r}: it holds at most its {g.cap} slots + max_queued = "
				f"{g.cap + self.max_queued}"
			)
		future = loop.create_future()
		entry = _Submitted(agent, future, contextvars.copy_context(), g)
		future.add_done_callback(partial(self._cancelled, s, entry))
		g.queue[agent.id] = entry
		s.ids.add(agent.id)
		self.states.add(agent.id)
		s.wake.set()
		return future

	def cancel(self, agent_id: str) -> bool:
		"""Cancel a submitted agent by its id, as its caller would by cancelling
		its future: one waiting never starts, and one live ends as
		``cancelled``, which a campaign records as its end. Whether the host
		held an agent of that id. Call it on the host's event loop. Agents of
		``run`` and ``run_indexed`` have no future, and are not cancelled."""
		s = self._session
		if s is None or agent_id not in s.ids:
			return False
		for g in s.groups.values():
			entry = g.queue.get(agent_id)
			if entry is not None:
				return entry.future.cancel()
		for held in s.tasks.values():
			if type(held) is _Submitted and held.agent is not None:
				if held.agent.id == agent_id:
					return held.future.cancel()
		return False

	@property
	def running(self) -> bool:
		"""Whether the host runs: from ``start``, or ``run``, to the end of
		``stop``, or of ``run``."""
		return self._session is not None

	def holds(self, agent_id: str | None = None) -> bool:
		"""Whether the host holds the agent of ``agent_id``, live or waiting for
		a slot, its future not yet resolved; with no id, whether it holds
		any. Submitted agents only: not those of ``run`` and
		``run_indexed``."""
		s = self._session
		if s is None:
			return False
		return bool(s.ids) if agent_id is None else agent_id in s.ids

	def slots(self, group: str | None = None) -> Slots:
		"""``group``'s slots now: ``None`` for the default group, whose cap is
		``max_live_agents``, or a group named in ``groups``. Its agents live,
		suspended with no slot, waiting to resume, and waiting to start: those
		of ``run`` and ``run_indexed`` not started yet too. All but ``cap`` are
		0 while the host does not run. Read on the host's event loop, the
		counts agree with one another; read from another thread, each is a
		recent value. ``ValueError`` for a group the host does not have."""
		s = self._session
		if s is None:
			cap = self.max_live_agents if group is None else self.groups.get(group)
			if cap is None:
				raise ValueError(f"this host has no group {group!r}")
			return Slots(cap, 0, 0, 0, 0)
		g = s.groups.get(group)
		if g is None:
			raise ValueError(f"this host has no group {group!r}")
		waiting = len(g.queue) + (s.left if g is s.default else 0)
		return Slots(g.cap, g.live, g.suspended, g.resuming, waiting)

	async def stop(self, *, drain: bool = True, leave: bool = False) -> HostReport:
		"""Stop taking agents, end the host, and report.

		With ``drain``, every agent live or waiting runs to its end first; the
		host's own agents may still submit meanwhile. Without, each live agent
		ends as ``cancelled``, as when ``run`` is cancelled, and each waiting
		one never starts: its future resolves to a ``cancelled`` result with no
		start time, ``on_done`` does not receive it, and ``outcomes`` counts
		it as ``cancelled``. ``stop(drain=False)`` while a ``stop()`` drains
		cancels what is left; both return the same report. Cancelling ``stop``
		ends the host as cancelling ``run`` does.

		With ``leave``, which drains nothing, each live agent leaves instead
		of ending: it stops as a cancel would stop it, but as ``left``, its
		runner keeps its saved state and its tasks run on, so that it can
		resume in another process; ``on_done`` does not receive it, and a
		campaign's record keeps its last suspension. Only the tasks it waits on
		that their order has not admitted yet are withdrawn, as when a wait is
		cancelled: they run in the process it resumes in. Each waiting agent
		is withdrawn as ``left``. An agent whose caller cancelled its future
		ends as ``cancelled`` all the same. ``stop(leave=True)`` while a
		``stop()`` drains makes what is left leave.

		``stop`` ends what ``start`` began: while ``run`` or ``run_indexed``
		runs, it raises ``RuntimeError``, as it does in one of the host's own
		agents, which would wait for its own end. ``stop(leave=True)`` is the
		exception: from outside the host's agents, it makes the agents of
		``run`` and ``run_indexed`` leave, as before the end of an allocation.
		Those not started yet never start, and ``run`` returns the report, as
		``stop`` does."""
		s = self._session
		if s is None:
			raise RuntimeError("this host is not running")
		if s.mode != _SERVED and not leave:
			raise RuntimeError(
				"this host runs a fixed set of agents: run returns once they have "
				"ended, and cancelling it cancels them"
			)
		agent = _agents.agent_of(s.owner)
		if agent is not None and not agent.finished:
			# In one of its agents, or a task one started: it would wait for
			# the agent's end, and the agent, maybe, for it.
			raise RuntimeError("an agent cannot stop the host it runs in")
		if leave:
			drain = False
			self._mark_leaving(s)
		elif not drain:
			self._mark_ending(s)
		if s.stopping:
			if not drain:
				self._cancel_all(s)
			return await asyncio.shield(s.report)
		return await self._close(s, drain)

	# --- a period of work: from start, or run, to the report -------------------------

	def _open(
		self,
		mode: str,
		source: Iterator[Agent] | None,
		count: int,
		ids: Iterable[str] = (),
	) -> _Session:
		if self._session is not None:
			raise RuntimeError("this host is running already")
		stagger = self._stagger_for(mode)
		groups = _checked_groups(self.groups)
		# Read as each agent suspends; checked here, if set since __init__.
		_checked_bound(self.count_suspended, self.max_suspended)
		loop = asyncio.get_running_loop()
		if mode == _INDEXED:
			self.states._begin_run((), pending=count)
		else:
			self.states._begin_run(ids)
		_agents.begin_host_run()
		s = _Session(loop, mode, source, count, self.max_live_agents, groups)
		s.stagger = stagger
		s.collect = partial(self._collect, s)
		# A server freezes now, before its first request, not inside it. What
		# its first agents create later is not frozen; the threshold holds.
		s.token, s.freeze = self._collector_start(freeze=mode == _SERVED)
		s.lag.start()
		s.pauses.start()
		s.t0 = time.monotonic()
		s.dispatcher = loop.create_task(self._dispatch(s), name="flowgentic-host")
		# A callback, not the task's own finally: a task cancelled before its
		# first step never runs its body.
		s.dispatcher.add_done_callback(partial(self._dispatched, s))
		self._session = s
		return s

	def _stagger_for(self, mode: str) -> Stagger | None:
		"""The stagger a period in ``mode`` starts its first wave with."""
		stagger = self.stagger
		if isinstance(stagger, Stagger) or stagger is None:
			return stagger
		if stagger == _BY_MODE:
			return None if mode == _SERVED else Stagger()
		raise TypeError(
			f'stagger must be a Stagger, "by_mode" or None, not {stagger!r}'
		)

	async def _close(self, s: _Session, drain: bool) -> HostReport:
		s.stopping = s.closed = True
		# Only while the host's own task runs, to start what its agents submit.
		s.draining = drain and s.mode == _SERVED and s.dispatching
		s.wake.set()
		if not drain:
			self._cancel_all(s)
		try:
			await s.finished
			if self.campaign is not None:
				await self.campaign.flush()
		except BaseException:
			# Cancelled, or an error that stops the host: end every agent and the
			# host, then raise. A campaign's agents leave: the next allocation
			# resumes them.
			try:
				self._stop_all(s)
				await asyncio.gather(s.dispatcher, *s.tasks, return_exceptions=True)
			finally:
				self._end(s)
			raise
		return self._end(s)

	async def _dispatch(self, s: _Session) -> None:
		"""Start the agents of each group in the order they came, as its slots
		free; stagger the default group's first wave, if the period has a
		stagger, and, for ``run`` and ``run_indexed``, freeze once it has
		started (a started host froze in ``start``). The other groups' agents
		start as they come, during the stagger's pauses too."""
		g = s.default
		# The first wave's size. The cap itself, g.cap, is read as each agent
		# starts, so that a change while the host runs applies to the next.
		cap = g.cap
		named = s.named
		# Without a stagger, no batch boundary: no sleep, not even sleep(0).
		batch = s.stagger.batch if s.stagger is not None else 0
		interval = s.stagger.interval_s if s.stagger is not None else 0.0
		loop = s.loop
		try:
			while True:
				while True:
					if named:
						self._start_named(s)
					if g.live < g.cap and (s.left or g.queue):
						break
					# While a stop drains, a live agent may still submit one.
					if s.closed and not s.waiting() and not (s.draining and s.tasks):
						return
					s.wake.clear()
					await s.wake.wait()
				i = g.admitted
				if batch and i and i < cap and i % batch == 0:
					# The first wave starts batch at a time, interval_s apart.
					due = g.last_admit + interval
					if named:
						await self._pause(s, due)
					else:
						await asyncio.sleep(max(0.0, due - loop.time()))
					# A resuming agent may have taken the slot meanwhile.
					if g.live >= g.cap or not (s.left or g.queue):
						continue
				if s.left:
					s.left -= 1
					agent = next(s.source)
					entry = context = None
				else:
					_, entry = g.queue.popitem(last=False)
					if entry.future.cancelled():  # its callback has not run yet
						self._withdraw(s, entry)
						continue
					agent, context = entry.agent, entry.context
					entry.context = None
				self._admit(s, g, agent, entry, context)
				if s.freeze is None and (g.admitted >= cap or not s.waiting()):
					# The first wave has started: freeze what is alive now.
					await asyncio.sleep(0)
					s.freeze = self._collector_started(s.token, s.t0)
		except asyncio.CancelledError:
			raise
		except BaseException as exc:  # as run_indexed's input_for may raise
			self._fail(s, exc)

	def _admit(
		self,
		s: _Session,
		g: _Group,
		agent: Agent,
		entry: _Submitted | None,
		context: contextvars.Context | None,
	) -> None:
		"""Start ``agent`` in a slot of ``g``."""
		result = AgentResult(agent.id, group=g.name)
		# From the context the agent will run in: its own, once submitted, or
		# this one, which its task copies.
		_lineage(result, _agents.incoming(context))
		if s.mode == _RUN:
			s.results.append(result)
		elif s.mode == _INDEXED:
			self.states._admit(agent.id)
		# Before the task: an eager task may suspend, and give the slot back,
		# before create_task returns.
		g.live += 1
		task = s.loop.create_task(self._run_agent(s, g, agent, result), context=context)
		if entry is None:
			s.tasks[task] = result
		else:
			entry.task, entry.result = task, result
			s.tasks[task] = entry
		task.add_done_callback(s.collect)
		g.admitted += 1
		g.last_admit = s.loop.time()

	def _start_named(self, s: _Session) -> None:
		"""Start what the named groups' free slots can take."""
		for g in s.named:
			queue = g.queue
			while queue and g.live < g.cap:
				_, entry = queue.popitem(last=False)
				if entry.future.cancelled():  # its callback has not run yet
					self._withdraw(s, entry)
					continue
				agent, context = entry.agent, entry.context
				entry.context = None
				self._admit(s, g, agent, entry, context)

	async def _pause(self, s: _Session, due: float) -> None:
		"""The default group's stagger, until ``due``, while the named groups'
		agents start as they come."""
		while True:
			self._start_named(s)
			delay = due - s.loop.time()
			if delay <= 0:
				await asyncio.sleep(0)  # as the stagger's sleep yields, due or not
				return
			s.wake.clear()
			try:
				async with asyncio.timeout(delay):
					await s.wake.wait()
			except TimeoutError:
				return

	def _release(self, s: _Session, g: _Group) -> None:
		"""A slot of ``g`` frees: it passes to the agent that has waited longest
		to resume, if one waits, or is free for the next agent to start. While
		more agents are live than a lowered cap, it is not passed on."""
		resumers = g.resumers
		while resumers and g.live <= g.cap:
			_, turn = resumers.popitem(last=False)
			g.resuming -= 1  # live from now on, with the slot it is given
			if not turn.done():  # one cancelled may still be there
				turn.set_result(None)
				return
		g.live -= 1
		s.wake.set()

	async def _slot(self, s: _Session, g: _Group, task: asyncio.Task) -> None:
		"""Take a slot of ``g`` for ``task``'s agent, which resumes: one free
		now, or the next that frees, before any agent starts; it counts as
		resuming meanwhile. Cancelled once given a slot, the agent keeps it
		until it ends."""
		if g.live < g.cap:  # then no agent waits to resume: it would hold it
			g.live += 1
		else:
			turn = s.loop.create_future()
			g.resumers[task] = turn
			g.resuming += 1
			try:
				await turn
			except BaseException:
				if turn.done() and not turn.cancelled():
					s.unslotted.discard(task)  # given the slot: _collect frees it
				elif g.resumers.pop(task, None) is not None:
					g.resuming -= 1  # unless _release has dropped its turn already
				raise
		s.unslotted.discard(task)

	def _dispatched(self, s: _Session, _task: asyncio.Task) -> None:
		"""The host's own task has ended: no agent will start any more. If it
		ended early, as when cancelled from outside, the host closes and
		withdraws the waiting agents, so that their futures end; the live ones
		run on to their ends."""
		s.dispatching = False
		s.draining = False
		if not s.ended and (not s.closed or s.waiting()):
			log.warning(
				"the agent host's own task ended before the host was stopped: "
				"it starts no more agents"
			)
			s.closed = True
			s.left = 0
			self._withdraw_waiting(s)
		if not s.tasks and not s.finished.done():
			s.finished.set_result(None)

	def _collect(self, s: _Session, task: asyncio.Task) -> None:
		"""An agent's task has ended: count the agent, free its slot and its id,
		then resolve its future, so that its caller finds both free."""
		if s.ended:
			return
		# One callback for every agent, not an object each for the collector to
		# track: a run's heap is large, and its scans grow with what is tracked.
		held = s.tasks.pop(task)
		if type(held) is _Submitted:
			result, future, g = held.result, held.future, held.group
		else:
			result, future, g = held, None, s.default
		if task in s.unslotted:  # it ended with no slot: suspended, or resuming
			s.unslotted.discard(task)
		else:
			self._release(s, g)
		agent_id = result.id
		output: Any = None
		exc: BaseException | None = None
		s.handles.pop(task, None)
		if task.cancelled():  # by this host, or from outside
			leaves = self._leaves(s, future is not None and future.cancelled())
			if result.status == "pending" and s.mode != _RUN:
				# Cancelled before its first step: it never started. Agents of
				# run stay pending, as when run is cancelled.
				result.status = "left" if leaves else "cancelled"
				self.states.enter(agent_id, AgentState.DONE)
				if result.status == "cancelled" and type(held) is _Submitted:
					self._record_cancel(held.agent, result)
			left = result.status == "left" or (result.status == "pending" and leaves)
			s.outcomes["left" if left else "cancelled"] += 1
		elif (exc := task.exception()) is not None:
			# Neither an Exception nor the host's cancellation: it stops the host.
			self._fail(s, exc)
		else:
			output = task.result()
			s.outcomes[result.status] += 1
			error = result.error or result.callback_error
			if result.status == "failed" and error:
				s.errors[error.split(":", 1)[0]] += 1
		if s.mode != _RUN:
			# Nothing is kept of an agent that ended; its id may be used again.
			self.states._retire(agent_id)
			s.ids.discard(agent_id)
		s.wake.set()
		if future is not None and not future.done():
			if exc is None:
				future.set_result((result, output))
			else:
				future.set_exception(exc)
		if not s.tasks and not s.dispatching and not s.finished.done():
			s.finished.set_result(None)

	def _fail(self, s: _Session, exc: BaseException) -> None:
		if not s.finished.done():
			s.finished.set_exception(exc)
		self._stop_all(s)

	def _stop_all(self, s: _Session) -> None:
		"""Stop every agent as the host fails or is cancelled from outside: in
		a campaign they leave, since nothing asked to end them, and the next
		allocation resumes them; without one they are cancelled."""
		if self.campaign is not None:
			self._mark_leaving(s)
		self._cancel_all(s)

	def _mark_leaving(self, s: _Session) -> None:
		"""Make the live agents leave, rather than end, when they are cancelled;
		and the waiting ones, when they are withdrawn. Not those whose callers
		cancelled their futures: they end as ``cancelled``."""
		s.leaving = True
		s.ending = False
		for task, handle in s.handles.items():
			if not _by_caller(s.tasks.get(task)):
				handle.leaving = True

	def _leaves(self, s: _Session, by_caller: bool) -> bool:
		"""Whether a cancel makes an agent leave rather than end: when the host
		leaves, and, in a campaign, unless the cancel is an explicit one
		(``stop(drain=False)``, or its caller's, ``by_caller``). One nothing
		asked for, as when ``asyncio.run`` ends with the host running, must
		not end a campaign's agent."""
		if by_caller:
			return False
		return s.leaving or (self.campaign is not None and not s.ending)

	def _record_cancel(self, agent: Agent, result: AgentResult) -> None:
		"""Record, in a campaign, the end of an agent cancelled before it ran,
		by its caller or by ``stop(drain=False)``: it is not run again. The
		write lands on its own; the host's end waits for it (``flush``)."""
		if self.campaign is not None:
			write = self.campaign.ended(agent, result, None, ran=False)
			write.add_done_callback(partial(self._noted, agent.id))

	def _noted(self, agent_id: str, write: asyncio.Future) -> None:
		if not write.cancelled() and (exc := write.exception()) is not None:
			log.warning(
				"could not write agent %s's record in campaign %s (%s: %s)",
				agent_id,
				self.campaign.name,
				type(exc).__name__,
				exc,
			)

	def _mark_ending(self, s: _Session) -> None:
		"""Make the live agents end as ``cancelled`` when they are cancelled,
		a campaign's too: ``stop(drain=False)`` asked for it."""
		s.leaving = False
		s.ending = True
		for handle in s.handles.values():
			handle.leaving = False

	def _cancel_all(self, s: _Session) -> None:
		"""Cancel the live agents and withdraw the waiting ones. Agents of
		``run`` not started yet stay pending, as when ``run`` is cancelled."""
		s.closed = True
		s.draining = False
		s.left = 0
		if s.dispatcher is not None:
			s.dispatcher.cancel()
		self._withdraw_waiting(s)
		for task in s.tasks:
			task.cancel()
		s.wake.set()

	def _withdraw_waiting(self, s: _Session) -> None:
		for g in s.groups.values():
			queue = g.queue
			while queue:
				_, entry = queue.popitem(last=False)
				self._withdraw(s, entry)

	def _withdraw(
		self, s: _Session, entry: _Submitted, status: str | None = None
	) -> None:
		"""End a submitted agent that never started, as ``cancelled``, or as
		``left`` when a cancel makes agents leave (``_leaves``), unless
		``status`` says: it leaves its group's queue at once, with its future
		and its context. A campaign records a cancel: the agent is not run
		again."""
		agent, context = entry.agent, entry.context
		entry.agent = entry.context = None
		queue = entry.group.queue
		if queue.get(agent.id) is entry:
			del queue[agent.id]
		s.ids.discard(agent.id)
		self.states.enter(agent.id, AgentState.DONE)
		self.states._retire(agent.id)
		if status is None:
			left = self._leaves(s, entry.future.cancelled())
			status = "left" if left else "cancelled"
		s.outcomes[status] += 1
		result = AgentResult(agent.id, status=status, group=entry.group.name)
		if status == "cancelled":
			self._record_cancel(agent, result)
		if not entry.future.done():
			_lineage(result, _agents.incoming(context))
			entry.future.set_result((result, None))

	def _cancelled(
		self, s: _Session, entry: _Submitted, future: asyncio.Future
	) -> None:
		"""A submitted agent's future is done: if its caller cancelled it, cancel
		the agent. The host resolves every other."""
		if not future.cancelled() or s.ended:
			return
		if entry.task is not None:
			# Its caller ends it, even as the host's agents leave: it does not
			# leave, and a leave after this does not reach it.
			handle = s.handles.pop(entry.task, None)
			if handle is not None:
				handle.leaving = False
			entry.task.cancel()
		elif entry.agent is not None:
			self._withdraw(s, entry, "cancelled")

	def _end(self, s: _Session) -> HostReport:
		s.ended = True
		wall = time.monotonic() - s.t0
		try:
			s.lag.stop()
			s.pauses.stop()
			self._collector_end(s.token)
			report = HostReport(
				agents=s.results,
				outcomes=dict(s.outcomes),
				states=self.states.summary(),
				loop_lag=s.lag.summary(),
				collector={
					**s.pauses.summary(),
					"settings": (
						None
						if self.collector is None
						else {
							"threshold": self.collector.threshold,
							"freeze": self.collector.freeze,
						}
					),
					"freeze": s.freeze or {},
				},
				wall_s=round(wall, 3),
				errors=dict(s.errors),
			)
		finally:
			_agents.end_host_run()
			self.states._end_run()
			self._session = None
		if not s.report.done():
			s.report.set_result(report)
		s.collect = None  # it holds the session: a cycle the collector need not break
		return report

	async def _run_agent(
		self,
		s: _Session,
		g: _Group,
		agent: Agent,
		result: AgentResult,
	) -> Any:  # noqa: ANN401  # the agent's output, whatever its framework returns
		"""Run one agent to its end; its output. ``_collect`` counts it."""
		handle = _agents.set_current_agent(agent.id, self.states, s.owner)
		s.handles[asyncio.current_task()] = handle
		# Whether a cancel will make it leave rather than end (``_leaves``).
		if self._leaves(s, _by_caller(s.tasks.get(asyncio.current_task()))):
			handle.leaving = True
		handle.durable = self.campaign is not None
		handle.campaign = self.campaign
		states = self.states
		result.t_start = time.time()
		states.enter(agent.id, AgentState.WORKING)
		output: Any = None
		cancelled: asyncio.CancelledError | None = None
		campaign = self.campaign
		# Named for the operation only: the agent's id is in gen_ai.agent.id, and
		# a name per agent would make as many span names as agents.
		with _telemetry.tracer.start_as_current_span(
			_telemetry.INVOKE_AGENT,
			attributes={
				_telemetry.GEN_AI_OPERATION_NAME: _telemetry.INVOKE_AGENT,
				_telemetry.GEN_AI_AGENT_ID: agent.id,
				**_lineage_attributes(result),
			},
		) as span:
			# Whether the campaign's record, and the runner's state, were read:
			# an agent whose were not did not run, and its record stays.
			read = campaign is None
			calls = 0  # its model calls before this process, in a campaign
			try:
				record = None if campaign is None else await campaign.record(agent.id)
				if record is not None:
					calls = record.model_calls
				# Its campaign's bound counts the model calls of its earlier runs.
				handle.calls_before = calls
				if record is not None and record.ended:
					# It ended in an earlier process: nothing runs again.
					read = True
					output = _from_record(record, result)
				else:
					agent, resume = await self._resumes(agent, record, result)
					read = True
					if resume is None and record is not None and record.answers:
						raise RuntimeError(
							f"agent {agent.id} goes on from the answers to its "
							"interrupts, and its runner keeps no state to resume "
							"with them"
						)
					if campaign is not None:
						campaign.started(agent.id, resumed=resume is not None)
					if resume is not None:
						step = await self.runner.resume(agent, resume)
					else:
						step = await self.runner.start(agent)
					stalled, last = 0, None
					while isinstance(step, Suspended):
						result.suspensions += 1
						result.model_calls = calls + handle.model_calls
						if campaign is not None:
							await self._suspended(campaign, agent, step, result)
						done, waited = await self._wait(s, g, agent, handle, step)
						# A runner that suspends again on the same tasks, all ended,
						# makes no progress: resumed at once each time, it would
						# keep the event loop busy for good.
						keys = tuple(key for _, key in step.waits)
						stalled = 0 if waited or keys != last else stalled + 1
						last = keys
						if stalled >= _STALLS:
							raise RuntimeError(
								f"agent {agent.id} suspended {_STALLS} times in a row "
								f"on tasks that had already ended ({', '.join(keys)}): "
								"its runner makes no progress"
							)
						step = await self.runner.resume(agent, done)
					if isinstance(step, Interrupted):
						result.status = "interrupted"
						result.interrupts = step.interrupts
					else:
						result.status = "done"
						output = step.output
			except (Exception, asyncio.CancelledError) as exc:
				task = asyncio.current_task()
				if isinstance(exc, StateNotSaved) and campaign is not None:
					# Its last durable point stands: it resumes from there in the
					# next process, rather than end for a store's failure.
					result.status = "left"
					log.warning("agent %s leaves: %s", agent.id, exc)
					span.set_attribute(_telemetry.ERROR_TYPE, type(exc).__qualname__)
				elif isinstance(exc, asyncio.CancelledError) and task.cancelling():
					# This task was cancelled, as the host does when it stops:
					# end the agent here, then let the task end cancelled. One
					# that leaves the host has not ended, unless its caller
					# cancelled it meanwhile.
					if handle.leaving and _by_caller(s.tasks.get(task)):
						handle.leaving = False  # its runner ends it too
					result.status = "left" if handle.leaving else "cancelled"
					cancelled = exc
					if result.status == "cancelled":
						span.set_status(Status(StatusCode.ERROR, result.status))
				else:
					# Any other error, a CancelledError raised inside the runner
					# included, ends this agent only.
					result.status = "failed"
					result.error = f"{type(exc).__name__}: {exc}"[:500]
					log.debug("agent %s failed", agent.id, exc_info=True)
					span.record_exception(exc)
					span.set_status(Status(StatusCode.ERROR, result.error))
				if result.status != "left":
					span.set_attribute(_telemetry.ERROR_TYPE, type(exc).__qualname__)
			finally:
				result.t_end = time.time()
				if not result.recorded:
					result.model_calls = calls + handle.model_calls
				if result.status != "left":
					handle.leaving = False  # it ended: its runner forgets it
				if campaign is None:
					_agents.release_pending()
				else:
					# Ended: its states stay DONE. What waits for its end, as its
					# runner's delete of its state, waits for its record too.
					handle.finished = True
				states.enter(agent.id, AgentState.DONE)
		try:
			if self.on_done is not None and result.status != "left":
				try:
					self.on_done(result, output)
				except Exception as exc:
					result.status = "failed"
					result.callback_error = f"{type(exc).__name__}: {exc}"[:500]
			# In a campaign, the end is recorded after on_done, so that the record
			# says what the result does, and before the runner deletes the
			# agent's state (at the release below): a process killed between
			# the two leaves an ended record, not a state-less suspended one.
			# An agent whose record could not be read did not run: its record
			# stays.
			if read and campaign is not None and not result.recorded:
				if result.status != "left":
					await self._note(
						campaign.ended(agent, result, output), agent, ended=True
					)
				elif result.model_calls > calls:
					# Not ended: its model calls in this process count all the
					# same, toward a bound over all its runs.
					await self._note(
						campaign.left(agent, result.model_calls), agent, ended=True
					)
		finally:
			if campaign is not None:
				_agents.release_pending()

		if cancelled is not None:
			raise cancelled
		return output

	async def _resumes(
		self, agent: Agent, record: Any, result: AgentResult
	) -> tuple[Agent, dict[str, Any] | None]:
		"""The agent as it runs, and, to resume it, what with (``None`` to
		start it): in a campaign, from the state its runner saved at its last
		suspension, in this process or an earlier one (``saved``), with no
		tasks done. The runner's state decides, not the record, which may lag
		it: a process can end between the two writes. But an agent whose
		record was reopened to start again (``restart``, by a message, an
		answer or a wake) starts from its input, and its runner's state, if
		any, is deleted (``discard``); and a graph's agent reopened by its
		answers (``answers``) resumes its kept thread with them: its caller
		fails it if its runner keeps none. An agent submitted with no input
		takes its recorded one."""
		if self.campaign is None:
			return agent, None
		answers: dict[str, Any] = {}
		if record is not None:
			result.suspensions = record.suspensions
			if agent.input is None and record.input is not None:
				agent = Agent(agent.id, record.input, agent.config)
			if record.restart:
				discard = getattr(self.runner, "discard", None)
				if discard is not None:
					await discard(agent.id)
				return agent, None
			answers = dict(record.answers)
		saved = getattr(self.runner, "saved", None)
		if saved is not None and await saved(agent.id):
			return agent, answers
		return agent, None

	async def _suspended(
		self, campaign: Campaign, agent: Agent, step: Suspended, result: AgentResult
	) -> None:
		"""Record the agent's suspension before it waits. Stopped meanwhile, it
		never waits: the step's tasks that their order has not admitted yet,
		and that nothing else waits on, are withdrawn, as a cancelled wait
		withdraws them."""
		write = campaign.suspended(agent, step, result.suspensions, result.model_calls)
		try:
			await self._note(write, agent, ended=False)
		except asyncio.CancelledError:
			for _, key in step.waits:
				future = _agents.take_pending(key)
				if future is not None:
					_agents.withdraw_unwaited(future)
			raise

	async def _note(self, write: Awaitable[None], agent: Agent, *, ended: bool) -> None:
		"""Await a write of the agent's record. A cancel stops the wait, not the
		write, which lands after the agent's earlier writes: it stops the agent,
		unless the agent has ``ended`` already. A write that fails is logged,
		and the agent goes on."""
		try:
			await asyncio.shield(write)
		except asyncio.CancelledError:
			if not ended:
				raise
		except Exception as exc:
			log.warning(
				"could not write agent %s's record in campaign %s (%s: %s)",
				agent.id,
				self.campaign.name,
				type(exc).__name__,
				exc,
			)

	async def _wait(
		self,
		s: _Session,
		g: _Group,
		agent: Agent,
		handle: _agents._Agent,
		step: Suspended,
	) -> tuple[dict[str, Any], bool]:
		"""Wait for the step's tasks; their results for the runner, and whether
		any had not ended yet. With ``count_suspended=False``, and under
		``max_suspended``, the agent gives back its slot while it waits, and
		takes one again to resume.

		The wait is a ``TOOL_WAIT`` activity of the agent's (``handle``), not a
		state the host sets: a call of the step that its framework left running
		(a ``ToolNode``'s other calls, when one suspends) may end while the
		agent waits, and its end must leave the agent waiting."""
		handle.open(AgentState.TOOL_WAIT)
		try:
			return await self._wait_for(s, g, agent, step)
		finally:
			handle.close(AgentState.TOOL_WAIT)

	async def _wait_for(
		self, s: _Session, g: _Group, agent: Agent, step: Suspended
	) -> tuple[dict[str, Any], bool]:
		_telemetry.emit_suspend(agent.id, len(step.waits))
		futures = []
		for _, key in step.waits:
			future = _agents.take_pending(key)
			if future is None:
				raise RuntimeError(
					f"agent {agent.id} waits on task {key!r}, which this process "
					"did not submit"
				)
			futures.append(future)
		waited = not all(f.done() for f in futures)
		task = None
		if waited and not self.count_suspended:
			bound = self.max_suspended
			if bound is None or len(s.unslotted) < bound:
				task = asyncio.current_task()
				s.unslotted.add(task)
				g.suspended += 1
				self._release(s, g)
			elif not s.bounded:
				s.bounded = True
				log.warning(
					"max_suspended=%d agents hold no slot: agent %s keeps its slot "
					"while it is suspended, as will others until some resume, so "
					"agents that call agents may wait for good (logged once per "
					"run or start)",
					bound,
					agent.id,
				)
		# A stopped host withdraws the tasks that their order has not admitted
		# yet, when no other call waits for them.
		if task is None:
			await _agents.wait(futures)
		else:
			try:
				await _agents.wait(futures)
			finally:
				g.suspended -= 1
			# Still TOOL_WAIT, as far as the accounting goes, until it resumes.
			await self._slot(s, g, task)
		return {rid: {"flowgentic_done": key} for rid, key in step.waits}, waited

	# --- the collector -----------------------------------------------------------

	def _collector_start(self, *, freeze: bool) -> tuple[object | None, dict | None]:
		"""Raise the threshold, after a full collection: the host's token. With
		``freeze``, also freeze then, under the same hold of the lock, so that
		no host that ends meanwhile can thaw its dead objects back in between;
		the freeze's report (``at_s`` 0), or ``None`` when the first wave is
		to freeze."""
		global _original_thresholds
		if self.collector is None:
			return None, {} if freeze else None
		with _collector_lock:
			if not _thresholds:
				_original_thresholds = gc.get_threshold()
			gc.collect()
			gc.set_threshold(self.collector.threshold, *_original_thresholds[1:])
			token = object()
			_thresholds[token] = self.collector.threshold
			if not freeze:
				return token, None
			return token, self._collector_started(
				token, time.monotonic(), collect=False
			)

	def _collector_started(
		self, token: object | None, t0: float, *, collect: bool = True
	) -> dict:
		"""Freeze what is alive, after a full collection unless the caller
		has just run one under the lock it holds (``collect=False``); what the
		report's ``freeze`` shows. While another host holds the freeze, this
		one freezes nothing, and its report says so: ``call_s`` 0, and
		``frozen`` the same as ``frozen_before``."""
		global _frozen_before
		if self.collector is None or not self.collector.freeze or token is None:
			return {}
		with _collector_lock:
			if _freeze_owners:
				_freeze_owners.add(token)
				at_s = round(time.monotonic() - t0, 3)
				count = gc.get_freeze_count()  # walks the frozen objects
				return {
					"at_s": at_s,
					"call_s": 0.0,
					"frozen_before": count,
					"frozen": count,
				}
			t = time.perf_counter()
			# Freezing adds to what is frozen already, such as the objects
			# CPython 3.12 moves there at each full collection.
			_frozen_before = gc.get_freeze_count()
			if collect:
				gc.collect()
			gc.freeze()
			_freeze_owners.add(token)
			return {
				"at_s": round(time.monotonic() - t0, 3),
				"call_s": round(time.perf_counter() - t, 4),
				"frozen_before": _frozen_before,
				"frozen": gc.get_freeze_count(),
			}

	def _collector_end(self, token: object | None) -> None:
		if token is None:
			return
		with _collector_lock:
			if token in _freeze_owners:
				_freeze_owners.remove(token)
				# This thaws what was frozen before the host too: CPython cannot
				# thaw only what the host froze, and leaving it all frozen would
				# keep the agents' reference cycles for the life of the process.
				if not _freeze_owners:
					gc.unfreeze()
			del _thresholds[token]
			threshold = next(reversed(_thresholds.values()), _original_thresholds[0])
			gc.set_threshold(threshold, *_original_thresholds[1:])
