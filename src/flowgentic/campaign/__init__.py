"""Campaigns: agents that outlive the batch job.

A ``Campaign`` is a small, durable record of a set of agents, kept in a store
that outlives the process, its batch job and its allocation, such as a
``flowgentic.store.FileStore`` on a filesystem every allocation sees. An agent
suspended in one allocation resumes in the next, from where it was, and no
task that ended is run again.

- **What it holds.** For each agent an ``AgentRecord``: its last durable point
  (``queued``, ``suspended``, or how it ended), its input, the tasks it waits
  on, and its output once it has ended. For each task its agents ran, the
  outcome: its value, or its own error. Beside them, under ``store``, the
  runner keeps where each agent is: ``LoopRunner(store=campaign.store)``.
- **Who writes it.** ``AgentHost(campaign=...)`` writes an agent's record at
  each suspension and at its end, and reads it before the agent runs.
  ``ToolRuntime(campaign=...)`` writes each task's outcome before its agent is
  told. ``add`` queues agents, for a campaign whose agents are listed before
  any runs.
- **One process at a time.** ``open``, which the host calls, claims the next
  ``epoch``, once: a store that creates a key only if it is absent
  (``FileStore``, ``MemoryStore``, the service store) gives each epoch to one
  process. Every record it writes carries it. ``open(ttl=...)``, as a
  ``Holder`` opens it, also keeps a lease, renewed every third of ``ttl``,
  and ``open`` refuses while another process's lease is live
  (``CampaignHeld``), unless told to take over. A process whose epoch a newer
  one has replaced is stale: on a store that fences writes (``MemoryStore``,
  the service store), the store refuses each of its writes, atomically
  (``StaleEpoch``); on a ``FileStore``, the process finds out when it renews
  its lease, and refuses its own writes from then on.
- **Leaving and resuming.** At the end of an allocation, ``stop(leave=True)``
  ends the host and leaves its agents as they are: each keeps its state and
  its record. A process killed meanwhile leaves them at their last
  suspension. In the next allocation, the same agents, submitted to a host
  with the same campaign, go on: one that ended is not run again (its future
  gets the recorded result and output); one whose runner saved its state
  resumes from it, its tasks that ended found and the others run again under
  the same keys; and any other starts, from its recorded input if it is
  submitted with none. The runner's state decides, not the record, which a
  process killed between the two writes leaves behind.
- **Ids that outlive a process.** ``open`` gives a campaign a uid when it
  first opens, kept in its meta, and ``token(agent_id)`` derives from it, and
  from the agent's id, a token that is the same in every process.
  ``take_token`` gives an agent's run that token and the epoch, which a
  runner keys the run's calls by (``LoopRunner``): the agent's calls of every
  process are listed under its token, so that a model call made again after
  a restart can find the tasks the same call made before
  (``ToolRuntime.recall_turn``), and a key never names two calls.
- **Limits.** ``open(limits=...)`` keeps the campaign's limits in its meta,
  as ceilings: ``max_model_calls``, a bound on each agent's model calls over
  all its runs, which its host enforces, ``max_agents``, and others for what
  steers the campaign. A ``limits`` command sets a value within one
  (``limit``).
- **Commands and the log.** Any process that reaches the store sends the
  campaign commands (``send``); the one that runs its agents holds it with a
  ``Holder``, which applies each once and logs its outcome (``log``), and
  gives the agents their messages: see ``flowgentic.campaign.holder``.

Its keys, in the store given, start with ``campaign/<name>/``: ``meta``, then
``agents/<id>`` (``/`` and ``%`` in an id written ``%2F`` and ``%25``),
``tasks/<task key>``, ``state/``, the runner's, and the holder's:
``events/<command key>``, ``log/<number>``, ``inbox/<id>/<command key>`` and
``applied``; ``epochs/<number>`` and ``lease``; and the watcher's ``watch``
(``flowgentic.campaign.watch``). A record is a dict of
plain values, so that a later version reads its fields; its input, output,
interruptions and task values are pickled as they are, and reading them needs
their classes, Flowgentic's ``LoopOutput`` and ``Interruption`` among them.

Listing the agents (``agents``) needs a store that lists its keys, as
``MemoryStore`` and ``FileStore`` do. The store's calls run off the event loop:
its own async calls, if it has them, or calls on the campaign's threads.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import os
import pickle  # nosec B403
import socket
import time
import uuid
import weakref
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any

from flowgentic.store import MISSING, KeyValueStore, StaleEpoch, epoch_key

if TYPE_CHECKING:
	from flowgentic.host import Agent, AgentResult, Suspended
	from flowgentic.tools import TaskInfo

__all__ = [
	"APPROVED",
	"COMMANDS",
	"DENIED",
	"ENDED",
	"AgentRecord",
	"Campaign",
	"CampaignHeld",
	"Command",
	"Holder",
	"LogEntry",
	"TaskOutcome",
	"escalation_id",
]

log = logging.getLogger(__name__)

ENDED = frozenset({"done", "failed", "interrupted", "cancelled"})
"""The statuses of an agent that has ended: it is not run again."""

COMMANDS = frozenset({"add", "message", "answer", "limits", "cancel", "wake"})
"""The kinds of command a campaign takes (``Campaign.send``)."""

APPROVED = "Approved by the user."
DENIED = "Denied by the user."
"""What an agent reads as its call's result when its escalation is decided
(``answer``), before the note."""

DECISIONS = {"approved": APPROVED, "denied": DENIED}

_VERSION = 1

# What a store's put raises for a value pickle cannot take.
_UNPICKLABLE = (pickle.PicklingError, TypeError, AttributeError)
# What reading a value that cannot be unpickled raises.
_UNREADABLE = (
	pickle.UnpicklingError,
	AttributeError,
	ImportError,
	EOFError,
	TypeError,
	ValueError,
	IndexError,
)
# Who did what the campaign's agents did, in its log.
CAMPAIGN_ACTOR = "campaign"


class CampaignHeld(RuntimeError):
	"""Another process holds the campaign: its lease is live."""


# The writes a stale process may not make.
_WRITES = frozenset({"put", "delete", "create"})


@dataclass(frozen=True, slots=True)
class AgentRecord:
	"""One agent of a campaign, at its last durable point.

	``status``: ``queued`` (added, not yet suspended or ended), ``suspended``
	(its runner holds its state, and it waits on ``waits``, task keys), or how
	it ended, one of ``ENDED``. An agent resumed from a suspension stays
	``suspended`` here until its next suspension or its end: the host's
	``AgentStates`` say what it does now. ``suspensions`` counts them over
	every process the agent ran in. ``model_calls`` counts its model requests
	over every run and process, failed runs included, up to the write: the
	host counts one per request its runner reports, and a fleet reports each
	request it sends, a resend after an outage included. The host writes it
	at each suspension, at the end, and when the agent leaves its process.
	Requests a process made after its last write, before it was killed, are
	made again, and count again. ``output``, ``error`` and ``interrupts``
	are its end's, as the host gave them to ``on_done``; ``callback_error``,
	the error ``on_done`` raised, if it did. ``epoch``: the
	campaign's epoch when it was written; ``updated``: when, ``time.time()``.
	``decisions``: the answers to its escalations, by call id, until it goes
	on: its next suspension or end writes a record without them, and the
	log keeps them all. ``restart``: reopened to start again from ``input``
	(by a message, an answer or a wake), not to resume from a state its
	runner saved. ``answers``: for a graph's agent reopened once its
	escalations are decided, what each of its interrupts resumes with, by
	interrupt id: its runner resumes the thread it kept with them
	(``Command(resume=...)``), rather than start again.
	"""

	id: str
	status: str = "queued"
	input: Any = None
	waits: tuple[str, ...] = ()
	suspensions: int = 0
	output: Any = None
	error: str | None = None
	callback_error: str | None = None
	interrupts: tuple[Any, ...] = ()
	epoch: int = 0
	updated: float = 0.0
	model_calls: int = 0
	decisions: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
	restart: bool = False
	answers: Mapping[str, Any] = field(default_factory=dict)

	@property
	def ended(self) -> bool:
		"""Whether the agent has ended: it is not run again."""
		return self.status in ENDED

	def escalations(self) -> list[tuple[str, Any]]:
		"""Its interruptions that ask a human, each with its escalation id
		(``escalation_id``): those of an agent loop (``Interruption``), which
		name their tool call, and a graph's questions (LangGraph's
		``interrupt()``), which have ids of their own. An ``answer`` decides
		one by its call's id, or by the question's id. A graph's interrupts
		that wait on Flowgentic's tasks ask no one."""
		out = []
		for stop in self.interrupts:
			asked = _asked_by(stop)
			if asked is not None:
				out.append((escalation_id(self.id, self.model_calls, asked), stop))
		return out


def escalation_id(agent_id: str, model_calls: int, call_id: str) -> str:
	"""An escalation's id: ``<agent>:<model calls>:<call id>``, with the
	agent's model calls over all its runs as its record counts them when it
	is interrupted, and the id of the tool call that asked, or of a graph's
	interrupt. The same in every process, and unique where a model server
	numbers its calls per reply."""
	return f"{agent_id}:{model_calls}:{call_id}"


# The key of the interrupt value a graph's task tool raises with
# (``flowgentic.langgraph.PENDING_KEY``): an interrupt that waits on a task.
_PENDING = "flowgentic_pending"


def _asked_by(stop: Any) -> str | None:  # noqa: ANN401  # an interrupt
	"""The id an interrupt that asks a human is answered by: its tool call's,
	for an agent loop's ``Interruption``; its own, for a graph's question.
	``None`` for an interrupt that waits on a task, or that has neither."""
	call = getattr(stop, "tool_call", None)
	if isinstance(call, Mapping):
		asked = call.get("id")
		return asked if isinstance(asked, str) and asked else None
	asked = getattr(stop, "id", None)
	if not isinstance(asked, str) or not asked or _waits_on_task(stop):
		return None
	return asked


def _waits_on_task(stop: Any) -> bool:  # noqa: ANN401  # an interrupt
	"""Whether a graph's interrupt waits on a task, rather than ask."""
	value = getattr(stop, "value", None)
	return isinstance(value, Mapping) and _PENDING in value


@dataclass(frozen=True, slots=True)
class Command:
	"""A command sent to a campaign, for its holder to apply once: its key,
	its kind (one of ``COMMANDS``), who sent it and when, the agent it is
	for, if one, and what else it says."""

	key: str
	kind: str
	actor: str
	at: float
	agent: str | None = None
	detail: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class LogEntry:
	"""One entry of a campaign's log: its number, from 1; when,
	``time.time()``; the epoch of the process that wrote it; its kind; who
	did it (``campaign`` for what the agents did, a command's actor for its
	outcome); the agent; and what else it says. A command's outcome names
	it, ``detail["command"]``. An entry whose writes failed, or that a
	killed holder never wrote, is there as ``lost``, once written."""

	seq: int
	at: float
	kind: str
	actor: str
	agent: str | None = None
	detail: Mapping[str, Any] = field(default_factory=dict)
	epoch: int = 0


@dataclass(frozen=True, slots=True)
class TaskOutcome:
	"""What a campaign keeps of a task that ended: its key, the tool and
	arguments of the call, and its value (``ok``) or its error."""

	key: str
	tool: str
	agent_id: str
	args: dict[str, Any] = field(default_factory=dict)
	ok: bool = True
	value: Any = None
	error: BaseException | None = None
	uid: str | None = None
	epoch: int = 0
	t_end: float = 0.0


class Campaign:
	"""A campaign's durable record in ``store``; see the module's docstring.

	``name``: the campaign's name, unique in the store, without ``/``.
	``threads``: the threads that call a store without async calls."""

	def __init__(self, store: KeyValueStore, name: str, *, threads: int = 4) -> None:
		if not name or "/" in name:
			raise ValueError(f"a campaign's name is not empty and has no '/': {name!r}")
		if threads < 1:
			raise ValueError("threads must be at least 1")
		self.name = name
		self.backend = store
		self.prefix = f"campaign/{name}/"
		# Its epoch, whether it is stale, and the store as the epoch writes to
		# it: shared with its guard, which keeps no campaign alive.
		self._fence = _Fence(self, store)
		self.ttl: float | None = None  # the lease's, if this process keeps one
		self._renewal: asyncio.Task | None = None
		self._lease_stop: asyncio.Event | None = None
		self._lease_lock: asyncio.Lock | None = None
		self._guard = _Guard(self._fence)
		self.store: KeyValueStore = _view(store, self.prefix + "state/", self._guard)
		self.owner: str | None = None
		self.uid: str | None = None
		self.limits: dict[str, Any] = {}
		self.settings: dict[str, Any] = {}
		# What a holder with a host kept of it, for a holder with none.
		self.last_host: dict[str, Any] = {}
		# The holder that keeps the log and hears of each record written.
		self._listener: Any = None
		self._loop: asyncio.AbstractEventLoop | None = None  # where it opened
		self._logging = False
		self._log_seq = 0  # the last entry's number, written or on its way
		self._log_puts: set[asyncio.Future] = set()  # entries on their way
		self._log_room: asyncio.Semaphore | None = None
		self._lost: set[int] = set()  # entries whose puts failed, to fill
		self._taken: set[str] = set()  # the agents whose run took its token
		self._threads = threads
		self._executor: ThreadPoolExecutor | None = None
		self._finalizer: weakref.finalize | None = None
		# The last write of each agent's record, so that its writes land in
		# the order they were made, whoever stops waiting for them.
		self._writes: dict[str, asyncio.Future] = {}
		self._kept: set[asyncio.Future] = set()  # tasks' outcomes on their way

	# --- the campaign ----------------------------------------------------------

	@property
	def opened(self) -> bool:
		"""Whether this process holds the campaign: ``open`` has run."""
		return self.epoch > 0

	@property
	def epoch(self) -> int:
		"""This process's epoch of the campaign: 0 until ``open``."""
		return self._fence.epoch

	@epoch.setter
	def epoch(self, value: int) -> None:
		self._fence.epoch = value

	@property
	def stale(self) -> bool:
		"""Whether a newer epoch holds the campaign: this process writes
		nothing more to it."""
		return self._fence.stale

	@stale.setter
	def stale(self, value: bool) -> None:
		self._fence.stale = value

	@property
	def _writer(self) -> Any:  # noqa: ANN401  # the store as this epoch writes to it
		return self._fence.writer

	@_writer.setter
	def _writer(self, value: Any) -> None:  # noqa: ANN401
		self._fence.writer = value

	async def open(
		self,
		*,
		limits: Mapping[str, Any] | None = None,
		ttl: float | None = None,
		take_over: bool = False,
	) -> int:
		"""Take the campaign for this process: claim the next epoch, once, and
		write it to the meta with this process as the owner. Its epoch. The
		first open gives the campaign its uid. ``limits``, given, replace the
		limits the meta keeps; not given, those kept stand (``limits``).

		``CampaignHeld`` while another process's lease is live, unless
		``take_over``: that process is stale from then on. ``ttl``: seconds of
		a lease this process keeps, renewed every third of them while the
		campaign is open, until ``release``; none by default, as for a host
		with no holder, but a process that holds the campaign keeps its lease,
		for its new epoch. Of two processes that open at once, the later claim
		wins: the other gets ``CampaignHeld``, if it sees the claim before it
		writes, or is stale."""
		if ttl is not None and not ttl > 0:
			raise ValueError("ttl must be more than 0 seconds")
		lease = await self.lease()
		if lease is not None and not take_over and not self._owns(lease):
			raise CampaignHeld(_held(self.name, lease))
		meta = await self.meta() or {"name": self.name, "created": time.time()}
		self.owner = _owner()
		epoch = await self._claim(int(meta.get("epoch", 0)) + 1)
		# Two opens at once both claim; the newer claim wins, and the older
		# open, which sees it, gives way before it writes anything.
		if await self._call("contains", epoch_key(self.prefix, epoch + 1)):
			raise CampaignHeld(
				f"campaign {self.name}: another process claimed epoch {epoch + 1} "
				f"as this one claimed {epoch}"
			)
		self.epoch = epoch
		self.stale = False
		self._loop = asyncio.get_running_loop()
		fenced = getattr(self.backend, "fenced", None)
		self._writer = (
			self.backend if fenced is None else fenced(self.prefix, self.epoch)
		)
		meta.update(epoch=self.epoch, owner=self.owner, opened=time.time())
		meta.setdefault("uid", uuid.uuid4().hex)
		if limits is not None:
			meta["limits"] = dict(limits)
		meta["v"] = _VERSION
		try:
			await self._call("put", self.prefix + "meta", meta)
		except StaleEpoch as exc:  # claimed meanwhile by another open
			raise CampaignHeld(
				f"campaign {self.name}: another process claimed an epoch after {epoch}"
			) from exc
		self.uid = meta["uid"]
		self.limits = dict(meta.get("limits") or {})
		self.settings = dict(meta.get("settings") or {})
		self.last_host = dict(meta.get("host") or {})
		if ttl is None:
			ttl = self.ttl  # the lease it holds, for its new epoch now
		if ttl is not None:
			await self.hold(ttl)
		return self.epoch

	async def _claim(self, epoch: int) -> int:
		"""The first epoch from ``epoch`` up that this process creates: the
		meta's lags the newest claimed only by claims whose process ended
		before it wrote the meta, so the claims have no gaps, and the newest
		but one is stale. In a store that cannot create a key only if absent,
		``epoch`` itself, unclaimed."""
		if getattr(self.backend, "create", None) is None:
			return epoch
		claim = {"owner": self.owner, "at": time.time()}
		for n in range(epoch, epoch + 1_000):
			if await self._call("create", epoch_key(self.prefix, n), claim):
				return n
		# A meta far behind the claims, as one restored from a backup: from
		# the newest claim listed.
		start = self.prefix + "epochs/"
		listed = await self._call("keys", start)
		newest = max(
			(int(k[len(start) :]) for k in listed if k[len(start) :].isdigit()),
			default=epoch,
		)
		for n in range(newest + 1, newest + 1_000):
			if await self._call("create", epoch_key(self.prefix, n), claim):
				return n
		raise RuntimeError(f"campaign {self.name}: no epoch claimed in 2,000 tries")

	def _owns(self, lease: Mapping[str, Any]) -> bool:
		"""Whether ``lease`` is this process's, at its epoch."""
		return (
			self.opened
			and lease.get("epoch") == self.epoch
			and lease.get("owner") == self.owner
		)

	async def lease(self) -> dict | None:
		"""The live lease of the process that holds the campaign: ``{epoch,
		owner, expires, ttl}``; ``None`` if none is live. Expiry is by this
		machine's clock: hosts that share a campaign keep their clocks in
		step."""
		lease = await self._call("get", self.prefix + "lease", None)
		if not isinstance(lease, dict) or lease.get("expires", 0) <= time.time():
			return None
		return lease

	async def hold(self, ttl: float) -> None:
		"""Keep a lease of ``ttl`` seconds on the open campaign, renewed every
		third of them, until ``release``. A live lease of an older epoch is
		taken over: ``open`` refused it, unless told to take over. One of a
		newer epoch: ``CampaignHeld``, and this process is stale."""
		if not self.opened:
			raise RuntimeError("open the campaign first")
		if not ttl > 0:
			raise ValueError("ttl must be more than 0 seconds")
		self.ttl = ttl
		if self._lease_lock is None:
			self._lease_lock = asyncio.Lock()
		async with self._lease_lock:
			with contextlib.suppress(StaleEpoch):  # the store's refusal: stale
				await self._renew()
		if self.stale:
			self.ttl = None
			lease = await self.lease()
			if lease is not None and lease.get("epoch", 0) > self.epoch:
				raise CampaignHeld(_held(self.name, lease))
			raise CampaignHeld(  # claimed, its lease not written yet
				f"campaign {self.name}: an epoch newer than {self.epoch} is claimed"
			)
		if self._renewal is None:
			self._lease_stop = asyncio.Event()
			self._renewal = asyncio.get_running_loop().create_task(
				self._keep_lease(ttl, self._lease_stop),
				name=f"flowgentic-lease-{self.name}",
			)

	async def release(self) -> None:
		"""Stop renewing the lease, and end it, if it is this process's: the
		next process may open the campaign at once."""
		renewal, self._renewal = self._renewal, None
		if renewal is not None:
			# Not cancelled: a renewal on its way would land after the delete.
			self._lease_stop.set()
			with contextlib.suppress(Exception):
				await renewal
		ttl, self.ttl = self.ttl, None
		if ttl is None or self.stale:
			return
		async with self._lease_lock:
			lease = await self._call("get", self.prefix + "lease", None)
			if isinstance(lease, dict) and lease.get("epoch") == self.epoch:
				await self._call("delete", self.prefix + "lease")

	async def _keep_lease(self, ttl: float, stop: asyncio.Event) -> None:
		"""Renew the lease every third of ``ttl``, counted from the start of
		the renewal before, until ``stop``. A process that renewed none for
		``ttl`` has lost its lease, which another may hold now: it is
		stale."""
		renewed = time.time()  # the last renewal that landed: hold's
		turn = time.monotonic()
		while not self.stale:
			turn += ttl / 3
			wait = turn - time.monotonic()
			if wait > 0:
				with contextlib.suppress(asyncio.TimeoutError):
					await asyncio.wait_for(stop.wait(), wait)
			if stop.is_set():  # seen also when renewals run late
				return
			try:
				async with self._lease_lock:
					await self._renew()
				renewed = time.time()
			except StaleEpoch:
				return
			except Exception as exc:  # the store's: tried again at the next turn
				if time.time() - renewed >= ttl:
					self._stale(f"its lease lapsed, renewed last {ttl:g} s ago or more")
					return
				log.warning(
					"campaign %s: could not renew its lease (%s)",
					self.name,
					_error(exc),
				)

	async def _renew(self) -> None:
		"""Renew this process's lease, unless a newer epoch holds the
		campaign: then this process is stale."""
		lease = await self._call("get", self.prefix + "lease", None)
		if isinstance(lease, dict) and lease.get("epoch", 0) > self.epoch:
			self._stale(f"epoch {lease['epoch']} holds its lease")
			return
		if await self._call("contains", epoch_key(self.prefix, self.epoch + 1)):
			self._stale(f"epoch {self.epoch + 1} is claimed")
			return
		now = time.time()
		new = {
			"epoch": self.epoch,
			"owner": self.owner,
			"expires": now + self.ttl,
			"ttl": self.ttl,
		}
		await self._call("put", self.prefix + "lease", new)

	def _stale(self, why: str) -> None:
		"""This process's epoch has been replaced: it writes nothing more."""
		if self.stale:
			return
		self.stale = True
		log.warning(
			"campaign %s: epoch %d of this process is stale (%s): it writes nothing "
			"more",
			self.name,
			self.epoch,
			why,
		)
		if self._listener is None:
			return
		# A write refused in a thread of the store tells the listener on the
		# event loop the campaign opened on.
		try:
			running = asyncio.get_running_loop()
		except RuntimeError:
			running = None
		if self._loop is None or running is self._loop:
			self._listener._stale()
		else:
			with contextlib.suppress(RuntimeError):  # its loop has closed
				self._loop.call_soon_threadsafe(self._listener._stale)

	async def meta(self) -> dict | None:
		"""The campaign's meta: its name, uid, epoch and owner, its
		``limits``, the ceilings its author's code set, and its
		``settings``, the values ``limits`` commands set within them; ``None``
		if it has never been opened."""
		return await self._call("get", self.prefix + "meta", None)

	def limit(self, name: str) -> Any:  # noqa: ANN401  # a limit's value
		"""The limit ``name`` in force: the value a ``limits`` command set,
		within its ceiling, else the ceiling (``open(limits=...)``), else
		``None``. A host stops an agent at ``max_model_calls``, over all its
		runs, at its next model request."""
		ceiling = self.limits.get(name)
		setting = self.settings.get(name)
		if setting is None:
			return ceiling
		return setting if ceiling is None else min(setting, ceiling)

	async def set_limits(self, values: Mapping[str, Any]) -> dict:
		"""Keep ``values`` among the meta's ``settings``; the settings before.
		For the campaign's holder, which checks them against the ceilings."""
		meta = await self.meta() or {"name": self.name, "created": time.time()}
		was = dict(meta.get("settings") or {})
		meta["settings"] = {**was, **values}
		await self._call("put", self.prefix + "meta", meta)
		self.settings = dict(meta["settings"])
		return was

	async def keep_host(self, facts: Mapping[str, Any]) -> None:
		"""Keep ``facts`` of the host that runs the campaign's agents in the
		meta, for a holder with no host (``last_host``): whether its runner
		reads messages (``reads_messages``), and its cap on live agents
		(``max_live_agents``). For the campaign's holder."""
		meta = await self.meta() or {"name": self.name, "created": time.time()}
		meta["host"] = dict(facts)
		await self._call("put", self.prefix + "meta", meta)
		self.last_host = dict(facts)

	def token(self, agent_id: str) -> str | None:
		"""The token a runner keys the agent's calls by, the same in every
		process that opens the campaign: 32 hex digits from the campaign's uid
		and the agent's id. ``None`` until the campaign is open."""
		if self.uid is None:
			return None
		digest = hashlib.sha256(f"{self.uid}\0{agent_id}".encode())
		return digest.hexdigest()[:32]

	def take_token(self, agent_id: str) -> str | None:
		"""The token a run of the agent keys its calls by: ``token(agent_id)``,
		a ``.`` and this process's epoch, so that a key never names two calls
		of different processes. Given once per agent and campaign object: a
		second run of the agent in this process, as one resubmitted after it
		left a host, gets ``None`` and keys its calls by a token of its own.
		``None`` until the campaign is open."""
		token = self.token(agent_id)
		if token is None or agent_id in self._taken:
			return None
		self._taken.add(agent_id)
		return f"{token}.{self.epoch}"

	def close(self) -> None:
		"""End the campaign's threads, once their calls end, and stop renewing
		its lease, which lapses. Its caller's to call, once the process is done
		with the campaign: a holder's ``stop`` releases the lease but leaves
		the campaign to it, to flush and read. A call made after ``close``
		starts threads again, which another ``close`` ends, or the
		campaign's collection."""
		renewal, self._renewal = self._renewal, None
		if renewal is not None:
			renewal.cancel()
		finalizer, self._finalizer = self._finalizer, None
		self._executor = None
		if finalizer is not None:
			finalizer()  # shuts the pool down, once

	# --- agents ---------------------------------------------------------------------

	def agent_key(self, agent_id: str) -> str:
		"""The store key of an agent's record."""
		return f"{self.prefix}agents/{_escape(agent_id)}"

	async def add(self, agents: Iterable[Agent]) -> int:
		"""Queue the agents the campaign has no record of; how many it queued.
		While a holder holds the campaign, send it an ``add`` command
		instead."""
		return len(await self._add(agents))

	async def _add(self, agents: Iterable[Agent], command: str | None = None) -> list:
		"""Queue the agents the campaign has no record of; the ids of those
		queued, and, given ``command``, of those an earlier application of
		the same command queued, unwritten again."""
		agents = list(agents)
		known = await asyncio.gather(
			*(self._call("get", self.agent_key(a.id), None) for a in agents)
		)
		new, added = [], []
		for a, data in zip(agents, known, strict=True):
			if data is None:
				new.append(a)
			elif isinstance(data, dict) and command and data.get("command") == command:
				added.append(a.id)
		queued = (
			{"status": "queued"}
			if command is None
			else {"status": "queued", "command": command}
		)
		await asyncio.gather(
			*(self._write(a.id, {**queued, "input": a.input}) for a in new)
		)
		done = {a.id for a in new} | set(added)
		return [a.id for a in agents if a.id in done]

	async def record(self, agent_id: str) -> AgentRecord | None:
		"""The agent's record; ``None`` if the campaign has none."""
		data = await self._call("get", self.agent_key(agent_id), None)
		return None if data is None else _record(agent_id, data)

	async def agents(self) -> list[AgentRecord]:
		"""Every agent's record, by id."""
		self._lists("its agents")
		start = f"{self.prefix}agents/"
		found = await self._call("keys", start)
		ids = [_unescape(k[len(start) :]) for k in found if "/" not in k[len(start) :]]
		records = await asyncio.gather(*(self.record(i) for i in ids))
		return sorted((r for r in records if r is not None), key=lambda r: r.id)

	def started(self, agent_id: str, *, resumed: bool) -> None:
		"""Note that the agent starts, or resumes from its runner's saved
		state, in this process; for the host. Its holder logs it."""
		if self._listener is not None:
			self._listener._started(agent_id, resumed)

	def suspended(
		self, agent: Agent, step: Suspended, suspensions: int, model_calls: int = 0
	) -> asyncio.Future:
		"""Record that the agent waits on the step's tasks; for the host. The
		write begins now, after the agent's earlier ones, and goes on if its
		caller stops waiting: await the future it returns."""
		return self._write(
			agent.id,
			{
				"status": "suspended",
				"input": agent.input,
				"waits": [key for _, key in step.waits],
				"suspensions": suspensions,
				"model_calls": model_calls,
			},
			why="suspended",
		)

	def ended(
		self, agent: Agent, result: AgentResult, output: Any, *, ran: bool = True
	) -> asyncio.Future:
		"""Record how the agent ended, with its output; for the host, as
		``suspended``. An agent that did not run in this process (``ran=False``),
		as one cancelled while it waited for a slot, keeps its recorded
		suspensions, and its recorded input if it was given none; one recorded
		as ended keeps its record whole. What cannot be pickled is left out, and
		logged: the output and interrupts, then the input."""
		data = {
			"status": result.status,
			"input": agent.input,
			"suspensions": result.suspensions,
			"model_calls": result.model_calls,
			"output": output,
			"error": result.error,
			"callback_error": result.callback_error,
			"interrupts": list(result.interrupts),
		}
		return self._write(agent.id, data, unrun=not ran, why="ended")

	def left(self, agent: Agent, model_calls: int) -> asyncio.Future:
		"""Record the model calls of an agent that left this process, as
		``suspended``: its status, its waits and its suspensions stay as its
		last write left them, and one with no record is recorded ``queued``.
		A record of an end stands."""
		return self._write(
			agent.id,
			{"status": "queued", "input": agent.input, "model_calls": model_calls},
			merge=True,
			why="left",
		)

	async def flush(self) -> None:
		"""Wait for the writes on their way: agents' records and tasks'
		outcomes. Not the log's entries: the holder waits for those."""
		await _settle(lambda: [*self._writes.values(), *self._kept])

	def _write(
		self,
		agent_id: str,
		data: dict,
		*,
		unrun: bool = False,
		merge: bool = False,
		why: str = "added",
	) -> asyncio.Future:
		"""Write the agent's record, after its earlier writes, as a task of its
		own: a caller that stops waiting leaves it to land. Its error goes to
		the caller that awaits it. ``unrun``: the agent did not run in this
		process, so the record it replaces says more (``ended``). ``merge``:
		``data``'s ``model_calls`` go into the record there is, if any, and
		the rest of ``data`` only makes a new one (``left``). ``why``: what
		the write is, for the holder that hears of it once it lands."""
		data.update(v=_VERSION, epoch=self.epoch, updated=time.time())
		return self._chain(
			agent_id, partial(self._write_after, agent_id, data, unrun, merge, why)
		)

	def _update(
		self, agent_id: str, change: Callable[[dict | None], dict | None], why: str
	) -> asyncio.Future:
		"""Change the agent's record, after its earlier writes: ``change``
		takes the record there is (its data, or ``None``) and returns the new
		one, or ``None`` to write nothing. The future gives what was written,
		or ``None``. For the holder."""
		return self._chain(agent_id, partial(self._update_after, agent_id, change, why))

	def _chain(self, agent_id: str, write: Callable[[], Any]) -> asyncio.Future:
		before = self._writes.get(agent_id)
		landed = asyncio.ensure_future(self._after(before, write))
		self._writes[agent_id] = landed
		landed.add_done_callback(partial(self._written, agent_id))
		return landed

	@staticmethod
	async def _after(before: asyncio.Future | None, write: Callable[[], Any]) -> Any:  # noqa: ANN401
		if before is not None:
			# However it ended: ``wait`` raises nothing of it.
			await asyncio.wait({before})
		return await write()

	async def _update_after(
		self, agent_id: str, change: Callable[[dict | None], dict | None], why: str
	) -> dict | None:
		key = self.agent_key(agent_id)
		old = await self._call("get", key, None)
		data = change(old if isinstance(old, dict) else None)
		if data is None:
			return None
		data = {**data, "v": _VERSION, "epoch": self.epoch, "updated": time.time()}
		await self._call("put", key, data)
		self._landed(agent_id, why, data)
		return data

	def _landed(self, agent_id: str, why: str, data: dict) -> None:
		"""A write of the agent's record has landed: its holder hears of it."""
		if self._listener is not None:
			self._listener._recorded(agent_id, why, data)

	async def _write_after(
		self,
		agent_id: str,
		data: dict,
		unrun: bool,
		merge: bool = False,
		why: str = "added",
	) -> None:
		key = self.agent_key(agent_id)
		if merge:
			old = await self._call("get", key, None)
			if isinstance(old, dict):
				if old.get("status") in ENDED:
					return  # it ended: that end stands
				data = {
					**old,
					"model_calls": data["model_calls"],
					"restart": False,  # it ran: its runner keeps this run's state
					"v": _VERSION,
					"epoch": self.epoch,
					"updated": data["updated"],
				}
		if unrun:
			old = await self._call("get", key, None)
			if isinstance(old, dict):
				if old.get("status") in ENDED:
					return  # it ended in an earlier process: that end stands
				data = {
					**data,
					"suspensions": old.get("suspensions", 0),
					"model_calls": old.get("model_calls", 0),
				}
				if data["input"] is None:
					data["input"] = old.get("input")
		try:
			await self._call("put", key, data)
			self._landed(agent_id, why, data)
			return
		except _UNPICKLABLE as exc:
			error = exc
		# What the agent took or returned cannot go to the store: where it is
		# can. Without its record, an agent that ended would run again.
		dropped = "output"
		data = {**data, "output": None, "interrupts": []}
		try:
			await self._call("put", key, data)
		except _UNPICKLABLE as exc:
			error, dropped = exc, "input or output"
			data["input"] = None
			await self._call("put", key, data)
		log.warning(
			"agent %s's record keeps no %s (%s: %s)",
			agent_id,
			dropped,
			type(error).__name__,
			error,
		)
		self._landed(agent_id, why, data)

	def _written(self, agent_id: str, write: asyncio.Future) -> None:
		if self._writes.get(agent_id) is write:
			del self._writes[agent_id]
		if not write.cancelled():
			write.exception()  # read by whoever awaits it, or by no one

	# --- commands -------------------------------------------------------------------

	def command_key(self, key: str) -> str:
		"""The store key of a command, by its key."""
		return f"{self.prefix}events/{key}"

	async def send(
		self,
		kind: str,
		*,
		actor: str,
		agent: str | None = None,
		**detail: Any,  # noqa: ANN401
	) -> str:
		"""Send the campaign a command, for its holder to apply once: ``add``
		(``agents``, a list of ``{"id", "input"}``), ``message`` (``agent``,
		``text``), ``answer`` (``agent``, ``call_id``, ``decision``:
		``approved`` or ``denied``, ``note``, and ``escalation``, its id, to
		check), ``limits`` (each limit's new value), ``cancel`` (``agent``) or
		``wake`` (``agent``, or none for all). ``actor``: who sends it, as the
		log names them. Its key, under which its outcome is logged. Any
		process may send one; a holder applies it, in the order sent, when it
		next looks, or when the next holder opens the campaign."""
		if kind not in COMMANDS:
			raise ValueError(f"a command is one of {sorted(COMMANDS)}, not {kind!r}")
		if not isinstance(actor, str) or not actor:
			raise ValueError("a command names its actor")
		if agent is not None and (not isinstance(agent, str) or not agent):
			raise ValueError(f"a command's agent is an agent's id, not {agent!r}")
		key = f"{time.time_ns():020d}-{uuid.uuid4().hex}"
		data = {
			"v": _VERSION,
			"key": key,
			"at": time.time(),
			"kind": kind,
			"actor": actor,
			"agent": agent,
			"detail": dict(detail),
		}
		# A command is input, which any process may send, a stale one too:
		# not this epoch's state.
		await self._call("put", self.command_key(key), data, fenced=False)
		return key

	async def commands(self) -> list[Command]:
		"""The commands sent and not applied yet, in the order sent. One whose
		value cannot be read comes with the kind ``None`` and the error in
		``detail``, for the holder to refuse."""
		self._lists("commands")
		start = f"{self.prefix}events/"
		found = await self._call("keys", start)
		keys = sorted(k[len(start) :] for k in found if "/" not in k[len(start) :])
		read = await asyncio.gather(*(self._command(k) for k in keys))
		return [c for c in read if c is not None]

	async def _command(self, key: str) -> Command | None:
		try:
			data = await self._call("get", self.command_key(key), None)
		except _UNREADABLE as exc:  # a value this process cannot unpickle
			return Command(key, None, "", 0.0, None, {"error": _error(exc)})
		except Exception as exc:  # the store's, for now: read again later
			return Command(
				key, None, "", 0.0, None, {"error": _error(exc), "again": True}
			)
		if data is None:  # applied meanwhile
			return None
		if not isinstance(data, dict):
			return Command(key, None, "", 0.0, None, {"error": "not a command"})
		detail = data.get("detail")
		return Command(
			key=key,
			kind=data.get("kind"),
			actor=str(data.get("actor") or ""),
			at=data.get("at", 0.0),
			agent=data.get("agent"),
			detail=dict(detail) if isinstance(detail, Mapping) else {},
		)

	# --- the log ----------------------------------------------------------------------

	def log_key(self, seq: int) -> str:
		"""The store key of the log's entry ``seq``."""
		return f"{self.prefix}log/{seq:012d}"

	async def log(self, after: int = 0, limit: int = 100) -> list[LogEntry]:
		"""The log's entries after number ``after``, at most ``limit``, oldest
		first, up to the first missing number. It reads entry by entry, in
		growing batches, and lists nothing: what the holder wrote, in order."""
		out: list[LogEntry] = []
		seq, batch = max(0, after) + 1, 1
		while len(out) < limit:
			n = min(batch, limit - len(out))
			read = await asyncio.gather(
				*(self._call("get", self.log_key(seq + i), None) for i in range(n))
			)
			for data in read:
				if not isinstance(data, dict):
					return out
				out.append(_entry(data))
			seq, batch = seq + n, min(4 * batch, 64)
		return out

	async def last_seq(self) -> int:
		"""The number of the log's last entry, 0 if none: one listing."""
		self._lists("its log's end")
		start = f"{self.prefix}log/"
		found = await self._call("keys", start)
		return max(
			(int(k[len(start) :]) for k in found if k[len(start) :].isdigit()),
			default=0,
		)

	def note(
		self,
		kind: str,
		*,
		actor: str = CAMPAIGN_ACTOR,
		agent: str | None = None,
		**detail: Any,  # noqa: ANN401  # what the command or entry says
	) -> asyncio.Future | None:
		"""Append an entry to the log, numbered after the entries before it, if
		this process keeps the log (its holder's); ``None`` if not. The future
		gives its number. Entries are written a few at a time, so a reader may
		find one before the one before it has landed: ``log`` stops at the
		first missing, and a later read goes on from there. A put that fails is
		made again, twice; then the entry is lost, and logged, and written as
		``lost`` before a later entry, or by the next holder."""
		if not self._logging or self.stale:
			return None
		self._log_seq += 1
		entry = {
			"v": _VERSION,
			"seq": self._log_seq,
			"at": time.time(),
			"epoch": self.epoch,
			"kind": kind,
			"actor": actor,
			"agent": agent,
			"detail": dict(detail),
		}
		put = asyncio.ensure_future(self._append(entry))
		self._log_puts.add(put)
		put.add_done_callback(self._log_puts.discard)
		return put

	async def _flush_log(self) -> None:
		"""Wait for the log's entries on their way, and write the lost ones as
		``lost``, if the store takes them now."""
		await _settle(lambda: self._log_puts)
		await self._fill_lost()

	async def _keep_log(self) -> int:
		"""Take the log for this process, after its last entry; its number.
		Numbers below it with no entry, as those a killed holder had on their
		way, are written as ``lost``: readers stop at none of them."""
		self._lists("its log's end")
		start = f"{self.prefix}log/"
		found = await self._call("keys", start)
		seqs = {int(k[len(start) :]) for k in found if k[len(start) :].isdigit()}
		self._log_seq = max(seqs, default=0)
		self._lost = set(range(1, self._log_seq + 1)) - seqs
		await self._fill_lost()
		self._logging = True
		return self._log_seq

	async def _fill_lost(self) -> None:
		for seq in sorted(self._lost):
			entry = {
				"v": _VERSION,
				"seq": seq,
				"at": time.time(),
				"epoch": self.epoch,
				"kind": "lost",
				"actor": CAMPAIGN_ACTOR,
				"agent": None,
				"detail": {},
			}
			try:
				if await self._call("get", self.log_key(seq), None) is None:
					await self._call("put", self.log_key(seq), entry)
			except Exception as exc:  # the store's: tried again later
				log.debug(
					"campaign %s: lost entry %d not written: %s", self.name, seq, exc
				)
				return
			self._lost.discard(seq)

	async def _append(self, entry: dict) -> int:
		if self._log_room is None:
			self._log_room = asyncio.Semaphore(self._threads)
		error: BaseException | None = None
		async with self._log_room:
			for pause in (0.1, 0.5, None):
				try:
					await self._call("put", self.log_key(entry["seq"]), entry)
					break
				except StaleEpoch:
					return entry["seq"]  # the newer epoch logs from here on
				except Exception as exc:
					error = exc
					if pause is not None:
						await asyncio.sleep(pause)
			else:
				self._lost.add(entry["seq"])
				log.warning(
					"campaign %s lost log entry %d, %s (%s): it is written as lost "
					"once the store takes it",
					self.name,
					entry["seq"],
					entry["kind"],
					_error(error),
				)
				return entry["seq"]
			if self._lost:
				await self._fill_lost()
		return entry["seq"]

	# --- messages ---------------------------------------------------------------------

	def message_key(self, agent_id: str, key: str) -> str:
		"""The store key of a message to an agent, by its command's key."""
		return f"{self.prefix}inbox/{_escape(agent_id)}/{key}"

	async def messages(
		self, agent_id: str | None = None
	) -> list[tuple[str, str, dict]]:
		"""The messages sent to an agent, or to every agent, that it has not
		read for good yet: ``(agent, command key, {"text", "actor", "at"})``,
		in the order sent. One leaves once the agent's next suspension or end
		after it read it is recorded."""
		self._lists("its messages")
		start = f"{self.prefix}inbox/"
		if agent_id is not None:
			start += _escape(agent_id) + "/"
		found = await self._call("keys", start)
		read = await asyncio.gather(*(self._call("get", k, None) for k in found))
		out = []
		for k, data in zip(found, read, strict=True):
			agent, _, key = k[len(f"{self.prefix}inbox/") :].partition("/")
			if isinstance(data, dict) and key and "/" not in key:
				out.append((_unescape(agent), key, data))
		return sorted(out, key=lambda m: m[1])

	def _lists(self, what: str) -> None:
		if getattr(self.backend, "keys", None) is None:
			raise TypeError(
				f"{type(self.backend).__name__} cannot list its keys: a campaign "
				f"reads {what} in a store that can, such as a FileStore"
			)

	# --- tasks ----------------------------------------------------------------------

	def task_key(self, key: str) -> str:
		"""The store key of a task's outcome, by the task's key."""
		return f"{self.prefix}tasks/{key}"

	async def task_outcome(self, key: str) -> TaskOutcome | None:
		"""The outcome kept of the task of ``key``; ``None`` if none."""
		data = await self._call("get", self.task_key(key), None)
		if data is None:
			return None
		return TaskOutcome(
			key=key,
			tool=data["tool"],
			agent_id=data["agent_id"],
			args=data.get("args") or {},
			ok=data["ok"],
			value=data.get("value"),
			error=data.get("error"),
			uid=data.get("uid"),
			epoch=data.get("epoch", 0),
			t_end=data.get("t_end", 0.0),
		)

	async def task_keys(self, prefix: str) -> list[str]:
		"""The keys of the tasks whose outcomes the campaign keeps, of those
		that start with ``prefix``, sorted; none in a store that cannot list
		its keys."""
		if getattr(self.backend, "keys", None) is None:
			return []
		start = f"{self.prefix}tasks/"
		found = await self._call("keys", start + prefix)
		return [k[len(start) :] for k in found]

	def keep_task(
		self,
		key: str,
		info: TaskInfo,
		uid: str | None,
		value: Any = None,
		error: BaseException | None = None,
	) -> asyncio.Future:
		"""Keep a task's outcome: its value, or, given ``error``, its error. The
		put begins now, as a task of its own, which ``flush`` waits for: a
		caller that stops waiting leaves it to land. A value that cannot be
		pickled is not kept, nor is an error, which is kept as a
		``RuntimeError`` with its type and message when it cannot be unpickled
		as it is. A store that fails is logged: the task's outcome stands, and
		only a process that resumes its agent runs it again."""
		data = {
			"v": _VERSION,
			"tool": info.tool,
			"agent_id": info.agent_id,
			"args": dict(info.args),
			"ok": error is None,
			"value": value,
			"error": None if error is None else _portable(error),
			"uid": uid,
			"epoch": self.epoch,
			"t_end": time.time(),
		}
		put = asyncio.ensure_future(self._keep_task(key, data))
		self._kept.add(put)
		put.add_done_callback(self._kept.discard)
		return put

	async def _keep_task(self, key: str, data: dict) -> None:
		try:
			await self._call("put", self.task_key(key), data)
		except Exception as exc:
			log.warning(
				"could not keep task %s's outcome in campaign %s (%s: %s): a process "
				"that resumes its agent runs it again",
				key,
				self.name,
				type(exc).__name__,
				exc,
			)

	# --- the store ------------------------------------------------------------------

	async def _call(self, name: str, *args: Any, fenced: bool = True) -> Any:  # noqa: ANN401
		"""The store's call ``name(*args)``, off the event loop. Writes go
		through this epoch's view of the store, refused once it is stale,
		unless not ``fenced``."""
		target = self._guard if fenced and name in _WRITES else self.backend
		if hasattr(self.backend, "a" + name) and hasattr(target, "a" + name):
			return await getattr(target, "a" + name)(*args)
		if self._executor is None:
			self._executor = ThreadPoolExecutor(
				max_workers=self._threads, thread_name_prefix="flowgentic-campaign"
			)
			self._finalizer = weakref.finalize(
				self, self._executor.shutdown, wait=False
			)
		call = partial(getattr(target, name), *args)
		return await asyncio.get_running_loop().run_in_executor(self._executor, call)


async def _settle(pending: Callable[[], Iterable[asyncio.Future]]) -> None:
	"""Wait for the futures ``pending()`` gives, round by round, until a
	round finds none of them on its way; their errors are taken. A future
	added after that round, as by a done callback of its futures, is not
	waited for. Each round that waits has a future on its way: since Python
	3.12, ``gather`` of futures that have all ended returns without yielding
	to the event loop, so the callbacks that take them out of ``pending()``
	would not run, and a loop until ``pending()`` is empty would never end."""
	while True:
		futures = list(pending())
		on_their_way = any(not f.done() for f in futures)
		await asyncio.gather(*futures, return_exceptions=True)
		if not on_their_way:
			return


def _record(agent_id: str, data: dict) -> AgentRecord:
	return AgentRecord(
		decisions=dict(data.get("decisions") or {}),
		id=agent_id,
		status=data.get("status", "queued"),
		input=data.get("input"),
		waits=tuple(data.get("waits") or ()),
		suspensions=data.get("suspensions", 0),
		output=data.get("output"),
		error=data.get("error"),
		callback_error=data.get("callback_error"),
		interrupts=tuple(data.get("interrupts") or ()),
		epoch=data.get("epoch", 0),
		updated=data.get("updated", 0.0),
		model_calls=data.get("model_calls", 0),
		restart=bool(data.get("restart")),
		answers=dict(data.get("answers") or {}),
	)


def _entry(data: dict) -> LogEntry:
	detail = data.get("detail")
	return LogEntry(
		seq=data["seq"],
		at=data.get("at", 0.0),
		kind=data.get("kind", ""),
		actor=data.get("actor", ""),
		agent=data.get("agent"),
		detail=dict(detail) if isinstance(detail, Mapping) else {},
		epoch=data.get("epoch", 0),
	)


def _error(exc: BaseException | None) -> str:
	return "" if exc is None else f"{type(exc).__name__}: {exc}"


def _portable(error: BaseException) -> BaseException:
	"""``error``, if it comes back from a pickle as it went in; else a
	``RuntimeError`` that says what it was."""
	try:
		# Our own bytes, back at once.
		back = pickle.loads(pickle.dumps(error))  # nosec B301
		same = type(back) is type(error) and str(back) == str(error)
	except Exception:  # any failure: the fallback below
		same = False
	return error if same else RuntimeError(f"{type(error).__name__}: {error}")


def _escape(part: str) -> str:
	return part.replace("%", "%25").replace("/", "%2F")


def _unescape(part: str) -> str:
	return part.replace("%2F", "/").replace("%25", "%")


def _held(name: str, lease: Mapping[str, Any]) -> str:
	left = max(0.0, float(lease.get("expires", 0)) - time.time())
	return (
		f"campaign {name} is held by epoch {lease.get('epoch')}, "
		f"{lease.get('owner')}, whose lease ends in {left:.0f} s unless it renews "
		"it: open(take_over=True) to take it over"
	)


def _owner() -> str:
	"""This process: its host, its pid, and its Slurm job, if it has one."""
	owner = f"{socket.gethostname()}:{os.getpid()}"
	job = os.environ.get("SLURM_JOB_ID")
	return f"{owner}:slurm-{job}" if job else owner


class _Fence:
	"""A campaign's epoch, whether it is stale, and the store as the epoch
	writes to it: what its guard needs, without the campaign itself, which
	it names by a weak reference."""

	__slots__ = ("campaign", "epoch", "name", "stale", "writer")

	def __init__(self, campaign: Campaign, store: Any) -> None:  # noqa: ANN401
		self.campaign = weakref.ref(campaign)
		self.name = campaign.name
		self.epoch = 0
		self.stale = False
		self.writer = store


class _Guard:
	"""A campaign's writes: through its epoch's view of the store, if the
	store fences writes, and refused once the campaign is stale."""

	def __init__(self, fence: _Fence) -> None:
		self._fence = fence

	def _target(self) -> Any:  # noqa: ANN401
		f = self._fence
		if f.stale:
			raise StaleEpoch(f"epoch {f.epoch} of campaign {f.name} is stale")
		return f.writer

	def _stale(self, exc: StaleEpoch) -> None:
		campaign = self._fence.campaign()
		if campaign is None:
			self._fence.stale = True
		else:
			campaign._stale(str(exc))

	def put(self, key: str, value: Any) -> None:  # noqa: ANN401
		try:
			self._target().put(key, value)
		except StaleEpoch as exc:
			self._stale(exc)
			raise

	def delete(self, key: str) -> None:
		try:
			self._target().delete(key)
		except StaleEpoch as exc:
			self._stale(exc)
			raise

	def create(self, key: str, value: Any) -> bool:  # noqa: ANN401
		try:
			return self._target().create(key, value)
		except StaleEpoch as exc:
			self._stale(exc)
			raise

	async def aput(self, key: str, value: Any) -> None:  # noqa: ANN401
		try:
			await self._target().aput(key, value)
		except StaleEpoch as exc:
			self._stale(exc)
			raise

	async def adelete(self, key: str) -> None:
		try:
			await self._target().adelete(key)
		except StaleEpoch as exc:
			self._stale(exc)
			raise


class _View:
	"""A store's keys under a prefix, as a store of their own; its writes
	through ``writes``, the store by default."""

	def __init__(self, store: KeyValueStore, prefix: str, writes: Any = None) -> None:  # noqa: ANN401
		self._store = store
		self._writes = store if writes is None else writes
		self.prefix = prefix

	def get(self, key: str, default: Any = MISSING) -> Any:
		return self._store.get(self.prefix + key, default)

	def put(self, key: str, value: Any) -> None:
		self._writes.put(self.prefix + key, value)

	def delete(self, key: str) -> None:
		self._writes.delete(self.prefix + key)

	def contains(self, key: str) -> bool:
		return self._store.contains(self.prefix + key)

	def keys(self, prefix: str = "") -> list[str]:
		n = len(self.prefix)
		return [k[n:] for k in self._store.keys(self.prefix + prefix)]


class _AsyncView(_View):
	"""A view of a store that has async calls, with its async calls."""

	async def aget(self, key: str, default: Any = MISSING) -> Any:
		return await self._store.aget(self.prefix + key, default)

	async def aput(self, key: str, value: Any) -> None:
		await self._writes.aput(self.prefix + key, value)

	async def adelete(self, key: str) -> None:
		await self._writes.adelete(self.prefix + key)

	async def acontains(self, key: str) -> bool:
		return await self._store.acontains(self.prefix + key)


def _view(store: KeyValueStore, prefix: str, writes: Any = None) -> KeyValueStore:  # noqa: ANN401
	async_calls = all(
		hasattr(store, f"a{n}") for n in ("get", "put", "delete", "contains")
	)
	return (_AsyncView if async_calls else _View)(store, prefix, writes)


from flowgentic.campaign.holder import Holder  # noqa: E402  # it uses the above
