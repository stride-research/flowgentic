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
  any runs. One process should hold a campaign at a time: ``open``, which the
  host calls, takes the next ``epoch``, and every record it writes carries
  it, but nothing yet stops an older process that still runs.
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
  such as a bound on each agent's model calls over all its runs, for what
  steers the campaign to check against ``AgentRecord.model_calls``.

Its keys, in the store given, start with ``campaign/<name>/``: ``meta``, then
``agents/<id>`` (``/`` and ``%`` in an id written ``%2F`` and ``%25``),
``tasks/<task key>``, and ``state/``, the runner's. A record is a dict of
plain values, so that a later version reads its fields; its input, output,
interruptions and task values are pickled as they are, and reading them needs
their classes, Flowgentic's ``LoopOutput`` and ``Interruption`` among them.

Listing the agents (``agents``) needs a store that lists its keys, as
``MemoryStore`` and ``FileStore`` do. The store's calls run off the event loop:
its own async calls, if it has them, or calls on the campaign's threads.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import pickle  # nosec B403
import socket
import time
import uuid
import weakref
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any

from flowgentic.store import MISSING, KeyValueStore

if TYPE_CHECKING:
	from flowgentic.host import Agent, AgentResult, Suspended
	from flowgentic.tools import TaskInfo

__all__ = ["ENDED", "AgentRecord", "Campaign", "TaskOutcome"]

log = logging.getLogger(__name__)

ENDED = frozenset({"done", "failed", "interrupted", "cancelled"})
"""The statuses of an agent that has ended: it is not run again."""

_VERSION = 1

# What a store's put raises for a value pickle cannot take.
_UNPICKLABLE = (pickle.PicklingError, TypeError, AttributeError)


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

	@property
	def ended(self) -> bool:
		"""Whether the agent has ended: it is not run again."""
		return self.status in ENDED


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
		self.store: KeyValueStore = _view(store, self.prefix + "state/")
		self.epoch = 0
		self.owner: str | None = None
		self.uid: str | None = None
		self.limits: dict[str, Any] = {}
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

	async def open(self, *, limits: Mapping[str, Any] | None = None) -> int:
		"""Take the campaign for this process: the next epoch, written to its
		meta with this process as the owner. Its epoch. The first open gives
		the campaign its uid. ``limits``, given, replace the limits the meta
		keeps; not given, those kept stand (``limits``)."""
		meta = await self.meta() or {"name": self.name, "created": time.time()}
		self.epoch = int(meta.get("epoch", 0)) + 1
		self.owner = _owner()
		meta.update(epoch=self.epoch, owner=self.owner, opened=time.time())
		meta.setdefault("uid", uuid.uuid4().hex)
		if limits is not None:
			meta["limits"] = dict(limits)
		meta["v"] = _VERSION
		await self._call("put", self.prefix + "meta", meta)
		self.uid = meta["uid"]
		self.limits = dict(meta.get("limits") or {})
		return self.epoch

	async def meta(self) -> dict | None:
		"""The campaign's meta: its name, uid, epoch and owner, and its
		``limits``; ``None`` if it has never been opened."""
		return await self._call("get", self.prefix + "meta", None)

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
		"""End the campaign's threads, once their calls end."""
		finalizer, self._finalizer = self._finalizer, None
		self._executor = None
		if finalizer is not None:
			finalizer()  # shuts the pool down, once

	# --- agents ---------------------------------------------------------------------

	def agent_key(self, agent_id: str) -> str:
		"""The store key of an agent's record."""
		return f"{self.prefix}agents/{_escape(agent_id)}"

	async def add(self, agents: Iterable[Agent]) -> int:
		"""Queue the agents the campaign has no record of; how many it queued."""
		agents = list(agents)
		known = await asyncio.gather(*(self.record(a.id) for a in agents))
		new = [a for a, record in zip(agents, known, strict=True) if record is None]
		await asyncio.gather(
			*(self._write(a.id, {"status": "queued", "input": a.input}) for a in new)
		)
		return len(new)

	async def record(self, agent_id: str) -> AgentRecord | None:
		"""The agent's record; ``None`` if the campaign has none."""
		data = await self._call("get", self.agent_key(agent_id), None)
		return None if data is None else _record(agent_id, data)

	async def agents(self) -> list[AgentRecord]:
		"""Every agent's record, by id."""
		keys = getattr(self.backend, "keys", None)
		if keys is None:
			raise TypeError(
				f"{type(self.backend).__name__} cannot list its keys: a campaign "
				"lists its agents in a store that can, such as a FileStore"
			)
		start = f"{self.prefix}agents/"
		found = await self._call("keys", start)
		ids = [_unescape(k[len(start) :]) for k in found if "/" not in k[len(start) :]]
		records = await asyncio.gather(*(self.record(i) for i in ids))
		return sorted((r for r in records if r is not None), key=lambda r: r.id)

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
		return self._write(agent.id, data, unrun=not ran)

	def left(self, agent: Agent, model_calls: int) -> asyncio.Future:
		"""Record the model calls of an agent that left this process, as
		``suspended``: its status, its waits and its suspensions stay as its
		last write left them, and one with no record is recorded ``queued``.
		A record of an end stands."""
		return self._write(
			agent.id,
			{"status": "queued", "input": agent.input, "model_calls": model_calls},
			merge=True,
		)

	async def flush(self) -> None:
		"""Wait for the writes on their way: agents' records and tasks'
		outcomes."""
		while self._writes or self._kept:
			await asyncio.gather(
				*self._writes.values(), *self._kept, return_exceptions=True
			)

	def _write(
		self, agent_id: str, data: dict, *, unrun: bool = False, merge: bool = False
	) -> asyncio.Future:
		"""Write the agent's record, after its earlier writes, as a task of its
		own: a caller that stops waiting leaves it to land. Its error goes to
		the caller that awaits it. ``unrun``: the agent did not run in this
		process, so the record it replaces says more (``ended``). ``merge``:
		``data``'s ``model_calls`` go into the record there is, if any, and
		the rest of ``data`` only makes a new one (``left``)."""
		data.update(v=_VERSION, epoch=self.epoch, updated=time.time())
		before = self._writes.get(agent_id)
		write = asyncio.ensure_future(
			self._write_after(before, agent_id, data, unrun, merge)
		)
		self._writes[agent_id] = write
		write.add_done_callback(partial(self._written, agent_id))
		return write

	async def _write_after(
		self,
		before: asyncio.Future | None,
		agent_id: str,
		data: dict,
		unrun: bool,
		merge: bool = False,
	) -> None:
		if before is not None:
			# However it ended: ``wait`` raises nothing of it.
			await asyncio.wait({before})
		key = self.agent_key(agent_id)
		if merge:
			old = await self._call("get", key, None)
			if isinstance(old, dict):
				if old.get("status") in ENDED:
					return  # it ended: that end stands
				data = {
					**old,
					"model_calls": data["model_calls"],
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

	def _written(self, agent_id: str, write: asyncio.Future) -> None:
		if self._writes.get(agent_id) is write:
			del self._writes[agent_id]
		if not write.cancelled():
			write.exception()  # read by whoever awaits it, or by no one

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

	async def _call(self, name: str, *args: Any) -> Any:
		"""The store's call ``name(*args)``, off the event loop."""
		acall = getattr(self.backend, "a" + name, None)
		if acall is not None:
			return await acall(*args)
		if self._executor is None:
			self._executor = ThreadPoolExecutor(
				max_workers=self._threads, thread_name_prefix="flowgentic-campaign"
			)
			self._finalizer = weakref.finalize(
				self, self._executor.shutdown, wait=False
			)
		call = partial(getattr(self.backend, name), *args)
		return await asyncio.get_running_loop().run_in_executor(self._executor, call)


def _record(agent_id: str, data: dict) -> AgentRecord:
	return AgentRecord(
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
	)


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


def _owner() -> str:
	"""This process: its host, its pid, and its Slurm job, if it has one."""
	owner = f"{socket.gethostname()}:{os.getpid()}"
	job = os.environ.get("SLURM_JOB_ID")
	return f"{owner}:slurm-{job}" if job else owner


class _View:
	"""A store's keys under a prefix, as a store of their own."""

	def __init__(self, store: KeyValueStore, prefix: str) -> None:
		self._store = store
		self.prefix = prefix

	def get(self, key: str, default: Any = MISSING) -> Any:
		return self._store.get(self.prefix + key, default)

	def put(self, key: str, value: Any) -> None:
		self._store.put(self.prefix + key, value)

	def delete(self, key: str) -> None:
		self._store.delete(self.prefix + key)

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
		await self._store.aput(self.prefix + key, value)

	async def adelete(self, key: str) -> None:
		await self._store.adelete(self.prefix + key)

	async def acontains(self, key: str) -> bool:
		return await self._store.acontains(self.prefix + key)


def _view(store: KeyValueStore, prefix: str) -> KeyValueStore:
	async_calls = all(
		hasattr(store, f"a{n}") for n in ("get", "put", "delete", "contains")
	)
	return (_AsyncView if async_calls else _View)(store, prefix)
