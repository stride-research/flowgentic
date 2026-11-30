"""Key-value stores in the allocation's memory: RaDEX, or a dictionary in-process.

A ``KeyValueStore`` holds picklable values under string keys. The LangGraph
checkpointer (``flowgentic.langgraph.KeyValueSaver``) keeps agents' state in
one, and tools can share tensors through the same client.

- ``RadexStore``: RaDEX's client on a Dragon distributed dictionary.
  ``RadexStore.attach(descriptor)`` returns this process's one client for that
  dictionary: every attach costs Dragon channels, so a process attaches once.
  RaDEX is built from source; it is imported only when a store is attached.
  A call that times out, as on a node that is slow for a while, is made again,
  after a pause that grows, until ``deadline`` seconds have passed since the
  call was made: a slow manager delays its callers, and only one that stays
  silent fails them. A sync call made on an event loop's thread is tried once,
  as a loop must not wait for the pauses. Its async calls (``aget``, ``aput``,
  ...) go to Dragon from a pool of clients, one call at a time for each of the
  dictionary's managers: a manager that does not answer holds the calls for its
  own keys, and the others go on.
- ``MemoryStore``: a dictionary in this process, for tests and local runs. It
  pickles values as RaDEX does, so callers share no objects.

Values are pickled: a store must be trusted by every process that reads it,
which holds for a store inside one job's allocation.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import os

# Values come from processes of the same job.
import pickle  # nosec B403
import random
import threading
import time
import weakref
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol, runtime_checkable

__all__ = [
	"MISSING",
	"AsyncKeyValueStore",
	"KeyValueStore",
	"MemoryStore",
	"RadexStore",
]

log = logging.getLogger(__name__)


class _Missing:
	def __repr__(self) -> str:
		return "MISSING"


MISSING: Any = _Missing()
"""The default of ``get``: raise ``KeyError`` for a missing key."""


@runtime_checkable
class KeyValueStore(Protocol):
	"""What the checkpointer needs from a store.

	A store must be safe to call from several threads at once. ``LoopRunner``
	calls a store that has no async calls (``AsyncKeyValueStore``) from its
	``store_threads`` threads, 8 by default, and a call that waits holds only
	its own thread. ``MemoryStore`` and ``RadexStore`` are safe; a store of
	your own needs a lock around what its calls share, or ``store_threads=0``,
	which calls it on the event loop, one call at a time."""

	def get(self, key: str, default: Any = MISSING) -> Any:
		"""The value under ``key``; ``default`` if missing, or ``KeyError``."""
		...

	def put(self, key: str, value: Any) -> None:
		"""Store ``value`` under ``key``, replacing any value there."""
		...

	def delete(self, key: str) -> None:
		"""Remove ``key``. A missing key is not an error."""
		...

	def contains(self, key: str) -> bool:
		"""Whether ``key`` holds a value."""
		...


@runtime_checkable
class AsyncKeyValueStore(Protocol):
	"""A store whose calls an event loop can await: each waits only for itself.
	``LoopRunner`` uses them when the store has them."""

	async def aget(self, key: str, default: Any = MISSING) -> Any: ...

	async def aput(self, key: str, value: Any) -> None: ...

	async def adelete(self, key: str) -> None: ...

	async def acontains(self, key: str) -> bool: ...


class MemoryStore:
	"""A dictionary in this process, shared by its threads."""

	def __init__(self) -> None:
		self._d: dict[str, bytes] = {}
		self._lock = threading.Lock()

	def get(self, key: str, default: Any = MISSING) -> Any:
		with self._lock:
			data = self._d.get(key)
		if data is None:
			if default is MISSING:
				raise KeyError(key)
			return default
		# Written by this store.
		return pickle.loads(data)  # nosec B301

	def put(self, key: str, value: Any) -> None:
		data = pickle.dumps(value, protocol=5)
		with self._lock:
			self._d[key] = data

	def delete(self, key: str) -> None:
		with self._lock:
			self._d.pop(key, None)

	def contains(self, key: str) -> bool:
		with self._lock:
			return key in self._d

	def put_tensor(self, key: str, array: Any) -> None:
		"""Store an array as float64. Tensors need NumPy, as RaDEX's client does."""
		import numpy as np

		self.put(key, np.array(array, dtype=np.float64))

	def get_tensor(self, key: str) -> Any:
		return self.get(key)

	def keys(self) -> list[str]:
		with self._lock:
			return list(self._d)


class RadexStore:
	"""RaDEX's Dragon client, as a ``KeyValueStore``. Use ``attach``.

	``timeout``: seconds each of Dragon's operations in a call may take, RaDEX's
	attach timeout. A call whose operation times out is made again, after 0.25 s,
	then twice as long each time up to 5 s, until ``deadline`` seconds have
	passed since the call was made, its wait for a lane included; then the last
	timeout is raised, or, for a call that waited that long for a lane, a
	timeout of the same kind. The last attempt begins before the deadline and
	can end up to ``timeout`` after it. Every call is safe to make again: a put replaces,
	and a delete checks first. A sync call made on the thread of a running
	event loop is tried once, as in 0.6.0: the loop would wait for every pause,
	and so would all its agents. ``timeouts``: the times a call's operation, or
	its wait for a lane, timed out.

	Its calls (``get``, ``put``, ...) share one client, which makes one call at
	a time: a call that waits for a manager that does not answer holds every
	other call of the process. Its async calls (``aget``, ``aput``, ``adelete``,
	``acontains``, ``aput_tensor``, ``aget_tensor``) do not. Each runs on one of
	``clients`` threads, each with a client of its own, and waits off the event
	loop. With a RaDEX that tells which manager holds a key
	(``DragonClient.manager_of``), each manager has a lane: one async call at a
	time per manager and event loop, which waits for its lane on the event
	loop. A call on two managers (a tensor's value and its metadata) takes both
	lanes at once, and waits for a busy one holding neither. A manager that
	does not answer then holds one thread, the calls for its own keys and at
	most one other lane, that of the call in flight; the others go on. Between
	attempts, a call holds its lanes and no thread. A cancelled call keeps its
	lanes until its thread's call ends, so a later call for the manager does
	not overtake it. ``lanes``: whether the async calls have them.
	"""

	_clients: dict[str, RadexStore] = {}
	_clients_lock = threading.Lock()

	def __init__(
		self,
		descriptor: str,
		timeout: int = 30,
		deadline: float = 600.0,
		clients: int = 8,
	) -> None:
		if clients < 1:
			raise ValueError("clients must be at least 1")
		if not deadline >= 0:  # not for a NaN either; infinity is allowed
			raise ValueError("deadline must be 0 or more")
		try:
			from radex import exceptions as radex_exceptions
			from radex.clients.core import DragonClient
			from radex.exceptions import KeyNotFoundError
			from radex.handles.handles import IncomingHandle, OutgoingHandle
		except ModuleNotFoundError as exc:
			# Only RaDEX itself missing; a partial build keeps its own error.
			if exc.name != "radex":
				raise
			raise ModuleNotFoundError(
				"RadexStore needs RaDEX's Python client, which is built from source "
				"with its C++ core: see https://github.com/radical-cybertools/radex",
				name=exc.name,
			) from exc
		self._client = DragonClient(descriptor, timeout)
		self._missing = KeyNotFoundError
		# A RaDEX without its own TimeoutError has nothing to make again.
		self._slow = getattr(radex_exceptions, "TimeoutError", None) or ()
		self._in = IncomingHandle
		self._out = OutgoingHandle
		self.timeout = timeout
		self.deadline = deadline
		self.timeouts = 0
		self._count = threading.Lock()
		self._descriptor = descriptor
		self._new_client = DragonClient
		# The async calls: their threads, each with its client, and the lanes.
		self._clients_n = clients
		self._executor: ThreadPoolExecutor | None = None
		self._executor_lock = threading.Lock()
		self._own = threading.local()
		self.lanes = hasattr(DragonClient, "manager_of")
		# Hashing a key sends nothing, but it takes its client's mutex: a
		# client of its own answers while the others wait for managers.
		self._hasher = DragonClient(descriptor, timeout) if self.lanes else None
		self._lanes: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, _Lanes] = (
			weakref.WeakKeyDictionary()
		)

	@classmethod
	def attach(
		cls,
		descriptor: str,
		timeout: int = 30,
		deadline: float = 600.0,
		clients: int = 8,
	) -> RadexStore:
		"""This process's store for the dictionary ``descriptor`` names; the
		first attach's ``timeout``, ``deadline`` and ``clients`` hold for the
		process."""
		with cls._clients_lock:
			store = cls._clients.get(descriptor)
			if store is None:
				store = cls._clients[descriptor] = cls(
					descriptor, timeout, deadline, clients
				)
			return store

	def _again(self, what: str, key: str, call: Callable[[], Any]) -> Any:
		"""``call()``, made again after a timeout until ``deadline`` (see the class).
		Not on an event loop's thread: there, every pause holds the loop, and with
		it every agent of the process, so the call is tried once."""
		start = time.monotonic()
		pause = 0.25
		may_retry = not _on_a_loop()
		while True:
			try:
				return call()
			except self._slow:
				if not self._timed_out(what, key, start, pause, may_retry):
					raise
				time.sleep(_spread(pause))
				pause = min(2 * pause, 5.0)

	def _timed_out(
		self, what: str, key: str, start: float, pause: float, may_retry: bool = True
	) -> bool:
		"""Count and log a timeout; whether the call has time to be made again."""
		waited = time.monotonic() - start
		again = may_retry and waited + pause <= self.deadline
		self._note_timeout(
			"the store's %s of %r timed out after %.0f s; %s",
			what,
			key,
			waited,
			f"again in {pause:.2f} s" if again else "not tried again",
		)
		return again

	def _note_timeout(self, message: str, *args: object) -> None:
		"""Count a timeout. The first of a store is logged as a warning, however
		the call goes on, the others at debug."""
		with self._count:
			self.timeouts += 1
			first = self.timeouts == 1
		log.log(logging.WARNING if first else logging.DEBUG, message, *args)

	def _lane_timeout(self, what: str, key: str, start: float) -> Exception:
		"""The error of a call that waited for its lanes until its deadline: RaDEX's
		timeout, as for one that timed out on its manager."""
		waited = time.monotonic() - start
		self._note_timeout(
			"the store's %s of %r waited %.0f s for its manager's lane, and timed out",
			what,
			key,
			waited,
		)
		error = self._slow if isinstance(self._slow, type) else TimeoutError
		return error(
			f"the store's {what} of {key!r} waited {waited:.0f} s for its manager's "
			f"lane: deadline of {self.deadline:.0f} s"
		)

	# --- async calls ---------------------------------------------------------------

	async def aget(self, key: str, default: Any = MISSING) -> Any:
		try:
			return await self._acall("get", key, False, lambda c: c.get_picklable(key))
		except self._missing as exc:
			if default is MISSING:
				raise KeyError(key) from exc
			return default

	async def aput(self, key: str, value: Any) -> None:
		await self._acall("put", key, False, lambda c: c.put_picklable(key, value))

	async def adelete(self, key: str) -> None:
		def delete(client: Any) -> None:
			if client.contains(key):
				client.delete_item(self._out(key))

		await self._acall("delete", key, True, delete)

	async def acontains(self, key: str) -> bool:
		return await self._acall("contains", key, False, lambda c: c.contains(key))

	async def aput_tensor(self, key: str, array: Any) -> None:
		"""Store an array as a float64 tensor."""
		import numpy as np

		value = np.ascontiguousarray(array, dtype=np.float64)
		await self._acall(
			"put", key, True, lambda c: c.put_tensor(self._out(key), value)
		)

	async def aget_tensor(self, key: str) -> Any:
		try:
			return await self._acall(
				"get", key, True, lambda c: c.get_tensor(self._in(key))
			)
		except self._missing as exc:
			raise KeyError(key) from exc

	async def _acall(
		self, what: str, key: str, typed: bool, call: Callable[[Any], Any]
	) -> Any:
		"""``call(client)`` on a thread with a client of its own, in the lanes of
		the managers it waits for, made again after a timeout as ``_again`` does.
		``typed``: whether the call is also on the key's metadata, where RaDEX
		keeps a typed value's (a tensor's) shape, under a key of its own. The
		deadline counts from here, the wait for the lanes included.

		A call cancelled while on its thread goes on there, and its lanes stay
		taken until it ends: a later call for the manager must not overtake it,
		or a put that was cancelled could land after a delete. The lanes go back
		from the thread call's own done callback, which also runs for a call
		cancelled before it started."""
		loop = asyncio.get_running_loop()
		start = time.monotonic()
		lanes = self._lanes_of(loop)
		managers = self._managers_of(key, typed)
		try:
			await lanes.take(managers, start + self.deadline)
		except _NoLane:
			raise self._lane_timeout(what, key, start) from None
		held = True  # whether this coroutine gives the lanes back
		try:
			pause = 0.25
			while True:
				running = self._threads().submit(self._on_own_client, call)
				try:
					return await asyncio.wrap_future(running, loop=loop)
				except asyncio.CancelledError:
					held = False
					running.add_done_callback(
						lambda _: lanes.give_from_thread(loop, managers)
					)
					raise
				except self._slow:
					if not self._timed_out(what, key, start, pause):
						raise
					await asyncio.sleep(_spread(pause))
					pause = min(2 * pause, 5.0)
		finally:
			if held:
				lanes.give(managers)

	def _lanes_of(self, loop: asyncio.AbstractEventLoop) -> _Lanes:
		lanes = self._lanes.get(loop)
		if lanes is None:
			lanes = self._lanes[loop] = _Lanes()
		return lanes

	def _managers_of(self, key: str, typed: bool) -> frozenset[int]:
		"""The managers a call on ``key`` waits for; none without lanes."""
		if self._hasher is None:
			return frozenset()
		keys = (key, _METADATA + key) if typed else (key,)
		return frozenset(self._hasher.manager_of(k) for k in keys)

	def _threads(self) -> ThreadPoolExecutor:
		if self._executor is None:
			with self._executor_lock:
				if self._executor is None:
					executor = ThreadPoolExecutor(
						max_workers=self._clients_n, thread_name_prefix="radex-store"
					)
					weakref.finalize(self, executor.shutdown, wait=False)
					self._executor = executor
		return self._executor

	def _on_own_client(self, call: Callable[[Any], Any]) -> Any:
		"""``call`` with this thread's client, attached on the thread's first call."""
		client = getattr(self._own, "client", None)
		if client is None:
			client = self._own.client = self._new_client(self._descriptor, self.timeout)
		return call(client)

	# --- calls ---------------------------------------------------------------------

	def get(self, key: str, default: Any = MISSING) -> Any:
		try:
			return self._again("get", key, lambda: self._client.get_picklable(key))
		except self._missing as exc:
			if default is MISSING:
				raise KeyError(key) from exc
			return default

	def put(self, key: str, value: Any) -> None:
		self._again("put", key, lambda: self._client.put_picklable(key, value))

	def delete(self, key: str) -> None:
		# Deleting a missing key blocks for the attach timeout: check first, in
		# every attempt, as an earlier one may have deleted it.
		def delete() -> None:
			if self._client.contains(key):
				self._client.delete_item(self._out(key))

		self._again("delete", key, delete)

	def contains(self, key: str) -> bool:
		return self._again("contains", key, lambda: self._client.contains(key))

	def put_tensor(self, key: str, array: Any) -> None:
		"""Store an array as a float64 tensor."""
		import numpy as np

		value = np.ascontiguousarray(array, dtype=np.float64)
		self._again("put", key, lambda: self._client.put_tensor(self._out(key), value))

	def get_tensor(self, key: str) -> Any:
		try:
			return self._again(
				"get", key, lambda: self._client.get_tensor(self._in(key))
			)
		except self._missing as exc:
			raise KeyError(key) from exc


# RaDEX keeps a typed value's metadata under this prefix and the value's key.
_METADATA = "metadata::"


class _NoLane(Exception):
	"""A call ran out of time waiting for its lanes."""


class _Lanes:
	"""The managers the async calls of one event loop are using: one call at a
	time per manager. A call takes the lanes of all its managers at once, and
	waits for a busy one holding none: a call that waits for a manager that
	does not answer holds no other manager's lane."""

	def __init__(self) -> None:
		self._busy: set[int] = set()
		self._waiting: dict[int, list[asyncio.Future[None]]] = {}

	async def take(self, managers: frozenset[int], until: float) -> None:
		"""Take the lanes of ``managers``, waiting for a busy one until the
		monotonic time ``until``; ``_NoLane`` then. Free lanes are taken at once,
		whatever the time."""
		loop = asyncio.get_running_loop()
		while True:
			busy = next((m for m in managers if m in self._busy), None)
			if busy is None:
				self._busy.update(managers)
				return
			left = until - time.monotonic()
			if left <= 0:
				raise _NoLane
			freed = loop.create_future()
			waiting = self._waiting.setdefault(busy, [])
			waiting.append(freed)
			try:
				# Not ``wait_for``: on Python 3.11 it returns normally, and swallows
				# the cancel, when its waiter is cancelled just after ``give`` freed
				# the lane, and the call would run that was cancelled.
				await asyncio.wait({freed}, timeout=None if left == math.inf else left)
				woken = freed.done()
			finally:
				# A call that stops waiting, timed out or cancelled, leaves the list.
				freed.cancel()
				with contextlib.suppress(ValueError):
					waiting.remove(freed)
				if not waiting and self._waiting.get(busy) is waiting:
					del self._waiting[busy]
			if not woken:
				raise _NoLane

	def give(self, managers: frozenset[int]) -> None:
		# Every call that waits for a freed lane looks again: the first to run
		# takes it, if its other lanes are free; the others wait again.
		for m in managers:
			self._busy.discard(m)
			for freed in self._waiting.pop(m, ()):
				if not freed.done():
					freed.set_result(None)

	def give_from_thread(
		self, loop: asyncio.AbstractEventLoop, managers: frozenset[int]
	) -> None:
		"""``give``, on ``loop``, from any thread: where a call that was cancelled
		ends."""
		try:
			loop.call_soon_threadsafe(self.give, managers)
		except RuntimeError:
			pass  # the loop is closed: its calls are gone with it


def _on_a_loop() -> bool:
	"""Whether this thread runs an event loop."""
	try:
		asyncio.get_running_loop()
	except RuntimeError:
		return False
	return True


def _spread(pause: float) -> float:
	"""A pause, spread out: the callers of a manager that answers again should
	not all come back at once."""
	return pause * random.uniform(0.75, 1.25)  # noqa: S311  # nosec B311


def _reset_radex_clients_after_fork() -> None:
	# Dragon channels belong to the attaching process. The inherited lock
	# can also have been held by a thread that did not survive the fork.
	RadexStore._clients = {}
	RadexStore._clients_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
	os.register_at_fork(after_in_child=_reset_radex_clients_after_fork)
