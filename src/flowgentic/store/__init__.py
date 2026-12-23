"""Key-value stores: RaDEX or a dictionary in the allocation's memory, or files
that outlive it.

A ``KeyValueStore`` holds picklable values under string keys. The LangGraph
checkpointer (``flowgentic.langgraph.KeyValueSaver``) keeps agents' state in
one, and tools can share tensors through the same client.

- ``FileStore``: a directory on a filesystem, one file per key. It outlives
  the process, the batch job and the allocation, so a campaign
  (``flowgentic.campaign``) keeps its record in one, on a directory that every
  allocation of the machine sees.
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

``MemoryStore`` and ``FileStore`` also list their keys, ``keys(prefix)``,
which a campaign needs to find its agents; RaDEX's client cannot. Both
``create`` a key only if it is absent, atomically, as a campaign claims its
epochs, and ``MemoryStore``, like the service store
(``flowgentic.store.service``), gives a view whose writes it refuses once a
newer epoch of a campaign is claimed (``fenced``).

Values are pickled: a store must be trusted by every process that reads it,
which holds for a store inside one job's allocation, and for a directory that
only its owner can write.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import errno
import itertools
import logging
import math
import os

# Values come from processes of the same job.
import pickle  # nosec B403
import random
import re
import tempfile
import threading
import time
import weakref
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol, runtime_checkable
from urllib.parse import unquote

__all__ = [
	"MISSING",
	"AsyncKeyValueStore",
	"FileStore",
	"KeyValueStore",
	"MemoryStore",
	"RadexStore",
	"StaleEpoch",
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


class StaleEpoch(RuntimeError):  # noqa: N818  # as KeyError: what happened
	"""A write refused: it came from a process whose epoch of a campaign a
	newer one has replaced (``fenced``)."""


# A campaign's claimed epochs: ``<campaign prefix>epochs/<number>``.
_EPOCH = re.compile(r"(.*/)epochs/(\d+)$")


def epoch_key(prefix: str, epoch: int) -> str:
	"""The key that claims ``epoch`` of the campaign whose keys start with
	``prefix``."""
	return f"{prefix}epochs/{epoch:012d}"


class MemoryStore:
	"""A dictionary in this process, shared by its threads."""

	def __init__(self) -> None:
		self._d: dict[str, bytes] = {}
		self._lock = threading.Lock()
		self._newest: dict[str, int] = {}  # each campaign's newest epoch

	def get(self, key: str, default: Any = MISSING) -> Any:
		data = self.get_pickled(key)
		if data is None:
			if default is MISSING:
				raise KeyError(key)
			return default
		# Written by this store.
		return pickle.loads(data)  # nosec B301

	def put(self, key: str, value: Any) -> None:
		self.put_pickled(key, pickle.dumps(value, protocol=5))

	def create(self, key: str, value: Any) -> bool:
		"""Put ``value`` under ``key`` if it has none, at once; whether it
		did."""
		return self.create_pickled(key, pickle.dumps(value, protocol=5))

	def get_pickled(self, key: str) -> bytes | None:
		"""The value of ``key`` as pickled, or ``None``."""
		with self._lock:
			return self._d.get(key)

	def put_pickled(
		self, key: str, data: bytes, fence: tuple[str, int] | None = None
	) -> None:
		"""Put a value already pickled; with ``fence``, ``(campaign prefix,
		epoch)``, only if no newer epoch is claimed (``StaleEpoch``)."""
		with self._lock:
			self._check(fence)
			self._d[key] = data
			self._claimed(key)

	def create_pickled(
		self, key: str, data: bytes, fence: tuple[str, int] | None = None
	) -> bool:
		with self._lock:
			self._check(fence)
			if key in self._d:
				return False
			self._d[key] = data
			self._claimed(key)
			return True

	def delete(self, key: str, fence: tuple[str, int] | None = None) -> None:
		with self._lock:
			self._check(fence)
			self._d.pop(key, None)

	def fenced(self, prefix: str, epoch: int) -> _Fenced:
		"""This store, its writes refused once an epoch newer than ``epoch``
		is claimed for the campaign whose keys start with ``prefix``: each
		write checks, and writes, under the store's lock."""
		return _Fenced(self, (prefix, epoch))

	def _check(self, fence: tuple[str, int] | None) -> None:
		if fence is not None:
			prefix, epoch = fence
			newest = self._newest.get(prefix, 0)
			if newest > epoch:
				raise StaleEpoch(
					f"epoch {epoch} of campaign {prefix!r} is stale: epoch {newest} "
					"holds it"
				)

	def _claimed(self, key: str) -> None:
		found = _EPOCH.match(key)
		if found is not None:
			prefix, n = found.group(1), int(found.group(2))
			self._newest[prefix] = max(self._newest.get(prefix, 0), n)

	def contains(self, key: str) -> bool:
		with self._lock:
			return key in self._d

	def put_tensor(self, key: str, array: Any) -> None:
		"""Store an array as float64. Tensors need NumPy, as RaDEX's client does."""
		import numpy as np

		self.put(key, np.array(array, dtype=np.float64))

	def get_tensor(self, key: str) -> Any:
		return self.get(key)

	def keys(self, prefix: str = "") -> list[str]:
		"""The keys that start with ``prefix``, sorted."""
		with self._lock:
			return sorted(k for k in self._d if k.startswith(prefix))


class FileStore:
	"""A directory on a filesystem: one file per key, for what must outlive the
	process, its batch job and its allocation. Put it on a filesystem that every
	allocation sees, such as home or project space, not on a node's own disk.

	A key's parts, between its ``/``, are the directories and the name of its
	file, with an upper-case letter written ``^`` and the letter in lower case,
	so that keys differing in case differ on a filesystem that ignores case,
	every other character but a lower-case letter, a digit, ``-``, ``_`` and
	``.`` written ``%`` and its hex code, and the file's name ending in ``~``, so
	a key and a longer key that starts with it never share a path. A part
	written longer than 255 bytes is a ``ValueError``. A put writes the
	value to a file of its own, flushes it to disk with ``fsync`` (unless
	``fsync=False``, for tests), then renames it over the key's file: a reader
	finds the old value or the new one, never part of one, and a process killed
	during a put leaves the old value. A delete leaves the key's directories.

	It is safe to call from several threads, and from several processes on
	different keys; two processes that put the same key race, and the last
	rename wins. Its calls wait on the filesystem: ``LoopRunner`` makes them on
	its store threads, off the event loop."""

	def __init__(self, root: str | os.PathLike[str], *, fsync: bool = True) -> None:
		self.root = Path(root)
		self.root.mkdir(parents=True, exist_ok=True)
		self.fsync = fsync

	def path(self, key: str) -> Path:
		"""The file that holds ``key``'s value. ``ValueError`` for a key with a
		part whose name would be longer than a filesystem allows (255 bytes)."""
		*dirs, name = key.split("/")
		names = [*map(_file_part, dirs), _file_part(name) + _VALUE]
		for part in names:
			if len(part) > _NAME_MAX:
				raise ValueError(
					f"key {key[:80]!r}...: a part written as {len(part)} bytes, more "
					f"than the {_NAME_MAX} a file name may have"
				)
		return self.root.joinpath(*names)

	def get(self, key: str, default: Any = MISSING) -> Any:
		data = self.get_pickled(key)
		if data is None:
			if default is MISSING:
				raise KeyError(key)
			return default
		# Written by a FileStore, in a directory its owner trusts.
		return pickle.loads(data)  # nosec B301

	def put(self, key: str, value: Any) -> None:
		self.put_pickled(key, pickle.dumps(value, protocol=5))

	def create(self, key: str, value: Any) -> bool:
		"""Put ``value`` under ``key`` if it has none, at once; whether it
		did. The value's file is written whole, then linked to the key's
		name, which fails if the key has one: of two processes that create
		the same key, one does. On a filesystem with no hard links, the
		key's file is created exclusively, then written."""
		return self.create_pickled(key, pickle.dumps(value, protocol=5))

	def get_pickled(self, key: str) -> bytes | None:
		"""The value of ``key`` as pickled, or ``None``."""
		try:
			return self.path(key).read_bytes()
		except FileNotFoundError:
			return None

	def put_pickled(self, key: str, data: bytes) -> None:
		"""Put a value already pickled."""
		path = self.path(key)
		tmp = self._written(path, data)
		try:
			os.replace(tmp, path)
		except BaseException:
			with contextlib.suppress(OSError):
				os.unlink(tmp)
			raise
		if self.fsync:
			_fsync_dir(path.parent)

	def create_pickled(self, key: str, data: bytes) -> bool:
		path = self.path(key)
		tmp = self._written(path, data)
		try:
			os.link(tmp, path)
		except FileExistsError:
			return False
		except OSError as exc:
			if exc.errno not in _NO_LINKS:
				raise
			created = self._create_exclusive(path, data)
		else:
			created = True
		finally:
			with contextlib.suppress(OSError):
				os.unlink(tmp)
		if created and self.fsync:
			_fsync_dir(path.parent)
		return created

	def _written(self, path: Path, data: bytes) -> str:
		"""A file of its own beside ``path``, holding ``data``; its name."""
		path.parent.mkdir(parents=True, exist_ok=True)
		# A name no key has: key files never start with a dot.
		fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".", suffix=".tmp")
		try:
			with os.fdopen(fd, "wb") as f:
				f.write(data)
				if self.fsync:
					f.flush()
					os.fsync(f.fileno())
		except BaseException:
			with contextlib.suppress(OSError):
				os.unlink(tmp)
			raise
		return tmp

	def _create_exclusive(self, path: Path, data: bytes) -> bool:
		"""``create`` on a filesystem with no hard links: the key's file made
		only if absent, then written. A write that fails takes it away; a
		process killed before it ends leaves it empty, which reads as no
		value (``EOFError``) but is claimed."""
		try:
			fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
		except FileExistsError:
			return False
		try:
			with os.fdopen(fd, "wb") as f:
				f.write(data)
				if self.fsync:
					f.flush()
					os.fsync(f.fileno())
		except BaseException:
			with contextlib.suppress(OSError):
				os.unlink(path)
			raise
		return True

	def delete(self, key: str) -> None:
		with contextlib.suppress(FileNotFoundError):
			self.path(key).unlink()

	def contains(self, key: str) -> bool:
		return self.path(key).is_file()

	def keys(self, prefix: str = "") -> list[str]:
		"""The keys that start with ``prefix``, sorted. It walks the directory
		of the prefix's last whole part, so ``campaign/a/agents/`` reads that
		campaign's agents only."""
		*dirs, start = prefix.split("/")
		base = self.root.joinpath(*map(_file_part, dirs))
		found = []
		for top, subdirs, files in os.walk(base):
			here = Path(top)
			parts = [_key_part_of(p) for p in here.relative_to(self.root).parts]
			# Only the store's own directories, and below the prefix's last whole
			# part, only those whose names could start the key.
			subdirs[:] = [
				d
				for d in subdirs
				if (part := _key_part_of(d)) is not None
				and (here != base or part.startswith(start))
			]
			for name in files:
				if name.startswith(".") or not name.endswith(_VALUE):
					continue  # a put's file on its way, or not the store's
				part = _key_part_of(name[: -len(_VALUE)])
				if part is None:
					continue  # not the store's
				key = "/".join([*parts, part])
				if key.startswith(prefix):
					found.append(key)
		return sorted(found)


class _Fenced:
	"""A store's view whose writes carry a campaign's epoch, refused once a
	newer epoch is claimed (``StaleEpoch``); its reads are the store's."""

	def __init__(self, store: Any, fence: tuple[str, int]) -> None:  # noqa: ANN401
		self.store = store
		self.fence = fence

	def get(self, key: str, default: Any = MISSING) -> Any:  # noqa: ANN401
		return self.store.get(key, default)

	def contains(self, key: str) -> bool:
		return self.store.contains(key)

	def keys(self, prefix: str = "") -> list[str]:
		return self.store.keys(prefix)

	def put(self, key: str, value: Any) -> None:  # noqa: ANN401
		self.store.put_pickled(key, pickle.dumps(value, protocol=5), self.fence)

	def create(self, key: str, value: Any) -> bool:  # noqa: ANN401
		return self.store.create_pickled(
			key, pickle.dumps(value, protocol=5), self.fence
		)

	def delete(self, key: str) -> None:
		self.store.delete(key, self.fence)


# The end of a value file's name: no key's part is written with it.
_VALUE = "~"
_PLAIN = re.compile(r"[a-z0-9_.-]")
_UPPER = re.compile(r"[A-Z]")
_NAME_MAX = 255  # bytes, as most filesystems allow


def _file_part(part: str) -> str:
	"""One part of a key as a file or directory name: see ``FileStore``. An empty
	part is ``%``, and a leading ``.`` is written ``%2E``, so no name is
	``.``, ``..`` or hidden."""
	if not part:
		return "%"
	out = "".join(
		c
		if _PLAIN.fullmatch(c)
		else "^" + c.lower()
		if _UPPER.fullmatch(c)
		else "".join(f"%{b:02X}" for b in c.encode("utf-8", "surrogatepass"))
		for c in part
	)
	return "%2E" + out[1:] if out.startswith(".") else out


def _key_part_of(name: str) -> str | None:
	"""The part of a key that ``name`` is written for; ``None`` for a name the
	store would not write, as another program's file."""
	if name == "%":
		return ""
	try:
		part = unquote(
			re.sub(r"\^([a-z])", lambda m: m[1].upper(), name),
			errors="surrogatepass",
		)
	except UnicodeDecodeError:
		return None
	return part if part and _file_part(part) == name else None


# What ``os.link`` raises on a filesystem with no hard links.
_NO_LINKS = frozenset(
	{errno.EPERM, errno.EOPNOTSUPP, errno.ENOTSUP, errno.EXDEV, errno.EMLINK}
)


def _fsync_dir(path: Path) -> None:
	"""Make a rename in ``path`` durable, where the filesystem allows it."""
	try:
		fd = os.open(path, os.O_RDONLY)
	except OSError:
		return
	try:
		os.fsync(fd)
	except OSError:
		pass  # a filesystem that cannot sync a directory
	finally:
		os.close(fd)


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
	lanes at once, and waits for a busy one holding neither. A freed lane goes
	to one waiting call, the first to come of those whose lanes are then all
	free: a call on two managers goes when both are free at once, so while
	both have calls waiting, the later calls go first. A manager that does not
	answer then holds one thread, the calls for its own keys and at most one
	other lane, that of the call in flight; the others go on. Between attempts,
	a call holds its lanes and no thread. A cancelled call keeps its lanes
	until its thread's call ends, so a later call for the manager does not
	overtake it. ``lanes``: whether the async calls have them.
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
	does not answer holds no other manager's lane.

	A freed lane goes to one waiter, the first to come of those whose lanes are
	then all free, which takes them all at once; the others go on waiting. The
	waiters for the same managers wait in one queue, in the order they came:
	a lane is handed on by looking at the first waiter of each queue on it, so
	N waiters cost N hand-offs, not N wake-ups each. A lane never waits idle for
	a call on two lanes: that call goes when both are free at once, and while
	both have calls waiting, the later calls on each go first."""

	def __init__(self) -> None:
		self._busy: set[int] = set()
		# The waiters for each set of managers, in the order they came: the future
		# each waits on, and when it came. A queue goes when it empties.
		self._waiting: dict[
			frozenset[int], collections.OrderedDict[asyncio.Future[None], int]
		] = {}
		self._queues_of: dict[int, set[frozenset[int]]] = {}  # by manager
		self._came = itertools.count()

	async def take(self, managers: frozenset[int], until: float) -> None:
		"""Take the lanes of ``managers``, waiting for a busy one until the
		monotonic time ``until``; ``_NoLane`` then. Free lanes are taken at once,
		whatever the time: no waiter can use them, as a queue waits only while
		one of its lanes is busy."""
		if managers.isdisjoint(self._busy):
			self._busy.update(managers)
			return
		left = until - time.monotonic()
		if left <= 0:
			raise _NoLane
		freed: asyncio.Future[None] = asyncio.get_running_loop().create_future()
		queue = self._waiting.get(managers)
		if queue is None:
			queue = self._waiting[managers] = collections.OrderedDict()
			for m in managers:
				self._queues_of.setdefault(m, set()).add(managers)
		queue[freed] = next(self._came)
		try:
			# Not ``wait_for``: on Python 3.11 it returns normally, and swallows
			# the cancel, when its waiter is cancelled just after ``give`` handed
			# it the lanes, and the call would run that was cancelled.
			await asyncio.wait({freed}, timeout=None if left == math.inf else left)
		except BaseException:
			if not freed.get_loop().is_closed():  # its calls are gone with it
				self._leave(managers, freed)
			raise
		if not freed.done():  # out of time, not handed the lanes
			self._leave(managers, freed)
			raise _NoLane
		# Handed the lanes, even if its time ran out as they came. Only a future
		# that something cancelled raises here: it was handed nothing.
		freed.result()

	def _leave(self, managers: frozenset[int], freed: asyncio.Future[None]) -> None:
		"""A waiter that stops waiting, cancelled or out of time: it leaves its
		queue, or, if it was handed its lanes as it stopped, hands them on."""
		if not freed.done():
			self._dequeue(managers, freed)
		elif not freed.cancelled():
			self.give(managers)
		# A cancelled future was handed nothing: ``give`` drops it from its queue.

	def _dequeue(self, managers: frozenset[int], freed: asyncio.Future[None]) -> None:
		queue = self._waiting[managers]
		del queue[freed]
		if not queue:
			del self._waiting[managers]
			for m in managers:
				queues = self._queues_of[m]
				queues.discard(managers)
				if not queues:
					del self._queues_of[m]

	def give(self, managers: frozenset[int]) -> None:
		"""Free the lanes of ``managers``, and hand them on: each time, to the
		first to come of the waiters whose lanes are all free, which then holds
		them. The queues that can take a lane are those on a freed one: the
		others wait for a lane that is still busy."""
		self._busy.difference_update(managers)
		while True:
			first: tuple[int, frozenset[int], asyncio.Future[None]] | None = None
			for m in managers:
				if m in self._busy:
					continue  # already handed on
				for queue_of in self._queues_of.get(m, ()):
					if not queue_of.isdisjoint(self._busy):
						continue
					freed, came = next(iter(self._waiting[queue_of].items()))
					if first is None or came < first[0]:
						first = (came, queue_of, freed)
			if first is None:
				return
			_, queue_of, freed = first
			self._dequeue(queue_of, freed)
			if freed.done():
				continue  # cancelled, which nothing here does: it takes no lanes
			self._busy.update(queue_of)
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
