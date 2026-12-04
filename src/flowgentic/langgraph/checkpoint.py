"""A LangGraph checkpointer that keeps each agent's state in a key-value store.

``KeyValueSaver(store)`` works over any ``flowgentic.store.KeyValueStore``:
RaDEX on Dragon's distributed dictionary in an HPC run, a dictionary in-process
in tests. Keys, for thread ``t`` and namespace ``ns``::

    lg/{t}/{ns}/head               the newest checkpoint: its id, the typed
                                   checkpoint, typed metadata, parent id
    lg/{t}/{ns}/w                  pending writes grouped by checkpoint id
    lg/{t}/{ns}/c/{checkpoint_id}  an older retained checkpoint, with its writes
    lg/{t}/{ns}/index              the older retained ids, oldest first
    lg/{t}/namespaces              the thread's namespaces other than the root,
                                   each with its parent's checkpoint id

Each store call is a round trip that blocks the event loop, and a RaDEX client
grows with each, so the layout keeps them few. On the loop, a ``RadexStore``
call is tried once: it is not made again after a timeout, as it would hold
every agent of the process for the pauses. With the default ``keep_last=1``
a checkpoint is one put, which replaces the previous one; its pending writes
take two reads and one put; reading the newest checkpoint back is two gets; nothing is
deleted. Pending writes are grouped by checkpoint id. Older batches are pruned
on the next write to the head. An agent that suspends while its task runs, with
``exit`` durability, costs six calls per suspension in the root namespace with
ordinary channels. Delta channels also read their parent to retain its replay data.

``put`` keeps only the newest ``keep_last`` checkpoints of a namespace: each
checkpoint holds the agent's whole history, so keeping all of them grows with
the square of a run's length. With ``keep_last`` above one, each checkpoint
also moves the previous newest one, with its writes, under ``c/``.

A subgraph runs in a namespace of its own, one per task that runs it
(``node:task_id``), so a graph that runs a suspending subgraph in a loop, as a
supervisor does, would leave a namespace behind on every turn. Each namespace is
registered with the id of the parent's checkpoint it ran under. When a new
namespace registers, its per-task siblings whose parent checkpoint is older than
every checkpoint the parent keeps are dropped, with their own subgraphs: the
parent has moved past the step that ran them, and cannot go back to it. A
sibling of a parent checkpoint not saved yet is kept, and so is a stateful
subgraph's namespace (``checkpointer=True``), which has no task id and which
every call reuses. This costs one read of the parent's head (and of its index,
above ``keep_last=1``) when a namespace registers, and nothing in the root
namespace.

A campaign's host names the campaign in each checkpoint of an agent's thread
(``CAMPAIGN_KEY`` in its metadata), so that a later process resumes only its
own campaign's threads (``GraphRunner.saved``). ``put`` carries that name
forward in the root namespace: a checkpoint that names no campaign takes the
name of the checkpoint it follows, so a write over a campaign's thread with a
plain config, as ``aupdate_state``, leaves the thread the campaign's. A fork
(``aupdate_state(config, None, as_node="__copy__")``) copies a checkpoint as a
new child of that checkpoint's parent: it takes the name of a checkpoint with
the same parent, or with none if it has none, which is the one it copies. A
thread deleted and made again names none. The saver remembers which campaign
the root checkpoint it last read or put names, and that checkpoint's parent,
for the last 65,536 threads it touched, so that this costs no store call after
the read that starts a run, an update or a fork. Without it, a put reads the
head, and, above ``keep_last=1``, the older checkpoints the saver keeps: for a
plain write, its parent; for a fork, the kept ones newest first, until one
with the same parent, or the parent. So a fork read this way, of a thread
whose kept checkpoints share a parent, names the newest of them, not always
the one it copies.

One process owns each thread's writes. Within a process, the saver serializes
updates for a thread and reads the persisted head and pending writes before
merging a batch. Reopening a store or retrying a save preserves earlier writes.

``list`` needs a thread id: RaDEX cannot list its keys.
"""

from __future__ import annotations

import heapq
import os
import random
import threading
from collections import OrderedDict
from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
	WRITES_IDX_MAP,
	BaseCheckpointSaver,
	ChannelVersions,
	Checkpoint,
	CheckpointMetadata,
	CheckpointTuple,
	get_checkpoint_id,
	get_checkpoint_metadata,
	writes_sort_key,
)

from flowgentic.store import KeyValueStore

__all__ = ["CAMPAIGN_KEY", "KeyValueSaver"]

CAMPAIGN_KEY = "flowgentic_campaign"
"""The key of the campaign's uid in the metadata of each checkpoint of a
thread that an agent of a campaign runs on: ``GraphRunner.saved`` resumes only
a thread of the host's campaign, and ``KeyValueSaver`` carries it forward."""

# A synchronous LangGraph run may save on several executor threads. Savers
# attached to the same store in this process must serialize a thread's updates.
_locks = tuple(threading.RLock() for _ in range(64))


def _reset_locks_after_fork() -> None:
	global _locks
	_locks = tuple(threading.RLock() for _ in range(64))


if hasattr(os, "register_at_fork"):
	os.register_at_fork(after_in_child=_reset_locks_after_fork)


def _thread_lock(thread_id: str):
	return _locks[hash(thread_id) % len(_locks)]


def _key_part(value: str) -> str:
	return str(value).replace("%", "%25").replace("/", "%2F")


# LangGraph's separator of a subgraph's namespace from its parent's, and of a
# node's name from the id of the task that ran it.
_NS_SEP = "|"
_NS_END = ":"


def _parent_ns(ns: str) -> str:
	return ns.rpartition(_NS_SEP)[0]


def _per_task(ns: str) -> bool:
	"""Whether ``ns`` is one task's run of a subgraph (``node:task_id``). A
	stateful subgraph (``checkpointer=True``) saves every call under its node's
	name alone, so that each call goes on from the last one's state."""
	return _NS_END in ns.rpartition(_NS_SEP)[2]


def _parent_checkpoint_id(
	config: RunnableConfig, metadata: CheckpointMetadata | None, ns: str
) -> str | None:
	"""The id of the parent's checkpoint that a subgraph in ``ns`` runs under:
	in LangGraph's map of the parents' checkpoints, or the metadata's."""
	parent = _parent_ns(ns)
	found = (config["configurable"].get("checkpoint_map") or {}).get(parent)
	if found is None and metadata:
		found = (metadata.get("parents") or {}).get(parent)
	return found


class _Counts:
	"""What a saver has put and read. LangGraph runs a graph on a shallow copy
	of its saver when strict msgpack is on (``with_allowlist``): every copy
	shares this one object, so the saver the application holds counts too."""

	__slots__ = (
		"checkpoints_put",
		"writes_put",
		"checkpoints_read",
		"checkpoint_bytes",
	)

	def __init__(self) -> None:
		self.checkpoints_put = 0
		self.writes_put = 0
		self.checkpoints_read = 0
		self.checkpoint_bytes = 0


class _Heads:
	"""For each thread a saver touched last, the id of the root checkpoint it
	last read or put, its parent's id, and the campaign it names (``CAMPAIGN_KEY``):
	what ``put`` carries forward without a store call. A checkpoint's metadata
	never changes, so an entry stays true of its checkpoint. Beyond ``kept``
	threads the oldest entries go, and a thread's goes when it is deleted: a
	thread with none costs one read when a plain write goes over it. Copies of
	the saver share this one object, as they share ``_Counts``. Safe across
	threads without a lock: each step is one call on the dictionary."""

	kept = 1 << 16

	def __init__(self) -> None:
		self._seen: OrderedDict[str, tuple[str, str | None, str | None]] = OrderedDict()

	def get(self, thread_id: str) -> tuple[str, str | None, str | None] | None:
		return self._seen.get(thread_id)

	def set(
		self,
		thread_id: str,
		checkpoint_id: str,
		parent_id: str | None,
		campaign: str | None,
	) -> None:
		seen = self._seen
		seen.pop(thread_id, None)  # to the end: touched last
		seen[thread_id] = (checkpoint_id, parent_id, campaign)
		while len(seen) > self.kept:
			try:
				seen.popitem(last=False)
			except KeyError:  # another thread emptied it meanwhile
				break

	def drop(self, thread_id: str) -> None:
		self._seen.pop(thread_id, None)


class _Count:
	"""One of a saver's counters, read from and written to the counts its
	copies share, so that setting one, as to reset it, reaches them all."""

	def __set_name__(self, owner: type, name: str) -> None:
		self.name = name

	def __get__(self, saver: KeyValueSaver | None, owner: type | None = None) -> int:
		if saver is None:
			return self  # type: ignore[return-value]
		return getattr(saver._counts, self.name)

	def __set__(self, saver: KeyValueSaver, value: int) -> None:
		setattr(saver._counts, self.name, value)


class KeyValueSaver(BaseCheckpointSaver[str]):
	"""Checkpoints in a ``KeyValueStore``; see the module's docstring.

	Carrying a campaign's name forward assumes, as the rest of the saver does,
	one writer per thread: a write through this saver that follows a checkpoint
	another saver object has deleted since may still take that checkpoint's
	name."""

	def __init__(
		self, store: KeyValueStore, *, keep_last: int = 1, serde: Any = None
	) -> None:
		super().__init__(serde=serde)
		if keep_last < 1:
			raise ValueError("keep_last must be at least 1")
		self.store = store
		self.keep_last = keep_last
		self._counts = _Counts()
		self._heads = _Heads()

	checkpoints_put = _Count()
	"""Checkpoints put, by this saver and its copies."""
	writes_put = _Count()
	"""Batches of pending writes put."""
	checkpoints_read = _Count()
	"""Checkpoints read back."""
	checkpoint_bytes = _Count()
	"""Bytes of the checkpoints put."""

	@staticmethod
	def _prefix(thread_id: str, ns: str) -> str:
		return f"lg/{_key_part(thread_id)}/{_key_part(ns)}"

	@staticmethod
	def _config(thread_id: str, ns: str, checkpoint_id: str) -> RunnableConfig:
		return {
			"configurable": {
				"thread_id": thread_id,
				"checkpoint_ns": ns,
				"checkpoint_id": checkpoint_id,
			}
		}

	def _write_batches(self, prefix: str) -> dict[str, list]:
		saved = self.store.get(f"{prefix}/w", {})
		if isinstance(saved, tuple):  # Original single-checkpoint representation.
			return {saved[0]: saved[1]}
		return saved

	def _writes_of(self, prefix: str, checkpoint_id: str) -> list:
		return self._write_batches(prefix).get(checkpoint_id, [])

	def _tuple(
		self,
		thread_id: str,
		ns: str,
		checkpoint_id: str,
		saved: tuple,
		writes: list,
		config: RunnableConfig | None = None,
	) -> CheckpointTuple:
		self._counts.checkpoints_read += 1
		checkpoint, metadata, parent_id = saved
		writes = sorted(writes, key=lambda w: writes_sort_key(w[3], w[0], w[4]))
		return CheckpointTuple(
			config=config or self._config(thread_id, ns, checkpoint_id),
			checkpoint=self.serde.loads_typed(checkpoint[:2]),
			metadata=self.serde.loads_typed(metadata),
			parent_config=self._config(thread_id, ns, parent_id) if parent_id else None,
			pending_writes=[
				(task_id, channel, self.serde.loads_typed(value))
				for task_id, channel, value, _, _ in writes
			],
		)

	def _older_tuple(
		self,
		thread_id: str,
		ns: str,
		checkpoint_id: str,
		config: RunnableConfig | None = None,
	) -> CheckpointTuple | None:
		saved = self.store.get(
			f"{self._prefix(thread_id, ns)}/c/{_key_part(checkpoint_id)}", None
		)
		if saved is None:
			return None
		return self._tuple(thread_id, ns, checkpoint_id, saved[:3], saved[3], config)

	def _record(self, thread_id: str, ns: str, checkpoint_id: str | None):
		prefix = self._prefix(thread_id, ns)
		head = self.store.get(f"{prefix}/head", None)
		if head is not None and (checkpoint_id is None or head[0] == checkpoint_id):
			return head[0], head[1:], self._writes_of(prefix, head[0])
		if checkpoint_id is not None and self.keep_last > 1:
			old = self.store.get(f"{prefix}/c/{_key_part(checkpoint_id)}", None)
			if old is not None:
				return checkpoint_id, old[:3], old[3]
		return None

	def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
		thread_id = config["configurable"]["thread_id"]
		ns = config["configurable"].get("checkpoint_ns", "")
		checkpoint_id = get_checkpoint_id(config)
		with _thread_lock(thread_id):
			record = self._record(thread_id, ns, checkpoint_id)
		if record is None:
			return None
		found = self._tuple(thread_id, ns, *record, config if checkpoint_id else None)
		if not ns:
			parent_id = record[1][2]
			self._heads.set(
				thread_id, record[0], parent_id, found.metadata.get(CAMPAIGN_KEY)
			)
		return found

	def _carried(
		self, thread_id: str, parent_id: str | None, checkpoint_id: str, fork: bool
	) -> str | None:
		"""The campaign a root checkpoint put with a plain config carries
		forward: the one its parent names, or, when this put is made again
		after the checkpoint replaced its parent, the one the checkpoint
		names. A fork copies a checkpoint as a new child of that checkpoint's
		parent, or with no parent: it also carries the name of a checkpoint
		with the same parent, or with none: the one it copies, or, if that
		parent has several kept children and the copy was not the last read,
		the newest of them. Known without a store call when the checkpoint is
		the one this saver last read or put for the thread; else from a read
		of the head and, above ``keep_last=1``, of the older checkpoints the
		saver keeps: for a fork, newest first, until one with its parent or
		its parent."""

		def carries(saved_id: str, saved_parent: str | None) -> bool:
			return saved_id in (parent_id, checkpoint_id) or (
				fork and saved_parent == parent_id
			)

		seen = self._heads.get(thread_id)
		if seen is not None and carries(seen[0], seen[1]):
			return seen[2]
		prefix = self._prefix(thread_id, "")
		head = self.store.get(f"{prefix}/head", None)
		if head is not None and carries(head[0], head[3]):
			saved = head[1:]
		elif self.keep_last > 1:
			saved = self._kept_carrier(prefix, parent_id, fork)
		else:
			saved = None
		if saved is None:
			return None
		return self.serde.loads_typed(saved[1]).get(CAMPAIGN_KEY)

	def _kept_carrier(
		self, prefix: str, parent_id: str | None, fork: bool
	) -> tuple | None:
		"""Of the older checkpoints the saver keeps, the one whose name a root
		checkpoint put with a plain config carries, when the head is not it:
		for a fork, the newest with the same parent (or none), which is the
		one it copies unless that parent has several kept children; else, or
		if none is kept, the parent."""
		if fork:
			for old, saved in self._kept_until(prefix, parent_id):
				if saved is not None and saved[2] == parent_id:
					return saved
				if old == parent_id:
					return saved
			return None
		if parent_id is None:
			return None
		return self.store.get(f"{prefix}/c/{_key_part(parent_id)}", None)

	def _kept_until(
		self, prefix: str, parent_id: str | None
	) -> Iterator[tuple[str, tuple | None]]:
		"""The older checkpoints the saver keeps, each id with what is saved
		under it (``None`` if nothing), read newest first, down to the parent,
		if kept: a checkpoint's id is newer than its parent's, so none older is
		a child of it."""
		for old in reversed(self.store.get(f"{prefix}/index", [])):
			yield old, self.store.get(f"{prefix}/c/{_key_part(old)}", None)
			if old == parent_id:
				return

	def _history(self, typed: tuple) -> dict:
		# A checkpoint with unsnapshotted delta channels carries their inherited
		# seed and writes beside its ordinary serializer (type, bytes) pair.
		return self.serde.loads_typed(typed[2]) if len(typed) == 3 else {}

	def get_delta_channel_history(
		self, *, config: RunnableConfig, channels: Sequence[str]
	) -> dict:
		settings = config["configurable"]
		thread = settings["thread_id"]
		with _thread_lock(thread):
			record = self._record(
				thread, settings.get("checkpoint_ns", ""), get_checkpoint_id(config)
			)
			saved = self._history(record[1][0]) if record else {}
			missing = [ch for ch in channels if ch not in saved]
			history = (
				super().get_delta_channel_history(config=config, channels=missing)
				if missing
				else {}
			)
			return {ch: saved[ch] if ch in saved else history[ch] for ch in channels}

	async def aget_delta_channel_history(
		self, *, config: RunnableConfig, channels: Sequence[str]
	) -> dict:
		return self.get_delta_channel_history(config=config, channels=channels)

	def _serialize_checkpoint(
		self,
		config: RunnableConfig,
		checkpoint: Checkpoint,
		metadata: CheckpointMetadata,
	) -> tuple:
		typed = self.serde.dumps_typed(checkpoint)
		channels = (
			metadata.get("counters_since_delta_snapshot") or {}
		).keys() - checkpoint["channel_values"].keys()
		parent_id = get_checkpoint_id(config)
		if not channels or parent_id is None:
			return typed
		thread = config["configurable"]["thread_id"]
		ns = config["configurable"].get("checkpoint_ns", "")
		record = self._record(thread, ns, parent_id)
		if record is None:
			# An idempotent retry can arrive after this checkpoint replaced its parent.
			existing = self._record(thread, ns, checkpoint["id"])
			if existing is not None:
				return (*typed, *existing[1][0][2:])
			if metadata.get("source") == "fork":
				history = self._copied_history(
					thread, ns, parent_id, channels, checkpoint["channel_versions"]
				)
				if history is not None:
					return (*typed, history)
			raise ValueError(f"delta checkpoint requires missing parent {parent_id!r}")
		parent = self._tuple(thread, ns, *record)
		values = parent.checkpoint["channel_values"]
		inherited = self._history(record[1][0])
		history = {}
		for ch in channels:
			entry = (
				{"seed": values[ch], "writes": []}
				if ch in values
				else inherited.get(ch, {"writes": []})
			)
			entry["writes"].extend(w for w in parent.pending_writes if w[1] == ch)
			history[ch] = entry
		return (*typed, self.serde.dumps_typed(history))

	def _copied_history(
		self,
		thread: str,
		ns: str,
		parent_id: str,
		channels: set[str],
		versions: ChannelVersions,
	) -> tuple | None:
		"""The delta channels' history a fork whose parent the saver no longer
		keeps carries: that of the checkpoint it copies, which has the same
		values, channel versions and parent. Of the head, and of the older
		checkpoints kept, newest first, the first with that parent and those
		versions that holds the history of every channel."""
		prefix = self._prefix(thread, ns)

		def copies() -> Iterator[tuple]:
			head = self.store.get(f"{prefix}/head", None)
			if head is not None and head[3] == parent_id:
				yield head[1]
			if self.keep_last > 1:
				for _, saved in self._kept_until(prefix, parent_id):
					if saved is not None and saved[2] == parent_id:
						yield saved[0]

		for typed in copies():
			if channels - self._history(typed).keys():
				continue
			if self.serde.loads_typed(typed[:2])["channel_versions"] == versions:
				return typed[2]
		return None

	def _registry(self, thread_id: str) -> dict[str, str | None]:
		"""The thread's namespaces, each with the id of the parent's checkpoint
		it ran under, if known. 0.5.0 kept a set of namespaces alone."""
		saved = self.store.get(f"lg/{_key_part(thread_id)}/namespaces", {})
		return saved if isinstance(saved, dict) else dict.fromkeys(saved)

	def _register_namespace(
		self, thread_id: str, ns: str, parent_id: str | None
	) -> None:
		if not ns:
			return
		namespaces = self._registry(thread_id)
		if ns in namespaces:
			return
		self._drop_stale(thread_id, namespaces, _parent_ns(ns))
		namespaces[ns] = parent_id
		self.store.put(f"lg/{_key_part(thread_id)}/namespaces", namespaces)

	def _drop_stale(
		self, thread_id: str, namespaces: dict[str, str | None], parent: str
	) -> None:
		"""Drop, from the store and from ``namespaces``, the per-task runs of
		subgraphs of ``parent`` that ran under a checkpoint it no longer keeps,
		with their own subgraphs. A stateful subgraph's namespace stays."""
		siblings = [
			(ns, parent_id)
			for ns, parent_id in namespaces.items()
			if parent_id is not None and _parent_ns(ns) == parent and _per_task(ns)
		]
		if not siblings:
			return
		prefix = self._prefix(thread_id, parent)
		head = self.store.get(f"{prefix}/head", None)
		if head is None:
			return
		kept = [head[0]]
		if self.keep_last > 1:
			kept += self.store.get(f"{prefix}/index", [])
		oldest = min(kept)
		for ns, parent_id in siblings:
			if parent_id < oldest:
				for old in [
					n for n in namespaces if n == ns or n.startswith(ns + _NS_SEP)
				]:
					self._delete_namespace(thread_id, old)
					del namespaces[old]

	def _delete_namespace(self, thread_id: str, ns: str) -> None:
		prefix = self._prefix(thread_id, ns)
		for checkpoint_id in self.store.get(f"{prefix}/index", []):
			self.store.delete(f"{prefix}/c/{_key_part(checkpoint_id)}")
		for key in ("head", "w", "index"):
			self.store.delete(f"{prefix}/{key}")

	def _namespaces(self, thread_id: str) -> list[str]:
		return ["", *sorted(self._registry(thread_id))]

	def list(
		self,
		config: RunnableConfig | None,
		*,
		filter: dict[str, Any] | None = None,
		before: RunnableConfig | None = None,
		limit: int | None = None,
	) -> Iterator[CheckpointTuple]:
		"""The thread's retained checkpoints, newest first."""
		if not config or "thread_id" not in config.get("configurable", {}):
			raise NotImplementedError(
				"KeyValueSaver.list needs a thread_id: the store cannot list keys"
			)
		thread_id = config["configurable"]["thread_id"]
		ns_wanted = config["configurable"].get("checkpoint_ns")
		id_wanted = get_checkpoint_id(config)
		before_id = get_checkpoint_id(before) if before else None
		namespaces = (
			[ns_wanted] if ns_wanted is not None else self._namespaces(thread_id)
		)

		def retained(ns: str) -> Iterator[tuple[str, str, tuple | None]]:
			prefix = self._prefix(thread_id, ns)
			head = self.store.get(f"{prefix}/head", None)
			if head is not None:
				yield head[0], ns, head
				for cid in reversed(self.store.get(f"{prefix}/index", [])):
					yield cid, ns, None

		for checkpoint_id, ns, head in heapq.merge(
			*(retained(ns) for ns in namespaces), reverse=True
		):
			if limit is not None and limit <= 0:
				return
			if id_wanted and checkpoint_id != id_wanted:
				continue
			if before_id and checkpoint_id >= before_id:
				continue
			if head is None:
				item = self._older_tuple(thread_id, ns, checkpoint_id)
			else:
				writes = self._writes_of(self._prefix(thread_id, ns), checkpoint_id)
				item = self._tuple(thread_id, ns, checkpoint_id, head[1:], writes)
			if item is None or (
				filter and not all(item.metadata.get(k) == v for k, v in filter.items())
			):
				continue
			yield item
			if limit is not None:
				limit -= 1

	def _keep_previous(self, prefix: str, checkpoint_id: str) -> None:
		"""Move the newest checkpoint, with its writes, among the older retained
		ones, and drop the oldest beyond ``keep_last``."""
		head = self.store.get(f"{prefix}/head", None)
		if head is None or head[0] == checkpoint_id:
			return
		previous = head[0]
		writes = self._writes_of(prefix, previous)
		self.store.put(f"{prefix}/c/{_key_part(previous)}", (*head[1:], writes))
		index = self.store.get(f"{prefix}/index", [])
		if previous not in index:
			index.append(previous)
		index.sort()
		keep = self.keep_last - 1
		dropped, index = index[:-keep], index[-keep:]
		for old in dropped:
			self.store.delete(f"{prefix}/c/{_key_part(old)}")
		self.store.put(f"{prefix}/index", index)

	def put(
		self,
		config: RunnableConfig,
		checkpoint: Checkpoint,
		metadata: CheckpointMetadata,
		new_versions: ChannelVersions,
	) -> RunnableConfig:
		thread_id = config["configurable"]["thread_id"]
		ns = config["configurable"].get("checkpoint_ns", "")
		with _thread_lock(thread_id):
			prefix = self._prefix(thread_id, ns)
			checkpoint_id = checkpoint["id"]
			typed_checkpoint = self._serialize_checkpoint(config, checkpoint, metadata)
			parent_id = config["configurable"].get("checkpoint_id")
			saved_metadata = get_checkpoint_metadata(config, metadata)
			if not ns:
				campaign = saved_metadata.get(CAMPAIGN_KEY)
				fork = (metadata or {}).get("source") == "fork"
				if campaign is None and (parent_id is not None or fork):
					# A write with a plain config over a campaign's thread, or
					# a fork of one of its checkpoints.
					campaign = self._carried(thread_id, parent_id, checkpoint_id, fork)
					if campaign is not None:
						saved_metadata[CAMPAIGN_KEY] = campaign
				self._heads.set(thread_id, checkpoint_id, parent_id, campaign)
			typed_metadata = self.serde.dumps_typed(saved_metadata)
			self._counts.checkpoint_bytes += len(typed_checkpoint[1]) + len(
				typed_metadata[1]
			)
			if len(typed_checkpoint) == 3:
				self._counts.checkpoint_bytes += len(typed_checkpoint[2][1])
			if self.keep_last > 1:
				self._keep_previous(prefix, checkpoint_id)
			self._register_namespace(
				thread_id, ns, _parent_checkpoint_id(config, metadata, ns)
			)
			self.store.put(
				f"{prefix}/head",
				(checkpoint_id, typed_checkpoint, typed_metadata, parent_id),
			)
			self._counts.checkpoints_put += 1
			return self._config(thread_id, ns, checkpoint_id)

	def put_writes(
		self,
		config: RunnableConfig,
		writes: Sequence[tuple[str, Any]],
		task_id: str,
		task_path: str = "",
	) -> None:
		thread_id = config["configurable"]["thread_id"]
		ns = config["configurable"].get("checkpoint_ns", "")
		checkpoint_id = config["configurable"]["checkpoint_id"]
		with _thread_lock(thread_id):
			prefix = self._prefix(thread_id, ns)
			head = self.store.get(f"{prefix}/head", None)
			if head is None:
				self._register_namespace(
					thread_id, ns, _parent_checkpoint_id(config, None, ns)
				)
			older = None
			if head is not None and checkpoint_id < head[0]:
				if self.keep_last == 1:
					return
				older = self.store.get(f"{prefix}/c/{_key_part(checkpoint_id)}", None)
				if older is None:
					return
				stored = list(older[3])
			else:
				# Background writes may arrive before their checkpoint is published.
				batches = self._write_batches(prefix)
				if head is not None:
					batches = {
						cid: batch for cid, batch in batches.items() if cid >= head[0]
					}
				stored = batches.setdefault(checkpoint_id, [])
			have = {(w[0], w[4]): i for i, w in enumerate(stored)}
			changed = False
			for idx, (channel, value) in enumerate(writes):
				inner = (task_id, WRITES_IDX_MAP.get(channel, idx))
				if inner[1] >= 0 and inner in have:  # a regular write is kept once
					continue
				entry = (
					task_id,
					channel,
					self.serde.dumps_typed(value),
					task_path,
					inner[1],
				)
				if inner in have:  # a special write replaces the earlier one
					stored[have[inner]] = entry
				else:
					have[inner] = len(stored)
					stored.append(entry)
				changed = True
			if not changed:
				return
			if older is not None:
				self.store.put(
					f"{prefix}/c/{_key_part(checkpoint_id)}", (*older[:3], stored)
				)
			else:
				self.store.put(f"{prefix}/w", batches)
			self._counts.writes_put += 1

	def delete_thread(self, thread_id: str) -> None:
		with _thread_lock(thread_id):
			for ns in self._namespaces(thread_id):
				self._delete_namespace(thread_id, ns)
			self.store.delete(f"lg/{_key_part(thread_id)}/namespaces")
			self._heads.drop(thread_id)

	def get_next_version(self, current: str | None, channel: None) -> str:
		"""As ``InMemorySaver.get_next_version`` in langgraph-checkpoint 4.3."""
		if current is None:
			current_v = 0
		elif isinstance(current, int):
			current_v = current
		else:
			current_v = int(current.split(".")[0])
		# not for security: a tie-breaker, as in LangGraph's own savers
		return f"{current_v + 1:032}.{random.random():016}"  # noqa: S311  # nosec B311

	async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
		return self.get_tuple(config)

	async def alist(
		self,
		config: RunnableConfig | None,
		*,
		filter: dict[str, Any] | None = None,
		before: RunnableConfig | None = None,
		limit: int | None = None,
	) -> AsyncIterator[CheckpointTuple]:
		for item in self.list(config, filter=filter, before=before, limit=limit):
			yield item

	async def aput(
		self,
		config: RunnableConfig,
		checkpoint: Checkpoint,
		metadata: CheckpointMetadata,
		new_versions: ChannelVersions,
	) -> RunnableConfig:
		return self.put(config, checkpoint, metadata, new_versions)

	async def aput_writes(
		self,
		config: RunnableConfig,
		writes: Sequence[tuple[str, Any]],
		task_id: str,
		task_path: str = "",
	) -> None:
		return self.put_writes(config, writes, task_id, task_path)

	async def adelete_thread(self, thread_id: str) -> None:
		return self.delete_thread(thread_id)

	def stats(self) -> dict:
		"""What this saver has put and read, and its checkpoints' mean size in bytes."""
		return {
			"checkpoints_put": self.checkpoints_put,
			"writes_put": self.writes_put,
			"checkpoints_read": self.checkpoints_read,
			"checkpoint_bytes_mean": (
				round(self.checkpoint_bytes / self.checkpoints_put)
				if self.checkpoints_put
				else None
			),
		}
