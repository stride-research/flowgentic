"""A stand-in for RaDEX's Python client, for the tests of ``RadexStore`` and of
what runs over it: picklables, tensors, ``KeyNotFoundError``, timeouts, and
managers that hold or time out their calls. It needs no LangChain."""

import contextlib
import sys
import threading
import types
from collections import Counter

from flowgentic.store import RadexStore


class FakeRadex:
	"""Stands in for RaDEX's Python client: picklables, tensors, KeyNotFoundError."""

	class KeyNotFoundError(Exception):
		pass

	class TimeoutError(Exception):
		pass

	def __init__(self, managers=0):
		self.data = {}
		self.deletes_of_missing = 0
		self.clients = 0
		self.timeouts_left = 0  # the next operations that time out
		self.on_timeout = lambda: None
		# With managers, the client tells a key's manager: the number that ends
		# the key ("a-3": 3), modulo managers, unless placed. A manager in
		# ``silent`` holds its calls until it leaves it, then they time out; one
		# in ``stalled`` holds them until it leaves it, then they complete.
		self.managers = managers
		self.placed = {}
		self.silent = set()
		self.stalled = set()
		self.hold = 10  # seconds a silent or stalled manager holds a call, at most
		self.lock = threading.Condition()
		self.in_flight = Counter()
		self.most_in_flight = Counter()
		self.threads = set()
		self.timeouts_of = Counter()  # the next calls on a key that time out

	def manager(self, key):
		if key in self.placed:
			return self.placed[key]
		return int(key.rsplit("-", 1)[-1]) % self.managers if self.managers else 0

	def slow(self):
		if self.timeouts_left:
			self.timeouts_left -= 1
			self.on_timeout()
			raise FakeRadex.TimeoutError(
				"Dragon could not get the value: DRAGON_TIMEOUT"
			)

	@contextlib.contextmanager
	def call(self, key):
		m = self.manager(key)
		with self.lock:
			self.threads.add(threading.current_thread().name)
			self.in_flight[m] += 1
			self.most_in_flight[m] = max(self.most_in_flight[m], self.in_flight[m])
			self.lock.notify_all()
			waited = m in self.silent
			self.lock.wait_for(
				lambda: m not in self.silent and m not in self.stalled,
				timeout=self.hold,
			)
		try:
			if waited or self.timeouts_of[key]:
				self.timeouts_of[key] = max(0, self.timeouts_of[key] - 1)
				raise FakeRadex.TimeoutError(f"{key}: DRAGON_TIMEOUT")
			self.slow()
			yield
		finally:
			with self.lock:
				self.in_flight[m] -= 1

	def release(self, manager):
		"""The manager answers again: the calls it holds go on."""
		with self.lock:
			self.silent.discard(manager)
			self.stalled.discard(manager)
			self.lock.notify_all()

	@contextlib.contextmanager
	def typed(self, key):
		"""A call on a typed value: on its metadata's key first, as RaDEX's."""
		with self.call("metadata::" + key), self.call(key):
			yield

	def install(self, monkeypatch):
		fake = self

		class DragonClient:
			def __init__(self, descriptor, timeout):
				fake.clients += 1

			def get_picklable(self, key):
				with fake.call(key):
					if key not in fake.data:
						raise FakeRadex.KeyNotFoundError(key)
					return fake.data[key]

			def put_picklable(self, key, value):
				with fake.call(key):
					fake.data[key] = value

			def contains(self, key):
				with fake.call(key):
					return key in fake.data

			def delete_item(self, handle):
				with fake.typed(handle.key):
					if handle.key not in fake.data:
						fake.deletes_of_missing += 1  # RaDEX blocks for the timeout
					fake.data.pop(handle.key, None)

			def put_tensor(self, handle, array):
				with fake.typed(handle.key):
					fake.data[handle.key] = array

			def get_tensor(self, handle):
				with fake.typed(handle.key):
					if handle.key not in fake.data:
						raise FakeRadex.KeyNotFoundError(handle.key)
					return fake.data[handle.key]

		if self.managers:
			DragonClient.manager_of = lambda client, key: fake.manager(key)

		class Handle:
			def __init__(self, key):
				self.key = key

		modules = {
			"radex": types.ModuleType("radex"),
			"radex.clients": types.ModuleType("radex.clients"),
			"radex.clients.core": types.SimpleNamespace(DragonClient=DragonClient),
			"radex.exceptions": types.SimpleNamespace(
				KeyNotFoundError=FakeRadex.KeyNotFoundError,
				TimeoutError=FakeRadex.TimeoutError,
			),
			"radex.handles": types.ModuleType("radex.handles"),
			"radex.handles.handles": types.SimpleNamespace(
				IncomingHandle=Handle, OutgoingHandle=Handle
			),
		}
		for name, module in modules.items():
			monkeypatch.setitem(sys.modules, name, module)
		monkeypatch.setattr(RadexStore, "_clients", {})
