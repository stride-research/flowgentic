"""The key-value stores' contract, RadexStore's mapping of RaDEX, and the
checkpointer over a store."""

import asyncio
import contextlib
import functools
import math
import operator
import os
import sys
import threading
import time
import types
from collections import Counter
from typing import Annotated, TypedDict

import pytest
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command, interrupt
from _basics import until
from _fake_radex import FakeRadex

from flowgentic.langgraph import CAMPAIGN_KEY, KeyValueSaver
from flowgentic.store import (
	AsyncKeyValueStore,
	KeyValueStore,
	MemoryStore,
	RadexStore,
	_Lanes,
)


@pytest.fixture(
	params=["memory", "radex", pytest.param("dragon", marks=pytest.mark.dragon)]
)
def store(request, monkeypatch):
	if request.param == "memory":
		return MemoryStore()
	if request.param == "dragon":  # RaDEX itself, on a Dragon dictionary
		return RadexStore.attach(request.getfixturevalue("dragon_descriptor"))
	fake = FakeRadex()
	fake.install(monkeypatch)
	s = RadexStore.attach("descriptor")
	s.fake = fake
	return s


def test_store_contract(store):
	assert isinstance(store, KeyValueStore)
	with pytest.raises(KeyError):
		store.get("missing")
	assert store.get("missing", None) is None
	store.put("k", {"x": [1, 2]})
	assert store.get("k") == {"x": [1, 2]} and store.contains("k")
	store.delete("k")
	t0 = time.monotonic()
	store.delete("k")  # a missing key is not an error
	assert time.monotonic() - t0 < 1.0  # nor a wait for RaDEX's timeout
	assert not store.contains("k")
	store.put_tensor("t", [1.0, 2.0])
	assert list(store.get_tensor("t")) == [1.0, 2.0]
	if isinstance(store, RadexStore):
		if hasattr(store, "fake"):
			assert store.fake.deletes_of_missing == 0  # checked before deleting
		with pytest.raises(KeyError):
			store.get_tensor("missing")


def test_radex_attach_is_once_per_descriptor(monkeypatch):
	fake = FakeRadex()
	fake.install(monkeypatch)
	assert RadexStore.attach("d1") is RadexStore.attach("d1")
	assert RadexStore.attach("d2") is not RadexStore.attach("d1")
	assert fake.clients == 2


class Clock:
	"""The store module's ``time``, on a clock that only sleeps move."""

	def __init__(self):
		self.now = 0.0
		self.slept = []

	def monotonic(self):
		return self.now

	def sleep(self, seconds):
		self.slept.append(seconds)
		self.now += seconds


def test_radex_calls_that_time_out_are_made_again(monkeypatch):
	import flowgentic.store as store_module

	fake = FakeRadex()
	fake.install(monkeypatch)
	clock = Clock()
	monkeypatch.setattr(store_module, "time", clock)
	s = RadexStore.attach("d")
	fake.timeouts_left = 3
	s.put("k", {"x": 1})
	assert fake.data == {"k": {"x": 1}} and s.timeouts == 3
	assert len(clock.slept) == 3 and clock.slept[0] < clock.slept[1] < clock.slept[2]
	fake.timeouts_left = 2
	assert s.get("k") == {"x": 1}
	fake.timeouts_left = 1  # the delete's check: made again, and checked again
	s.delete("k")
	assert not s.contains("k") and fake.deletes_of_missing == 0
	fake.timeouts_left = 1
	s.put_tensor("t", [1.0])
	fake.timeouts_left = 1
	assert list(s.get_tensor("t")) == [1.0]
	assert s.timeouts == 8
	with pytest.raises(KeyError):  # a missing key is not a timeout: no wait
		s.get("missing")
	assert len(clock.slept) == 8


def test_a_radex_call_that_keeps_timing_out_fails_at_its_deadline(monkeypatch, caplog):
	import flowgentic.store as store_module

	fake = FakeRadex()
	fake.install(monkeypatch)
	clock = Clock()
	monkeypatch.setattr(store_module, "time", clock)
	fake.on_timeout = lambda: clock.sleep(30)  # each attempt waits out its timeout
	s = RadexStore("d", timeout=30, deadline=100)
	fake.timeouts_left = 10**6
	with pytest.raises(FakeRadex.TimeoutError):
		s.put("k", 1)
	assert "k" not in fake.data
	assert s.timeouts == 4  # at 30, 60.25, 90.75 and 121.75 s
	assert [r.levelname for r in caplog.records].count("WARNING") == 1  # once a store


async def test_radex_async_calls_do_what_its_calls_do(monkeypatch):
	fake = FakeRadex(managers=4)
	fake.install(monkeypatch)
	s = RadexStore.attach("d", clients=2)
	assert isinstance(s, AsyncKeyValueStore) and s.lanes
	await s.aput("a-1", {"x": 1})
	assert await s.aget("a-1") == {"x": 1} and s.get("a-1") == {"x": 1}
	assert await s.acontains("a-1") and not await s.acontains("b-2")
	assert await s.aget("b-2", None) is None
	with pytest.raises(KeyError):
		await s.aget("b-2")
	await s.adelete("a-1")
	await s.adelete("a-1")  # a missing key: checked first, not waited for
	assert not s.contains("a-1") and fake.deletes_of_missing == 0
	await s.aput_tensor("t-3", [1.0, 2.0])
	assert list(await s.aget_tensor("t-3")) == [1.0, 2.0]
	with pytest.raises(KeyError):
		await s.aget_tensor("u-3")
	assert fake.threads and all(
		t.startswith("radex-store") for t in fake.threads - {"MainThread"}
	)


async def test_a_silent_manager_holds_only_the_async_calls_for_its_keys(monkeypatch):
	fake = FakeRadex(managers=4)
	fake.install(monkeypatch)
	s = RadexStore("d", timeout=1, clients=2)
	for i in range(8):
		s.put(f"k-{i}", i)
	fake.silent.add(0)
	# More calls for the silent manager than the store has threads: they wait
	# for its lane, on the event loop, and hold one thread.
	held = [asyncio.ensure_future(s.aget(f"k-{i}")) for i in (0, 4, 0, 4, 0)]
	await asyncio.sleep(0.05)
	start = time.monotonic()
	others = await asyncio.gather(*(s.aget(f"k-{i}") for i in (1, 2, 3, 5, 6, 7) * 5))
	assert others == [1, 2, 3, 5, 6, 7] * 5
	# Stuck behind the silent manager they would wait for it: 10 s at least.
	assert time.monotonic() - start < 5.0
	assert not any(t.done() for t in held)
	assert fake.most_in_flight[0] == 1  # one call at a time for each manager
	fake.silent.discard(0)
	with fake.lock:
		fake.lock.notify_all()
	assert await asyncio.gather(*held) == [0, 4, 0, 4, 0]
	assert s.timeouts >= 1  # the call in flight timed out, and was made again
	assert max(fake.most_in_flight.values()) == 1


async def test_a_tensor_call_takes_the_lanes_of_its_key_and_its_metadata(monkeypatch):
	fake = FakeRadex(managers=4)
	fake.install(monkeypatch)
	fake.placed = {"t": 1, "metadata::t": 2}
	s = RadexStore("d", timeout=1, clients=4)
	await s.aput_tensor("t", [1.0])
	fake.silent.add(2)  # the metadata's manager
	held = asyncio.ensure_future(s.aget_tensor("t"))
	await asyncio.sleep(0.05)
	# The value's manager is held too, by the call in flight on both.
	blocked = asyncio.ensure_future(s.aget("x-1", None))
	free = await asyncio.wait_for(s.aget("x-3", None), 1)
	assert free is None and not held.done() and not blocked.done()
	fake.silent.discard(2)
	with fake.lock:
		fake.lock.notify_all()
	assert list(await held) == [1.0]
	assert await blocked is None


async def test_a_call_that_waits_for_a_lane_holds_no_other_lane(monkeypatch):
	fake = FakeRadex(managers=4)
	fake.install(monkeypatch)
	fake.placed = {"t": 1, "metadata::t": 3}
	s = RadexStore("d", timeout=1, clients=4)
	await s.aput_tensor("t", [1.0])
	fake.silent.add(3)
	held = asyncio.ensure_future(s.aget("k-3", None))  # in manager 3's lane
	await asyncio.sleep(0.05)
	waiting = asyncio.ensure_future(s.aget_tensor("t"))  # waits for that lane
	await asyncio.sleep(0.05)
	# Manager 1's lane is free while the tensor call waits: it takes both at once.
	assert await asyncio.wait_for(s.aget("x-1", None), 1) is None
	assert not held.done() and not waiting.done()
	fake.silent.discard(3)
	with fake.lock:
		fake.lock.notify_all()
	assert await held is None and list(await waiting) == [1.0]
	assert max(fake.most_in_flight.values()) == 1


async def test_without_manager_of_the_async_calls_have_no_lanes(monkeypatch):
	fake = FakeRadex()  # a RaDEX that cannot tell a key's manager
	fake.install(monkeypatch)
	s = RadexStore.attach("d", clients=3)
	assert not s.lanes and fake.clients == 1  # no client to hash keys with
	await asyncio.gather(*(s.aput(f"k-{i}", i) for i in range(12)))
	assert [await s.aget(f"k-{i}") for i in range(12)] == list(range(12))
	assert fake.clients <= 1 + 3


async def test_an_async_call_that_times_out_waits_without_a_thread(monkeypatch):
	import flowgentic.store as store_module

	fake = FakeRadex(managers=2)
	fake.install(monkeypatch)
	s = RadexStore("d", timeout=1, clients=1)
	pauses = []

	async def sleep(seconds):
		pauses.append(seconds)
		# The one thread is free between attempts: another call gets through.
		assert await s.aget("other-1", None) is None

	monkeypatch.setattr(store_module.asyncio, "sleep", sleep)
	fake.timeouts_of["k-0"] = 2
	await s.aput("k-0", 1)
	assert s.get("k-0") == 1 and s.timeouts == 2 and len(pauses) == 2


def test_a_radex_store_needs_a_client_for_its_async_calls(monkeypatch):
	FakeRadex().install(monkeypatch)
	with pytest.raises(ValueError, match="clients"):
		RadexStore("d", clients=0)


def test_a_radex_store_needs_a_deadline_of_zero_or_more(monkeypatch):
	FakeRadex().install(monkeypatch)
	for deadline in (-1, float("nan")):
		with pytest.raises(ValueError, match="deadline"):
			RadexStore("d", deadline=deadline)
	RadexStore("d", deadline=0)  # no calls made again
	RadexStore("d", deadline=float("inf"))  # none given up


async def test_a_call_cancelled_as_its_lane_frees_is_cancelled_and_does_not_run():
	"""On Python 3.11, ``wait_for`` returns normally, and swallows a cancel,
	when its waiter is cancelled just after the future it waits for resolved: the
	call would take the lane it was cancelled for, and run."""
	lanes = _Lanes()
	await lanes.take(frozenset({0}), time.monotonic() + 10)
	waiter = asyncio.ensure_future(lanes.take(frozenset({0}), time.monotonic() + 10))
	await asyncio.sleep(0.05)
	lanes.give(frozenset({0}))  # the waiter's future is resolved ...
	waiter.cancel()  # ... and the waiter is cancelled in the same iteration
	with pytest.raises(asyncio.CancelledError):
		await waiter
	assert not lanes._busy and not lanes._waiting


async def test_a_wait_for_a_lane_without_a_deadline_ends_when_the_lane_frees():
	lanes = _Lanes()
	await lanes.take(frozenset({0}), math.inf)
	waiter = asyncio.ensure_future(lanes.take(frozenset({0}), math.inf))
	await asyncio.sleep(0.05)
	assert not waiter.done()
	lanes.give(frozenset({0}))
	await asyncio.wait_for(waiter, 5)
	assert lanes._busy == {0}


def in_lanes(lanes: _Lanes, order: list):
	"""A call in ``lanes`` that notes when it runs: it holds its lanes across an
	await, as a call on its thread does."""

	async def call(name, managers):
		managers = frozenset(managers)
		await lanes.take(managers, math.inf)
		order.append(name)
		await asyncio.sleep(0)
		lanes.give(managers)

	return call


async def test_a_freed_lane_goes_to_one_waiter_so_many_waiters_cost_little():
	"""A freed lane goes to its first waiter alone: each of 4,000 calls for one
	lane waits once. Woken all at once to race for it, the others each waited
	again, and the 4,000 took 37 s on a laptop; one at a time, they take 0.2 s."""
	lanes = _Lanes()
	call = in_lanes(lanes, order := [])
	await lanes.take(frozenset({0}), math.inf)
	calls = [asyncio.ensure_future(call(i, {0})) for i in range(4000)]
	await asyncio.sleep(0)
	lanes.give(frozenset({0}))
	await asyncio.wait_for(asyncio.gather(*calls), 5)
	assert order == list(range(4000))
	assert not lanes._busy and not lanes._waiting


async def test_a_freed_lane_goes_to_its_waiters_in_the_order_they_came():
	lanes = _Lanes()
	call = in_lanes(lanes, order := [])
	await lanes.take(frozenset({0}), math.inf)
	waiting = [asyncio.ensure_future(call(i, {0})) for i in range(5)]
	await asyncio.sleep(0.01)
	lanes.give(frozenset({0}))
	# A call made as the lane frees finds it handed on, and waits behind them.
	late = asyncio.ensure_future(call("late", {0}))
	await asyncio.wait_for(asyncio.gather(*waiting, late), 5)
	assert order == [0, 1, 2, 3, 4, "late"]
	assert not lanes._busy and not lanes._waiting


async def test_a_waiter_that_stops_waiting_leaves_its_place_or_hands_its_lane_on():
	lanes = _Lanes()
	call = in_lanes(lanes, order := [])
	await lanes.take(frozenset({0}), math.inf)
	waiting = [asyncio.ensure_future(call(i, {0})) for i in range(4)]
	await asyncio.sleep(0.01)
	waiting[2].cancel()  # leaves the queue
	lanes.give(frozenset({0}))  # the lane goes to the first ...
	waiting[0].cancel()  # ... cancelled in the same iteration: it goes on to the next
	done = asyncio.gather(*waiting, return_exceptions=True)
	results = await asyncio.wait_for(done, 5)
	cancelled = [isinstance(r, asyncio.CancelledError) for r in results]
	assert cancelled == [True, False, True, False]
	assert order == [1, 3]  # the cancelled ones never ran
	assert not lanes._busy and not lanes._waiting


async def test_a_waiter_handed_its_lane_as_its_time_runs_out_holds_it(monkeypatch):
	"""Its wait ends out of time, and the lane is handed to it before it looks:
	it holds the lane, which would otherwise be lost, and its call goes on."""
	lanes = _Lanes()
	lane = frozenset({0})
	await lanes.take(lane, math.inf)
	wait = asyncio.wait

	async def out_of_time_as_the_lane_frees(fs, *, timeout=None):
		monkeypatch.undo()  # this wait only
		done, pending = await wait(fs, timeout=timeout)
		assert not done  # out of time ...
		lanes.give(lane)  # ... and the call that held the lane ends
		return done, pending

	monkeypatch.setattr(asyncio, "wait", out_of_time_as_the_lane_frees)
	await lanes.take(lane, time.monotonic() + 0.01)  # holds it: no _NoLane
	assert lanes._busy == {0} and not lanes._waiting
	lanes.give(lane)
	assert not lanes._busy


def test_a_waiter_closed_with_its_loop_hands_its_lane_to_no_one():
	"""A waiter is handed its lane, and its loop stops and closes before it
	resumes; its coroutine is closed later, as when it is collected. The loop's
	other calls are gone with it: handing the lane on to one would schedule a
	callback on the closed loop, and raise."""
	lanes = _Lanes()
	lane = frozenset({0})
	loop = asyncio.new_event_loop()
	loop.set_exception_handler(lambda loop, context: None)  # its tasks are left

	async def two_waiters():
		await lanes.take(lane, math.inf)
		handed = asyncio.ensure_future(lanes.take(lane, math.inf))
		waiting = asyncio.ensure_future(lanes.take(lane, math.inf))
		await asyncio.sleep(0)
		return handed, waiting

	handed, waiting = loop.run_until_complete(two_waiters())
	lanes.give(lane)  # to ``handed``, on the stopped loop: it does not resume
	loop.close()
	assert not handed.done() and not waiting.done()
	handed.get_coro().close()
	waiting.get_coro().close()


@pytest.mark.parametrize("first", ["give", "waiter", "waiter cancelled too"])
async def test_a_waiter_whose_future_is_cancelled_takes_no_lane(first):
	"""Nothing here cancels the future a waiter waits on. If something did, the
	waiter would be cancelled and take no lane, whether the lane frees before or
	after it sees the cancel, and the lane would go on to the next waiter."""
	lanes = _Lanes()
	call = in_lanes(lanes, order := [])
	await lanes.take(frozenset({0}), math.inf)
	waiting = [asyncio.ensure_future(call(i, {0})) for i in range(3)]
	await asyncio.sleep(0.01)
	next(iter(lanes._waiting[frozenset({0})])).cancel()  # the first waiter's
	if first == "give":
		lanes.give(frozenset({0}))
	else:
		if first == "waiter cancelled too":
			waiting[0].cancel()
		await asyncio.sleep(0.01)
		assert waiting[0].cancelled() and not order
		assert lanes._busy == {0}  # still ours
		lanes.give(frozenset({0}))
	done = asyncio.gather(*waiting, return_exceptions=True)
	results = await asyncio.wait_for(done, 5)
	assert isinstance(results[0], asyncio.CancelledError)
	assert order == [1, 2]
	assert not lanes._busy and not lanes._waiting


async def test_a_call_on_two_lanes_keeps_its_place_while_it_waits():
	"""It waits holding neither lane, and goes before a call that came after it
	once both of its lanes are free."""
	lanes = _Lanes()
	call = in_lanes(lanes, order := [])
	await lanes.take(frozenset({0}), math.inf)
	await lanes.take(frozenset({1}), math.inf)
	pair = asyncio.ensure_future(call("pair", {0, 1}))
	await asyncio.sleep(0.01)
	single = asyncio.ensure_future(call("single", {1}))
	await asyncio.sleep(0.01)
	lanes.give(frozenset({0}))
	await asyncio.sleep(0.01)
	assert lanes._busy == {1} and not order  # lane 1 is busy: the pair holds neither
	await asyncio.wait_for(lanes.take(frozenset({0}), math.inf), 1)  # free, at once
	lanes.give(frozenset({0}))
	lanes.give(frozenset({1}))
	await asyncio.wait_for(asyncio.gather(pair, single), 5)
	assert order == ["pair", "single"]
	assert not lanes._busy and not lanes._waiting


def test_the_first_timeout_is_logged_whether_or_not_the_call_goes_on(monkeypatch, caplog):
	fake = FakeRadex()
	fake.install(monkeypatch)
	s = RadexStore("d", deadline=0)  # out of time at the first timeout
	fake.timeouts_left = 2
	for _ in range(2):
		with pytest.raises(FakeRadex.TimeoutError):
			s.put("k", 1)
	assert s.timeouts == 2
	assert [r.levelname for r in caplog.records].count("WARNING") == 1  # once a store


async def test_a_sync_call_on_the_event_loop_is_tried_once(monkeypatch):
	"""Its pauses would hold the loop, and every agent of the process, as long as
	the deadline: there it fails after one timeout, as in 0.6.0."""
	import flowgentic.store as store_module

	fake = FakeRadex()
	fake.install(monkeypatch)
	clock = Clock()
	monkeypatch.setattr(store_module, "time", clock)
	s = RadexStore("d", deadline=600)
	fake.timeouts_left = 1
	with pytest.raises(FakeRadex.TimeoutError):
		s.put("k", 1)
	assert s.timeouts == 1 and clock.slept == []
	fake.timeouts_left = 2  # on a thread that runs no loop, it is made again
	await asyncio.to_thread(s.put, "k", 1)
	assert fake.data == {"k": 1} and s.timeouts == 3 and len(clock.slept) == 2


async def test_the_checkpointer_does_not_hold_the_loop_for_a_stores_pauses(monkeypatch):
	"""``KeyValueSaver`` calls the store on the event loop, from the graph's
	async methods."""
	import flowgentic.store as store_module

	fake = FakeRadex()
	fake.install(monkeypatch)
	clock = Clock()
	monkeypatch.setattr(store_module, "time", clock)
	saver = KeyValueSaver(RadexStore("d", deadline=600))
	fake.timeouts_left = 1
	with pytest.raises(FakeRadex.TimeoutError):
		await saver.aput(
			{"configurable": {"thread_id": "t", "checkpoint_ns": ""}},
			{**empty_checkpoint(), "id": "c1"},
			{"step": 0},
			{},
		)
	assert clock.slept == []  # no pause: the saver's calls are made on the loop


async def test_a_call_that_waits_for_a_lane_is_out_of_time_at_its_deadline(monkeypatch):
	fake = FakeRadex(managers=2)
	fake.install(monkeypatch)
	s = RadexStore("d", timeout=1, deadline=0.5, clients=2)
	fake.stalled.add(0)
	held = asyncio.ensure_future(s.aget("k-0", None))
	await until(lambda: fake.in_flight[0] == 1)
	# Three more calls for the manager wait for its lane. Each is out of time
	# half a second after it was made, with the error of a call that timed out
	# on its manager; they do not wait for the one in flight, and one another.
	waiting = [asyncio.ensure_future(s.aget(f"k-{2 * i}", None)) for i in (1, 2, 3)]
	results = await asyncio.wait_for(asyncio.gather(*waiting, return_exceptions=True), 5)
	assert all(isinstance(r, FakeRadex.TimeoutError) for r in results)
	assert s.timeouts == 3 and not held.done()
	lanes = s._lanes_of(asyncio.get_running_loop())
	assert lanes._busy == {0} and not lanes._waiting  # consistent: only the call in flight
	fake.release(0)
	assert await held is None
	assert await asyncio.wait_for(s.aget("k-2", None), 5) is None  # the lane is free


async def test_a_cancelled_call_keeps_its_lanes_until_its_thread_is_done(monkeypatch):
	fake = FakeRadex(managers=2)
	fake.install(monkeypatch)
	s = RadexStore("d", timeout=1, clients=2)
	fake.stalled.add(0)
	put = asyncio.ensure_future(s.aput("k-0", "stale"))
	await until(lambda: fake.in_flight[0] == 1)
	put.cancel()  # its thread's call goes on
	with pytest.raises(asyncio.CancelledError):
		await put
	delete = asyncio.ensure_future(s.adelete("k-0"))
	await asyncio.sleep(0.3)
	# The put still holds the manager's lane, and a thread: the delete does not
	# overtake it, or the put would land after it.
	assert fake.in_flight[0] == 1 and not delete.done()
	fake.release(0)
	await delete
	assert "k-0" not in fake.data  # the put landed first, then the delete


async def test_a_call_cancelled_before_its_thread_starts_it_gives_its_lanes_back(monkeypatch):
	fake = FakeRadex(managers=2)
	fake.install(monkeypatch)
	s = RadexStore("d", timeout=1, clients=1)
	lanes = s._lanes_of(asyncio.get_running_loop())
	fake.stalled.add(0)
	held = asyncio.ensure_future(s.aget("k-0", None))  # on the one thread
	await until(lambda: fake.in_flight[0] == 1)
	queued = asyncio.ensure_future(s.aget("k-1", None))  # lane 1 is free, no thread is
	await until(lambda: lanes._busy == {0, 1})
	queued.cancel()
	with pytest.raises(asyncio.CancelledError):
		await queued
	await until(lambda: lanes._busy == {0})  # it never ran: its lane is back
	assert fake.in_flight[1] == 0 and fake.most_in_flight[1] == 0
	fake.release(0)
	assert await held is None
	await until(lambda: not lanes._busy)


class BlockImport:
	"""A finder that makes one module unimportable, as if it were not installed."""

	def __init__(self, name: str) -> None:
		self.name = name

	def find_spec(self, fullname, path, target=None):
		if fullname == self.name:
			raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)


def block(monkeypatch, name: str) -> None:
	for loaded in [m for m in sys.modules if m == "radex" or m.startswith("radex.")]:
		monkeypatch.delitem(sys.modules, loaded)
	monkeypatch.setattr(sys, "meta_path", [BlockImport(name), *sys.meta_path])


def test_radex_missing_says_how_to_get_it(monkeypatch):
	block(monkeypatch, "radex")
	with pytest.raises(ModuleNotFoundError, match="built from source") as raised:
		RadexStore("descriptor")
	assert raised.value.name == "radex"


def test_a_partial_radex_build_keeps_its_own_error(monkeypatch):
	fake = FakeRadex()
	fake.install(monkeypatch)
	monkeypatch.setitem(sys.modules, "radex.clients.core", None)
	with pytest.raises(ModuleNotFoundError, match="radex.clients.core") as raised:
		RadexStore("descriptor")
	assert "built from source" not in str(raised.value)


def graph(saver, stop_inside: bool = False):
	async def a(state: MessagesState):
		return {"messages": [("ai", "a")]}

	async def b(state: MessagesState):
		if stop_inside:
			value = interrupt({"why": "wait"})
			return {"messages": [("ai", f"b {value}")]}
		return {"messages": [("ai", "b")]}

	g = StateGraph(MessagesState)
	g.add_node("a", a)
	g.add_node("b", b)
	g.add_edge(START, "a")
	g.add_edge("a", "b")
	g.add_edge("b", END)
	return g.compile(checkpointer=saver, interrupt_before=[] if stop_inside else ["b"])


@pytest.mark.parametrize("stop_inside", [False, True])
async def test_an_interrupted_graph_resumes_from_the_store(store, stop_inside):
	saver = KeyValueSaver(store)
	config = {"configurable": {"thread_id": "agent-1"}}
	out = await graph(saver, stop_inside).ainvoke(
		{"messages": [("human", "hi")]}, config, durability="exit"
	)
	assert [m.content for m in out["messages"]] == ["hi", "a"]
	fresh = graph(KeyValueSaver(store), stop_inside)  # nothing carries over in memory
	assert (await fresh.aget_state(config)).next == ("b",)
	resume = Command(resume="done") if stop_inside else None
	out = await fresh.ainvoke(resume, config, durability="exit")
	assert out["messages"][-1].content == ("b done" if stop_inside else "b")
	assert saver.checkpoints_put == 1


def agent_config(i: int) -> dict:
	return {"configurable": {"thread_id": f"agent-{i}"}}


def suspend_agents(descriptor: str, agents: int, out) -> None:
	"""A Dragon process: run each agent until it suspends, then exit."""

	async def run():
		saver = KeyValueSaver(RadexStore.attach(descriptor))
		g = graph(saver, stop_inside=True)
		outs = await asyncio.gather(
			*(
				g.ainvoke(
					{"messages": [("human", f"hi {i}")]},
					agent_config(i),
					durability="exit",
				)
				for i in range(agents)
			)
		)
		return {
			"pid": os.getpid(),
			"suspended": sum("__interrupt__" in o for o in outs),
			"checkpoints_put": saver.checkpoints_put,
		}

	out.put(asyncio.run(run()))


def resume_agents(descriptor: str, agents: int, out) -> None:
	"""A second Dragon process: find each agent suspended in the store, and
	resume it to its end."""

	async def run():
		saver = KeyValueSaver(RadexStore.attach(descriptor))
		g = graph(saver, stop_inside=True)
		waiting = [(await g.aget_state(agent_config(i))).next for i in range(agents)]
		outs = await asyncio.gather(
			*(
				g.ainvoke(
					Command(resume=f"done {i}"), agent_config(i), durability="exit"
				)
				for i in range(agents)
			)
		)
		return {
			"pid": os.getpid(),
			"waiting_at": sorted(set(waiting)),
			"answers": [[m.content for m in o["messages"]] for o in outs],
			"checkpoints_put": saver.checkpoints_put,
		}

	out.put(asyncio.run(run()))


@pytest.mark.dragon
def test_an_agent_suspended_by_one_dragon_process_resumes_in_another(dragon_descriptor):
	"""Agents suspend in one Dragon process, which then exits; a second process
	finds them in the dictionary and resumes them."""
	from _dragon import dragon_queue, join, start, take

	agents = 32
	out = dragon_queue()
	first = start(suspend_agents, dragon_descriptor, agents, out)
	(suspended,) = take(out, 1)
	join(first)  # nothing of the agents is left in a process
	second = start(resume_agents, dragon_descriptor, agents, out)
	(resumed,) = take(out, 1)
	join(second)
	assert len({suspended["pid"], resumed["pid"], os.getpid()}) == 3
	assert suspended["suspended"] == agents
	assert resumed["waiting_at"] == [("b",)]
	assert resumed["answers"] == [
		["hi " + str(i), "a", f"b done {i}"] for i in range(agents)
	]
	# With exit durability: one checkpoint at the suspension, one at the end.
	assert suspended["checkpoints_put"] == resumed["checkpoints_put"] == agents
	final = KeyValueSaver(RadexStore.attach(dragon_descriptor))
	assert (
		final.get_tuple(agent_config(0))
		.checkpoint["channel_values"]["messages"][-1]
		.content
		== "b done 0"
	)


async def test_retention_list_and_delete():
	store = MemoryStore()
	saver = KeyValueSaver(store, keep_last=2)
	config = {"configurable": {"thread_id": "t"}}
	g = graph(saver)
	await g.ainvoke({"messages": [("human", "hi")]}, config, durability="sync")
	await g.ainvoke(None, config, durability="sync")
	items = list(saver.list(config))
	assert len(items) == 2  # keep_last
	assert items[0].checkpoint["id"] > items[1].checkpoint["id"]  # newest first
	assert len(list(saver.list(config, limit=1))) == 1
	assert list(saver.list(config, before=items[0].config)) == items[1:]
	with pytest.raises(NotImplementedError, match="thread_id"):
		list(saver.list(None))
	saver.delete_thread("t")
	assert store.keys() == []


def checkpoint(saver, checkpoint_id: str, parent: str | None = None) -> dict:
	"""Put an empty checkpoint with this id; return its config."""
	configurable = {"thread_id": "t", "checkpoint_ns": ""}
	if parent:
		configurable["checkpoint_id"] = parent
	cp = empty_checkpoint()
	cp["id"] = checkpoint_id
	return saver.put({"configurable": configurable}, cp, {"step": 0}, {})


def pending(saver, config) -> list:
	return sorted(
		(channel, value) for _, channel, value in saver.get_tuple(config).pending_writes
	)


def test_writes_are_kept_once_and_special_writes_replace():
	saver = KeyValueSaver(MemoryStore())
	config = checkpoint(saver, "c1")
	saver.put_writes(config, [("x", 1)], task_id="task")
	saver.put_writes(config, [("x", 2)], task_id="task")  # a regular write: kept once
	saver.put_writes(config, [("__error__", "e1")], task_id="task")
	saver.put_writes(config, [("__error__", "e2")], task_id="task")  # special: replaces
	saver.put_writes(config, [("y", 3)], task_id="other")
	assert pending(saver, config) == [("__error__", "e2"), ("x", 1), ("y", 3)]
	# a saver in another process, which has not seen these writes, adds to them
	again = KeyValueSaver(saver.store)
	again.put_writes(config, [("z", 4)], task_id="third")
	assert pending(again, config) == [("__error__", "e2"), ("x", 1), ("y", 3), ("z", 4)]


def test_a_new_checkpoint_has_none_of_the_previous_ones_writes():
	for keep_last in (1, 2):
		saver = KeyValueSaver(MemoryStore(), keep_last=keep_last)
		first = checkpoint(saver, "c1")
		saver.put_writes(first, [("x", 1)], task_id="task")
		second = checkpoint(saver, "c2", parent="c1")
		latest = {"configurable": {"thread_id": "t"}}
		assert saver.get_tuple(latest).checkpoint["id"] == "c2"
		assert pending(saver, latest) == [] and pending(saver, second) == []
		if keep_last == 2:  # the older one keeps its writes, and takes new ones
			saver.put_writes(first, [("y", 2)], task_id="late")
			assert pending(saver, first) == [("x", 1), ("y", 2)]
			assert pending(saver, second) == []
		else:
			assert saver.get_tuple(first) is None
			saver.put_writes(second, [("z", 3)], task_id="task")
			saver.put_writes(first, [("y", 2)], task_id="late")  # not kept: dropped
			assert pending(saver, second) == [("z", 3)]


def test_namespaces_are_listed_and_deleted_with_the_thread():
	store = MemoryStore()
	saver = KeyValueSaver(store)
	checkpoint(saver, "c1")
	sub = {"configurable": {"thread_id": "t", "checkpoint_ns": "child:1"}}
	cp = empty_checkpoint()
	cp["id"] = "s1"
	saver.put(sub, cp, {"step": 0}, {})
	listed = [
		(item.config["configurable"]["checkpoint_ns"], item.checkpoint["id"])
		for item in saver.list({"configurable": {"thread_id": "t"}})
	]
	assert listed == [("child:1", "s1"), ("", "c1")]
	assert (
		next(saver.list({"configurable": {"thread_id": "t"}}, limit=1)).checkpoint["id"]
		== "s1"
	)
	saver.delete_thread("t")
	assert store.keys() == []


def put_named(
	saver, checkpoint_id, parent=None, campaign=None, ns="", thread="t", fork=False
) -> None:
	"""Put an empty checkpoint, named after ``campaign`` as a campaign's
	host's config names it, or with a plain config; with ``fork``, as
	LangGraph puts the copy of a checkpoint (``as_node="__copy__"``)."""
	configurable = {"thread_id": thread, "checkpoint_ns": ns}
	if parent:
		configurable["checkpoint_id"] = parent
	config = {"configurable": configurable}
	if campaign:
		config["metadata"] = {CAMPAIGN_KEY: campaign}
	cp = empty_checkpoint()
	cp["id"] = checkpoint_id
	metadata = {"source": "fork", "step": 1} if fork else {"step": 0}
	saver.put(config, cp, metadata, {})


def campaign_of(saver, ns="", checkpoint_id=None, thread="t"):
	configurable = {"thread_id": thread, "checkpoint_ns": ns}
	if checkpoint_id:
		configurable["checkpoint_id"] = checkpoint_id
	return saver.get_tuple({"configurable": configurable}).metadata.get(CAMPAIGN_KEY)


@pytest.mark.parametrize("keep_last", [1, 2])
def test_a_plain_write_keeps_the_campaign_of_the_checkpoint_it_follows(keep_last):
	"""A root checkpoint put with a plain config names the campaign of the
	one it follows, read from the store by a saver that has not seen it; a
	name given wins; a subgraph's checkpoint takes none, and a thread made
	again after a delete names none, by this saver or another."""
	store = MemoryStore()
	saver = KeyValueSaver(store, keep_last=keep_last)
	put_named(saver, "c1", campaign="u")
	put_named(saver, "c2", parent="c1")
	assert campaign_of(KeyValueSaver(store)) == "u"
	# the same put made again, after it replaced its parent
	put_named(saver, "c2", parent="c1")
	put_named(KeyValueSaver(store, keep_last=keep_last), "c2", parent="c1")
	assert campaign_of(KeyValueSaver(store)) == "u"
	put_named(KeyValueSaver(store, keep_last=keep_last), "c3", parent="c2")
	assert campaign_of(KeyValueSaver(store)) == "u"
	put_named(saver, "s1", ns="child:1", campaign="u")
	put_named(saver, "s2", parent="s1", ns="child:1")
	assert campaign_of(saver, ns="child:1") is None  # the root's name only
	put_named(saver, "c4", parent="c3", campaign="v")
	put_named(saver, "c5", parent="c4")
	assert campaign_of(KeyValueSaver(store)) == "v"
	if keep_last == 2:  # from an older checkpoint the saver keeps, its name
		put_named(KeyValueSaver(store, keep_last=2), "c6", parent="c4")
		assert campaign_of(KeyValueSaver(store)) == "v"
	saver.delete_thread("t")
	put_named(saver, "c7", parent="c6" if keep_last == 2 else "c5")  # deleted
	assert campaign_of(KeyValueSaver(store)) is None
	put_named(saver, "c8", parent="c7")
	assert campaign_of(KeyValueSaver(store)) is None
	# Another saver deletes the thread and makes it again: what this one
	# remembers is of a checkpoint that is gone.
	put_named(saver, "c9", parent="c8", campaign="u")
	other = KeyValueSaver(store, keep_last=keep_last)
	other.delete_thread("t")
	put_named(other, "d1")
	put_named(saver, "d2", parent="d1")
	assert campaign_of(KeyValueSaver(store)) is None


def test_a_plain_write_reads_one_checkpoint_when_the_saver_forgot_the_thread(
	monkeypatch,
):
	"""A saver remembers the threads it touched last; over one it forgot, or
	never saw, as in a new process, a plain write reads the head alone."""
	from flowgentic.langgraph import checkpoint as module

	monkeypatch.setattr(module._Heads, "kept", 2)
	store = CountingStore()
	saver = KeyValueSaver(store)
	for thread in ("t1", "t2", "t3"):
		put_named(saver, "c1", campaign=thread, thread=thread)
	store.take()
	put_named(saver, "c2", parent="c1", thread="t3")  # remembered
	put_named(saver, "c2", parent="c1", thread="t3")  # made again
	assert store.take() == {"put": 2}
	put_named(saver, "c2", parent="c1", thread="t1")  # forgotten
	assert store.take() == {"get": 1, "put": 1}
	put_named(KeyValueSaver(store), "c2", parent="c1", thread="t2")  # never seen
	assert store.take() == {"get": 1, "put": 1}
	assert [campaign_of(KeyValueSaver(store), thread=t) for t in ("t1", "t2", "t3")] == [
		"t1",
		"t2",
		"t3",
	]
	assert len(saver._heads._seen) == 2


def test_the_saver_forgets_the_thread_it_touched_least_recently(monkeypatch):
	"""A thread touched again is remembered over one touched since."""
	from flowgentic.langgraph import checkpoint as module

	monkeypatch.setattr(module._Heads, "kept", 2)
	store = CountingStore()
	saver = KeyValueSaver(store)
	put_named(saver, "c1", campaign="u", thread="t1")
	put_named(saver, "c1", campaign="u", thread="t2")
	put_named(saver, "c2", parent="c1", thread="t1")  # touched again
	put_named(saver, "c1", campaign="u", thread="t3")
	store.take()
	put_named(saver, "c3", parent="c2", thread="t1")
	assert store.take() == {"put": 1}
	put_named(saver, "c2", parent="c1", thread="t2")
	assert store.take() == {"get": 1, "put": 1}


def test_a_plain_write_after_an_evicted_parent_names_no_campaign():
	"""A parent the saver no longer keeps gives no name to carry."""
	store = MemoryStore()
	saver = KeyValueSaver(store)
	put_named(saver, "c1", campaign="u")
	put_named(saver, "c2", parent="c1", campaign="u")
	put_named(KeyValueSaver(store), "c3", parent="c1")
	assert campaign_of(KeyValueSaver(store)) is None


@pytest.mark.parametrize("keep_last", [1, 2])
def test_a_fork_names_the_campaign_of_the_checkpoint_it_copies(keep_last):
	"""A fork puts a copy of a checkpoint as a new child of that
	checkpoint's parent, or with no parent, as with ``exit`` durability: it
	names the campaign of the checkpoint it copies, read from the store by a
	saver that has not seen it, and of an older checkpoint the saver keeps,
	just read. A fork of a thread made again outside the campaign names
	none."""
	store = MemoryStore()
	saver = KeyValueSaver(store, keep_last=keep_last)
	put_named(saver, "c1", campaign="u")
	put_named(saver, "c2", fork=True)  # c1 has no parent
	assert campaign_of(KeyValueSaver(store)) == "u"
	put_named(KeyValueSaver(store, keep_last=keep_last), "c3", fork=True)
	assert campaign_of(KeyValueSaver(store)) == "u"
	put_named(saver, "c4", parent="c3", campaign="u")
	put_named(KeyValueSaver(store, keep_last=keep_last), "c5", parent="c3", fork=True)
	assert campaign_of(KeyValueSaver(store)) == "u"
	put_named(saver, "c5", parent="c3", fork=True)  # made again
	assert campaign_of(KeyValueSaver(store)) == "u"
	put_named(saver, "c6", parent="c5")
	if keep_last == 2:  # a fork of c5, which c6 follows
		assert campaign_of(saver, checkpoint_id="c5") == "u"
		put_named(saver, "c7", parent="c3", fork=True)
		assert campaign_of(KeyValueSaver(store)) == "u"
	saver.delete_thread("t")
	put_named(saver, "d1")
	put_named(saver, "d2", fork=True)
	put_named(KeyValueSaver(store), "d3", fork=True)
	assert campaign_of(KeyValueSaver(store)) is None


def test_a_fork_of_the_checkpoint_the_saver_read_costs_no_store_call():
	"""A fork of the checkpoint just read, as ``aupdate_state`` reads it,
	costs its put alone, with a parent or with none."""
	store = CountingStore()
	saver = KeyValueSaver(store)
	put_named(saver, "c1", campaign="u")
	campaign_of(saver)
	store.take()
	put_named(saver, "c2", fork=True)
	assert store.take() == {"put": 1}
	put_named(saver, "c3", parent="c2", campaign="u")
	campaign_of(saver)
	store.take()
	put_named(saver, "c4", parent="c2", fork=True)
	assert store.take() == {"put": 1}
	assert campaign_of(KeyValueSaver(store)) == "u"


@pytest.mark.parametrize("keep_last", [2, 3])
def test_a_fork_of_an_older_checkpoint_names_its_campaign_unread(keep_last):
	"""Above ``keep_last=1``, a fork of an older checkpoint the saver keeps,
	by a saver that has not read it, names that checkpoint's campaign, found
	among the kept ones, not its parent's, nor none when the parent is no
	longer kept. (``aupdate_state`` reads the checkpoint it forks first.)"""
	def thread() -> MemoryStore:
		# c1 (v) -> c2 (u) -> c3: c2 is kept, and c1 only at keep_last=3.
		store = MemoryStore()
		put_named(KeyValueSaver(store, keep_last=keep_last), "c1", campaign="v")
		put_named(
			KeyValueSaver(store, keep_last=keep_last), "c2", parent="c1", campaign="u"
		)
		put_named(KeyValueSaver(store, keep_last=keep_last), "c3", parent="c2")
		return store

	store = thread()
	put_named(KeyValueSaver(store, keep_last=keep_last), "f1", parent="c1", fork=True)
	assert campaign_of(KeyValueSaver(store)) == "u"  # c2's, not c1's or none
	if keep_last == 3:  # a copy of c1, which has no parent
		store = thread()
		put_named(KeyValueSaver(store, keep_last=3), "f2", fork=True)
		assert campaign_of(KeyValueSaver(store)) == "v"


def test_a_fork_unread_reads_the_kept_checkpoints_until_the_one_it_copies():
	"""Unread, a fork reads the head, the index, and the older checkpoints
	the saver keeps, newest first, until the one it copies; a plain write
	reads the head, and its parent if the head is not it."""
	costs = {}
	for name, parent, fork in (
		("f1", "c2", True),  # copies c3: head, index, c3
		("f2", None, True),  # copies c1: head, index, c3, c2, c1
		("p1", "c2", False),  # follows c2: head, c2
	):
		store = CountingStore()
		put_named(KeyValueSaver(store, keep_last=4), "c1", campaign="u")
		for i in (2, 3, 4):
			put_named(KeyValueSaver(store, keep_last=4), f"c{i}", parent=f"c{i - 1}")
		store.take()
		saver = KeyValueSaver(store, keep_last=4)
		saver._kept_carrier = counted(saver._kept_carrier, costs, name, store)
		put_named(saver, name, parent=parent, fork=fork)
		assert campaign_of(KeyValueSaver(store)) == "u"
	assert costs == {"f1": 3, "f2": 5, "p1": 2}


@pytest.mark.parametrize("kept", [True, False])
def test_a_fork_whose_copy_is_gone_names_its_parents_campaign_if_kept(kept):
	"""Unread, a fork whose copied checkpoint the store no longer holds, or
	never did, names the campaign of its parent, if kept, read on the way
	there, without reading older ones; else none, at no further read."""
	costs = {}
	store = CountingStore()
	put_named(KeyValueSaver(store, keep_last=4), "c1", campaign="v")
	put_named(KeyValueSaver(store, keep_last=4), "c2", parent="c1", campaign="u")
	put_named(KeyValueSaver(store, keep_last=4), "c3", parent="c2", campaign="w")
	put_named(KeyValueSaver(store, keep_last=4), "c4", parent="c3")
	store.delete("lg/t//c/c3")  # the checkpoint the fork copies
	if not kept:
		store.delete("lg/t//c/c2")
	store.take()
	saver = KeyValueSaver(store, keep_last=4)
	saver._kept_carrier = counted(saver._kept_carrier, costs, "f1", store)
	put_named(saver, "f1", parent="c2", fork=True)
	# head, index, c3, then c2, the parent: c1 is older than the parent
	assert costs == {"f1": 4}
	assert campaign_of(KeyValueSaver(store)) == ("u" if kept else None)


@pytest.mark.parametrize("keep_last", [1, 2, 3])
async def test_a_fork_of_delta_state_whose_parent_is_gone_keeps_its_history(
	keep_last,
):
	"""A fork copies a checkpoint as a new child of that checkpoint's parent.
	With a delta channel not snapshotted since, it takes the history of the
	checkpoint it copies when the saver no longer keeps the parent: a fork of
	the head at ``keep_last=1``, of the oldest kept checkpoint above."""
	from typing import Annotated, TypedDict

	DeltaChannel = pytest.importorskip("langgraph.channels.delta").DeltaChannel

	def accumulate(state, batches):
		return state + [value for batch in batches for value in batch]

	class State(TypedDict):
		history: Annotated[list[str], DeltaChannel(accumulate, snapshot_frequency=100)]

	builder = StateGraph(State)
	builder.add_node("append", lambda state: {"history": ["node"]})
	builder.add_edge(START, "append")
	builder.add_edge("append", END)
	store = MemoryStore()
	graph = builder.compile(checkpointer=KeyValueSaver(store, keep_last=keep_last))
	config = {"configurable": {"thread_id": "delta"}}
	for label in ["one", "two"]:
		await graph.ainvoke({"history": [label]}, config)
	states = [s async for s in graph.aget_state_history(config)]
	assert len(states) == keep_last
	copied = states[-1]
	assert copied.parent_config is not None
	assert copied.values["history"]
	forked = await graph.aupdate_state(copied.config, None, as_node="__copy__")
	assert (await graph.aget_state(forked)).values == copied.values
	again = builder.compile(checkpointer=KeyValueSaver(store, keep_last=keep_last))
	assert (await again.aget_state(config)).values == copied.values
	await again.ainvoke({"history": ["three"]}, config)
	assert (await again.aget_state(config)).values["history"] == [
		*copied.values["history"],
		"three",
		"node",
	]


def delta_graph():
	from typing import Annotated, TypedDict

	DeltaChannel = pytest.importorskip("langgraph.channels.delta").DeltaChannel

	def accumulate(state, batches):
		return state + [value for batch in batches for value in batch]

	class State(TypedDict):
		history: Annotated[list[str], DeltaChannel(accumulate, snapshot_frequency=100)]

	builder = StateGraph(State)
	builder.add_node("append", lambda state: {"history": ["node"]})
	builder.add_edge(START, "append")
	builder.add_edge("append", END)
	return builder


@pytest.mark.parametrize("keep_last", [2, 3])
async def test_a_delta_fork_takes_the_history_of_its_copy_not_of_a_sibling(keep_last):
	"""An update from the copied checkpoint's parent makes a sibling of it,
	with the same parent and other channel versions. With the parent gone,
	a fork takes the history of the checkpoint it copies, kept older than
	the sibling, not the sibling's."""
	store = MemoryStore()
	saver = KeyValueSaver(store, keep_last=keep_last)
	graph = delta_graph().compile(checkpointer=saver)
	config = {"configurable": {"thread_id": "delta"}}
	for label in ["one", "two"]:
		await graph.ainvoke({"history": [label]}, config)
	copied = await graph.aget_state(config)
	await graph.aupdate_state(copied.parent_config, {"history": ["t"]}, as_node="append")
	for _ in range(keep_last - 2):  # the sibling is kept, and no longer the head
		await graph.aupdate_state(config, {"history": ["u"]}, as_node="append")
	assert saver.get_tuple(copied.parent_config) is None
	forked = await graph.aupdate_state(copied.config, None, as_node="__copy__")
	assert (await graph.aget_state(forked)).values == copied.values


def test_a_delta_write_whose_parent_is_gone_raises_unless_a_fork_finds_its_copy():
	"""Only a fork takes the history of another checkpoint: a write, or a
	fork with no kept checkpoint of its parent and versions, whose parent is
	gone still raises."""
	saver = KeyValueSaver(MemoryStore(), keep_last=3)
	put_named(saver, "c1")
	cp = empty_checkpoint()
	cp["id"] = "c2"
	cp["channel_versions"] = {"history": 1}
	metadata = {"step": 1, "counters_since_delta_snapshot": {"history": 1}}
	config = {"configurable": {"thread_id": "t", "checkpoint_ns": "", "checkpoint_id": "c0"}}
	with pytest.raises(ValueError, match="missing parent 'c0'"):
		saver.put(config, cp, metadata, {})
	with pytest.raises(ValueError, match="missing parent 'c0'"):
		saver.put(config, cp, {**metadata, "source": "fork"}, {})


def counted(carrier, costs, name, store):
	"""``carrier``, noting under ``name`` the gets made up to its return."""

	def wrapped(*args):
		found = carrier(*args)
		costs[name] = store.calls["get"]
		return found

	return wrapped


class CountingStore(MemoryStore):
	"""Counts the store calls, by operation."""

	def __init__(self):
		super().__init__()
		self.calls = Counter()

	def get(self, key, *default):
		self.calls["get"] += 1
		return super().get(key, *default)

	def put(self, key, value):
		self.calls["put"] += 1
		super().put(key, value)

	def delete(self, key):
		self.calls["delete"] += 1
		super().delete(key)

	def contains(self, key):
		self.calls["contains"] += 1
		return super().contains(key)

	def take(self) -> dict:
		calls, self.calls = dict(self.calls), Counter()
		return calls


async def test_an_agent_that_suspends_costs_six_store_calls_per_suspension():
	"""Each store call is a round trip that blocks the event loop, and RaDEX's
	client grows with each. A suspension writes the checkpoint and its pending
	writes, and the resume reads both back; nothing is deleted."""
	store = CountingStore()
	config = {"configurable": {"thread_id": "agent-1"}}
	g = graph(KeyValueSaver(store), stop_inside=True)
	await g.ainvoke({"messages": [("human", "hi")]}, config, durability="exit")
	assert store.take() == {
		"get": 3,
		"put": 2,
	}  # no checkpoint yet; then the suspension
	await g.ainvoke(Command(resume="done"), config, durability="exit")
	assert store.take() == {
		"get": 2,
		"put": 1,
	}  # the resume's read; the final checkpoint
	await g.ainvoke({"messages": [("human", "again")]}, config, durability="exit")
	await g.ainvoke(Command(resume="done"), config, durability="exit")
	assert store.take() == {"get": 6, "put": 3}  # the same, on a thread with history


def nested(saver):
	"""``graph``'s nodes, the second of which waits for an answer, in a
	subgraph."""
	g = StateGraph(MessagesState)
	g.add_node("inner", graph(None, stop_inside=True))
	g.add_edge(START, "inner")
	g.add_edge("inner", END)
	return g.compile(checkpointer=saver)


async def plain_writes_over(
	saver, build, named: bool, durability: str, update: bool
) -> list:
	"""A thread named after a campaign, or not; then, from a saver in a new
	process, a write (if ``update``) and a resume with plain configs: their
	store calls, and the name the thread ends with. Without the write, a
	subgraph resumes from its own checkpoint."""
	store = saver.store
	config = {"configurable": {"thread_id": "agent-1"}}
	if named:
		config["metadata"] = {CAMPAIGN_KEY: "u"}
	await build(KeyValueSaver(store)).ainvoke(
		{"messages": [("human", "hi")]}, config, durability=durability
	)
	store.take()
	g = build(saver)
	plain = {"configurable": {"thread_id": "agent-1"}}
	if update:
		await g.aupdate_state(plain, {"messages": [("human", "a note")]})
	updated = store.take()
	await g.ainvoke(Command(resume="done"), plain, durability=durability)
	resumed = store.take()
	return [updated, resumed, (await g.aget_state(plain)).metadata.get(CAMPAIGN_KEY)]


@pytest.mark.parametrize("update", [True, False], ids=["update", "resume"])
@pytest.mark.parametrize("durability", ["exit", "sync"])
@pytest.mark.parametrize("build", [functools.partial(graph, stop_inside=True), nested], ids=["flat", "nested"])
async def test_carrying_a_campaign_costs_no_store_call(durability, build, update):
	"""Writes with a plain config over a campaign's thread, from a saver in a
	new process, cost the store calls they would cost with no name to carry:
	the saver knows the name from the read that starts the update and from
	each checkpoint it put since, a subgraph's reads aside."""
	for named in (False, True):
		carrying = await plain_writes_over(KeyValueSaver(CountingStore()), build, named, durability, update)
		without = KeyValueSaver(CountingStore())
		without._carried = lambda *args: None  # as before names were carried
		baseline = await plain_writes_over(without, build, named, durability, update)
		assert carrying[:2] == baseline[:2]
		assert carrying[2] == ("u" if named else None)
	if durability == "exit" and build is not nested and update:
		# the update reads the head and its writes, and puts a checkpoint and
		# its writes; the resume reads them back and puts the last checkpoint
		assert carrying[:2] == [{"get": 4, "put": 2}, {"get": 2, "put": 1}]


@pytest.mark.parametrize("keep_last", [1, 2])
def test_reopened_savers_merge_writes_and_ignore_evicted_checkpoints(keep_last):
	store = MemoryStore()
	first = KeyValueSaver(store, keep_last=keep_last)
	second = KeyValueSaver(store, keep_last=keep_last)
	c1 = checkpoint(first, "c1")
	second.put_writes(c1, [("x", 1)], "one")
	first.put_writes(c1, [("y", 2)], "two")
	checkpoint(first, "c1")  # retrying the put preserves both task writes
	first.put_writes(c1, [("z", 3)], "three")
	assert pending(second, c1) == [("x", 1), ("y", 2), ("z", 3)]
	c2 = checkpoint(second, "c2")
	second.put_writes(c2, [("current", 4)], "four")
	first.put_writes(c1, [("late", 5)], "five")
	assert pending(first, c2) == [("current", 4)]
	if keep_last == 2:
		assert ("late", 5) in pending(second, c1)


def test_writes_can_arrive_before_their_checkpoint():
	saver = KeyValueSaver(MemoryStore())
	c1 = checkpoint(saver, "c1")
	c2 = saver._config("t", "", "c2")
	saver.put_writes(c2, [("future", 1)], "one")
	saver.put_writes(c1, [("current", 2)], "two")
	assert pending(saver, c1) == [("current", 2)]
	checkpoint(saver, "c2", parent="c1")
	assert pending(saver, c2) == [("future", 1)]


def test_thread_and_namespace_separators_cannot_alias():
	saver = KeyValueSaver(MemoryStore())
	configs = []
	for thread, ns, value in [
		("a/b", "c", "one"),
		("a", "b/c", "two"),
		("a%2Fb", "c", "three"),
	]:
		cp = empty_checkpoint()
		cp["id"] = value
		configs.append(
			saver.put(
				{"configurable": {"thread_id": thread, "checkpoint_ns": ns}}, cp, {}, {}
			)
		)
	saver.delete_thread("a")
	assert [saver.get_tuple(c).checkpoint["id"] for c in configs[::2]] == [
		"one",
		"three",
	]
	assert saver.get_tuple(configs[1]) is None


@pytest.mark.parametrize("durability", ["sync", "async", "exit"])
async def test_delta_state_survives_pruning_and_reopening(durability):
	from typing import Annotated, TypedDict

	DeltaChannel = pytest.importorskip("langgraph.channels.delta").DeltaChannel

	def accumulate(state, batches):
		return state + [value for batch in batches for value in batch]

	class State(TypedDict):
		history: Annotated[list[str], DeltaChannel(accumulate, snapshot_frequency=3)]

	builder = StateGraph(State)
	builder.add_node("append", lambda state: {"history": ["node"]})
	builder.add_edge(START, "append")
	builder.add_edge("append", END)
	store = MemoryStore()
	config = {"configurable": {"thread_id": "delta"}}
	expected = []
	for label in ["one", "two", "three", "four"]:
		graph = builder.compile(checkpointer=KeyValueSaver(store))
		await graph.ainvoke({"history": [label]}, config, durability=durability)
		expected.extend([label, "node"])
		assert (await graph.aget_state(config)).values["history"] == expected


def test_parallel_writes_from_two_savers_are_merged():
	from concurrent.futures import ThreadPoolExecutor

	store = MemoryStore()
	savers = [KeyValueSaver(store), KeyValueSaver(store)]
	config = checkpoint(savers[0], "c1")

	def write(i):
		savers[i % 2].put_writes(config, [("output", i)], str(i))

	with ThreadPoolExecutor(max_workers=4) as pool:
		list(pool.map(write, range(32)))
	assert pending(savers[0], config) == [("output", i) for i in range(32)]


def test_delete_removes_early_writes_from_child_namespace():
	store = MemoryStore()
	saver = KeyValueSaver(store)
	config = {
		"configurable": {
			"thread_id": "t",
			"checkpoint_ns": "child",
			"checkpoint_id": "c",
		}
	}
	saver.put_writes(config, [("early", 1)], "task")
	saver.delete_thread("t")
	assert not store.keys()


def test_a_clone_with_an_allowlist_counts_on_the_saver():
	"""With LANGGRAPH_STRICT_MSGPACK set, a compiled graph works on a shallow
	clone of its saver, with a stricter serializer: the saver the application
	holds must still count what the clone puts and reads."""
	from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

	strict = JsonPlusSerializer(allowed_msgpack_modules=None)
	saver = KeyValueSaver(MemoryStore(), serde=strict)
	clone = saver.with_allowlist([("flowgentic.tests", "Nothing")])
	assert clone is not saver
	config = checkpoint(clone, "c1")
	clone.put_writes(config, [("x", 1)], "task")
	assert clone.get_tuple(config) is not None
	stats = saver.stats()
	assert stats["checkpoints_put"] == 1
	assert stats["writes_put"] == 1
	assert stats["checkpoints_read"] == 1
	assert stats["checkpoint_bytes_mean"] > 0
	assert clone.stats() == stats


def test_the_counters_can_be_reset():
	"""As in 0.5.0, an application can set the counters, to reset them between
	phases of a run; a copy of the saver sees the same counts."""
	saver = KeyValueSaver(MemoryStore())
	clone = saver.with_allowlist([("flowgentic.tests", "Nothing")])
	config = checkpoint(saver, "c1")
	saver.put_writes(config, [("x", 1)], "task")
	saver.get_tuple(config)
	saver.checkpoints_put = saver.writes_put = 0
	saver.checkpoints_read = saver.checkpoint_bytes = 0
	assert saver.stats() == {
		"checkpoints_put": 0,
		"writes_put": 0,
		"checkpoints_read": 0,
		"checkpoint_bytes_mean": None,
	}
	checkpoint(clone, "c2", parent="c1")
	assert saver.checkpoints_put == 1 and saver.checkpoint_bytes > 0


def test_a_strict_msgpack_graph_counts_on_the_saver():
	"""The same, end to end, in an interpreter with LANGGRAPH_STRICT_MSGPACK."""
	import subprocess
	import textwrap

	code = textwrap.dedent("""
		import asyncio
		from langgraph.graph import START, MessagesState, StateGraph
		from flowgentic.langgraph import KeyValueSaver
		from flowgentic.store import MemoryStore

		saver = KeyValueSaver(MemoryStore())
		g = StateGraph(MessagesState)
		g.add_node("a", lambda s: {"messages": [("ai", "a")]})
		g.add_edge(START, "a")
		graph = g.compile(checkpointer=saver)
		config = {"configurable": {"thread_id": "t"}}
		asyncio.run(graph.ainvoke({"messages": [("human", "go")]}, config))
		print(saver.stats()["checkpoints_put"])
	""")
	env = {**os.environ, "LANGGRAPH_STRICT_MSGPACK": "true"}
	result = subprocess.run(
		[sys.executable, "-c", code],
		capture_output=True,
		text=True,
		env=env,
		check=False,
	)
	assert result.returncode == 0, result.stderr
	assert int(result.stdout.strip()) > 0


# --- subgraph namespaces ----------------------------------------------------------


def supervisor(saver, turns: int, nested: bool = False):
	"""A graph that runs a subgraph which suspends, ``turns`` times in a loop,
	as a supervisor does; with ``nested``, the suspension is one level deeper."""

	def work(state: MessagesState):
		value = interrupt({"wait": len(state["messages"])})
		return {"messages": [("ai", f"{'x' * 200} {value}")]}

	sub = StateGraph(MessagesState)
	sub.add_node("work", work)
	sub.add_edge(START, "work")
	sub.add_edge("work", END)
	sub = sub.compile()
	if nested:
		mid = StateGraph(MessagesState)
		mid.add_node("inner", sub)
		mid.add_edge(START, "inner")
		mid.add_edge("inner", END)
		sub = mid.compile()
	g = StateGraph(MessagesState)
	g.add_node("sub", sub)
	g.add_edge(START, "sub")
	g.add_conditional_edges(
		"sub", lambda s: "sub" if len(s["messages"]) <= turns else END, ["sub", END]
	)
	return g.compile(checkpointer=saver)


async def run_supervisor(saver, turns, nested, durability, config=None):
	g = supervisor(saver, turns, nested)
	config = config or {"configurable": {"thread_id": "t"}}
	out = await g.ainvoke(
		{"messages": [("human", "go")]}, config, durability=durability
	)
	resumes = 0
	while "__interrupt__" in out:
		resumes += 1
		out = await g.ainvoke(Command(resume=resumes), config, durability=durability)
	return [m.content for m in out["messages"]], resumes


@pytest.mark.parametrize("nested", [False, True], ids=["subgraph", "nested"])
@pytest.mark.parametrize("durability", ["exit", "async", "sync"])
async def test_a_supervisor_loop_keeps_only_its_live_subgraphs(durability, nested):
	"""Each pass of a subgraph has its own namespace. Once the parent has moved
	past the step that ran it, its checkpoints are dropped, so the store holds a
	few namespaces however long the loop runs, and the graph runs as on
	LangGraph's own saver."""
	from langgraph.checkpoint.memory import InMemorySaver

	kept = {}
	for turns in (5, 20):
		store = MemoryStore()
		out, resumes = await run_supervisor(
			KeyValueSaver(store), turns, nested, durability
		)
		assert resumes == turns
		reference, _ = await run_supervisor(InMemorySaver(), turns, nested, durability)
		assert out == reference
		registered = store.get("lg/t/namespaces")
		heads = {k.split("/")[2] for k in store.keys() if k.endswith("/head")}
		assert heads - {""} <= {_key_part(ns) for ns in registered}
		kept[turns] = (len(registered), len(store.keys()))
	assert kept[20] == kept[5]  # no more for a longer loop
	assert kept[20][0] <= (4 if nested else 2)


def _key_part(ns: str) -> str:
	return ns.replace("%", "%25").replace("/", "%2F")


def put_in(saver, ns: str, checkpoint_id: str, parents: dict[str, str] | None = None):
	configurable = {"thread_id": "t", "checkpoint_ns": ns}
	if parents is not None:
		configurable["checkpoint_map"] = parents
	cp = empty_checkpoint()
	cp["id"] = checkpoint_id
	return saver.put({"configurable": configurable}, cp, {"step": 0}, {})


def namespaces(saver) -> list[str]:
	return [ns for ns in saver._namespaces("t") if ns]


def test_a_subgraph_goes_once_its_parent_checkpoint_is_replaced():
	"""A subgraph's namespace is kept while the parent's stored checkpoint is
	the one it ran under, or a newer one has not been saved yet, as when a
	process stops between the child's save and the parent's."""
	saver = KeyValueSaver(MemoryStore())
	checkpoint(saver, "c1")
	put_in(saver, "sub:a", "s1", {"": "c1"})
	put_in(saver, "sub:a|inner:z", "i1", {"": "c1", "sub:a": "s1"})
	put_in(saver, "sub:b", "s2", {"": "c2"})  # the parent's c2 is not saved yet
	assert namespaces(saver) == ["sub:a", "sub:a|inner:z", "sub:b"]
	checkpoint(saver, "c2", parent="c1")
	put_in(saver, "sub:c", "s3", {"": "c3"})
	assert namespaces(saver) == ["sub:b", "sub:c"]  # sub:a and its child gone
	assert (
		saver.get_tuple(
			{"configurable": {"thread_id": "t", "checkpoint_ns": "sub:a|inner:z"}}
		)
		is None
	)
	assert (
		saver.get_tuple(
			{"configurable": {"thread_id": "t", "checkpoint_ns": "sub:b"}}
		).checkpoint["id"]
		== "s2"
	)


def test_subgraphs_of_retained_checkpoints_stay_with_keep_last():
	saver = KeyValueSaver(MemoryStore(), keep_last=2)
	checkpoint(saver, "c1")
	put_in(saver, "sub:a", "s1", {"": "c1"})
	checkpoint(saver, "c2", parent="c1")
	put_in(saver, "sub:b", "s2", {"": "c2"})
	assert namespaces(saver) == ["sub:a", "sub:b"]  # c1 is still retained
	checkpoint(saver, "c3", parent="c2")
	put_in(saver, "sub:c", "s3", {"": "c3"})
	assert namespaces(saver) == ["sub:b", "sub:c"]


def test_a_namespace_without_its_parents_checkpoint_id_is_kept():
	"""A namespace saved without LangGraph's map of parent checkpoints, or
	registered by 0.5.0 as a set, is dropped only with its thread."""
	store = MemoryStore()
	saver = KeyValueSaver(store)
	checkpoint(saver, "c1")
	put_in(saver, "sub:old", "s0")
	store.put("lg/t/namespaces", {"sub:old"} | set(store.get("lg/t/namespaces")))
	checkpoint(saver, "c2", parent="c1")
	put_in(saver, "sub:new", "s1", {"": "c3"})
	assert namespaces(saver) == ["sub:new", "sub:old"]
	saver.delete_thread("t")
	assert store.keys() == []


class Count(TypedDict):
	total: Annotated[int, operator.add]


class Log(TypedDict):
	log: Annotated[list, operator.add]


def with_memory(saver, turns: int, nested: bool):
	"""A supervisor loop that calls a stateful subgraph (``checkpointer=True``),
	which keeps one state across calls under a namespace without a task id,
	and a subgraph that suspends. With ``nested``, the stateful subgraph is
	called from inside a subgraph of its own."""
	mem = StateGraph(Count)
	mem.add_node("inc", lambda s: {"total": 1})
	mem.add_edge(START, "inc")
	mem.add_edge("inc", END)
	memory = mem.compile(checkpointer=True)

	def remember(state):
		return {"log": [("total", memory.invoke({"total": 0})["total"])]}

	if nested:
		inner = StateGraph(Log)
		inner.add_node("remember", remember)
		inner.add_edge(START, "remember")
		inner.add_edge("remember", END)
		team = inner.compile()

		def remember(state):  # noqa: F811
			return {"log": team.invoke({"log": []})["log"]}

	sus = StateGraph(Count)
	sus.add_node("wait", lambda s: {"total": interrupt({"wait": 1})})
	sus.add_edge(START, "wait")
	sus.add_edge("wait", END)
	worker = sus.compile()

	g = StateGraph(Log)
	g.add_node("remember", remember)
	g.add_node(
		"worker", lambda s: {"log": [("worker", worker.invoke({"total": 0})["total"])]}
	)
	g.add_edge(START, "remember")
	g.add_edge("remember", "worker")
	g.add_conditional_edges(
		"worker",
		lambda s: "remember" if len(s["log"]) < 2 * turns else END,
		["remember", END],
	)
	return g.compile(checkpointer=saver)


def totals(saver, turns, nested, durability) -> list[int]:
	g = with_memory(saver, turns, nested)
	config = {"configurable": {"thread_id": "t"}}
	out = g.invoke({"log": []}, config, durability=durability)
	while "__interrupt__" in out:
		out = g.invoke(Command(resume=1), config, durability=durability)
	return [value for key, value in out["log"] if key == "total"]


@pytest.mark.parametrize("nested", [False, True], ids=["subgraph", "nested"])
@pytest.mark.parametrize("durability", ["exit", "async", "sync"])
def test_a_stateful_subgraph_keeps_its_state_next_to_a_supervisor_loop(
	durability, nested
):
	"""A subgraph compiled with ``checkpointer=True`` saves every call under one
	namespace: dropping the namespaces of finished subgraph runs must never
	drop it."""
	from langgraph.checkpoint.memory import InMemorySaver

	got = totals(KeyValueSaver(MemoryStore()), 4, nested, durability)
	assert got == totals(InMemorySaver(), 4, nested, durability)
	assert got == [1, 2, 3, 4]


def test_only_a_namespace_named_after_its_task_is_dropped():
	"""A namespace whose last part has no task id (``name``, not ``name:id``)
	is a stateful subgraph's, reused on every call: it stays, at any depth."""
	saver = KeyValueSaver(MemoryStore())
	checkpoint(saver, "c1")
	put_in(saver, "memory", "m1", {"": "c1"})
	put_in(saver, "team:a", "s1", {"": "c1"})
	put_in(saver, "team:a|memory", "m2", {"": "c1", "team:a": "s1"})
	put_in(saver, "team:a|step:x", "x1", {"": "c1", "team:a": "s1"})
	saver.put(
		{
			"configurable": {
				"thread_id": "t",
				"checkpoint_ns": "team:a",
				"checkpoint_id": "s1",
			}
		},
		{**empty_checkpoint(), "id": "s2"},
		{"step": 1},
		{},
	)
	put_in(saver, "team:a|step:y", "y1", {"": "c1", "team:a": "s2"})
	assert namespaces(saver) == ["memory", "team:a", "team:a|memory", "team:a|step:y"]
	checkpoint(saver, "c2", parent="c1")
	put_in(saver, "team:b", "s3", {"": "c2"})
	assert namespaces(saver) == ["memory", "team:b"]  # team:a went with its subgraphs
	assert (
		saver.get_tuple(
			{"configurable": {"thread_id": "t", "checkpoint_ns": "memory"}}
		).checkpoint["id"]
		== "m1"
	)
