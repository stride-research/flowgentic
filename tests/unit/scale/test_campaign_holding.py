"""Holding a campaign: one process at a time. Each epoch is claimed once; a
holder keeps a lease, and another process opens the campaign only once it
lapses, or by taking it over; a process taken over is stale, and its writes
are refused, by a store that fences them at once, or by itself on a
FileStore. The service store serves a FileStore to many jobs, and fences."""

import asyncio
import contextlib
import errno
import json
import logging
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time

import pytest
from _basics import FAST, ScriptedTransport, reply

from flowgentic.campaign import Campaign, CampaignHeld, Holder
from flowgentic.host import AgentHost
from flowgentic.loop import LoopRunner
from flowgentic.store import FileStore, MemoryStore, StaleEpoch, epoch_key
from flowgentic.store import service as service_module
from flowgentic.store.service import ServiceStore, StoreService

# --- helpers ---------------------------------------------------------------------------


def answers(messages):
    return reply(" / ".join(m["content"] for m in messages if m["role"] == "user"))


def holder_for(store, model=None, ttl=60.0, **host_kwargs):
    campaign = Campaign(store, "screen")
    runner = LoopRunner(model or ScriptedTransport(answers), [], store=campaign.store)
    host_kwargs.setdefault("stagger", FAST)
    host_kwargs.setdefault("collector", None)
    host = AgentHost(runner, campaign=campaign, **host_kwargs)
    return Holder(campaign, host, every=3600.0, ttl=ttl)


@pytest.fixture
async def service(tmp_path):
    """A store service on a FileStore, on a free port; its address and token."""
    server = StoreService(
        FileStore(tmp_path / "served", fsync=False), "127.0.0.1:0", "s3cret"
    )
    await server.start()
    task = asyncio.ensure_future(server.serve_forever())
    yield server.address, "s3cret"
    task.cancel()
    await server.stop()


async def until(condition, seconds=10.0):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out"
        await asyncio.sleep(0.01)


# --- creating a key once ---------------------------------------------------------------


@pytest.mark.parametrize("kind", ["memory", "file", "file with no hard links"])
def test_of_the_threads_that_create_a_key_one_does(tmp_path, kind, monkeypatch):
    if kind == "file with no hard links":

        def link(src, dst):
            raise OSError(errno.EPERM, "no hard links here")

        monkeypatch.setattr(os, "link", link)
    store = MemoryStore() if kind == "memory" else FileStore(tmp_path, fsync=False)
    made = []
    start = threading.Barrier(8)

    def create(i):
        start.wait()
        made.append((i, store.create("claim", i)))

    threads = [threading.Thread(target=create, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    winners = [i for i, ok in made if ok]
    assert len(winners) == 1 and store.get("claim") == winners[0]
    assert store.keys("") == ["claim"]
    # No file of a create left behind, the hidden ones included.
    assert [p.name for p in tmp_path.rglob(".*")] == []


def test_a_create_with_no_hard_links_whose_write_fails_claims_nothing(
    tmp_path, monkeypatch
):
    def link(src, dst):
        raise OSError(errno.EPERM, "no hard links here")

    synced = []
    real_fsync = os.fsync

    def fsync(fd):
        synced.append(fd)
        if len(synced) == 2:  # the key's own file, after the temporary one
            raise OSError(errno.EIO, "the disk failed")
        real_fsync(fd)

    monkeypatch.setattr(os, "link", link)
    monkeypatch.setattr(os, "fsync", fsync)
    store = FileStore(tmp_path, fsync=True)
    with pytest.raises(OSError, match="the disk failed"):
        store.create("claim", 1)
    assert not store.contains("claim")
    assert [p.name for p in tmp_path.rglob(".*")] == []
    assert store.create("claim", 2) and store.get("claim") == 2


def test_a_filestore_create_reraises_errors_other_than_no_links(tmp_path, monkeypatch):
    def link(src, dst):
        raise OSError(errno.ENOSPC, "no space left")

    monkeypatch.setattr(os, "link", link)
    store = FileStore(tmp_path, fsync=False)
    with pytest.raises(OSError, match="no space"):
        store.create("claim", 1)
    assert not store.contains("claim")
    assert [p.name for p in tmp_path.rglob(".*")] == []


# --- epochs and leases -----------------------------------------------------------------


async def test_processes_that_open_a_campaign_at_once_claim_one_epoch_each(tmp_path):
    campaigns = [Campaign(FileStore(tmp_path, fsync=False), "screen") for _ in range(5)]
    found = await asyncio.gather(*(c.open() for c in campaigns), return_exceptions=True)
    assert FileStore(tmp_path).keys("campaign/screen/epochs/") == [
        epoch_key("campaign/screen/", n) for n in range(1, 6)
    ]
    # An open that sees a newer claim before it writes gives way; the newest
    # claim always opens.
    opened = [f for f in found if isinstance(f, int)]
    assert all(isinstance(f, CampaignHeld) for f in found if f not in opened)
    assert 5 in opened and len(set(opened)) == len(opened)
    assert [c.epoch for c in campaigns if c.opened] == opened


async def test_of_two_opens_at_once_the_older_claim_gives_way_before_it_writes():
    store = MemoryStore()
    first = Campaign(store, "screen")
    second = Campaign(store, "screen")
    claim = first._claim

    async def claimed_then_another_opens(epoch):
        n = await claim(epoch)
        await second.open(ttl=60.0)
        return n

    first._claim = claimed_then_another_opens
    with pytest.raises(CampaignHeld, match="another process claimed epoch 2"):
        await first.open(ttl=60.0)
    meta = store.get("campaign/screen/meta")
    assert (meta["epoch"], meta["owner"]) == (2, second.owner)
    assert (await second.lease())["epoch"] == 2
    await second.release()


async def test_an_open_whose_meta_write_is_refused_raises_campaign_held():
    store = MemoryStore()
    first = Campaign(store, "screen")
    second = Campaign(store, "screen")
    call = first._call

    async def claimed_meanwhile(name, *args, **kwargs):
        if name == "put" and args[0].endswith("/meta") and not second.opened:
            await second.open()  # after the first's check, before its meta
        return await call(name, *args, **kwargs)

    first._call = claimed_meanwhile
    with pytest.raises(CampaignHeld, match="claimed an epoch after 1"):
        await first.open()
    assert first.stale
    assert store.get("campaign/screen/meta")["epoch"] == 2


async def test_a_process_opens_its_campaign_again_while_it_holds_it(tmp_path):
    campaign = Campaign(FileStore(tmp_path, fsync=False), "screen")
    assert await campaign.open(ttl=60.0) == 1
    assert await campaign.open() == 2  # its own lease is no other's
    assert (await campaign.lease())["epoch"] == 2
    await campaign.release()


async def test_a_campaign_with_many_claims_past_its_meta_opens():
    store = MemoryStore()
    for n in range(1, 1_101):  # as after a meta restored from a backup
        store.create(epoch_key("campaign/screen/", n), {})
    assert await Campaign(store, "screen").open() == 1_101


async def test_a_holder_keeps_its_lease_and_another_opens_once_it_ends(tmp_path):
    first = holder_for(FileStore(tmp_path, fsync=False), ttl=0.3)
    await first.start()
    lease = await first.campaign.lease()
    assert lease["epoch"] == 1 and lease["owner"] == first.campaign.owner
    await asyncio.sleep(0.5)  # longer than its ttl: renewed meanwhile
    with pytest.raises(CampaignHeld, match="held by epoch 1"):
        await Campaign(FileStore(tmp_path, fsync=False), "screen").open()
    await first.stop()
    assert await first.campaign.lease() is None
    assert await Campaign(FileStore(tmp_path, fsync=False), "screen").open() == 2


async def test_a_killed_holders_lease_lapses(tmp_path):
    first = Campaign(FileStore(tmp_path, fsync=False), "screen")
    await first.open(ttl=0.2)
    first.close()  # killed: its lease is renewed no more
    with pytest.raises(CampaignHeld):
        await Campaign(FileStore(tmp_path, fsync=False), "screen").open()
    await asyncio.sleep(0.25)
    assert await Campaign(FileStore(tmp_path, fsync=False), "screen").open() == 2


async def test_a_campaign_taken_over_on_a_filestore_stops_writing_at_its_next_renewal(
    tmp_path,
):
    first = Campaign(FileStore(tmp_path, fsync=False), "screen")
    await first.open(ttl=0.3)
    await first._keep_log()  # as its holder does
    assert first.note("before") is not None
    await first._flush_log()
    second = Campaign(FileStore(tmp_path, fsync=False), "screen")
    assert await second.open(take_over=True, ttl=60.0) == 2
    assert not first.stale  # it has not looked yet
    await until(lambda: first.stale)
    with pytest.raises(StaleEpoch):
        await first._call("put", first.agent_key("a"), {"status": "queued"})
    with pytest.raises(StaleEpoch):
        first.store.put("x", 1)
    assert first.note("anything") is None
    await first.release()  # not its lease: it stays
    assert (await second.lease())["epoch"] == 2
    await second.release()


async def test_a_campaign_whose_next_epoch_is_claimed_is_stale_at_its_next_renewal(
    tmp_path,
):
    first = Campaign(FileStore(tmp_path, fsync=False), "screen")
    await first.open(ttl=0.3)
    second = Campaign(FileStore(tmp_path, fsync=False), "screen")
    await second.open(take_over=True)  # no lease of its own: only its claim
    assert await second.lease() is not None  # the first's, still live
    await until(lambda: first.stale, seconds=2)


async def test_a_release_ends_no_lease_but_its_own(tmp_path):
    first = Campaign(FileStore(tmp_path, fsync=False), "screen")
    await first.open(ttl=60.0)
    second = Campaign(FileStore(tmp_path, fsync=False), "screen")
    await second.open(take_over=True, ttl=60.0)
    assert not first.stale  # it renews in 20 s: it does not know yet
    await first.release()
    assert (await second.lease())["epoch"] == 2
    await second.release()
    assert await second.lease() is None


async def test_a_stale_process_releases_without_writing():
    store = MemoryStore()
    first = Campaign(store, "screen")
    await first.open(ttl=60.0)
    second = Campaign(store, "screen")
    await second.open(take_over=True)  # its claim; the first's lease stays
    with pytest.raises(StaleEpoch):
        await first._call("put", first.agent_key("a"), {"status": "queued"})
    assert first.stale
    await first.release()  # the store would refuse its delete
    assert (await second.lease())["epoch"] == 1  # lapses in its time


async def test_hold_refuses_a_newer_lease_and_makes_the_process_stale(tmp_path):
    first = Campaign(FileStore(tmp_path, fsync=False), "screen")
    await first.open()  # as a host with no holder
    second = Campaign(FileStore(tmp_path, fsync=False), "screen")
    await second.open(take_over=True, ttl=60.0)
    with pytest.raises(CampaignHeld, match="held by epoch 2"):
        await first.hold(60.0)
    assert first.stale and first.ttl is None
    await second.release()
    third = Campaign(FileStore(tmp_path, fsync=False), "screen")
    await third.open()
    await Campaign(FileStore(tmp_path, fsync=False), "screen").open()  # no lease
    with pytest.raises(CampaignHeld, match="an epoch newer than 3 is claimed"):
        await third.hold(60.0)
    assert third.stale and third.ttl is None


async def test_a_lease_renewed_late_is_not_left_after_a_release(tmp_path):
    class Slow(FileStore):
        slow = False

        def put(self, key, value):
            if self.slow and key.endswith("/lease"):
                time.sleep(0.3)
            super().put(key, value)

    store = Slow(tmp_path, fsync=False)
    first = Campaign(store, "screen")
    await first.open(ttl=0.6)
    store.slow = True
    await asyncio.sleep(0.3)  # a renewal on its way
    await first.release()
    await asyncio.sleep(0.4)
    assert await first.lease() is None
    assert await Campaign(FileStore(tmp_path, fsync=False), "screen").open() == 2


async def test_a_process_that_cannot_renew_its_lease_for_its_ttl_is_stale(tmp_path):
    class Failing(FileStore):
        fail = False

        def put(self, key, value):
            if self.fail and key.endswith("/lease"):
                raise OSError(errno.EIO, "the disk failed")
            super().put(key, value)

    store = Failing(tmp_path, fsync=False)
    first = Campaign(store, "screen")
    await first.open(ttl=0.3)
    store.fail = True
    await until(lambda: first.stale, seconds=2)


async def test_a_stale_log_entry_is_not_tried_again(caplog):
    store = MemoryStore()
    first = Campaign(store, "screen")
    await first.open()
    await first._keep_log()
    await Campaign(store, "screen").open(take_over=True)
    start = time.monotonic()
    with caplog.at_level(logging.WARNING, logger="flowgentic.campaign"):
        await first.note("late")
        assert time.monotonic() - start < 0.1
        await first._flush_log()
    assert first.stale
    assert "lost log entry" not in caplog.text
    assert await first.log(0) == []


async def test_a_store_that_fences_refuses_a_stale_process_at_once():
    store = MemoryStore()
    first = Campaign(store, "screen")
    await first.open()
    await first.add([])  # a write of epoch 1
    second = Campaign(store, "screen")
    await second.open(take_over=True)
    with pytest.raises(StaleEpoch, match="epoch 2 holds it"):
        await first._call("put", first.agent_key("a"), {"status": "queued"})
    assert first.stale
    with pytest.raises(StaleEpoch):
        first.store.put("state", 1)
    assert store.get("campaign/screen/state/state", None) is None
    # The store refuses, as it refuses a put, whatever the process knows.
    view = store.fenced("campaign/screen/", 1)
    store.put("campaign/screen/y", 1)
    with pytest.raises(StaleEpoch):
        view.delete("campaign/screen/y")
    assert store.contains("campaign/screen/y")
    with pytest.raises(StaleEpoch):
        view.create("campaign/screen/x", 1)
    assert not store.contains("campaign/screen/x")
    await second._call("put", second.agent_key("a"), {"status": "queued"})
    # A command is input, not its epoch's state: a stale process sends it.
    key = await first.send("wake", actor="h")
    assert [c.key for c in await second.commands()] == [key]


async def test_a_holder_taken_over_stops_and_leaves_its_agents():
    store = MemoryStore()
    gate = asyncio.Event()

    class Waits(ScriptedTransport):
        async def complete(self, messages, tools=None, **kwargs):
            await gate.wait()
            return await super().complete(messages, tools, **kwargs)

    first = holder_for(store, Waits(answers), ttl=0.3)
    await first.start()
    await first.campaign.send("add", actor="h", agents=[{"id": "a", "input": "go"}])
    await first.poll()
    await until(lambda: first.host.holds("a"))
    second = holder_for(store)
    await second.start(take_over=True)
    await until(lambda: not first.running, seconds=5)
    assert not first.host.running
    assert first.campaign.stale and await second.poll() == 0
    gate.set()
    await second.resume_agents()
    await second.idle()
    assert (await second.campaign.record("a")).status == "done"
    await second.stop()


@pytest.mark.parametrize("kind", ["memory", "file"])
async def test_of_two_holders_started_at_once_one_runs(tmp_path, kind):
    for round in range(4):  # interleavings differ
        if kind == "memory":
            shared = MemoryStore()
            stores = [shared, shared]
        else:
            stores = [FileStore(tmp_path / str(round), fsync=False) for _ in range(2)]
        holders = [holder_for(store, ttl=0.3) for store in stores]
        results = await asyncio.gather(
            *(h.start() for h in holders), return_exceptions=True
        )
        assert all(r is None or isinstance(r, CampaignHeld) for r in results), results
        # The older finds out at its next write or renewal, if not as it opened.
        await until(lambda: sum(h.running for h in holders) == 1, seconds=2)
        (winner,) = [h for h in holders if h.running]
        assert not winner.campaign.stale
        for h in holders:
            assert not h.host.running or h is winner
        await winner.campaign.send("add", actor="h", agents=[{"id": "a", "input": "go"}])
        await winner.poll()
        await winner.idle()
        assert (await winner.campaign.record("a")).model_calls == 1
        await winner.stop()


async def test_a_holder_taken_over_as_it_starts_raises_and_leaves_nothing_running(
    caplog,
):
    store = MemoryStore()
    await Campaign(store, "screen").send("wake", actor="h")  # its first poll writes
    first = holder_for(store)
    first.every = 0.05  # a look leaked would poll, and warn, at once
    poll = first.poll

    async def taken_over_meanwhile():
        await Campaign(store, "screen").open(take_over=True)
        return await poll()

    first.poll = taken_over_meanwhile
    with pytest.raises(CampaignHeld, match="took it over as this holder started"):
        await first.start()
    assert not first.running and not first.host.running
    with caplog.at_level(logging.WARNING, logger="flowgentic.campaign"):
        await asyncio.sleep(0.2)
    assert "could not read its commands" not in caplog.text


async def test_a_holder_whose_write_is_refused_as_it_starts_raises_campaign_held():
    store = MemoryStore()
    holder = holder_for(store)
    campaign = holder.campaign

    async def taken_over_then_writes():  # as its recovery of a command would
        await Campaign(store, "screen").open(take_over=True)
        await campaign._call("put", campaign.agent_key("a"), {"status": "queued"})

    holder._recover = taken_over_then_writes
    with pytest.raises(CampaignHeld, match="took it over as this holder started"):
        await holder.start()
    assert not holder.running and not holder.host.running


async def test_a_holder_whose_start_fails_ends_its_lease():
    store = MemoryStore()
    first = holder_for(store)

    async def fails():
        raise RuntimeError("no host today")

    first.host.start = fails
    with pytest.raises(RuntimeError, match="no host today"):
        await first.start()
    assert await first.campaign.lease() is None
    second = holder_for(store)
    await second.start()
    await second.stop()


async def test_a_holder_whose_host_stop_fails_ends_its_lease():
    store = MemoryStore()
    first = holder_for(store, ttl=0.3)
    await first.start()
    stop = first.host.stop

    async def fails(**kwargs):
        await stop(**kwargs)
        raise RuntimeError("the host failed to stop")

    first.host.stop = fails
    with pytest.raises(RuntimeError, match="failed to stop"):
        await first.stop()
    assert await first.campaign.lease() is None
    await asyncio.sleep(0.4)  # longer than its ttl: no renewal came back
    assert await first.campaign.lease() is None


async def test_a_holder_of_a_campaign_already_open_keeps_a_lease():
    store = MemoryStore()
    holder = holder_for(store)
    await holder.campaign.open()  # as a host with no holder did
    async with holder:
        assert (await holder.campaign.lease())["epoch"] == holder.campaign.epoch
        with pytest.raises(CampaignHeld):
            await Campaign(store, "screen").open()
    assert await holder.campaign.lease() is None


async def test_a_holder_on_a_filestore_taken_over_stops_at_its_next_renewal(tmp_path):
    first = holder_for(FileStore(tmp_path, fsync=False), ttl=0.3)
    await first.start()
    second = Campaign(FileStore(tmp_path, fsync=False), "screen")
    await second.open(take_over=True, ttl=60.0)
    await until(lambda: not first.running, seconds=2)
    assert first.campaign.stale and not first.host.running
    assert (await second.lease())["epoch"] == 2
    await second.release()


async def test_leaving_the_async_with_waits_for_a_stop_on_its_way():
    class SlowDelete(MemoryStore):
        def delete(self, key, fence=None):
            if key.endswith("/lease"):
                time.sleep(0.3)
            super().delete(key, fence)

    holder = holder_for(SlowDelete())
    async with holder:
        stopping = asyncio.ensure_future(holder.stop())
        await until(lambda: not holder.running)  # its lease is ending
    assert await holder.campaign.lease() is None
    await stopping


# --- the store service -----------------------------------------------------------------


async def test_the_service_store_serves_a_filestore(service, tmp_path):
    address, token = service
    store = ServiceStore(address, token=token)
    await asyncio.to_thread(store.put, "a/b", {"x": [1, 2]})
    assert await asyncio.to_thread(store.get, "a/b") == {"x": [1, 2]}
    assert await asyncio.to_thread(store.get, "a/c", None) is None
    with pytest.raises(KeyError):
        await asyncio.to_thread(store.get, "a/c")
    assert await asyncio.to_thread(store.create, "a/c", 1)
    assert not await asyncio.to_thread(store.create, "a/c", 2)
    assert await asyncio.to_thread(store.keys, "a/") == ["a/b", "a/c"]
    assert await asyncio.to_thread(store.contains, "a/b")
    await asyncio.to_thread(store.delete, "a/b")
    assert not await asyncio.to_thread(store.contains, "a/b")
    # The same files a FileStore writes.
    assert FileStore(tmp_path / "served").get("a/c") == 1
    with pytest.raises(PermissionError):
        await asyncio.to_thread(ServiceStore(address, token="wrong").get, "a/c")


async def test_the_service_refuses_a_stale_process_at_once(service):
    address, token = service
    first = Campaign(ServiceStore(address, token=token), "screen")
    await first.open()
    second = Campaign(ServiceStore(address, token=token), "screen")
    await second.open(take_over=True)
    with pytest.raises(StaleEpoch, match="epoch 2 holds it"):
        await first._call("put", first.agent_key("a"), {"status": "queued"})
    # A process that never opened the campaign, as one that sends commands,
    # is not fenced.
    sender = Campaign(ServiceStore(address, token=token), "screen")
    key = await sender.send("wake", actor="h")
    assert [c.key for c in await second.commands()] == [key]


async def test_a_holder_on_the_service_store_applies_commands(service):
    address, token = service
    holder = holder_for(ServiceStore(address, token=token))
    async with holder:
        sender = Campaign(ServiceStore(address, token=token), "screen")
        await sender.send("add", actor="h", agents=[{"id": "a", "input": "fold"}])
        await holder.poll()
        await holder.idle()
        record = await holder.campaign.record("a")
        assert record.status == "done"
        assert record.output.messages[-1]["content"] == "fold"
    assert [e.kind for e in await sender.log(0, 100)][-1] == "campaign_left"


async def test_the_service_stops_with_clients_connected(tmp_path):
    server = StoreService(FileStore(tmp_path, fsync=False), "127.0.0.1:0", "s3cret")
    await server.start()
    task = asyncio.ensure_future(server.serve_forever())
    stores = [ServiceStore(server.address, token="s3cret") for _ in range(3)]
    for store in stores:  # each keeps its connection open
        await asyncio.to_thread(store.put, "k", 1)
    host, port = server.address.rsplit(":", 1)

    def connected():  # a client with its token sent, as a job's
        sock = socket.create_connection((host, int(port)), timeout=2)
        body = json.dumps({"token": "s3cret"}).encode()
        sock.sendall(struct.pack(">I", len(body)) + body)
        (size,) = struct.unpack(">I", sock.recv(4))
        assert json.loads(sock.recv(size)) == {"ok": True}
        return sock

    raw = await asyncio.to_thread(connected)
    start = time.monotonic()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 5)
    assert time.monotonic() - start < 2
    assert await asyncio.to_thread(raw.recv, 1) == b""  # closed by the service
    raw.close()
    for store in stores:
        store.close()


async def test_the_service_fences_epochs_claimed_before_it_started(tmp_path):
    first = Campaign(FileStore(tmp_path, fsync=False), "screen")
    await first.open()
    second = Campaign(FileStore(tmp_path, fsync=False), "screen")
    await second.open(take_over=True)
    server = StoreService(FileStore(tmp_path, fsync=False), "127.0.0.1:0", "s3cret")
    await server.start()
    try:
        store = ServiceStore(server.address, token="s3cret")
        with pytest.raises(StaleEpoch, match="epoch 2 holds it"):
            await asyncio.to_thread(
                store.fenced("campaign/screen/", 1).put, "campaign/screen/x", 1
            )
        await asyncio.to_thread(
            store.fenced("campaign/screen/", 2).put, "campaign/screen/x", 2
        )
        store.close()
    finally:
        await server.stop()


async def test_a_service_call_whose_connection_broke_is_made_again(service):
    address, token = service
    store = ServiceStore(address, token=token)

    def broken_then_called():
        store.put("k", 1)
        store._local.sock[1].shutdown(socket.SHUT_RDWR)  # as a service restarted
        return store.get("k")

    assert await asyncio.to_thread(broken_then_called) == 1
    store.close()


async def test_a_value_too_large_for_a_frame_is_a_value_error(service, monkeypatch):
    address, token = service
    store = ServiceStore(address, token=token)
    monkeypatch.setattr(service_module, "_MAX_FRAME", 1_000)
    with pytest.raises(ValueError, match="a frame of"):
        await asyncio.to_thread(store.put, "k", "x" * 2_000)
    monkeypatch.setattr(service_module, "_MAX_FRAME", 1 << 30)
    await asyncio.to_thread(store.put, "k", "small")
    store.close()


@pytest.mark.parametrize("layer", ["both", "the umask alone", "the chmod alone"])
async def test_the_service_on_a_socket_file_is_its_users_alone(
    tmp_path, monkeypatch, layer
):
    if layer == "the umask alone":
        monkeypatch.setattr(os, "chmod", lambda path, mode: None)
    elif layer == "the chmod alone":
        monkeypatch.setattr(os, "umask", lambda mask: 0o022)  # left as most have it
    folder = tempfile.mkdtemp(prefix="fg")  # a short path: sockets allow ~100 bytes
    path = os.path.join(folder, "store.sock")
    try:
        server = StoreService(FileStore(tmp_path, fsync=False), path, "s3cret")
        await server.start()
        assert os.stat(path).st_mode & 0o777 == 0o600
        store = ServiceStore(path, token="s3cret")
        await asyncio.to_thread(store.put, "k", 1)
        assert FileStore(tmp_path).get("k") == 1
        store.close()
        await server.stop()
        assert not os.path.exists(path)
        with open(path, "w") as f:  # no socket: never removed
            f.write("mine")
        with pytest.raises(FileExistsError):
            await StoreService(FileStore(tmp_path), path, "s3cret").start()
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)
        os.rmdir(folder)


async def test_the_service_drops_a_client_that_sends_no_token_in_time(
    service, monkeypatch
):
    address, _ = service
    host, port = address.rsplit(":", 1)

    def drops(hello):
        with socket.create_connection((host, int(port)), timeout=5) as sock:
            if hello is not None:
                sock.sendall(hello)
            return sock.recv(1)

    # A hello larger than a token is never read.
    assert await asyncio.to_thread(drops, struct.pack(">I", 1 << 20)) == b""
    monkeypatch.setattr(service_module, "_HELLO_WAIT", 0.2)
    start = time.monotonic()
    assert await asyncio.to_thread(drops, None) == b""  # no hello
    assert time.monotonic() - start < 3


async def test_the_token_is_in_no_log_error_or_repr(tmp_path, caplog, capsys, monkeypatch):
    """The token keeps the service's machine's other users out: no log,
    error or repr holds it, and the command line takes only its file. A
    service refuses an address other machines reach, unless allowed to, and
    then logs that nothing is encrypted."""
    caplog.set_level(logging.DEBUG)
    token, wrong = "t0ken-of-the-service", "t0ken-of-no-one"
    for address in ("0.0.0.0:0", "example.org:0"):  # noqa: S104
        with pytest.raises(ValueError, match="allow_network") as far:
            await StoreService(FileStore(tmp_path, fsync=False), address, token).start()
        assert token not in str(far.value)
    # Allowed, on an address taken for another machine's: it binds loopback.
    monkeypatch.setattr(service_module, "_loopback", lambda host: False)
    server = StoreService(FileStore(tmp_path, fsync=False), "127.0.0.1:0", token, allow_network=True)
    await server.start()
    monkeypatch.undo()
    task = asyncio.ensure_future(server.serve_forever())
    try:
        assert "nothing is encrypted" in caplog.text
        address = f"127.0.0.1:{server.address.rsplit(':', 1)[1]}"
        store = ServiceStore(address, token=token)
        await asyncio.to_thread(store.put, "k", 1)
        with pytest.raises(PermissionError) as refused:
            await asyncio.to_thread(ServiceStore(address, token=wrong).get, "k")
        host, port = address.rsplit(":", 1)

        def garbled(body):  # a hello the service cannot read, its token in it
            with socket.create_connection((host, int(port)), timeout=5) as sock:
                sock.sendall(struct.pack(">I", len(body)) + body)
                return sock.recv(1)

        hello = json.dumps({"token": token}).encode()
        assert await asyncio.to_thread(garbled, hello[:-2]) == b""  # cut short
        assert await asyncio.to_thread(garbled, b"\xff" + hello) == b""  # not UTF-8
        await until(lambda: caplog.text.count("a client's connection ended") == 2)
        said = " ".join([caplog.text, str(refused.value), repr(refused.value), repr(store), repr(server)])
        assert token not in said and wrong not in said
        store.close()
    finally:
        task.cancel()
        await server.stop()
    # No --token: a prefix of --token-file is no option, and the error names
    # the option, not its value. (Parsed, the address would fail at once,
    # rather than serve.)
    monkeypatch.chdir(tmp_path)
    capsys.readouterr()
    typed_as = [("--token", ["--token", token]), ("--token", [f"--token={token}"]), ("-t", [f"-t{token}"]), (None, [token])]
    for option, typed in typed_as:
        with pytest.raises(SystemExit):
            service_module.main(["--root", str(tmp_path), "--listen", "no address", *typed])
        said = capsys.readouterr()
        assert token not in said.out + said.err
        why = "unexpected arguments" if option is None else f"unrecognized options: {option}\n"
        assert why in said.err


async def test_a_token_file_others_can_read_is_warned_of(tmp_path, caplog):
    path = tmp_path / "token"
    path.write_text("s3cret\n")
    path.chmod(0o644)
    store = ServiceStore("127.0.0.1:1", token_file=path)
    assert "can be read by others than its owner" in caplog.text and "s3cret" not in caplog.text
    store.close()
    caplog.clear()
    path.chmod(0o600)
    ServiceStore("127.0.0.1:1", token_file=path).close()
    assert "can be read by others" not in caplog.text


def test_the_service_runs_from_the_command_line(tmp_path):
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "flowgentic.store.service",
            "--root",
            str(tmp_path),
            "--listen",
            "127.0.0.1:0",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        line = process.stdout.readline()
        assert line.startswith(f"serving {tmp_path} on 127.0.0.1:")
        address = line.rsplit(" ", 1)[1].strip()
        token_file = tmp_path / ".token"
        assert token_file.stat().st_mode & 0o777 == 0o600
        store = ServiceStore(address, token_file=token_file)
        store.put("k", "v")
        assert store.get("k") == "v"
        assert FileStore(tmp_path).keys("") == ["k"]  # the token is no key
    finally:
        process.terminate()
        process.wait(10)
