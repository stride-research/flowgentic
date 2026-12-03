"""Holding a campaign: one process at a time. Each epoch is claimed once; a
holder keeps a lease, and another process opens the campaign only once it
lapses, or by taking it over; a process taken over is stale, and its writes
are refused, by a store that fences them at once, or by itself on a
FileStore. The service store serves a FileStore to many jobs, and fences."""

import asyncio
import subprocess
import sys
import threading
import time

import pytest
from _basics import FAST, ScriptedTransport, reply

from flowgentic.campaign import Campaign, CampaignHeld, Holder
from flowgentic.host import AgentHost
from flowgentic.loop import LoopRunner
from flowgentic.store import FileStore, MemoryStore, StaleEpoch, epoch_key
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


@pytest.mark.parametrize("kind", ["memory", "file"])
def test_of_the_threads_that_create_a_key_one_does(tmp_path, kind):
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
    assert store.keys("") == ["claim"]  # no file of a create left behind


# --- epochs and leases -----------------------------------------------------------------


async def test_processes_that_open_a_campaign_at_once_claim_one_epoch_each(tmp_path):
    campaigns = [Campaign(FileStore(tmp_path, fsync=False), "screen") for _ in range(5)]
    epochs = await asyncio.gather(*(c.open() for c in campaigns))
    assert sorted(epochs) == [1, 2, 3, 4, 5]
    assert FileStore(tmp_path).keys("campaign/screen/epochs/") == [
        epoch_key("campaign/screen/", n) for n in range(1, 6)
    ]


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
    await second._call("put", second.agent_key("a"), {"status": "queued"})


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
