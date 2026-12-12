"""The watcher: it submits a campaign's resume job when its agents need one,
never while a process holds the campaign or a job of it is queued, and
stops submitting jobs that never open it."""

import asyncio
import logging
import os
import stat
import subprocess
import sys

from pathlib import Path

import pytest
from _basics import FAST, ScriptedTransport, reply, until

from flowgentic.campaign import Campaign, Holder
from flowgentic.campaign import watch as watch_module
from flowgentic.campaign.watch import Slurm, Watcher, job_name, main
from flowgentic.host import Agent, AgentHost
from flowgentic.loop import LoopRunner
from flowgentic.store import FileStore, MemoryStore

# --- helpers ---------------------------------------------------------------------------


def answers(messages):
    return reply(" / ".join(m["content"] for m in messages if m["role"] == "user"))


class Queue:
    """A scheduler in the test: what is queued, what was submitted, and a
    job to run when one is submitted, or none."""

    def __init__(self, job=None):
        self.names = []
        self.submitted = []
        self.job = job

    async def queued(self, prefix):
        return [n for n in self.names if n.startswith(prefix)]

    async def submit(self, name, env):
        self.submitted.append((name, dict(env)))
        if self.job is not None:
            await self.job(env)
        return str(100 + len(self.submitted))


def resume_job(store):
    """The author's resume job, run where the scheduler would run it."""

    async def job(env):
        campaign = Campaign(store, env["FLOWGENTIC_CAMPAIGN"])
        runner = LoopRunner(ScriptedTransport(answers), [], store=campaign.store)
        host = AgentHost(runner, campaign=campaign, stagger=FAST, collector=None)
        async with Holder(campaign, host) as holder:
            assert campaign.epoch == int(env["FLOWGENTIC_EPOCH"])
            await holder.resume_agents()
            await holder.idle()

    return job


async def kinds(store, name="screen"):
    return [(e.kind, e.actor) for e in await Campaign(store, name).log(0, 1000)]


# --- when it submits ------------------------------------------------------------------


async def test_a_campaign_with_nothing_to_run_is_idle():
    store, queue = MemoryStore(), Queue()
    assert await Watcher(store, "screen", queue).look() == "idle"
    campaign = Campaign(store, "screen")
    await campaign.add([Agent("a", "go")])
    await campaign._update("a", lambda old: {**old, "status": "done"}, "ended")
    assert await Watcher(store, "screen", queue).look() == "idle"
    assert queue.submitted == []


async def test_it_submits_a_job_for_agents_that_have_not_ended():
    store, queue = MemoryStore(), Queue()
    await Campaign(store, "screen").add([Agent("a", "go")])
    assert await Watcher(store, "screen", queue).look() == "submitted"
    assert queue.submitted == [
        (
            job_name("screen", 2),
            {"FLOWGENTIC_CAMPAIGN": "screen", "FLOWGENTIC_EPOCH": "2"},
        )
    ]
    [entry] = [
        e for e in await Campaign(store, "screen").log(0, 100) if e.kind == "resume_job"
    ]
    assert entry.actor == "watcher" and entry.epoch == 1
    assert entry.detail == {
        "job": "flowgentic-screen-e2",
        "epoch": 2,
        "agents": ["a"],
        "count": 1,
    }
    assert await Campaign(store, "screen").lease() is None  # released


async def test_it_applies_the_commands_waiting_before_it_submits():
    store, queue = MemoryStore(), Queue()
    await Campaign(store, "screen").send(
        "add", actor="h", agents=[{"id": "a", "input": "go"}]
    )
    assert await Watcher(store, "screen", queue).look() == "submitted"
    assert (await Campaign(store, "screen").record("a")).status == "queued"
    assert ("agents_added", "h") in await kinds(store)


async def test_it_does_nothing_while_a_process_holds_the_campaign_or_its_job_is_queued():
    store = MemoryStore()
    await Campaign(store, "screen").add([Agent("a", "go")])
    holder = Holder(Campaign(store, "screen"))
    await holder.start()
    queue = Queue()
    assert await Watcher(store, "screen", queue).look() == "held"
    await holder.stop()
    queue.names = ["flowgentic-other-e1", job_name("screen", 9)]
    assert await Watcher(store, "screen", queue).look() == "queued"
    assert queue.submitted == []


async def test_a_job_it_submits_runs_the_agents_and_the_campaign_goes_idle(tmp_path):
    store = FileStore(tmp_path, fsync=False)
    await Campaign(store, "screen").add(
        [Agent("a", "fold"), Agent("b", "dock")]
    )
    queue = Queue(resume_job(store))
    watcher = Watcher(store, "screen", queue)
    assert await watcher.look() == "submitted"
    records = {r.id: r for r in await Campaign(store, "screen").agents()}
    assert {r.status for r in records.values()} == {"done"}
    assert await watcher.look() == "idle"
    assert len(queue.submitted) == 1
    meta = await Campaign(store, "screen").meta()
    assert meta["epoch"] == 2


async def test_a_message_to_an_agent_that_ended_reopens_it_and_its_job_reads_it(tmp_path):
    store = FileStore(tmp_path, fsync=False)
    await Campaign(store, "screen").add([Agent("a", "fold")])
    queue = Queue(resume_job(store))
    watcher = Watcher(store, "screen", queue)
    assert await watcher.look() == "submitted"
    assert await watcher.look() == "idle"
    await Campaign(store, "screen").send("message", actor="h", agent="a", text="then dock")
    assert await watcher.look() == "submitted"
    record = await Campaign(store, "screen").record("a")
    assert record.status == "done"
    assert record.output.messages[-1]["content"] == "fold / then dock"
    assert [n for n, _ in queue.submitted] == [job_name("screen", 2), job_name("screen", 4)]
    assert await watcher.look() == "idle"


async def test_a_job_of_a_campaign_whose_name_starts_alike_is_not_its_own():
    store = MemoryStore()
    await Campaign(store, "a").add([Agent("x", "go")])
    queue = Queue()
    queue.names = [job_name("a-e1", 5)]  # flowgentic-a-e1-e5: campaign a-e1's
    assert await Watcher(store, "a", queue).look() == "submitted"


async def test_while_held_it_reads_no_queue():
    store = MemoryStore()
    await Campaign(store, "screen").add([Agent("a", "go")])
    holder = Holder(Campaign(store, "screen"))
    await holder.start()
    calls = []

    class Counting(Queue):
        async def queued(self, prefix):
            calls.append(prefix)
            return await super().queued(prefix)

    assert await Watcher(store, "screen", Counting()).look() == "held"
    assert calls == []
    await holder.stop()


async def test_a_process_that_opens_the_campaign_as_it_looks_holds_it():
    store = MemoryStore()
    await Campaign(store, "screen").add([Agent("a", "go")])
    holder = Holder(Campaign(store, "screen"))

    class OpenedMeanwhile(Queue):
        async def queued(self, prefix):
            await holder.start()  # after the watcher read no lease
            return []

    queue = OpenedMeanwhile()
    assert await Watcher(store, "screen", queue).look() == "held"
    assert queue.submitted == []
    await holder.stop()


async def test_a_resume_job_entry_names_the_first_hundred_agents():
    store, queue = MemoryStore(), Queue()
    await Campaign(store, "screen").add([Agent(f"a{n:03}", "go") for n in range(101)])
    assert await Watcher(store, "screen", queue).look() == "submitted"
    [entry] = [
        e for e in await Campaign(store, "screen").log(0, 100) if e.kind == "resume_job"
    ]
    assert entry.detail["count"] == 101
    assert entry.detail["agents"] == [f"a{n:03}" for n in range(100)]


async def test_an_unreadable_queue_is_unknown():
    store = MemoryStore()
    await Campaign(store, "screen").add([Agent("a", "go")])

    class Down(Queue):
        async def queued(self, prefix):
            raise RuntimeError("squeue failed (1): down")

    queue = Down()
    assert await Watcher(store, "screen", queue).look() == "unknown"
    assert queue.submitted == []


async def test_a_job_whose_submission_failed_is_lost_at_the_next_look():
    store = MemoryStore()
    await Campaign(store, "screen").add([Agent("a", "go")])

    class Refuses(Queue):
        async def submit(self, name, env):
            if not self.submitted:
                self.submitted.append((name, dict(env)))
                raise RuntimeError("sbatch failed (1): no partition")
            return await super().submit(name, env)

    queue = Refuses()
    watcher = Watcher(store, "screen", queue)
    with pytest.raises(RuntimeError, match="no partition"):
        await watcher.look()
    watch = store.get("campaign/screen/watch")
    assert watch["submitted"] is None and "submitting" not in watch
    assert await watcher.look() == "submitted"  # not "queued": none comes
    assert store.get("campaign/screen/watch")["failures"] == 1


async def test_a_look_that_fails_does_not_end_the_watcher():
    store = MemoryStore()
    watcher = Watcher(store, "screen", Queue(), every=0.01)
    looks = []

    async def look():
        looks.append(1)
        if len(looks) == 1:
            raise RuntimeError("the store is down")
        return "idle"

    watcher.look = look
    task = asyncio.ensure_future(watcher.run())
    while len(looks) < 3:
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_an_idle_campaign_is_not_read_again_until_it_changes():
    class Counting(MemoryStore):
        reads = 0

        def get_pickled(self, key):
            if "/agents/" in key:
                self.reads += 1
            return super().get_pickled(key)

    store, queue = Counting(), Queue()
    campaign = Campaign(store, "screen")
    await campaign.add([Agent(f"a{n}", "go") for n in range(50)])
    for n in range(50):
        await campaign._update(f"a{n}", lambda old: {**old, "status": "done"}, "ended")
    watcher = Watcher(store, "screen", queue)
    store.reads = 0
    assert await watcher.look() == "idle"
    assert store.reads == 50
    assert await watcher.look() == "idle"
    assert store.reads == 50  # unchanged: no record read
    await campaign.add([Agent("b", "go")])  # a new key
    assert await watcher.look() == "submitted"


# --- two watchers, and a take-over ---------------------------------------------------------


async def test_a_second_watcher_finds_the_job_the_first_submits():
    store = MemoryStore()
    await Campaign(store, "screen").add([Agent("a", "go")])
    submitting = asyncio.Event()
    done = asyncio.Event()

    class Slow(Queue):  # an sbatch that takes its time
        async def submit(self, name, env):
            submitting.set()
            await done.wait()
            return await super().submit(name, env)

    class Counting(Queue):
        async def queued(self, prefix):
            calls.append(prefix)
            return await super().queued(prefix)

    calls = []
    first, second = Slow(), Counting()
    looking = asyncio.ensure_future(Watcher(store, "screen", first).look())
    await submitting.wait()
    epoch = (await Campaign(store, "screen").meta())["epoch"]
    assert await Watcher(store, "screen", second).look() == "queued"
    # The mark is enough: no squeue, and no epoch claimed.
    assert calls == []
    assert (await Campaign(store, "screen").meta())["epoch"] == epoch
    done.set()
    assert await looking == "submitted"
    assert len(first.submitted) == 1 and second.submitted == []


async def test_a_watcher_that_read_its_record_before_another_submitted_finds_the_job():
    store = MemoryStore()
    await Campaign(store, "screen").add([Agent("a", "go")])
    other = Queue()
    looked = []

    class Meanwhile(Queue):
        async def queued(self, prefix):
            # The other watcher's whole look, as this one's squeue runs.
            looked.append(await Watcher(store, "screen", other).look())
            return []

    queue = Meanwhile()
    assert await Watcher(store, "screen", queue).look() == "queued"
    assert looked == ["submitted"]
    assert len(other.submitted) == 1 and queue.submitted == []
    assert [k for k, _ in await kinds(store)].count("resume_job") == 1


async def test_two_watchers_at_once_submit_one_job():
    for _ in range(5):
        store = MemoryStore()
        await Campaign(store, "screen").add([Agent("a", "go")])
        queues = [Queue(), Queue()]
        found = await asyncio.gather(
            *(Watcher(store, "screen", q).look() for q in queues)
        )
        assert sorted(found) in (["held", "submitted"], ["queued", "submitted"])
        assert sum(len(q.submitted) for q in queues) == 1


@pytest.mark.parametrize("kind", ["memory", "file"])
async def test_a_campaign_taken_over_as_the_watcher_holds_it_gets_no_job(
    tmp_path, kind, monkeypatch
):
    store = MemoryStore() if kind == "memory" else FileStore(tmp_path, fsync=False)
    await Campaign(store, "screen").add([Agent("a", "go")])

    class TakenOver(watch_module.Holder):
        async def stop(self, **kwargs):
            report = await super().stop(**kwargs)
            await Campaign(store, "screen").open(take_over=True)
            return report

    monkeypatch.setattr(watch_module, "Holder", TakenOver)
    queue = Queue()
    assert await Watcher(store, "screen", queue).look() == "held"
    assert queue.submitted == []


def test_the_watcher_refuses_a_name_that_would_split_its_job():
    for name in ("a,b", "a|b", "a\nb"):
        with pytest.raises(ValueError, match="comma"):
            Watcher(MemoryStore(), name, Queue())


# --- deciding for the next host --------------------------------------------------------


async def test_between_jobs_a_message_the_last_runner_would_not_read_is_refused():
    store = MemoryStore()
    campaign = Campaign(store, "screen")
    runner = LoopRunner(ScriptedTransport(answers), [], store=campaign.store)
    del runner.inbox  # as a runner with no inbox, such as GraphRunner's
    host = AgentHost(runner, campaign=campaign, stagger=FAST, collector=None)
    async with Holder(campaign, host, every=3600.0) as holder:
        await campaign.send("add", actor="h", agents=[{"id": "a", "input": "go"}])
        await holder.poll()
        await holder.idle()
    sender = Campaign(store, "screen")
    key = await sender.send("message", actor="h", agent="a", text="then dock")
    hostless = Holder(Campaign(store, "screen"), None, every=3600.0)
    async with hostless:
        pass  # applies the commands waiting
    [entry] = [e for e in await sender.log(0, 100) if e.detail.get("command") == key]
    assert entry.kind == "refused"
    assert "last host read no messages" in entry.detail["reason"]
    assert await sender.messages() == []


async def test_between_jobs_a_message_the_last_runner_reads_waits_for_it():
    store = MemoryStore()
    campaign = Campaign(store, "screen")
    runner = LoopRunner(ScriptedTransport(answers), [], store=campaign.store)
    host = AgentHost(runner, campaign=campaign, stagger=FAST, collector=None)
    async with Holder(campaign, host, every=3600.0):
        await campaign.add([Agent("a", "go")])
    sender = Campaign(store, "screen")
    key = await sender.send("message", actor="h", agent="a", text="then dock")
    async with Holder(Campaign(store, "screen"), None, every=3600.0):
        pass
    [entry] = [e for e in await sender.log(0, 100) if e.detail.get("command") == key]
    assert entry.kind == "message"
    assert [m[2]["text"] for m in await sender.messages()] == ["then dock"]


async def test_between_jobs_the_live_agents_cap_changes_within_the_last_hosts():
    store = MemoryStore()
    campaign = Campaign(store, "screen")
    runner = LoopRunner(ScriptedTransport(answers), [], store=campaign.store)
    host = AgentHost(
        runner, campaign=campaign, stagger=FAST, collector=None, max_live_agents=8
    )
    async with Holder(campaign, host, every=3600.0):
        pass
    sender = Campaign(store, "screen")
    fits = await sender.send("limits", actor="h", max_live_agents=2)
    over = await sender.send("limits", actor="h", max_live_agents=9)
    async with Holder(Campaign(store, "screen"), None, every=3600.0):
        pass
    outcomes = {
        e.detail.get("command"): e for e in await sender.log(0, 100) if e.detail.get("command")
    }
    assert outcomes[fits].kind == "limits_changed"
    assert outcomes[fits].detail["values"] == {"max_live_agents": 2}
    assert outcomes[over].kind == "refused"
    assert "between 1 and 8" in outcomes[over].detail["reason"]


# --- jobs that never open the campaign --------------------------------------------------


async def test_after_jobs_that_never_open_the_campaign_it_waits_for_a_wake():
    store, queue = MemoryStore(), Queue()
    await Campaign(store, "screen").add([Agent("a", "go")])
    watcher = Watcher(store, "screen", queue, max_failures=2)
    assert await watcher.look() == "submitted"  # e2, never runs
    assert await watcher.look() == "submitted"  # e2 lost; e3
    assert await watcher.look() == "failing"  # e3 lost: two in a row
    assert await watcher.look() == "failing"
    assert [n for n, _ in queue.submitted] == [
        job_name("screen", 2),
        job_name("screen", 3),
    ]
    entries = await Campaign(store, "screen").log(0, 100)
    lost = [e.detail for e in entries if e.kind == "resume_job_lost"]
    assert [d["job"] for d in lost] == [job_name("screen", 2), job_name("screen", 3)]
    [stopped] = [e for e in entries if e.kind == "resume_jobs_stopped"]
    assert stopped.actor == "watcher" and stopped.detail["failures"] == 2
    assert "send a wake" in stopped.detail["reason"]
    await Campaign(store, "screen").send("wake", actor="h")
    assert await watcher.look() == "submitted"
    assert queue.submitted[-1][0] == job_name("screen", 5)  # it held at 3 to log
    lost = [
        e.detail
        for e in await Campaign(store, "screen").log(0, 100)
        if e.kind == "resume_job_lost"
    ]
    assert [(d["job"], d["failures"]) for d in lost] == [
        (job_name("screen", 2), 1),
        (job_name("screen", 3), 2),
    ]
    assert store.get("campaign/screen/watch")["failures"] == 0


async def test_a_look_closes_the_campaign_objects_it_makes(monkeypatch):
    """A watcher looks for as long as its campaign lasts: each campaign object a
    look makes, to read, to hold or to keep the watcher's record, ends its
    threads with the look, not when it is collected."""
    made, threads = [], set()

    class Noted(Campaign):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append(self)

        def close(self):
            if self._executor is not None:
                threads.update(self._executor._threads)
            super().close()

    store, queue = MemoryStore(), Queue()
    await Campaign(store, "screen").add([Agent("a", "go")])
    monkeypatch.setattr(watch_module, "Campaign", Noted)
    watcher = Watcher(store, "screen", queue, max_failures=1)
    assert await watcher.look() == "submitted"  # it read, held, and kept its record
    assert await watcher.look() == "failing"  # it held again, to log that it stops
    assert len(made) >= 5 and all(c._finalizer is None for c in made)  # each closed
    assert threads  # the threads of those that made any
    await until(lambda: not any(t.is_alive() for t in threads), 60.0)


async def test_a_job_that_runs_an_agent_resets_the_failures():
    store = MemoryStore()
    await Campaign(store, "screen").add([Agent("a", "go")])
    queue = Queue()
    watcher = Watcher(store, "screen", queue, max_failures=2)
    assert await watcher.look() == "submitted"  # e2, never runs
    queue.job = resume_job(store)
    assert await watcher.look() == "submitted"  # e3, which runs a
    assert store.get("campaign/screen/watch")["failures"] == 1
    await Campaign(store, "screen").send(
        "add", actor="h", agents=[{"id": "b", "input": "dock"}]
    )
    assert await watcher.look() == "submitted"
    assert store.get("campaign/screen/watch")["failures"] == 0


async def test_a_job_that_opens_the_campaign_but_writes_no_record_is_lost():
    store = MemoryStore()
    await Campaign(store, "screen").add([Agent("a", "go")])

    async def opens_and_dies(env):  # killed before any agent suspends or ends
        job = Campaign(store, env["FLOWGENTIC_CAMPAIGN"])
        await job.open()

    queue = Queue(opens_and_dies)
    watcher = Watcher(store, "screen", queue, max_failures=2)
    assert await watcher.look() == "submitted"
    assert await watcher.look() == "submitted"
    assert await watcher.look() == "failing"
    assert len(queue.submitted) == 2


async def test_a_look_that_fails_as_it_holds_keeps_the_lost_job_counted(monkeypatch):
    store, queue = MemoryStore(), Queue()
    await Campaign(store, "screen").add([Agent("a", "go")])
    watcher = Watcher(store, "screen", queue)
    assert await watcher.look() == "submitted"  # e2, never runs
    await Campaign(store, "screen").send(
        "add", actor="h", agents=[{"id": "b", "input": "dock"}]
    )
    named = watch_module.job_name

    def fails(name, epoch):
        monkeypatch.setattr(watch_module, "job_name", named)
        raise RuntimeError("the store is down")

    monkeypatch.setattr(watch_module, "job_name", fails)
    with pytest.raises(RuntimeError, match="the store is down"):
        await watcher.look()  # e2 lost; the hold, at 2, adds b, then fails
    assert store.get("campaign/screen/watch")["failures"] == 1
    # b's record, written at 2 by the watcher's hold, is not the job's work.
    assert await watcher.look() == "submitted"
    assert store.get("campaign/screen/watch")["failures"] == 1


async def test_a_lost_job_is_logged_once_when_its_look_ends_idle():
    store, queue = MemoryStore(), Queue()
    await Campaign(store, "screen").add([Agent("a", "go")])
    watcher = Watcher(store, "screen", queue)
    assert await watcher.look() == "submitted"  # e2, never runs
    await Campaign(store, "screen").send("cancel", actor="h", agent="a")
    assert await watcher.look() == "idle"  # logs e2 lost, applies the cancel
    await Campaign(store, "screen").send(
        "add", actor="h", agents=[{"id": "b", "input": "dock"}]
    )
    assert await watcher.look() == "submitted"
    lost = [k for k, _ in await kinds(store) if k == "resume_job_lost"]
    assert lost == ["resume_job_lost"]


async def test_by_default_it_stops_after_three_jobs_lost():
    store, queue = MemoryStore(), Queue()
    await Campaign(store, "screen").add([Agent("a", "go")])
    watcher = Watcher(store, "screen", queue)
    assert [await watcher.look() for _ in range(5)] == [
        "submitted",
        "submitted",
        "submitted",
        "failing",
        "failing",
    ]


async def test_while_failing_a_job_that_ran_unseen_resets_the_failures():
    store, queue = MemoryStore(), Queue()
    await Campaign(store, "screen").add([Agent("a", "go"), Agent("b", "go")])
    watcher = Watcher(store, "screen", queue, max_failures=1)
    assert await watcher.look() == "submitted"
    assert await watcher.look() == "failing"
    assert await watcher.look() == "failing"
    # One of its jobs ran after all, where squeue could not see it.
    job = Campaign(store, "screen")
    await job.open()
    await job._update("a", lambda old: {**old, "status": "done"}, "ended")
    assert await watcher.look() == "submitted"  # b still waits
    assert store.get("campaign/screen/watch")["failures"] == 0


# --- Slurm ---------------------------------------------------------------------------------


def fake(path, name, body):
    script = path / name
    script.write_text("#!/bin/sh\n" + body)
    script.chmod(script.stat().st_mode | stat.S_IXUSR)


async def test_slurm_reads_the_queue_and_submits(tmp_path, monkeypatch, caplog):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake(
        bin_dir,
        "squeue",
        f'echo "$@" > {tmp_path}/squeue-argv\n'
        f'echo "${{SQUEUE_STATES:-unset}}" > {tmp_path}/squeue-env\n'
        'printf "flowgentic-screen-e3|PENDING|JobHeldUser\\n'
        'flowgentic-screen-e2|COMPLETING|None\\nother\\377|RUNNING|None\\n"\n',
    )
    fake(
        bin_dir,
        "sbatch",
        f'echo "$@" > {tmp_path}/argv\n'
        f'echo "$FLOWGENTIC_CAMPAIGN $FLOWGENTIC_JOB_DIR '
        f'${{SLURM_MEM_PER_NODE:-unset}} ${{SLURM_CONF:-unset}}" > {tmp_path}/env\n'
        'echo "4242;cluster"\n',
    )
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("SQUEUE_STATES", "RUNNING")  # would hide the pending
    monkeypatch.setenv("SLURM_JOB_ID", "1")  # as under scrontab
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "4G")
    monkeypatch.setenv("SLURM_CONF", "/etc/slurm.conf")
    script = tmp_path / "jobs" / "resume.sbatch"
    slurm = Slurm(script, ["--time=01:00:00", "--qos=low"], user="someone")
    with caplog.at_level(logging.WARNING, logger="flowgentic.campaign.watch"):
        queued = await slurm.queued("flowgentic-screen-")
    assert queued == ["flowgentic-screen-e3", "flowgentic-screen-e2"]
    assert "may never run: JobHeldUser" in caplog.text
    assert (tmp_path / "squeue-argv").read_text().split() == [
        "--noheader",
        "--user=someone",
        "--format=%j|%T|%r",
    ]
    assert (tmp_path / "squeue-env").read_text().strip() == "unset"
    assert (
        await slurm.submit("flowgentic-screen-e4", {"FLOWGENTIC_CAMPAIGN": "a,b"})
        == "4242"
    )
    argv = (tmp_path / "argv").read_text().split()
    assert argv == [  # the watcher's options last: sbatch keeps the last
        "--parsable",
        "--time=01:00:00",
        "--qos=low",
        "--job-name=flowgentic-screen-e4",
        "--export=ALL",
        str(script),
    ]
    # The values travel in the environment, not in sbatch's options.
    assert (tmp_path / "env").read_text().split() == [
        "a,b",
        str(script.parent.resolve()),
        "unset",
        "/etc/slurm.conf",
    ]
    fake(bin_dir, "squeue", "echo down >&2\nexit 1\n")
    with pytest.raises(RuntimeError, match="squeue failed"):
        await slurm.queued("x")
    fake(bin_dir, "sbatch", "sleep 5\n")
    with pytest.raises(RuntimeError, match="took more than 0.2 s"):
        await Slurm(script, timeout=0.2).submit("flowgentic-screen-e5", {})


@pytest.mark.parametrize(
    "option",
    ["-J", "-Jmine", "--job-name=mine", "--export=NONE", "-M", "--clusters=b", "--cluster"],
)
def test_slurm_refuses_the_options_the_watcher_sets(option):
    with pytest.raises(ValueError, match="the watcher's to set"):
        Slurm("resume.sbatch", [option])


def test_slurm_takes_other_options():
    Slurm("resume.sbatch", ["--cluster-constraint=x", "--mem=4G", "-p", "batch"])


def test_the_watcher_runs_once_from_the_command_line(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake(bin_dir, "squeue", "true\n")
    fake(bin_dir, "sbatch", f'echo "$@" > {tmp_path}/argv\necho 7\n')
    root = tmp_path / "store"
    asyncio.run(Campaign(FileStore(root), "screen").add([Agent("a", "go")]))
    env = dict(os.environ, PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "flowgentic.campaign.watch",
            "--root",
            str(root),
            "--campaign",
            "screen",
            "--once",
            "resume.sbatch",
            "--time=02:00:00",  # sbatch's options, after the script
            "--partition=batch",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "submitted"
    assert FileStore(root).get("campaign/screen/watch")["id"] == "7"
    assert (tmp_path / "argv").read_text().split() == [
        "--parsable",
        "--time=02:00:00",
        "--partition=batch",
        "--job-name=flowgentic-screen-e2",
        "--export=ALL",
        "resume.sbatch",
    ]


@pytest.mark.parametrize(
    ("argv", "says"),
    [
        (["--service", "127.0.0.1:1"], "--service needs --token-file"),
        (["--root", "r", "--token-file", "t"], "--token-file goes with --service"),
        (["--root", "r", "--ttl", "0"], "ttl must be more than 0"),
        (["--root", "r", "--every", "0"], "every must be more than 0"),
        (["--root", "r", "--max-failures", "0"], "max_failures must be at least 1"),
        (["--root", "r", "--campaign", "a,b"], "comma"),
        (["--root", "r", "x.sbatch", "--job-name=mine"], "the watcher's to set"),
    ],
)
def test_the_command_line_checks_its_arguments(argv, says, capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # where its store's root may be made
    argv = ["--once", *argv]  # an argument let through ends, not runs on
    if "--campaign" not in argv:
        argv = [*argv, "--campaign", "screen"]
    if not any(a.endswith(".sbatch") for a in argv):
        argv = [*argv, "resume.sbatch"]
    else:  # the script, and sbatch's options after it, come last
        at = next(i for i, a in enumerate(argv) if a.endswith(".sbatch"))
        argv = [*argv[:at], "--campaign", "screen", *argv[at:]]
    with pytest.raises(SystemExit) as exit:
        main(argv)
    assert exit.value.code == 2
    assert says in capsys.readouterr().err


@pytest.mark.parametrize(
    ("typed", "says"),
    [
        (["--token", "t0ken-typed", "resume.sbatch"], "unrecognized options: --token\n"),
        (["--token=t0ken-typed", "resume.sbatch"], "unrecognized options: --token\n"),
        (["resume.sbatch", "--token", "t0ken-typed"], "--token… after the script would go to sbatch"),
        (["resume.sbatch", "--token=t0ken-typed"], "--token… after the script would go to sbatch"),
    ],
)
def test_a_token_typed_on_the_command_line_is_refused_and_not_repeated(typed, says, capsys, tmp_path, monkeypatch):
    """--token is no prefix of --token-file, nor one of sbatch's options
    after the script, and the error names the option, not its value."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "t").write_text("s3cret")
    (tmp_path / "t").chmod(0o600)
    with pytest.raises(SystemExit) as exit:
        main(["--once", "--service", "127.0.0.1:1", "--token-file", "t", "--campaign", "screen", *typed])
    assert exit.value.code == 2
    err = capsys.readouterr().err
    assert says in err
    assert "t0ken-typed" not in err


def test_the_command_line_passes_its_defaults_and_sbatch_options(tmp_path, monkeypatch):
    made = {}

    class Made(Watcher):
        def __init__(self, store, name, scheduler, **kwargs):
            made.update(kwargs, name=name, args=scheduler.args, script=scheduler.script)
            raise SystemExit(0)

    monkeypatch.setattr(watch_module, "Watcher", Made)
    with pytest.raises(SystemExit):
        main(["--root", str(tmp_path), "--campaign", "screen", "job.sbatch", "-p", "batch"])
    assert made == {
        "every": 60.0,
        "ttl": 30.0,
        "max_failures": 3,
        "name": "screen",
        "args": ["-p", "batch"],
        "script": "job.sbatch",
    }


def test_the_example_runs_with_its_watcher(tmp_path):
    """The demo in ``examples/campaign-watch``, with sbatch running the job."""
    example = Path(__file__).parents[3] / "examples" / "campaign-watch"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake(bin_dir, "squeue", "true\n")
    # Runs the script, its last argument, at once, as the cluster would later.
    fake(
        bin_dir,
        "sbatch",
        f'for last; do :; done\nbash "$last" > {tmp_path}/job.out 2>&1 || exit 1\n'
        "echo 9\n",
    )
    root = tmp_path / "campaigns"
    env = dict(
        os.environ,
        PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        FLOWGENTIC_ROOT=str(root),
        FLOWGENTIC_PYTHON=sys.executable,
        FLOWGENTIC_DEMO_CALL_S="0",
    )

    def run(*argv):
        done = subprocess.run(
            [sys.executable, *argv], capture_output=True, text=True, env=env, timeout=120
        )
        assert done.returncode == 0, done.stdout + done.stderr
        return done.stdout

    run(str(example / "send.py"), "--campaign", "screen", "add", "a", "fold", "b", "dock")
    found = run(
        "-m",
        "flowgentic.campaign.watch",
        "--root",
        str(root),
        "--campaign",
        "screen",
        "--once",
        str(example / "job.sbatch"),
        "--partition=batch",
    )
    assert found.strip() == "submitted", (tmp_path / "job.out").read_text()
    out = (tmp_path / "job.out").read_text()
    assert "a: done done: fold" in out and "b: done done: dock" in out
    assert "idle" in run(
        "-m", "flowgentic.campaign.watch", "--root", str(root), "--campaign", "screen",
        "--once", str(example / "job.sbatch"),
    )
