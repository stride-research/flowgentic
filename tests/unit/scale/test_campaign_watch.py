"""The watcher: it submits a campaign's resume job when its agents need one,
never while a process holds the campaign or a job of it is queued, and
stops submitting jobs that never open it."""

import os
import stat
import subprocess
import sys

import pytest
from _basics import FAST, ScriptedTransport, reply

from flowgentic.campaign import Campaign, Holder
from flowgentic.campaign.watch import Slurm, Watcher, job_name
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
    lost = [
        e.detail
        for e in await Campaign(store, "screen").log(0, 100)
        if e.kind == "resume_job_lost"
    ]
    assert [d["job"] for d in lost] == [job_name("screen", 2)]
    await Campaign(store, "screen").send("wake", actor="h")
    assert await watcher.look() == "submitted"
    assert queue.submitted[-1][0] == job_name("screen", 4)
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


async def test_a_job_that_opened_the_campaign_resets_the_failures():
    store = MemoryStore()
    await Campaign(store, "screen").add([Agent("a", "go")])
    queue = Queue()
    watcher = Watcher(store, "screen", queue, max_failures=2)
    assert await watcher.look() == "submitted"  # e2, never runs
    assert await watcher.look() == "submitted"  # e3, which opens:
    job = Campaign(store, "screen")
    await job.open()
    assert job.epoch == 3
    assert await watcher.look() == "submitted"
    watch = store.get("campaign/screen/watch")
    assert watch["failures"] == 0 and watch["epoch"] == 5


# --- Slurm ---------------------------------------------------------------------------------


def fake(path, name, body):
    script = path / name
    script.write_text("#!/bin/sh\n" + body)
    script.chmod(script.stat().st_mode | stat.S_IXUSR)


async def test_slurm_reads_the_queue_and_submits(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake(
        bin_dir,
        "squeue",
        'printf "flowgentic-screen-e3|PENDING\\nflowgentic-screen-e2|COMPLETING\\nother|RUNNING\\n"\n',
    )
    fake(bin_dir, "sbatch", f'echo "$@" > {tmp_path}/argv\necho "4242;cluster"\n')
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    slurm = Slurm("resume.sbatch", ["--time=01:00:00"], user="someone")
    assert await slurm.queued("flowgentic-screen-") == ["flowgentic-screen-e3"]
    assert (
        await slurm.submit("flowgentic-screen-e4", {"FLOWGENTIC_CAMPAIGN": "screen"})
        == "4242"
    )
    argv = (tmp_path / "argv").read_text().split()
    assert argv == [
        "--parsable",
        "--job-name=flowgentic-screen-e4",
        "--export=ALL,FLOWGENTIC_CAMPAIGN=screen",
        "--time=01:00:00",
        "resume.sbatch",
    ]
    fake(bin_dir, "squeue", "echo down >&2\nexit 1\n")
    with pytest.raises(RuntimeError, match="squeue failed"):
        await slurm.queued("x")


def test_the_watcher_runs_once_from_the_command_line(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake(bin_dir, "squeue", "true\n")
    fake(bin_dir, "sbatch", "echo 7\n")
    root = tmp_path / "store"
    import asyncio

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
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "submitted"
    assert FileStore(root).get("campaign/screen/watch")["id"] == "7"
