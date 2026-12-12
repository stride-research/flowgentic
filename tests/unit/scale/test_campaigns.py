"""Campaigns: agents that leave one process and resume in another, from a
store that outlives both. Each test runs two allocations one after the other,
on one ``FileStore``: each a RHAPSODY session, a runtime, a runner and a host
of its own, as two batch jobs would have. One runs the first allocation in a
process of its own, killed while its agents wait. The stores and the record
come first."""

import asyncio
import itertools
import json
import os
import pickle
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import BaseModel
from _basics import (
    FAST,
    LONG,
    RUNS,
    ScriptedTransport,
    broken,
    collect,
    count,
    dict_calls_then_answer,
    inputs,
    reply,
    simulate,
    thread_session,
    tool_results,
    transport,
    until,
)

from flowgentic.campaign import AgentRecord, Campaign, Holder
from flowgentic.host import Agent, AgentHost, AgentResult, AgentState, Finished, Stagger, Suspended
from flowgentic.loop import Interrupt, Interruption, LoopOutput, LoopRunner
from flowgentic.store import MISSING, FileStore, MemoryStore
from flowgentic.tools import ToolRuntime, task_tool

HERE = Path(__file__).resolve().parent

# While on, long_sim runs until its allocation ends; off, it returns at once.
SLOW = {"on": False}
# Set once an allocation's session has cancelled its tasks: the simulations
# still running end with it.
GONE = threading.Event()


@pytest.fixture(autouse=True)
def fresh():
    RUNS.clear()
    SLOW["on"] = False
    GONE.clear()
    yield
    SLOW["on"] = False
    GONE.set()


def long_sim(x: float) -> dict:
    """A simulation that may outlast its allocation."""
    count("long_sim")
    while SLOW["on"]:
        if GONE.wait(0.01):
            # Its node is gone, and the session has cancelled the task: what it
            # returns goes nowhere.
            return {"lost": True}
    count("long_sim ended")
    return {"y": 2 * x}


async def end(allocation) -> None:
    """End an allocation: its RHAPSODY session, and the tasks it still runs.
    The session cancels them, then waits for its threads, which end once
    ``GONE`` is set."""
    for backend in allocation.session.backends.values():
        cancel_all = backend.cancel_all_tasks

        async def cancel_then_go(cancel_all=cancel_all):
            try:
                return await cancel_all()
            finally:
                GONE.set()

        backend.cancel_all_tasks = cancel_then_go
    try:
        await allocation.session.close()
    finally:
        GONE.clear()


class Paused(ScriptedTransport):
    """Makes its tool calls, then waits for ``answer`` before it answers
    with their results: an agent resumed from its tasks, in a model call."""

    def __init__(self, *calls):
        super().__init__(dict_calls_then_answer(*calls))
        self.answer = threading.Event()
        self.waiting = 0

    async def complete(self, messages, tools=None, **kwargs):
        if tool_results(messages):
            self.waiting += 1
            while not self.answer.is_set():
                await asyncio.sleep(0.01)
        return await super().complete(messages, tools, **kwargs)


async def allocation(store, model, tools, name="screen", **host_kwargs):
    """One batch job's Flowgentic, on the campaign ``name`` in ``store``."""
    campaign = Campaign(store, name)
    session = await thread_session()
    runtime = ToolRuntime(session, campaign=campaign)
    tasks = []
    runtime.add_listener(tasks.append)
    runner = LoopRunner(model, tools, runtime=runtime, store=campaign.store)
    outputs, results = {}, {}

    def done(result, output):
        outputs[result.id] = output
        results[result.id] = result

    host = AgentHost(runner, stagger=FAST, campaign=campaign, on_done=done, **host_kwargs)
    return SimpleNamespace(
        campaign=campaign,
        session=session,
        runtime=runtime,
        runner=runner,
        host=host,
        model=model,
        outputs=outputs,
        results=results,
        tasks=tasks,
    )


def answer(output: LoopOutput) -> str:
    return output.messages[-1]["content"]


# --- stores --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "key",
    [
        "plain",
        "campaign/a/agents/agent-1",
        "dots.in.it/.hidden/..",
        "spaces and ünïcode/%25 and %",
        "a//b/",
        "~tilde~",
        "Upper/CASE^caret",
        "lone \ud800 surrogate",
    ],
)
def test_a_file_store_keeps_any_key_in_a_file_of_its_own(tmp_path, key):
    store = FileStore(tmp_path / "s", fsync=False)
    store.put(key, {"v": [1, 2]})
    assert store.get(key) == {"v": [1, 2]} and store.contains(key)
    assert store.keys() == [key]
    path = store.path(key)
    assert path.is_file() and tmp_path / "s" in path.parents
    assert not any(p.startswith(".") for p in path.relative_to(tmp_path / "s").parts)
    store.delete(key)
    store.delete(key)  # a missing key is no error
    assert not store.contains(key) and store.get(key, None) is None and store.keys() == []
    with pytest.raises(KeyError):
        store.get(key)


def test_a_file_store_lists_by_prefix_and_a_key_may_start_another(tmp_path):
    store = FileStore(tmp_path, fsync=False)
    for key in ("a", "a/b", "a/b/c", "ab", "b/a", "a/bc"):
        store.put(key, key)
    assert store.keys() == ["a", "a/b", "a/b/c", "a/bc", "ab", "b/a"]
    assert store.keys("a/") == ["a/b", "a/b/c", "a/bc"]
    assert store.keys("a/b") == ["a/b", "a/b/c", "a/bc"]
    assert store.keys("a/b/") == ["a/b/c"]
    assert store.keys("a") == ["a", "a/b", "a/b/c", "a/bc", "ab"]
    assert store.keys("c") == [] and store.keys("c/d/") == []
    assert [store.get(k) for k in store.keys()] == store.keys()
    # A put on its way, and files that are not the store's, are not keys.
    (tmp_path / "a" / ".x.tmp").write_bytes(b"part of a value")
    (tmp_path / "a" / "README").write_text("not a key")
    assert store.keys("a/") == ["a/b", "a/b/c", "a/bc"]


def test_a_file_store_put_replaces_whole_and_a_failed_put_leaves_the_old_value(tmp_path):
    store = FileStore(tmp_path)  # with fsync
    store.put("k", "old")

    class Unpicklable:
        def __reduce__(self):
            raise TypeError("cannot pickle this")

    with pytest.raises(TypeError):
        store.put("k", Unpicklable())
    assert store.get("k") == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["k~"]  # no file left behind
    store.put("k", "new")
    assert store.get("k") == "new"
    # Another FileStore on the directory, as in another process, reads it.
    assert FileStore(tmp_path).get("k") == "new"


def test_a_file_store_put_that_fails_as_it_writes_leaves_the_old_value(tmp_path, monkeypatch):
    """A put stopped after its bytes are written, here by its fsync, as a
    process killed mid-write is, leaves the old value whole: the new one went
    to a file of its own."""
    store = FileStore(tmp_path)  # with fsync
    store.put("k", "old")

    def broken_fsync(fd):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(os, "fsync", broken_fsync)
    with pytest.raises(OSError):
        store.put("k", "new" * 1000)
    monkeypatch.undo()
    assert store.get("k") == "old"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["k~"]


def test_a_file_store_keeps_keys_that_differ_only_in_case_apart(tmp_path):
    """On a filesystem that ignores case, as macOS's does by default, ``A`` and
    ``a`` would be one file: their names differ in more than case."""
    store = FileStore(tmp_path, fsync=False)
    keys = ["Agent-1", "agent-1", "AGENT-1", "a/B", "A/b"]
    for key in keys:
        store.put(key, key)
    assert [store.get(k) for k in keys] == keys
    assert store.keys() == sorted(keys)
    names = [p.relative_to(tmp_path).as_posix().lower() for p in map(store.path, keys)]
    assert len(set(names)) == len(keys)


def test_a_file_store_refuses_a_key_part_too_long_for_a_file_name(tmp_path):
    store = FileStore(tmp_path, fsync=False)
    store.put("a" * 254, 1)  # 254 and its "~": 255 bytes
    for key in ("a" * 255, "é" * 50, f"{'b' * 256}/c"):
        with pytest.raises(ValueError, match="255"):
            store.put(key, 1)
    assert store.keys() == ["a" * 254]


def test_a_file_store_lists_only_the_names_it_writes(tmp_path):
    """Files and directories another program left in the store's directory, or
    names that no key is written as, are not keys."""
    store = FileStore(tmp_path, fsync=False)
    store.put("d/k", 1)
    for name in ("Upper~", "%FF~", "%2e~", "d/^~", "d/Mixed~"):
        (tmp_path / name).write_bytes(pickle.dumps(0))
    (tmp_path / "Dir").mkdir()
    (tmp_path / "Dir" / "k~").write_bytes(pickle.dumps(0))
    assert store.keys() == ["d/k"] and store.keys("D") == []


def test_a_memory_store_lists_by_prefix():
    store = MemoryStore()
    for key in ("b", "a/1", "a/2"):
        store.put(key, 1)
    assert store.keys() == ["a/1", "a/2", "b"] and store.keys("a/") == ["a/1", "a/2"]


# --- the record ----------------------------------------------------------------------


async def test_a_campaign_takes_the_next_epoch_and_queues_only_new_agents(tmp_path):
    store = FileStore(tmp_path, fsync=False)
    first = Campaign(store, "c")
    assert await first.meta() is None and not first.opened
    assert await first.open() == 1
    assert await first.add([Agent("a/1", {"x": 1}), Agent("b", "go")]) == 2
    assert await first.add([Agent("b", "other"), Agent("c", None)]) == 1
    second = Campaign(FileStore(tmp_path, fsync=False), "c")
    assert await second.open() == 2
    meta = await second.meta()
    assert meta["epoch"] == 2 and meta["owner"] == second.owner and meta["name"] == "c"
    records = await second.agents()
    assert [(r.id, r.status, r.input, r.epoch) for r in records] == [
        ("a/1", "queued", {"x": 1}, 1),
        ("b", "queued", "go", 1),
        ("c", "queued", None, 1),
    ]
    assert await second.record("a/1") == records[0] and await second.record("z") is None
    assert not records[0].ended
    # Its keys stay under its own prefix; the runner's state under state/.
    second.store.put("loop/a", 1)
    assert store.keys("campaign/c/state/") == ["campaign/c/state/loop/a"]
    assert second.store.keys() == ["loop/a"]
    with pytest.raises(ValueError):
        Campaign(store, "a/b")


async def test_a_campaign_lists_agents_only_in_a_store_that_lists_keys():
    class NoListing:
        def get(self, key, default=None):
            return default

    with pytest.raises(TypeError, match="cannot list its keys"):
        await Campaign(NoListing(), "c").agents()


async def test_an_agents_record_writes_land_in_the_order_they_were_made(tmp_path):
    """Writes of one agent's record are tasks of their own, each after the
    one before: a caller that stops waiting does not reorder them."""

    class Slow(FileStore):
        def put(self, key, value):
            if value.get("status") == "suspended":
                threading.Event().wait(0.2)  # the first write is slow
            super().put(key, value)

    campaign = Campaign(Slow(tmp_path, fsync=False), "c")
    agent = Agent("a", "go")
    first = campaign.suspended(agent, Suspended((("c1", "a/k"),)), 1)  # not awaited
    output = LoopOutput([{"role": "assistant", "content": "done"}], None, 1)
    result = AgentResult("a", status="done", suspensions=1)
    await campaign.ended(agent, result, output)
    assert first.done()  # the slow write landed first
    await campaign.flush()
    record = await campaign.record("a")
    assert record.status == "done" and record.ended and record.output == output


async def test_an_output_that_cannot_be_pickled_is_left_out_of_the_record(tmp_path, caplog):
    campaign = Campaign(FileStore(tmp_path, fsync=False), "c")
    result = AgentResult("a", status="done")
    await campaign.ended(Agent("a", "go"), result, threading.Lock())
    record = await campaign.record("a")
    assert record.status == "done" and record.output is None and record.input == "go"
    # An input that cannot be pickled goes too: without a record, an agent
    # that ended would run again.
    with caplog.at_level("WARNING", logger="flowgentic.campaign"):
        await campaign.suspended(Agent("b", threading.Lock()), Suspended((("c1", "b/k"),)), 1)
        await campaign.ended(Agent("c", threading.Lock()), result, "out")
    assert (await campaign.record("b")).status == "suspended"
    record = await campaign.record("c")
    assert record.status == "done" and record.input is None and record.output is None
    assert sum("keeps no input" in r.getMessage() for r in caplog.records) == 2


# --- leaving, with or without a campaign --------------------------------------------


async def test_agents_that_leave_keep_their_state_and_their_tasks(tmp_path):
    """``stop(leave=True)`` is not a cancel: the agents are ``left``, not
    ``cancelled``, ``on_done`` gets none of them, the runner keeps their
    states, and their tasks are left to the session."""
    SLOW["on"] = True
    store = MemoryStore()
    session = await thread_session()
    runtime = ToolRuntime(session)
    runner = LoopRunner(
        transport(("long_sim", {"x": 1.0})), [task_tool(long_sim, suspend=True)], runtime=runtime, store=store
    )
    ended = {}
    host = AgentHost(runner, stagger=FAST, max_live_agents=3, on_done=collect(ended))
    await host.start()
    futures = [host.submit(a) for a in inputs(5)]
    await until(lambda: runner.stats()["suspensions"] == 3)
    report = await host.stop(leave=True)
    assert report.outcomes == {"left": 5}
    results = [f.result()[0] for f in futures]
    assert [r.status for r in results] == ["left"] * 5
    assert [r.t_start > 0 for r in results] == [True] * 3 + [False] * 2  # 2 never started
    assert ended == {}
    assert store.keys() == [f"loop/agent-{i}" for i in range(3)]
    assert runner.stats()["store_deletes"] == 0
    assert RUNS["long_sim"] == 3 and "long_sim ended" not in RUNS
    SLOW["on"] = False
    await until(lambda: RUNS.get("long_sim ended") == 3)  # nothing cancelled them
    await session.close()


async def test_a_stop_that_does_not_leave_still_cancels_and_deletes(tmp_path):
    SLOW["on"] = True
    first = await allocation(FileStore(tmp_path, fsync=False), transport(("long_sim", {"x": 1.0})), [task_tool(long_sim, suspend=True)])
    await first.host.start()
    for agent in inputs(2):
        first.host.submit(agent)
    await until(lambda: first.host.states.counts()[AgentState.TOOL_WAIT] == 2)
    report = await first.host.stop(drain=False)
    await end(first)
    assert report.outcomes == {"cancelled": 2}
    assert [r.status for r in await first.campaign.agents()] == ["cancelled", "cancelled"]
    assert first.campaign.store.keys() == []


# --- two allocations -----------------------------------------------------------------


async def test_agents_left_while_their_tasks_run_resume_in_the_next_allocation(tmp_path):
    """The first allocation ends while the agents' simulations run: the
    session's end cancels them, so nothing is kept of them. The next
    allocation resumes each agent from its state, and runs its simulation
    again, under the same uid, once."""
    store = FileStore(tmp_path, fsync=False)
    tool = task_tool(long_sim, suspend=True)
    SLOW["on"] = True
    first = await allocation(store, transport(("long_sim", {"x": 1.0})), [tool])
    await first.host.start()
    futures = [first.host.submit(a) for a in inputs(4)]
    await until(lambda: first.host.states.counts()[AgentState.TOOL_WAIT] == 4)
    report = await first.host.stop(leave=True)
    await end(first)  # the allocation ends, and its tasks with it
    await until(lambda: len(first.tasks) == 4)
    assert report.outcomes == {"left": 4} and first.outputs == {}
    assert {f.result()[0].status for f in futures} == {"left"}
    records = await first.campaign.agents()
    assert [(r.status, r.suspensions, r.epoch) for r in records] == [("suspended", 1, 1)] * 4
    assert all(len(r.waits) == 1 and r.waits[0].startswith(f"{r.id}/") for r in records)
    assert {t.outcome for t in first.tasks} == {"cancelled"}
    assert store.keys("campaign/screen/tasks/") == []  # nothing kept of a cancelled task
    assert RUNS["long_sim"] == 4 and "long_sim ended" not in RUNS

    SLOW["on"] = False
    second = await allocation(store, transport(("long_sim", {"x": 1.0})), [tool])
    report = await second.host.run(inputs(4))
    await second.session.close()
    assert report.outcomes == {"done": 4}
    assert all('{"y": 2.0}' in answer(out) for out in second.outputs.values())
    assert RUNS["long_sim"] == 8 and RUNS["long_sim ended"] == 4  # once more each
    assert second.runtime.stats()["submitted"] == 4 and second.runtime.stats()["recalled"] == 0
    assert {t.uid for t in second.tasks} == {t.uid for t in first.tasks}  # the same uids
    assert len(second.model.calls) == 4  # one each, for the answer
    records = await second.campaign.agents()
    # One suspension in each allocation: on the same task, run twice.
    assert [(r.status, r.suspensions, r.epoch) for r in records] == [("done", 2, 2)] * 4
    assert [r.output == second.outputs[r.id] for r in records] == [True] * 4
    # Each state goes once its agent's end is recorded, off the loop: the
    # runner waits for the deletes on their way.
    await second.runner.aclose()
    assert second.campaign.store.keys() == []  # each state went at its agent's end


@pytest.mark.parametrize("fn", [simulate, broken], ids=["ok", "failed"])
async def test_a_task_that_ended_before_its_allocation_did_is_not_run_again(tmp_path, fn):
    """The agents' tasks end, their outcomes go to the campaign, and the
    agents, resumed, are in their next model call when the allocation ends.
    The next allocation resumes them from their last suspension: each finds
    its task's outcome, a value or the task's own error, and runs nothing; only
    the model call is made again."""
    store = FileStore(tmp_path, fsync=False)
    tool = task_tool(fn, suspend=True)
    first = await allocation(store, Paused((fn.__name__, {"x": 1.0})), [tool])
    await first.host.start()
    for agent in inputs(3):
        first.host.submit(agent)
    await until(lambda: first.model.waiting == 3)
    report = await first.host.stop(leave=True)
    first.model.answer.set()
    await end(first)
    assert report.outcomes == {"left": 3}
    assert len(store.keys("campaign/screen/tasks/")) == 3
    assert [r.status for r in await first.campaign.agents()] == ["suspended"] * 3
    assert RUNS[fn.__name__] == 3

    second = await allocation(store, transport((fn.__name__, {"x": 1.0})), [tool])
    report = await second.host.run(inputs(3))
    await second.session.close()
    assert report.outcomes == {"done": 3}
    assert RUNS[fn.__name__] == 3  # not run again
    stats = second.runtime.stats()
    assert (stats["submitted"], stats["recalled"], stats["repeats"]) == (0, 3, 3)
    assert second.tasks == []  # no task, so no record of one
    expected = '{"y": 2.0}' if fn is simulate else "broken failed: ValueError: no convergence at 1.0"
    for output in second.outputs.values():
        assert answer(output) == expected
        assert [m["content"] for m in tool_results(output.messages)] == [expected]
    assert len(second.model.calls) == 3  # the model calls since the suspension, again
    assert all(r.suspensions == 1 for r in second.results.values())  # none here


async def test_the_next_allocation_runs_only_the_agents_that_have_not_ended(tmp_path):
    """Agents that ended are not run again: their futures and ``on_done`` get
    the recorded result and output. A cancelled agent stays cancelled. An
    agent queued but never started starts, from its recorded input, when the
    next allocation knows only the campaign's records."""
    store = FileStore(tmp_path, fsync=False)
    tool = task_tool(long_sim, suspend=True)

    def by_input(messages):
        if messages[0]["content"] == "quick":
            return "quick answer"
        return dict_calls_then_answer(("long_sim", {"x": 1.0}))(messages)

    # With 3 slots: slow-0, slow-1 and doomed start; slow-2 waits for a slot.
    agents = [Agent("quick-0", "quick"), Agent("quick-1", "quick"), Agent("slow-0", "slow"), Agent("slow-1", "slow")]
    agents += [Agent("doomed", "slow"), Agent("slow-2", "slow")]
    SLOW["on"] = True
    first = await allocation(store, ScriptedTransport(by_input), [tool], max_live_agents=3)
    await first.host.start()
    assert await first.campaign.add(agents) == 6
    quick = [first.host.submit(a) for a in agents[:2]]
    await asyncio.wait(quick)
    futures = {a.id: first.host.submit(a) for a in agents[2:]}
    await until(lambda: first.host.states.counts()[AgentState.TOOL_WAIT] == 3)  # slow-0, slow-1, doomed
    futures["doomed"].cancel()  # its caller cancels it
    # slow-2 takes its slot, and suspends.
    await until(lambda: RUNS["long_sim"] == 4 and first.host.states.counts()[AgentState.TOOL_WAIT] == 3)
    report = await first.host.stop(leave=True)
    await end(first)
    assert report.outcomes == {"done": 2, "cancelled": 1, "left": 3}
    statuses = {r.id: r.status for r in await first.campaign.agents()}
    assert statuses == {
        "quick-0": "done",
        "quick-1": "done",
        "doomed": "cancelled",
        "slow-0": "suspended",
        "slow-1": "suspended",
        "slow-2": "suspended",
    }
    assert RUNS["long_sim"] == 4

    SLOW["on"] = False
    second = await allocation(store, ScriptedTransport(by_input), [tool])
    known = [Agent(r.id, None) for r in await second.campaign.agents()]  # no list of its own
    report = await second.host.run(known)
    await second.session.close()
    assert report.outcomes == {"done": 5, "cancelled": 1}
    recorded = {i for i, r in second.results.items() if r.recorded}
    assert recorded == {"quick-0", "quick-1", "doomed"}
    assert answer(second.outputs["quick-0"]) == "quick answer"  # from the record
    assert second.results["doomed"].status == "cancelled" and second.outputs["doomed"] is None
    assert RUNS["long_sim"] == 7  # slow-0, -1 and -2 once more; not doomed
    for i in range(3):
        assert '{"y": 2.0}' in answer(second.outputs[f"slow-{i}"])
    assert {i: r.suspensions for i, r in second.results.items() if i.startswith("slow")} == {
        "slow-0": 2,
        "slow-1": 2,
        "slow-2": 2,
    }
    assert {r.status for r in await second.campaign.agents()} == {"done", "cancelled"}


async def test_agents_of_a_process_killed_while_they_wait_resume_in_another(tmp_path):
    """The first allocation is a process of its own, killed with ``SIGKILL``
    while its agents wait on their simulations: no leave, no cleanup. A new
    process resumes the agents from their last suspension."""
    n = 3
    process = subprocess.Popen(
        [sys.executable, str(HERE / "campaign_process.py"), str(tmp_path), str(n)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        line = await asyncio.wait_for(asyncio.to_thread(process.stdout.readline), 60)
        assert line.strip() == "suspended", process.stderr.read()[-3000:]
    finally:
        process.send_signal(signal.SIGKILL)
        process.wait(10)
    store = FileStore(tmp_path)
    records = await Campaign(store, "killed").agents()
    assert [(r.status, r.epoch) for r in records] == [("suspended", 1)] * n

    second = await allocation(store, transport(("long_sim", {"x": 1.0})), [task_tool(long_sim, suspend=True)], name="killed")
    report = await second.host.run(inputs(n))
    await second.session.close()
    assert report.outcomes == {"done": n}
    assert RUNS["long_sim"] == n  # this process's runs; the killed one's were lost
    assert all('{"y": 2.0}' in answer(out) for out in second.outputs.values())
    assert [r.status for r in await second.campaign.agents()] == ["done"] * n


async def test_an_ended_agents_record_needs_no_runner_state(tmp_path):
    """A record of an ended agent, read in a process whose runner never ran
    it, is enough: the runner is not asked."""

    class Untouched:
        async def start(self, agent):
            raise AssertionError("an ended agent ran again")

        resume = start

    store = FileStore(tmp_path, fsync=False)
    campaign = Campaign(store, "c")
    result = AgentResult("a", status="failed", suspensions=2, error="ValueError: x")
    await campaign.ended(Agent("a", "go"), result, None)
    ended = {}
    host = AgentHost(Untouched(), stagger=FAST, campaign=campaign, on_done=collect(ended))
    report = await host.run([Agent("a", "go")])
    assert report.outcomes == {"failed": 1} and ended == {"a": None}
    (r,) = report.agents
    assert (r.status, r.error, r.suspensions, r.recorded) == ("failed", "ValueError: x", 2, True)


def ask_a_human(question: str) -> str:
    """Ask a human."""
    raise Interrupt({"question": question})


async def test_an_interrupted_agents_record_keeps_what_an_answer_resumes_from(tmp_path):
    """The record of an agent stopped for a human keeps its interruptions: the
    value, the tool call and its id, the history and the model calls, which
    the runner deletes from its own state."""
    store = FileStore(tmp_path, fsync=False)
    first = await allocation(store, transport(("ask_a_human", {"question": "go on?"})), [ask_a_human])
    report = await first.host.run(inputs(1))
    await end(first)
    assert report.outcomes == {"interrupted": 1}
    record = await Campaign(FileStore(tmp_path, fsync=False), "screen").record("agent-0")
    (stop,) = record.interrupts
    assert record.status == "interrupted" and record.ended and isinstance(stop, Interruption)
    assert stop.value == {"question": "go on?"} and stop.tool_call["id"] == "call-0"
    assert stop.model_calls == 1 and stop.messages[-1]["tool_calls"][0]["id"] == "call-0"
    assert first.campaign.store.keys() == []  # nothing in the runner's state


async def test_an_agent_whose_record_cannot_be_read_fails_and_its_record_stays(tmp_path):
    """A store that fails to read an agent's record fails the agent, which
    did not run: its end is not recorded, so a later run runs it."""

    class Away(FileStore):
        away = True

        def get(self, key, default=MISSING):
            if self.away and "/agents/" in key:
                raise OSError("the filesystem is away")
            return super().get(key, default)

    class Answers:
        def __init__(self):
            self.runs = 0

        async def start(self, agent):
            self.runs += 1
            return Finished("ran")

        resume = start

    store = Away(tmp_path, fsync=False)
    runner = Answers()
    report = await AgentHost(runner, stagger=FAST, campaign=Campaign(store, "c")).run([Agent("a", "go")])
    assert report.outcomes == {"failed": 1} and "the filesystem is away" in report.agents[0].error
    assert runner.runs == 0 and store.keys("campaign/c/agents/") == []
    store.away = False
    report = await AgentHost(runner, stagger=FAST, campaign=Campaign(store, "c")).run([Agent("a", "go")])
    assert report.outcomes == {"done": 1} and runner.runs == 1


def test_records_are_plain_dicts_a_later_version_can_read(tmp_path):
    """What the store holds is a dict, not a class of this version."""
    store = FileStore(tmp_path, fsync=False)

    async def write():
        campaign = Campaign(store, "c")
        await campaign.open()
        await campaign.add([Agent("a", "go")])

    asyncio.run(write())
    data = pickle.loads(store.path("campaign/c/agents/a").read_bytes())
    assert data == {"status": "queued", "input": "go", "v": 1, "epoch": 1, "updated": data["updated"]}
    assert AgentRecord("a").status == "queued"


# --- what the review found -------------------------------------------------------------


async def test_an_agent_that_ends_as_its_host_leaves_keeps_its_end(tmp_path):
    """An agent that answered as its host began to leave, its state still on
    its way out of the store, has ended: it is recorded ``done``, with its
    answer, not ``left`` with no state to resume from."""
    deleting, release = threading.Event(), threading.Event()

    class SlowDelete(FileStore):
        def delete(self, key):
            if "/state/" in key:
                deleting.set()
                release.wait(10)
            super().delete(key)

    store = SlowDelete(tmp_path, fsync=False)
    first = await allocation(
        store, transport(("simulate", {"x": 1.0})), [task_tool(simulate, suspend=True)]
    )
    await first.host.start()
    future = first.host.submit(Agent("a", "go"))
    await until(deleting.is_set)
    try:
        report = await first.host.stop(leave=True)
    finally:
        release.set()
    await first.session.close()
    assert report.outcomes == {"done": 1}
    result, output = future.result()
    assert result.status == "done" and '{"y": 2.0}' in answer(output)
    assert first.outputs == {"a": output}  # on_done got it
    record = await first.campaign.record("a")
    assert record.status == "done" and record.output == output


async def test_the_runners_state_decides_whether_an_agent_resumes(tmp_path):
    """A process can end after the runner saved an agent's state and before
    the host wrote its record. The state decides: an agent whose record
    lags resumes from it, and finds its task's outcome; one whose record says
    suspended, but whose state is gone, starts again from its input, and its
    model call, made again, finds the task it made before."""

    class LostRecord(FileStore):
        def put(self, key, value):
            if key.endswith("/agents/agent-0") and value.get("status") == "suspended":
                raise OSError("the record's write is lost")
            super().put(key, value)

    tool = task_tool(simulate, suspend=True)
    first = await allocation(
        LostRecord(tmp_path, fsync=False), Paused(("simulate", {"x": 1.0})), [tool]
    )
    await first.host.start()
    await first.campaign.add(inputs(2))
    for agent in inputs(2):
        first.host.submit(agent)
    await until(lambda: first.model.waiting == 2)
    await first.host.stop(leave=True)
    first.model.answer.set()
    await end(first)
    assert [r.status for r in await first.campaign.agents()] == ["queued", "suspended"]
    first.campaign.store.delete("loop/agent-1")  # its state is gone
    assert RUNS["simulate"] == 2

    second = await allocation(
        FileStore(tmp_path, fsync=False), transport(("simulate", {"x": 1.0})), [tool]
    )
    report = await second.host.run(inputs(2))
    await second.session.close()
    assert report.outcomes == {"done": 2}
    assert all('{"y": 2.0}' in answer(out) for out in second.outputs.values())
    # agent-0 resumed and found its task; agent-1 started again and found it.
    assert RUNS["simulate"] == 2 and second.runtime.stats()["recalled"] == 2
    assert len(second.model.calls) == 3  # 1 for agent-0, 2 for agent-1


async def test_a_task_whose_kept_outcome_cannot_be_read_runs_again(tmp_path, caplog):
    tool = task_tool(simulate, suspend=True)
    first = await allocation(
        FileStore(tmp_path, fsync=False), Paused(("simulate", {"x": 1.0})), [tool]
    )
    await first.host.start()
    first.host.submit(Agent("a", "go"))
    await until(lambda: first.model.waiting == 1)
    await first.host.stop(leave=True)
    first.model.answer.set()
    await end(first)

    class Unreadable(FileStore):
        def get(self, key, default=MISSING):
            if "/tasks/" in key:
                raise OSError("the filesystem is away")
            return super().get(key, default)

    second = await allocation(
        Unreadable(tmp_path, fsync=False), transport(("simulate", {"x": 1.0})), [tool]
    )
    report = await second.host.run([Agent("a", "go")])
    await second.session.close()
    assert report.outcomes == {"done": 1} and '{"y": 2.0}' in answer(
        second.outputs["a"]
    )
    assert RUNS["simulate"] == 2 and second.runtime.stats()["recalled"] == 0
    assert "could not read task a/" in caplog.text


async def test_an_agent_its_caller_cancels_as_the_host_leaves_is_cancelled(tmp_path):
    """A caller that cancels its agent's future just before the host leaves
    ends the agent: ``cancelled``, recorded as ended, its state deleted."""
    SLOW["on"] = True
    first = await allocation(
        FileStore(tmp_path, fsync=False),
        transport(("long_sim", {"x": 1.0})),
        [task_tool(long_sim, suspend=True)],
    )
    await first.host.start()
    futures = [first.host.submit(a) for a in inputs(2)]
    await until(lambda: first.host.states.counts()[AgentState.TOOL_WAIT] == 2)
    futures[0].cancel()  # the host hears of it after the leave began
    report = await first.host.stop(leave=True)
    await end(first)
    assert report.outcomes == {"cancelled": 1, "left": 1}
    statuses = {r.id: r.status for r in await first.campaign.agents()}
    assert statuses == {"agent-0": "cancelled", "agent-1": "suspended"}
    assert first.campaign.store.keys() == ["loop/agent-1"]


async def test_the_agents_of_a_run_can_leave(tmp_path):
    """``stop(leave=True)`` from outside ends a ``run`` as the allocation
    nears its end: its agents leave, those not started never start, and
    ``run`` returns the report. The next allocation runs them all."""
    SLOW["on"] = True
    tool = task_tool(long_sim, suspend=True)
    store = FileStore(tmp_path, fsync=False)
    first = await allocation(
        store, transport(("long_sim", {"x": 1.0})), [tool], max_live_agents=2, collector=None
    )
    run = asyncio.ensure_future(first.host.run(inputs(3)))
    await until(lambda: first.host.states.counts()[AgentState.TOOL_WAIT] == 2, LONG)
    with pytest.raises(RuntimeError, match="fixed set"):
        await first.host.stop()  # only a leave
    report = await first.host.stop(leave=True)
    assert (await run).outcomes == report.outcomes == {"left": 2}
    await end(first)
    assert [r.status for r in report.agents] == ["left", "left"]  # agent-2 never started
    assert [r.status for r in await first.campaign.agents()] == [
        "suspended",
        "suspended",
    ]

    SLOW["on"] = False
    second = await allocation(store, transport(("long_sim", {"x": 1.0})), [tool])
    report = await second.host.run(inputs(3))
    await second.session.close()
    assert report.outcomes == {"done": 3} and RUNS["long_sim"] == 5


async def test_a_leave_makes_what_a_draining_stop_has_left_leave(tmp_path):
    SLOW["on"] = True
    first = await allocation(
        FileStore(tmp_path, fsync=False),
        transport(("long_sim", {"x": 1.0})),
        [task_tool(long_sim, suspend=True)],
        max_live_agents=1,
    )
    await first.host.start()
    futures = [first.host.submit(a) for a in inputs(2)]
    await until(lambda: first.host.states.counts()[AgentState.TOOL_WAIT] == 1)
    draining = asyncio.ensure_future(first.host.stop())
    # The drain has begun; it waits for agents whose simulation runs until
    # the allocation ends, so only the leave can end it.
    await until(lambda: first.host._session.closed)
    assert not draining.done()
    report = await first.host.stop(leave=True)
    assert (await draining) is report
    await end(first)
    assert report.outcomes == {"left": 2}
    assert [f.result()[0].status for f in futures] == ["left", "left"]
    assert [r.status for r in await first.campaign.agents()] == ["suspended"]


async def test_a_host_flushes_its_records_before_it_returns(tmp_path):
    """Writes of the records on their way when the host stops land before
    ``stop`` returns, as they must before the process ends."""

    class SlowRecords(FileStore):
        def put(self, key, value):
            if "/agents/" in key:
                time.sleep(0.2)
            super().put(key, value)

    store = SlowRecords(tmp_path, fsync=False)
    campaign = Campaign(store, "c")

    class Quick:
        async def start(self, agent):
            return Finished("ran")

        resume = start

    async with AgentHost(Quick(), stagger=FAST, campaign=campaign) as host:
        for agent in inputs(3):
            host.submit(agent)
    assert [r.status for r in await Campaign(FileStore(tmp_path), "c").agents()] == [
        "done"
    ] * 3


async def test_a_resumed_agents_turns_take_its_campaign_token(tmp_path):
    """The pending call keeps the key the first process gave it, so its kept
    outcome is found; the turns after it are keyed by the agent's token in
    the campaign, the same in every process, not by the runner's."""
    tool = task_tool(simulate, suspend=True)

    def two_turns(messages):
        done = len(tool_results(messages))
        if done < 2:
            return reply(calls=[(f"call-{done}", "simulate", {"x": float(done + 1)})])
        return "answer"

    first = await allocation(
        FileStore(tmp_path, fsync=False), Paused(("simulate", {"x": 1.0})), [tool]
    )
    await first.host.start()
    first.host.submit(Agent("a", "go"))
    await until(lambda: first.model.waiting == 1)
    await first.host.stop(leave=True)
    first.model.answer.set()
    await end(first)
    (kept,) = FileStore(tmp_path).keys("campaign/screen/tasks/")

    second = await allocation(
        FileStore(tmp_path, fsync=False), ScriptedTransport(two_turns), [tool]
    )
    report = await second.host.run([Agent("a", "go")])
    await second.session.close()
    assert report.outcomes == {"done": 1} and second.runtime.stats()["recalled"] == 1
    (later,) = second.tasks  # the second turn's task: the first was recalled
    token = second.campaign.token("a")
    assert token == first.campaign.token("a") and len(token) == 32
    assert kept == f"campaign/screen/tasks/a/{token}.1-1/call-0"
    assert later.info.key == f"a/{token}.2-2/call-1"
    assert second.runner._token not in later.info.key


async def test_only_a_tasks_own_outcome_is_kept():
    """A task that returned, or raised its own error, is kept; one refused by
    its order, or whose placement failed, is not: it runs again."""
    campaign = Campaign(MemoryStore(), "c")

    class RefuseNegative:
        async def admit(self, info):
            if info.args["x"] < 0:
                raise RuntimeError("over budget")

        def done(self, info):
            pass

    def place(info):
        if info.args["x"] == 99:
            raise RuntimeError("no node")
        return None

    session = await thread_session()
    runtime = ToolRuntime(
        session, campaign=campaign, order=RefuseNegative(), place=place
    )
    ok, fails = task_tool(simulate), task_tool(broken)
    futures = [
        runtime.submit(ok, "a", "c1", {"x": 1.0}),
        runtime.submit(fails, "a", "c2", {"x": 1.0}),
        runtime.submit(ok, "a", "c3", {"x": -1.0}),
        runtime.submit(ok, "a", "c4", {"x": 99.0}),
    ]
    await asyncio.wait(futures)
    await campaign.flush()
    await session.close()
    assert sorted(campaign.store._store.keys("campaign/c/tasks/")) == [
        "campaign/c/tasks/a/c1",
        "campaign/c/tasks/a/c2",
    ]
    kept = await campaign.task_outcome("a/c2")
    assert not kept.ok and isinstance(kept.error, ValueError) and kept.tool == "broken"


async def test_a_tasks_outcome_stands_when_its_put_is_cancelled():
    """A task that ended has ended: a cancel while its outcome goes to the
    campaign stops the wait, not the put, and the task keeps its value."""
    putting, release = threading.Event(), threading.Event()

    class SlowPut(MemoryStore):
        def put(self, key, value):
            if "/tasks/" in key:
                putting.set()
                release.wait(10)
            super().put(key, value)

    campaign = Campaign(SlowPut(), "c")
    session = await thread_session()
    runtime = ToolRuntime(session, campaign=campaign)
    job = runtime.submit(task_tool(simulate), "a", "c1", {"x": 1.0})
    await until(putting.is_set)
    job.cancel()
    # The cancel stops the wait: the task ends, with its value, while its
    # outcome's put is still held.
    await until(job.done)
    assert not job.cancelled() and job.result() == {"y": 2.0}
    release.set()
    await campaign.flush()
    await session.close()
    assert (await campaign.task_outcome("a/c1")).value == {"y": 2.0}


async def test_recall_takes_only_an_outcome_kept_for_the_same_call(tmp_path, caplog):
    campaign = Campaign(FileStore(tmp_path, fsync=False), "c")
    session = await thread_session()
    tool = task_tool(simulate)
    info = SimpleNamespace(tool="simulate", agent_id="a", args={"x": 1.0})
    await campaign.keep_task("a/s-0/c1", info, "uid-1", value={"y": 2.0})
    runtime = ToolRuntime(session, campaign=campaign)
    assert not await runtime.recall(
        tool, "a", "c1", {"x": 3.0}, scope="s-0"
    )  # other args
    assert "kept task a/s-0/c1 for another call" in caplog.text
    assert not await runtime.recall(
        task_tool(broken), "a", "c1", {"x": 1.0}, scope="s-0"
    )  # another tool
    assert not await runtime.recall(
        tool, "a", "c2", {"x": 1.0}, scope="s-0"
    )  # nothing kept
    assert await runtime.recall(tool, "a", "c1", {"x": 1.0}, scope="s-0")
    assert not await runtime.recall(
        tool, "a", "c1", {"x": 1.0}, scope="s-0"
    )  # known now
    assert runtime.stats()["recalled"] == 1
    assert await runtime.submit(tool, "a", "c1", {"x": 1.0}, scope="s-0") == {"y": 2.0}
    assert "simulate" not in RUNS
    await session.close()


async def test_an_error_that_cannot_be_unpickled_is_kept_as_a_runtime_error(tmp_path):
    class Local(Exception):  # a class pickle cannot find again
        pass

    campaign = Campaign(FileStore(tmp_path, fsync=False), "c")
    info = SimpleNamespace(tool="broken", agent_id="a", args={"x": 1.0})
    await campaign.keep_task("a/c1", info, None, error=Local("no convergence"))
    kept = await Campaign(FileStore(tmp_path, fsync=False), "c").task_outcome("a/c1")
    assert not kept.ok and type(kept.error) is RuntimeError
    assert "Local" in str(kept.error) and "no convergence" in str(kept.error)


# --- what the second review found ---------------------------------------------------


class Gate:
    """A runner whose agents wait on an event, then finish."""

    def __init__(self):
        self.go = asyncio.Event()
        self.started = 0

    async def start(self, agent):
        self.started += 1
        await self.go.wait()
        return Finished("ran")

    resume = start


async def test_a_host_that_fails_makes_a_campaigns_agents_leave(tmp_path):
    """Nothing asked to end the agents: a host that fails leaves them, and
    the next allocation runs them."""
    store = FileStore(tmp_path, fsync=False)

    def input_for(i):
        if i == 2:
            raise OSError("an input file is missing")
        return "go"

    runner = Gate()
    host = AgentHost(runner, stagger=Stagger(batch=2, interval_s=0.2), campaign=Campaign(store, "c"))
    with pytest.raises(OSError):
        await host.run_indexed(range(3), input_for)
    assert runner.started == 2 and await Campaign(store, "c").agents() == []  # no end recorded

    runner.go.set()
    report = await AgentHost(runner, stagger=FAST, campaign=Campaign(store, "c")).run(inputs(2, ""))
    assert report.outcomes == {"done": 2}


async def test_a_run_cancelled_from_outside_makes_a_campaigns_agents_leave(tmp_path):
    """A signal handler that cancels the main task cancels ``run``: in a
    campaign, its agents keep their state and their last suspension."""
    SLOW["on"] = True
    first = await allocation(
        FileStore(tmp_path, fsync=False), transport(("long_sim", {"x": 1.0})), [task_tool(long_sim, suspend=True)], collector=None
    )
    run = asyncio.ensure_future(first.host.run(inputs(2)))
    await until(lambda: first.host.states.counts()[AgentState.TOOL_WAIT] == 2, LONG)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    await end(first)
    assert [r.status for r in await first.campaign.agents()] == ["suspended", "suspended"]
    assert first.campaign.store.keys() == ["loop/agent-0", "loop/agent-1"]


async def test_a_block_that_raises_makes_a_campaigns_agents_leave(tmp_path):
    SLOW["on"] = True
    first = await allocation(FileStore(tmp_path, fsync=False), transport(("long_sim", {"x": 1.0})), [task_tool(long_sim, suspend=True)])
    with pytest.raises(KeyError):
        async with first.host:
            futures = [first.host.submit(a) for a in inputs(2)]
            await until(lambda: first.host.states.counts()[AgentState.TOOL_WAIT] == 2)
            raise KeyError("the application's own error")
    await end(first)
    assert [f.result()[0].status for f in futures] == ["left", "left"]
    assert [r.status for r in await first.campaign.agents()] == ["suspended", "suspended"]


async def test_an_agent_whose_state_cannot_be_read_fails_and_its_record_stays(tmp_path):
    """A store that fails as the runner reads an agent's state fails the
    agent, which did not run: its end is not recorded, its recorded input is
    kept, and a later run resumes it."""

    class Flaky:
        def __init__(self):
            self.fail = True
            self.inputs = []

        async def saved(self, agent_id):
            if self.fail:
                raise OSError("the filesystem blinked")
            return True

        async def start(self, agent):
            raise AssertionError("its state is there: it resumes")

        async def resume(self, agent, done):
            self.inputs.append(agent.input)
            return Finished("resumed")

    store = FileStore(tmp_path, fsync=False)
    await Campaign(store, "c").add([Agent("a", "the task")])
    runner = Flaky()
    report = await AgentHost(runner, stagger=FAST, campaign=Campaign(store, "c")).run([Agent("a", None)])
    assert report.outcomes == {"failed": 1} and "the filesystem blinked" in report.agents[0].error
    record = await Campaign(store, "c").record("a")
    assert (record.status, record.input) == ("queued", "the task")
    runner.fail = False
    report = await AgentHost(runner, stagger=FAST, campaign=Campaign(store, "c")).run([Agent("a", None)])
    assert report.outcomes == {"done": 1} and runner.inputs == ["the task"]
    assert (await Campaign(store, "c").record("a")).input == "the task"


async def test_saved_reads_the_state_once_for_the_resume(tmp_path):
    """``LoopRunner.saved`` reads the state, and the resume takes it: a store
    that fails, fails before the agent runs, and is read once."""
    store = FileStore(tmp_path, fsync=False)
    runner = LoopRunner(transport(), [], store=store)
    assert not await runner.saved("a")
    store.put("loop/a", {"messages": [{"role": "user", "content": "go"}], "model_calls": 0, "token": "x-0"})
    assert await runner.saved("a")
    store.delete("loop/a")
    step = await runner.resume(Agent("a", None), {})  # from what saved read
    assert isinstance(step, Finished) and runner.stats()["store_gets"] == 2


async def test_an_agent_its_caller_cancels_as_it_is_woken_does_not_leave(tmp_path):
    """The caller cancels its future while the agent's next step is already
    due, then the host leaves: the agent ends as ``cancelled``, and so does
    a waiting one."""
    campaign = Campaign(FileStore(tmp_path, fsync=False), "c")
    runner = Gate()
    host = AgentHost(runner, stagger=FAST, campaign=campaign, max_live_agents=1)
    await host.start()
    live, waiting = host.submit(Agent("a", "go")), host.submit(Agent("b", "go"))
    await until(lambda: runner.started == 1)
    runner.go.set()  # a's step is due
    live.cancel()
    waiting.cancel()
    report = await host.stop(leave=True)
    assert report.outcomes == {"cancelled": 2}
    assert (await campaign.record("a")).status == "cancelled"


async def test_an_agent_stopped_while_its_record_is_written_withdraws_its_tasks(tmp_path):
    """An agent stopped after it suspended, while the host writes its record,
    never waits on its tasks: those its order has not admitted are withdrawn,
    as when a wait is cancelled, and never run."""
    writing = threading.Event()

    class SlowRecords(FileStore):
        def put(self, key, value):
            if "/agents/" in key and value.get("status") == "suspended":
                writing.set()
                time.sleep(0.3)
            super().put(key, value)

    class Closed:
        def __init__(self):
            self.open = asyncio.Event()

        async def admit(self, info):
            await self.open.wait()

        def done(self, info):
            pass

    campaign = Campaign(SlowRecords(tmp_path, fsync=False), "c")
    session = await thread_session()
    order = Closed()
    runtime = ToolRuntime(session, campaign=campaign, order=order)
    ended = []
    runtime.add_listener(ended.append)
    runner = LoopRunner(transport(("simulate", {"x": 1.0})), [task_tool(simulate, suspend=True)], runtime=runtime, store=campaign.store)
    host = AgentHost(runner, stagger=FAST, campaign=campaign)
    await host.start()
    host.submit(Agent("a", "go"))
    await until(writing.is_set)
    report = await host.stop(drain=False)
    # Withdrawn before its order could admit it: opening the order runs nothing.
    await until(lambda: ended)
    assert [(r.outcome, r.t_admit) for r in ended] == [("cancelled", None)]
    order.open.set()
    await session.close()
    assert report.outcomes == {"cancelled": 1} and "simulate" not in RUNS


async def test_the_agents_of_a_run_that_leaves_count_as_left(tmp_path):
    """An agent of ``run`` whose task the leave cancels before its first step
    counts as ``left``, not ``cancelled``."""

    class Hooked(AgentHost):
        def _admit(self, s, g, agent, entry, context):
            if agent.id == "b":  # the leave lands before b's first step
                asyncio.get_running_loop().call_soon(lambda: (self._mark_leaving(s), self._cancel_all(s)))
            return super()._admit(s, g, agent, entry, context)

    runner = Gate()
    runner.go.set()
    report = await Hooked(runner, stagger=None, max_live_agents=1).run([Agent("a", "go"), Agent("b", "go")])
    assert report.outcomes == {"done": 1, "left": 1}


async def test_a_called_run_that_leaves_its_host_replies_lost():
    from flowgentic.tools import InProcessAgents
    from flowgentic.tools.agents import AgentCall

    def script(messages):
        if messages[0]["content"] == "callee":
            return reply("callee answer")
        return reply(calls=[("c1", "call_agent", {"agent_id": "b", "message": "callee"})])

    class Held(ScriptedTransport):
        held = 0

        async def complete(self, messages, tools=None, **kwargs):
            if messages[0]["content"] == "callee":
                self.held += 1
                await asyncio.sleep(10)
            return await super().complete(messages, tools, **kwargs)

    model = Held(script)
    serving = AgentHost(None, stagger=FAST, groups={"called": 2})
    calls = InProcessAgents(serving, group="called")
    serving.runner = LoopRunner(model, [], store=MemoryStore())
    await serving.start()
    call = AgentCall("b", "callee", key="k1")
    sent = await calls.send(call)
    await until(lambda: model.held == 1)
    await serving.stop(leave=True)
    reply_ = await calls.fetch(call, sent.task_id)
    assert reply_.status == "lost" and "left its host" in reply_.text


def test_agents_cancelled_as_their_event_loop_ends_leave(tmp_path):
    """A started host that nothing stops, as when ``main`` raises and
    ``asyncio.run`` cancels what is left: in a campaign, a cancel nobody
    asked for is a leave, so no end is recorded."""
    store = FileStore(tmp_path, fsync=False)
    runner = Gate()
    hosts, futures = [], []

    async def main():
        host = AgentHost(runner, stagger=FAST, campaign=Campaign(store, "c"), max_live_agents=2)
        hosts.append(host)
        await host.start()
        futures.extend(host.submit(agent) for agent in inputs(3))  # one waits for a slot
        await until(lambda: runner.started == 2)
        raise RuntimeError("main ends without stopping the host")

    try:
        with pytest.raises(RuntimeError, match="without stopping"):
            asyncio.run(main())
        assert [f.result()[0].status for f in futures] == ["left", "left", "left"]
    finally:
        hosts[0]._end(hosts[0]._session)  # what stop would have done
    assert asyncio.run(Campaign(store, "c").agents()) == []


async def test_saved_hands_its_read_only_to_the_same_tasks_resume():
    """What ``saved`` read is for the resume that follows it in the same
    task: another task, or a later save, reads the store again."""
    store = MemoryStore()

    def state(text):
        return {"messages": [{"role": "user", "content": text}], "model_calls": 0, "token": "x-0"}

    model = ScriptedTransport(lambda messages: f"read {messages[0]['content']}")
    runner = LoopRunner(model, [], store=store)
    store.put("loop/a", state("first"))
    assert await runner.saved("a")
    store.put("loop/a", state("second"))  # saved again meanwhile
    step = await asyncio.create_task(runner.resume(Agent("a", None), {}))
    assert answer(step.output) == "read second"
    store.put("loop/b", state("third"))
    assert await runner.saved("b")
    assert answer((await runner.resume(Agent("b", None), {})).output) == "read third"


# --- explicit ends, and a store's errors ----------------------------------------------


@pytest.mark.parametrize("how", ["caller", "stop"])
async def test_an_agent_cancelled_as_it_waits_for_a_slot_is_recorded_cancelled(tmp_path, how):
    """An explicit cancel ends an agent that never started too, its caller's
    or ``stop(drain=False)``'s: the campaign records it, and the next
    allocation does not run it."""
    store = FileStore(tmp_path, fsync=False)
    tool = task_tool(long_sim, suspend=True)
    SLOW["on"] = True
    first = await allocation(store, transport(("long_sim", {"x": 1.0})), [tool], max_live_agents=1)
    await first.host.start()
    agents = inputs(2)
    assert await first.campaign.add(agents) == 2
    first.host.submit(agents[0])
    waiting = first.host.submit(Agent("agent-1", None))  # its recorded input
    await until(lambda: first.host.states.counts()[AgentState.TOOL_WAIT] == 1)
    if how == "caller":
        waiting.cancel()
        report = await first.host.stop(leave=True)
        assert report.outcomes == {"cancelled": 1, "left": 1}
    else:
        report = await first.host.stop(drain=False)
        assert report.outcomes == {"cancelled": 2}
    await end(first)
    records = {r.id: r for r in await first.campaign.agents()}
    assert records["agent-1"].status == "cancelled" and records["agent-1"].input == "go"
    assert records["agent-0"].status == ("suspended" if how == "caller" else "cancelled")

    SLOW["on"] = False
    second = await allocation(store, transport(("long_sim", {"x": 1.0})), [tool])
    await second.host.run([Agent(r.id, None) for r in records.values()])
    await second.session.close()
    assert second.results["agent-1"].recorded and second.results["agent-1"].status == "cancelled"


async def test_an_ended_agent_cancelled_before_it_starts_keeps_its_end(tmp_path):
    """An agent that ended in an earlier process, submitted again and
    cancelled as it waits for a slot, keeps the end it had."""
    store = FileStore(tmp_path, fsync=False)
    earlier = Campaign(store, "screen")
    await earlier.ended(Agent("agent-1", "go"), AgentResult("agent-1", status="done", suspensions=2), "its answer")
    SLOW["on"] = True
    first = await allocation(store, transport(("long_sim", {"x": 1.0})), [task_tool(long_sim, suspend=True)], max_live_agents=1)
    await first.host.start()
    first.host.submit(Agent("agent-0", "go"))
    waiting = first.host.submit(Agent("agent-1", None))
    await until(lambda: first.host.states.counts()[AgentState.TOOL_WAIT] == 1)
    waiting.cancel()
    await first.host.stop(leave=True)
    await end(first)
    record = await first.campaign.record("agent-1")
    assert (record.status, record.output, record.suspensions) == ("done", "its answer", 2)


class FailsOnce(FileStore):
    """A store whose first put of a runner's state fails, as a parallel
    filesystem's may for a moment (an I/O error, a full quota)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fail = 1

    def put(self, key, value):
        if self.fail and "loop/" in key:
            self.fail -= 1
            raise OSError(5, "Input/output error")
        super().put(key, value)


async def test_an_agent_whose_state_cannot_be_saved_leaves_and_runs_again_later(tmp_path, caplog):
    """A store's error as the runner saves an agent's state is the store's,
    not the agent's: in a campaign the agent leaves, from its last durable
    point (here, none), and the next allocation runs it."""
    store = FailsOnce(tmp_path, fsync=False)
    tool = task_tool(long_sim, suspend=True)
    first = await allocation(store, transport(("long_sim", {"x": 1.0})), [tool])
    with caplog.at_level("WARNING", logger="flowgentic.host"):
        report = await first.host.run(inputs(1))
    await end(first)
    assert report.outcomes == {"left": 1} and report.agents[0].error is None
    assert "agent agent-0 leaves: could not save agent agent-0's state (OSError" in caplog.text
    # Its record holds only its model call; no state was saved.
    record = await first.campaign.record("agent-0")
    assert (record.status, record.model_calls, record.suspensions) == ("queued", 1, 0)
    assert first.campaign.store.keys() == [] and first.campaign.agent_key("agent-0") in store.keys()

    second = await allocation(store, transport(("long_sim", {"x": 1.0})), [tool])
    report = await second.host.run(inputs(1))
    await second.session.close()
    assert report.outcomes == {"done": 1}
    assert (await second.campaign.record("agent-0")).status == "done"


async def test_without_a_campaign_an_agent_whose_state_cannot_be_saved_fails(tmp_path):
    session = await thread_session()
    runner = LoopRunner(
        transport(("simulate", {"x": 1.0})),
        [task_tool(simulate, suspend=True)],
        runtime=ToolRuntime(session),
        store=FailsOnce(tmp_path, fsync=False),
    )
    report = await AgentHost(runner, stagger=FAST).run([Agent("a", "go")])
    await session.close()
    assert report.outcomes == {"failed": 1}
    assert report.agents[0].error.startswith("OSError: [Errno 5] Input/output error")


async def test_an_agents_end_is_recorded_before_its_state_goes(tmp_path):
    """A process killed between the two leaves the end recorded, not a
    suspended record with no state, from which the agent would start again
    and run its ended tasks again."""
    states_at_end = []

    class Watched(FileStore):
        def put(self, key, value):
            if "/agents/" in key and value.get("status") in ("done", "failed", "cancelled"):
                states_at_end.append(self.keys("campaign/c/state/"))
            super().put(key, value)

    campaign = Campaign(Watched(tmp_path, fsync=False), "c")
    session = await thread_session()
    runner = LoopRunner(
        transport(("simulate", {"x": 1.0})),
        [task_tool(simulate, suspend=True)],
        runtime=ToolRuntime(session, campaign=campaign),
        store=campaign.store,
    )
    report = await AgentHost(runner, stagger=FAST, campaign=campaign).run([Agent("a", "go")])
    await runner.aclose()
    await session.close()
    assert report.outcomes == {"done": 1}
    assert states_at_end == [["campaign/c/state/loop/a"]]  # still there as the end went in
    assert campaign.store.keys() == []  # then gone


@pytest.mark.parametrize("where", ["waiting on its task", "in a model call"])
async def test_an_agent_stopped_after_it_suspended_is_recorded_before_its_state_goes(tmp_path, where):
    """The same for an agent ``stop(drain=False)`` ends, whether its host or
    its runner holds it then."""
    states_at_end = []

    class Watched(FileStore):
        def put(self, key, value):
            if "/agents/" in key and value.get("status") == "cancelled":
                states_at_end.append(self.keys("campaign/c/state/"))
            super().put(key, value)

    store = Watched(tmp_path, fsync=False)
    if where == "waiting on its task":
        SLOW["on"] = True
        model = transport(("long_sim", {"x": 1.0}))
    else:
        model = Paused(("long_sim", {"x": 1.0}))
    first = await allocation(store, model, [task_tool(long_sim, suspend=True)], name="c")
    await first.host.start()
    first.host.submit(Agent("a", "go"))
    if where == "waiting on its task":
        await until(lambda: first.host.states.counts()[AgentState.TOOL_WAIT] == 1)
    else:
        await until(lambda: model.waiting == 1)
    report = await first.host.stop(drain=False)
    if where == "in a model call":
        model.answer.set()
    await first.runner.aclose()
    await end(first)
    assert report.outcomes == {"cancelled": 1}
    assert states_at_end == [["campaign/c/state/loop/a"]]
    assert first.campaign.store.keys() == []


def raises_cancelled() -> str:
    """An inline tool whose own code raises ``CancelledError``."""
    raise asyncio.CancelledError("the tool's own")


async def test_a_cancelled_error_a_tool_raises_fails_the_agent_and_its_state_goes(tmp_path):
    """Only a cancel of the agent's task can make it leave: a
    ``CancelledError`` a tool raises of its own accord fails the agent, which
    has ended, so its state goes."""

    def script(messages):
        if not tool_results(messages):
            return reply(calls=[("c1", "simulate", {"x": 1.0})])
        return reply(calls=[("c2", "raises_cancelled", {})])

    campaign = Campaign(FileStore(tmp_path, fsync=False), "c")
    session = await thread_session()
    runner = LoopRunner(
        ScriptedTransport(script),
        [task_tool(simulate, suspend=True), raises_cancelled],
        runtime=ToolRuntime(session, campaign=campaign),
        store=campaign.store,
    )
    report = await AgentHost(runner, stagger=FAST, campaign=campaign).run([Agent("a", "go")])
    await runner.aclose()
    await session.close()
    assert report.outcomes == {"failed": 1}
    assert (await campaign.record("a")).status == "failed"
    assert campaign.store.keys() == []


async def test_an_on_done_that_raises_is_in_the_record(tmp_path):
    """The record says what the result does: an ``on_done`` that raises fails
    the agent, and the next allocation gets that end, with the error."""
    campaign = Campaign(FileStore(tmp_path, fsync=False), "c")

    def on_done(result, output):
        if not result.recorded:
            raise ValueError("the application's own bug")

    host = AgentHost(LoopRunner(ScriptedTransport(lambda m: "hi"), store=campaign.store), stagger=FAST, campaign=campaign, on_done=on_done)
    report = await host.run([Agent("a", "go")])
    assert report.outcomes == {"failed": 1}
    record = await campaign.record("a")
    assert record.status == "failed" and record.callback_error == "ValueError: the application's own bug"
    assert record.output.messages[-1]["content"] == "hi"

    host = AgentHost(LoopRunner(ScriptedTransport(lambda m: "again")), stagger=FAST, campaign=Campaign(campaign.backend, "c"), on_done=on_done)
    report = await host.run([Agent("a", "go")])
    result = report.agents[0]
    assert result.recorded and result.status == "failed"
    assert result.callback_error == "ValueError: the application's own bug"


# --- ids across processes, rebuilding, model calls ------------------------------


def measure(x: float) -> dict:
    """A measurement that does not suspend its agent."""
    count("measure")
    return {"m": x}


def new_ids(*turns):
    """A model server that gives each reply's calls ids of their own, as
    OpenAI's and vLLM's do: turn ``i`` makes the calls ``turns[i]``, each a
    (tool, arguments) pair; then it answers with the tools' results."""

    def script(messages):
        done = sum(1 for m in messages if m["role"] == "assistant")
        if done < len(turns):
            return reply(calls=[(f"call-{uuid.uuid4().hex[:8]}", n, a) for n, a in turns[done]])
        return reply(" | ".join(str(m["content"]) for m in tool_results(messages)))

    return script


class PauseAt(ScriptedTransport):
    """Follows ``script``, but once the messages hold ``results`` tool
    results, waits for ``answer`` before it replies: an agent in a model
    call."""

    def __init__(self, script, results):
        super().__init__(script)
        self.results = results
        self.answer = threading.Event()
        self.waiting = 0

    async def complete(self, messages, tools=None, **kwargs):
        if len(tool_results(messages)) >= self.results:
            self.waiting += 1
            while not self.answer.is_set():
                await asyncio.sleep(0.01)
        return await super().complete(messages, tools, **kwargs)


async def leave_in_a_model_call(first, agents) -> None:
    """Run ``agents`` until each waits in a model call, then end the
    allocation with a leave."""
    await first.host.start()
    for agent in agents:
        first.host.submit(agent)
    await until(lambda: first.model.waiting == len(agents))
    await first.host.stop(leave=True)
    first.model.answer.set()
    await end(first)


@pytest.mark.parametrize(
    ("x", "runs"),
    [(1.0, 1), (1, 1), (2.0, 2)],
    ids=["same call", "same call, an int its schema makes a float", "other arguments"],
)
async def test_an_agent_restarted_from_its_input_finds_the_tasks_its_model_call_made(tmp_path, x, runs):
    """An agent that never suspended leaves no state: the next process starts
    it again from its input. Its model call, made again, finds the task the
    same call ran before, by tool and arguments as the tool's schema reads
    them, though the server gives the call a new id; a call with other
    arguments runs."""
    tool = task_tool(measure)  # it never suspends the agent
    first = await allocation(FileStore(tmp_path, fsync=False), PauseAt(new_ids([("measure", {"x": 1.0})]), 1), [tool])
    await leave_in_a_model_call(first, [Agent("a", "go")])
    assert RUNS["measure"] == 1 and first.campaign.store.keys() == []  # no state

    second = await allocation(FileStore(tmp_path, fsync=False), ScriptedTransport(new_ids([("measure", {"x": x})])), [tool])
    report = await second.host.run([Agent("a", "go")])
    await second.session.close()
    assert report.outcomes == {"done": 1}
    assert RUNS["measure"] == runs and second.runtime.stats()["recalled"] == 2 - runs
    assert f'"m": {float(x)}' in answer(second.outputs["a"])
    # The server gave the call another id: it was found by what it asked.
    (call,) = second.outputs["a"].messages[1]["tool_calls"]
    assert call["id"] != first.tasks[0].info.call_id


async def test_the_turns_after_a_resume_find_what_the_process_before_ran(tmp_path):
    """The agent suspends on its first task, resumes, runs a second task in
    its next turn, and its allocation ends during the model call after. The
    next process resumes it from its suspension: the pending task is
    recalled by its key, and the turn after, made again with a new call id,
    finds its task. Each task ran once."""
    tools = [task_tool(simulate, suspend=True), task_tool(measure)]
    turns = ([("simulate", {"x": 1.0})], [("measure", {"x": 2.0})])
    first = await allocation(FileStore(tmp_path, fsync=False), PauseAt(new_ids(*turns), 2), tools)
    await leave_in_a_model_call(first, [Agent("a", "go")])
    assert RUNS == {"simulate": 1, "measure": 1}
    assert [r.status for r in await first.campaign.agents()] == ["suspended"]

    second = await allocation(FileStore(tmp_path, fsync=False), ScriptedTransport(new_ids(*turns)), tools)
    report = await second.host.run([Agent("a", "go")])
    await second.session.close()
    assert report.outcomes == {"done": 1}
    assert RUNS == {"simulate": 1, "measure": 1} and second.runtime.stats()["recalled"] == 2
    assert second.tasks == []  # nothing ran
    assert '{"y": 2.0}' in answer(second.outputs["a"]) and '{"m": 2.0}' in answer(second.outputs["a"])


async def test_a_second_run_of_an_agent_in_one_process_takes_its_own_token(tmp_path):
    """A server that numbers each reply's calls gives a call the id an earlier
    call had. An agent that left its host and runs again in the same process,
    on the same runner, keys its turns by a token of its own: its call with
    other arguments runs, rather than get the first run's outcome."""
    tool = task_tool(simulate)
    first = await allocation(FileStore(tmp_path, fsync=False), Paused(("simulate", {"x": 1.0})), [tool])
    await first.host.start()
    first.host.submit(Agent("a", "go"))
    await until(lambda: first.model.waiting == 1)
    await first.host.stop(leave=True)
    first.model.answer.set()
    # The same runner and runtime, a host of its own; the server numbers its
    # calls again from call-0.
    first.model.script = dict_calls_then_answer(("simulate", {"x": 3.0}))
    outputs = {}
    host = AgentHost(first.runner, stagger=FAST, campaign=first.campaign, on_done=collect(outputs))
    report = await host.run([Agent("a", "go")])
    await first.session.close()
    assert report.outcomes == {"done": 1}
    assert '{"y": 6.0}' in answer(outputs["a"]) and RUNS["simulate"] == 2
    first_key, second_key = (t.info.key for t in first.tasks)
    assert first_key == f"a/{first.campaign.token('a')}.1-1/call-0"
    assert second_key.startswith(f"a/{first.runner._token}-") and second_key.endswith("-1/call-0")


async def test_a_campaigns_first_process_lists_no_kept_tasks(tmp_path):
    """Nothing can be kept before a campaign's first process: an agent that
    starts there lists nothing. From the second process on, each agent's run
    lists its kept tasks once."""

    class Listing(FileStore):
        listed = []

        def keys(self, prefix=""):
            self.listed.append(prefix)
            return super().keys(prefix)

    tool = task_tool(simulate)
    for epoch in (1, 2):
        alloc = await allocation(Listing(tmp_path, fsync=False), transport(("simulate", {"x": 1.0})), [tool])
        await alloc.host.run(inputs(2, prefix=f"e{epoch}"))
        await alloc.session.close()
        assert alloc.campaign.epoch == epoch
        if epoch == 1:
            assert Listing.listed == []
    token = alloc.campaign.token("e1-0")
    assert len(Listing.listed) == 2 and not any(token in p for p in Listing.listed)


def kept_results(model: ScriptedTransport, call: int = 0) -> list:
    return [m["content"] for m in tool_results(model.calls[call][0])]


async def suspended_twice(tmp_path, **runner_kwargs):
    """An agent whose second task outlasts its allocation; then the next
    allocation, which resumes it, with ``runner_kwargs``."""
    tools = [task_tool(simulate, suspend=True), task_tool(long_sim, suspend=True)]
    turns = ([("simulate", {"x": 1.0})], [("long_sim", {"x": 2.0})])
    SLOW["on"] = True
    first = await allocation(FileStore(tmp_path, fsync=False), ScriptedTransport(new_ids(*turns)), tools)
    await first.host.start()
    first.host.submit(Agent("a", "go"))
    await until(lambda: RUNS.get("long_sim") == 1)
    await until(lambda: first.host.states.counts()[AgentState.TOOL_WAIT] == 1)
    await first.host.stop(leave=True)
    await end(first)
    SLOW["on"] = False
    second = await allocation(FileStore(tmp_path, fsync=False), ScriptedTransport(new_ids(*turns)), tools)
    second.runner = LoopRunner(second.model, tools, runtime=second.runtime, store=second.campaign.store, **runner_kwargs)
    second.host.runner = second.runner
    report = await second.host.run([Agent("a", "go")])
    await second.session.close()
    assert report.outcomes == {"done": 1}
    return second


async def test_rebuild_drops_older_results_once_when_another_process_resumes_the_agent(tmp_path):
    """No KV cache outlives the wait: with ``prune_results``, the first model
    call after a resume elsewhere sees the task and every reply, but only the
    results of the calls it resumed on. The pruned history is the agent's
    from then on."""
    from flowgentic.loop import DROPPED, prune_results

    second = await suspended_twice(tmp_path, rebuild=prune_results)
    assert len(second.model.calls) == 1
    assert kept_results(second.model) == [DROPPED, '{"y": 4.0}']
    messages = second.outputs["a"].messages
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "assistant", "tool", "assistant"]
    assert messages[2]["content"] == DROPPED


async def test_no_rebuild_by_default_and_a_rebuild_runs_once_per_resume_elsewhere(tmp_path):
    second = await suspended_twice(tmp_path)
    assert second.runner.rebuild is None
    assert kept_results(second.model) == ['{"y": 2.0}', '{"y": 4.0}']

    seen = []

    async def rebuild(messages):
        seen.append([m["role"] for m in messages])
        return messages[:1] + messages[1:]

    RUNS.clear()
    second = await suspended_twice(tmp_path / "again", rebuild=rebuild)
    assert seen == [["user", "assistant", "tool", "assistant"]]  # before the pending call ran


async def test_records_count_model_calls_over_every_process(tmp_path):
    """The record keeps the agent's model calls over all its runs and
    processes: those before its last write in a process killed after it, and
    every one made since. The result carries the count too."""
    second = await suspended_twice(tmp_path)
    (record,) = await second.campaign.agents()
    # Two in the first process (one per task), one in the second (the answer).
    assert record.model_calls == 3 and second.results["a"].model_calls == 3
    again = await allocation(FileStore(tmp_path, fsync=False), ScriptedTransport(new_ids()), [])
    report = await again.host.run([Agent("a", "go")])
    await again.session.close()
    assert report.agents[0].recorded and report.agents[0].model_calls == 3


async def test_a_suspension_records_the_model_calls_made_so_far(tmp_path):
    tool = task_tool(long_sim, suspend=True)
    SLOW["on"] = True
    first = await allocation(FileStore(tmp_path, fsync=False), transport(("long_sim", {"x": 1.0})), [tool])
    await first.host.start()
    first.host.submit(Agent("a", "go"))
    await until(lambda: first.host.states.counts()[AgentState.TOOL_WAIT] == 1)
    (record,) = await first.campaign.agents()
    assert (record.status, record.model_calls) == ("suspended", 1)
    await first.host.stop(leave=True)
    await end(first)


async def test_a_suspension_in_a_later_process_records_the_model_calls_of_every_process(tmp_path):
    """The count a suspension writes is the agent's over every process, as a
    door bounds it while the agent waits between allocations: the second
    process suspends again without a model call, and the record keeps the
    first process's two."""
    tools = [task_tool(simulate, suspend=True), task_tool(long_sim, suspend=True)]
    turns = ([("simulate", {"x": 1.0})], [("long_sim", {"x": 2.0})])
    SLOW["on"] = True
    first = await allocation(FileStore(tmp_path, fsync=False), ScriptedTransport(new_ids(*turns)), tools)
    await first.host.start()
    first.host.submit(Agent("a", "go"))
    await until(lambda: RUNS.get("long_sim") == 1)
    await until(lambda: first.host.states.counts()[AgentState.TOOL_WAIT] == 1)
    await first.host.stop(leave=True)
    await end(first)
    second = await allocation(FileStore(tmp_path, fsync=False), ScriptedTransport(new_ids(*turns)), tools)
    await second.host.start()
    try:
        second.host.submit(Agent("a", "go"))
        await until(lambda: RUNS.get("long_sim") == 2)
        await until(lambda: second.host.states.counts()[AgentState.TOOL_WAIT] == 1)
        record = await second.campaign.record("a")
        assert (record.status, record.epoch, record.suspensions, record.model_calls) == ("suspended", 2, 3, 2)
    finally:
        SLOW["on"] = False
        await second.host.stop()
        await second.session.close()
    assert (await second.campaign.record("a")).model_calls == 3


def test_prune_results_keeps_the_results_of_the_last_replys_calls():
    """Of a state saved with one of the last reply's calls ended and one
    pending, the ended call's result stays: the agent resumes on it."""
    from flowgentic.loop import DROPPED, prune_results

    calls = lambda *ids: [{"id": i, "type": "function", "function": {"name": "simulate", "arguments": "{}"}} for i in ids]  # noqa: E731
    messages = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "", "tool_calls": calls("call-0")},
        {"role": "tool", "tool_call_id": "call-0", "content": "older"},
        {"role": "assistant", "content": "", "tool_calls": calls("call-1", "call-2")},
        {"role": "tool", "tool_call_id": "call-1", "content": "ended"},
    ]
    assert [m["content"] for m in prune_results(messages)] == ["go", "", DROPPED, "", "ended"]


async def test_open_gives_a_campaign_a_uid_and_keeps_its_limits(tmp_path):
    store = FileStore(tmp_path, fsync=False)
    first = Campaign(store, "c")
    assert first.token("a") is None  # until it opens
    await first.open(limits={"max_model_calls": 40})
    meta = await first.meta()
    assert meta["limits"] == {"max_model_calls": 40} and first.limits == meta["limits"]
    second = Campaign(store, "c")
    await second.open()  # no limits given: those kept stand
    assert second.uid == first.uid and second.limits == {"max_model_calls": 40}
    assert second.token("a") == first.token("a") != first.token("b")
    other = Campaign(FileStore(tmp_path / "other", fsync=False), "c")
    await other.open(limits={})
    assert other.token("a") != first.token("a") and other.limits == {}
    await Campaign(store, "c").open(limits={})
    assert (await first.meta())["limits"] == {}


async def test_recall_turn_matches_calls_to_kept_tasks_by_tool_and_arguments(tmp_path):
    """Each call this process does not know gets a kept task of the same tool
    and arguments, one with the same call id first; each kept task answers
    one call. The kept tasks of a turn are listed over every epoch."""
    from flowgentic.tools import TaskInfo

    campaign = Campaign(FileStore(tmp_path, fsync=False), "c")
    await campaign.open()
    sim, other = task_tool(simulate), task_tool(broken)

    def keep(call_id, x, tool=sim, scope="t.1-1"):
        key = ToolRuntime.key("a", call_id, scope)
        info = TaskInfo(key=key, agent_id="a", call_id=call_id, tool=tool.name, args={"x": x}, kwargs={"x": x})
        return campaign.keep_task(key, info, None, value={"y": 2 * x, "from": call_id})

    await asyncio.gather(
        keep("k0", 1.0),
        keep("k1", 1.0, scope="t.2-1"),
        keep("k2", 2.0),
        keep("k3", 3.0, other),
        keep("k4", 2.0, scope="t.2-2"),
        keep("k5", 2.0, scope="tt.1-1"),  # another token's
        keep("k6", 2.0, scope="t-1"),  # no epoch
    )
    runtime = ToolRuntime(campaign=campaign)
    turns = await runtime.kept_turns("a", "t")
    assert sorted(turns) == [1, 2] and len(turns[1]) == 4 and len(turns[2]) == 1
    # The call with id k1 comes second, and still gets k1's task.
    calls = [(sim, "n0", {"x": 1.0}), (sim, "k1", {"x": 1.0}), (sim, "n2", {"x": 1.0}), (other, "n3", {"x": 2.0}), (sim, "n4", {"x": 3.0})]
    assert await runtime.recall_turn("a", "t.3-1", calls, turns[1]) == 2
    assert runtime._ended[ToolRuntime.key("a", "k1", "t.3-1")]["from"] == "k1"  # its own first
    assert runtime._ended[ToolRuntime.key("a", "n0", "t.3-1")]["from"] == "k0"
    assert ToolRuntime.key("a", "n2", "t.3-1") not in runtime._ended  # no third kept
    assert runtime.stats()["recalled"] == 2
    # Another turn's kept tasks never answer this one's calls.
    assert await runtime.recall_turn("a", "t.3-3", [(sim, "m", {"x": 2.0})], turns.get(3, [])) == 0
    # Given no keys, it lists those under its own scope.
    assert await runtime.recall_turn("a", "t.1-1", [(sim, "m", {"x": 2.0})]) == 1
    assert runtime._ended[ToolRuntime.key("a", "m", "t.1-1")]["from"] == "k2"


async def test_recall_turn_matches_by_call_id_before_order(tmp_path):
    """A call whose id a kept task had gets that task, though another call
    with the same tool and arguments comes first."""
    from flowgentic.tools import TaskInfo

    campaign = Campaign(FileStore(tmp_path, fsync=False), "c")
    await campaign.open()
    sim = task_tool(simulate)
    for call_id in ("k0", "k1"):
        key = ToolRuntime.key("a", call_id, "t.1-1")
        info = TaskInfo(key=key, agent_id="a", call_id=call_id, tool=sim.name, args={"x": 1.0}, kwargs={})
        await campaign.keep_task(key, info, None, value={"from": call_id})
    runtime = ToolRuntime(campaign=campaign)
    turns = await runtime.kept_turns("a", "t")
    calls = [(sim, "n0", {"x": 1.0}), (sim, "k0", {"x": 1.0})]
    assert await runtime.recall_turn("a", "t.2-1", calls, turns[1]) == 2
    assert runtime._ended[ToolRuntime.key("a", "k0", "t.2-1")]["from"] == "k0"
    assert runtime._ended[ToolRuntime.key("a", "n0", "t.2-1")]["from"] == "k1"


async def test_recall_turn_logs_an_outcome_it_cannot_read_and_the_call_runs(tmp_path, caplog):
    class Unreadable(FileStore):
        def get(self, key, default=MISSING):
            if "/tasks/" in key:
                raise OSError("unreadable")
            return super().get(key, default)

    from flowgentic.tools import TaskInfo

    campaign = Campaign(Unreadable(tmp_path, fsync=False), "c")
    await campaign.open()
    tool = task_tool(simulate)
    key = ToolRuntime.key("a", "k0", "t-1")
    info = TaskInfo(key=key, agent_id="a", call_id="k0", tool=tool.name, args={"x": 1.0}, kwargs={})
    await campaign.keep_task(key, info, None, value={"y": 2.0})
    runtime = ToolRuntime(campaign=campaign)
    with caplog.at_level("WARNING", logger="flowgentic.tools"):
        assert await runtime.recall_turn("a", "t-1", [(tool, "n0", {"x": 1.0})]) == 0
    assert "could not read task a/t-1/k0's outcome" in caplog.text


# --- one key, one call ----------------------------------------------------------------


def measure_x(x: float) -> dict:
    """A measurement that does not suspend its agent, counted by argument."""
    count(f"measure {x}")
    return {"m": x}


def numbered(*turns):
    """A model server that numbers each reply's calls call-0, call-1, ..., as
    some do: turn ``i`` makes the calls ``turns[i]``; then it answers with
    the tools' results."""

    def script(messages):
        done = sum(1 for m in messages if m["role"] == "assistant")
        if done < len(turns):
            return reply(calls=[(f"call-{i}", n, a) for i, (n, a) in enumerate(turns[done])])
        return reply(" | ".join(str(m["content"]) for m in tool_results(messages)))

    return script


async def test_a_call_id_numbered_again_never_names_two_tasks(tmp_path):
    """A server that numbers its calls gives a remade turn's other call the id
    of the first process's call. Each process keys its turns by its epoch: the
    two tasks have two keys and two uids, the first one's outcome stays kept,
    and a third process finds it rather than run it again."""
    tool = task_tool(measure_x, name="measure")
    one = [[("measure", {"x": 1.0})]]
    first = await allocation(FileStore(tmp_path, fsync=False), PauseAt(numbered(*one), 1), [tool])
    await leave_in_a_model_call(first, [Agent("a", "go")])
    token = first.campaign.token("a")
    kept_key = f"a/{token}.1-1/call-0"
    assert RUNS == {"measure 1.0": 1}

    two = [[("measure", {"x": 2.0}), ("measure", {"x": 1.0})]]
    second = await allocation(FileStore(tmp_path, fsync=False), PauseAt(numbered(*two), 2), [tool])
    await leave_in_a_model_call(second, [Agent("a", "go")])
    assert RUNS == {"measure 1.0": 1, "measure 2.0": 1} and second.runtime.stats()["recalled"] == 1
    (ran,) = second.tasks
    assert ran.info.key == f"a/{token}.2-1/call-0" and ran.uid != first.tasks[0].uid
    assert (await second.campaign.task_outcome(kept_key)).args == {"x": 1.0}

    third = await allocation(FileStore(tmp_path, fsync=False), ScriptedTransport(numbered(*two)), [tool])
    report = await third.host.run([Agent("a", "go")])
    await third.session.close()
    assert report.outcomes == {"done": 1} and third.tasks == []
    assert RUNS == {"measure 1.0": 1, "measure 2.0": 1} and third.runtime.stats()["recalled"] == 2


async def test_a_new_runner_in_one_process_never_takes_the_first_runs_token(tmp_path):
    """The campaign gives an agent's token to one run per process: a new
    runner on the same runtime, after the agent left the first, keys its
    turns by a token of its own, and its call with other arguments runs."""
    tool = task_tool(simulate)
    first = await allocation(FileStore(tmp_path, fsync=False), Paused(("simulate", {"x": 1.0})), [tool])
    await first.host.start()
    first.host.submit(Agent("a", "go"))
    await until(lambda: first.model.waiting == 1)
    await first.host.stop(leave=True)
    first.model.answer.set()
    runner = LoopRunner(ScriptedTransport(dict_calls_then_answer(("simulate", {"x": 3.0}))), [tool], runtime=first.runtime, store=first.campaign.store)
    outputs = {}
    host = AgentHost(runner, stagger=FAST, campaign=first.campaign, on_done=collect(outputs))
    report = await host.run([Agent("a", "go")])
    await first.session.close()
    assert report.outcomes == {"done": 1}
    assert '{"y": 6.0}' in answer(outputs["a"]) and RUNS["simulate"] == 2
    assert first.tasks[1].info.key.startswith(f"a/{runner._token}-")


@pytest.mark.parametrize("campaign_first", [True, False], ids=["campaign first", "other first"])
async def test_an_agent_its_host_does_not_record_never_takes_the_campaigns_token(tmp_path, campaign_first):
    """A host without the campaign, whose runner shares the runtime, keys its
    agents' turns by its runner's token: its agent ``a`` never meets the
    campaign's agent ``a``, and leaves it the campaign's token."""
    tool = task_tool(simulate)
    first = await allocation(FileStore(tmp_path, fsync=False), transport(("simulate", {"x": 1.0})), [tool])
    await first.campaign.open()  # as with limits, before either host starts
    other = LoopRunner(transport(("simulate", {"x": 5.0})), [tool], runtime=first.runtime)
    outputs = {}
    runs = [first.host.run([Agent("a", "go")]), AgentHost(other, stagger=FAST, on_done=collect(outputs)).run([Agent("a", "go")])]
    for run in runs if campaign_first else runs[::-1]:
        assert (await run).outcomes == {"done": 1}
    await first.session.close()
    assert '{"y": 10.0}' in answer(outputs["a"]) and '{"y": 2.0}' in answer(first.outputs["a"])
    keys = {t.info.args["x"]: t.info.key for t in first.tasks}
    assert keys[1.0] == f"a/{first.campaign.token('a')}.1-1/call-0"
    assert keys[5.0].startswith(f"a/{other._token}-")


async def test_a_host_warns_when_its_runtime_has_another_campaign_object(tmp_path, caplog):
    """Two ``Campaign`` objects of one campaign: the host warns, and its agent
    keys its turns by its runner's token, not the campaign's, which the
    runtime's object would not know."""
    store = FileStore(tmp_path, fsync=False)
    session = await thread_session()
    runtime = ToolRuntime(session, campaign=Campaign(store, "c"))
    tasks = []
    runtime.add_listener(tasks.append)
    runner = LoopRunner(transport(("simulate", {"x": 1.0})), [task_tool(simulate)], runtime=runtime)
    host = AgentHost(runner, stagger=FAST, campaign=Campaign(store, "c"))
    with caplog.at_level("WARNING", logger="flowgentic.host"):
        report = await host.run([Agent("a", "go")])
    await session.close()
    assert report.outcomes == {"done": 1}
    assert "the runner's ToolRuntime has a Campaign object other than the host's" in caplog.text
    (task,) = tasks
    assert task.info.key.startswith(f"a/{runner._token}-")


async def test_a_conversations_turn_resumed_in_another_process_takes_no_campaign_token(tmp_path):
    """A conversation's turns are keyed by its runner's token, in a campaign
    too: a turn that suspended, resumed in the next process from the state
    it saved, keys the model calls after its pending call by this runner's
    token, never by the campaign's token for the agent."""
    from flowgentic.tools import Conversations

    tools = [task_tool(long_sim, suspend=True), task_tool(simulate)]
    turns = ([("long_sim", {"x": 1.0})], [("simulate", {"x": 2.0})])
    SLOW["on"] = True
    first = await allocation(FileStore(tmp_path, fsync=False), ScriptedTransport(new_ids(*turns)), tools)
    conversations = Conversations(first.runner, idle_s=60, max_saved=10)
    named = await conversations.begin("b", None)
    agent = Agent("b:go", conversations.turn("b", named, "go"))
    await first.host.start()
    first.host.submit(agent)
    await until(lambda: first.host.states.counts()[AgentState.TOOL_WAIT] == 1)
    await first.host.stop(leave=True)
    SLOW["on"] = False  # it ends now, its agent gone: the next process finds it
    await until(lambda: any(t.info.tool == "long_sim" for t in first.tasks))  # its outcome on its way
    await first.campaign.flush()
    await first.session.close()
    second = await allocation(FileStore(tmp_path, fsync=False), ScriptedTransport(new_ids(*turns)), tools)
    report = await second.host.run([agent])
    await second.session.close()
    assert report.outcomes == {"done": 1} and RUNS["long_sim"] == 1
    (task,) = second.tasks
    assert task.info.tool == "simulate" and task.info.key.startswith(f"b:go/{second.runner._token}-")
    assert second.campaign.token("b:go") not in task.info.key


async def test_a_saved_agent_run_again_on_the_same_runner_takes_a_token_of_its_own(tmp_path):
    """An agent that suspended, left, and is resubmitted in the same process,
    on the same runner, resumes from its state; the turns after its pending
    call take a token of this run's, so a later call that reuses a call id
    and turn never gets the first run's outcome."""
    knob = {"x": 2.0, "pause": True}
    gate = threading.Event()

    class Model(ScriptedTransport):
        waiting = 0

        async def complete(self, messages, tools=None, **kwargs):
            done = sum(1 for m in messages if m["role"] == "assistant")
            if done == 2 and knob["pause"]:
                self.waiting = 1
                while not gate.is_set():
                    await asyncio.sleep(0.01)
            return await super().complete(messages, tools, **kwargs)

    def script(messages):
        done = sum(1 for m in messages if m["role"] == "assistant")
        if done == 0:
            return reply(calls=[("call-0", "simulate", {"x": 1.0})])
        if done == 1:
            return reply(calls=[("call-0", "measure", {"x": knob["x"]})])
        return reply(" | ".join(str(m["content"]) for m in tool_results(messages)))

    model = Model(script)
    tools = [task_tool(simulate, suspend=True), task_tool(measure_x, name="measure")]
    first = await allocation(FileStore(tmp_path, fsync=False), model, tools)
    await first.host.start()
    first.host.submit(Agent("a", "go"))
    await until(lambda: model.waiting == 1)
    await first.host.stop(leave=True)
    knob.update(x=7.0, pause=False)
    gate.set()
    outputs = {}
    host = AgentHost(first.runner, stagger=FAST, campaign=first.campaign, on_done=collect(outputs))
    await host.run([Agent("a", "go")])
    await first.session.close()
    assert '"m": 7.0' in answer(outputs["a"])
    assert RUNS == {"simulate": 1, "measure 2.0": 1, "measure 7.0": 1}


async def test_a_leave_records_the_model_calls_since_the_last_suspension(tmp_path):
    """A leave is not a kill: the host writes the agent's model calls, and its
    status, waits and suspensions stay as its last write left them."""
    tool = task_tool(simulate, suspend=True)
    first = await allocation(FileStore(tmp_path, fsync=False), Paused(("simulate", {"x": 1.0})), [tool])
    await first.host.start()
    future = first.host.submit(Agent("a", "go"))
    await until(lambda: first.model.waiting == 1)
    await first.host.stop(leave=True)
    first.model.answer.set()
    await end(first)
    left, _ = await future
    record = await first.campaign.record("a")
    assert left.status == "left" and left.model_calls == 2
    assert (record.status, record.model_calls, record.suspensions) == ("suspended", 2, 1)
    assert len(record.waits) == 1


async def test_left_keeps_an_end_and_makes_a_record_queued(tmp_path):
    campaign = Campaign(FileStore(tmp_path, fsync=False), "c")
    await campaign.open()
    await campaign.ended(Agent("a", "go"), AgentResult("a", status="done", model_calls=4), "out")
    await campaign.left(Agent("a", "go"), 9)
    assert (await campaign.record("a")).model_calls == 4
    await campaign.left(Agent("b", "in"), 3)
    record = await campaign.record("b")
    assert (record.status, record.input, record.model_calls) == ("queued", "in", 3)


async def test_an_agent_cancelled_unrun_keeps_its_recorded_model_calls(tmp_path):
    """An agent cancelled as it waits for a slot did not run here: its record
    keeps the model calls of its earlier processes."""
    store = FileStore(tmp_path, fsync=False)
    earlier = Campaign(store, "screen")
    await earlier.open()
    await earlier.left(Agent("agent-1", "go"), 3)
    SLOW["on"] = True
    first = await allocation(store, transport(("long_sim", {"x": 1.0})), [task_tool(long_sim, suspend=True)], max_live_agents=1)
    await first.host.start()
    first.host.submit(Agent("agent-0", "go"))
    waiting = first.host.submit(Agent("agent-1", None))
    await until(lambda: first.host.states.counts()[AgentState.TOOL_WAIT] == 1)
    waiting.cancel()
    await first.host.stop(leave=True)
    await end(first)
    record = await first.campaign.record("agent-1")
    assert (record.status, record.model_calls) == ("cancelled", 3)


async def test_a_remade_call_with_arguments_its_schema_refuses_runs_no_task(tmp_path):
    """A remade turn's call whose arguments the tool's schema refuses gets the
    error, as any such call does, and is not matched to a kept task; the
    turn's other calls still find theirs."""
    tool = task_tool(measure_x, name="measure")
    turn = [("measure", {"x": 1.0})]
    first = await allocation(FileStore(tmp_path, fsync=False), PauseAt(new_ids(turn), 1), [tool])
    await leave_in_a_model_call(first, [Agent("a", "go")])
    remade = [("measure", {"x": "not a number"}), ("measure", {"x": 1.0})]
    second = await allocation(FileStore(tmp_path, fsync=False), ScriptedTransport(new_ids(remade)), [tool])
    report = await second.host.run([Agent("a", "go")])
    await second.session.close()
    assert report.outcomes == {"done": 1} and second.tasks == []
    assert RUNS == {"measure 1.0": 1} and second.runtime.stats()["recalled"] == 1
    assert "Error" in answer(second.outputs["a"])


# --- the matching rule ----------------------------------------------------------------

SAMPLES = itertools.count(1)


def sample(x: float) -> dict:
    """A task whose result is not set by its arguments."""
    count("sample")
    return {"run": next(SAMPLES)}


async def test_identical_calls_in_one_turn_take_the_kept_outcomes_in_order(tmp_path):
    """The kept tasks are a multiset: a remade turn with three identical calls,
    where two ran before, gets the two kept outcomes, in the order they
    ended, and runs one task. A tool whose result is not set by its arguments
    returns the old results."""
    tool = task_tool(sample)
    call = ("sample", {"x": 1.0})
    first = await allocation(FileStore(tmp_path, fsync=False), PauseAt(new_ids([call, call]), 2), [tool])
    await leave_in_a_model_call(first, [Agent("a", "go")])
    assert RUNS == {"sample": 2}
    kept = [await first.campaign.task_outcome(t.info.key) for t in first.tasks]
    kept.sort(key=lambda o: (o.epoch, o.t_end, o.key))

    second = await allocation(FileStore(tmp_path, fsync=False), ScriptedTransport(new_ids([call, call, call])), [tool])
    report = await second.host.run([Agent("a", "go")])
    await second.session.close()
    assert report.outcomes == {"done": 1} and second.runtime.stats()["recalled"] == 2
    assert RUNS == {"sample": 3} and len(second.tasks) == 1
    results = [json.loads(m["content"]) for m in tool_results(second.outputs["a"].messages)]
    assert results[:2] == [o.value for o in kept]
    assert results[2] == second.tasks[0].value


async def test_a_kept_error_answers_a_remade_call_and_its_task_does_not_run_again(tmp_path):
    """A task that raised its own error is kept with it: the same call, made
    again in a later process, gets that error, as a call recalled by its key
    does, and the model reads it."""
    tool = task_tool(broken)
    first = await allocation(FileStore(tmp_path, fsync=False), PauseAt(new_ids([("broken", {"x": 1.0})]), 1), [tool])
    await leave_in_a_model_call(first, [Agent("a", "go")])
    second = await allocation(FileStore(tmp_path, fsync=False), ScriptedTransport(new_ids([("broken", {"x": 1.0})])), [tool])
    report = await second.host.run([Agent("a", "go")])
    await second.session.close()
    assert report.outcomes == {"done": 1} and second.tasks == []
    assert RUNS == {"broken": 1} and second.runtime.stats()["recalled"] == 1
    assert "no convergence at 1.0" in answer(second.outputs["a"])


class Opaque:
    """An argument with no JSON form, equal to any other."""

    def __eq__(self, other):
        return True

    __hash__ = object.__hash__


class Point(BaseModel):
    x: float
    y: float


async def test_recall_turn_compares_arguments_as_canonical_json():
    """Arguments match when their JSON forms, keys sorted, are the same, a
    pydantic model's included; arguments with no JSON form match nothing,
    though Python finds them equal."""
    from flowgentic.tools import TaskInfo

    campaign = Campaign(MemoryStore(), "c")
    await campaign.open()
    sim = task_tool(simulate)

    async def keep(call_id, args):
        key = ToolRuntime.key("a", call_id, "t.1-1")
        info = TaskInfo(key=key, agent_id="a", call_id=call_id, tool=sim.name, args=args, kwargs={})
        await campaign.keep_task(key, info, None, value={"from": call_id})

    await keep("k0", {"p": Point(x=1, y=2), "n": 3})
    await keep("k1", {"o": Opaque()})
    runtime = ToolRuntime(campaign=campaign)
    kept = (await runtime.kept_turns("a", "t"))[1]
    calls = [(sim, "n0", {"o": Opaque()}), (sim, "n1", {"n": 3, "p": {"y": 2.0, "x": 1.0}})]
    assert await runtime.recall_turn("a", "t.2-1", calls, kept) == 1
    assert runtime._ended[ToolRuntime.key("a", "n1", "t.2-1")]["from"] == "k0"
    assert ToolRuntime.key("a", "n0", "t.2-1") not in runtime._ended


def test_canonical_arguments_sort_sets_whatever_the_hash_seed():
    """A set's order changes with each process's hash seed: the canonical form
    sorts it, in a model too, so a remade call with a set argument finds its
    task in a later process."""
    import os
    import subprocess
    import sys

    code = (
        "from dataclasses import dataclass\n"
        "from pydantic import BaseModel\n"
        "from flowgentic.tools import _canonical\n"
        "class M(BaseModel):\n"
        "    tags: set[str]\n"
        "@dataclass\n"
        "class D:\n"
        "    tags: frozenset\n"
        "print(_canonical({'s': {'alpha', 'beta', 'gamma', 'delta'}, 'm': M(tags={'w', 'x', 'y', 'z'}),"
        " 'd': D(frozenset({'p', 'q', 'r', 's'})), 't': ({'k', 'l', 'm', 'n'},)}))"
    )
    outs = {
        subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": str(seed)},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in (1, 2, 3)
    }
    assert outs == {
        '{"d": {"tags": ["p", "q", "r", "s"]}, "m": {"tags": ["w", "x", "y", "z"]}, '
        '"s": ["alpha", "beta", "delta", "gamma"], "t": [["k", "l", "m", "n"]]}\n'
    }


def test_canonical_arguments_that_hold_themselves_have_no_form():
    from flowgentic.tools import _canonical

    loop: list = []
    loop.append(loop)
    assert _canonical({"x": loop}) is None


async def test_recall_turn_takes_identical_kept_tasks_in_the_order_they_ended():
    """Identical calls take the kept tasks of the earliest process first, then
    in the order they ended, whatever their keys' order: epoch 10's key sorts
    before epoch 9's, and a task that ended later can have the smaller id."""
    from flowgentic.tools import TaskInfo

    campaign = Campaign(MemoryStore(), "c")
    await campaign.open()
    sim = task_tool(simulate)

    async def keep(epoch, call_id):
        campaign.epoch = epoch
        key = ToolRuntime.key("a", call_id, f"t.{epoch}-1")
        info = TaskInfo(key=key, agent_id="a", call_id=call_id, tool=sim.name, args={"x": 1.0}, kwargs={})
        await campaign.keep_task(key, info, None, value={"from": f"{epoch}/{call_id}"})
        await asyncio.sleep(0.005)  # each ends after the one before

    for epoch, call_id in [(9, "z"), (9, "a"), (10, "b")]:
        await keep(epoch, call_id)
    runtime = ToolRuntime(campaign=campaign)
    kept = (await runtime.kept_turns("a", "t"))[1]
    assert kept[0].endswith("t.10-1/b")  # listed first
    calls = [(sim, f"n{i}", {"x": 1.0}) for i in range(3)]
    assert await runtime.recall_turn("a", "t.11-1", calls, kept) == 3
    got = [runtime._ended[ToolRuntime.key("a", f"n{i}", "t.11-1")]["from"] for i in range(3)]
    assert got == ["9/z", "9/a", "10/b"]


async def test_an_agent_reopened_after_a_recorded_cancel_starts_again_from_its_input(tmp_path):
    store = FileStore(tmp_path, fsync=False)
    tool = task_tool(long_sim, suspend=True)
    SLOW["on"] = True
    first = await allocation(store, transport(("long_sim", {"x": 1.0})), [tool])
    await first.host.start()
    first.host.submit(Agent("a", "go"))
    await until(lambda: first.host.states.counts()[AgentState.TOOL_WAIT] == 1)
    await first.host.stop(leave=True)
    await end(first)
    SLOW["on"] = False
    # Between allocations, a holder with no host records a cancel.
    between = Holder(Campaign(store, "screen"))
    async with between:
        await between.campaign.send("cancel", actor="h", agent="a")
        await between.poll()
    assert (await between.campaign.record("a")).status == "cancelled"
    assert store.keys("campaign/screen/state/")  # its runner's state stays
    second = await allocation(store, transport(("long_sim", {"x": 1.0})), [tool])
    holder = Holder(second.campaign, second.host, every=3600.0)
    async with holder:
        await second.campaign.send("message", actor="h", agent="a", text="again")
        await holder.poll()
        assert (await second.campaign.record("a")).restart
        await holder.idle()
        kinds = [e.kind for e in await second.campaign.log(0, 1_000) if e.agent == "a"]
        assert "agent_started" in kinds and "agent_resumed" not in kinds
        record = await second.campaign.record("a")
        assert (record.status, record.restart) == ("done", False)
    await end(second)
