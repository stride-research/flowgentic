"""Campaigns of LangGraph agents: a ``GraphRunner`` whose checkpointer keeps
its threads in the campaign's store resumes each agent in the next process
from its thread, rather than start it again. Each test runs two allocations
one after the other on one ``FileStore``, as two batch jobs would; one runs
the first in a process of its own, killed while its agents wait."""

import asyncio
import contextlib
import functools
import signal
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from _basics import FAST, RUNS, count, thread_session, until
from _support import Scripted, calls_then_answer, react_graph
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import interrupt

from flowgentic import _agents
from flowgentic.campaign import Campaign, Holder
from flowgentic.campaign import _PENDING as CAMPAIGNS_PENDING
from flowgentic.host import Agent, AgentHost, AgentState
from flowgentic.langgraph import CAMPAIGN_KEY, PENDING_KEY, GraphRunner, KeyValueSaver, bind_tools, recall_pending
from flowgentic.store import FileStore
from flowgentic.tools import ToolRuntime, task_tool

HERE = Path(__file__).resolve().parent

# While on, long_sim runs until its allocation ends; off, it returns at once.
SLOW = {"on": False}
GONE = threading.Event()
# While clear, note waits for it (10 s at most).
NOTE_GATE = threading.Event()
# While clear, quick_sim runs until its allocation ends.
QUICK = threading.Event()
# The allocations of the current test.
OPEN = []


@pytest.fixture(autouse=True)
def fresh():
    RUNS.clear()
    SLOW["on"] = False
    GONE.clear()
    NOTE_GATE.set()
    QUICK.set()
    yield
    SLOW["on"] = False
    GONE.set()
    NOTE_GATE.set()
    QUICK.set()


@pytest.fixture(autouse=True)
async def stopped():
    """A test that fails with its host started stops it: a host left running
    keeps the process's collector frozen, and fails the tests after it."""
    OPEN.clear()
    yield
    SLOW["on"] = False
    GONE.set()
    NOTE_GATE.set()
    QUICK.set()
    for left in OPEN:
        if left.host._session is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(left.host.stop(leave=True), 10)
            with contextlib.suppress(Exception):
                await end(left)
    OPEN.clear()


def long_sim(x: float) -> dict:
    """A simulation that may outlast its allocation."""
    count("long_sim")
    while SLOW["on"]:
        if GONE.wait(0.01):
            return {"lost": True}  # its session cancelled it: this goes nowhere
    count("long_sim ended")
    return {"y": 2 * x}


def quick_sim(x: float) -> dict:
    """A simulation that ends before long_sim."""
    count("quick_sim")
    while not QUICK.wait(0.01):
        if GONE.is_set():
            return {"lost": True}
    count("quick_sim ended")
    return {"q": x}


def note(text: str) -> str:
    """A note, run as a task that does not suspend the agent."""
    NOTE_GATE.wait(10)
    count("note")
    return f"noted {text}"


@tool
def ask_a_human(question: str) -> str:
    """Ask a human."""
    count("ask")
    return interrupt({"question": question})


async def end(allocation) -> None:
    """End an allocation: its session, which cancels the tasks still running."""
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


async def allocation(store, script, tools=(), inline=(), name="g", model=Scripted, build=react_graph, saver=None, **runner_kwargs):
    """One batch job's Flowgentic: a graph (``build``) whose checkpointer
    keeps its threads in the campaign's store, unless ``saver`` is given.
    ``seen`` has the kinds of the messages of each model call."""
    campaign = Campaign(store, name)
    session = await thread_session()
    runtime = ToolRuntime(session, campaign=campaign)
    tasks, found = [], []
    runtime.add_listener(tasks.append)
    recall = runtime.recall

    async def recorded_recall(tool, *args, **kwargs):
        ok = await recall(tool, *args, **kwargs)
        if ok:
            found.append(tool.name)
        return ok

    runtime.recall = recorded_recall
    seen = []

    def scripted(messages):
        seen.append([m.type for m in messages])
        return script(messages)

    bound = [*bind_tools(runtime, tools), *inline]
    graph = build(model(script=scripted), bound, saver or KeyValueSaver(campaign.store))
    runner = GraphRunner(graph, **runner_kwargs)
    outputs, results, steps = {}, {}, []
    for name in ("start", "resume"):
        method = getattr(runner, name)

        async def recorded(*args, method=method, **kwargs):
            step = await method(*args, **kwargs)
            steps.append(type(step).__name__)
            return step

        setattr(runner, name, recorded)

    def done(result, output):
        outputs[result.id] = output
        results[result.id] = result

    host = AgentHost(runner, stagger=FAST, campaign=campaign, on_done=done)
    made = SimpleNamespace(
        campaign=campaign,
        session=session,
        runtime=runtime,
        runner=runner,
        host=host,
        graph=graph,
        seen=seen,
        outputs=outputs,
        results=results,
        tasks=tasks,
        steps=steps,
        found=found,
    )
    OPEN.append(made)
    return made


def suspended(allocation, n: int):
    """Whether ``n`` agents have recorded a suspension: an agent waiting on a
    task that does not suspend it is in TOOL_WAIT too."""
    store, prefix = allocation.campaign.backend, allocation.campaign.prefix
    return lambda: len(store.keys(prefix + "agents/")) == n and (
        allocation.host.states.counts()[AgentState.TOOL_WAIT] == n
    )


def go(agent_id: str = "a") -> Agent:
    return Agent(agent_id, {"messages": [HumanMessage("go")]})


def last(output) -> str:
    return output["messages"][-1].content


TOOLS = [task_tool(long_sim, suspend=True), task_tool(note)]
CALLS = (("long_sim", {"x": 1.0}), ("note", {"text": "hi"}))


async def test_a_graph_agent_left_while_its_task_runs_resumes_from_its_thread(tmp_path):
    """The allocation ends while the agents' simulations run: the session's
    end cancels them, so nothing is kept of them. The next process resumes
    each agent from its thread: the simulation runs again, under the same
    uid, the agent suspends on it again, and the model is asked only for the
    answer. The note, which ended before, is not taken again."""
    store = FileStore(tmp_path, fsync=False)
    SLOW["on"] = True
    first = await allocation(store, calls_then_answer(*CALLS), TOOLS)
    await first.host.start()
    for i in range(3):
        first.host.submit(go(f"a{i}"))
    await until(suspended(first, 3))
    report = await first.host.stop(leave=True)
    await end(first)
    await until(lambda: len(first.tasks) == 6)
    assert report.outcomes == {"left": 3} and RUNS == {"long_sim": 3, "note": 3}
    assert [r.status for r in await first.campaign.agents()] == ["suspended"] * 3

    SLOW["on"] = False
    second = await allocation(store, calls_then_answer(*CALLS), TOOLS)
    report = await second.host.run([go(f"a{i}") for i in range(3)])
    await second.session.close()
    assert report.outcomes == {"done": 3}
    assert RUNS == {"long_sim": 6, "long_sim ended": 3, "note": 3}  # the simulation again
    assert second.seen == [["human", "ai", "tool", "tool"]] * 3  # the answer only
    assert all("y" in last(out) and "noted hi" in last(out) for out in second.outputs.values())
    sims = lambda tasks: {t.uid for t in tasks if t.info.tool == "long_sim"}  # noqa: E731
    assert sims(second.tasks) == sims(first.tasks)  # the same uids
    records = await second.campaign.agents()
    assert [(r.status, r.suspensions, r.epoch) for r in records] == [("done", 2, 2)] * 3


async def test_a_graph_agents_task_that_ended_is_found_and_not_run_again(tmp_path):
    """The simulation ends after its agent left, before the allocation does:
    the campaign keeps its outcome. Resumed in the next process, the tool
    finds it, and returns it without suspending."""
    store = FileStore(tmp_path, fsync=False)
    SLOW["on"] = True
    first = await allocation(store, calls_then_answer(*CALLS), TOOLS)
    await first.host.start()
    first.host.submit(go())
    await until(suspended(first, 1))
    await first.host.stop(leave=True)
    SLOW["on"] = False  # it ends now, its agent gone
    await until(lambda: any(t.info.tool == "long_sim" for t in first.tasks))  # its outcome on its way
    await first.campaign.flush()
    await first.session.close()

    second = await allocation(store, calls_then_answer(*CALLS), TOOLS)
    report = await second.host.run([go()])
    await second.session.close()
    assert report.outcomes == {"done": 1} and second.tasks == []
    assert RUNS == {"long_sim": 1, "long_sim ended": 1, "note": 1}
    assert second.runtime.stats()["recalled"] == 1
    assert second.results["a"].suspensions == 1  # the first process's, no more
    assert second.seen == [["human", "ai", "tool", "tool"]]
    assert "y" in last(second.outputs["a"])


async def test_a_graph_agent_that_left_in_a_model_call_goes_on_from_its_last_step(tmp_path):
    """An agent that leaves after its tasks' results came back, in its next
    model call, has a thread past them: the next process makes that model
    call again, and runs no task."""
    store = FileStore(tmp_path, fsync=False)
    answer = threading.Event()
    script = calls_then_answer(*CALLS)

    waiting = []

    class Paused(Scripted):
        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            if any(m.type == "tool" for m in messages):
                waiting.append(1)
                while not answer.is_set():
                    await asyncio.sleep(0.01)
            return await super()._agenerate(messages, stop, run_manager, **kwargs)

    first = await allocation(store, script, TOOLS, model=Paused)
    await first.host.start()
    first.host.submit(go())
    await until(lambda: waiting)  # in the model call after its tasks
    await first.host.stop(leave=True)
    answer.set()
    await end(first)

    second = await allocation(store, script, TOOLS)
    report = await second.host.run([go()])
    await second.session.close()
    assert report.outcomes == {"done": 1} and second.tasks == []
    assert RUNS == {"long_sim": 1, "long_sim ended": 1, "note": 1}
    assert second.seen == [["human", "ai", "tool", "tool"]]


class LosesEnds(FileStore):
    """A store whose writes of ended records fail: the process before ended
    an agent, but its record does not say so."""

    def put(self, key, value):
        if "/agents/" in key and value.get("status") in ("done", "interrupted"):
            raise OSError("the end's record is lost")
        super().put(key, value)


async def test_a_thread_that_finished_ends_its_agent_without_running(tmp_path):
    first = await allocation(LosesEnds(tmp_path, fsync=False), calls_then_answer(*CALLS), TOOLS)
    report = await first.host.run([go()])
    await first.session.close()
    assert report.outcomes == {"done": 1}
    assert [r.status for r in await first.campaign.agents()] == ["suspended"]

    second = await allocation(FileStore(tmp_path, fsync=False), calls_then_answer(*CALLS), TOOLS)
    report = await second.host.run([go()])
    await second.session.close()
    assert report.outcomes == {"done": 1} and second.seen == [] and second.tasks == []
    assert last(second.outputs["a"]) == last(first.outputs["a"])
    assert [r.status for r in await second.campaign.agents()] == ["done"]


async def test_a_thread_stopped_on_a_question_ends_its_agent_interrupted_without_running(tmp_path):
    script = calls_then_answer(("ask_a_human", {"question": "go on?"}))
    first = await allocation(LosesEnds(tmp_path, fsync=False), script, inline=[ask_a_human])
    report = await first.host.run([go()])
    await first.session.close()
    assert report.outcomes == {"interrupted": 1}
    assert await first.campaign.agents() == []  # it never suspended

    second = await allocation(FileStore(tmp_path, fsync=False), script, inline=[ask_a_human])
    report = await second.host.run([go()])
    await second.session.close()
    assert report.outcomes == {"interrupted": 1} and second.seen == []
    assert report.agents[0].interrupts[0].value == {"question": "go on?"}
    assert RUNS == {"ask": 1}  # the tool that asked does not run again


async def test_a_campaign_deletes_a_finished_thread_after_its_end_record(tmp_path):
    """With ``delete_finished``, the thread goes once the end is recorded:
    a process killed between the two finds the end, or the thread."""
    writes = []

    class Logged(FileStore):
        def put(self, key, value):
            if "/agents/" in key:
                writes.append(("record", value["status"]))
            super().put(key, value)

        def delete(self, key):
            if "/state/lg/" in key:
                writes.append(("thread", "deleted"))
            super().delete(key)

    first = await allocation(Logged(tmp_path, fsync=False), calls_then_answer(*CALLS), TOOLS, delete_finished=True)
    report = await first.host.run([go()])
    await first.session.close()
    await until(lambda: ("thread", "deleted") in writes)
    assert report.outcomes == {"done": 1}
    assert writes.index(("record", "done")) < writes.index(("thread", "deleted"))
    assert first.campaign.store.keys("lg/a/") == []


async def test_saved_reads_the_thread_once_for_the_same_tasks_resume(tmp_path):
    """``saved`` is False with no thread; with one, the ``resume`` that
    follows in the same task takes what it read, and no other does."""
    store = FileStore(tmp_path, fsync=False)
    first = await allocation(store, calls_then_answer(*CALLS), TOOLS)
    assert await first.runner.saved("a") is False
    SLOW["on"] = True
    await first.host.start()
    first.host.submit(go())
    await until(suspended(first, 1))
    await first.host.stop(leave=True)
    await end(first)

    second = await allocation(store, calls_then_answer(*CALLS), TOOLS)
    assert await second.runner.saved("a") is True
    other = asyncio.ensure_future(second.runner.saved("b"))
    assert await other is False
    assert second.runner._take_read("a") is not None
    assert second.runner._take_read("a") is None  # once
    assert await second.runner.saved("a") is True
    assert second.runner._take_read("b") is None  # another agent's: dropped
    assert second.runner._take_read("a") is None
    no_saver = GraphRunner(react_graph(Scripted(script=calls_then_answer()), []))
    assert await no_saver.saved("a") is False
    await second.session.close()


async def test_graph_agents_of_a_process_killed_while_they_wait_resume_in_another(tmp_path):
    """The first allocation is a process of its own, killed with ``SIGKILL``
    while its graph agents wait on their simulations. A new process resumes
    each agent from its thread: no model call is made again but the answer."""
    n = 3
    process = subprocess.Popen(
        [sys.executable, str(HERE / "campaign_graph_process.py"), str(tmp_path), str(n)],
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

    second = await allocation(store, calls_then_answer(*CALLS), TOOLS, name="killed")
    report = await second.host.run([go(f"agent-{i}") for i in range(n)])
    await second.session.close()
    assert report.outcomes == {"done": n}
    assert RUNS == {"long_sim": n, "long_sim ended": n}  # this process's; the note ran there
    assert second.seen == [["human", "ai", "tool", "tool"]] * n
    assert all("noted hi" in last(out) for out in second.outputs.values())
    assert [r.status for r in await second.campaign.agents()] == ["done"] * n



# --- other shapes of graph, other checkpointers ---------------------------------------


def in_a_subgraph(model, tools, saver):
    """A graph whose one node is the agent's graph, as a subgraph."""
    graph = StateGraph(MessagesState)
    graph.add_node("inner", react_graph(model, tools, None))
    graph.add_edge(START, "inner")
    return graph.compile(checkpointer=saver)


def with_a_tool_node(model, tools, saver):
    """LangGraph's own ReAct shape: a reply's calls all in one ``ToolNode``
    task."""

    async def call_model(state: MessagesState):
        return {"messages": [await model.ainvoke(state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", call_model)
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition)
    graph.add_edge("tools", "model")
    return graph.compile(checkpointer=saver)


async def left_while_it_waits(tmp_path, build, task_ends_after_leave):
    """An agent left while ``long_sim`` runs; then the next allocation. With
    ``task_ends_after_leave`` the task ends after the leave, and the
    campaign keeps its outcome."""
    store = FileStore(tmp_path, fsync=False)
    SLOW["on"] = True
    first = await allocation(store, calls_then_answer(*CALLS), TOOLS, build=build)
    await first.host.start()
    first.host.submit(go())
    await until(suspended(first, 1))
    await first.host.stop(leave=True)
    if task_ends_after_leave:
        SLOW["on"] = False
        await until(lambda: any(t.info.tool == "long_sim" for t in first.tasks))
        await first.campaign.flush()
        await first.session.close()
    else:
        await end(first)
    SLOW["on"] = False
    second = await allocation(FileStore(tmp_path, fsync=False), calls_then_answer(*CALLS), TOOLS, build=build)
    report = await second.host.run([go()])
    await second.session.close()
    assert report.outcomes == {"done": 1}
    return first, second


@pytest.mark.parametrize("ends", [False, True], ids=["cut off", "ended after the leave"])
async def test_a_task_in_a_subgraph_runs_again_under_its_uid_or_is_found(tmp_path, ends):
    """A subgraph's task tools are found again in the parent's thread: one cut
    off with its allocation runs again under the same uid, and one that ended
    is found, not run again."""
    first, second = await left_while_it_waits(tmp_path, in_a_subgraph, ends)
    uids = lambda tasks: {t.uid for t in tasks if t.info.tool == "long_sim"}  # noqa: E731
    # LangGraph up to 1.2.15 calls the subgraph's ended tool calls again, and
    # finds the note's outcome too; later versions do not call them.
    assert set(second.found) <= {"long_sim", "note"}
    if ends:
        assert "long_sim" in second.found and second.tasks == []
        assert RUNS == {"long_sim": 1, "long_sim ended": 1, "note": 1}
    else:
        assert "long_sim" not in second.found
        assert uids(second.tasks) == uids(first.tasks) and len(uids(first.tasks)) == 1
        assert RUNS["note"] == 1 and RUNS["long_sim"] == 2


async def test_a_tool_node_that_resumes_runs_no_ended_call_again(tmp_path):
    """With all of a reply's calls in one ``ToolNode`` task, the task runs
    again from the thread; the call that ended before is found in the
    campaign, and only the one cut off runs again."""
    first, second = await left_while_it_waits(tmp_path, with_a_tool_node, False)
    assert RUNS["note"] == 1 and RUNS["long_sim"] == 2


async def test_a_call_that_ends_after_its_agent_suspended_leaves_the_agent_waiting(tmp_path):
    """A ``ToolNode`` runs a reply's calls together, and when one suspends the
    agent the others go on running. The note ends after the agent suspended
    on the simulation: the agent is still waiting, not working."""
    NOTE_GATE.clear()
    SLOW["on"] = True
    returned = asyncio.Event()

    def watched(model, tools, saver):
        """``with_a_tool_node``, with ``returned`` set once the note's call
        has returned to the ``ToolNode``."""
        for bound in tools:
            if bound.name == "note":
                call = bound.coroutine

                @functools.wraps(call)
                async def note_then_say(*args, call=call, **kwargs):
                    try:
                        return await call(*args, **kwargs)
                    finally:
                        returned.set()

                bound.coroutine = note_then_say
        return with_a_tool_node(model, tools, saver)

    first = await allocation(FileStore(tmp_path, fsync=False), calls_then_answer(*CALLS), TOOLS, build=watched)
    await first.host.start()
    first.host.submit(go())
    await until(suspended(first, 1))
    assert not returned.is_set()
    NOTE_GATE.set()
    await asyncio.wait_for(returned.wait(), 10)
    assert RUNS == {"long_sim": 1, "note": 1}
    assert first.host.states.counts()[AgentState.TOOL_WAIT] == 1
    await first.host.stop(leave=True)
    await end(first)


async def test_a_thread_another_campaign_saved_is_deleted_and_the_agent_runs(tmp_path, caplog):
    """Two campaigns on one checkpointer, as an ``InMemorySaver`` shared in a
    process: the second campaign's agent ``a`` does not take the first's
    thread, nor its output; it runs from its input."""
    saver = InMemorySaver()
    script = calls_then_answer(*CALLS)
    first = await allocation(FileStore(tmp_path / "1", fsync=False), script, TOOLS, name="one", saver=saver)
    await first.host.run([go()])
    await first.session.close()
    second = await allocation(FileStore(tmp_path / "2", fsync=False), script, TOOLS, name="two", saver=saver)
    with caplog.at_level("WARNING", logger="flowgentic.langgraph.runner"):
        report = await second.host.run([Agent("a", {"messages": [HumanMessage("another task")]})])
    await second.session.close()
    assert report.outcomes == {"done": 1}
    assert "kept a thread for agent a that campaign two did not save: deleted" in caplog.text
    assert second.seen[0] == ["human"] and second.outputs["a"]["messages"][0].content == "another task"
    assert RUNS["long_sim"] == 2 and RUNS["note"] == 2


TWO = [task_tool(quick_sim, suspend=True), task_tool(long_sim, suspend=True)]
TWO_CALLS = (("quick_sim", {"x": 1.0}), ("long_sim", {"x": 2.0}))


async def test_a_tool_node_left_on_its_second_call_suspends_on_it_in_the_next_process(tmp_path):
    """Two calls that suspend, in one ``ToolNode`` task. quick_sim ends, the
    agent resumes with its value and suspends on long_sim, then leaves: the
    thread keeps quick_sim's value. In the next process long_sim's call, run
    again, asks first and gets that value, as LangGraph gives a task's values
    by the order its calls ask; it asks until LangGraph has none left for
    it: the agent suspends on it, rather than wait with its slot. quick_sim's
    call, found in the campaign, goes on without a value."""
    SLOW["on"] = True
    first = await allocation(FileStore(tmp_path, fsync=False), calls_then_answer(*TWO_CALLS), TWO, build=with_a_tool_node)
    await first.host.start()
    first.host.submit(go())
    await until(lambda: first.steps == ["Suspended", "Suspended"] and suspended(first, 1)())
    await first.host.stop(leave=True)
    await end(first)
    second = await allocation(FileStore(tmp_path, fsync=False), calls_then_answer(*TWO_CALLS), TWO, build=with_a_tool_node)
    # Both calls read the campaign before they ask; quick_sim's waits until
    # long_sim's has read it, after which long_sim's asks with no await.
    recall, read = second.runtime.recall, asyncio.Event()

    async def long_sim_asks_first(tool, *args, **kwargs):
        if tool.name == "quick_sim":
            await asyncio.wait_for(read.wait(), 10)
        try:
            return await recall(tool, *args, **kwargs)
        finally:
            if tool.name == "long_sim":
                read.set()

    second.runtime.recall = long_sim_asks_first
    await second.host.start()
    second.host.submit(go())
    await until(lambda: second.steps == ["Suspended"], 3)
    SLOW["on"] = False
    report = await second.host.stop()
    await second.session.close()
    assert report.outcomes == {"done": 1} and second.steps == ["Suspended", "Finished"]
    assert RUNS["quick_sim"] == 1 and RUNS["long_sim ended"] == 1
    assert read.is_set() and sorted(second.found) == ["quick_sim"]
    assert last(second.outputs["a"]) == '{"q": 1.0} | {"y": 4.0}'


async def test_a_tool_node_call_found_in_the_campaign_never_suspends_the_agent(tmp_path):
    """Two calls that suspend, in one ``ToolNode`` task; the agent leaves
    while both run, and quick_sim ends after the leave. In the next process
    its call, found in the campaign, never suspends, in this run or the next,
    whether LangGraph has a value for it or not: the agent suspends once, on
    long_sim, and resumes once."""
    QUICK.clear()
    SLOW["on"] = True
    first = await allocation(FileStore(tmp_path, fsync=False), calls_then_answer(*TWO_CALLS), TWO, build=with_a_tool_node)
    await first.host.start()
    first.host.submit(go())
    await until(suspended(first, 1))
    await first.host.stop(leave=True)
    QUICK.set()  # it ends now, its agent gone
    await until(lambda: any(t.info.tool == "quick_sim" for t in first.tasks))
    await first.campaign.flush()
    await end(first)
    SLOW["on"] = False
    second = await allocation(FileStore(tmp_path, fsync=False), calls_then_answer(*TWO_CALLS), TWO, build=with_a_tool_node)
    report = await second.host.run([go()])
    await second.session.close()
    assert report.outcomes == {"done": 1} and second.steps == ["Suspended", "Finished"]
    assert RUNS["quick_sim"] == 1 and RUNS["quick_sim ended"] == 1 and RUNS["long_sim ended"] == 1
    assert last(second.outputs["a"]) == '{"q": 1.0} | {"y": 4.0}'


class Undeletable(InMemorySaver):
    """A checkpointer that cannot delete threads, as LangGraph's base class."""

    async def adelete_thread(self, thread_id):
        raise NotImplementedError


async def test_a_thread_another_campaign_saved_on_a_checkpointer_that_cannot_delete_fails_the_agent(tmp_path):
    """The agent cannot start on another campaign's thread, and the thread
    cannot go: the agent fails, with an error that names the checkpointer
    and the thread, and nothing runs. Its record stays as it was."""
    saver = Undeletable()
    script = calls_then_answer(*CALLS)
    first = await allocation(FileStore(tmp_path / "1", fsync=False), script, TOOLS, name="one", saver=saver)
    await first.host.run([go()])
    await first.session.close()
    second = await allocation(FileStore(tmp_path / "2", fsync=False), script, TOOLS, name="two", saver=saver)
    report = await second.host.run([go()])
    await second.session.close()
    assert report.outcomes == {"failed": 1}
    error = report.agents[0].error
    assert "Undeletable" in error and "agent 'a'" in error and "cannot delete threads" in error
    assert second.seen == [] and RUNS == {"long_sim": 1, "long_sim ended": 1, "note": 1}
    assert await second.campaign.record("a") is None
    assert (await first.graph.aget_state({"configurable": {"thread_id": "a"}})).metadata[CAMPAIGN_KEY] == first.campaign.uid


@pytest.mark.parametrize("kind", ["kv", "memory"])
async def test_a_checkpoint_written_with_a_plain_config_leaves_the_thread_the_campaigns(tmp_path, caplog, kind):
    """A write with a plain config, as ``aupdate_state``, puts a checkpoint on
    a suspended agent's thread. ``KeyValueSaver`` carries the campaign's name
    forward to it; another checkpointer, as an ``InMemorySaver`` that
    outlives the allocation, leaves it unnamed, and the campaign, which
    records the agent as run, takes the thread as its own with a warning.
    Either way the next process resumes the agent from the thread, and its
    task, which ended after the leave, is found, not run again."""
    store = FileStore(tmp_path, fsync=False)
    shared = InMemorySaver() if kind == "memory" else None
    SLOW["on"] = True
    first = await allocation(store, calls_then_answer(*CALLS), TOOLS, saver=shared)
    await first.host.start()
    first.host.submit(go())
    await until(suspended(first, 1))
    await first.host.stop(leave=True)
    SLOW["on"] = False
    await until(lambda: any(t.info.tool == "long_sim" for t in first.tasks))  # its outcome on its way
    await first.campaign.flush()
    await first.session.close()
    thread = {"configurable": {"thread_id": "a"}}
    await first.graph.aupdate_state(thread, {"messages": [HumanMessage("a note added by hand")]})
    named = (await first.graph.aget_state(thread)).metadata.get(CAMPAIGN_KEY)
    assert named == (first.campaign.uid if kind == "kv" else None)

    second = await allocation(store, calls_then_answer(*CALLS), TOOLS, saver=shared)
    with caplog.at_level("WARNING", logger="flowgentic.langgraph.runner"):
        report = await second.host.run([go()])
    await second.session.close()
    assert report.outcomes == {"done": 1} and "did not save" not in caplog.text
    assert ("names no campaign" in caplog.text) == (kind == "memory")
    assert RUNS == {"long_sim": 1, "long_sim ended": 1, "note": 1}
    assert "a note added by hand" in [m.content for m in second.outputs["a"]["messages"]]


@pytest.mark.parametrize("durability", ["sync", "exit"], ids=["a head with a parent", "a head with none"])
async def test_a_fork_of_a_campaigns_checkpoint_leaves_the_thread_the_campaigns(tmp_path, caplog, durability):
    """A fork, ``aupdate_state(config, None, as_node="__copy__")``, puts a
    copy of the thread's last checkpoint as a new child of its parent, with
    a plain config and metadata of its own. ``KeyValueSaver`` gives the copy
    the campaign's name, whether that checkpoint has a parent, as with
    ``sync`` durability, or none, as with ``exit`` durability, which saved
    no checkpoint before it: the next process resumes the agent from the
    thread rather than delete it. The copy's tasks are new ones, so its
    calls run again, and the model's one call reads their results."""
    store = FileStore(tmp_path, fsync=False)
    SLOW["on"] = True
    first = await allocation(store, calls_then_answer(*CALLS), TOOLS, durability=durability)
    await first.host.start()
    first.host.submit(go())
    await until(suspended(first, 1))
    await first.host.stop(leave=True)
    SLOW["on"] = False
    await until(lambda: any(t.info.tool == "long_sim" for t in first.tasks))
    await first.campaign.flush()
    await first.session.close()
    thread = {"configurable": {"thread_id": "a"}}
    copied = await first.graph.checkpointer.aget_tuple(thread)
    assert (copied.parent_config is None) == (durability == "exit")
    await first.graph.aupdate_state(thread, None, as_node="__copy__")
    fork = await first.graph.checkpointer.aget_tuple(thread)
    assert fork.metadata["source"] == "fork" and fork.parent_config == copied.parent_config
    assert fork.metadata[CAMPAIGN_KEY] == first.campaign.uid

    second = await allocation(store, calls_then_answer(*CALLS), TOOLS, durability=durability)
    with caplog.at_level("WARNING", logger="flowgentic.langgraph.runner"):
        report = await second.host.run([go()])
    await second.session.close()
    assert report.outcomes == {"done": 1} and "did not save" not in caplog.text
    assert second.steps == ["Suspended", "Finished"]
    assert second.seen == [["human", "ai", "tool", "tool"]]
    assert RUNS == {"long_sim": 2, "long_sim ended": 2, "note": 2}


async def test_on_another_checkpointer_a_thread_written_over_is_the_campaigns_when_its_agent_made_model_calls(tmp_path, caplog):
    """An agent that never suspended, left in a model call: its record has
    its model calls (its model reports them, as the fleet's does) and no
    suspension. Written over with a plain config on a checkpointer that does
    not carry the campaign's name, its thread is still the campaign's: the
    next process goes on from it, and the note, which ended there, is not
    run again."""
    answer = threading.Event()
    waiting = []

    class Paused(Scripted):
        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            with _agents.activity(AgentState.MODEL_REQUEST):
                if any(m.type == "tool" for m in messages):
                    waiting.append(1)
                    while not answer.is_set():
                        await asyncio.sleep(0.01)
                return await super()._agenerate(messages, stop, run_manager, **kwargs)

    shared = InMemorySaver()
    notes = [task_tool(note)]
    script = calls_then_answer(("note", {"text": "hi"}))
    first = await allocation(FileStore(tmp_path, fsync=False), script, notes, model=Paused, saver=shared)
    await first.host.start()
    first.host.submit(go())
    await until(lambda: waiting)  # in the model call after the note
    await first.host.stop(leave=True)
    answer.set()
    await end(first)
    record = await first.campaign.record("a")
    assert (record.status, record.suspensions, record.model_calls) == ("queued", 0, 2)
    thread = {"configurable": {"thread_id": "a"}}
    await first.graph.aupdate_state(thread, {"messages": [HumanMessage("a note added by hand")]})

    second = await allocation(FileStore(tmp_path, fsync=False), script, notes, saver=shared)
    with caplog.at_level("WARNING", logger="flowgentic.langgraph.runner"):
        report = await second.host.run([go()])
    await second.session.close()
    assert report.outcomes == {"done": 1} and "names no campaign" in caplog.text
    assert RUNS == {"note": 1}


def outside(saver):
    """A graph run outside any campaign: it answers at once."""

    async def answer(state: MessagesState):
        return {"messages": [AIMessage("the outside run's answer")]}

    graph = StateGraph(MessagesState)
    graph.add_node("answer", answer)
    graph.add_edge(START, "answer")
    return graph.compile(checkpointer=saver)


@pytest.mark.parametrize("kind", ["kv", "memory"])
async def test_a_thread_made_again_outside_the_campaign(tmp_path, caplog, kind):
    """The agent suspends and its allocation leaves; then a run outside the
    campaign deletes the agent's thread and makes it again, to its end, on
    the campaign's checkpointer. On ``KeyValueSaver`` the new thread names no
    campaign, as only a write over the campaign's checkpoint would: it is not
    the agent's, and the agent runs from its input. Another checkpointer
    keeps no name to tell the two apart: the campaign records the agent as
    run, so it takes the thread, and the outside run's answer, as its own."""
    store = FileStore(tmp_path, fsync=False)
    shared = InMemorySaver() if kind == "memory" else None
    SLOW["on"] = True
    first = await allocation(store, calls_then_answer(*CALLS), TOOLS, saver=shared)
    await first.host.start()
    first.host.submit(go())
    await until(suspended(first, 1))
    await first.host.stop(leave=True)
    SLOW["on"] = False
    await until(lambda: any(t.info.tool == "long_sim" for t in first.tasks))
    await first.campaign.flush()
    await first.session.close()
    thread = {"configurable": {"thread_id": "a"}}
    await first.graph.checkpointer.adelete_thread("a")
    await outside(first.graph.checkpointer).ainvoke({"messages": [HumanMessage("outside")]}, thread)
    assert CAMPAIGN_KEY not in (await first.graph.aget_state(thread)).metadata

    second = await allocation(store, calls_then_answer(*CALLS), TOOLS, saver=shared)
    with caplog.at_level("WARNING", logger="flowgentic.langgraph.runner"):
        report = await second.host.run([go()])
    await second.session.close()
    assert report.outcomes == {"done": 1}
    if kind == "kv":
        assert "did not save: deleted" in caplog.text
        assert second.seen[0] == ["human"] and len(second.seen) == 2
        assert last(second.outputs["a"]) == '{"y": 2.0} | noted hi'
    else:
        assert "names no campaign" in caplog.text
        assert second.seen == [] and last(second.outputs["a"]) == "the outside run's answer"


@pytest.mark.parametrize("kind", ["kv", "memory"])
async def test_an_agent_left_before_its_first_suspension_and_written_over(tmp_path, caplog, kind):
    """A graph agent whose model reports no model calls leaves while a task
    that does not suspend it runs: its thread is saved, but the campaign
    records nothing of it. A write with a plain config then goes over the
    thread, after the model's reply, so the run ends there. On
    ``KeyValueSaver`` the thread keeps the campaign's name: the next process
    takes it, and the agent ends as the write left it, with no model call.
    Another checkpointer keeps no name, and with no record of a run the
    thread is not the campaign's: deleted, and the agent runs again."""
    store = FileStore(tmp_path, fsync=False)
    shared = InMemorySaver() if kind == "memory" else None
    NOTE_GATE.clear()
    notes = [task_tool(note)]
    script = calls_then_answer(("note", {"text": "hi"}))
    first = await allocation(store, script, notes, saver=shared)
    await first.host.start()
    first.host.submit(go())
    await until(lambda: first.host.states.counts()[AgentState.TOOL_WAIT] == 1)
    await first.host.stop(leave=True)
    NOTE_GATE.set()
    await until(lambda: any(t.info.tool == "note" for t in first.tasks))
    await first.campaign.flush()
    await first.session.close()
    assert await first.campaign.record("a") is None
    thread = {"configurable": {"thread_id": "a"}}
    assert (await first.graph.aget_state(thread)).next == ("tools",)
    await first.graph.aupdate_state(thread, {"messages": [HumanMessage("a note added by hand")]})

    second = await allocation(store, script, notes, saver=shared)
    with caplog.at_level("WARNING", logger="flowgentic.langgraph.runner"):
        report = await second.host.run([go()])
    await second.session.close()
    assert report.outcomes == {"done": 1}
    messages = [m.content for m in second.outputs["a"]["messages"]]
    if kind == "kv":
        assert "did not save" not in caplog.text and "names no campaign" not in caplog.text
        assert second.steps == ["Finished"] and second.seen == [] and RUNS == {"note": 1}
        assert messages[-1] == "a note added by hand"
    else:
        assert "did not save: deleted" in caplog.text
        assert len(second.seen) == 2 and RUNS == {"note": 2}
        assert "a note added by hand" not in messages


def test_the_campaign_names_of_langgraph_are_exported():
    assert CAMPAIGN_KEY == "flowgentic_campaign"
    assert recall_pending.__module__ == "flowgentic.langgraph.runner"
    assert CAMPAIGNS_PENDING == PENDING_KEY  # a campaign tells a task's interrupt by it


class Frozen(FileStore):
    """A store whose puts of a thread's checkpoints stop landing once
    ``frozen`` is set: the process is killed then."""

    frozen = threading.Event()

    def put(self, key, value):
        if self.frozen.is_set() and "/state/" in key:
            return
        super().put(key, value)


@pytest.mark.parametrize(("durability", "notes"), [("exit", 2), ("sync", 1)])
async def test_a_kill_runs_again_the_tasks_after_the_last_saved_step(tmp_path, durability, notes):
    """Killed in the model call after a step that ran a task that does not
    suspend: with ``exit`` the thread was last saved at the suspension
    before, so the next process makes that step again, with new task ids,
    and its task runs again; with ``sync`` each step was saved, and it does
    not."""
    Frozen.frozen.clear()
    gate = threading.Event()

    def turns(messages):
        made = sum(1 for m in messages if m.type == "ai")
        if made < len(CALLS):
            name, args = CALLS[made]
            return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"call-{made}"}])
        return AIMessage(" | ".join(str(m.content) for m in messages if m.type == "tool"))

    def script(messages):
        if sum(1 for m in messages if m.type == "ai") == 2 and not gate.is_set():
            Frozen.frozen.set()  # killed here
            gate.wait(5)
        return turns(messages)

    first = await allocation(Frozen(tmp_path, fsync=False), script, TOOLS, durability=durability)
    await first.host.start()
    first.host.submit(go())
    await until(Frozen.frozen.is_set)
    await first.campaign.flush()
    await first.host.stop(leave=True)
    gate.set()
    await end(first)
    Frozen.frozen.clear()
    second = await allocation(FileStore(tmp_path, fsync=False), turns, TOOLS, durability=durability)
    report = await second.host.run([go()])
    await second.session.close()
    assert report.outcomes == {"done": 1}
    assert RUNS["note"] == notes and RUNS["long_sim"] == 1


@pytest.mark.parametrize("saver", [InMemorySaver, Undeletable])
async def test_discard_deletes_the_thread_of_an_agent_that_starts_again(saver):
    """An agent reopened to start again (``AgentRecord.restart``) starts on a
    new thread: the host has the runner delete its old one. A checkpointer
    that cannot delete threads fails it rather than start it on the old."""
    graph = react_graph(Scripted(script=calls_then_answer()), [], saver())
    thread = {"configurable": {"thread_id": "a"}}
    await graph.aupdate_state(thread, {"messages": [HumanMessage("an old run")]})
    runner = GraphRunner(graph)
    if saver is Undeletable:
        with pytest.raises(RuntimeError, match="cannot delete its thread"):
            await runner.discard("a")
        return
    await runner.discard("a")
    assert (await graph.aget_state(thread)).created_at is None
    await GraphRunner(react_graph(Scripted(script=calls_then_answer()), [])).discard("a")


# --- answers to a graph's questions ---------------------------------------------------


@tool
def ask_twice(question: str) -> str:
    """Ask a human, then ask again."""
    count("ask twice")
    first = interrupt({"question": question})
    second = interrupt({"question": f"surely {question}"})
    return f"{first['decision']} then {second['decision']} ({second['note']})"


async def held(store, script, inline, tools=(), **kwargs):
    """A holder of the campaign ``g`` with an allocation's host of its own."""
    made = await allocation(store, script, tools, inline=inline, **kwargs)
    made.holder = Holder(made.campaign, made.host, every=3600.0)
    return made


async def asked(campaign, n):
    """The ``n`` escalations of agent ``a``, interrupted: (id, interrupt id)."""
    record = await campaign.record("a")
    assert record.status == "interrupted"
    out = [(esc, stop.id) for esc, stop in record.escalations()]
    assert len(out) == n
    return out


async def answer(made, call_id, decision="approved", note=""):
    key = await made.campaign.send(
        "answer", actor="ana", agent="a", call_id=call_id, decision=decision, note=note
    )
    await made.holder.poll()
    (entry,) = [e for e in await made.campaign.log(0, 10_000) if e.detail.get("command") == key]
    return entry


class Reopens(FileStore):
    """A store that keeps the record of agent ``a`` that its reopen wrote:
    the host may run the agent before a test reads the record."""

    reopened = None

    def put(self, key, value):
        if self.reopened is None and key.endswith("/agents/a") and isinstance(value, dict) and value.get("reopened"):
            self.reopened = value
        super().put(key, value)


async def test_a_graph_agent_answered_in_the_next_process_resumes_its_thread(tmp_path):
    """A graph's question (``interrupt()`` in a tool) is an escalation, by the
    interrupt's id. Answered in the next process, the agent resumes the thread
    its checkpointer kept, rather than start again: ``interrupt()`` returns
    the decision, and the model is asked only for the answer."""
    script = calls_then_answer(("ask_a_human", {"question": "go on?"}))
    first = await held(FileStore(tmp_path, fsync=False), script, [ask_a_human])
    async with first.holder:
        await first.campaign.send("add", actor="h", agents=[{"id": "a", "input": {"messages": [("user", "go")]}}])
        await first.holder.poll()
        await first.holder.idle()
    await first.session.close()
    ((esc, call_id),) = await asked(first.campaign, 1)
    assert esc == f"a:0:{call_id}"
    (entry,) = [e for e in await first.campaign.log(0, 10_000) if e.kind == "escalation"]
    assert entry.detail == {"escalation": esc, "call_id": call_id, "tool": "", "request": {"question": "go on?"}}

    store = Reopens(tmp_path, fsync=False)
    second = await held(store, script, [ask_a_human])
    async with second.holder:
        decided = await answer(second, call_id, note="carefully")
        assert decided.detail["escalation"] == esc and decided.detail["reopened"] is True
        await second.holder.idle()
    reopened = store.reopened
    assert (reopened["status"], reopened["restart"]) == ("queued", False)
    assert reopened["answers"] == {call_id: {"decision": "approved", "note": "carefully"}}
    await second.session.close()
    record = await second.campaign.record("a")
    assert record.status == "done" and record.answers == {} and record.decisions == {}
    assert "approved" in last(record.output) and "carefully" in last(record.output)
    assert second.seen == [["human", "ai", "tool"]]  # its thread, with the answer
    assert RUNS == {"ask": 2}  # the node that asked runs again, and takes it


async def test_two_questions_of_one_turn_are_answered_each_by_its_id(tmp_path):
    """A reply that asks two questions at once stops on two interrupts: the
    agent goes on once both are decided, here one in each process, and each
    question's ``interrupt()`` returns its own decision."""
    script = calls_then_answer(("ask_a_human", {"question": "one?"}), ("ask_a_human", {"question": "two?"}))
    first = await held(FileStore(tmp_path, fsync=False), script, [ask_a_human])
    async with first.holder:
        await first.campaign.add([go()])
        await first.holder.resume_agents()
        await first.holder.idle()
        (one, _), (two, _) = asked_ = await asked(first.campaign, 2)
        requests = {s.id: s.value["question"] for _, s in (await first.campaign.record("a")).escalations()}
        by_question = {q: i for i, q in requests.items()}
        waiting = await answer(first, by_question["two?"], "denied", "no")
        assert waiting.detail["reopened"] is False
        assert waiting.detail["waiting_for"] == [e for e, i in asked_ if i == by_question["one?"]]
    await first.session.close()

    second = await held(FileStore(tmp_path, fsync=False), script, [ask_a_human])
    async with second.holder:
        assert (await answer(second, by_question["one?"])).detail["reopened"] is True
        await second.holder.idle()
    await second.session.close()
    record = await second.campaign.record("a")
    assert record.status == "done"
    results = [m.content for m in record.output["messages"] if m.type == "tool"]
    assert len(results) == 2
    assert "approved" in results[0] and "denied" in results[1] and "no" in results[1]
    assert second.seen == [["human", "ai", "tool", "tool"]]


async def test_a_tool_that_asks_twice_is_answered_twice(tmp_path):
    """A tool that asks again once answered stops its agent on a new
    interrupt, with an id of its own: a second escalation."""
    script = calls_then_answer(("ask_twice", {"question": "go on?"}))
    made = await held(FileStore(tmp_path, fsync=False), script, [ask_twice])
    async with made.holder:
        await made.campaign.add([go()])
        await made.holder.resume_agents()
        await made.holder.idle()
        ((_, first),) = await asked(made.campaign, 1)
        assert (await answer(made, first)).detail["reopened"] is True
        await made.holder.idle()
        ((_, second),) = await asked(made.campaign, 1)
        assert second != first
        assert (await answer(made, second, "denied", "too late")).detail["reopened"] is True
        await made.holder.idle()
    await made.session.close()
    record = await made.campaign.record("a")
    assert record.status == "done"
    assert last(record.output) == "approved then denied (too late)"
    assert RUNS == {"ask twice": 3} and made.seen == [["human"], ["human", "ai", "tool"]]


class DiesAtSecondAsk:
    """A store whose process is killed as it records agent ``a`` interrupted
    the second time: neither that record nor any write after it lands."""

    def __init__(self, store):
        self.inner, self.dead, self.asks = store, False, 0

    def _lands(self, key, value=None):
        if key.endswith("/agents/a") and isinstance(value, dict) and value.get("status") == "interrupted":
            self.asks += 1
            self.dead = self.dead or self.asks == 2
        return not self.dead

    def get(self, key, default=None):
        return self.inner.get(key, default)

    def put(self, key, value):
        if self._lands(key, value):
            self.inner.put(key, value)

    def delete(self, key):
        if self._lands(key):
            self.inner.delete(key)

    def contains(self, key):
        return self.inner.contains(key)

    def keys(self, prefix=""):
        return self.inner.keys(prefix)


async def test_a_second_question_asked_as_the_process_is_killed_waits_for_its_own_answer(tmp_path):
    """A tool that asks again once answered, and the process killed after its
    thread kept the second question, before the record did: the record still
    holds the first answer, and the next process resumes the thread with it.
    The second question has an id of its own, so the first answer does not
    decide it: the agent stops on it again."""
    inner = FileStore(tmp_path, fsync=False)
    script = calls_then_answer(("ask_twice", {"question": "go on?"}))
    first = await held(DiesAtSecondAsk(inner), script, [ask_twice])
    async with first.holder:
        await first.campaign.add([go()])
        await first.holder.resume_agents()
        await first.holder.idle()
        ((_, asked_first),) = await asked(first.campaign, 1)
        await answer(first, asked_first, "approved", "first answer")
        await first.holder.idle()  # it asks again, and is killed
    await first.session.close()
    assert first.campaign.backend.dead
    record = await Campaign(inner, "g").record("a")
    assert record.status == "queued" and list(record.answers) == [asked_first]

    second = await held(inner, script, [ask_twice])
    await second.holder.start(take_over=True)  # the killed holder's lease is still live
    try:
        await second.holder.resume_agents()
        await second.holder.idle()
        ((_, asked_again),) = await asked(second.campaign, 1)
        assert asked_again != asked_first
        assert (await answer(second, asked_again, "denied", "not twice")).detail["reopened"] is True
        await second.holder.idle()
    finally:
        await second.holder.stop()
    await second.session.close()
    record = await second.campaign.record("a")
    assert record.status == "done"
    assert last(record.output) == "approved then denied (not twice)"


@tool
async def ask_at_once(question: str) -> str:
    """Ask a human, from a coroutine."""
    count("ask")
    return interrupt({"question": question})


async def test_a_tool_node_asks_a_replys_questions_one_at_a_time(tmp_path):
    """LangGraph's ``ToolNode`` runs a reply's calls in one task, so its
    questions stop the agent one at a time, each an escalation with an id of
    its own, and LangGraph gives the task's answers to its ``interrupt()``
    calls in the order they come. Coroutine tools that ask at once come in
    the reply's order, run after run, so each call's result has its own
    decision. (Sync tools run in threads, in an order that can change.)"""
    script = calls_then_answer(("ask_at_once", {"question": "one?"}), ("ask_at_once", {"question": "two?"}))
    made = await held(FileStore(tmp_path, fsync=False), script, [ask_at_once], build=with_a_tool_node)
    decide = {"one?": ("denied", "no to one"), "two?": ("approved", "yes to two")}
    seen = []
    async with made.holder:
        await made.campaign.add([go()])
        await made.holder.resume_agents()
        await made.holder.idle()
        while (record := await made.campaign.record("a")).status == "interrupted":
            ((esc, stop),) = record.escalations()
            seen.append((esc, stop.value["question"]))
            assert (await answer(made, stop.id, *decide[stop.value["question"]])).detail["reopened"] is True
            await made.holder.idle()
    await made.session.close()
    assert [q for _, q in seen] == ["one?", "two?"]
    assert seen[0][0] != seen[1][0]
    assert record.status == "done"
    results = [m.content for m in record.output["messages"] if m.type == "tool"]
    assert len(results) == 2
    assert "denied" in results[0] and "no to one" in results[0]
    assert "approved" in results[1] and "yes to two" in results[1]


async def test_a_graph_agent_answered_whose_thread_is_gone_fails(tmp_path):
    """Answers resume a kept thread: an agent whose thread is gone cannot go
    on with them, and fails, rather than start again without them."""
    script = calls_then_answer(("ask_a_human", {"question": "go on?"}))
    made = await held(FileStore(tmp_path, fsync=False), script, [ask_a_human])
    async with made.holder:
        await made.campaign.add([go()])
        await made.holder.resume_agents()
        await made.holder.idle()
        ((_, call_id),) = await asked(made.campaign, 1)
        await made.graph.checkpointer.adelete_thread("a")
        await answer(made, call_id)
        await made.holder.idle()
    await made.session.close()
    record = await made.campaign.record("a")
    assert record.status == "failed"
    assert "keeps no state to resume with them" in record.error
    assert made.seen == [["human"]]


async def test_a_question_asked_beside_a_task_is_the_only_escalation(tmp_path):
    """A reply that starts a task and asks a question at once stops on both
    interrupts: only the question is an escalation. Answered in the next
    process, the agent goes on from its thread, and its task call finds the
    task's outcome in the campaign, rather than run it again."""
    script = calls_then_answer(("long_sim", {"x": 1.0}), ("ask_a_human", {"question": "go on?"}))
    tools = [task_tool(long_sim, suspend=True)]
    first = await held(FileStore(tmp_path, fsync=False), script, [ask_a_human], tools)
    async with first.holder:
        await first.campaign.add([go()])
        await first.holder.resume_agents()
        await first.holder.idle()
        await until(lambda: RUNS.get("long_sim ended") == 1)
        await first.campaign.flush()
    await first.session.close()
    ((_, call_id),) = await asked(first.campaign, 1)
    assert len((await first.campaign.record("a")).interrupts) == 2

    second = await held(FileStore(tmp_path, fsync=False), script, [ask_a_human], tools)
    async with second.holder:
        assert (await answer(second, call_id)).detail["reopened"] is True
        await second.holder.idle()
    await second.session.close()
    record = await second.campaign.record("a")
    assert record.status == "done"
    assert "y" in last(record.output) and "approved" in last(record.output)
    assert RUNS["long_sim"] == 1 and second.found == ["long_sim"]
