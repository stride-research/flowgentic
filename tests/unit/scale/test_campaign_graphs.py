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
from importlib.metadata import version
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

from flowgentic.campaign import Campaign
from flowgentic.host import Agent, AgentHost, AgentState
from flowgentic.langgraph import GraphRunner, KeyValueSaver, bind_tools
from flowgentic.store import FileStore
from flowgentic.tools import ToolRuntime, task_tool

HERE = Path(__file__).resolve().parent
LANGGRAPH = tuple(int(part) for part in version("langgraph").split(".")[:2])

# While on, long_sim runs until its allocation ends; off, it returns at once.
SLOW = {"on": False}
GONE = threading.Event()
# While clear, note waits for it (10 s at most).
NOTE_GATE = threading.Event()
# The allocations of the current test.
OPEN = []


@pytest.fixture(autouse=True)
def fresh():
    RUNS.clear()
    SLOW["on"] = False
    GONE.clear()
    NOTE_GATE.set()
    yield
    SLOW["on"] = False
    GONE.set()
    NOTE_GATE.set()


@pytest.fixture(autouse=True)
async def stopped():
    """A test that fails with its host started stops it: a host left running
    keeps the process's collector frozen, and fails the tests after it."""
    OPEN.clear()
    yield
    SLOW["on"] = False
    GONE.set()
    NOTE_GATE.set()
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
    tasks = []
    runtime.add_listener(tasks.append)
    seen = []

    def scripted(messages):
        seen.append([m.type for m in messages])
        return script(messages)

    bound = [*bind_tools(runtime, tools), *inline]
    graph = build(model(script=scripted), bound, saver or KeyValueSaver(campaign.store))
    runner = GraphRunner(graph, **runner_kwargs)
    outputs, results = {}, {}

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
    await until(lambda: RUNS.get("long_sim ended") == 1)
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
    # LangGraph 1.1 calls the subgraph's ended tool calls again, the note's
    # too, and finds their outcomes; 1.2 does not call them.
    again = LANGGRAPH < (1, 2)
    if ends:
        assert second.runtime.stats()["recalled"] == 1 + again and second.tasks == []
        assert RUNS == {"long_sim": 1, "long_sim ended": 1, "note": 1}
    else:
        assert second.runtime.stats()["recalled"] == again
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
    assert "keeps a thread for agent a that campaign two did not save" in caplog.text
    assert second.seen[0] == ["human"] and second.outputs["a"]["messages"][0].content == "another task"
    assert RUNS["long_sim"] == 2 and RUNS["note"] == 2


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
