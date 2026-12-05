"""flowgentic.remote's ToolBridge: a ToolRuntime's tools, served over MCP to
agents that run in an engine. ``_engines.ToolEngine`` is the engine: its
turns call the tools at the agent's URL, over streamable HTTP, as Dragon's
agents do."""

import asyncio
import json
import signal
import socket
import threading

import httpx
import pytest
from _basics import FAST, LONG, RUNS, broken, count, simulate, thread_session, until
from _engines import (
    AgentSpec,
    AgentState,
    ToolEngine,
    mcp_calls,
    mcp_tools,
    session_on,
    tools_prompt,
)
from pydantic import BaseModel

from flowgentic.campaign import Campaign
from flowgentic.host import Agent, AgentHost, current_agent
from flowgentic.loop import Interrupt
from flowgentic.remote import RemoteRunner, ToolBridge
from flowgentic.store import FileStore
from flowgentic.tools import (
    ToolRuntime,
    ToolSetupError,
    agent_tool,
    mcp_tool,
    task_tool,
)
from flowgentic.tools import _key_part as key_part

GATE = threading.Event()


def slow(x: float) -> dict:
    """A simulation that runs until the test lets it end."""
    count("slow")
    GATE.wait(LONG)
    return {"y": 2 * x}


def note(text: str) -> str:
    """Note a text, as the agent that calls."""
    return f"{current_agent()} noted {text}"


async def whoami() -> str:
    """The agent that calls."""
    return f"I am {current_agent()}"


def crash(text: str) -> str:
    """A tool that raises."""
    raise RuntimeError(f"cannot take {text}")


def ask(question: str) -> str:
    """A tool that asks for a human."""
    raise Interrupt(question)


class LookupArgs(BaseModel):
    q: str


class Service:
    """A tool service's client: answers each call, keeps its keys."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict]] = []

    async def call(self, key, name, args, *, idempotent=False):
        self.calls.append((key, name, args))
        if args["q"] == "boom":
            raise RuntimeError("the service broke")
        if args["q"] == "unset":
            raise ToolSetupError("the service client has not started")
        return {"hits": [args["q"]]}


@pytest.fixture
def engine():
    return ToolEngine()


@pytest.fixture
async def session(engine, tmp_path):
    session = session_on(engine, tmp_path)
    yield session
    await session.close()


@pytest.fixture
async def tasks():
    """The session that runs the task tools: a thread pool."""
    session = await thread_session()
    yield session
    await session.close()


@pytest.fixture
def gate():
    GATE.clear()
    yield GATE
    GATE.set()  # whatever the test did: no thread waits on


def bridged(session, runtime, tools, *, bridge_kwargs=None, **runner_kwargs):
    """A runner whose agents' specs name their URLs on a bridge of ``tools``,
    and the bridge."""
    made: list[ToolBridge] = []

    def spec(agent):
        return AgentSpec(agent_id=agent.id, role="a test agent", mcp_servers=[made[0].server(agent.id)])

    runner = RemoteRunner(session, spec, **runner_kwargs)
    made.append(ToolBridge(runtime, tools, runner=runner, **(bridge_kwargs or {})))
    return runner, made[0]


async def run_agents(runner, agents, **host_kwargs):
    outputs = {}

    def done(result, output):
        outputs[result.id] = (result, output)

    report = await AgentHost(runner, stagger=FAST, on_done=done, **host_kwargs).run(agents)
    return report, outputs


def answer(output) -> list[dict]:
    """A tools turn's results, from its answer."""
    return json.loads(output.answer)


def stats(bridge, *names) -> dict:
    counts = bridge.stats()
    return {name: counts[name] for name in names}


# --- the spec's check: a task tool, an inline tool and an error ------------------------


async def test_an_agent_in_an_engine_runs_a_task_tool_and_an_inline_tool_and_reads_an_error(engine, session, tasks):
    runtime = ToolRuntime(tasks)
    records = []
    runtime.add_listener(records.append)
    runs = dict(RUNS)
    runner, bridge = bridged(session, runtime, [task_tool(simulate), task_tool(broken), note])
    events = []
    runner.on_turn = events.append
    prompt = tools_prompt(("simulate", {"x": 1.5}), ("note", {"text": "hi"}), ("broken", {"x": 1.0}))
    async with bridge:
        report, outputs = await run_agents(runner, [Agent("a", prompt)])
        await runner.aclose()
    assert report.outcomes == {"done": 1}
    _, output = outputs["a"]
    simulated, noted, failed = answer(output)
    assert simulated == {"error": False, "text": '{"y": 3.0}'}
    # The inline tool ran in this process, on a thread, as the agent.
    assert noted == {"error": False, "text": "a noted hi"}
    # The task's error went to the model, which goes on: the turn is done.
    assert failed == {"error": True, "text": "broken failed: ValueError: no convergence at 1.0"}
    # Each task ran once, as the agent's, keyed by its turn and its call.
    assert RUNS["simulate"] == runs.get("simulate", 0) + 1
    assert RUNS["broken"] == runs.get("broken", 0) + 1
    (event,) = events
    by_tool = {r.info.tool: r for r in records}
    assert set(by_tool) == {"simulate", "broken"}
    for record in by_tool.values():
        assert record.info.agent_id == "a"
        assert record.info.key == f"a/{key_part(event.key)}/{record.info.call_id}"
    assert by_tool["simulate"].outcome == "ok" and by_tool["broken"].outcome == "error"
    assert {r.info.call_id for r in records} <= {"0", "1", "2"}
    assert stats(bridge, "calls", "ok", "errors", "task_calls", "inline_calls", "refused", "active") == {
        "calls": 3,
        "ok": 2,
        "errors": 1,
        "task_calls": 2,
        "inline_calls": 1,
        "refused": 0,
        "active": 0,
    }
    assert engine.agents == {"a": AgentState.STOPPED}


async def test_each_error_goes_to_the_model_as_an_error_result(engine, session, tasks):
    runner, bridge = bridged(session, ToolRuntime(tasks), [task_tool(simulate), crash, ask])
    prompt = tools_prompt(
        ("simulate", {"x": "not a number"}),
        ("nowhere", {}),
        ("crash", {"text": "this"}),
        ("ask", {"question": "go on?"}),
    )
    runs = RUNS.get("simulate", 0)
    async with bridge:
        report, outputs = await run_agents(runner, [Agent("a", prompt)])
        await runner.aclose()
    assert report.outcomes == {"done": 1}
    refused, unknown, crashed, asked = answer(outputs["a"][1])
    assert all(r["error"] for r in (refused, unknown, crashed, asked))
    assert refused["text"].startswith("Error: ValidationError:") and "x" in refused["text"]
    assert unknown["text"] == "Error: nowhere is not a valid tool, try one of [simulate, crash, ask]."
    assert crashed["text"].startswith("Error: RuntimeError('cannot take this')")
    assert "(Interrupt)" in asked["text"] and "cannot wait" in asked["text"]
    assert RUNS.get("simulate", 0) == runs  # arguments refused: no task
    assert stats(bridge, "calls", "ok", "errors", "task_calls", "inline_calls") == {
        "calls": 4,
        "ok": 0,
        "errors": 4,
        "task_calls": 0,
        "inline_calls": 2,
    }


async def test_mcp_tools_go_through_the_tool_service_keyed_by_the_turn(engine, session):
    service = Service()
    lookup = mcp_tool("lookup", description="Look a query up.", args_schema=LookupArgs)
    runner, bridge = bridged(session, ToolRuntime(service=service), [lookup])
    events = []
    runner.on_turn = events.append
    prompt = tools_prompt(("lookup", {"q": "x"}), ("lookup", {"q": "boom"}), ("lookup", {"q": "unset"}))
    async with bridge:
        report, outputs = await run_agents(runner, [Agent("a", prompt)])
        await runner.aclose()
    assert report.outcomes == {"done": 1}
    found, broke, unset = answer(outputs["a"][1])
    assert found == {"error": False, "text": '{"hits": ["x"]}'}
    assert broke == {"error": True, "text": "lookup failed: RuntimeError: the service broke"}
    # A runtime set up wrong cannot fail the agent: the model reads it.
    assert unset["error"] and unset["text"].startswith("lookup failed: it is set up wrong:")
    (event,) = events
    turn = key_part(event.key)
    assert sorted(key for key, _, _ in service.calls) == [f"a/{turn}/0", f"a/{turn}/1", f"a/{turn}/2"]
    assert stats(bridge, "service_calls", "ok", "errors", "setup_errors") == {
        "service_calls": 3,
        "ok": 1,
        "errors": 2,
        "setup_errors": 1,
    }


# --- one URL per agent ------------------------------------------------------------------


async def test_each_agent_calls_at_its_own_url_and_runs_as_itself(engine, session):
    runner, bridge = bridged(session, None, [whoami, note])
    ids = ["team/a b", "b", "c%d"]
    prompt = tools_prompt(("whoami", {}), ("note", {"text": "x"}))
    async with bridge:
        report, outputs = await run_agents(runner, [Agent(i, prompt) for i in ids])
        urls = {i: engine.servers[i][0].url for i in ids}
        await runner.aclose()
    assert report.outcomes == {"done": 3}
    for i in ids:
        assert answer(outputs[i][1]) == [
            {"error": False, "text": f"I am {i}"},
            {"error": False, "text": f"{i} noted x"},
        ]
        assert urls[i] == bridge.url(i)
    assert urls["team/a b"] == f"http://127.0.0.1:{bridge.port}/agents/team%2Fa%20b/mcp"
    assert urls["c%d"].endswith("/agents/c%25d/mcp")


async def test_a_call_for_an_agent_with_no_turn_in_flight_is_refused(engine, session):
    runner, bridge = bridged(session, None, [note])
    async with bridge:
        report, _ = await run_agents(runner, [Agent("a", tools_prompt(("note", {"text": "x"})))])
        await runner.aclose()
        # Its turn is over, and no agent "ghost" runs.
        late = await mcp_calls(bridge.url("a"), bridge.token, [["note", {"text": "late"}]])
        ghost = await mcp_calls(bridge.url("ghost"), bridge.token, [["note", {"text": "x"}]])
    assert report.outcomes == {"done": 1}
    assert late == [{"error": True, "text": "Error: agent 'a' has no turn in flight, so its tools cannot run now."}]
    assert ghost[0]["error"] and "'ghost' has no turn in flight" in ghost[0]["text"]
    assert stats(bridge, "calls", "refused", "errors", "inline_calls") == {
        "calls": 3,
        "refused": 2,
        "errors": 2,
        "inline_calls": 1,
    }


async def test_the_bridge_lists_its_tools_with_their_schemas(engine, session, tasks):
    runner, bridge = bridged(session, ToolRuntime(tasks), [task_tool(simulate), note])
    async with bridge:
        listed = await mcp_tools(bridge.url("a"), bridge.token)
    assert [t.name for t in listed] == ["simulate", "note"]
    simulated, noted = listed
    assert simulated.description == "Run a simulation of x."
    assert simulated.input_schema["properties"]["x"]["type"] == "number"
    assert simulated.input_schema["required"] == ["x"]
    assert noted.input_schema["properties"]["text"]["type"] == "string"


# --- security -----------------------------------------------------------------------------


async def test_a_request_without_the_bridges_token_is_refused(engine, session):
    runner, bridge = bridged(session, None, [note])
    other = ToolBridge(None, [note], runner=runner)
    assert bridge.token != other.token and len(bridge.token) >= 32
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    async with bridge:
        base = f"http://127.0.0.1:{bridge.port}"
        async with httpx.AsyncClient() as http:
            bare = await http.post(bridge.url("a"), json=body)
            wrong = await http.post(bridge.url("a"), json=body, headers={"Authorization": f"Bearer {other.token}"})
            mine = {"Authorization": f"Bearer {bridge.token}"}
            elsewhere = await http.post(f"{base}/mcp", json=body, headers=mine)
            nested = await http.post(f"{base}/agents/a/b/mcp", json=body, headers=mine)
            empty = await http.post(f"{base}/agents//mcp", json=body, headers=mine)
        with pytest.raises(Exception):  # noqa: B017  # the SDK's error for HTTP 401
            await mcp_calls(bridge.url("a"), other.token, [["note", {"text": "x"}]])
    assert bare.status_code == wrong.status_code == 401
    assert bare.headers["www-authenticate"] == "Bearer"
    assert elsewhere.status_code == nested.status_code == empty.status_code == 404
    assert bridge.stats()["unauthorized"] >= 3
    assert bridge.stats()["calls"] == 0


async def test_server_gives_the_agents_mcp_server_with_the_bridges_token(engine, session):
    runner, bridge = bridged(session, None, [note])
    with pytest.raises(RuntimeError, match="does not serve yet"):
        bridge.url("a")
    async with bridge:
        server = bridge.server("a/1", alias="app", timeout=12.0)
        default = bridge.server("b")
    assert server.url == bridge.url("a/1") and server.token == bridge.token
    assert server.alias == "app" and server.timeout == 12.0
    assert default.alias == "flowgentic"


# --- a turn sent again ----------------------------------------------------------------------


async def test_a_turn_sent_again_after_its_session_ended_takes_its_running_tasks(engine, session, tasks, gate):
    """The engine's worker dies as the turn's tasks run: the agent starts again
    from its conversation, and its turn, sent again, makes its calls again.
    Each takes the task an earlier call of the same tool and arguments
    started, identical calls one each: no task runs twice."""
    runner, bridge = bridged(session, ToolRuntime(tasks), [task_tool(slow), note])
    prompt = tools_prompt(
        ("slow", {"x": 1.0}),
        ("slow", {"x": 1.0}),
        ("slow", {"x": 2.0}),
        ("note", {"text": "x"}),
    )
    engine.cut[prompt] = 1
    runs = RUNS.get("slow", 0)
    events = []
    runner.on_turn = events.append
    async with bridge:
        host = AgentHost(runner, stagger=FAST)
        await host.start()
        future = host.submit(Agent("a", prompt))
        await until(lambda: RUNS.get("slow", 0) == runs + 3)
        engine.cut_gate.set()  # the worker dies: the calls go
        await until(lambda: bridge.stats()["matched"] == 3)
        gate.set()
        result, output = await future
        await host.stop()
        await runner.aclose()
    assert result.status == "done"
    assert RUNS["slow"] == runs + 3  # each task ran once
    assert answer(output) == [
        {"error": False, "text": '{"y": 2.0}'},
        {"error": False, "text": '{"y": 2.0}'},
        {"error": False, "text": '{"y": 4.0}'},
        {"error": False, "text": "a noted x"},
    ]
    assert [(e.key, e.state) for e in events] == [(events[0].key, "FAILED"), (events[0].key, "DONE")]
    assert events[1].uid == events[0].uid + "_r1"
    assert runner.stats()["restarts"] == 1
    # The note ran twice: an inline tool has no task to take.
    assert stats(bridge, "task_calls", "matched", "inline_calls") == {
        "task_calls": 6,
        "matched": 3,
        "inline_calls": 2,
    }


async def allocation(store, tmp_path, tasks, tools, *, name="c", then=None):
    """One process's campaign, engine, session, runtime, runner and bridge."""
    campaign = Campaign(store, name)
    engine = ToolEngine()
    session = session_on(engine, tmp_path)
    runtime = ToolRuntime(tasks, campaign=campaign)
    runner, bridge = bridged(session, runtime, tools, store=campaign.store, then=then)
    return campaign, engine, session, runtime, runner, bridge


async def test_a_campaigns_later_process_takes_the_outcomes_of_its_turns_tasks(tmp_path, tasks):
    """An agent leaves its process once its second turn's tasks have ended,
    before the turn has: the next process starts it from its first turn, and
    sends the second again, whose calls take the tasks' outcomes from the
    campaign rather than run them again. (A run keeps its state from its
    first turn's end on: one that leaves in its first turn starts afresh.)"""
    store = FileStore(tmp_path / "store", fsync=False)
    tools = [task_tool(simulate), task_tool(broken)]
    prompt = tools_prompt(("simulate", {"x": 2.0}), ("simulate", {"x": 2.0}), ("broken", {"x": 3.0}))
    runs = {name: RUNS.get(name, 0) for name in ("simulate", "broken")}

    def then(agent_id, record):
        return prompt if record.n == 0 else None

    campaign, engine, session, runtime, runner, bridge = await allocation(store, tmp_path, tasks, tools, then=then)
    held = engine.hold(prompt)
    async with bridge:
        host = AgentHost(runner, stagger=FAST, campaign=campaign)
        await host.start()
        future = host.submit(Agent("a", "go"))
        await until(lambda: ("a", prompt) in engine.started and bridge.stats()["ok"] + bridge.stats()["errors"] == 3)
        key = runner.turn_in_flight("a")
        assert key is not None
        report = await host.stop(leave=True)
        await runner.aclose()
    await session.close()
    assert report.outcomes == {"left": 1} and future.result()[0].status == "left" and not held.is_set()
    assert {name: RUNS[name] - runs[name] for name in runs} == {"simulate": 2, "broken": 1}
    first_epoch = campaign.epoch
    assert sorted(await campaign.task_keys(f"a/{key_part(key)}/")) == [
        f"a/{key_part(key)}/{first_epoch}.{n}" for n in range(3)
    ]

    campaign, engine, session, runtime, runner, bridge = await allocation(store, tmp_path, tasks, tools, then=then)
    events = []
    runner.on_turn = events.append
    async with bridge:
        report, outputs = await run_agents(runner, [Agent("a", "go")], campaign=campaign)
        await runner.aclose()
    await session.close()
    assert report.outcomes == {"done": 1}
    assert [e.key for e in events] == [key]
    assert answer(outputs["a"][1]) == [
        {"error": False, "text": '{"y": 4.0}'},
        {"error": False, "text": '{"y": 4.0}'},
        {"error": True, "text": "broken failed: ValueError: no convergence at 3.0"},
    ]
    # Nothing ran again: each call took a kept outcome, its own error too.
    assert {name: RUNS[name] - runs[name] for name in runs} == {"simulate": 2, "broken": 1}
    assert campaign.epoch == first_epoch + 1
    assert stats(bridge, "task_calls", "matched", "recalled") == {"task_calls": 3, "matched": 0, "recalled": 3}
    assert runtime.recalled == 3


# --- serving and stopping ---------------------------------------------------------------


async def test_stop_answers_the_calls_in_flight_with_an_error(engine, session, tasks, gate):
    runner, bridge = bridged(session, ToolRuntime(tasks), [task_tool(slow)], bridge_kwargs={"stop_timeout": 2.0})
    runs = RUNS.get("slow", 0)
    host = AgentHost(runner, stagger=FAST)
    await host.start()
    await bridge.start()
    future = host.submit(Agent("a", tools_prompt(("slow", {"x": 1.0}))))
    await until(lambda: RUNS.get("slow", 0) == runs + 1)
    assert bridge.stats()["active"] == 1
    await asyncio.wait_for(bridge.stop(), 10)
    result, output = await future
    await host.stop()
    await runner.aclose()
    assert result.status == "done"
    assert answer(output) == [{"error": True, "text": "Error: the call was cancelled: the tool bridge stopped."}]
    assert bridge.stats()["active"] == 0
    await bridge.stop()  # again: nothing more to do
    with pytest.raises(RuntimeError, match="serves once"):
        await bridge.start()


async def test_the_bridge_leaves_the_processs_signal_handlers_alone(engine, session):
    runner, bridge = bridged(session, None, [note])
    before = (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM))
    async with bridge:
        during = (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM))
    after = (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM))
    assert before == during == after


async def test_a_port_in_use_raises_and_the_bridge_names_its_host(engine, session):
    runner, bridge = bridged(session, None, [note])
    async with bridge:
        assert bridge.port is not None
        taken = ToolBridge(None, [note], runner=runner, port=bridge.port)
        with pytest.raises(OSError):
            await taken.start()
        assert taken.port is None
    anywhere = ToolBridge(None, [note], runner=runner, host="0.0.0.0")
    assert anywhere.advertise == socket.gethostname()
    named = ToolBridge(None, [note], runner=runner, advertise="fe80::1")
    async with named:
        assert named.url("a") == f"http://[fe80::1]:{named.port}/agents/a/mcp"


# --- set up wrong -------------------------------------------------------------------------


async def test_a_bridge_set_up_wrong_fails_when_it_is_made(session, tasks):
    runner = RemoteRunner(session, lambda agent: AgentSpec(agent_id=agent.id))
    lookup = mcp_tool("lookup", description="Look a query up.", args_schema=LookupArgs)
    with pytest.raises(TypeError, match="RemoteRunner"):
        ToolBridge(None, [note], runner=object())  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="needs a ToolRuntime"):
        ToolBridge(None, [task_tool(simulate)], runner=runner)
    with pytest.raises(ValueError, match="RHAPSODY session or an AsyncFlow engine"):
        ToolBridge(ToolRuntime(), [task_tool(simulate)], runner=runner)
    with pytest.raises(ValueError, match="tool service client"):
        ToolBridge(ToolRuntime(tasks), [lookup], runner=runner)
    with pytest.raises(ValueError, match="agent tool"):
        ToolBridge(ToolRuntime(tasks), [agent_tool()], runner=runner)
    with pytest.raises(ValueError, match="two tools are named 'note'"):
        ToolBridge(None, [note, note], runner=runner)
    with pytest.raises(ValueError, match="backend"):
        ToolBridge(ToolRuntime(tasks), [task_tool(simulate, backend="nowhere")], runner=runner)
    with pytest.raises(ValueError, match="port"):
        ToolBridge(None, [note], runner=runner, port=70_000)
    with pytest.raises(ValueError, match="stop_timeout"):
        ToolBridge(None, [note], runner=runner, stop_timeout=-1)
    bridge = ToolBridge(None, [note], runner=runner)
    with pytest.raises(ValueError, match="non-empty"):
        bridge.url("")
