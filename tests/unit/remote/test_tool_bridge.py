"""flowgentic.remote's ToolBridge: a ToolRuntime's tools, served over MCP to
agents that run in an engine. ``_engines.ToolEngine`` is the engine: its
turns call the tools at the agent's URL, over streamable HTTP, with its MCP
server's token and timeout. It is not Dragon's engine: it opens an MCP client
for each turn, and calls a turn's tools at once, or one at a time when a test
asks."""

import asyncio
import itertools
import json
import signal
import socket
import threading
from fractions import Fraction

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
from flowgentic.remote import _bridge
from flowgentic.remote._bridge import _PROCESS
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


DRAWS = itertools.count(1)


def draw(x: float) -> int:
    """A draw: a number no run drew before."""
    count("draw")
    return next(DRAWS)


class HeldOrder:
    """An order that admits no task until the test opens it."""

    def __init__(self) -> None:
        self.open = asyncio.Event()
        self.asked: list[str] = []

    async def admit(self, info) -> None:
        self.asked.append(info.key)
        await self.open.wait()

    def done(self, info) -> None:
        pass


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


def where() -> str:
    """The thread the tool runs on."""
    return threading.current_thread().name


def unreadable(path: str) -> dict:
    """A task that fails on a name Linux could not decode."""
    raise FileNotFoundError(f"no file {path}\udcff")


class LookupArgs(BaseModel):
    q: str


class Service:
    """A tool service's client, as ``flowgentic.tools.service`` answers: a
    repeated key joins its call, running or ended, and gets its answer; each
    call's key is kept. ``gate``, set, holds every call until it is set."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict]] = []
        self.answers: dict[str, asyncio.Future] = {}
        self.runs = 0
        self.gate: asyncio.Event | None = None

    async def call(self, key, name, args, *, idempotent=False):
        self.calls.append((key, name, args))
        if key not in self.answers:
            self.answers[key] = asyncio.ensure_future(self._run(args))
        return await asyncio.shield(self.answers[key])

    async def _run(self, args):
        self.runs += 1
        if self.gate is not None:
            await self.gate.wait()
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


def bridged(session, runtime, tools, *, bridge_kwargs=None, spec_kwargs=None, server_kwargs=None, **runner_kwargs):
    """A runner whose agents' specs name their URLs on a bridge of ``tools``,
    and the bridge."""
    made: list[ToolBridge] = []

    def spec(agent):
        servers = [made[0].server(agent.id, **(server_kwargs or {}))]
        return AgentSpec(agent_id=agent.id, role="a test agent", mcp_servers=servers, **(spec_kwargs or {}))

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
    # Out of a campaign, its calls' ids hold this process's token.
    assert {r.info.call_id for r in records} <= {f"{_PROCESS}.{n}" for n in range(3)}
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
    assert sorted(key for key, _, _ in service.calls) == [f"a/{turn}/{_PROCESS}.{n}" for n in range(3)]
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
        server = bridge.server("a/1", alias="app", timeout=12.0, max_retries=5)
        default = bridge.server("b")
        for bad in (0, -1.0, float("inf"), float("nan"), True, "5"):
            with pytest.raises(ValueError, match="timeout is a positive finite number"):
                bridge.server("b", timeout=bad)  # pyright: ignore[reportArgumentType]
    assert server.url == bridge.url("a/1") and server.token == bridge.token
    assert server.alias == "app" and server.timeout == 12.0 and server.max_retries == 5
    # Not RHAPSODY's 5 s: as long as a turn, AgentSpec.turn_timeout's default.
    assert default.alias == "flowgentic" and default.timeout == 600.0 == AgentSpec("x").turn_timeout
    longer = ToolBridge(None, [note], runner=runner, server_timeout=Fraction(3600))  # pyright: ignore[reportArgumentType]
    async with longer:
        assert longer.server("b").timeout == 3600.0 and longer.server("b", timeout=60).timeout == 60.0
        longer.server_timeout = 0  # set wrong after it was made
        with pytest.raises(ValueError, match="server_timeout is a positive finite number"):
            longer.server("b")


async def test_an_engine_that_bounds_each_call_by_its_servers_timeout_cuts_a_longer_task_short(
    engine, session, tasks, gate, tmp_path
):
    """An engine may apply ``MCPServer.timeout`` to every request, tool
    calls included, as Dragon's does: under a bridge whose ``server_timeout``
    is shorter than a task, the task's call fails the turn. The same call
    under the bridge's default holds until its task ends."""
    runner, bridge = bridged(session, ToolRuntime(tasks), [task_tool(slow)], bridge_kwargs={"server_timeout": 0.3})
    prompt = tools_prompt(("slow", {"x": 1.0}))
    async with bridge:
        host = AgentHost(runner, stagger=FAST)
        await host.start()
        result, _ = await asyncio.wait_for(host.submit(Agent("a", prompt)), LONG)
        gate.set()
        await host.stop()
        await runner.aclose()
    assert result.status == "failed" and engine.answers == []
    assert "Request 'tools/call' timed out" in str(result.error)
    assert engine.servers["a"][0].timeout == 0.3

    gate.clear()
    engine = ToolEngine()
    later = session_on(engine, tmp_path / "later")
    runner, bridge = bridged(later, ToolRuntime(tasks), [task_tool(slow)])
    async with bridge:
        host = AgentHost(runner, stagger=FAST)
        await host.start()
        future = host.submit(Agent("a", prompt))
        await asyncio.sleep(0.6)  # twice the short timeout
        gate.set()
        result, output = await asyncio.wait_for(future, LONG)
        await host.stop()
        await runner.aclose()
    await later.close()
    assert result.status == "done" and answer(output) == [{"error": False, "text": '{"y": 2.0}'}]
    assert engine.servers["a"][0].timeout == bridge.server_timeout == 600.0


# --- a turn sent again ----------------------------------------------------------------------


@pytest.mark.parametrize("tasks_are", ["running", "ended"])
async def test_a_turn_sent_again_after_its_session_ended_takes_its_tasks(engine, session, tasks, gate, tasks_are):
    """The engine's worker dies as the turn's tasks run, or once they have
    ended: the agent starts again from its conversation, and its turn, sent
    again, makes its calls again. Each takes the task an earlier call of the
    same tool and arguments started, identical calls one each: no task runs
    twice."""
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
        if tasks_are == "ended":
            gate.set()
            await until(lambda: bridge.stats()["ok"] == 4)  # every call returned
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


async def test_the_end_of_a_send_cancels_its_calls_that_the_engine_left_open(engine, session, tasks, gate):
    """An engine whose worker died may leave its requests open: the send's end
    cancels its calls, which answer with an error no turn reads, and the turn
    sent again takes their tasks."""
    runner, bridge = bridged(session, ToolRuntime(tasks), [task_tool(slow)])
    prompt = tools_prompt(("slow", {"x": 1.0}))
    engine.cut_open[prompt] = 1
    runs = RUNS.get("slow", 0)
    async with bridge:
        host = AgentHost(runner, stagger=FAST)
        await host.start()
        future = host.submit(Agent("a", prompt))
        await until(lambda: RUNS.get("slow", 0) == runs + 1)
        engine.cut_gate.set()
        await until(lambda: engine.left_open)
        (left_open,) = engine.left_open
        assert await asyncio.wait_for(left_open, LONG) == [
            {"error": True, "text": "Error: the call was cancelled: its turn is over."}
        ]
        await until(lambda: bridge.stats()["matched"] == 1)
        gate.set()
        result, output = await future
        await host.stop()
        await runner.aclose()
    assert result.status == "done"
    assert answer(output) == [{"error": False, "text": '{"y": 2.0}'}]
    assert RUNS["slow"] == runs + 1
    assert bridge.stats()["active"] == 0


async def test_a_turn_that_times_out_fails_its_agent_and_its_admitted_task_runs_on(engine, session, tasks, gate):
    """An engine fails a turn that takes longer than its spec's turn_timeout,
    and may leave its requests open: the agent fails, its calls answer with an
    error no turn reads, and a task its order admitted runs on to its end, as
    the agent's."""
    runtime = ToolRuntime(tasks)
    records = []
    runtime.add_listener(records.append)
    runner, bridge = bridged(session, runtime, [task_tool(slow)], spec_kwargs={"turn_timeout": 0.5})
    prompt = tools_prompt(("slow", {"x": 1.0}))
    runs = RUNS.get("slow", 0)
    async with bridge:
        host = AgentHost(runner, stagger=FAST)
        await host.start()
        future = host.submit(Agent("a", prompt))
        result, _ = await asyncio.wait_for(future, LONG)
        (left_open,) = engine.left_open
        assert await asyncio.wait_for(left_open, LONG) == [
            {"error": True, "text": "Error: the call was cancelled: its turn is over."}
        ]
        assert RUNS["slow"] == runs + 1 and not records
        gate.set()
        await until(lambda: records)
        await host.stop()
        await runner.aclose()
    assert result.status == "failed"
    assert "turn_timeout" in str(result.error)
    (record,) = records
    assert (record.info.tool, record.info.agent_id, record.outcome) == ("slow", "a", "ok")
    assert RUNS["slow"] == runs + 1
    assert bridge.stats()["active"] == 0


async def test_mcp_calls_of_a_turn_sent_again_take_the_services_calls(engine, session):
    """The tool service answers a repeated key from its call, running or
    ended: a turn sent again repeats its MCP calls' keys, by tool and
    arguments, so that no tool runs twice."""
    service = Service()
    service.gate = asyncio.Event()
    lookup = mcp_tool("lookup", description="Look a query up.", args_schema=LookupArgs)
    runner, bridge = bridged(session, ToolRuntime(service=service), [lookup])
    prompt = tools_prompt(("lookup", {"q": "x"}), ("lookup", {"q": "y"}))
    engine.cut[prompt] = 1
    async with bridge:
        host = AgentHost(runner, stagger=FAST)
        await host.start()
        future = host.submit(Agent("a", prompt))
        await until(lambda: service.runs == 2)
        engine.cut_gate.set()
        await until(lambda: bridge.stats()["matched"] == 2)
        service.gate.set()
        result, output = await future
        await host.stop()
        await runner.aclose()
    assert result.status == "done"
    assert answer(output) == [
        {"error": False, "text": '{"hits": ["x"]}'},
        {"error": False, "text": '{"hits": ["y"]}'},
    ]
    assert service.runs == 2
    by_query = {}
    for key, _, args in service.calls:
        by_query.setdefault(args["q"], set()).add(key)
    assert all(len(keys) == 1 for keys in by_query.values())  # each sent twice, one key


@pytest.mark.parametrize("first", ["this send", "an earlier send"])
@pytest.mark.parametrize("tool", ["task", "task not admitted", "mcp"])
async def test_a_call_made_again_in_its_send_after_its_client_gave_up_takes_its_task(
    engine, session, tasks, gate, tool, first
):
    """An engine's MCP client may give up on a call that takes longer than its
    timeout, and its model make the call again, with the same tool and
    arguments, in the same turn: the call made again takes the task, or the
    tool service call, that the first one made or took from an earlier send,
    rather than run it again. A task its order had not admitted is withdrawn
    when the first call goes, and runs once, for the call made again."""
    service = Service()
    service.gate = asyncio.Event()
    order = HeldOrder()
    if tool != "task not admitted":
        order.open.set()
    lookup = mcp_tool("lookup", description="Look a query up.", args_schema=LookupArgs)
    runner, bridge = bridged(session, ToolRuntime(tasks, service, order=order), [task_tool(slow), lookup])
    if tool == "mcp":
        call, text = ("lookup", {"q": "x"}), '{"hits": ["x"]}'
    else:
        call, text = ("slow", {"x": 1.0}), '{"y": 2.0}'
    prompt = tools_prompt()  # a turn the test holds, and calls for
    held = engine.hold(prompt)
    if first == "an earlier send":
        engine.cut[prompt] = 1  # the first send ends its session, then a second holds
    runs = RUNS.get("slow", 0)
    started = {  # the first call's task, or its service call, has started, or waits on its order
        "task": lambda: RUNS.get("slow", 0) == runs + 1,
        "task not admitted": lambda: len(order.asked) == 1,
        "mcp": lambda: service.runs == 1,
    }[tool]
    matched = 1 if first == "this send" else 2
    async with bridge:
        host = AgentHost(runner, stagger=FAST)
        await host.start()
        future = host.submit(Agent("a", prompt))
        try:
            url = bridge.url("a")
            if first == "an earlier send":
                await until(lambda: ("a", prompt) in engine.started)
                earlier = asyncio.ensure_future(mcp_calls(url, bridge.token, [call]))
                await until(started)
                engine.cut_gate.set()
                assert await asyncio.wait_for(earlier, LONG) == [
                    {"error": True, "text": "Error: the call was cancelled: its turn is over."}
                ]
            await until(lambda: ("a", prompt) in engine.gated)
            with pytest.raises(Exception) as gave_up:
                await mcp_calls(url, bridge.token, [call], timeout=0.3)
            assert "timed out" in repr(gave_up.value)
            await until(lambda: bridge.stats()["dropped"] == 1)
            again = asyncio.ensure_future(mcp_calls(url, bridge.token, [call]))
            await until(lambda: bridge.stats()["matched"] == matched)
            order.open.set()
            gate.set()
            service.gate.set()
            assert await asyncio.wait_for(again, LONG) == [{"error": False, "text": text}]
        finally:  # whether it failed or not, nothing waits on
            order.open.set()
            gate.set()
            service.gate.set()
            held.set()
        result, _ = await asyncio.wait_for(future, LONG)
        await host.stop()
        await runner.aclose()
    assert result.status == "done"
    if tool == "mcp":
        assert RUNS.get("slow", 0) == runs and service.runs == 1
        assert len({key for key, _, _ in service.calls}) == 1  # called again, one key
    else:
        assert RUNS["slow"] == runs + 1 and service.runs == 0


class UnwritableStore(FileStore):
    """A store that cannot write."""

    def put(self, key, value):
        raise OSError("the disk is full")


async def test_a_turn_whose_state_cannot_be_saved_leaves_none_of_its_calls(engine, session, tasks, tmp_path):
    """A turn ends, but its agent's state cannot be saved: the agent fails,
    its state not kept, and the runner and the bridge forget that turn's
    sends and calls, not the next turn's."""
    new_process()
    store = UnwritableStore(tmp_path / "store", fsync=False)
    runner, bridge = bridged(session, ToolRuntime(tasks), [task_tool(simulate)], store=store)
    async with bridge:
        report, _ = await run_agents(runner, [Agent("a", tools_prompt(("simulate", {"x": 1.0})))])
        await runner.aclose()
    assert report.outcomes == {"failed": 1} and bridge.stats()["task_calls"] == 1
    assert _bridge._TURNS == {} and runner._sends == {}


@pytest.mark.parametrize("again_on", ["the same session", "a new session"])
async def test_a_turn_sent_again_in_a_later_run_in_this_process_takes_its_calls_by_tool_and_arguments(
    tmp_path, tasks, again_on
):
    """An agent leaves while its turn's calls have returned, then runs again in
    the same process, through the same RHAPSODY session or a new one, whose
    first send of the turn has the first send's uid again. Its turn, sent
    again, makes the same calls in the other order: each call takes its own
    earlier call's task or answer, by tool and arguments, not by number."""
    store = FileStore(tmp_path / "store", fsync=False)
    campaign = Campaign(store, "c")
    service = Service()
    lookup = mcp_tool("lookup", description="Look a query up.", args_schema=LookupArgs)
    runtime = ToolRuntime(tasks, service, campaign=campaign)
    tools = [task_tool(simulate), lookup]
    prompt = tools_prompt(
        ("simulate", {"x": 1.0}),
        ("simulate", {"x": 2.0}),
        ("lookup", {"q": "x"}),
        ("lookup", {"q": "y"}),
    )

    def then(agent_id, record):
        return prompt if record.n == 0 else None

    engine = ToolEngine()
    engine.one_by_one[prompt] = 1  # in order, then in the reverse order
    session = session_on(engine, tmp_path / "1")
    runner, bridge = bridged(session, runtime, tools, store=campaign.store, then=then)
    held = engine.hold(prompt)
    runs = RUNS.get("simulate", 0)
    again, outputs = bridge, {}  # the bridge that serves the turn sent again
    async with bridge:
        host = AgentHost(runner, stagger=FAST, campaign=campaign)
        await host.start()
        host.submit(Agent("a", "go"))
        await until(lambda: ("a", prompt) in engine.gated)
        assert bridge.stats()["ok"] == 4
        report = await host.stop(leave=True)
        assert report.outcomes == {"left": 1} and not held.is_set()
        del engine.gates[prompt]
        if again_on == "the same session":
            report, outputs = await run_agents(runner, [Agent("a", "go")], campaign=campaign)
        await runner.aclose()
    if again_on == "a new session":
        engine = ToolEngine()
        engine.one_by_one[prompt] = 0  # in the reverse order
        later = session_on(engine, tmp_path / "2")
        runner, again = bridged(later, runtime, tools, store=campaign.store, then=then)
        async with again:
            report, outputs = await run_agents(runner, [Agent("a", "go")], campaign=campaign)
            await runner.aclose()
        await later.close()
    await session.close()
    assert report.outcomes == {"done": 1}
    assert answer(outputs["a"][1]) == [
        {"error": False, "text": '{"y": 2.0}'},
        {"error": False, "text": '{"y": 4.0}'},
        {"error": False, "text": '{"hits": ["x"]}'},
        {"error": False, "text": '{"hits": ["y"]}'},
    ]
    assert RUNS["simulate"] == runs + 2 and service.runs == 2
    assert again.stats()["matched"] == 4


async def test_a_campaigns_host_keeps_a_runtime_without_one_apart_across_processes(tmp_path):
    """The host records the agent in a campaign; the runtime has none. The
    turn's key is the same in the next process, and the tool service
    outlives both: each process's calls have keys of their own, so that the
    service answers each from its own call."""
    store = FileStore(tmp_path / "store", fsync=False)
    service = Service()
    lookup = mcp_tool("lookup", description="Look a query up.", args_schema=LookupArgs)
    prompt = tools_prompt(("lookup", {"q": "x"}), ("lookup", {"q": "y"}))

    def then(agent_id, record):
        return prompt if record.n == 0 else None

    def process(reverse):
        new_process()
        campaign = Campaign(store, "c")
        engine = ToolEngine()
        engine.one_by_one[prompt] = 0 if reverse else 1
        session = session_on(engine, tmp_path)
        runner, bridge = bridged(session, ToolRuntime(service=service), [lookup], store=campaign.store, then=then)
        return campaign, engine, session, runner, bridge

    campaign, engine, session, runner, bridge = process(reverse=False)
    engine.hold(prompt)
    async with bridge:
        host = AgentHost(runner, stagger=FAST, campaign=campaign)
        await host.start()
        host.submit(Agent("a", "go"))
        await until(lambda: ("a", prompt) in engine.gated)
        assert bridge.stats()["ok"] == 2
        await host.stop(leave=True)
        await runner.aclose()
    await session.close()
    first = {key for key, _, _ in service.calls}
    assert {key.rsplit("/", 1)[1] for key in first} == {f"{campaign.epoch}.0", f"{campaign.epoch}.1"}

    campaign, engine, session, runner, bridge = process(reverse=True)
    async with bridge:
        report, outputs = await run_agents(runner, [Agent("a", "go")], campaign=campaign)
        await runner.aclose()
    await session.close()
    assert report.outcomes == {"done": 1}
    assert answer(outputs["a"][1]) == [
        {"error": False, "text": '{"hits": ["x"]}'},
        {"error": False, "text": '{"hits": ["y"]}'},
    ]
    later = {key for key, _, _ in service.calls} - first
    assert {key.rsplit("/", 1)[1] for key in later} == {f"{campaign.epoch}.0", f"{campaign.epoch}.1"}
    assert service.runs == 4  # no campaign keeps them: they ran again


def new_process() -> None:
    """What a new process starts without: the turns' calls this one made."""
    _bridge._TURNS.clear()


async def allocation(store, tmp_path, tasks, tools, *, name="c", then=None):
    """One process's campaign, engine, session, runtime, runner and bridge."""
    new_process()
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
        await until(lambda: ("a", prompt) in engine.gated)
        assert bridge.stats()["ok"] + bridge.stats()["errors"] == 3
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


@pytest.mark.parametrize("cut_in", ["the listing", "the read back"])
async def test_a_call_cut_while_it_reads_the_campaign_leaves_its_kept_outcome_for_the_next_send(
    tmp_path, tasks, cut_in
):
    """In a campaign's later process, the engine's worker dies while the
    turn's call waits on the campaign's listing, or reads back the outcome it
    takes: the call sent again still takes the outcome the campaign kept, and
    runs nothing."""
    store = FileStore(tmp_path / "store", fsync=False)
    tools = [task_tool(simulate)]
    prompt = tools_prompt(("simulate", {"x": 5.0}))

    def then(agent_id, record):
        return prompt if record.n == 0 else None

    campaign, engine, session, runtime, runner, bridge = await allocation(store, tmp_path, tasks, tools, then=then)
    engine.hold(prompt)
    async with bridge:
        host = AgentHost(runner, stagger=FAST, campaign=campaign)
        await host.start()
        host.submit(Agent("a", "go"))
        await until(lambda: ("a", prompt) in engine.gated)
        assert bridge.stats()["ok"] == 1
        await host.stop(leave=True)
        await runner.aclose()
    await session.close()

    campaign, engine, session, runtime, runner, bridge = await allocation(store, tmp_path, tasks, tools, then=then)
    reading = asyncio.Event()
    keys_of, outcome_of = campaign.task_keys, campaign.task_outcome
    reads = []

    async def slow_keys(prefix):
        if cut_in == "the listing":
            reading.set()
            await asyncio.sleep(0.3)  # a store that lists slowly
        return await keys_of(prefix)

    async def slow_outcome(key):
        reads.append(key)
        if cut_in == "the read back" and len(reads) == 2:  # the first read is the listing's
            reading.set()
            await asyncio.sleep(0.3)  # a store that reads slowly
        return await outcome_of(key)

    campaign.task_keys, campaign.task_outcome = slow_keys, slow_outcome
    engine.cut[prompt] = 1

    async def cut_while_reading():
        await reading.wait()
        engine.cut_gate.set()

    cutting = asyncio.ensure_future(cut_while_reading())
    runs = RUNS.get("simulate", 0)
    async with bridge:
        report, outputs = await run_agents(runner, [Agent("a", "go")], campaign=campaign)
        await runner.aclose()
    await session.close()
    await cutting
    assert report.outcomes == {"done": 1} and runner.stats()["restarts"] == 1
    assert answer(outputs["a"][1]) == [{"error": False, "text": '{"y": 10.0}'}]
    assert RUNS.get("simulate", 0) == runs  # the kept outcome answered it
    assert stats(bridge, "task_calls", "matched", "recalled") == {"task_calls": 2, "matched": 0, "recalled": 1}


async def test_identical_calls_in_a_campaigns_later_process_take_a_kept_task_each(tmp_path, tasks):
    """A turn's two identical calls ran two tasks, whose results differ: sent
    again in the campaign's next process, each call takes a kept task of its
    own, not the same one twice."""
    store = FileStore(tmp_path / "store", fsync=False)
    tools = [task_tool(draw)]
    prompt = tools_prompt(("draw", {"x": 1.0}), ("draw", {"x": 1.0}))

    def then(agent_id, record):
        return prompt if record.n == 0 else None

    campaign, engine, session, runtime, runner, bridge = await allocation(store, tmp_path, tasks, tools, then=then)
    engine.hold(prompt)
    async with bridge:
        host = AgentHost(runner, stagger=FAST, campaign=campaign)
        await host.start()
        host.submit(Agent("a", "go"))
        await until(lambda: ("a", prompt) in engine.gated)
        key = runner.turn_in_flight("a")
        await host.stop(leave=True)
        await runner.aclose()
    await session.close()
    assert key is not None
    kept = await campaign.task_keys(f"a/{key_part(key)}/")
    outcomes = [await campaign.task_outcome(k) for k in kept]
    drawn = {str(outcome.value) for outcome in outcomes if outcome is not None}
    assert len(drawn) == 2

    campaign, engine, session, runtime, runner, bridge = await allocation(store, tmp_path, tasks, tools, then=then)
    runs = RUNS["draw"]
    async with bridge:
        report, outputs = await run_agents(runner, [Agent("a", "go")], campaign=campaign)
        await runner.aclose()
    await session.close()
    assert report.outcomes == {"done": 1} and RUNS["draw"] == runs
    assert {call["text"] for call in answer(outputs["a"][1])} == drawn
    assert stats(bridge, "task_calls", "recalled") == {"task_calls": 2, "recalled": 2}


@pytest.mark.parametrize("fails", ["the listing", "an outcome"])
async def test_what_the_campaign_could_not_read_a_later_call_reads_again(tmp_path, tasks, fails):
    """In a campaign's later process, the campaign cannot list the turn's kept
    tasks for its first call, or read one of their outcomes: the next call
    reads again what failed, and only that, and takes its task's kept
    outcome. (A call that waited on a listing that failed runs its task.)
    Once the agent leaves again, its turn's calls keep their count, the calls
    made and the kept tasks they took, and no argument nor outcome."""
    store = FileStore(tmp_path / "store", fsync=False)
    tools = [task_tool(simulate)]
    prompt = tools_prompt(("simulate", {"x": 6.0}), ("simulate", {"x": 7.0}))

    def then(agent_id, record):
        return prompt if record.n == 0 else None

    campaign, engine, session, runtime, runner, bridge = await allocation(store, tmp_path, tasks, tools, then=then)
    engine.one_by_one[prompt] = 1  # one call at a time, in order: x=6 ends first
    engine.hold(prompt)
    async with bridge:
        host = AgentHost(runner, stagger=FAST, campaign=campaign)
        await host.start()
        host.submit(Agent("a", "go"))
        await until(lambda: ("a", prompt) in engine.gated)
        assert bridge.stats()["ok"] == 2
        await host.stop(leave=True)
        await runner.aclose()
    await session.close()
    first_epoch = campaign.epoch

    campaign, engine, session, runtime, runner, bridge = await allocation(store, tmp_path, tasks, tools, then=then)
    keys_of, outcome_of = campaign.task_keys, campaign.task_outcome
    reads = []

    async def keys_once_away(prefix):
        reads.append(prefix)
        if fails == "the listing" and len(reads) == 1:
            raise OSError("the store is away")
        return await keys_of(prefix)

    async def outcome_once_away(key):
        reads.append(key)
        if fails == "an outcome" and key.endswith(".1") and reads.count(key) == 1:
            raise OSError("the store is away")
        return await outcome_of(key)

    campaign.task_keys, campaign.task_outcome = keys_once_away, outcome_once_away
    engine.one_by_one[prompt] = 1
    engine.hold(prompt)
    runs = RUNS.get("simulate", 0)
    async with bridge:
        host = AgentHost(runner, stagger=FAST, campaign=campaign)
        await host.start()
        host.submit(Agent("a", "go"))
        await until(lambda: ("a", prompt) in engine.gated)
        key = runner.turn_in_flight("a")
        report = await host.stop(leave=True)
        await runner.aclose()
    await session.close()
    assert key is not None and report.outcomes == {"left": 1}
    prefix = f"a/{key_part(key)}/"
    x6, x7 = f"{prefix}{first_epoch}.0", f"{prefix}{first_epoch}.1"
    if fails == "the listing":
        assert RUNS.get("simulate", 0) == runs + 1  # the first call's task ran again
        assert stats(bridge, "ok", "task_calls", "recalled") == {"ok": 2, "task_calls": 2, "recalled": 1}
        # Listed twice; each outcome read once to list it, x=7's once to read it back.
        assert sorted(reads) == sorted([prefix, prefix, x6, x7, x7])
        spent = {x7}
    else:
        assert RUNS.get("simulate", 0) == runs
        assert stats(bridge, "ok", "task_calls", "recalled") == {"ok": 2, "task_calls": 2, "recalled": 2}
        # Listed once; x=7's outcome read again alone; each read back once.
        assert sorted(reads) == sorted([prefix, x6, x7, x7, x6, x7])
        spent = {x6, x7}
    calls = _bridge._TURNS["a", key]
    assert calls.count == 2 and [made.args for made in calls.made] == [
        _bridge._digest({"x": 6.0}),
        _bridge._digest({"x": 7.0}),
    ]
    assert (calls.send, calls.free, calls.kept, calls.unread, calls.reading) == (None, [], None, [], None)
    assert calls.spent == spent


# --- what a call runs as, and where -----------------------------------------------------


async def test_a_task_placed_wrong_and_an_error_utf8_cannot_carry_reach_the_model(engine, session, tasks):
    def place(info):
        if info.tool == "simulate":
            raise RuntimeError("no node for it")
        return None

    runner, bridge = bridged(session, ToolRuntime(tasks, place=place), [task_tool(simulate), task_tool(unreadable)])
    prompt = tools_prompt(("simulate", {"x": 1.0}), ("unreadable", {"path": "/data/"}))
    async with bridge:
        report, outputs = await run_agents(runner, [Agent("a", prompt)])
        await runner.aclose()
    assert report.outcomes == {"done": 1}
    placed, unread = answer(outputs["a"][1])
    assert placed["error"] and placed["text"].startswith("simulate failed: it is set up wrong:")
    assert "no node for it" in placed["text"]
    # The lone surrogate is escaped, as LoopRunner sends it.
    assert unread == {"error": True, "text": "unreadable failed: FileNotFoundError: no file /data/\\udcff"}
    assert stats(bridge, "setup_errors", "errors") == {"setup_errors": 1, "errors": 2}


async def test_a_sync_inline_tool_runs_on_the_bridges_threads_and_an_async_one_on_the_loop(engine, session):
    async def where_async() -> str:
        """The thread the tool runs on."""
        return threading.current_thread().name

    runner, bridge = bridged(session, None, [where, where_async])
    async with bridge:
        report, outputs = await run_agents(runner, [Agent("a", tools_prompt(("where", {}), ("where_async", {})))])
        await runner.aclose()
    assert report.outcomes == {"done": 1}
    on_thread, on_loop = answer(outputs["a"][1])
    assert on_thread["text"].startswith("flowgentic-bridge")
    assert on_loop["text"] == threading.current_thread().name


async def test_a_calls_spans_are_children_of_its_turns(engine, session, tasks, span_exporter):
    runner, bridge = bridged(session, ToolRuntime(tasks), [task_tool(simulate), note])
    async with bridge:
        await run_agents(runner, [Agent("a", tools_prompt(("simulate", {"x": 1.0}), ("note", {"text": "x"})))])
        await runner.aclose()
    spans = span_exporter.get_finished_spans()
    (turn,) = [s for s in spans if s.name == "flowgentic.turn"]
    tools = {s.name: s for s in spans if s.name.startswith("execute_tool ")}
    assert set(tools) == {"execute_tool simulate", "execute_tool note"}
    for span in tools.values():
        assert span.parent is not None and span.parent.span_id == turn.context.span_id


async def test_a_legacy_mcp_client_calls_as_its_urls_agent(engine, session):
    """An engine whose MCP client uses the initialize handshake, as the MCP
    SDK 1.x does, reaches its agent's tools as well."""
    runner, bridge = bridged(session, None, [whoami])
    held = engine.hold("wait")
    async with bridge:
        host = AgentHost(runner, stagger=FAST)
        await host.start()
        future = host.submit(Agent("x/y", "wait"))
        await until(lambda: runner.turn_in_flight("x/y") is not None)
        called = await mcp_calls(bridge.url("x/y"), bridge.token, [["whoami", {}]], mode="legacy")
        held.set()
        await future
        await host.stop()
        await runner.aclose()
    assert called == [{"error": False, "text": "I am x/y"}]


# --- serving and stopping ---------------------------------------------------------------


async def test_stop_answers_the_calls_in_flight_with_an_error_and_their_tasks_run_on(engine, session, tasks, gate):
    runtime = ToolRuntime(tasks)
    records = []
    runtime.add_listener(records.append)
    runner, bridge = bridged(session, runtime, [task_tool(slow)], bridge_kwargs={"stop_timeout": 2.0})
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
    gate.set()
    await until(lambda: [r.outcome for r in records] == ["ok"])  # it ran on
    await bridge.stop()  # again: nothing more to do
    with pytest.raises(RuntimeError, match="serves once"):
        await bridge.start()


async def refused(port: int) -> bool:
    try:
        _, writer = await asyncio.open_connection("127.0.0.1", port)
    except OSError:
        return True
    writer.close()
    return False


async def test_a_stop_whose_caller_is_cancelled_still_stops_the_server(engine, session):
    runner, bridge = bridged(session, None, [note])
    await bridge.start()
    port = bridge.port
    assert port is not None and not await refused(port)
    stopping = asyncio.ensure_future(bridge.stop())
    await asyncio.sleep(0)
    stopping.cancel()
    await asyncio.gather(stopping, return_exceptions=True)
    await until(lambda: bridge._serving is not None and bridge._serving.done())
    assert await refused(port)


async def test_a_start_cancelled_leaves_nothing_serving(engine, session):
    runner, bridge = bridged(session, None, [note])
    starting = asyncio.ensure_future(bridge.start())
    await asyncio.sleep(0)  # bound, and waiting for the server to start
    port = bridge.port
    assert port is not None
    starting.cancel()
    await asyncio.gather(starting, return_exceptions=True)
    assert starting.cancelled() and bridge.port is None
    await until(lambda: bridge._serving is not None and bridge._serving.done())
    assert await refused(port)
    await bridge.stop()  # nothing to do
    with pytest.raises(RuntimeError, match="serves once"):
        await bridge.start()


async def test_the_bridge_leaves_the_processs_signal_handlers_alone(engine, session):
    runner, bridge = bridged(session, None, [note])
    before = (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM))
    async with bridge:
        during = (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM))
    after = (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM))
    assert before == during == after


async def same_connection_after(bridge, idle: float) -> bool:
    """Whether a client's request after ``idle`` seconds goes on the
    connection its first request took: whether the bridge kept it open. The
    client keeps an idle connection an hour, and reconnects if the bridge
    has closed it."""
    import httpx2

    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    headers = {"Authorization": f"Bearer {bridge.token}", "Accept": "application/json, text/event-stream"}
    async with httpx2.AsyncClient(limits=httpx2.Limits(keepalive_expiry=3600.0)) as http:

        async def request() -> tuple:
            """The client's end of the connection the request went on."""
            response = await http.post(bridge.url("a"), json=body, headers=headers)
            assert response.status_code == 200
            return response.extensions["network_stream"].get_extra_info("client_addr")

        first = await request()
        await asyncio.sleep(idle)
        return await request() == first


async def test_the_bridge_keeps_an_idle_connection_open_longer_than_an_mcp_client_does(engine, session):
    """The MCP SDK's client, over httpx2, keeps an idle connection 5 s, as
    uvicorn's server does by default: a call sent as both time out can go
    out on a connection the server is closing, and the agent's MCP session
    can die with it. The bridge keeps one ``keep_alive`` seconds, 75 by
    default, so that its clients close their idle connections first: one
    idle a little longer than the client would keep it is still open, and
    the next request takes it. A shorter ``keep_alive`` closes it."""
    import httpx2

    client_keeps = httpx2.Limits().keepalive_expiry  # the MCP SDK's client's
    runner, bridge = bridged(session, None, [note])
    assert bridge.keep_alive == 75.0 > client_keeps
    short = ToolBridge(None, [note], runner=runner, keep_alive=0.2)
    async with bridge, short:
        kept, closed = await asyncio.gather(
            same_connection_after(bridge, client_keeps + 0.25),
            same_connection_after(short, 0.5),
        )
    assert kept and not closed


async def test_a_port_in_use_raises_and_the_bridge_names_its_host(engine, session):
    runner, bridge = bridged(session, None, [note])
    async with bridge:
        assert bridge.port is not None
        taken = ToolBridge(None, [note], runner=runner, port=bridge.port)
        with pytest.raises(OSError):
            await taken.start()
        assert taken.port is None
    for host in ("0.0.0.0", "", "::", "[::]", "0:0::0"):  # every address
        anywhere = ToolBridge(None, [note], runner=runner, host=host)
        assert anywhere.advertise == socket.gethostname(), host
    for host in ("10.0.0.12", "localhost", "::1"):
        assert ToolBridge(None, [note], runner=runner, host=host).advertise == host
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
    with pytest.raises(ValueError, match="server_timeout is a positive finite number"):
        ToolBridge(None, [note], runner=runner, server_timeout=0)
    for bad in (0, -1.0, float("inf"), float("nan"), True, "75"):
        with pytest.raises(ValueError, match="keep_alive is a positive finite number"):
            ToolBridge(None, [note], runner=runner, keep_alive=bad)  # pyright: ignore[reportArgumentType]
    late = ToolBridge(None, [note], runner=runner)
    late.keep_alive = 0  # set wrong after it was made
    with pytest.raises(ValueError, match="keep_alive is a positive finite number"):
        await late.start()
    assert late.port is None
    bridge = ToolBridge(None, [note], runner=runner)
    with pytest.raises(ValueError, match="non-empty"):
        bridge.url("")
    for dots in (".", ".."):
        with pytest.raises(ValueError, match="path segment"):
            bridge.url(dots)


async def test_a_bridge_on_every_ipv6_address_takes_ipv4_too(engine, session):
    if not socket.has_dualstack_ipv6():
        pytest.skip("no dual-stack IPv6 here")
    runner, bridge = bridged(session, None, [note], bridge_kwargs={"host": "::"})
    try:
        await bridge.start()
    except OSError as exc:
        pytest.skip(f"cannot listen on IPv6 here: {exc}")
    try:
        assert bridge.advertise == socket.gethostname()
        assert bridge.port is not None and not await refused(bridge.port)
    finally:
        await bridge.stop()
