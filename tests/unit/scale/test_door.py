"""A campaign's front door: its MCP server, driven by the MCP SDK's in-memory
client as a harness drives it. Agents start, report, escalate and wait for a
decision, are steered with messages and limits, and every command is an event;
the resources change, and their listeners hear of it."""

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest
from _basics import FAST, ScriptedTransport, reply, tool_results
from mcp import Client, StdioServerParameters

from flowgentic.door import AGENT_URI, ESCALATIONS_URI, STATUS_URI, Door, request_approval
from flowgentic.host import AgentHost
from flowgentic.loop import LoopRunner


# --- helpers ---------------------------------------------------------------------------


async def call(client, tool, **args):
    """A tool's result, parsed; the call must succeed."""
    result = await client.call_tool(tool, args)
    assert not result.is_error, result.content[0].text
    return json.loads(result.content[0].text)


async def refused(client, tool, **args) -> str:
    """The error a tool call returns; the call must fail."""
    result = await client.call_tool(tool, args)
    assert result.is_error
    return result.content[0].text


async def until_event(client, kind, after=0, agent=None, seconds=10.0):
    """Wait, with wait_events, for an event of ``kind``; it and the last number."""
    loop = asyncio.get_running_loop()
    end = loop.time() + seconds
    while loop.time() < end:
        page = await call(client, "wait_events", after=after, timeout_s=1.0)
        for event in page["events"]:
            if event["kind"] == kind and agent in (None, event["agent"]):
                return event, page["last_event"]
        after = page["last_event"]
    raise AssertionError(f"no {kind} event")


def answers_its_inputs(messages):
    """A model that answers with the last user message, or a tool's result."""
    last = messages[-1]
    return reply(f"answer: {last['content']}")


def asks_first(messages):
    """A model that asks for approval first, then answers with the decision
    and any user message that came after it."""
    if not tool_results(messages):
        args = {"action": "submit 64 simulations", "reason": "the screen found 64 hits"}
        return reply(calls=[("c-approve", "request_approval", args)])
    said = [m["content"] for m in messages if m["role"] in ("tool", "user")][1:]
    return reply(" / ".join(said))


def door_for(model, tools=(), **host_kwargs):
    host_kwargs.setdefault("stagger", FAST)
    host_kwargs.setdefault("collector", None)
    host = AgentHost(LoopRunner(model, list(tools)), **host_kwargs)
    return Door(host, name="screen")


# --- starting agents, their status and results -----------------------------------------


async def test_a_harness_starts_agents_and_reads_their_answers():
    door = door_for(ScriptedTransport(answers_its_inputs))
    async with door, Client(door.server) as client:
        started = await call(client, "start_agents", inputs=["fold 1abc", "fold 2xyz"])
        assert started == {"started": ["agent-0", "agent-1"], "refused": []}
        await until_event(client, "agent_ended", agent="agent-1")
        await until_event(client, "agent_ended", agent="agent-0")

        status = await call(client, "status")
        assert status["campaign"] == "screen" and status["open"] is True
        assert status["agents"] == {
            "total": 2, "running": 0, "waiting_for_human": 0, "done": 2, "failed": 0, "cancelled": 0
        }
        assert status["now"] == {"queued": 0, "working": 0, "waiting": 0, "model_request": 0}
        assert status["escalations"] == []

        agent = await call(client, "get_agent", agent_id="agent-1")
        assert agent["status"] == "done" and agent["answer"] == "answer: fold 2xyz"
        assert agent["runs"] == 1 and agent["history_length"] == 2

        again = await call(client, "start_agents", inputs=["fold 3"], id_prefix="agent")
        assert again["started"] == ["agent-2"]  # ids are never reused

        events = await call(client, "wait_events", after=0, timeout_s=0)
        kinds = [(e["kind"], e["agent"], e["actor"]) for e in events["events"]]
        assert kinds[:3] == [
            ("campaign_started", None, "campaign"),
            ("agent_started", "agent-0", "harness"),
            ("agent_started", "agent-1", "harness"),
        ]
    assert door.status()["open"] is False


async def test_status_counts_live_and_queued_agents_and_slots():
    release = asyncio.Event()

    async def hold() -> str:
        """Wait for the test."""
        await release.wait()
        return "released"

    def script(messages):
        if not tool_results(messages):
            return reply(calls=[("c1", "hold", {})])
        return reply("done")

    door = door_for(ScriptedTransport(script), [hold], max_live_agents=2)
    async with door, Client(door.server) as client:
        await call(client, "start_agents", inputs=["a", "b", "c"])
        await asyncio.sleep(0.05)
        status = await call(client, "status")
        assert status["slots"] == {
            "max_live_agents": 2, "ceiling": 2, "live": 2, "suspended": 0, "resuming": 0, "waiting": 1
        }
        assert status["now"]["working"] == 2 and status["now"]["queued"] == 1
        assert status["agents"]["running"] == 3
        live = await call(client, "get_agent", agent_id="agent-0")
        queued = await call(client, "get_agent", agent_id="agent-2")
        assert (live["state"], queued["state"]) == ("working", "queued")
        release.set()
        for i in range(3):
            await until_event(client, "agent_ended", agent=f"agent-{i}")


# --- escalations -------------------------------------------------------------------------


@pytest.mark.parametrize("approve", [True, False])
async def test_an_escalation_waits_for_the_users_decision(approve):
    model = ScriptedTransport(asks_first)
    door = door_for(model, [request_approval])
    async with door, Client(door.server) as client:
        await call(client, "start_agents", inputs=["screen the library"])
        event, last = await until_event(client, "escalation")
        assert event["escalation"] == "esc-1" and event["agent"] == "agent-0"
        request = {"action": "submit 64 simulations", "reason": "the screen found 64 hits"}
        assert event["request"] == request

        # The agent holds no slot while it waits; the escalation is in the status.
        status = await call(client, "status")
        assert status["agents"]["waiting_for_human"] == 1 and status["slots"]["live"] == 0
        [pending] = status["escalations"]
        assert pending["id"] == "esc-1" and pending["status"] == "pending"
        assert pending["request"] == request and pending["tool"] == "request_approval"

        decided = await call(
            client, "decide", escalation_id="esc-1", approve=approve, note="only 32 of them"
        )
        assert decided == {
            "escalation": "esc-1",
            "decision": "approved" if approve else "denied",
            "agent": "goes on",
        }
        await until_event(client, "agent_ended", after=last)

        agent = await call(client, "get_agent", agent_id="agent-0")
        word = "Approved" if approve else "Denied"
        assert agent["status"] == "done" and agent["runs"] == 2
        assert agent["answer"] == f"{word} by the user. only 32 of them"
        [esc] = agent["escalations"]
        assert esc["status"] == ("approved" if approve else "denied")
        assert esc["decided_by"] == "harness" and esc["note"] == "only 32 of them"
        escalations = json.loads((await client.read_resource(ESCALATIONS_URI)).contents[0].text)
        assert escalations["pending"] == [] and [e["id"] for e in escalations["decided"]] == ["esc-1"]

    # The model read the decision as its call's result, after its own reply.
    last_call = model.calls[-1][0]
    assert [m["role"] for m in last_call] == ["user", "assistant", "tool"]
    assert last_call[-1]["tool_call_id"] == "c-approve"


async def test_an_agent_with_two_escalations_goes_on_once_both_are_decided():
    def script(messages):
        if not tool_results(messages):
            return reply(calls=[
                ("c1", "request_approval", {"action": "a", "reason": "r"}),
                ("c2", "note", {"text": "x"}),
                ("c3", "request_approval", {"action": "b", "reason": "r"}),
            ])
        return reply(" | ".join(m["content"] for m in tool_results(messages)))

    async def note(text: str) -> str:
        """Note something."""
        return f"noted {text}"

    model = ScriptedTransport(script)
    door = door_for(model, [request_approval, note])
    async with door, Client(door.server) as client:
        await call(client, "start_agents", inputs=["go"])
        _, last = await until_event(client, "escalation")
        await asyncio.sleep(0.05)
        status = await call(client, "status")
        assert [e["id"] for e in status["escalations"]] == ["esc-1", "esc-2"]
        first = await call(client, "decide", escalation_id="esc-2", approve=False)
        assert first == {"escalation": "esc-2", "decision": "denied", "waiting_for": ["esc-1"]}
        assert (await call(client, "get_agent", agent_id="agent-0"))["status"] == "waiting_for_human"
        await call(client, "decide", escalation_id="esc-1", approve=True)
        await until_event(client, "agent_ended", after=last)
        agent = await call(client, "get_agent", agent_id="agent-0")
    # Each call has its result, in the order of the reply's calls.
    assert agent["answer"] == "Approved by the user. | noted x | Denied by the user."
    resumed = model.calls[-1][0]
    assert [m.get("tool_call_id") for m in resumed[2:]] == ["c1", "c2", "c3"]


async def test_decisions_are_refused_for_unknown_or_decided_escalations():
    door = door_for(ScriptedTransport(asks_first), [request_approval])
    async with door, Client(door.server) as client:
        assert "no escalation 'esc-9'" in await refused(
            client, "decide", escalation_id="esc-9", approve=True
        )
        await call(client, "start_agents", inputs=["go"])
        await until_event(client, "escalation")
        await call(client, "decide", escalation_id="esc-1", approve=True)
        assert "approved already" in await refused(
            client, "decide", escalation_id="esc-1", approve=False
        )


# --- steering ------------------------------------------------------------------------------


async def test_a_message_reaches_a_live_agent_before_its_next_model_call():
    release = asyncio.Event()

    async def hold() -> str:
        """Wait for the test."""
        await release.wait()
        return "released"

    def script(messages):
        if not tool_results(messages):
            return reply(calls=[("c1", "hold", {})])
        return reply(f"answer: {messages[-1]['content']}")

    model = ScriptedTransport(script)
    door = door_for(model, [hold])
    async with door, Client(door.server) as client:
        await call(client, "start_agents", inputs=["go"])
        await asyncio.sleep(0.05)
        sent = await call(client, "message_agent", agent_id="agent-0", text="try x=2")
        assert sent == {"agent": "agent-0", "delivery": "before its next model call"}
        release.set()
        read, _ = await until_event(client, "message_read")
        assert read["count"] == 1 and read["agent"] == "agent-0"
        await until_event(client, "agent_ended")
        agent = await call(client, "get_agent", agent_id="agent-0")
    assert agent["answer"] == "answer: try x=2" and agent["runs"] == 1
    [message] = agent["messages"]
    assert message["text"] == "try x=2" and message["delivered"] is True
    assert message["by"] == "harness"


async def test_a_message_to_an_agent_that_ended_makes_it_go_on():
    model = ScriptedTransport(answers_its_inputs)
    door = door_for(model)
    async with door, Client(door.server) as client:
        await call(client, "start_agents", inputs=["fold 1abc"])
        _, last = await until_event(client, "agent_ended")
        sent = await call(client, "message_agent", agent_id="agent-0", text="now 2xyz")
        assert sent["delivery"] == "it goes on from its history"
        await until_event(client, "agent_ended", after=last)
        agent = await call(client, "get_agent", agent_id="agent-0")
        assert "no agent 'agent-7'" in await refused(
            client, "message_agent", agent_id="agent-7", text="hi"
        )
    assert agent["answer"] == "answer: now 2xyz" and agent["runs"] == 2
    # It went on from its history: the first answer, then the message.
    assert [m["content"] for m in model.calls[-1][0]] == [
        "fold 1abc", "answer: fold 1abc", "now 2xyz"
    ]


async def test_limits_change_the_live_agents_within_the_ceiling():
    release = asyncio.Event()

    async def hold() -> str:
        """Wait for the test."""
        await release.wait()
        return "released"

    def script(messages):
        if not tool_results(messages):
            return reply(calls=[("c1", "hold", {})])
        return reply("done")

    host = AgentHost(
        LoopRunner(ScriptedTransport(script), [hold]),
        max_live_agents=1, stagger=FAST, collector=None,
    )
    door = Door(host, max_live_agents_ceiling=3)
    async with door, Client(door.server) as client:
        await call(client, "start_agents", inputs=["a", "b", "c"])
        await asyncio.sleep(0.05)
        assert (await call(client, "status"))["slots"]["live"] == 1
        changed = await call(client, "set_limits", max_live_agents=3)
        assert changed == {"max_live_agents": 3, "was": 1}
        await asyncio.sleep(0.05)
        slots = (await call(client, "status"))["slots"]
        assert slots == {
            "max_live_agents": 3, "ceiling": 3, "live": 3, "suspended": 0, "resuming": 0, "waiting": 0
        }
        assert "between 1 and 3" in await refused(client, "set_limits", max_live_agents=4)
        assert "between 1 and 3" in await refused(client, "set_limits", max_live_agents=0)
        event, _ = await until_event(client, "limits_changed")
        assert (event["max_live_agents"], event["was"], event["actor"]) == (3, 1, "harness")
        release.set()
        for i in range(3):
            await until_event(client, "agent_ended", agent=f"agent-{i}")


# --- notifications, resources, the prompt ---------------------------------------------------


async def test_listeners_hear_when_the_status_and_the_escalations_change():
    door = door_for(ScriptedTransport(asks_first), [request_approval])
    async with door, Client(door.server) as client:
        uris = [STATUS_URI, ESCALATIONS_URI, AGENT_URI.format(agent_id="agent-0")]
        async with client.listen(resource_subscriptions=uris) as sub:
            await call(client, "start_agents", inputs=["go"])
            heard = set()

            async def hear():
                async for event in sub:
                    heard.add(event.uri)
                    if ESCALATIONS_URI in heard:
                        return

            await asyncio.wait_for(hear(), 5)
        assert heard == set(uris)


async def test_wait_events_returns_at_its_timeout_when_nothing_happens():
    door = door_for(ScriptedTransport(answers_its_inputs))
    async with door, Client(door.server) as client:
        last = (await call(client, "status"))["last_event"]
        loop = asyncio.get_running_loop()
        t = loop.time()
        page = await call(client, "wait_events", after=last, timeout_s=0.1)
        assert page["events"] == [] and page["last_event"] == last and page["missed"] == 0
        assert 0.05 < loop.time() - t < 2


async def test_the_resources_and_the_prompt():
    door = door_for(ScriptedTransport(answers_its_inputs))
    async with door, Client(door.server) as client:
        assert "never approve or deny one on your own" in client.instructions.lower()
        await call(client, "start_agents", inputs=["go"])
        await until_event(client, "agent_ended")
        status = json.loads((await client.read_resource(STATUS_URI)).contents[0].text)
        assert status["agents"]["done"] == 1
        agent = json.loads(
            (await client.read_resource(AGENT_URI.format(agent_id="agent-0"))).contents[0].text
        )
        assert agent["answer"] == "answer: go"
        prompt = await client.get_prompt("drive_campaign")
        assert 'campaign "screen"' in prompt.messages[0].content.text
        tools = {t.name: t for t in (await client.list_tools()).tools}
        assert set(tools) == {
            "start_agents", "status", "get_agent", "message_agent", "set_limits", "decide", "wait_events"
        }
        assert tools["status"].annotations.read_only_hint is True
        assert "never on your own" in tools["decide"].description


async def test_old_events_beyond_the_door_s_memory_are_counted_as_missed():
    host = AgentHost(LoopRunner(ScriptedTransport(answers_its_inputs)), stagger=FAST, collector=None)
    door = Door(host, max_events=3)
    async with door:
        door.start_agents(["a", "b", "c"])
        await asyncio.sleep(0.1)
        page = door.events(after=0)
        assert [e["seq"] for e in page["events"]] == [door._seq - 2, door._seq - 1, door._seq]
        assert page["missed"] == door._seq - 3


# --- the door's own life -------------------------------------------------------------------


async def test_stopping_the_door_cancels_live_agents_and_refuses_commands():
    async def hang() -> str:
        """Never return."""
        await asyncio.Event().wait()
        return ""

    def script(messages):
        return reply(calls=[("c1", "hang", {})])

    runner = LoopRunner(ScriptedTransport(script), [hang])
    door = Door(AgentHost(runner, stagger=FAST, collector=None))
    async with door, Client(door.server) as client:
        await call(client, "start_agents", inputs=["go"])
        await asyncio.sleep(0.05)
        await door.stop()
        assert door.agent("agent-0")["status"] == "cancelled"
        assert "not running" in await refused(client, "start_agents", inputs=["go"])
        assert (await call(client, "status"))["open"] is False
    assert runner.inbox is None  # the door gave it back
    with pytest.raises(RuntimeError, match="starts once"):
        await door.start()


def test_a_door_needs_a_loop_runner_without_an_inbox_and_a_ceiling_above_the_cap():
    class Other:
        async def start(self, agent): ...
        async def resume(self, agent, done): ...

    with pytest.raises(TypeError, match="LoopRunner"):
        Door(AgentHost(Other()))
    with pytest.raises(ValueError, match="inbox already"):
        Door(AgentHost(LoopRunner(ScriptedTransport(answers_its_inputs), inbox=lambda a: [])))
    with pytest.raises(ValueError, match="below the host's"):
        Door(AgentHost(LoopRunner(ScriptedTransport(answers_its_inputs)), max_live_agents=4),
             max_live_agents_ceiling=2)


async def test_the_demo_campaign_serves_its_door_over_stdio():
    """The documented demo, as a harness starts it: a process of its own, over
    stdio; one target screens above 0.5, escalates, and is approved."""
    demo = Path(__file__).resolve().parents[3] / "examples" / "campaign-door" / "campaign.py"
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(demo)],
        env={**os.environ, "FLOWGENTIC_DEMO_SIMULATION_S": "0.05"},
    )
    async with Client(params) as client:
        await call(client, "start_agents", inputs=["screen NaCl"])
        event, _ = await until_event(client, "escalation")
        assert event["request"]["action"] == "run the full study of NaCl on 16 nodes for 12 hours"
        await call(client, "decide", escalation_id=event["escalation"], approve=True, note="go")
        await until_event(client, "agent_ended")
        agent = await call(client, "get_agent", agent_id="agent-0")
    assert agent["answer"] == "NaCl: the full study goes ahead (Approved by the user. go)"
