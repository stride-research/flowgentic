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
import _basics
from _basics import FAST, ScriptedTransport, reply, simulate, thread_session, tool_results, until
from mcp import Client, StdioServerParameters

from flowgentic.campaign import Campaign
from flowgentic.door import AGENT_URI, ESCALATIONS_URI, STATUS_URI, Door, request_approval
from flowgentic.host import AgentHost
from flowgentic.loop import LoopRunner
from flowgentic.store import MemoryStore
from flowgentic.tools import ToolRuntime, task_tool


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


def users(messages):
    return [m["content"] for m in messages if m["role"] == "user"]


class Gated:
    """A model that answers ``script(messages)``. The first call of an agent
    whose input is ``gate`` waits, once it has started, for ``release``: the
    agent has asked its inbox for that call already."""

    def __init__(self, script, gate):
        self.script = script
        self.gate = gate
        self.calls = []
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def complete(self, messages, tools=None, **kwargs):
        self.calls.append(list(messages))
        if messages[0]["content"] == self.gate and not self.entered.is_set():
            self.entered.set()
            await self.release.wait()
        return self.script(messages)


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
        await until(lambda: door.status()["now"]["working"] == 2)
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
        assert event["agent"] == "agent-0"
        assert event["detail"]["escalation"] == "agent-0:1:c-approve"
        request = {"action": "submit 64 simulations", "reason": "the screen found 64 hits"}
        assert event["detail"]["request"] == request

        # The agent holds no slot while it waits; the escalation is in the status.
        status = await call(client, "status")
        assert status["agents"]["waiting_for_human"] == 1 and status["slots"]["live"] == 0
        [pending] = status["escalations"]
        assert pending["id"] == "agent-0:1:c-approve" and pending["status"] == "pending"
        assert pending["request"] == request and pending["tool"] == "request_approval"

        decided = await call(
            client, "decide", escalation_id="agent-0:1:c-approve", approve=approve, note="only 32 of them"
        )
        assert decided == {
            "escalation": "agent-0:1:c-approve",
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
        assert escalations["pending"] == [] and [e["id"] for e in escalations["decided"]] == ["agent-0:1:c-approve"]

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
        await until(lambda: len(door.status()["escalations"]) == 2)
        status = await call(client, "status")
        assert [e["id"] for e in status["escalations"]] == ["agent-0:1:c1", "agent-0:1:c3"]
        first = await call(client, "decide", escalation_id="agent-0:1:c3", approve=False)
        assert first == {"escalation": "agent-0:1:c3", "decision": "denied", "waiting_for": ["agent-0:1:c1"]}
        assert (await call(client, "get_agent", agent_id="agent-0"))["status"] == "waiting_for_human"
        await call(client, "decide", escalation_id="agent-0:1:c1", approve=True)
        await until_event(client, "agent_ended", after=last)
        agent = await call(client, "get_agent", agent_id="agent-0")
    # Each call has its result, in the order of the reply's calls.
    assert agent["answer"] == "Approved by the user. | noted x | Denied by the user."
    resumed = model.calls[-1][0]
    assert [m.get("tool_call_id") for m in resumed[2:]] == ["c1", "c2", "c3"]


async def test_decisions_are_refused_for_unknown_or_decided_escalations():
    door = door_for(ScriptedTransport(asks_first), [request_approval])
    async with door, Client(door.server) as client:
        assert "no escalation 'agent-0:9:c9'" in await refused(
            client, "decide", escalation_id="agent-0:9:c9", approve=True
        )
        await call(client, "start_agents", inputs=["go"])
        await until_event(client, "escalation")
        await call(client, "decide", escalation_id="agent-0:1:c-approve", approve=True)
        assert "approved already" in await refused(
            client, "decide", escalation_id="agent-0:1:c-approve", approve=False
        )


# --- steering ------------------------------------------------------------------------------


async def test_a_message_reaches_a_live_agent_before_its_next_model_call():
    release, holding = asyncio.Event(), asyncio.Event()

    async def hold() -> str:
        """Wait for the test."""
        holding.set()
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
        await holding.wait()
        sent = await call(client, "message_agent", agent_id="agent-0", text="try x=2")
        assert sent == {"agent": "agent-0", "delivery": "before its next model call"}
        release.set()
        read, _ = await until_event(client, "message_read")
        assert read["detail"] == {"count": 1} and read["agent"] == "agent-0"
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
        await until(lambda: door.status()["now"]["working"] == 1)
        assert (await call(client, "status"))["slots"]["live"] == 1
        changed = await call(client, "set_limits", max_live_agents=3)
        assert changed == {"max_live_agents": 3, "was": 1}
        await until(lambda: door.status()["now"]["working"] == 3)
        slots = (await call(client, "status"))["slots"]
        assert slots == {
            "max_live_agents": 3, "ceiling": 3, "live": 3, "suspended": 0, "resuming": 0, "waiting": 0
        }
        assert "between 1 and 3" in await refused(client, "set_limits", max_live_agents=4)
        assert "between 1 and 3" in await refused(client, "set_limits", max_live_agents=0)
        event, _ = await until_event(client, "limits_changed")
        assert event["detail"] == {"max_live_agents": 3, "was": 1} and event["actor"] == "harness"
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
        await until(lambda: door.status()["agents"]["done"] == 3)
        page = door.events(after=0)
        assert [e["seq"] for e in page["events"]] == [door._seq - 2, door._seq - 1, door._seq]
        assert page["missed"] == door._seq - 3


# --- the door's own life -------------------------------------------------------------------


async def test_stopping_the_door_cancels_live_agents_and_refuses_commands():
    hanging = asyncio.Event()

    async def hang() -> str:
        """Never return."""
        hanging.set()
        await asyncio.Event().wait()
        return ""

    def script(messages):
        return reply(calls=[("c1", "hang", {})])

    runner = LoopRunner(ScriptedTransport(script), [hang])
    door = Door(AgentHost(runner, stagger=FAST, collector=None))
    published = []
    publish = door._bus.publish

    async def spy(update):
        published.append((update.uri, door.status()["last_event"]))
        await publish(update)

    door._bus.publish = spy
    async with door, Client(door.server) as client:
        await call(client, "start_agents", inputs=["go"])
        await hanging.wait()
        async with client.listen(resource_subscriptions=[STATUS_URI]) as sub:
            await door.stop()
            # Published before stop returned: the update of its last event.
            assert (STATUS_URI, door.status()["last_event"]) in published

            async def first():
                async for event in sub:
                    return event

            # The listeners hear the stop.
            assert (await asyncio.wait_for(first(), 5)).uri == STATUS_URI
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
    with pytest.raises(ValueError, match="max_model_calls"):
        Door(AgentHost(LoopRunner(ScriptedTransport(answers_its_inputs))), max_model_calls=0)
    # A door goes on with an agent by submitting its id again, and stops its
    # agents with a cancel: a durable campaign would end them for good.
    campaign = Campaign(MemoryStore(), "c")
    with pytest.raises(ValueError, match="durable campaign"):
        Door(AgentHost(LoopRunner(ScriptedTransport(answers_its_inputs)), campaign=campaign))
    runner = LoopRunner(ScriptedTransport(answers_its_inputs), max_model_calls=7)
    assert Door(AgentHost(runner)).max_model_calls == 7  # the runner's, by default


async def test_one_runner_takes_one_door_and_a_door_that_cannot_start_gives_its_inbox_back():
    runner = LoopRunner(ScriptedTransport(answers_its_inputs))
    host = AgentHost(runner, stagger=FAST, collector=None)
    first, second = Door(host), Door(host)  # neither has started
    async with first:
        with pytest.raises(RuntimeError, match="inbox already"):
            await second.start()
        first.start_agents(["fold 1abc"])
        await until(lambda: first.agent("agent-0")["status"] == "done")
        first.message_agent("agent-0", "now 2xyz")  # the first door still reads its inbox
        await until(lambda: first.agent("agent-0")["runs"] == 2 and first.agent("agent-0")["status"] == "done")
        agent = first.agent("agent-0")
        assert agent["answer"] == "answer: now 2xyz" and agent["messages"][0]["delivered"] is True
    assert runner.inbox is None

    # A host that runs already: the door cannot start it, and gives the runner
    # back its inbox.
    runner = LoopRunner(ScriptedTransport(answers_its_inputs))
    host = AgentHost(runner, stagger=FAST, collector=None)
    door = Door(host)
    await host.start()
    try:
        with pytest.raises(RuntimeError, match="running already"):
            await door.start()
        assert runner.inbox is None
    finally:
        await host.stop()


async def test_a_door_whose_runner_lost_its_inbox_does_not_start_an_agent_without_end():
    """Someone takes the runner's inbox while the door runs. The agent's run
    finishes with a message unread, and goes on once with it; that run never
    asks the door's inbox, so the agent stays done, rather than going on again
    and again. The door's stop leaves the other inbox in place."""
    release, holding = asyncio.Event(), asyncio.Event()

    async def hold() -> str:
        """Wait for the test."""
        holding.set()
        await release.wait()
        return "released"

    def script(messages):
        if not tool_results(messages):
            return reply(calls=[("c1", "hold", {})])
        return reply("read: " + " / ".join(users(messages)))

    runner = LoopRunner(ScriptedTransport(script), [hold])
    door = Door(AgentHost(runner, stagger=FAST, collector=None))

    def other(agent_id):
        return []

    async with door:
        door.start_agents(["go"])
        await holding.wait()
        runner.inbox = other
        door.message_agent("agent-0", "steer")
        release.set()
        # A run that goes on starts as the last one's end is recorded.
        await until(lambda: [e["kind"] for e in door.events()["events"]].count("agent_ended") == 2)
        agent = door.agent("agent-0")
        assert (agent["status"], agent["runs"]) == ("done", 2)
        assert agent["messages"][0]["delivered"] is False
    assert runner.inbox is other


async def test_a_message_the_host_cannot_run_is_not_kept_and_changes_nothing():
    """The host is stopped behind the door's back: a message to an agent that
    finished cannot make it go on, so the door keeps neither the message nor
    any change to the agent."""
    door = door_for(ScriptedTransport(answers_its_inputs))
    await door.start()
    door.start_agents(["go"])
    await until(lambda: door.agent("agent-0")["status"] == "done")
    await door.host.stop()
    with pytest.raises(RuntimeError, match="the message was not sent"):
        door.message_agent("agent-0", "more")
    agent = door.agent("agent-0")
    assert (agent["status"], agent["answer"], agent["messages"]) == ("done", "answer: go", [])
    with pytest.raises(RuntimeError):  # its host has stopped already
        await door.stop()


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
        assert event["detail"]["request"]["action"] == "run the full study of NaCl on 16 nodes for 12 hours"
        await call(client, "decide", escalation_id=event["detail"]["escalation"], approve=True, note="go")
        await until_event(client, "agent_ended")
        agent = await call(client, "get_agent", agent_id="agent-0")
    assert agent["answer"] == "NaCl: the full study goes ahead (Approved by the user. go)"


# --- what a failure leaves, and what goes on ----------------------------------------------


class FailsOnCall:
    """A model that calls ``expensive`` first, then fails on the calls given,
    and otherwise answers with the user messages it has read, in order."""

    def __init__(self, fail_on: set[int]):
        self.fail_on = fail_on
        self.calls = []

    async def complete(self, messages, tools=None, **kwargs):
        self.calls.append(list(messages))
        if len(self.calls) in self.fail_on:
            raise RuntimeError(f"model down at call {len(self.calls)}")
        if not tool_results(messages):
            return reply(calls=[("c1", "expensive", {})])
        users = [m["content"] for m in messages if m["role"] == "user"]
        return reply("read: " + " / ".join(users))


async def test_a_message_to_a_failed_agent_starts_it_again_with_what_it_had_read():
    ran, holding, release = [], asyncio.Event(), asyncio.Event()

    async def expensive() -> str:
        """An HPC task."""
        ran.append(1)
        if len(ran) == 1:  # the first run waits in it until the message is in
            holding.set()
            await release.wait()
        return "ok"

    # Call 1 asks for the tool; call 2, with the first message read, fails.
    model = FailsOnCall(fail_on={2})
    door = door_for(model, [expensive])
    async with door, Client(door.server) as client:
        await call(client, "start_agents", inputs=["go"])
        await holding.wait()
        await call(client, "message_agent", agent_id="agent-0", text="first")
        release.set()
        ended, last = await until_event(client, "agent_ended")
        assert ended["detail"]["outcome"] == "failed" and "model down at call 2" in ended["detail"]["error"]
        assert users(model.calls[1]) == ["go", "first"]  # the run that failed read it
        assert ended["detail"]["unread"] == 1  # back in the inbox
        agent = await call(client, "get_agent", agent_id="agent-0")
        assert agent["status"] == "failed" and agent["messages"][0]["delivered"] is False
        assert agent["model_calls"] == 2  # the failed run's calls count

        sent = await call(client, "message_agent", agent_id="agent-0", text="second")
        assert sent["delivery"] == "it starts again from its input, and calls its tools again"
        await until_event(client, "agent_ended", after=last)
        agent = await call(client, "get_agent", agent_id="agent-0")
    assert agent["status"] == "done" and agent["runs"] == 2 and agent["model_calls"] == 4
    assert agent["answer"] == "read: go / first / second"  # nothing lost
    assert [m["delivered"] for m in agent["messages"]] == [True, True]
    assert len(ran) == 2  # it said so: its tool ran again


async def test_a_message_it_finished_before_reading_makes_an_agent_go_on():
    model = Gated(answers_its_inputs, gate="fold 1abc")
    door = door_for(model)
    async with door, Client(door.server) as client:
        await call(client, "start_agents", inputs=["fold 1abc"])
        await model.entered.wait()  # its only model call has asked the inbox
        await call(client, "message_agent", agent_id="agent-0", text="and 2xyz")
        model.release.set()
        resumed, _ = await until_event(client, "agent_resumed")
        assert resumed["actor"] == "campaign"
        await until(lambda: door.agent("agent-0")["runs"] == 2 and door.agent("agent-0")["status"] == "done")
        agent = await call(client, "get_agent", agent_id="agent-0")
    assert agent["answer"] == "answer: and 2xyz"
    assert [m["content"] for m in model.calls[-1]] == ["fold 1abc", "answer: fold 1abc", "and 2xyz"]


async def test_a_message_to_an_agent_waiting_for_a_human_is_read_after_the_decision():
    door = door_for(ScriptedTransport(asks_first), [request_approval])
    async with door, Client(door.server) as client:
        await call(client, "start_agents", inputs=["go"])
        await until_event(client, "escalation")
        sent = await call(client, "message_agent", agent_id="agent-0", text="be brief")
        assert sent["delivery"] == "when its escalations are decided"
        _, last = await until_event(client, "message")
        await call(client, "decide", escalation_id="agent-0:1:c-approve", approve=True)
        await until_event(client, "agent_ended", after=last)
        agent = await call(client, "get_agent", agent_id="agent-0")
    # The decision, then the message, in the model's next call.
    assert agent["answer"] == "Approved by the user. / be brief"


async def test_a_message_to_an_agent_waiting_for_a_slot_is_read_before_its_first_model_call():
    release = asyncio.Event()

    async def hold() -> str:
        """Wait for the test."""
        await release.wait()
        return "released"

    def script(messages):
        if not tool_results(messages) and messages[-1]["content"] == "a":
            return reply(calls=[("c1", "hold", {})])
        return reply(" / ".join(m["content"] for m in messages if m["role"] == "user"))

    model = ScriptedTransport(script)
    host = AgentHost(LoopRunner(model, [hold]), max_live_agents=1, stagger=FAST, collector=None)
    door = Door(host)
    async with door, Client(door.server) as client:
        await call(client, "start_agents", inputs=["a", "b"])
        await until(lambda: door.status()["now"]["working"] == 1)
        assert door.agent("agent-1")["state"] == "queued"
        sent = await call(client, "message_agent", agent_id="agent-1", text="hurry")
        assert sent["delivery"] == "before its next model call"
        release.set()
        await until(lambda: door.status()["agents"]["done"] == 2)
        agent = await call(client, "get_agent", agent_id="agent-1")
    assert agent["answer"] == "b / hurry" and agent["runs"] == 1


async def test_a_task_beside_an_escalation_runs_once_across_the_decision():
    session = await thread_session()

    def script(messages):
        if not tool_results(messages):
            return reply(calls=[
                ("c-sim", "simulate", {"x": 1.0}),
                ("c-ask", "request_approval", {"action": "a", "reason": "r"}),
            ])
        return reply(" | ".join(m["content"] for m in tool_results(messages)))

    runner = LoopRunner(
        ScriptedTransport(script),
        [task_tool(simulate, suspend=True), request_approval],
        runtime=ToolRuntime(session),
    )
    door = Door(AgentHost(runner, stagger=FAST, collector=None))
    _basics.RUNS.clear()
    try:
        async with door, Client(door.server) as client:
            await call(client, "start_agents", inputs=["go"])
            await until_event(client, "escalation")
            assert _basics.RUNS == {"simulate": 1}  # it ended before the escalation
            _, last = await until_event(client, "escalation")
            await call(client, "decide", escalation_id="agent-0:1:c-ask", approve=True)
            await until_event(client, "agent_ended", after=last)
            agent = await call(client, "get_agent", agent_id="agent-0")
    finally:
        await session.close()
    assert _basics.RUNS == {"simulate": 1}
    assert agent["answer"] == '{"y": 2.0} | Approved by the user.'


async def test_an_agent_that_asks_twice_with_the_same_call_id_gets_two_escalations():
    """A server that numbers its calls per reply reuses ``call-0``: the
    escalation's id counts the agent's model calls, so each is its own."""

    def script(messages):
        asked = [m for m in messages if m["role"] == "tool"]
        if len(asked) < 2:
            args = {"action": f"step {len(asked) + 1}", "reason": "r"}
            return reply(calls=[("call-0", "request_approval", args)])
        return reply(" / ".join(m["content"] for m in asked))

    door = door_for(ScriptedTransport(script), [request_approval])
    async with door, Client(door.server) as client:
        await call(client, "start_agents", inputs=["go"])
        first, last = await until_event(client, "escalation")
        assert first["detail"]["escalation"] == "agent-0:1:call-0"
        await call(client, "decide", escalation_id="agent-0:1:call-0", approve=True)
        second, last = await until_event(client, "escalation", after=last)
        assert second["detail"]["escalation"] == "agent-0:2:call-0"
        assert second["detail"]["request"]["action"] == "step 2"
        await call(client, "decide", escalation_id="agent-0:2:call-0", approve=False, note="stop")
        await until_event(client, "agent_ended", after=last)
        agent = await call(client, "get_agent", agent_id="agent-0")
    assert [e["id"] for e in agent["escalations"]] == ["agent-0:1:call-0", "agent-0:2:call-0"]
    assert agent["answer"] == "Approved by the user. / Denied by the user. stop"
    assert agent["model_calls"] == 3 and agent["runs"] == 3


# --- what the door refuses ------------------------------------------------------------------


async def test_the_door_refuses_what_its_author_did_not_allow():
    door = door_for(ScriptedTransport(answers_its_inputs), max_queued=0, max_live_agents=1)
    door.max_agents = 3
    async with door, Client(door.server) as client:
        assert "at least one input" in await refused(client, "start_agents", inputs=[])
        assert "id_prefix" in await refused(
            client, "start_agents", inputs=["go"], id_prefix="a/b"
        )
        assert "at most 100000 characters" in await refused(
            client, "start_agents", inputs=["x" * 100_001]
        )
        assert "may hold 3" in await refused(client, "start_agents", inputs=["a"] * 4)
        # The host takes one into its one slot and refuses the next (max_queued=0).
        result = await call(client, "start_agents", inputs=["a", "b"])
        assert result["started"] == ["agent-0"]
        [refusal] = result["refused"]
        assert refusal["input"] == 1 and refusal["reason"].startswith("QueueFull")
        assert "at most 100000 characters" in await refused(
            client, "message_agent", agent_id="agent-0", text="x" * 100_001
        )


async def test_event_numbers_out_of_range_are_read_as_the_nearest_in_range():
    door = door_for(ScriptedTransport(answers_its_inputs))
    async with door:
        page = door.events(after=-5)
        assert page["missed"] == 0 and page["events"][0]["seq"] == 1
        last = page["last_event"]
        waiting = asyncio.ensure_future(door.wait_events(after=last + 50, timeout_s=5))
        await asyncio.sleep(0)  # it waits, for the event after the last
        door.start_agents(["go"])
        page = await asyncio.wait_for(waiting, 5)
        assert page["events"][0]["seq"] == last + 1


def holds_b(messages):
    """Agent ``b`` holds its slot in ``hold``; any other answers with what it
    read, after asking first if its input is ``ask``."""
    if messages[0]["content"] == "b":
        return reply("b done") if tool_results(messages) else reply(calls=[("c1", "hold", {})])
    if messages[0]["content"] == "ask":
        return asks_first(messages)
    return reply("read: " + " / ".join(users(messages)))


def full_host(model, release, **kwargs):
    """A host of one slot and no queue, whose agent ``b`` waits for ``release``."""

    async def hold() -> str:
        """Wait for the test."""
        await release.wait()
        return "released"

    kwargs.setdefault("max_live_agents", 1)
    return AgentHost(
        LoopRunner(model, [request_approval, hold]),
        max_queued=0, stagger=FAST, collector=None, **kwargs,
    )


async def test_a_message_to_a_done_agent_when_the_host_is_full_waits_and_is_read_once():
    release = asyncio.Event()
    door = Door(full_host(ScriptedTransport(holds_b), release))
    async with door, Client(door.server) as client:
        await call(client, "start_agents", inputs=["a"])
        await until(lambda: door.agent("agent-0")["status"] == "done")
        await call(client, "start_agents", inputs=["b"])  # takes the one slot
        await until(lambda: door.status()["now"]["working"] == 1)

        sent = await call(client, "message_agent", agent_id="agent-0", text="go on")
        assert sent["delivery"] == "it goes on from its history"
        assert sent["when"].startswith("once the host has room")
        held, last = await until_event(client, "agent_held")
        assert held["agent"] == "agent-0" and held["detail"]["reason"].startswith("QueueFull")
        agent = await call(client, "get_agent", agent_id="agent-0")
        assert (agent["status"], agent["state"], agent["answer"]) == ("running", "queued", "read: a")
        status = await call(client, "status")
        assert status["agents"]["failed"] == 0 and status["now"]["queued"] == 1

        release.set()  # b ends: agent-0 takes its slot
        resumed, _ = await until_event(client, "agent_resumed", after=last)
        assert resumed["actor"] == "campaign"
        await until(lambda: door.agent("agent-0")["status"] == "done")
        agent = await call(client, "get_agent", agent_id="agent-0")
        events = await call(client, "wait_events", after=0, timeout_s=0)
    assert agent["answer"] == "read: a / go on" and agent["runs"] == 2  # read once
    assert [m["delivered"] for m in agent["messages"]] == [True]
    ended = [e["detail"]["outcome"] for e in events["events"] if e["kind"] == "agent_ended" and e["agent"] == "agent-0"]
    assert ended == ["done", "done"]


async def test_a_decision_the_host_has_no_room_for_waits_for_room():
    release = asyncio.Event()
    door = Door(full_host(ScriptedTransport(holds_b), release))
    async with door, Client(door.server) as client:
        await call(client, "start_agents", inputs=["ask"])
        await until_event(client, "escalation")
        await call(client, "start_agents", inputs=["b"])  # takes the one slot
        await until(lambda: door.status()["now"]["working"] == 1)
        decided = await call(client, "decide", escalation_id="agent-0:1:c-approve", approve=True)
        assert decided["decision"] == "approved"
        assert decided["agent"].startswith("goes on once the host has room")
        agent = await call(client, "get_agent", agent_id="agent-0")
        assert (agent["status"], agent["state"]) == ("running", "queued")
        assert agent["escalations"][0]["status"] == "approved"

        release.set()
        await until(lambda: door.agent("agent-0")["status"] == "done")
        agent = await call(client, "get_agent", agent_id="agent-0")
    assert agent["answer"] == "Approved by the user." and agent["runs"] == 2


async def test_an_agent_that_goes_on_by_itself_when_the_host_is_full_waits_for_room():
    """A message lands during an agent's last model call, and the cap drops
    meanwhile: the agent finished, and goes on with the message once there
    is room again."""
    release = asyncio.Event()
    model = Gated(holds_b, gate="a")
    door = Door(full_host(model, release, max_live_agents=2))
    async with door, Client(door.server) as client:
        await call(client, "start_agents", inputs=["b"])
        await until(lambda: door.status()["now"]["working"] == 1)
        await call(client, "start_agents", inputs=["a"])
        await model.entered.wait()  # a's only model call has asked the inbox
        await call(client, "message_agent", agent_id="agent-1", text="and more")
        await call(client, "set_limits", max_live_agents=1)
        model.release.set()
        held, _ = await until_event(client, "agent_held")
        assert held["agent"] == "agent-1" and held["actor"] == "campaign"
        release.set()
        await until(lambda: door.agent("agent-1")["runs"] == 2 and door.agent("agent-1")["status"] == "done")
        agent = await call(client, "get_agent", agent_id="agent-1")
        events = await call(client, "wait_events", after=0, timeout_s=0)
    assert agent["answer"] == "read: a / and more"
    ended = [e["detail"]["outcome"] for e in events["events"] if e["kind"] == "agent_ended" and e["agent"] == "agent-1"]
    assert ended == ["done", "done"]


async def test_a_door_cancels_the_agents_that_wait_for_room_when_it_stops():
    release = asyncio.Event()
    door = Door(full_host(ScriptedTransport(holds_b), release))
    async with door:
        door.start_agents(["a"])
        await until(lambda: door.agent("agent-0")["status"] == "done")
        door.start_agents(["b"])
        await until(lambda: door.status()["now"]["working"] == 1)
        door.message_agent("agent-0", "go on")
        assert door.agent("agent-0")["state"] == "queued"
    assert door.agent("agent-0")["status"] == "cancelled"
    assert door.agent("agent-0")["answer"] == "read: a"


# --- what an agent may spend, and what the door keeps ------------------------------------


async def test_an_agent_s_model_calls_are_bounded_across_its_runs_and_counted_when_they_fail():
    """A runner counts each run's model calls from 0; the door counts them
    across runs, failed ones included, and stops the agent at its bound."""

    async def probe() -> str:
        """Look around."""
        return "nothing yet"

    def script(messages):
        return reply(calls=[(f"c{len(messages)}", "probe", {})])  # never answers

    model = ScriptedTransport(script)
    runner = LoopRunner(model, [probe], max_model_calls=2)
    door = Door(AgentHost(runner, stagger=FAST, collector=None), max_model_calls=3)
    async with door, Client(door.server) as client:
        await call(client, "start_agents", inputs=["go"])
        ended, last = await until_event(client, "agent_ended")
        assert "limit of 2 model calls" in ended["detail"]["error"]  # the runner's, for a run
        assert (await call(client, "get_agent", agent_id="agent-0"))["model_calls"] == 2

        await call(client, "message_agent", agent_id="agent-0", text="try again")
        ended, _ = await until_event(client, "agent_ended", after=last)
        assert "3 model calls in all its runs" in ended["detail"]["error"]  # the door's
        agent = await call(client, "get_agent", agent_id="agent-0")
        assert agent["model_calls"] == 3 and agent["runs"] == 2

        error = await refused(client, "message_agent", agent_id="agent-0", text="once more")
        assert "has made 3 model calls" in error
        agent = await call(client, "get_agent", agent_id="agent-0")
    assert len(model.calls) == 3
    assert [m["text"] for m in agent["messages"]] == ["try again"]  # the refused one is not kept


async def test_notes_messages_and_requests_are_bounded():
    def script(messages):
        if not tool_results(messages):
            args = {"action": "a" * 20_000, "reason": "r"}
            return reply(calls=[("c1", "request_approval", args)])
        return reply(f"read {len(users(messages)) - 1} messages")

    door = door_for(ScriptedTransport(script), [request_approval])
    async with door, Client(door.server) as client:
        await call(client, "start_agents", inputs=["go"])
        event, _ = await until_event(client, "escalation")
        request = event["detail"]["request"]
        assert isinstance(request, str) and len(request) == 1_000 and request.endswith("…")
        [pending] = (await call(client, "status"))["escalations"]
        assert isinstance(pending["request"], str) and len(pending["request"]) == 10_000

        assert "a note is at most 100000 characters" in await refused(
            client, "decide", escalation_id="agent-0:1:c1", approve=True, note="x" * 100_001
        )
        for i in range(100):
            door.message_agent("agent-0", f"m{i}")
        assert "sent 100 messages" in await refused(client, "message_agent", agent_id="agent-0", text="m100")
        await call(client, "decide", escalation_id="agent-0:1:c1", approve=True)
        await until(lambda: door.agent("agent-0")["status"] == "done")
        agent = await call(client, "get_agent", agent_id="agent-0")
    assert agent["answer"] == "read 100 messages"
