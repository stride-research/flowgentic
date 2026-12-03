"""A campaign's commands, its log and its holder. Any process may send a
campaign a command, into its store; the one process that holds the campaign
applies each once, in the order sent, and logs its outcome, and what the
agents do: they read their messages before their next model call, escalate
to a human, and go on once each escalation is decided. A holder killed while
it closes a command leaves the next to finish it, once."""

import asyncio

import pytest
from _basics import FAST, ScriptedTransport, reply, tool_results

from flowgentic.campaign import APPROVED, DENIED, Campaign, Holder, escalation_id
from flowgentic.door import request_approval
from flowgentic.host import Agent, AgentHost
from flowgentic.loop import LoopRunner
from flowgentic.store import FileStore, MemoryStore

# --- helpers ---------------------------------------------------------------------------


def holder_for(store, model, tools=(), name="screen", **host_kwargs):
    """A holder of the campaign ``name`` in ``store``, with a host of its own
    whose runner keeps its state in the campaign. It looks for commands only
    when a test polls."""
    campaign = Campaign(store, name)
    runner = LoopRunner(model, list(tools), store=campaign.store)
    host_kwargs.setdefault("stagger", FAST)
    host_kwargs.setdefault("collector", None)
    host = AgentHost(runner, campaign=campaign, **host_kwargs)
    return Holder(campaign, host, every=3600.0)


def said(messages):
    """What a user and the tools said, in order."""
    return [m["content"] for m in messages if m["role"] in ("tool", "user")]


def answers(messages):
    """A model that answers with what the user and the tools said."""
    return reply(" / ".join(said(messages)))


def asks_first(messages):
    """A model that asks for approval, then answers with what it heard after."""
    if not tool_results(messages):
        args = {"action": "submit 64 simulations", "reason": "64 hits"}
        return reply(calls=[("c-approve", "request_approval", args)])
    return reply(" / ".join(said(messages)[1:]))


def tool_then_answer(messages):
    """A model that calls ``note_it`` once, then answers."""
    if not tool_results(messages):
        return reply(calls=[("c-1", "note_it", {"text": "x"})])
    return answers(messages)


def note_it(text: str) -> str:
    """Note a text."""
    return f"noted {text}"


def calls_forever(messages):
    """A model that never answers."""
    n = len(tool_results(messages))
    return reply(calls=[(f"c-{n}", "note_it", {"text": str(n)})])


class Gate:
    """A model that answers ``script(messages)``. While closed, each call
    waits, once it has started: its agent has asked its inbox for it."""

    def __init__(self, script):
        self.script = script
        self.calls = []
        self.waiting = asyncio.Event()
        self.opened = asyncio.Event()

    async def complete(self, messages, tools=None, **kwargs):
        self.calls.append(list(messages))
        if not self.opened.is_set():
            self.waiting.set()
            await self.opened.wait()
        out = self.script(list(messages))
        return reply(out) if isinstance(out, str) else out


async def entries(campaign, kind=None):
    return [e for e in await campaign.log(0, 10_000) if kind in (None, e.kind)]


async def outcome(campaign, key):
    """The log's entry for the command ``key``: its outcome."""
    (entry,) = [e for e in await campaign.log(0, 10_000) if e.detail.get("command") == key]
    return entry


class Failing:
    """A store that fails its next call matching ``fail(name, key)``, once."""

    def __init__(self, store):
        self.inner = store
        self.fail = None

    def _call(self, name, key, *args):
        if self.fail is not None and self.fail(name, key):
            self.fail = None
            raise OSError(f"{name} {key} failed")
        return getattr(self.inner, name)(key, *args)

    def get(self, key, default=None):
        return self._call("get", key, default)

    def put(self, key, value):
        return self._call("put", key, value)

    def delete(self, key):
        return self._call("delete", key)

    def contains(self, key):
        return self._call("contains", key)

    def keys(self, prefix=""):
        return self.inner.keys(prefix)


# --- sending commands, and the log -----------------------------------------------------


async def test_commands_are_kept_in_the_order_sent_and_checked_when_sent():
    campaign = Campaign(MemoryStore(), "screen")
    first = await campaign.send("wake", actor="harness")
    second = await campaign.send("message", actor="harness", agent="a", text="hi")
    found = await campaign.commands()
    assert [(c.key, c.kind, c.agent, dict(c.detail)) for c in found] == [
        (first, "wake", None, {}),
        (second, "message", "a", {"text": "hi"}),
    ]
    with pytest.raises(ValueError, match="one of"):
        await campaign.send("restart", actor="harness")
    with pytest.raises(ValueError, match="actor"):
        await campaign.send("wake", actor="")
    with pytest.raises(ValueError, match="agent"):
        await campaign.send("cancel", actor="harness", agent="")


async def test_the_log_is_read_in_order_up_to_its_first_gap():
    campaign = Campaign(MemoryStore(), "screen")
    await campaign.open()
    assert campaign.note("x") is None  # no holder: no log
    assert await campaign._keep_log() == 0
    puts = [campaign.note("step", n=n) for n in range(150)]
    assert await asyncio.gather(*puts) == list(range(1, 151))
    assert [e.detail["n"] for e in await campaign.log(0, 1_000)] == list(range(150))
    assert [e.seq for e in await campaign.log(140, 5)] == [141, 142, 143, 144, 145]
    assert await campaign.last_seq() == 150
    campaign.backend.delete(campaign.log_key(100))
    assert len(await campaign.log(0, 1_000)) == 99
    # A holder after this one numbers its entries after the last.
    again = Campaign(campaign.backend, "screen")
    assert await again._keep_log() == 150


# --- applying commands -----------------------------------------------------------------


async def test_commands_sent_before_the_holder_are_applied_once_in_order(tmp_path):
    sender = Campaign(FileStore(tmp_path, fsync=False), "screen")
    first = await sender.send("add", actor="harness", agents=[{"id": "a", "input": "fold 1"}])
    second = await sender.send(
        "add",
        actor="harness",
        agents=[{"id": "a", "input": "again"}, {"id": "b", "input": "fold 2"}],
    )
    holder = holder_for(FileStore(tmp_path, fsync=False), ScriptedTransport(answers))
    campaign = holder.campaign
    async with holder:
        await holder.idle()
        assert await campaign.commands() == []
        added = [(e.actor, e.detail["added"], e.detail["known"]) for e in await entries(campaign, "agents_added")]
        assert added == [("harness", ["a"], []), ("harness", ["b"], ["a"])]
        assert (await outcome(campaign, second)).detail["added"] == ["b"]
        records = {r.id: r for r in await campaign.agents()}
        assert {i: (r.status, r.output.messages[-1]["content"]) for i, r in records.items()} == {
            "a": ("done", "fold 1"),
            "b": ("done", "fold 2"),
        }
    log = await entries(campaign)
    assert [e.seq for e in log] == list(range(1, len(log) + 1))
    assert {e.epoch for e in log} == {1}
    assert log[0].kind == "campaign_opened" and log[-1].kind == "campaign_left"
    assert sorted((e.kind, e.agent) for e in log if e.kind.startswith("agent_") and e.agent) == [
        ("agent_ended", "a"),
        ("agent_ended", "b"),
        ("agent_started", "a"),
        ("agent_started", "b"),
    ]
    ended = {e.agent: e.detail for e in log if e.kind == "agent_ended"}
    assert ended["a"] == {"outcome": "done", "model_calls": 1, "suspensions": 0}
    assert (await outcome(campaign, first)).actor == "harness"


async def test_commands_it_cannot_apply_are_refused_with_why():
    store = MemoryStore()
    await Campaign(store, "screen").open(limits={"max_agents": 2, "max_model_calls": 10})
    holder = holder_for(store, ScriptedTransport(answers))
    campaign = holder.campaign
    async with holder:
        sent = {
            "repeat": await campaign.send("add", actor="h", agents=[{"id": "a"}, {"id": "a"}]),
            "many": await campaign.send("add", actor="h", agents=[{"id": i} for i in "abc"]),
            "nobody": await campaign.send("message", actor="h", agent="z", text="hi"),
            "long": await campaign.send("message", actor="h", agent="z", text="x" * 100_001),
            "unasked": await campaign.send(
                "answer", actor="h", agent="z", call_id="c", decision="approved"
            ),
            "maybe": await campaign.send(
                "answer", actor="h", agent="z", call_id="c", decision="maybe"
            ),
            "above": await campaign.send("limits", actor="h", max_model_calls=11),
            "unbounded": await campaign.send("limits", actor="h", max_suspended=3),
            "zero": await campaign.send("limits", actor="h", max_model_calls=0),
            "cancel": await campaign.send("cancel", actor="h", agent="z"),
            "wake": await campaign.send("wake", actor="h", agent="z"),
        }
        assert await holder.poll() == len(sent)
        reasons = {}
        for name, key in sent.items():
            entry = await outcome(campaign, key)
            assert entry.kind == "refused" and entry.actor == "h"
            reasons[name] = entry.detail["reason"]
        assert reasons["repeat"] == "the agents' ids repeat"
        assert "may hold 2 (max_agents)" in reasons["many"]
        assert reasons["nobody"] == "no agent 'z' in the campaign"
        assert "at most 100000 characters" in reasons["long"]
        assert reasons["unasked"] == "no agent 'z' in the campaign"
        assert "not 'maybe'" in reasons["maybe"]
        assert "between 1 and 10" in reasons["above"]
        assert "max_suspended has no ceiling" in reasons["unbounded"]
        assert "between 1 and 10" in reasons["zero"]
        assert await campaign.commands() == []
        assert campaign.settings == {}


async def test_a_holder_with_no_host_applies_commands_to_the_records():
    campaign = Campaign(MemoryStore(), "screen")
    holder = Holder(campaign)
    async with holder:
        added = await campaign.send("add", actor="h", agents=[{"id": "a", "input": "go"}])
        message = await campaign.send("message", actor="h", agent="a", text="hi")
        cancel = await campaign.send("cancel", actor="h", agent="a")
        await holder.poll()
        assert (await outcome(campaign, added)).detail == {
            "command": added,
            "added": ["a"],
            "known": [],
        }
        # Kept for the next host, which reads it.
        assert (await outcome(campaign, message)).detail["delivery"] == (
            "before its next model call"
        )
        assert [m[1] for m in await campaign.messages("a")] == [message]
        assert (await outcome(campaign, cancel)).detail == {"command": cancel, "how": "recorded"}
        assert (await campaign.record("a")).status == "cancelled"
        with pytest.raises(RuntimeError, match="no host"):
            await holder.idle()


async def test_a_holder_whose_runner_reads_no_messages_refuses_them():
    campaign = Campaign(MemoryStore(), "screen")
    runner = LoopRunner(ScriptedTransport(said), [], store=campaign.store)
    del runner.inbox  # as a runner with no inbox, such as GraphRunner's
    host = AgentHost(runner, campaign=campaign, stagger=FAST, collector=None)
    holder = Holder(campaign, host, every=3600.0)
    async with holder:
        await campaign.add([Agent("a", "go")])
        key = await campaign.send("message", actor="h", agent="a", text="hi")
        await holder.poll()
        entry = await outcome(campaign, key)
        assert entry.kind == "refused"
        assert entry.detail["reason"] == "the campaign's runner reads no messages"
        assert await campaign.messages("a") == []


# --- messages --------------------------------------------------------------------------


async def test_a_live_agent_reads_a_message_before_its_next_model_call():
    gate = Gate(tool_then_answer)
    holder = holder_for(MemoryStore(), gate, [note_it])
    campaign = holder.campaign
    async with holder:
        await campaign.send("add", actor="h", agents=[{"id": "a", "input": "go"}])
        await holder.poll()
        await asyncio.wait_for(gate.waiting.wait(), 10)
        key = await campaign.send("message", actor="ana", agent="a", text="use 4 cores")
        await holder.poll()
        sent = await outcome(campaign, key)
        assert (sent.kind, sent.actor, sent.agent) == ("message", "ana", "a")
        assert sent.detail["delivery"] == "before its next model call"
        assert [m[1] for m in await campaign.messages("a")] == [key]
        gate.opened.set()
        await holder.idle()
        record = await campaign.record("a")
        assert record.output.messages[-1]["content"] == "go / noted x / use 4 cores"
        (read,) = await entries(campaign, "message_read")
        assert read.detail == {"count": 1, "commands": [key]}
        assert await campaign.messages() == []  # its end is recorded


async def test_a_finished_agent_goes_on_from_its_history_with_a_message():
    model = ScriptedTransport(answers)
    holder = holder_for(MemoryStore(), model)
    campaign = holder.campaign
    async with holder:
        await campaign.send("add", actor="h", agents=[{"id": "a", "input": "fold 1"}])
        await holder.poll()
        await holder.idle()
        key = await campaign.send("message", actor="h", agent="a", text="and fold 2")
        await holder.poll()
        assert (await outcome(campaign, key)).detail == {
            "command": key,
            "text": "and fold 2",
            "reopened": True,
            "delivery": "it goes on from its history",
        }
        await holder.idle()
        record = await campaign.record("a")
        assert (record.status, record.model_calls) == ("done", 2)
        assert record.output.messages[-1]["content"] == "fold 1 / and fold 2"
        assert [e.agent for e in await entries(campaign, "agent_started")] == ["a", "a"]


async def test_an_agent_that_finishes_before_it_reads_a_message_goes_on_with_it():
    gate = Gate(answers)
    holder = holder_for(MemoryStore(), gate)
    campaign = holder.campaign
    async with holder:
        await campaign.send("add", actor="h", agents=[{"id": "a", "input": "go"}])
        await holder.poll()
        await asyncio.wait_for(gate.waiting.wait(), 10)
        await campaign.send("message", actor="h", agent="a", text="one more")
        await holder.poll()
        gate.opened.set()  # it answers, its message unread
        await holder.idle()
        (reopened,) = await entries(campaign, "agent_reopened")
        assert reopened.detail == {"unread": 1}
        record = await campaign.record("a")
        assert record.output.messages[-1]["content"] == "go / one more"
        assert record.model_calls == 2


async def test_a_message_read_by_a_run_that_fails_is_read_again():
    failing = {"on": True}

    def flaky(messages):
        if failing["on"] and "steer" in said(messages):
            raise RuntimeError("the model server went away")
        return answers(messages)

    gate = Gate(flaky)
    holder = holder_for(MemoryStore(), gate)
    campaign = holder.campaign
    async with holder:
        await campaign.send("add", actor="h", agents=[{"id": "a", "input": "go"}])
        await holder.poll()
        await asyncio.wait_for(gate.waiting.wait(), 10)
        gate.opened.set()
        await holder.idle()
        first = await campaign.send("message", actor="h", agent="a", text="steer")
        await holder.poll()
        await holder.idle()
        assert (await campaign.record("a")).status == "failed"
        assert [m[1] for m in await campaign.messages("a")] == [first]
        failing["on"] = False
        second = await campaign.send("message", actor="h", agent="a", text="again")
        await holder.poll()
        assert (await outcome(campaign, second)).detail["delivery"] == (
            "it starts again from its input or its last decision"
        )
        await holder.idle()
        record = await campaign.record("a")
        assert record.status == "done"
        assert record.output.messages[-1]["content"] == "go / steer / again"
        reads = [e.detail["commands"] for e in await entries(campaign, "message_read")]
        assert reads == [[first], [first, second]]
        assert await campaign.messages() == []


# --- escalations and answers -----------------------------------------------------------


async def test_an_answer_decides_an_escalation_and_the_agent_goes_on(tmp_path):
    holder = holder_for(FileStore(tmp_path, fsync=False), ScriptedTransport(asks_first), [request_approval])
    campaign = holder.campaign
    async with holder:
        await campaign.send("add", actor="h", agents=[{"id": "a", "input": "screen"}])
        await holder.poll()
        await holder.idle()
        record = await campaign.record("a")
        assert record.status == "interrupted"
        esc = escalation_id("a", 1, "c-approve")
        assert [e for e, _ in record.escalations()] == [esc]
        (asked,) = await entries(campaign, "escalation")
        assert asked.detail == {
            "escalation": esc,
            "call_id": "c-approve",
            "tool": "request_approval",
            "request": {"action": "submit 64 simulations", "reason": "64 hits"},
        }
        message = await campaign.send("message", actor="ana", agent="a", text="use 4 cores")
        wrong = await campaign.send(
            "answer", actor="ana", agent="a", call_id="c-approve", decision="approved",
            escalation="a:7:c-approve",
        )
        answer = await campaign.send(
            "answer", actor="ana", agent="a", call_id="c-approve", decision="approved",
            note="go ahead", escalation=esc,
        )
        twice = await campaign.send(
            "answer", actor="ana", agent="a", call_id="c-approve", decision="denied"
        )
        await holder.poll()
        assert (await outcome(campaign, message)).detail["delivery"] == (
            "once its escalations are decided"
        )
        assert "is not the one waiting" in (await outcome(campaign, wrong)).detail["reason"]
        decided = await outcome(campaign, answer)
        assert (decided.kind, decided.actor) == ("decision", "ana")
        assert decided.detail == {
            "command": answer,
            "escalation": esc,
            "decision": "approved",
            "note": "go ahead",
            "reopened": True,
        }
        assert "is queued" in (await outcome(campaign, twice)).detail["reason"]
        await holder.idle()
        record = await campaign.record("a")
        assert record.status == "done"
        assert record.output.messages[-1]["content"] == f"{APPROVED} go ahead / use 4 cores"


async def test_an_agent_with_two_escalations_goes_on_once_both_are_decided():
    def asks_twice(messages):
        if not tool_results(messages):
            return reply(
                calls=[
                    ("c-1", "request_approval", {"action": "one", "reason": "r"}),
                    ("c-2", "request_approval", {"action": "two", "reason": "r"}),
                ]
            )
        return reply(" / ".join(said(messages)[1:]))

    holder = holder_for(MemoryStore(), ScriptedTransport(asks_twice), [request_approval])
    campaign = holder.campaign
    async with holder:
        await campaign.send("add", actor="h", agents=[{"id": "a", "input": "go"}])
        await holder.poll()
        await holder.idle()
        stops = (await campaign.record("a")).escalations()
        assert [s.tool_call["id"] for _, s in stops] == ["c-1", "c-2"]
        second = await campaign.send("answer", actor="h", agent="a", call_id="c-2", decision="denied")
        await holder.poll()
        assert (await outcome(campaign, second)).detail["waiting_for"] == [escalation_id("a", 1, "c-1")]
        assert (await campaign.record("a")).status == "interrupted"
        first = await campaign.send("answer", actor="h", agent="a", call_id="c-1", decision="approved")
        await holder.poll()
        assert (await outcome(campaign, first)).detail["reopened"] is True
        await holder.idle()
        record = await campaign.record("a")
        assert record.output.messages[-1]["content"] == f"{APPROVED} / {DENIED}"


async def test_messages_wait_in_the_store_for_the_next_holder(tmp_path):
    """A message to an agent that waits for a human outlives its holder: the
    next reads it back, and the agent reads it once it goes on."""
    first = holder_for(FileStore(tmp_path, fsync=False), ScriptedTransport(asks_first), [request_approval])
    async with first:
        await first.campaign.send("add", actor="h", agents=[{"id": "a", "input": "go"}])
        await first.poll()
        await first.idle()
        await first.campaign.send("message", actor="h", agent="a", text="hold on")
        await first.poll()
    second = holder_for(FileStore(tmp_path, fsync=False), ScriptedTransport(asks_first), [request_approval])
    campaign = second.campaign
    await campaign.send("answer", actor="h", agent="a", call_id="c-approve", decision="approved")
    async with second:  # applies the answer as it starts
        await second.idle()
        record = await campaign.record("a")
        assert record.output.messages[-1]["content"] == f"{APPROVED} / hold on"
        assert campaign.epoch == 2
        assert await campaign.messages() == []
    kinds = [e.kind for e in await entries(campaign)]
    assert kinds.count("campaign_opened") == 2 and kinds.count("campaign_left") == 2


# --- limits, cancel and wake -----------------------------------------------------------


async def test_limits_change_within_their_ceilings_and_bound_each_agent():
    store = MemoryStore()
    await Campaign(store, "screen").open(limits={"max_model_calls": 5})
    holder = holder_for(store, ScriptedTransport(calls_forever), [note_it], max_live_agents=4)
    campaign = holder.campaign
    async with holder:
        assert holder.ceilings == {"max_model_calls": 5, "max_live_agents": 4}
        key = await campaign.send("limits", actor="h", max_model_calls=3, max_live_agents=2)
        await holder.poll()
        assert (await outcome(campaign, key)).detail == {
            "command": key,
            "values": {"max_model_calls": 3, "max_live_agents": 2},
            "was": {"max_model_calls": 5, "max_live_agents": 4},
        }
        assert holder.host.max_live_agents == 2
        assert campaign.limit("max_model_calls") == 3
        assert (await campaign.meta())["settings"] == {"max_model_calls": 3, "max_live_agents": 2}
        await campaign.send("add", actor="h", agents=[{"id": "a", "input": "go"}])
        await holder.poll()
        await holder.idle()
        record = await campaign.record("a")
        assert (record.status, record.model_calls) == ("failed", 3)
        assert "ModelCallLimitExceeded" in record.error
        assert "max_model_calls=3" in record.error
        refused = await campaign.send("message", actor="h", agent="a", text="go on")
        await holder.poll()
        assert "its bound (max_model_calls=3)" in (await outcome(campaign, refused)).detail["reason"]
    # The next holder keeps the settings.
    again = holder_for(store, ScriptedTransport(answers), max_live_agents=4)
    async with again:
        assert again.host.max_live_agents == 2


async def test_the_bound_counts_an_agents_model_calls_over_all_its_runs():
    store = MemoryStore()
    await Campaign(store, "screen").open(limits={"max_model_calls": 3})
    holder = holder_for(store, ScriptedTransport(tool_then_answer), [note_it])
    campaign = holder.campaign
    async with holder:
        await campaign.send("add", actor="h", agents=[{"id": "a", "input": "go"}])
        await holder.poll()
        await holder.idle()
        assert (await campaign.record("a")).model_calls == 2
        await campaign.send("message", actor="h", agent="a", text="once more")
        await holder.poll()
        await holder.idle()
        record = await campaign.record("a")
        # Its history has a tool result: it answers at its third call.
        assert (record.status, record.model_calls) == ("done", 3)
        await campaign.send("message", actor="h", agent="a", text="and again")
        await holder.poll()
        assert (await entries(campaign, "refused"))[-1].detail["reason"].endswith("it cannot go on")


async def test_cancel_ends_a_live_agent_a_recorded_one_and_no_ended_one():
    gate = Gate(answers)
    holder = holder_for(MemoryStore(), gate)
    campaign = holder.campaign
    async with holder:
        await campaign.add([Agent("idle", "go")])  # recorded, not given to the host
        await campaign.send("add", actor="h", agents=[{"id": "live", "input": "go"}])
        await holder.poll()
        await asyncio.wait_for(gate.waiting.wait(), 10)
        sent = {
            name: await campaign.send("cancel", actor="h", agent=name) for name in ("live", "idle")
        }
        await holder.poll()
        await holder.idle()
        assert (await outcome(campaign, sent["live"])).detail["how"] == "live"
        assert (await outcome(campaign, sent["idle"])).detail["how"] == "recorded"
        assert {r.id: r.status for r in await campaign.agents()} == {
            "idle": "cancelled",
            "live": "cancelled",
        }
        again = await campaign.send("cancel", actor="h", agent="idle")
        await holder.poll()
        assert (await outcome(campaign, again)).detail["how"] == "already"
        ended = {e.agent: e.detail for e in await entries(campaign, "agent_ended")}
        assert ended["idle"]["cancelled_by"] == sent["idle"]
        assert ended["live"]["outcome"] == "cancelled"


async def test_wake_gives_the_host_the_agents_that_have_not_ended():
    holder = holder_for(MemoryStore(), ScriptedTransport(answers))
    campaign = holder.campaign
    async with holder:
        await campaign.add([Agent("a", "one"), Agent("b", "two")])
        key = await campaign.send("wake", actor="h")
        await holder.poll()
        assert (await outcome(campaign, key)).detail["woken"] == ["a", "b"]
        await holder.idle()
        assert {r.id: r.status for r in await campaign.agents()} == {"a": "done", "b": "done"}
        assert await holder.resume_agents() == []


async def test_agents_the_hosts_queue_has_no_room_for_wait_in_the_holder():
    gate = Gate(answers)
    holder = holder_for(MemoryStore(), gate, max_live_agents=1, max_queued=0)
    campaign = holder.campaign
    async with holder:
        await campaign.send(
            "add", actor="h", agents=[{"id": i, "input": i} for i in ("a", "b", "c")]
        )
        await holder.poll()
        # The first it cannot take holds up those after it.
        assert [e.agent for e in await entries(campaign, "agent_held")] == ["b"]
        assert holder._held == ["b", "c"]
        gate.opened.set()
        await holder.idle()
        assert {r.status for r in await campaign.agents()} == {"done"}


# --- a holder killed while it closes a command -----------------------------------------


@pytest.mark.parametrize("dies", ["before_the_marker", "before_the_delete"])
async def test_a_command_is_applied_once_across_a_killed_holder(tmp_path, dies):
    store = Failing(FileStore(tmp_path, fsync=False))
    first = holder_for(store, ScriptedTransport(answers))
    campaign = first.campaign
    async with first:
        await campaign.send("add", actor="h", agents=[{"id": "a", "input": "go"}])
        await first.poll()
        await first.idle()
        key = await campaign.send("message", actor="h", agent="a", text="more")
        if dies == "before_the_marker":
            store.fail = lambda name, k: name == "put" and k.endswith("/applied")
        else:
            store.fail = lambda name, k: name == "delete" and "/events/" in k
        assert await first.poll() == 0  # it failed: tried again by the next
        first.host.runner.inbox = None  # as if the process were gone
        campaign._listener = None
        campaign._logging = False
        first._open = False
        campaign.close()  # its lease is not renewed, nor ended
        await first.host.stop(leave=True)
    second = holder_for(store, ScriptedTransport(answers))
    again = second.campaign
    await second.start(take_over=True)  # its lease is still live
    try:
        await second.resume_agents()  # as a new allocation does
        await second.idle()
        assert await again.commands() == []
        assert len([e for e in await entries(again, "message") if e.detail["command"] == key]) == 1
        record = await again.record("a")
        assert (record.status, record.model_calls) == ("done", 2)
        assert record.output.messages[-1]["content"] == "go / more"
    finally:
        await second.stop()


async def test_an_add_applied_again_queues_nothing_twice():
    store = MemoryStore()
    campaign = Campaign(store, "screen")
    await campaign.open()
    key = "00000000000000000001-x"
    assert await campaign._add([Agent("a", "go")], key) == ["a"]
    await campaign._update("a", lambda old: {**old, "model_calls": 2}, "left")
    assert await campaign._add([Agent("a", "go"), Agent("b", "go")], key) == ["a", "b"]
    assert (await campaign.record("a")).model_calls == 2
    assert await campaign._add([Agent("a", "go")], "another") == []
