"""A campaign's commands, its log and its holder. Any process may send a
campaign a command, into its store; the one process that holds the campaign
applies each once, in the order sent, and logs its outcome, and what the
agents do: they read their messages before their next model call, escalate
to a human, and go on once each escalation is decided. A holder killed while
it closes a command leaves the next to finish it, once."""

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest
from _basics import FAST, ScriptedTransport, reply, thread_session, tool_results, until

from flowgentic.campaign import APPROVED, DENIED, Campaign, Holder, _settle, escalation_id
from flowgentic.door import request_approval
from flowgentic.fleet import Fleet
from flowgentic.host import Agent, AgentHost, Finished
from flowgentic.loop import LoopRunner
from flowgentic.store import FileStore, MemoryStore
from flowgentic.tools import ToolRuntime, task_tool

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


async def landed(campaign):
    """Wait for the log's entries on their way: notes are written a few at a
    time, and a slow machine may not have written one yet."""
    await _settle(lambda: campaign._log_puts)


async def entries(campaign, kind=None):
    await landed(campaign)
    return [e for e in await campaign.log(0, 10_000) if kind in (None, e.kind)]


async def outcome(campaign, key):
    """The log's entry for the command ``key``: its outcome."""
    await landed(campaign)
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


class FailsN(Failing):
    """A store that fails its next ``n`` calls matching ``fail(name, key)``."""

    def __init__(self, store):
        super().__init__(store)
        self.n = 0

    def _call(self, name, key, *args):
        if self.fail is not None and self.n > 0 and self.fail(name, key):
            self.n -= 1
            raise OSError(f"{name} {key} failed")
        return getattr(self.inner, name)(key, *args)

    def keys(self, prefix=""):
        if self.fail is not None and self.n > 0 and self.fail("keys", prefix):
            self.n -= 1
            raise OSError(f"keys {prefix} failed")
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
    # A holder after this one numbers its entries after the last, and fills
    # the gaps a killed holder left: readers go past them.
    again = Campaign(campaign.backend, "screen")
    assert await again._keep_log() == 150
    assert [e.kind for e in await again.log(98, 3)] == ["step", "lost", "step"]
    assert len(await again.log(0, 1_000)) == 150


async def test_a_log_entry_whose_puts_fail_is_written_as_lost_before_the_next():
    store = FailsN(MemoryStore())
    campaign = Campaign(store, "screen")
    await campaign.open()
    await campaign._keep_log()
    await campaign.note("one")
    store.fail, store.n = (lambda name, k: name == "put" and k.endswith("log/000000000002")), 3
    assert await campaign.note("two") == 2  # lost, after three tries
    assert [e.seq for e in await campaign.log(0)] == [1]
    for n in range(3):
        await campaign.note("later", n=n)
    assert [(e.seq, e.kind) for e in await campaign.log(0)] == [
        (1, "one"),
        (2, "lost"),
        (3, "later"),
        (4, "later"),
        (5, "later"),
    ]


async def test_log_entries_are_written_a_few_at_a_time():
    class Slow(MemoryStore):
        def __init__(self):
            super().__init__()
            self.now = self.most = 0
            self.lock = threading.Lock()

        def put_pickled(self, key, data, fence=None):
            if "/log/" in key:
                with self.lock:
                    self.now += 1
                    self.most = max(self.most, self.now)
                time.sleep(0.02)
                with self.lock:
                    self.now -= 1
            super().put_pickled(key, data, fence)

    store = Slow()
    campaign = Campaign(store, "screen", threads=4)
    await campaign.open()
    await campaign._keep_log()
    for n in range(12):
        campaign.note("step", n=n)
    await campaign._flush_log()
    assert 2 <= store.most <= 4
    assert [e.detail["n"] for e in await campaign.log(0)] == list(range(12))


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
        await campaign.add([Agent("b", "go")])
        wake = await campaign.send("wake", actor="h")
        await holder.poll()
        assert (await outcome(campaign, wake)).detail == {
            "command": wake,
            "woken": [],
            "waiting": ["b"],
        }
        with pytest.raises(RuntimeError, match="no host"):
            await holder.idle()


async def test_a_holder_refuses_a_host_that_runs_a_fixed_set_of_agents():
    gate = Gate(answers)
    campaign = Campaign(MemoryStore(), "screen")
    runner = LoopRunner(gate, [], store=campaign.store)
    host = AgentHost(runner, campaign=campaign, stagger=FAST, collector=None)
    await campaign.open()
    run = asyncio.ensure_future(host.run([Agent("a", "go")]))
    await asyncio.wait_for(gate.waiting.wait(), 10)
    with pytest.raises(ValueError, match="fixed set of agents"):
        await Holder(campaign, host, every=3600.0).start()
    assert campaign._listener is None  # nothing held
    gate.opened.set()
    await run


async def test_a_holder_whose_first_look_fails_holds_and_looks_again():
    store = FailsN(MemoryStore())
    store.fail, store.n = (lambda name, k: name == "keys" and k.endswith("/events/")), 1
    holder = holder_for(store, ScriptedTransport(answers))
    campaign = holder.campaign
    async with holder:
        assert holder.running and holder.host.running
        await campaign.send("add", actor="h", agents=[{"id": "a", "input": "go"}])
        assert await holder.poll() == 1
        await holder.idle()
        assert (await campaign.record("a")).status == "done"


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
        assert entry.detail["reason"] == "the host's runner reads no messages: it has no inbox"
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
        assert ended["live"]["cancelled_by"] == sent["live"]
        await campaign.add([Agent("over", "go")])
        await campaign._update("over", lambda old: {**old, "status": "done"}, "x")
        late = await campaign.send("cancel", actor="h", agent="over")
        await holder.poll()
        assert (await outcome(campaign, late)).detail["reason"] == (
            "agent over has ended already: done"
        )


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


async def test_wake_leaves_the_agents_the_host_runs():
    gate = Gate(answers)
    holder = holder_for(MemoryStore(), gate)
    campaign = holder.campaign
    async with holder:
        await campaign.send("add", actor="h", agents=[{"id": "a", "input": "go"}])
        await holder.poll()
        await asyncio.wait_for(gate.waiting.wait(), 10)
        await campaign.add([Agent("b", "two")])
        key = await campaign.send("wake", actor="h")
        await holder.poll()
        assert (await outcome(campaign, key)).detail["woken"] == ["b"]
        gate.opened.set()
        await holder.idle()
        assert len(gate.calls) == 2  # each ran once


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


class Killed(BaseException):
    """The process dies here."""


def kill(holder):
    """What a dead process leaves: nothing in memory runs on."""
    holder.host.runner.inbox = None
    holder.campaign._listener = None
    holder.campaign._logging = False
    holder._open = False
    holder.campaign.close()  # its lease is not renewed, nor ended


async def test_a_holder_killed_before_it_logs_an_outcome_leaves_the_next_to_log_it(tmp_path):
    store = FileStore(tmp_path, fsync=False)
    first = holder_for(store, ScriptedTransport(answers))
    campaign = first.campaign
    async with first:
        await campaign.send("add", actor="h", agents=[{"id": "a", "input": "go"}])
        await first.poll()
        await first.idle()
        key = await campaign.send("message", actor="h", agent="a", text="more")

        async def dies(entry):
            raise Killed

        first._log = dies
        with pytest.raises(Killed):
            await first.poll()
        kill(first)
        await first.host.stop(leave=True)
    assert store.get("campaign/screen/applied")["command"] == key
    second = holder_for(store, ScriptedTransport(answers))
    again = second.campaign
    await second.start(take_over=True)  # its lease is still live
    try:
        assert await again.commands() == []
        assert (await outcome(again, key)).detail["reopened"] is True
        # The agent the command reopened waits for a resume_agents or a wake.
        assert (await again.record("a")).status == "queued"
        assert not second.host.holds("a")
        await second.resume_agents()
        await second.idle()
        assert (await again.record("a")).output.messages[-1]["content"] == "go / more"
    finally:
        await second.stop()


@pytest.mark.parametrize("kind", ["message", "answer"])
async def test_a_reopen_applied_again_after_a_kill_runs_the_agent(tmp_path, kind):
    store = Failing(FileStore(tmp_path, fsync=False))
    model = ScriptedTransport(answers if kind == "message" else asks_first)
    first = holder_for(store, model, [request_approval])
    campaign = first.campaign
    async with first:
        await campaign.send("add", actor="h", agents=[{"id": "a", "input": "go"}])
        await first.poll()
        await first.idle()
        if kind == "message":
            key = await campaign.send("message", actor="h", agent="a", text="more")
        else:
            key = await campaign.send(
                "answer", actor="h", agent="a", call_id="c-approve", decision="approved"
            )
        store.fail = lambda name, k: name == "put" and k.endswith("/applied")
        assert await first.poll() == 0  # killed after its effect, before its marker
        kill(first)
        await first.host.stop(leave=True)
    second = holder_for(store, model, [request_approval])
    await second.start(take_over=True)  # its lease is still live
    try:
        await second.idle()  # no resume_agents: the command gives it the host
        assert (await outcome(second.campaign, key)).detail["reopened"] is True
        record = await second.campaign.record("a")
        assert (record.status, record.model_calls) == ("done", 2)
    finally:
        await second.stop()


# --- a message's effect, once ----------------------------------------------------------


class Dies:
    """A store whose process is killed at the first write ``when(name, key,
    value)`` holds for: neither that write nor any after it lands."""

    def __init__(self, store, when):
        self.inner = store
        self.when = when
        self.dead = False

    def _lands(self, name, key, value=None):
        self.dead = self.dead or self.when(name, key, value)
        return not self.dead

    def get(self, key, default=None):
        return self.inner.get(key, default)

    def put(self, key, value):
        if self._lands("put", key, value):
            self.inner.put(key, value)

    def delete(self, key):
        if self._lands("delete", key):
            self.inner.delete(key)

    def contains(self, key):
        return self.inner.contains(key)

    def keys(self, prefix=""):
        return self.inner.keys(prefix)


async def tasks_holder(store, model, tools):
    """A holder whose host's runner runs task tools, on a session of its own."""
    campaign = Campaign(store, "screen")
    session = await thread_session()
    runtime = ToolRuntime(session, campaign=campaign)
    runner = LoopRunner(model, tools, runtime=runtime, store=campaign.store)
    host = AgentHost(runner, campaign=campaign, stagger=FAST, collector=None)
    holder = Holder(campaign, host, every=3600.0)
    holder.session = session
    return holder


def users(record):
    return [m["content"] for m in record.output.messages if m["role"] == "user"]


async def test_a_message_given_again_after_a_kill_is_taken_once(tmp_path):
    """A process killed after an agent's state, which holds a message, was
    saved, and before its record was: the message is still in the store, and
    the next process gives it again. The agent, resumed from that state,
    leaves it out."""
    release = threading.Event()

    def sim(x: float) -> dict:
        """A simulation."""
        release.wait(10)
        return {"y": x}

    def script(messages):
        n = len(tool_results(messages))
        if n < 2:
            return reply(calls=[(f"c-{n}", "sim", {"x": float(n)})])
        return reply(" / ".join(m["content"] for m in messages if m["role"] == "user"))

    inner = FileStore(tmp_path, fsync=False)

    def killed(name, key, value):  # at the record of its second suspension
        return key.endswith("/agents/a") and (value or {}).get("suspensions") == 2

    tools = [task_tool(sim, suspend=True)]
    first = await tasks_holder(Dies(inner, killed), ScriptedTransport(script), tools)
    campaign = first.campaign
    try:
        async with first:
            await campaign.send("add", actor="h", agents=[{"id": "a", "input": "go"}])
            await first.poll()
            await until(lambda: inner.contains(campaign.agent_key("a")) and inner.get(campaign.agent_key("a"))["status"] == "suspended")
            key = await campaign.send("message", actor="ana", agent="a", text="use 4 cores")
            await first.poll()
            release.set()  # it reads the message, then suspends again, and is killed
            await first.idle()
    finally:
        await first.session.close()
    assert first.campaign.backend.dead
    state = inner.get(f"{campaign.prefix}state/loop/a")
    assert state["read"] == [key]  # its state holds the message
    assert inner.get(campaign.agent_key("a"))["suspensions"] == 1  # its record does not
    assert [m[1] for m in await Campaign(inner, "screen").messages("a")] == [key]

    second = await tasks_holder(inner, ScriptedTransport(script), tools)
    again = second.campaign
    try:
        await second.start(take_over=True)  # the killed holder's lease is still live
        try:
            await second.resume_agents()
            await second.idle()
        finally:
            await second.stop()
    finally:
        await second.session.close()
    record = await again.record("a")
    assert record.status == "done"
    assert users(record) == ["go", "use 4 cores"]  # once
    assert record.output.messages[-1]["content"] == "go / use 4 cores"
    assert await again.messages() == []  # gone with its end
    reads = [e.detail["commands"] for e in await entries(again, "message_read")]
    assert reads == [[key], [key]]  # given in each process, taken once


async def test_a_message_given_again_to_a_run_that_ends_without_asking_leaves_with_its_end(tmp_path):
    """The kill of the test above, with a reply that waits on a task and asks
    for an approval: the resumed run stops on the question without a model
    call, so it never asks its inbox. Its end's history holds the message,
    which leaves the inbox with the end, not at the next start."""
    release = threading.Event()

    def sim(x: float) -> dict:
        """A simulation."""
        release.wait(10)
        return {"y": x}

    def script(messages):
        if not tool_results(messages):
            return reply(calls=[("c-0", "sim", {"x": 0.0})])
        args = {"action": "submit", "reason": "r"}
        return reply(calls=[("c-1", "sim", {"x": 1.0}), ("c-approve", "request_approval", args)])

    inner = FileStore(tmp_path, fsync=False)

    def killed(name, key, value):  # at the record of its second suspension
        return key.endswith("/agents/a") and (value or {}).get("suspensions") == 2

    tools = [task_tool(sim, suspend=True), request_approval]
    first = await tasks_holder(Dies(inner, killed), ScriptedTransport(script), tools)
    campaign = first.campaign
    try:
        async with first:
            await campaign.send("add", actor="h", agents=[{"id": "a", "input": "go"}])
            await first.poll()
            await until(lambda: inner.contains(campaign.agent_key("a")) and inner.get(campaign.agent_key("a"))["status"] == "suspended")
            key = await campaign.send("message", actor="ana", agent="a", text="use 4 cores")
            await first.poll()
            release.set()  # it reads the message, then suspends again, and is killed
            await first.idle()
    finally:
        await first.session.close()
    assert first.campaign.backend.dead
    assert inner.get(f"{campaign.prefix}state/loop/a")["read"] == [key]

    model = ScriptedTransport(script)
    second = await tasks_holder(inner, model, tools)
    again = second.campaign
    try:
        await second.start(take_over=True)  # the killed holder's lease is still live
        try:
            await second.resume_agents()
            await second.idle()
            record = await again.record("a")
            assert record.status == "interrupted" and record.interrupts[0].read == (key,)
            assert model.calls == [] and "a" not in second._asked  # no model call, no inbox
            assert second._pending == {}
            await until(lambda: inner.keys(f"{again.prefix}inbox/") == [])
        finally:
            await second.stop()
    finally:
        await second.session.close()


@pytest.mark.parametrize("how", ["done", "interrupted"])
async def test_a_message_an_ended_agents_history_holds_leaves_the_store_at_the_next_start(tmp_path, how):
    """A process killed after an agent's end was recorded, before the
    messages its history took left the store: the next holder takes them out
    as it starts, and the agent, when it goes on, takes none of them again."""

    def script(messages):  # a note, then an answer or a question
        n = len(tool_results(messages))
        if n == 0:
            return reply(calls=[("c-1", "note_it", {"text": "x"})])
        if n == 1 and how == "interrupted":
            args = {"action": "submit", "reason": "r"}
            return reply(calls=[("c-approve", "request_approval", args)])
        return reply(" / ".join(said(messages)))

    inner = FileStore(tmp_path, fsync=False)

    def killed(name, key, value):
        return name == "delete" and "/inbox/" in key

    gate = Gate(script)
    first = holder_for(Dies(inner, killed), gate, [note_it, request_approval])
    campaign = first.campaign
    async with first:
        await campaign.send("add", actor="h", agents=[{"id": "a", "input": "go"}])
        await first.poll()
        await asyncio.wait_for(gate.waiting.wait(), 10)
        key = await campaign.send("message", actor="ana", agent="a", text="use 4 cores")
        await first.poll()
        gate.opened.set()  # it reads the message before its second model call
        await first.idle()
    assert campaign.backend.dead
    record = await Campaign(inner, "screen").record("a")
    assert record.status == how
    held = record.output.read if how == "done" else record.interrupts[0].read
    assert held == (key,)
    assert [m[1] for m in await Campaign(inner, "screen").messages("a")] == [key]

    model = ScriptedTransport(script)
    second = holder_for(inner, model, [note_it, request_approval])
    again = second.campaign
    await second.start(take_over=True)  # the killed holder's lease is still live
    try:
        assert second._pending == {}
        if how == "done":
            more = await again.send("message", actor="ana", agent="a", text="and 8 more")
        else:
            await again.send("answer", actor="ana", agent="a", call_id="c-approve", decision="approved")
        await second.poll()
        await second.idle()
    finally:
        await second.stop()
    assert await again.messages() == []
    record = await again.record("a")
    assert record.status == "done"
    if how == "done":
        assert users(record) == ["go", "use 4 cores", "and 8 more"]
        assert record.output.read == (key, more)
    else:
        assert users(record) == ["go", "use 4 cores"]
        assert record.output.messages[-1]["content"] == f"go / noted x / use 4 cores / {APPROVED}"
        assert record.output.read == (key,)


class Lags(Dies):
    """A ``Dies`` whose deletes of inbox messages never land, as if still on
    their way when the process is killed."""

    def delete(self, key):
        if "/inbox/" not in key:
            super().delete(key)


async def test_a_message_a_reopened_agents_input_holds_leaves_the_store_at_the_next_start(tmp_path):
    """An agent that ended with a message in its history, reopened by the next
    message before the first one's delete landed, and the process killed:
    the reopened record's input holds the first message's key, and the next
    holder takes that message out as it starts, rather than give it again."""
    inner = FileStore(tmp_path, fsync=False)
    reopened = False

    def killed(name, key, value):  # the write after the reopen's
        nonlocal reopened
        if reopened:
            return True
        reopened = name == "put" and key.endswith("/agents/a") and value.get("reopened") == 1
        return False

    def script(messages):  # a note, then an answer
        if not tool_results(messages):
            return reply(calls=[("c-1", "note_it", {"text": "x"})])
        return reply(" / ".join(said(messages)))

    gate = Gate(script)
    first = holder_for(Lags(inner, killed), gate, [note_it])
    campaign = first.campaign
    async with first:
        await campaign.send("add", actor="h", agents=[{"id": "a", "input": "go"}])
        await first.poll()
        await asyncio.wait_for(gate.waiting.wait(), 10)
        key = await campaign.send("message", actor="ana", agent="a", text="use 4 cores")
        await first.poll()
        gate.opened.set()  # it reads the message before its second model call
        await first.idle()
        assert (await campaign.record("a")).status == "done"
        more = await campaign.send("message", actor="ana", agent="a", text="and 8 more")
        await first.poll()  # reopens it, and the process is killed
        await first.idle()
    assert campaign.backend.dead
    record = await Campaign(inner, "screen").record("a")
    assert (record.status, record.output) == ("queued", None)
    assert record.input["read"] == [key]
    assert sorted(m[1] for m in await Campaign(inner, "screen").messages("a")) == sorted([key, more])

    second = holder_for(inner, ScriptedTransport(script), [note_it])
    again = second.campaign
    await second.start(take_over=True)  # the killed holder's lease is still live
    try:
        assert [k for k, _ in second._pending["a"]] == [more]
        await second.poll()
        await second.idle()
    finally:
        await second.stop()
    assert await again.messages() == []
    record = await again.record("a")
    assert record.status == "done"
    assert users(record) == ["go", "use 4 cores", "and 8 more"]
    assert record.output.read == (key, more)
    reads = [e.detail["commands"] for e in await entries(again, "message_read")]
    assert reads[-1] == [more]  # the next process gives only the new one


async def test_two_escalations_of_one_turn_are_decided_across_a_restart(tmp_path):
    """An agent asks twice in one reply; one escalation is decided, the
    process ends, and the next decides the other: the agent goes on with
    both decisions, once."""

    def asks_twice(messages):
        if not tool_results(messages):
            return reply(
                calls=[
                    ("c-1", "request_approval", {"action": "one", "reason": "r"}),
                    ("c-2", "request_approval", {"action": "two", "reason": "r"}),
                ]
            )
        return reply(" / ".join(said(messages)[1:]))

    store = FileStore(tmp_path, fsync=False)
    first = holder_for(store, ScriptedTransport(asks_twice), [request_approval])
    async with first:
        await first.campaign.send("add", actor="h", agents=[{"id": "a", "input": "go"}])
        await first.poll()
        await first.idle()
        await first.campaign.send("answer", actor="h", agent="a", call_id="c-2", decision="denied", note="no")
        await first.poll()
    record = await first.campaign.record("a")
    assert record.status == "interrupted" and list(record.decisions) == ["c-2"]

    second = holder_for(store, ScriptedTransport(asks_twice), [request_approval])
    again = second.campaign
    async with second:
        key = await again.send("answer", actor="h", agent="a", call_id="c-1", decision="approved")
        await second.poll()
        assert (await outcome(again, key)).detail["reopened"] is True
        await second.idle()
    record = await again.record("a")
    assert record.status == "done" and record.decisions == {}
    assert record.output.messages[-1]["content"] == f"{APPROVED} / {DENIED} no"
    assert [m.get("tool_call_id") for m in record.output.messages if m["role"] == "tool"] == ["c-1", "c-2"]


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


# --- failures and edge cases -----------------------------------------------------------


async def test_a_command_whose_delete_failed_is_only_deleted_at_the_next_look():
    store = Failing(MemoryStore())
    holder = holder_for(store, ScriptedTransport(answers))
    campaign = holder.campaign
    async with holder:
        key = await campaign.send("limits", actor="h", max_live_agents=3)
        store.fail = lambda name, k: name == "delete" and "/events/" in k
        assert await holder.poll() == 0
        assert await holder.poll() == 1
        assert await campaign.commands() == []
        assert (await outcome(campaign, key)).detail["was"] == {"max_live_agents": 5000}


async def test_a_command_the_store_fails_to_read_is_read_again_and_refused_at_its_third():
    store = FailsN(MemoryStore())
    holder = holder_for(store, ScriptedTransport(answers))
    campaign = holder.campaign
    async with holder:
        await campaign.send("add", actor="h", agents=[{"id": "a", "input": "go"}])
        store.fail, store.n = (lambda name, k: name == "get" and "/events/" in k), 1
        assert await holder.poll() == 0
        assert await holder.poll() == 1
        assert (await campaign.record("a")).status == "queued"
        assert await entries(campaign, "refused") == []
        key = await campaign.send("add", actor="h", agents=[{"id": "b", "input": "go"}])
        store.fail, store.n = (lambda name, k: name == "get" and "/events/" in k), 3
        for _ in range(3):
            await holder.poll()
        refused = await outcome(campaign, key)
        assert refused.kind == "refused"
        assert refused.detail["reason"].startswith("RuntimeError: cannot read the command: OSError")


async def test_a_command_that_cannot_be_unpickled_is_refused(tmp_path):
    store = FileStore(tmp_path, fsync=False)
    holder = holder_for(store, ScriptedTransport(answers))
    campaign = holder.campaign
    key = "00000000000000000001-garbled"
    path = store.path(campaign.command_key(key))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"not a pickle")
    async with holder:
        entry = await outcome(campaign, key)
        assert entry.kind == "refused"
        assert entry.detail["reason"].startswith("cannot read the command: UnpicklingError")
        assert await campaign.commands() == []


async def test_a_refused_message_is_not_delivered():
    store = FailsN(MemoryStore())
    holder = holder_for(store, ScriptedTransport(answers))
    campaign = holder.campaign
    async with holder:
        await campaign.send("add", actor="h", agents=[{"id": "a", "input": "go"}])
        await holder.poll()
        await holder.idle()
        key = await campaign.send("message", actor="h", agent="a", text="refused")
        store.fail, store.n = (lambda name, k: name == "put" and k.endswith("/agents/a")), 3
        for _ in range(3):
            await holder.poll()
        assert (await outcome(campaign, key)).kind == "refused"
        assert await campaign.messages("a") == []
        await campaign.send("message", actor="h", agent="a", text="later")
        await holder.poll()
        await holder.idle()
        assert (await campaign.record("a")).output.messages[-1]["content"] == "go / later"


async def test_a_message_read_by_a_run_whose_end_was_not_written_is_read_again():
    failing = {"on": True}

    def flaky(messages):
        if failing["on"] and "steer" in said(messages):
            raise RuntimeError("the model server went away")
        return answers(messages)

    store = FailsN(MemoryStore())
    holder = holder_for(store, ScriptedTransport(flaky))
    campaign = holder.campaign
    async with holder:
        await campaign.send("add", actor="h", agents=[{"id": "a", "input": "go"}])
        await holder.poll()
        await holder.idle()
        await campaign.send("message", actor="h", agent="a", text="steer")
        await holder.poll()  # reopens a, whose run reads it, then fails
        store.fail, store.n = (lambda name, k: name == "put" and k.endswith("/agents/a")), 1
        await holder.idle()
        assert (await campaign.record("a")).status == "queued"  # its end not written
        failing["on"] = False
        await campaign.send("message", actor="h", agent="a", text="again")
        await campaign.send("wake", actor="h", agent="a")
        await holder.poll()
        await holder.idle()
        record = await campaign.record("a")
        assert record.status == "done"
        assert record.output.messages[-1]["content"] == "go / steer / again"
        assert await campaign.messages("a") == []


async def test_the_bound_stops_an_agent_in_a_later_run():
    def a_tool_per_message(messages):
        last = max(i for i, m in enumerate(messages) if m["role"] == "user")
        if not any(m["role"] == "tool" for m in messages[last:]):
            return reply(calls=[(f"c-{len(messages)}", "note_it", {"text": "x"})])
        return answers(messages)

    store = MemoryStore()
    await Campaign(store, "screen").open(limits={"max_model_calls": 3})
    holder = holder_for(store, ScriptedTransport(a_tool_per_message), [note_it])
    campaign = holder.campaign
    async with holder:
        await campaign.send("add", actor="h", agents=[{"id": "a", "input": "go"}])
        await holder.poll()
        await holder.idle()
        assert (await campaign.record("a")).model_calls == 2
        await campaign.send("message", actor="h", agent="a", text="more")
        await holder.poll()
        await holder.idle()
        record = await campaign.record("a")
        # Its third call asks for the tool; a fourth would pass its bound.
        assert (record.status, record.model_calls) == ("failed", 3)
        assert "ModelCallLimitExceeded" in record.error


async def test_an_agent_that_escalates_in_a_later_run_is_answered_by_its_id():
    def asks_after_more(messages):
        if "more" not in said(messages):
            return reply("first")
        if not tool_results(messages):
            args = {"action": "submit", "reason": "more"}
            return reply(calls=[("c-approve", "request_approval", args)])
        return answers(messages)

    holder = holder_for(MemoryStore(), ScriptedTransport(asks_after_more), [request_approval])
    campaign = holder.campaign
    async with holder:
        await campaign.send("add", actor="h", agents=[{"id": "a", "input": "go"}])
        await holder.poll()
        await holder.idle()
        await campaign.send("message", actor="h", agent="a", text="more")
        await holder.poll()
        await holder.idle()
        (asked,) = await entries(campaign, "escalation")
        assert asked.detail["escalation"] == escalation_id("a", 2, "c-approve")
        key = await campaign.send(
            "answer",
            actor="h",
            agent="a",
            call_id="c-approve",
            decision="approved",
            escalation=escalation_id("a", 2, "c-approve"),
        )
        await holder.poll()
        assert (await outcome(campaign, key)).detail["reopened"] is True
        await holder.idle()
        assert (await campaign.record("a")).status == "done"


@pytest.mark.parametrize("how", ["message", "wake"])
async def test_an_agent_answered_at_its_bound_goes_on_once_the_bound_is_raised(how):
    store = MemoryStore()
    await Campaign(store, "screen").open(limits={"max_model_calls": 5})
    holder = holder_for(store, ScriptedTransport(asks_first), [request_approval])
    campaign = holder.campaign
    async with holder:
        await campaign.send("limits", actor="h", max_model_calls=1)
        await campaign.send("add", actor="h", agents=[{"id": "a", "input": "go"}])
        await holder.poll()
        await holder.idle()
        ans = await campaign.send(
            "answer", actor="h", agent="a", call_id="c-approve", decision="approved"
        )
        await holder.poll()
        assert (await outcome(campaign, ans)).detail["reopened"] is False
        assert (await campaign.record("a")).status == "interrupted"
        stuck = await campaign.send("wake", actor="h", agent="a")
        await holder.poll()
        assert "its bound (max_model_calls=1)" in (await outcome(campaign, stuck)).detail["reason"]
        await campaign.send("limits", actor="h", max_model_calls=5)
        if how == "message":
            key = await campaign.send("message", actor="h", agent="a", text="go on")
        else:
            key = await campaign.send("wake", actor="h")
        await holder.poll()
        detail = (await outcome(campaign, key)).detail
        if how == "message":
            assert detail["delivery"] == "it goes on from its decisions"
            assert detail["reopened"] is True
        else:
            assert (detail["woken"], detail["reopened"]) == (["a"], ["a"])
        await holder.idle()
        record = await campaign.record("a")
        assert (record.status, record.model_calls) == ("done", 2)
        heard = record.output.messages[-1]["content"]
        assert heard.startswith(APPROVED)
        assert heard.endswith("go on") == (how == "message")


async def test_an_interrupted_agent_whose_record_kept_no_interrupt_starts_again():
    holder = holder_for(MemoryStore(), ScriptedTransport(answers))
    campaign = holder.campaign
    async with holder:
        await campaign.add([Agent("a", "go")])
        await campaign._update(
            "a", lambda old: {**old, "status": "interrupted", "interrupts": []}, "x"
        )
        key = await campaign.send("message", actor="h", agent="a", text="hi")
        await holder.poll()
        detail = (await outcome(campaign, key)).detail
        assert (detail["delivery"], detail["reopened"]) == ("it starts again from its input", True)
        await holder.idle()
        assert (await campaign.record("a")).output.messages[-1]["content"] == "go / hi"


async def test_interrupts_no_command_answers_are_logged_and_wait_for_their_runner():
    holder = holder_for(MemoryStore(), ScriptedTransport(answers))
    campaign = holder.campaign
    async with holder:
        await campaign.add([Agent("a", "go")])
        asked = SimpleNamespace(value={"question": "which?"})
        await campaign._update(
            "a", lambda old: {**old, "status": "interrupted", "interrupts": [asked]}, "ended"
        )
        (entry,) = await entries(campaign, "escalation")
        assert (entry.agent, entry.detail) == (
            "a",
            {"escalation": None, "request": {"question": "which?"}},
        )
        key = await campaign.send("message", actor="h", agent="a", text="hi")
        wake = await campaign.send("wake", actor="h")
        await holder.poll()
        assert (await outcome(campaign, key)).detail["delivery"] == (
            "once its runner's interrupts are resumed: no command answers them"
        )
        assert (await outcome(campaign, wake)).detail == {"command": wake, "woken": []}
        assert (await campaign.record("a")).status == "interrupted"


async def test_a_reopen_waits_for_no_record_written_since_it_was_read():
    holder = holder_for(MemoryStore(), ScriptedTransport(answers))
    campaign = holder.campaign
    async with holder:
        await campaign.send("add", actor="h", agents=[{"id": "a", "input": "go"}])
        await holder.poll()
        await holder.idle()
        call = campaign._call

        async def meanwhile(name, key, *args, **kw):
            if name == "put" and "/inbox/" in key:  # the message, before the reopen
                old = await call("get", campaign.agent_key("a"))
                await call("put", campaign.agent_key("a"), {**old, "updated": 0.0})
            return await call(name, key, *args, **kw)

        campaign._call = meanwhile
        key = await campaign.send("message", actor="h", agent="a", text="late")
        await holder.poll()
        campaign._call = call
        detail = (await outcome(campaign, key)).detail
        assert (detail["reopened"], detail["delivery"]) == (False, "before its next model call")
        assert (await campaign.record("a")).status == "done"


class Deaf:
    """A runner with an inbox it never asks. Each run waits for ``go``, then
    finishes with its input as its history."""

    def __init__(self):
        self.inbox = None
        self.started = asyncio.Event()
        self.go = asyncio.Event()

    async def start(self, agent):
        self.started.set()
        await self.go.wait()
        self.go.clear()
        history = agent.input if isinstance(agent.input, list) else []
        return Finished(SimpleNamespace(messages=[*history, {"role": "user", "content": "x"}]))

    async def resume(self, agent, done):
        raise AssertionError("nothing suspends")


async def test_an_agent_goes_on_with_messages_unread_only_if_its_run_asked_its_inbox():
    campaign = Campaign(MemoryStore(), "screen")
    runner = Deaf()
    host = AgentHost(runner, campaign=campaign, stagger=FAST, collector=None)
    holder = Holder(campaign, host, every=3600.0)
    async with holder:
        await campaign.send("add", actor="h", agents=[{"id": "a", "input": "go"}])
        await holder.poll()
        await asyncio.wait_for(runner.started.wait(), 10)
        assert runner.inbox("a") == []  # this run asks, once
        runner.started.clear()
        runner.go.set()
        await holder.idle()
        await campaign.send("message", actor="h", agent="a", text="m1")
        await holder.poll()  # reopens a; its next run never asks
        await asyncio.wait_for(runner.started.wait(), 10)
        await campaign.send("message", actor="h", agent="a", text="m2")
        await holder.poll()
        runner.go.set()
        await asyncio.wait_for(holder.idle(), 5)
        assert await entries(campaign, "agent_reopened") == []
        assert len(await campaign.messages("a")) == 2  # kept for a run that reads


async def test_a_fleet_counts_no_error_for_an_agent_at_its_bound():
    campaign = Campaign(MemoryStore(), "screen")
    await campaign.open(limits={"max_model_calls": 1})
    fleet = Fleet([ScriptedTransport(tool_then_answer)])
    runner = LoopRunner(fleet, [note_it], store=campaign.store)
    host = AgentHost(runner, campaign=campaign, stagger=FAST, collector=None)
    await host.run([Agent("a", "go")])
    record = await campaign.record("a")
    assert record.status == "failed" and "ModelCallLimitExceeded" in record.error
    assert record.model_calls == 1
    assert fleet.stats()["errors"] == {}


# --- waits for what is on its way ------------------------------------------------------
#
# A future in a set that its own callback takes it out of: once it ends, the
# callback is queued, and runs only when the event loop next runs. Since
# Python 3.12, ``gather`` of futures that have all ended returns without
# yielding to the loop, so a wait that loops until the set is empty never ends.


@pytest.fixture
def no_spin(monkeypatch):
    """``asyncio.gather``, failing a wait that calls it again and again."""
    gather = asyncio.gather
    calls = []

    def counted(*aws, **kwargs):
        calls.append(len(aws))
        assert len(calls) < 1000, "the wait calls gather again and again"
        return gather(*aws, **kwargs)

    monkeypatch.setattr(asyncio, "gather", counted)
    return calls


def ended(add, remove):
    """A future put in a set by ``add``, ended, its ``remove`` queued."""
    future = asyncio.get_running_loop().create_future()
    add(future)
    future.add_done_callback(remove)
    future.set_result(None)
    return future


async def test_a_wait_ends_for_futures_that_ended_before_their_callbacks_ran(no_spin):
    campaign = Campaign(MemoryStore(), "screen")
    ended(campaign._log_puts.add, campaign._log_puts.discard)
    await campaign._flush_log()
    ended(campaign._kept.add, campaign._kept.discard)
    ended(lambda f: campaign._writes.__setitem__("a", f), lambda f: campaign._written("a", f))
    await campaign.flush()
    ended(campaign._log_puts.add, campaign._log_puts.discard)
    await landed(campaign)
    assert len(no_spin) <= 3  # a round each at most


async def test_a_wait_takes_the_errors_of_the_futures_that_ended(no_spin):
    campaign = Campaign(MemoryStore(), "screen")
    failed = asyncio.get_running_loop().create_future()
    campaign._kept.add(failed)
    failed.add_done_callback(campaign._kept.discard)
    failed.set_exception(RuntimeError("the store went away"))
    await campaign.flush()
    assert failed._log_traceback is False  # taken: no "never retrieved" warning


async def test_a_wait_goes_on_for_the_futures_that_start_meanwhile(no_spin):
    loop = asyncio.get_running_loop()
    pending = set()
    first, second = loop.create_future(), loop.create_future()
    pending.add(first)
    first.add_done_callback(pending.discard)
    second.add_done_callback(pending.discard)

    def then():
        pending.add(second)
        first.set_result(None)
        # After the wait has woken for ``first``: one that took ``pending()``
        # once, and waited for it, would end before ``second`` does.
        loop.call_later(0.05, second.set_result, None)

    loop.call_soon(then)
    await _settle(lambda: pending)
    assert first.done() and second.done()


async def test_a_holder_stops_with_a_task_that_ends_as_it_stops(no_spin):
    campaign = Campaign(MemoryStore(), "screen")
    holder = Holder(campaign)
    await holder.start()
    future = asyncio.get_running_loop().create_future()
    holder._track(future)
    # It ends as the holder's look does, just before ``stop`` goes on: its
    # callback is queued behind ``stop``.
    holder._watch.add_done_callback(lambda _: future.set_result(None))
    await holder.stop()
    assert future.done() and not holder.running

