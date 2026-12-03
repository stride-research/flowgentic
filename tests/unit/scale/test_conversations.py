"""Conversations: a called agent that goes on from one message to the next, on
Flowgentic's loop, with the in-process transport: state per conversation,
answers that resume the step, expiry, the bound, and one message at a time."""

import asyncio
import math
import time

import pytest
from _basics import ScriptedTransport, reply, until

from flowgentic.fleet import Fleet
from flowgentic.host import Agent, AgentHost, Stagger
from flowgentic.loop import NOT_ANSWERED, InboxMessage, Interrupt, LoopRunner
from flowgentic.store import MemoryStore
from flowgentic.tools import (
    AgentCall,
    AgentReply,
    ConversationRefused,
    Conversations,
    InProcessAgents,
    ToolRuntime,
    Turn,
    agent_tool,
)

SERVE = Stagger(batch=1_000, interval_s=0.0)


class Watched(MemoryStore):
    """A store that records the most conversation states it held at once."""

    def __init__(self):
        super().__init__()
        self.most = 0

    def put(self, key, value):
        super().put(key, value)
        self.most = max(self.most, len(self.conversations()))

    def conversations(self):
        return sorted(k for k in self.keys() if k.startswith("conversation/"))


def users(messages):
    return [m["content"] for m in messages if m["role"] == "user"]


def echo(messages):
    """Answers with every user message it has seen in its conversation."""
    return reply("seen: " + " | ".join(users(messages)))


def ask(question: str) -> str:
    """Ask the caller a question."""
    raise Interrupt(question)


def asks_first(messages):
    """Asks for a size, then answers with the tool's result."""
    last = messages[-1]
    if last["role"] == "tool":
        return reply(f"made it {last['content']}")
    return reply(calls=[("q1", "ask", {"question": "which size?"})])


def failing(messages):
    if users(messages)[-1] == "boom":
        raise RuntimeError("the model is down")
    return echo(messages)


class Served:
    """A serving host whose called agents keep conversations. With ``call``, an
    agent tool, they call one another through the same transport."""

    def __init__(self, script=echo, *, idle_s=60.0, max_saved=100, latency_s=0.0, tools=(), call=None, model=None):
        self.model = model or ScriptedTransport(script, latency_s=latency_s)
        self.store = Watched()
        self.host = AgentHost(None, stagger=SERVE)
        self.transport = InProcessAgents(self.host)
        self.runtime = None if call is None else ToolRuntime(agents=self.transport)
        tools = [*tools, *([] if call is None else [call])]
        self.runner = LoopRunner(self.model, tools, runtime=self.runtime, store=self.store)
        self.host.runner = self.runner
        self.conversations = Conversations(self.runner, idle_s=idle_s, max_saved=max_saved)
        self.transport.conversations = self.conversations
        self.keys = iter(range(1_000_000))

    async def say(self, message, conversation=None, agent="b"):
        """One message to ``agent``, to its reply."""
        call = AgentCall(agent, message, key=f"k{next(self.keys)}", conversation=conversation)
        sent = await self.transport.send(call)
        if sent.ended:
            return sent
        return await self.transport.fetch(call, sent.task_id)


# --- state per conversation --------------------------------------------------------


async def test_two_messages_in_one_conversation_share_state():
    served = Served()
    async with served.host:
        first = await served.say("hello")
        second = await served.say("again", first.conversation)

    assert first.status == second.status == "completed"
    assert first.text == "seen: hello"
    assert second.text == "seen: hello | again"
    assert first.conversation is not None and second.conversation == first.conversation
    assert first.task_id != second.task_id  # a run per message
    # The second message's model call saw the whole conversation.
    sent = served.model.calls[1][0]
    assert [m["role"] for m in sent] == ["user", "assistant", "user"]
    assert served.store.conversations() == [f"conversation/b/{first.conversation}"]
    assert sorted(served.store.keys()) == served.store.conversations()  # no suspension state left
    stats = served.conversations.stats()
    assert stats["started"] == 1 and stats["turns"] == 2 and stats["kept"] == 1


async def test_a_conversation_takes_an_inbox_message_once_across_its_turns():
    """An inbox that gives a message again, as an ``InboxMessage``: the
    conversation's state keeps the keys its history took, and a later turn
    takes none of them again."""
    served = Served()
    served.runner.inbox = lambda agent_id: [InboxMessage("k1", "use x=2")]
    async with served.host:
        first = await served.say("hello")
        second = await served.say("again", first.conversation)
    assert first.text == "seen: hello | use x=2"
    assert second.text == "seen: hello | use x=2 | again"
    (key,) = served.store.conversations()
    assert served.store.get(key)["read"] == ["k1"]


async def test_two_conversations_are_kept_apart():
    served = Served()
    async with served.host:
        a1 = await served.say("one")
        b1 = await served.say("two")
        other = await served.say("three", agent="c")
        a2 = await served.say("four", a1.conversation)
        b2 = await served.say("five", b1.conversation)

    assert len({a1.conversation, b1.conversation, other.conversation}) == 3
    assert a2.text == "seen: one | four"
    assert b2.text == "seen: two | five"
    assert other.text == "seen: three"
    assert len(served.store.conversations()) == 3
    assert f"conversation/c/{other.conversation}" in served.store.conversations()


async def test_a_message_naming_a_conversation_not_kept_is_lost():
    served = Served()
    async with served.host:
        out = await served.say("hello", "never-started")
    assert out == AgentReply("lost", out.text, conversation="never-started")
    assert "not kept here" in out.text
    assert served.model.calls == [] and served.transport.stats()["sent"] == 0


async def test_without_a_registry_a_conversation_only_labels_the_call():
    """No registry: each call starts afresh, as before conversations; the
    conversation it names reaches its run's lineage, and nothing is kept."""
    results = []
    host = AgentHost(
        LoopRunner(ScriptedTransport(echo)), stagger=SERVE, on_done=lambda r, out: results.append(r)
    )
    transport = InProcessAgents(host)
    outs = []
    async with host:
        for key, message in (("k1", "hi"), ("k2", "again")):
            call = AgentCall("b", message, key=key, conversation="c1")
            sent = await transport.send(call)
            outs.append(await transport.fetch(call, sent.task_id))
    assert [o.text for o in outs] == ["seen: hi", "seen: again"]
    assert all(o.ok and o.conversation is None for o in outs)
    assert [r.conversation for r in results] == ["c1", "c1"]  # its lineage


async def test_a_failed_turn_leaves_the_conversation_as_it_was():
    """A turn that fails saves nothing: the next message goes on from the last
    turn that ended. A first turn that fails leaves no conversation."""
    served = Served(failing)
    async with served.host:
        first = await served.say("hello")
        failed = await served.say("boom", first.conversation)
        after = await served.say("again", first.conversation)
        lone = await served.say("boom")
        gone = await served.say("hi", lone.conversation)
        await until(lambda: served.conversations.stats()["kept"] == 1)

    assert failed.status == "failed" and "model is down" in failed.text
    assert failed.conversation == first.conversation
    assert after.text == "seen: hello | again"  # "boom" was never kept
    assert lone.status == "failed" and gone.status == "lost"
    assert served.store.conversations() == [f"conversation/b/{first.conversation}"]


# --- an answer resumes the step ----------------------------------------------------


async def test_an_answer_resumes_the_step_as_the_tool_calls_result():
    served = Served(asks_first, tools=[ask])
    async with served.host:
        asked = await served.say("make me a shirt")
        saved = served.store.get(f"conversation/b/{asked.conversation}")
        answered = await served.say("large", asked.conversation)
        again = await served.say("thanks", asked.conversation)

    assert asked.status == "input_required" and asked.text == "which size?"
    assert saved["asking"] == ["q1"]
    assert answered == AgentReply("completed", "made it large", answered.task_id, conversation=asked.conversation)
    # The answer went to the model as the result of the call that asked, not
    # as a user message.
    sent = served.model.calls[1][0]
    assert [m["role"] for m in sent] == ["user", "assistant", "tool"]
    assert sent[-1] == {"role": "tool", "tool_call_id": "q1", "content": "large"}
    # The next message is a new user message again, and this agent asks again.
    assert [m["role"] for m in served.model.calls[2][0]][-1] == "user"
    assert again.status == "input_required"
    assert served.runner.stats()["interrupts"] == 2


async def test_a_caller_answers_a_question_in_the_same_conversation():
    """A caller whose tool lets its model name a conversation reads the
    question and the conversation, and answers in it."""
    served = Served(asks_first, tools=[ask])
    seen = []

    def caller(messages):
        results = [m["content"] for m in messages if m["role"] == "tool"]
        seen.append(results)
        if not results:
            return reply(calls=[("c1", "call_agent", {"agent_id": "b", "message": "a shirt"})])
        if len(results) == 1:
            conversation = results[0].rsplit("conversation: ", 1)[1].split(";")[0]
            return reply(calls=[("c2", "call_agent", {"agent_id": "b", "message": "large", "conversation": conversation})])
        return reply(results[-1].split("\n")[0])

    runtime = ToolRuntime(agents=served.transport)
    runner = LoopRunner(ScriptedTransport(caller), [agent_tool(conversations=True)], runtime=runtime)
    outputs = {}
    async with served.host:
        report = await AgentHost(runner, on_done=lambda r, out: outputs.__setitem__(r.id, out)).run([Agent("a", "go")])

    assert report.finished == 1
    question = seen[1][0]
    assert question.startswith("call_agent: the agent asks for input: which size?")
    assert "answer in this conversation" in question
    assert outputs["a"].messages[-1]["content"] == "made it large"
    assert served.conversations.stats()["started"] == 1  # one conversation, two messages


async def test_a_turn_that_suspends_saves_its_conversation_when_it_ends():
    """A called agent whose turn suspends, on a call of its own, goes on with its
    conversation once resumed: the turn's state is saved when the turn ends."""

    def relay(messages):
        if messages[-1]["role"] == "tool":
            return reply(f"relayed: {messages[-1]['content']}")
        said = users(messages)[-1]
        if said.startswith("to "):
            return reply(calls=[("r1", "call_agent", {"agent_id": said[3:], "message": "hi"})])
        return echo(messages)

    served = Served(relay, call=agent_tool(suspend=True))
    async with served.host:
        first = await served.say("to c")
        second = await served.say("and you?", first.conversation)

    assert first.text == "relayed: seen: hi"
    assert served.runner.suspensions == 1
    assert second.text == "seen: to c | and you?"
    assert sorted(served.store.keys()) == served.store.conversations()  # the suspension's state went


class Slow(ScriptedTransport):
    """A model that takes ``seconds`` to answer the message ``slow``, and notes
    when each call came, on the loop's clock."""

    def __init__(self, script, seconds=0.3):
        super().__init__(script)
        self.seconds = seconds
        self.times = []

    async def complete(self, messages, tools=None, **kwargs):
        self.times.append(asyncio.get_running_loop().time())
        if users(messages)[-1] == "slow":
            await asyncio.sleep(self.seconds)
        return await super().complete(messages, tools, **kwargs)


async def test_a_reply_that_asks_and_calls_waits_for_its_call_first():
    """A reply that asks a question and calls another agent at once: the turn
    suspends on the call first, then asks, with the call's reply in its
    history; the answer goes on from there, and the call is sent once."""

    def both(messages):
        said, last = users(messages)[-1], messages[-1]
        if said == "slow":
            return reply("slow done")
        if last["role"] == "user":
            return reply(
                calls=[
                    ("r1", "call_agent", {"agent_id": "c", "message": "slow"}),
                    ("q1", "ask", {"question": "which?"}),
                ]
            )
        return reply(" + ".join(m["content"] for m in messages if m["role"] == "tool"))

    served = Served(model=Slow(both), tools=[ask], call=agent_tool(suspend=True))
    async with served.host:
        asked = await served.say("go")
        answered = await served.say("big", asked.conversation)
    assert asked.status == "input_required" and asked.text == "which?"
    assert answered.text == "slow done + big"
    assert served.runtime.stats()["agent_calls"] == 1  # c got one message
    assert served.runner.suspensions == 1  # the asking turn waited on the call
    asked_with = served.store.get(f"conversation/b/{asked.conversation}")  # gone: answered
    assert asked_with is None or "asking" not in asked_with
    assert sorted(served.store.keys()) == served.store.conversations()


async def test_the_next_turn_waits_for_a_cancelled_turns_run_to_end():
    """A cancelled turn frees its conversation at once, but its run takes a
    while to end: the next message's turn starts once it has."""
    ended = []
    started = []

    async def linger(seconds: float) -> str:
        """Takes its time, even to stop."""
        started.append(True)
        try:
            await asyncio.sleep(seconds)
        except asyncio.CancelledError:
            await asyncio.sleep(0.2)
            ended.append(asyncio.get_running_loop().time())
            raise
        return "done"

    def script(messages):
        if messages[-1]["role"] == "user" and users(messages)[-1] == "linger":
            return reply(calls=[("l1", "linger", {"seconds": 5})])
        return echo(messages)

    served = Served(model=Slow(script), tools=[linger])
    async with served.host:
        first = await served.say("hello")
        call = AgentCall("b", "linger", key="linger", conversation=first.conversation)
        sent = await served.transport.send(call)
        await until(lambda: started)
        await served.transport.cancel(call, sent.task_id)
        await asyncio.sleep(0)  # the cancelled run's future frees the conversation
        after = await served.say("after", first.conversation)  # accepted at once
    assert ended and served.model.times[-1] > ended[0]
    assert after.text == "seen: hello | after"


# --- one message at a time ---------------------------------------------------------


async def test_a_second_message_while_one_runs_is_busy():
    served = Served(latency_s=0.2)
    async with served.host:
        first = await served.say("hello")
        call = AgentCall("b", "slow", key="slow", conversation=first.conversation)
        running = await served.transport.send(call)
        busy = await served.say("meanwhile", first.conversation)
        other = await served.say("elsewhere")  # another conversation goes on
        again = await served.transport.send(call)  # the same key: the same task
        done = await served.transport.fetch(call, running.task_id)
        after = await served.say("now", first.conversation)

    assert running.status == "working" and running.conversation == first.conversation
    assert busy.status == "busy" and "has a message running" in busy.text
    assert busy.conversation == first.conversation
    assert other.ok
    assert again.task_id == running.task_id
    assert done.text == "seen: hello | slow"
    assert after.text == "seen: hello | slow | now"  # "meanwhile" never ran
    assert served.conversations.stats()["busy"] == 1


async def test_a_cancelled_turn_frees_its_conversation():
    served = Served(latency_s=5.0)
    async with served.host:
        call = AgentCall("b", "hello", key="k")
        sent = await served.transport.send(call)
        await asyncio.sleep(0.05)
        await served.transport.cancel(call, sent.task_id)
        out = await served.transport.fetch(call, sent.task_id)
        await until(lambda: served.conversations.stats()["kept"] == 0)
    assert out.status == "canceled" and out.conversation == sent.conversation
    assert served.store.conversations() == []


# --- expiry and the bound ----------------------------------------------------------


async def test_a_conversation_expires_after_its_idle_time():
    served = Served(idle_s=0.1)
    async with served.host:
        first = await served.say("hello")
        kept = await served.say("again", first.conversation)  # used again in time
        assert served.store.conversations() != []
        await until(lambda: served.store.conversations() == [], seconds=5)
        late = await served.say("still there?", first.conversation)

    assert kept.text == "seen: hello | again"
    assert late.status == "lost"
    stats = served.conversations.stats()
    assert stats["expired"] == 1 and stats["kept"] == 0 and stats["lost"] == 1


async def test_a_conversation_past_its_idle_time_is_lost_before_any_sweep():
    """A message that comes after the idle time finds the conversation expired,
    whether or not its delete has run yet."""
    served = Served(idle_s=0.1)
    async with served.host:
        first = await served.say("hello")
        served.conversations._timer.cancel()  # no sweep: only the message sees it
        await asyncio.sleep(0.15)
        late = await served.say("hi", first.conversation)
    assert late.status == "lost" and "expired" in late.text
    assert served.store.conversations() == []


async def test_at_the_bound_a_new_conversation_is_busy_and_nothing_runs():
    served = Served(max_saved=2, idle_s=math.inf)
    async with served.host:
        one = await served.say("one")
        two = await served.say("two")
        calls = len(served.model.calls)
        full = await served.say("three")
        on = await served.say("more", one.conversation)  # kept ones go on
    assert full.status == "busy" and "max_saved=2" in full.text and full.conversation is None
    assert len(served.model.calls) == calls + 1  # "three" never ran
    assert on.text == "seen: one | more" and two.ok
    assert served.store.most == 2
    assert served.conversations.stats()["full"] == 1


async def test_at_the_bound_expired_conversations_make_room():
    served = Served(max_saved=2, idle_s=0.3)
    async with served.host:
        old = await served.say("one")
        time.sleep(0.2)  # the loop held: no sweep runs
        new = await served.say("two")
        time.sleep(0.15)  # "one" has expired, "two" has not, and no sweep ran
        # The new conversation's send finds the bound before any sweep runs:
        # the bound expires "one".
        three = await served.say("three")
        gone = await served.say("hi", old.conversation)
        still = await served.say("hi", new.conversation)
    assert three.ok
    assert gone.status == "lost"
    assert still.text == "seen: two | hi"
    assert served.store.most == 2
    assert served.conversations.stats()["expired"] == 1


async def test_a_turn_running_counts_against_the_bound():
    served = Served(max_saved=1, idle_s=math.inf, latency_s=0.2)
    async with served.host:
        call = AgentCall("b", "slow", key="slow")
        running = await served.transport.send(call)
        full = await served.say("other")
        await served.transport.fetch(call, running.task_id)
    assert full.status == "busy"


async def test_aclose_deletes_every_conversation_and_takes_no_more():
    served = Served(latency_s=0.2)
    async with served.host:
        idle = await served.say("one")
        call = AgentCall("b", "slow", key="slow")
        running = await served.transport.send(call)
        assert await served.conversations.aclose() == 1  # the idle one, now
        late = await served.say("hi", idle.conversation)
        new = await served.say("hi")
        done = await served.transport.fetch(call, running.task_id)
        await until(lambda: served.store.conversations() == [])  # the running one, once it ends
    assert late.status == new.status == "lost"
    assert done.ok  # its turn ran to its end
    assert served.conversations.stats()["kept"] == 0


# --- the registry ------------------------------------------------------------------


async def test_the_registry_checks_its_settings_and_its_runner():
    runner = LoopRunner(ScriptedTransport(echo))
    with pytest.raises(TypeError, match="keeps no conversations"):
        Conversations(object(), idle_s=1, max_saved=1)
    with pytest.raises(ValueError, match="idle_s"):
        Conversations(runner, idle_s=0, max_saved=1)
    with pytest.raises(ValueError, match="max_saved"):
        Conversations(runner, idle_s=1, max_saved=0)
    host = AgentHost(LoopRunner(ScriptedTransport(echo)))
    with pytest.raises(ValueError, match="not the host's"):
        InProcessAgents(host, conversations=Conversations(runner, idle_s=1, max_saved=1))


async def test_the_registry_by_itself():
    """What a transport across processes uses: begin, end and release."""
    runner = LoopRunner(ScriptedTransport(echo))
    conversations = Conversations(runner, idle_s=60, max_saved=1)
    c = await conversations.begin("b", None)
    with pytest.raises(ConversationRefused) as busy:
        await conversations.begin("b", c)
    assert busy.value.status == "busy"
    conversations.release("b", c)  # never ran: not kept
    assert len(conversations) == 0
    with pytest.raises(ConversationRefused) as lost:
        await conversations.begin("b", c)
    assert lost.value.status == "lost"
    c = await conversations.begin("b", None)
    conversations.end("b", c, kept=True)
    assert ("b", c) in conversations and await conversations.begin("b", c) == c
    conversations.release("b", c)  # kept: idle again
    assert conversations.stats()["idle"] == 1
    assert await conversations.aclose() == 1


async def test_a_turn_input_keeps_the_transports_input():
    """With ``input``, a called run's turn carries what it makes of the call,
    for any message but an answer."""
    seen = []

    class Seeing(LoopRunner):
        async def start(self, agent):
            seen.append(agent.input)
            return await super().start(agent)

    host = AgentHost(None, stagger=SERVE)
    host.runner = Seeing(ScriptedTransport(echo))
    conversations = Conversations(host.runner, idle_s=60, max_saved=10)
    transport = InProcessAgents(host, input=lambda call: [("user", call.message.upper())], conversations=conversations)
    async with host:
        call = AgentCall("b", "hi", key="k")
        sent = await transport.send(call)
        out = await transport.fetch(call, sent.task_id)
    assert seen == [Turn("b", sent.conversation, "hi", [("user", "HI")], last="new")]
    assert out.text == "seen: HI"


# --- edges found in review ---------------------------------------------------------


async def test_an_answer_has_its_own_model_call_budget():
    """An answer runs with a fresh budget, so an agent at its limit when it
    asked still gets to use the answer, and later messages go on."""
    served = Served(asks_first, tools=[ask])
    served.runner.max_model_calls = 1
    async with served.host:
        asked = await served.say("make me a shirt")
        answered = await served.say("large", asked.conversation)
        later = await served.say("thanks", asked.conversation)
    assert asked.status == "input_required"
    assert answered.status == "completed" and answered.text == "made it large"
    assert later.status == "input_required"  # it asks again, as before


async def test_a_conversation_released_after_aclose_is_deleted():
    """A transport that took a message, then never ran it, after the
    campaign's end: the conversation goes, it does not stay kept."""
    runner = LoopRunner(ScriptedTransport(echo), store=MemoryStore())
    conversations = Conversations(runner, idle_s=60, max_saved=10)
    c = await conversations.begin("b", None)
    conversations.end("b", c, kept=True)
    runner.store.put(runner.conversation_key("b", c), {"messages": []})
    again = await conversations.begin("b", c)
    await conversations.aclose()
    conversations.release("b", again)
    await until(lambda: runner.store.keys() == [])
    assert len(conversations) == 0


async def test_a_released_conversation_keeps_its_idle_time():
    """A message taken and never run does not make its conversation younger."""
    runner = LoopRunner(ScriptedTransport(echo), store=MemoryStore())
    conversations = Conversations(runner, idle_s=0.2, max_saved=10)
    c = await conversations.begin("b", None)
    conversations.end("b", c, kept=True)
    await asyncio.sleep(0.12)
    conversations.release("b", await conversations.begin("b", c))
    await asyncio.sleep(0.12)  # 0.24 s since its last turn
    with pytest.raises(ConversationRefused) as lost:
        await conversations.begin("b", c)
    assert lost.value.status == "lost"


async def test_a_repeat_while_a_new_conversation_waits_is_the_same_call():
    """Two sends of one key while the first waits for room: one run."""
    served = Served(max_saved=1, idle_s=0.05)
    async with served.host:
        await served.say("one")
        # Expired, and not yet swept: the loop is held past its time, and the
        # sends below run before the sweep's timer.
        time.sleep(0.1)
        call = AgentCall("b", "two", key="same")
        a, b = await asyncio.gather(served.transport.send(call), served.transport.send(call))
        out = await served.transport.fetch(call, a.task_id)
    assert a.task_id is not None and b.task_id == a.task_id
    assert out.text == "seen: two"
    assert served.transport.sent == 2 and served.transport.repeats == 1


async def test_forget_waits_for_a_running_turn():
    """Deleting a conversation while its turn runs: the delete comes after the
    turn's save, so nothing is left behind."""
    served = Served(latency_s=0.2, idle_s=math.inf)
    async with served.host:
        first = await served.say("hello")
        call = AgentCall("b", "slow", key="slow", conversation=first.conversation)
        sent = await served.transport.send(call)
        await until(lambda: len(served.model.calls) == 2)  # the turn runs
        await served.runner.forget("b", first.conversation)
        await served.transport.fetch(call, sent.task_id)
    assert served.store.conversations() == []


async def test_a_turns_model_calls_name_the_conversation(span_exporter):
    """Through a fleet, a model call of a conversation's turn is a ``chat``
    span whose ``gen_ai.conversation.id`` is the conversation, the same over
    its turns; an agent that is no conversation's turn names its own id."""
    served = Served(model=Fleet([ScriptedTransport(echo)], name="turns"))
    async with served.host:
        first = await served.say("hello")
        await served.say("again", first.conversation)
        await served.host.submit(Agent("plain", "hi"))
    spans = span_exporter.get_finished_spans()
    named = [
        s.attributes["gen_ai.conversation.id"]
        for s in spans
        if s.attributes.get("flowgentic.fleet.name") == "turns"
    ]
    assert named == [first.conversation, first.conversation, "plain"]
    # The called runs' own spans name it too, a new conversation's included.
    invoked = [
        s.attributes.get("gen_ai.conversation.id")
        for s in spans
        if s.attributes.get("gen_ai.operation.name") == "invoke_agent"
        and s.attributes.get("gen_ai.agent.name") == "b"
    ]
    assert invoked == [first.conversation, first.conversation]


class Gated(LoopRunner):
    """A runner whose deletes wait until ``gate`` is set."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.gate = asyncio.Event()

    async def forget(self, agent_id, conversation):
        await self.gate.wait()
        await super().forget(agent_id, conversation)


def gated(**settings):
    host = AgentHost(None, stagger=SERVE)
    host.runner = Gated(ScriptedTransport(echo), store=MemoryStore())
    conversations = Conversations(host.runner, **settings)
    return host, InProcessAgents(host, conversations=conversations), conversations


async def say_to(transport, message, key, conversation=None):
    call = AgentCall("b", message, key=key, conversation=conversation)
    sent = await transport.send(call)
    return sent if sent.ended else await transport.fetch(call, sent.task_id)


async def test_a_cancelled_aclose_still_deletes():
    host, transport, conversations = gated(idle_s=60, max_saved=10)
    async with host:
        await say_to(transport, "one", "k1")
    closing = asyncio.create_task(conversations.aclose())
    await asyncio.sleep(0.01)  # its delete waits at the gate
    closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closing
    host.runner.gate.set()
    await until(lambda: host.runner.store.keys() == [])
    assert conversations.stats()["deleted"] == 1


async def test_a_send_cancelled_while_it_waits_for_room_leaves_nothing_taken():
    """At the bound, a new conversation's send waits for an expired one's
    delete; cancelled meanwhile, it holds nothing, and the delete goes on."""
    host, transport, conversations = gated(idle_s=0.05, max_saved=1)
    async with host:
        await say_to(transport, "one", "k1")
        time.sleep(0.1)  # expired; the sends below run before the sweep
        call = AgentCall("b", "two", key="same")
        first = asyncio.create_task(transport.send(call))
        await asyncio.sleep(0.01)  # waiting for the delete, at the gate
        second = asyncio.create_task(transport.send(call))
        await asyncio.sleep(0.01)  # waiting for the first send
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        refused = await second  # the delete still runs: no room yet
        host.runner.gate.set()
        await until(lambda: len(conversations) == 0)
        third = await say_to(transport, "three", "k3")
    assert refused.status == "busy" and refused.task_id is None
    assert host.runner.store.keys() == [f"conversation/b/{third.conversation}"]
    assert third.status == "completed"
    assert conversations.stats()["expired"] == 1


async def test_any_error_from_the_host_frees_the_conversation():
    served = Served()
    async with served.host:
        first = await served.say("one")
        submit = served.host.submit

        def broken(*args, **kwargs):
            raise TypeError("broken")

        served.host.submit = broken
        with pytest.raises(TypeError):
            await served.transport.send(AgentCall("b", "x", key="kx", conversation=first.conversation))
        with pytest.raises(TypeError):
            await served.transport.send(AgentCall("b", "y", key="ky"))
        served.host.submit = submit
        assert served.conversations.stats()["running"] == 0 and len(served.conversations) == 1
        again = await served.say("two", first.conversation)
    assert again.text == "seen: one | two"


# --- a transport across processes, and the hub's review ------------------------------


class Counting(MemoryStore):
    """A store that counts its calls by kind."""

    def __init__(self):
        super().__init__()
        self.ops = {"get": 0, "put": 0, "delete": 0}

    def get(self, key, default=None):
        self.ops["get"] += 1
        return super().get(key, default)

    def put(self, key, value):
        self.ops["put"] += 1
        super().put(key, value)

    def delete(self, key):
        self.ops["delete"] += 1
        super().delete(key)


def serving(script=echo, store=None, tools=(), **settings):
    host = AgentHost(None, stagger=SERVE)
    host.runner = LoopRunner(ScriptedTransport(script), tools, store=store or MemoryStore())
    conversations = Conversations(host.runner, **({"idle_s": 60, "max_saved": 100} | settings))
    return host, conversations


async def serve(host, conversations, message, conversation=None, *, new=False, answers=True):
    """One message, served by the registry's protocol, as a transport across
    processes serves it: begin, turn, the run, end."""
    named = await conversations.begin("b", conversation, new=new)
    turn = conversations.turn("b", named, message, answers=answers)
    result, _ = await host.submit(Agent(f"b:{message}", turn))
    conversations.end("b", named, kept=result.status in ("done", "interrupted"), asked=result.status == "interrupted")
    return named, result.status


async def test_a_transport_starts_a_conversation_under_its_own_id():
    """A2A's server gives a new task its context id: the transport starts the
    conversation under it, goes on with it, and cannot start it twice."""
    host, conversations = serving(max_saved=1)
    async with host:
        named, status = await serve(host, conversations, "hello", "ctx-1", new=True)
        assert (named, status) == ("ctx-1", "done")
        await serve(host, conversations, "again", "ctx-1")
        with pytest.raises(ConversationRefused) as again:
            await conversations.begin("b", "ctx-1", new=True)
        with pytest.raises(ConversationRefused) as full:
            await conversations.begin("b", "ctx-2", new=True)  # the bound
    assert again.value.status == full.value.status == "busy"
    saved = host.runner.store.get(host.runner.conversation_key("b", "ctx-1"))
    assert saved["messages"][-1]["content"] == "seen: hello | again"


async def test_a_new_conversation_reads_nothing_and_each_message_one_get_and_one_put():
    store = Counting()
    host, conversations = serving(store=store)
    async with host:
        named, _ = await serve(host, conversations, "hello")
        new = dict(store.ops)
        for i in range(3):
            await serve(host, conversations, f"m{i}", named)
        continued = dict(store.ops)
        await conversations.aclose()
    assert new == {"get": 0, "put": 1, "delete": 0}
    assert continued == {"get": 3, "put": 4, "delete": 0}
    assert store.ops["delete"] == 1


async def test_a_message_that_is_not_the_answer_closes_the_question():
    """A transport that knows a message is a new request, not the answer,
    says so: the question goes unanswered, and the message comes as a user
    message."""

    def asks_then_chats(messages):
        if messages[-1]["role"] == "user" and users(messages)[-1] == "make me a shirt":
            return reply(calls=[("q1", "ask", {"question": "which size?"})])
        return echo(messages)

    host, conversations = serving(asks_then_chats, tools=[ask])
    async with host:
        named, asked = await serve(host, conversations, "make me a shirt")
        _, status = await serve(host, conversations, "what is the weather?", named, answers=False)
    assert asked == "interrupted" and status == "done"
    sent = host.runner._transport.calls[-1][0]
    assert sent[-2:] == [
        {"role": "tool", "tool_call_id": "q1", "content": NOT_ANSWERED},
        {"role": "user", "content": "what is the weather?"},
    ]


class SlowPuts(MemoryStore):
    """A store whose conversation puts take a while."""

    def __init__(self):
        super().__init__()
        self.putting = asyncio.Event()

    async def aput(self, key, value):
        if key.startswith("conversation/"):
            self.putting.set()
            await asyncio.sleep(0.3)
        self.put(key, value)

    async def aget(self, key, default=None):
        return self.get(key, default)

    async def adelete(self, key):
        self.delete(key)


async def test_a_turn_cancelled_while_its_put_is_on_its_way_is_kept():
    """The caller gives the turn up once its state is going in: the reply is
    ``canceled``, but the put lands, and the next turn waits for it, so it
    sees the cancelled message and its own put comes last."""
    store = SlowPuts()
    served = Served()
    served.runner.store = store
    async with served.host:
        first = await served.say("hello")
        store.putting.clear()
        call = AgentCall("b", "cancel me", key="kc", conversation=first.conversation)
        sent = await served.transport.send(call)
        await store.putting.wait()  # the turn has ended; its put is on its way
        await served.transport.cancel(call, sent.task_id)
        cancelled = await served.transport.fetch(call, sent.task_id)
        after = await served.say("after", first.conversation)
        again = await served.say("again", first.conversation)
    assert cancelled.status == "canceled"
    assert after.text == "seen: hello | cancel me | after"
    assert again.text == "seen: hello | cancel me | after | again"


async def test_a_model_is_told_when_its_conversation_was_not_kept():
    """The callee keeps no conversations: a model that named one reads that
    the agent started afresh."""
    host_b = AgentHost(LoopRunner(ScriptedTransport(echo)), stagger=SERVE)
    to_b = InProcessAgents(host_b)
    seen = []

    def caller(messages):
        results = [m["content"] for m in messages if m["role"] == "tool"]
        seen.append(results)
        if not results:
            args = {"agent_id": "b", "message": "hi", "conversation": "conv-1"}
            return reply(calls=[("c1", "call_agent", args)])
        return reply("done")

    runner = LoopRunner(ScriptedTransport(caller), [agent_tool(conversations=True)], runtime=ToolRuntime(agents=to_b))
    async with host_b:
        report = await AgentHost(runner).run([Agent("a", "go")])
    assert report.finished == 1
    assert seen[1] == ["seen: hi\n(conversation conv-1 was not kept there: the agent started afresh, with no conversation)"]
