"""Conversations on LangGraph: a called graph agent goes on from one message to
the next on a thread of its conversation, through Flowgentic's store; an
answer resumes the tool that asked; a turn left mid-way is forked past."""

import asyncio
import math
from typing import Annotated

from _basics import ScriptedTransport, reply, until
from _support import Scripted, react_graph, thread_session
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.errors import GraphInterrupt
from langgraph.types import interrupt

from flowgentic.fleet import Fleet
from flowgentic.host import Agent, AgentHost, Stagger, register_pending
from flowgentic.langchain import FleetChatModel
from flowgentic.langgraph import PENDING_KEY, GraphRunner, KeyValueSaver, bind_tools, record_interrupt
from flowgentic.loop import LoopRunner
from flowgentic.store import MemoryStore
from flowgentic.tools import AgentCall, Conversations, InProcessAgents, ToolRuntime, agent_tool, task_tool

SERVE = Stagger(batch=1_000, interval_s=0.0)
NEVER: dict[str, asyncio.Future] = {}


def humans(messages):
    return [m.content for m in messages if m.type == "human"]


def echo(messages):
    said = humans(messages)
    if said[-1] == "boom":
        raise RuntimeError("the model is down")
    if said[-1] == "wait" and messages[-1].type == "human":
        return AIMessage("", tool_calls=[{"name": "stuck", "args": {}, "id": "w1"}])
    if said[-1] == "two things" and messages[-1].type == "human":
        return AIMessage(
            "",
            tool_calls=[
                {"name": "slow_simulation", "args": {"x": 1.5}, "id": "s1"},
                {"name": "ask", "args": {"question": "which size?"}, "id": "q1"},
            ],
        )
    if said[-1] == "two things":
        return AIMessage(" + ".join(m.content for m in messages if m.type == "tool"))
    if said[-1] == "a shirt" and messages[-1].type == "human":
        return AIMessage("", tool_calls=[{"name": "ask", "args": {"question": "which size?"}, "id": "q1"}])
    if messages[-1].type == "tool":
        return AIMessage(f"made it {messages[-1].content}")
    return AIMessage("seen: " + " | ".join(said))


@tool
def ask(question: str) -> str:
    """Ask the caller a question."""
    return interrupt(question)


@tool
async def stuck(config: RunnableConfig, call_id: Annotated[str, InjectedToolCallId]) -> str:
    """A task that never ends: its agent suspends on it."""
    key = f"{config['configurable']['thread_id']}/{call_id}"
    future = NEVER.get(key)
    if future is None:
        future = NEVER[key] = asyncio.get_running_loop().create_future()
        register_pending(key, future)
    try:
        interrupt({PENDING_KEY: key})
    except GraphInterrupt as exc:
        record_interrupt(exc)
        raise
    return str(await future)


def slow_simulation(x: float) -> float:
    """A simulation that takes a while."""
    import time

    time.sleep(0.3)
    return 2 * x


class Slow(Scripted):
    """A scripted model that takes ``latency_s`` for each answer."""

    latency_s: float = 0.0

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        await asyncio.sleep(self.latency_s)
        return await super()._agenerate(messages, stop, run_manager, **kwargs)


class Served:
    def __init__(self, *, idle_s=60.0, max_saved=100, delete_finished=False, tools=(), model_latency_s=0.0):
        self.model = Slow(script=echo, latency_s=model_latency_s)
        self.store = MemoryStore()
        self.runner = GraphRunner(
            react_graph(self.model, [ask, stuck, *tools], KeyValueSaver(self.store)),
            delete_finished=delete_finished,
        )
        self.host = AgentHost(self.runner, stagger=SERVE)
        self.conversations = Conversations(self.runner, idle_s=idle_s, max_saved=max_saved)
        self.transport = InProcessAgents(self.host, conversations=self.conversations)
        self.keys = iter(range(1_000_000))

    async def say(self, message, conversation=None, agent="b"):
        call = AgentCall(agent, message, key=f"k{next(self.keys)}", conversation=conversation)
        sent = await self.transport.send(call)
        if sent.ended:
            return sent
        return await self.transport.fetch(call, sent.task_id)

    def threads(self):
        """The threads in the store, as the saver names them in its keys."""
        return {key.split("/")[1] for key in self.store.keys()}

    def thread(self, conversation, agent="b"):
        return self.runner.conversation_thread(agent, conversation).replace("/", "%2F")

    async def messages(self, conversation, agent="b"):
        thread = self.runner.conversation_thread(agent, conversation)
        state = await self.runner.graph.aget_state({"configurable": {"thread_id": thread}})
        return state.values["messages"]


async def test_two_messages_in_one_conversation_share_its_thread():
    served = Served()
    async with served.host:
        first = await served.say("hello")
        second = await served.say("again", first.conversation)
        other = await served.say("elsewhere")
    assert first.text == "seen: hello"
    assert second.text == "seen: hello | again"
    assert other.text == "seen: elsewhere"
    assert served.threads() == {served.thread(first.conversation), served.thread(other.conversation)}


async def test_an_answer_resumes_the_tool_that_asked():
    served = Served()
    async with served.host:
        asked = await served.say("a shirt")
        answered = await served.say("large", asked.conversation)
        messages = await served.messages(asked.conversation)
    assert asked.status == "input_required" and asked.text == "which size?"
    assert answered.text == "made it large"
    # The answer is the tool's result, not a message of the user's.
    assert [m.type for m in messages] == ["human", "ai", "tool", "ai"]
    assert messages[2].content == "large" and messages[2].tool_call_id == "q1"


async def test_a_failed_turn_leaves_the_thread_as_langgraph_saved_it():
    served = Served()
    async with served.host:
        first = await served.say("hello")
        failed = await served.say("boom", first.conversation)
        after = await served.say("again", first.conversation)
    assert failed.status == "failed"
    assert after.text == "seen: hello | boom | again"


async def test_a_turn_cancelled_while_suspended_leaves_its_call_closed():
    """A turn cancelled while it waits on a task left its thread at the
    suspension, with a tool call and no result: the next message goes on from
    there, after a result that says the call was not run."""
    served = Served()
    async with served.host:
        first = await served.say("hello")
        call = AgentCall("b", "wait", key="w", conversation=first.conversation)
        sent = await served.transport.send(call)
        await asyncio.sleep(0.05)
        await served.transport.cancel(call, sent.task_id)
        cancelled = await served.transport.fetch(call, sent.task_id)
        after = await served.say("again", first.conversation)
        messages = await served.messages(first.conversation)
    assert cancelled.status == "canceled"
    assert after.text == "seen: hello | wait | again"
    assert [m.type for m in messages] == ["human", "ai", "human", "ai", "tool", "human", "ai"]
    assert messages[4].tool_call_id == "w1" and "was not run" in messages[4].content


async def test_a_conversation_expires_and_its_thread_goes():
    served = Served(idle_s=0.1, delete_finished=True)
    async with served.host:
        first = await served.say("hello")
        assert served.threads() == {served.thread(first.conversation)}  # kept, though finished
        for _ in range(100):
            if not served.store.keys():
                break
            await asyncio.sleep(0.05)
        late = await served.say("hi", first.conversation)
    assert served.store.keys() == []
    assert late.status == "lost"
    assert served.conversations.stats()["expired"] == 1


async def test_forget_deletes_the_conversations_thread():
    served = Served(idle_s=math.inf)
    async with served.host:
        first = await served.say("hello")
        await served.runner.forget("b", first.conversation)
    assert served.store.keys() == []


async def test_a_turn_input_is_the_graphs_input():
    served = Served()
    served.transport.input = lambda call: {"messages": [HumanMessage(call.message.upper())]}
    async with served.host:
        out = await served.say("hello")
    assert out.text == "seen: HELLO"


async def test_an_answer_waits_for_a_task_of_the_reply_that_asked():
    """A reply that asks a question while its task runs: the turn ends on the
    question, and the answer's run finds the task by its key, still running,
    suspends on it and goes on; the task runs once."""
    session = await thread_session()
    runtime = ToolRuntime(session)
    served = Served(tools=bind_tools(runtime, [task_tool(slow_simulation, suspend=True)]))
    async with served.host:
        asked = await served.say("two things")
        answered = await served.say("large", asked.conversation)
    assert asked.status == "input_required" and asked.text == "which size?"
    assert answered.status == "completed", answered.text
    assert answered.text == "3.0 + large"
    assert runtime.stats()["submitted"] == 1


async def test_an_answer_after_the_reply_task_has_ended():
    """The task of the reply that asked has ended before the answer comes:
    the answer's run takes its result and goes on."""
    session = await thread_session()
    runtime = ToolRuntime(session)
    served = Served(tools=bind_tools(runtime, [task_tool(slow_simulation, suspend=True)]))
    async with served.host:
        asked = await served.say("two things")
        await until(lambda: runtime.stats()["retained"] == 1)  # the task has ended
        answered = await served.say("large", asked.conversation)
    assert asked.status == "input_required" and asked.text == "which size?"
    assert answered.status == "completed", answered.text
    assert answered.text == "3.0 + large"
    assert runtime.stats()["submitted"] == 1


async def test_a_first_turn_cancelled_mid_way_leaves_no_thread():
    served = Served(model_latency_s=0.3)
    async with served.host:
        call = AgentCall("b", "hello", key="slow")
        sent = await served.transport.send(call)
        await asyncio.sleep(0.05)
        await served.transport.cancel(call, sent.task_id)
        out = await served.transport.fetch(call, sent.task_id)
        for _ in range(100):
            if not served.store.keys():
                break
            await asyncio.sleep(0.02)
    assert out.status == "canceled"
    assert served.store.keys() == []
    assert len(served.conversations) == 0


async def test_a_turns_model_calls_name_the_conversation(span_exporter):
    """Through a fleet, the graph's model calls in a conversation's turn name
    the conversation, not the thread they are routed by."""
    fleet = Fleet([ScriptedTransport(lambda messages: reply("ok"))], name="graph-turns")
    store = MemoryStore()
    runner = GraphRunner(react_graph(FleetChatModel(fleet=fleet), [ask], KeyValueSaver(store)))
    host = AgentHost(runner, stagger=SERVE)
    transport = InProcessAgents(host, conversations=Conversations(runner, idle_s=60, max_saved=10))
    async with host:
        call = AgentCall("b", "hello", key="k1")
        sent = await transport.send(call)
        first = await transport.fetch(call, sent.task_id)
        call = AgentCall("b", "again", key="k2", conversation=first.conversation)
        sent = await transport.send(call)
        await transport.fetch(call, sent.task_id)
    named = [
        s.attributes["gen_ai.conversation.id"]
        for s in span_exporter.get_finished_spans()
        if s.attributes.get("flowgentic.fleet.name") == "graph-turns"
    ]
    assert named == [first.conversation, first.conversation]


def calls_and_asks(messages):
    said = humans(messages)
    if said[-1] == "call and ask" and messages[-1].type == "human":
        return AIMessage(
            "",
            tool_calls=[
                {"name": "call_agent", "args": {"agent_id": "c", "message": "hi"}, "id": "a1"},
                {"name": "ask", "args": {"question": "which size?"}, "id": "q1"},
            ],
        )
    if messages[-1].type == "tool":
        return AIMessage(" + ".join(m.content for m in messages if m.type == "tool"))
    return AIMessage("seen: " + " | ".join(said))


async def test_an_answer_after_the_reply_call_has_ended():
    """The call to another agent of the reply that asked has ended before the
    answer comes: the answer's run takes its reply, and it is not sent again."""
    host_c = AgentHost(LoopRunner(ScriptedTransport(lambda messages: reply("from c"))), stagger=SERVE)
    to_c = InProcessAgents(host_c)
    runtime = ToolRuntime(agents=to_c)
    store = MemoryStore()
    runner = GraphRunner(
        react_graph(
            Scripted(script=calls_and_asks),
            [ask, *bind_tools(runtime, [agent_tool(suspend=True)])],
            KeyValueSaver(store),
        )
    )
    host_b = AgentHost(runner, stagger=SERVE)
    to_b = InProcessAgents(host_b, conversations=Conversations(runner, idle_s=60, max_saved=10))
    async with host_c, host_b:
        call = AgentCall("b", "call and ask", key="k1")
        sent = await to_b.send(call)
        asked = await to_b.fetch(call, sent.task_id)
        await until(lambda: to_c.stats()["retained"] == 1)  # c's run has ended
        call = AgentCall("b", "large", key="k2", conversation=asked.conversation)
        sent = await to_b.send(call)
        answered = await to_b.fetch(call, sent.task_id)
    assert asked.status == "input_required"
    assert answered.status == "completed", answered.text
    assert answered.text == "from c + large"
    assert to_c.sent == 1


async def serve(host, conversations, message, conversation=None, *, answers=True):
    """One message, served by the registry's protocol: begin, turn, run, end."""
    named = await conversations.begin("b", conversation)
    turn = conversations.turn("b", named, message, answers=answers)
    result, _ = await host.submit(Agent(f"b:{message}", turn))
    conversations.end("b", named, kept=result.status in ("done", "interrupted"), asked=result.status == "interrupted")
    return named, result.status


async def test_a_turn_reads_the_thread_only_after_a_question():
    """After a turn that ended done, or for a new conversation, the runner
    does not read the thread itself before LangGraph's run does: only after a
    question, to answer it."""
    served = Served()
    reads = []
    aget_state = served.runner.graph.aget_state

    async def counted(config, *args, **kwargs):
        reads.append(config["configurable"]["thread_id"])
        return await aget_state(config, *args, **kwargs)

    served.runner.graph.aget_state = counted
    async with served.host:
        first = await served.say("hello")
        await served.say("again", first.conversation)
        assert reads == []
        asked = await served.say("a shirt", first.conversation)
        answered = await served.say("large", first.conversation)
    assert asked.status == "input_required" and answered.text == "made it large"
    assert len(reads) == 1


async def test_a_message_that_is_not_the_answer_closes_the_question():
    served = Served()
    async with served.host:
        named, asked = await serve(served.host, served.conversations, "a shirt")
        _, status = await serve(served.host, served.conversations, "hello", named, answers=False)
        messages = await served.messages(named)
    assert asked == "interrupted" and status == "done"
    assert [m.type for m in messages] == ["human", "ai", "tool", "human", "ai"]
    assert messages[2].tool_call_id == "q1" and "was not run" in messages[2].content
    assert messages[-1].content == "seen: a shirt | hello"
