"""Running LangGraph graphs in an agent host.

``GraphRunner(graph)`` is the agent host's runner for a compiled LangGraph
graph: each agent is one thread, its id the thread id. A run that stops on
interrupts raised by Flowgentic's task tools is a suspension, which the host
resolves by awaiting the tasks and resuming the graph with ``Command(resume=...)``.
Any other interrupt ends the agent as interrupted.

A finished agent's thread stays in the graph's checkpointer, so the store grows
with the campaign. With ``delete_finished=True`` the runner deletes it when the
agent finishes, so that the store holds the agents still running: what a store
of fixed size, such as a Dragon dictionary, needs. An interrupted agent's
thread is kept even then, for a human-in-the-loop interrupt resumes from it,
and so is a failed or cancelled agent's, to debug or retry it.

``route_tool_calls`` sends each tool call of the model's last message to the
tool node as its own task (LangGraph's ``Send``). LangGraph saves the result of
each finished call with the checkpoint, so when an agent resumes from a
suspension only the call that suspended runs again, and no other tool does.

Each resume is a new LangGraph run, and LangGraph counts a run's steps against
``recursion_limit`` from where that run starts. On its own, the limit would
never stop an agent that suspends on every turn. So the runner also lets an
agent resume at most ``recursion_limit`` times: each resume runs at least one
step, so an agent that would finish within the limit without suspending is
never stopped by it, and one that loops on a suspending tool is. An agent's
count lasts until its run ends, or until the agent host ends the agent, as when
it cancels or fails an agent that waits between two resumes.

A graph compiled with ``interrupt_before`` or ``interrupt_after`` is refused:
a static breakpoint stops a run without an interrupt in its output, so the
agent would end as finished, with partial output.

An agent tool that suspends saves its callee's task id in its interrupt's
value. A resume whose runtime does not know the call, as a fresh one, reads
that value back with ``saved_interrupt(key)``, from the checkpoint the run
resumes, and fetches the reply by task id rather than send the message again.
The checkpoint is read once per resumed run, and only if a tool asks.

**Conversations.** An agent whose input is a ``Turn``
(``flowgentic.tools.conversations``), as a transport that keeps conversations
gives a called run, runs one message of a conversation on the thread
``conversation_thread(agent, conversation)``, which the graph's checkpointer
keeps between messages: LangGraph's own state for a thread is the
conversation's. If the thread's last turn stopped on a foreign interrupt, as
``interrupt()`` in a tool that asks a question, the message is the answer:
the run resumes with ``Command(resume=...)``, so that ``interrupt()`` returns
it in the tool that asked, as LangGraph's human-in-the-loop does. Any other
message is the run's input: the turn's ``input``, or the text as a user
message in ``messages``. A turn that failed, or was cancelled while
suspended, leaves its thread as LangGraph saved it, its message included: the
next message goes on from there, and each tool call in ``messages`` left
with no result gets one that says it was not run, as the agent loop gives an
input history, for a model server refuses a call with no result. (The agent
loop, which saves a conversation only when a turn ends, drops a failed
turn's message instead.) ``delete_finished`` leaves a conversation's thread,
and ``forget(agent, conversation)`` deletes it. The graph needs a
checkpointer.

A run that stops at a task tool's interrupt is freed when it stops. The
interrupt is an exception, and the frames it passed through in LangChain and
LangGraph keep it, or its traceback, in their locals: reference cycles that
only the cyclic collector frees. With thousands of agents in a process, and the
collector's first threshold raised as the host does, those cycles reach the
older generations and make each collection longer. So the task tool records
each interrupt it raises, and the runner clears the frames of its traceback
once the run has stopped. When several tool calls of one step suspend,
LangGraph's runner combines their interrupts into an exception of its own, and
that one's frames are left to the collector.
"""

from __future__ import annotations

import logging
import traceback
from contextvars import ContextVar
from functools import partial
from typing import Any, Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END
from langgraph.types import Command, Send

from flowgentic import _agents
from flowgentic.host import Agent, Finished, Interrupted, Step, Suspended
from flowgentic.tools.conversations import Turn, TurnOrder, conversation_key

try:  # LangGraph's limit for a run whose config sets none
	from langgraph._internal._config import DEFAULT_RECURSION_LIMIT as _DEFAULT_LIMIT
except ImportError:  # pragma: no cover - a LangGraph that moved it
	_DEFAULT_LIMIT = 10_000

__all__ = [
	"GraphRunner",
	"PENDING_KEY",
	"record_interrupt",
	"route_tool_calls",
	"saved_interrupt",
]

log = logging.getLogger(__name__)

PENDING_KEY = "flowgentic_pending"
"""The key of the interrupt value a task tool raises: the task's key."""

_DONE_KEY = "flowgentic_done"  # the key in the agent host's resume values

Durability = Literal["sync", "async", "exit"]

# The interrupts task tools raised in the current run, to free once it stops.
# Unset outside a GraphRunner, so a tool run another way keeps nothing.
_raised: ContextVar[list[BaseException] | None] = ContextVar(
	"flowgentic_raised", default=None
)


class _Resumed:
	"""The interrupts a resumed run picks up: their keys, from the host's
	values, and their saved values, read from the checkpoint once asked."""

	__slots__ = ("_values", "config", "graph", "keys")

	def __init__(self, graph: Any, config: dict, keys: frozenset[str]) -> None:
		self.graph = graph
		self.config = config
		self.keys = keys
		self._values: dict[str, dict] | None = None

	async def value(self, key: str) -> dict | None:
		if key not in self.keys:
			return None
		if self._values is None:
			state = await self.graph.aget_state(self.config)
			self._values = {
				i.value[PENDING_KEY]: i.value
				for i in state.interrupts
				if isinstance(i.value, dict) and PENDING_KEY in i.value
			}
		return self._values.get(key)


# The interrupts the current run resumes. Unset outside a GraphRunner's resume.
_resumed: ContextVar[_Resumed | None] = ContextVar("flowgentic_resumed", default=None)


async def saved_interrupt(key: str) -> dict | None:
	"""The value of the interrupt with ``key`` that the current run resumes,
	as its checkpoint saved it; ``None`` outside a ``GraphRunner``'s resume,
	or for a key the run does not resume. An agent tool reads its callee's
	task id from it when its runtime does not know the call."""
	resumed = _resumed.get()
	return None if resumed is None else await resumed.value(key)


def record_interrupt(exc: BaseException) -> None:
	"""Remember an interrupt raised in the current run, for the runner to free
	when the run stops."""
	raised = _raised.get()
	if raised is not None:
		raised.append(exc)


def _free(raised: list[BaseException]) -> None:
	# The run has stopped: every frame these exceptions passed through has
	# returned, so clearing their locals changes nothing but what they keep.
	for exc in raised:
		traceback.clear_frames(exc.__traceback__)
		exc.__traceback__ = None
	raised.clear()


class GraphRunner:
	"""Runs one compiled graph for many agents; see the module's docstring.

	``config`` is merged under each agent's own; ``durability`` is LangGraph's.
	``exit``, the default, saves a checkpoint only when a run ends or suspends.
	An agent resumes at most as many times as its run's ``recursion_limit``;
	one more resume fails it with ``GraphRecursionError``.

	With ``delete_finished=True``, a finished agent's thread is deleted from the
	graph's checkpointer once its run ends, before the host hands its output to
	``on_done``. Two things are lost with it: ``on_done`` can no longer read the
	thread's state (``graph.get_state`` finds it empty), and an agent id run
	again, as a conversation continued, starts a fresh thread. A thread that
	cannot be deleted is logged, and the agent still finishes;
	``delete_failures`` counts them. A conversation's thread is never deleted
	when its turn finishes: ``forget`` deletes it.

	``conversation_prefix``: the start of conversations' thread ids
	(``conversation_thread``).
	"""

	def __init__(
		self,
		graph: Any,
		*,
		config: dict | None = None,
		durability: Durability = "exit",
		delete_finished: bool = False,
		conversation_prefix: str = "conversation/",
	) -> None:
		if getattr(graph, "interrupt_before_nodes", None) or getattr(
			graph, "interrupt_after_nodes", None
		):
			raise ValueError(
				"GraphRunner cannot run a graph compiled with interrupt_before or "
				"interrupt_after: a static breakpoint stops a run without an "
				"interrupt, so the agent would end as finished, with partial "
				"output. Call interrupt() in a node or a tool instead."
			)
		self.graph = graph
		self.config = dict(config or {})
		self.durability = durability
		self.delete_finished = delete_finished
		self.conversation_prefix = conversation_prefix
		self._turns = TurnOrder()
		self.delete_failures = 0
		self._cannot_delete = False
		# Resumes per suspended agent, each in a cell of its own, so that a
		# count dropped and made again for the same id is not dropped twice.
		self._resumes: dict[str, list[int]] = {}

	def conversation_thread(self, agent_id: str, conversation: str) -> str:
		"""The thread id of a conversation: ``conversation_prefix``, the agent's
		id and the conversation's, with ``/`` between them, and each ``/`` or
		``%`` in them written ``%2F`` or ``%25``."""
		return conversation_key(self.conversation_prefix, agent_id, conversation)

	def _config(self, agent: Agent) -> dict:
		config = {**self.config, **(agent.config or {})}
		turn = agent.input
		thread = (
			self.conversation_thread(turn.agent_id, turn.conversation)
			if isinstance(turn, Turn)
			else agent.id
		)
		configurable = {
			**self.config.get("configurable", {}),
			**((agent.config or {}).get("configurable", {})),
			"thread_id": thread,
		}
		config["configurable"] = configurable
		return config

	def _limit(self, config: dict) -> int:
		limit = config.get("recursion_limit")
		if limit is None:  # the graph's own, from with_config, or LangGraph's
			limit = (getattr(self.graph, "config", None) or {}).get("recursion_limit")
		return _DEFAULT_LIMIT if limit is None else limit

	async def start(self, agent: Agent) -> Step:
		self._resumes.pop(agent.id, None)
		config = self._config(agent)
		if isinstance(agent.input, Turn):
			_agents.set_conversation(agent.input.conversation)
			# A cancelled turn of the conversation ends its run first.
			await self._turns.enter(config["configurable"]["thread_id"], agent.id)
			value = await self._turn(agent.input, config)
			return await self._run(value, agent, config)
		return await self._run(agent.input, agent, config)

	async def _turn(self, turn: Turn, config: dict) -> Any:
		"""What a conversation's next message runs with: the answer to the
		question its last turn asked, or the message as input, after results
		for the calls a turn left mid-way did not answer. The thread is read
		only when the last turn asked, stopped, or is not known."""
		if self._saver() is None:
			raise RuntimeError(
				"a conversation keeps its state in the graph's checkpointer: compile "
				"the graph with one"
			)
		value = turn.input
		if value is None:
			value = {"messages": [("user", turn.message)]}
		if turn.last in ("new", "done"):  # nothing asked, nothing left mid-way
			return value
		state = await self.graph.aget_state(config)
		asking = [i for i in state.interrupts if _foreign(i)]
		if asking and turn.answers:
			# The first question only: the tools that asked the others ask
			# again.
			return Command(resume={asking[0].id: turn.message})
		if state.next:  # left mid-way: it failed, was cancelled, or asked
			value = _closed(state.values, value)
		return value

	def _saver(self) -> BaseCheckpointSaver | None:
		saver = getattr(self.graph, "checkpointer", None)
		return saver if isinstance(saver, BaseCheckpointSaver) else None

	async def forget(self, agent_id: str, conversation: str) -> None:
		"""Delete a conversation's thread from the graph's checkpointer, once its
		last turn's run has ended: a run cancelled a moment ago may still save
		its checkpoint."""
		thread = self.conversation_thread(agent_id, conversation)
		await self._turns.ended(thread)
		saver = self._saver()
		if saver is not None:
			await saver.adelete_thread(thread)

	async def saved(self, agent_id: str) -> bool:
		"""Whether the agent resumes from a state saved in an earlier process;
		for a host with a campaign (``AgentHost(campaign=...)``). Not yet: the
		agent starts again, from its input, on a thread of its own. The thread
		the graph's checkpointer kept is deleted first: LangGraph would add the
		input to a suspended run's messages, after a tool call with no result.
		A thread that cannot be deleted is logged, and the agent starts on it."""
		saver = getattr(self.graph, "checkpointer", None)
		if isinstance(saver, BaseCheckpointSaver):
			try:
				await saver.adelete_thread(agent_id)
			except Exception as exc:
				log.warning(
					"could not delete agent %s's thread before it starts again "
					"(%s: %s): it starts on the thread its checkpointer kept",
					agent_id,
					type(exc).__name__,
					exc,
				)
		return False

	async def resume(self, agent: Agent, done: dict[str, Any]) -> Step:
		if isinstance(agent.input, Turn):
			_agents.set_conversation(agent.input.conversation)
		config = self._config(agent)
		limit = self._limit(config)
		count = self._count(agent.id)
		count[0] += 1
		if count[0] > limit:
			self._resumes.pop(agent.id, None)
			raise GraphRecursionError(
				f"Agent {agent.id!r} suspended more than {limit} times, its "
				"recursion_limit. Each resume runs at least one step; raise "
				"recursion_limit in the run's config if the agent should go on."
			)
		keys = frozenset(
			str(value[_DONE_KEY])
			for value in done.values()
			if isinstance(value, dict) and _DONE_KEY in value
		)
		resumed = _Resumed(self.graph, config, keys) if keys else None
		return await self._run(Command(resume=done), agent, config, resumed)

	def _count(self, agent_id: str) -> list[int]:
		count = self._resumes.get(agent_id)
		if count is None:
			count = self._resumes[agent_id] = [0]
			# An agent the host cancels or fails while it waits never comes
			# back here: its count goes when the host ends it.
			_agents.at_agent_end(agent_id, partial(self._forget, agent_id, count))
		return count

	def _forget(self, agent_id: str, count: list[int]) -> None:
		if self._resumes.get(agent_id) is count:
			del self._resumes[agent_id]

	async def _run(
		self, value: Any, agent: Agent, config: dict, resumed: _Resumed | None = None
	) -> Step:
		raised: list[BaseException] = []
		token = _raised.set(raised)
		resuming = _resumed.set(resumed)
		try:
			out = await self.graph.ainvoke(value, config, durability=self.durability)
		except BaseException:
			self._resumes.pop(agent.id, None)
			raise
		finally:
			_resumed.reset(resuming)
			_raised.reset(token)
			_free(raised)
		step = _step(out)
		if not isinstance(step, Suspended):
			self._resumes.pop(agent.id, None)
		if (
			isinstance(step, Finished)
			and self.delete_finished
			and not isinstance(agent.input, Turn)
		):
			await self._delete(agent.id)
		return step

	async def _delete(self, thread_id: str) -> None:
		saver = getattr(self.graph, "checkpointer", None)
		if not isinstance(saver, BaseCheckpointSaver) or self._cannot_delete:
			return
		try:
			await saver.adelete_thread(thread_id)
		except NotImplementedError:
			# A saver that cannot delete never will: say so once, and stop asking.
			self._cannot_delete = True
			log.warning(
				"%s cannot delete threads: finished agents' checkpoints stay in "
				"it. Leave delete_finished off to keep them without this warning.",
				type(saver).__name__,
			)
		except Exception as exc:
			# The agent finished, and its output stands; only its thread stays.
			self.delete_failures += 1
			log.log(
				logging.WARNING if self.delete_failures == 1 else logging.DEBUG,
				"could not delete finished agent %s's thread (%s: %s); its "
				"checkpoint stays in the store",
				thread_id,
				type(exc).__name__,
				exc,
				exc_info=self.delete_failures == 1,
			)


def _foreign(interrupt: Any) -> bool:
	"""Whether an interrupt is not a Flowgentic task's: a question, as from
	``interrupt()`` in a tool."""
	value = getattr(interrupt, "value", None)
	return not (isinstance(value, dict) and PENDING_KEY in value)


# What the model reads of a call a turn left with no result, as the agent loop
# words it.
NOT_RUN = "Error: this call was not run: the conversation went on without its result."


def _closed(values: Any, value: Any) -> Any:
	"""``value``, a graph's input, with a result first for each tool call in
	the thread's ``messages`` that has none, so that the conversation can go
	on. An input without ``messages`` is left as it is."""
	messages = values.get("messages") if isinstance(values, dict) else None
	if not messages or not (isinstance(value, dict) and "messages" in value):
		return value
	answered = {getattr(m, "tool_call_id", None) for m in messages}
	unanswered = [
		c["id"]
		for m in messages
		for c in getattr(m, "tool_calls", None) or ()
		if c.get("id") not in answered
	]
	if not unanswered:
		return value
	from langchain_core.messages import ToolMessage

	results = [ToolMessage(NOT_RUN, tool_call_id=i, status="error") for i in unanswered]
	return {**value, "messages": [*results, *value["messages"]]}


def _step(out: Any) -> Step:
	interrupts = out.get("__interrupt__") if isinstance(out, dict) else None
	if not interrupts:
		return Finished(out)
	waits = []
	for interrupt in interrupts:
		value = interrupt.value
		if not (isinstance(value, dict) and PENDING_KEY in value):
			return Interrupted(tuple(interrupts))
		waits.append((interrupt.id, value[PENDING_KEY]))
	return Suspended(tuple(waits))


def route_tool_calls(state: Any) -> Any:
	"""A conditional edge after the model node: sends each tool call of the
	last message in the state's ``messages`` to the node named ``tools``, each
	as its own task, or ends the graph when there is none."""
	messages = state["messages"] if isinstance(state, dict) else state.messages
	calls = getattr(messages[-1], "tool_calls", None) if messages else None
	if not calls:
		return END
	return [Send("tools", [call]) for call in calls]
