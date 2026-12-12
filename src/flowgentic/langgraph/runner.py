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
and so is a failed or cancelled agent's, to debug or retry it. In a campaign
the thread goes once the host has recorded the agent's end, so that a process
killed between the two finds one or the other.

**Across processes.** With a checkpointer that outlives the process, as
``KeyValueSaver(campaign.store)`` on a ``FileStore``, an agent resumes in a
later process from the thread its checkpointer kept, for a host with a
campaign (``AgentHost(campaign=...)``): ``saved`` reads the thread, and
``resume`` runs it on from its last checkpoint, as LangGraph's own fault
tolerance does. Each checkpoint names the campaign that saved it
(``CAMPAIGN_KEY`` in its metadata): a thread another campaign saved, as on a
checkpointer two campaigns share, is deleted, and the agent starts from its
input (``saved`` has the rule for a checkpoint that names no campaign).
``KeyValueSaver`` carries the name forward over a write from outside the
host; on another checkpointer, such writes should carry the campaign's uid,
from ``Campaign.meta()``, under ``CAMPAIGN_KEY`` in their config's
``metadata``. A run that stopped on task tools' interrupts runs the calls
that interrupted again, under the same keys: LangGraph gives a step's tasks
the same ids from the same checkpoint. Each such task call has the runtime
read back what its campaign kept of the call's task (``ToolRuntime.recall``):
a task that ended before is found, and the call returns its outcome without
suspending; one that did not, as one cancelled with its allocation, runs
again under the same uid, and the agent suspends on it again. Calls that
ended before the run stopped are not made again: LangGraph saved their
results with the checkpoint. A run that left its process mid-way, as by
``stop(leave=True)``, goes on from the last step it finished. A thread
whose run finished, or stopped on another interrupt, ends the agent as it
did, without running: the host's record of the end was lost. But one
stopped on questions (``interrupt()`` in a tool or a node) that a
campaign's ``answer`` commands have decided goes on: the host resumes it
with the answers (``AgentRecord.answers``), and each ``interrupt()``
returns its decision, ``{"decision": "approved" | "denied", "note": ...}``.
One whose run failed runs its failed step again. The model calls since the last
checkpoint are made again, and so are the tasks of the steps after it: a
step made again from an earlier checkpoint gives its tasks new ids. With
``durability="exit"``, the default, a run saves its thread only when it
stops: a process killed in a run that resumed after a suspension goes back
to that suspension, and its later steps' tasks run again. ``"sync"`` or
``"async"`` saves each step, for campaigns whose tasks that do not suspend
are costly. A graph prunes the history it resumes with in its own nodes: a
change of state would make a new checkpoint, whose tasks have new ids, and
so new keys.

An agent that starts again from its input, as one with no thread kept, runs
its tasks again: a new run's tasks have new ids.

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

import asyncio
import logging
import traceback
from contextvars import ContextVar
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END
from langgraph.types import Command, Send

from flowgentic import _agents
from flowgentic.host import Agent, Finished, Interrupted, Step, Suspended
from flowgentic.langgraph.checkpoint import CAMPAIGN_KEY, KeyValueSaver
from flowgentic.tools.conversations import Turn, TurnOrder, conversation_key

if TYPE_CHECKING:
	from langgraph.types import StateSnapshot

	from flowgentic.tools import TaskTool, ToolRuntime

try:  # LangGraph's limit for a run whose config sets none
	from langgraph._internal._config import DEFAULT_RECURSION_LIMIT as _DEFAULT_LIMIT
except ImportError:  # pragma: no cover - a LangGraph that moved it
	_DEFAULT_LIMIT = 10_000

__all__ = [
	"CAMPAIGN_KEY",
	"GraphRunner",
	"PENDING_KEY",
	"recall_pending",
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
	values, and their saved values, read from the checkpoint once asked. For a
	run resumed from a thread another process kept, also ``scopes``: the ids
	of the tasks pending in its checkpoint, whose task calls the runtime
	recalls."""

	__slots__ = ("_values", "config", "graph", "keys", "scopes")

	def __init__(
		self,
		graph: Any,
		config: dict,
		keys: frozenset[str],
		scopes: frozenset[str] = frozenset(),
		values: dict[str, dict] | None = None,
	) -> None:
		self.graph = graph
		self.config = config
		self.keys = keys
		self.scopes = scopes
		self._values = values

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

# The thread ``saved`` read, for the ``resume`` that follows it in the same task:
# (runner, task, agent id, state).
_READ: ContextVar[tuple | None] = ContextVar("flowgentic_graph_read", default=None)


async def saved_interrupt(key: str) -> dict | None:
	"""The value of the interrupt with ``key`` that the current run resumes,
	as its checkpoint saved it; ``None`` outside a ``GraphRunner``'s resume,
	or for a key the run does not resume. An agent tool reads its callee's
	task id from it when its runtime does not know the call."""
	resumed = _resumed.get()
	return None if resumed is None else await resumed.value(key)


async def recall_pending(
	runtime: ToolRuntime,
	tool: TaskTool,
	agent_id: str,
	call_id: str,
	args: dict,
	scope: str,
) -> bool:
	"""For a task tool's call in a run resumed from a thread another process
	kept, if the call's task was pending in its checkpoint: have the runtime
	read back what its campaign kept of the task (``ToolRuntime.recall``).
	Whether the call is such a one: if its task has ended, the tool returns
	its outcome rather than suspend."""
	resumed = _resumed.get()
	if resumed is None or scope not in resumed.scopes:
		return False
	await runtime.recall(tool, agent_id, call_id, args, scope=scope)
	return True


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
	``on_done``; in a campaign, after the host has recorded the agent's end
	(and called ``on_done``), so that a process killed between the two finds
	the thread or the end. Two things are lost with it: ``on_done`` can no longer read the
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
		self._deleting: set[asyncio.Task] = set()  # deletes after an end record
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
		uid = _campaign_uid()
		if uid is not None and not isinstance(turn, Turn):
			# LangGraph keeps it in each checkpoint the run saves (``saved``).
			config["metadata"] = {**(config.get("metadata") or {}), CAMPAIGN_KEY: uid}
		return config

	def _limit(self, config: dict) -> int:
		limit = config.get("recursion_limit")
		if limit is None:  # the graph's own, from with_config, or LangGraph's
			limit = (getattr(self.graph, "config", None) or {}).get("recursion_limit")
		return _DEFAULT_LIMIT if limit is None else limit

	async def start(self, agent: Agent) -> Step:
		self._take_read(agent.id)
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

	async def discard(self, agent_id: str) -> None:
		"""Delete the agent's thread from the graph's checkpointer, if it keeps
		one, so that it starts from its input on a new thread: a host with a
		campaign does so for an agent reopened to start again
		(``AgentRecord.restart``). A checkpointer that cannot delete threads
		fails the agent rather than start it on its old thread."""
		_READ.set(None)
		saver = self._saver()
		if saver is None:
			return
		try:
			await saver.adelete_thread(agent_id)
		except NotImplementedError as exc:
			raise RuntimeError(
				f"agent {agent_id!r} starts again from its input, and the "
				f"checkpointer ({type(saver).__name__}) cannot delete its thread: "
				"delete the thread, or use a checkpointer that can, as "
				"KeyValueSaver on the campaign's store"
			) from exc

	async def saved(self, agent_id: str) -> bool:
		"""Whether the graph's checkpointer keeps the agent's thread, as from a
		suspension in an earlier process; for a host with a campaign
		(``AgentHost(campaign=...)``), which then resumes the agent rather than
		start it. It reads the thread, and the ``resume`` that follows in the
		same task takes it: a checkpointer that fails, fails here, before the
		agent runs. Without a checkpointer, nothing is kept.

		A thread is this campaign's when its last checkpoint names the campaign
		(``CAMPAIGN_KEY`` in its metadata). ``KeyValueSaver`` carries the name
		forward over a write with a plain config, as by ``aupdate_state``, so
		on it a last checkpoint that names none is not the campaign's: the
		thread was made outside the campaign. Another checkpointer does not
		carry it: there, a thread whose last checkpoint names none is the
		campaign's if the campaign records the agent as run in an earlier
		process, suspended or with model calls made, and not ended; this is
		logged. Any other thread, saved by another campaign on a checkpointer
		two campaigns share or by a run outside the campaign, is not this
		agent's: it is deleted, with a warning, and the agent starts from its
		input on a new thread. A checkpointer that cannot delete threads fails
		the agent rather than start it on another's thread."""
		_READ.set(None)
		saver = self._saver()
		if saver is None:
			return False
		configurable = {
			**self.config.get("configurable", {}),
			"thread_id": agent_id,
		}
		config = {**self.config, "configurable": configurable}
		state = await self.graph.aget_state(config, subgraphs=True)
		if state.created_at is None:  # no checkpoint
			return False
		uid = _campaign_uid()
		if uid is not None and not await self._campaigns(saver, agent_id, state, uid):
			name = getattr(_agents.campaign(), "name", None)
			try:
				await saver.adelete_thread(agent_id)
			except NotImplementedError as exc:
				raise RuntimeError(
					f"the checkpointer ({type(saver).__name__}) keeps a thread for "
					f"agent {agent_id!r} that campaign {name!r} did not save, and "
					"cannot delete threads, so the agent cannot start: delete the "
					"thread, or give each campaign a checkpointer of its own, as "
					"KeyValueSaver on the campaign's store"
				) from exc
			log.warning(
				"the checkpointer kept a thread for agent %s that campaign %s did "
				"not save: deleted, and the agent starts from its input; give each "
				"campaign a checkpointer of its own, as KeyValueSaver on the "
				"campaign's store, and runs outside it threads of their own",
				agent_id,
				name,
			)
			return False
		_READ.set((self, asyncio.current_task(), agent_id, state))
		return True

	async def _campaigns(
		self,
		saver: BaseCheckpointSaver,
		agent_id: str,
		state: StateSnapshot,
		uid: str,
	) -> bool:
		"""Whether the thread whose last checkpoint is ``state`` is that of the
		campaign ``uid``, the current agent's (``saved``). A checkpointer may
		keep only a thread's last checkpoint, as ``KeyValueSaver`` does: so on
		one that does not carry the campaign's name forward, a checkpoint that
		names no campaign leaves it to the campaign's record."""
		named = (state.metadata or {}).get(CAMPAIGN_KEY)
		if named is not None:
			return named == uid
		if isinstance(saver, KeyValueSaver):
			return False
		campaign = _agents.campaign()
		record = None if campaign is None else await campaign.record(agent_id)
		if (
			record is None
			or record.ended
			or (record.suspensions == 0 and record.model_calls == 0)
		):
			return False
		log.warning(
			"the last checkpoint of agent %s's thread names no campaign, as one "
			"written with a plain config does: campaign %s records the agent as "
			"run, and it resumes from the thread. Writes to a campaign's thread "
			"should carry the campaign's uid in their metadata (CAMPAIGN_KEY)",
			agent_id,
			getattr(campaign, "name", None),
		)
		return True

	def _take_read(self, agent_id: str) -> StateSnapshot | None:
		"""The thread ``saved`` read for this agent in this task, once."""
		read = _READ.get()
		if read is None:
			return None
		_READ.set(None)
		runner, task, read_id, state = read
		mine = runner is self and task is asyncio.current_task() and read_id == agent_id
		return state if mine else None

	async def resume(self, agent: Agent, done: dict[str, Any]) -> Step:
		if isinstance(agent.input, Turn):
			_agents.set_conversation(agent.input.conversation)
		config = self._config(agent)
		kept = self._take_read(agent.id)
		if kept is not None:
			return await self._resume_kept(agent, config, kept, done)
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

	async def _resume_kept(
		self, agent: Agent, config: dict, state: StateSnapshot, answers: dict
	) -> Step:
		"""Run on the thread ``saved`` read, which an earlier run, maybe of
		another process, left. A run that finished ends the agent as it did,
		without running, and so does one that stopped on interrupts not a task
		tool's, unless ``answers`` has a value for each, by interrupt id: the
		run goes on with them (``Command(resume=...)``), as a campaign's
		``answer`` has it."""
		self._resumes.pop(agent.id, None)
		asking = [i for i in state.interrupts if _foreign(i)]
		value = None
		if asking:
			if any(i.id not in answers for i in asking):
				return Interrupted(tuple(state.interrupts))
			value = Command(resume={i.id: answers[i.id] for i in asking})
		elif not state.next and not state.interrupts:
			step = Finished(state.values)
			await self._ended(agent, step)
			return step
		pending = {
			i.value[PENDING_KEY]: i.value
			for i in state.interrupts
			if isinstance(i.value, dict) and PENDING_KEY in i.value
		}
		resumed = _Resumed(
			self.graph,
			config,
			frozenset(pending),
			frozenset(_task_ids(state)),
			pending,
		)
		count = self._count(agent.id)
		count[0] += 1
		# No resume value for them: each interrupt of the thread's tasks takes
		# the value the thread kept for it, if any, or raises again.
		return await self._run(value, agent, config, resumed)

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
		await self._ended(agent, step)
		return step

	async def _ended(self, agent: Agent, step: Step) -> None:
		"""Delete a finished agent's thread, with ``delete_finished``: in a
		campaign once the host has recorded its end, else now."""
		if not (
			isinstance(step, Finished)
			and self.delete_finished
			and not isinstance(agent.input, Turn)
		):
			return
		if _agents.durable() and _agents.at_agent_end(
			agent.id, partial(self._delete_later, agent.id)
		):
			return
		await self._delete(agent.id)

	def _delete_later(self, thread_id: str) -> None:
		task = asyncio.ensure_future(self._delete(thread_id))
		self._deleting.add(task)
		task.add_done_callback(self._deleting.discard)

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


def _campaign_uid() -> str | None:
	"""The uid of the campaign whose host runs the current agent, if any."""
	uid = getattr(_agents.campaign(), "uid", None)
	return uid if isinstance(uid, str) else None


def _task_ids(state: StateSnapshot) -> set[str]:
	"""The ids of the tasks pending in a thread's checkpoint, and in its
	subgraphs' (``aget_state(..., subgraphs=True)``)."""
	ids = set()
	for task in state.tasks:
		ids.add(task.id)
		if task.state is not None and hasattr(task.state, "tasks"):
			ids |= _task_ids(task.state)
	return ids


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
