"""A campaign's front door: an MCP server through which the user's harness,
such as Claude Code, starts, steers, inspects and approves a campaign's agents.

``Door(host)`` serves one campaign: the agents of an ``AgentHost`` whose runner
is a ``LoopRunner``. ``door.server`` is the MCP server (the ``mcp`` extra), and
``await door.run_stdio()`` serves it over stdio, as a harness starts a local
MCP server. Its tools:

- ``start_agents``: start agents, one for each input; their ids.
- ``status``: the agents by outcome and by what they are doing now, the slots,
  the escalations that wait for a decision, and the last event's number.
- ``get_agent``: one agent: its state, its answer or error, its escalations,
  and the messages it was sent.
- ``message_agent``: steer an agent. A live agent reads the message before its
  next model call. One that has ended goes on from its history with it.
- ``set_limits``: change the cap on live agents, up to the door's ceiling.
- ``decide``: approve or deny an escalation.
- ``wait_events``: the campaign's events after a number, waiting for the next
  one if there is none yet. It reads the door's own log, never the scheduler.

Its resources: ``flowgentic://campaign/status``, ``.../escalations``,
``.../events``, and ``.../agents/{agent_id}``. When an event changes one, the
door publishes an update to the clients that listen for it (MCP's
``subscriptions/listen``). Its prompt, ``drive_campaign``, and the server's
instructions tell the harness's model how to drive the campaign.

**Escalations.** An agent asks a human with an inline tool that raises
``flowgentic.loop.Interrupt``, such as ``request_approval``. The host ends it
as interrupted, so it holds no slot while it waits. The door records an
escalation for each interrupted call, named ``<agent>:<model calls>:<call
id>``: the agent, the model calls it has made in all its runs, and the call's
id. Once each is decided, the agent starts again from its history, with each
decision as its call's result.

**Steering.** The door gives the runner its inbox (``LoopRunner.inbox``): a
message to a live agent joins its history before its next model call. A
message that an agent did not read before it finished makes it go on. A
message to an agent that failed, or was cancelled, starts it again from its
input, or from its last decision, and it calls its tools again; what a
failed run read goes back to its inbox for the next run. When an agent should
go on and the host's queue is full, it waits in the door, and goes on when an
agent ends or the cap rises.

**What the harness can do.** The door's verbs only, within the bounds its
author set: ``max_agents``, ``max_model_calls`` for each agent across all its
runs, the ceiling on live agents, and the host's ``max_queued``. But the
inputs and messages the harness sends become the agents' prompts, which
choose the agents' tools: a harness that starts or steers agents spends what
their tools spend. The other way, what the agents say reaches the harness's
model: their requests, answers and errors.

**Provenance.** Every start, end, escalation, decision, message and change of
limits is an event, numbered, with its time and its actor: ``harness`` for what
came through the door, ``campaign`` for what the agents did.

The door keeps the campaign in memory: its record ends when the door stops.
Starting the door starts the host; stopping it stops the host and cancels the
agents still live.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import time
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING, Any

from flowgentic._agents import CATEGORY, AgentState
from flowgentic.host import Agent, AgentHost, AgentResult, HostReport, QueueFull
from flowgentic.loop import (
	Interrupt,
	Interruption,
	LoopOutput,
	LoopRunner,
	ModelCallLimitExceeded,
)

try:
	from mcp.server.mcpserver import MCPServer
	from mcp.server.mcpserver.exceptions import ToolError
	from mcp.server.subscriptions import InMemorySubscriptionBus, ResourceUpdated
	from mcp_types import ToolAnnotations
except ModuleNotFoundError as exc:
	if exc.name not in {"mcp", "mcp_types"}:
		raise
	raise ModuleNotFoundError(
		"flowgentic.door needs the MCP SDK: install flowgentic[mcp]",
		name=exc.name,
	) from exc

if TYPE_CHECKING:
	from types import TracebackType

__all__ = [
	"AGENT_URI",
	"ESCALATIONS_URI",
	"EVENTS_URI",
	"STATUS_URI",
	"Door",
	"Escalation",
	"Event",
	"request_approval",
]

STATUS_URI = "flowgentic://campaign/status"
ESCALATIONS_URI = "flowgentic://campaign/escalations"
EVENTS_URI = "flowgentic://campaign/events"
AGENT_URI = "flowgentic://campaign/agents/{agent_id}"

# What an agent's status may be: running (queued or live), waiting for a human,
# or ended.
STATUSES = ("running", "waiting_for_human", "done", "failed", "cancelled")
_ENDED = frozenset({"done", "failed", "cancelled"})

HARNESS = "harness"
CAMPAIGN = "campaign"

# The most events one call of wait_events returns, and the longest it waits.
_PAGE = 100
_MAX_WAIT_S = 300.0
# What the harness sends: an id prefix, the length of an input, a message or a
# note, and the messages one agent may be sent.
_ID_PREFIX = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
_MAX_TEXT = 100_000
_MAX_MESSAGES = 100
# What an agent asks with, as JSON: kept, and in its escalation's event.
_MAX_REQUEST = 10_000
_EVENT_REQUEST = 1_000

INSTRUCTIONS = """\
This server is the front door of one Flowgentic campaign: agents that run on \
HPC resources. Through it you start agents, read their status and results, \
steer them, and bring their escalations to the user.

- Read `status` when the user asks, or after an event. To wait for something \
to happen, call `wait_events` with the last event's number: never call \
`status` in a loop.
- An escalation is an agent's question to the user. Show it to the user word \
for word, with the agent's id.
- Call `decide` only on the user's explicit word for that escalation. Never \
approve or deny one on your own, even when the answer seems clear.
- `message_agent` steers one agent; `set_limits` changes how many agents run \
at once. Tell the user what you changed."""

DRIVE = """\
You drive the Flowgentic campaign "{name}" for the user, through this \
server's tools.

1. Start agents with `start_agents` when the user asks, one input each.
2. Report with `status` and `get_agent`: agents by outcome and by what they \
are doing now, their answers and errors.
3. Wait with `wait_events(after=<last event>)`: it returns when something \
happens. Do not poll `status`.
4. When an agent escalates, show the user its request word for word. Call \
`decide` only with the user's own decision; add their words as the note.
5. Steer with `message_agent` and `set_limits` only when the user asks, and \
say what you changed."""

APPROVED = "Approved by the user."
DENIED = "Denied by the user."


async def request_approval(action: str, reason: str) -> str:
	"""Ask the user to approve an action before you take it: say what you want
	to do, and why. Their decision comes back as this tool's result. Go on
	with the action only if it says it is approved."""
	raise Interrupt({"action": action, "reason": reason})


@dataclass(slots=True)
class Event:
	"""Something that happened in the campaign: its number, its time (seconds
	since the epoch), its kind, who did it, the agent, and what else it says."""

	seq: int
	at: float
	kind: str
	actor: str
	agent: str | None = None
	detail: dict = field(default_factory=dict)

	def view(self) -> dict:
		return {
			"seq": self.seq,
			"at": _iso(self.at),
			"kind": self.kind,
			"actor": self.actor,
			"agent": self.agent,
			"detail": dict(self.detail),
		}


@dataclass(slots=True)
class Escalation:
	"""An agent's question to a human: the interrupted tool call, what its tool
	raised ``Interrupt`` with, and the decision once there is one."""

	id: str
	agent: str
	call_id: str
	tool: str
	request: Any
	at: float
	status: str = "pending"  # approved or denied once decided
	note: str = ""
	decided_at: float | None = None
	decided_by: str | None = None

	def view(self) -> dict:
		return {
			"id": self.id,
			"agent": self.agent,
			"tool": self.tool,
			"request": self.request,
			"at": _iso(self.at),
			"status": self.status,
			"note": self.note,
			"decided_at": None if self.decided_at is None else _iso(self.decided_at),
			"decided_by": self.decided_by,
		}


@dataclass(slots=True, eq=False)
class _Record:
	"""What the door knows of one agent."""

	id: str
	input: Any
	status: str = "running"
	runs: int = 0
	# The model calls it made or tried, in all its runs, failed ones included,
	# and in its current run: the runner asks the door's inbox before each.
	model_calls: int = 0
	run_calls: int = 0
	answer: Any = None
	error: str | None = None
	history: list[dict] | None = None  # the messages it goes on from
	sent: list[dict] = field(default_factory=list)  # every message, in order
	inbox: list[dict] = field(default_factory=list)  # sent, not read yet
	reading: list[dict] = field(default_factory=list)  # read by the current run
	waiting: list[Escalation] = field(default_factory=list)  # this stop's
	escalations: list[str] = field(default_factory=list)
	future: asyncio.Future | None = None


class Door:
	"""One campaign's MCP server, over an ``AgentHost``; see the module's
	docstring.

	``host``: a host that is not running yet, with no ``campaign`` (a door
	keeps its campaign in memory, for now), whose runner is a ``LoopRunner``
	with no inbox: the door gives it its own. ``name`` names the campaign.
	``max_live_agents_ceiling`` bounds what ``set_limits`` may set; it is the
	host's ``max_live_agents`` by default, so that the harness can lower the
	cap and raise it back, but never above what the campaign's author chose.
	``max_agents``: the most agents the campaign may hold, so that a harness
	cannot start more than its author meant; ``None`` for no bound.
	``max_model_calls``: the most model calls one agent may make in all its
	runs together, the runner's ``max_model_calls`` by default: a runner
	counts each run's from 0, so a harness could otherwise buy an agent a new
	budget with each message. The host's own ``max_queued`` bounds the agents
	waiting for a slot; an agent that should go on when the queue is full
	waits in the door. ``max_events``: how many events the door keeps, the
	latest.

	Creating a door lets the MCP SDK set up the root logger, on stderr at
	WARNING, if the process has not (``logging.basicConfig``).
	"""

	def __init__(
		self,
		host: AgentHost,
		*,
		name: str = "campaign",
		max_live_agents_ceiling: int | None = None,
		max_agents: int | None = 1_000,
		max_model_calls: int | None = None,
		max_events: int = 10_000,
	) -> None:
		runner = host.runner
		if not isinstance(runner, LoopRunner):
			raise TypeError(
				"a door serves the agents of a LoopRunner, not of "
				f"{type(runner).__name__}"
			)
		if runner.inbox is not None:
			raise ValueError("the runner has an inbox already: a door gives it its own")
		if getattr(host, "campaign", None) is not None:
			# A door goes on with an agent by submitting its id again, and stops
			# its agents with a cancel: in a durable campaign an ended id never
			# runs again, and a cancel ends an agent for good.
			raise ValueError(
				"a door cannot serve a host with a durable campaign yet: give it "
				"a host without one"
			)
		ceiling = (
			host.max_live_agents
			if max_live_agents_ceiling is None
			else max_live_agents_ceiling
		)
		if ceiling < host.max_live_agents:
			raise ValueError(
				f"max_live_agents_ceiling ({ceiling}) is below the host's "
				f"max_live_agents ({host.max_live_agents})"
			)
		if max_events < 1:
			raise ValueError("max_events must be at least 1")
		if max_agents is not None and max_agents < 1:
			raise ValueError("max_agents must be None or at least 1")
		if max_model_calls is None:
			max_model_calls = runner.max_model_calls
		if max_model_calls < 1:
			raise ValueError("max_model_calls must be None or at least 1")
		self.host = host
		self.name = name
		self.ceiling = ceiling
		self.max_agents = max_agents
		self.max_model_calls = max_model_calls
		self._runner = runner
		self._hook = self._inbox  # the runner's inbox while the door runs
		self._agents: dict[str, _Record] = {}
		# Agents that should go on, waiting for room in the host's queue, with
		# what they go on from, in order.
		self._held: dict[str, object] = {}
		self._prefixes: Counter[str] = Counter()
		self._escalations: dict[str, Escalation] = {}
		self._events: deque[Event] = deque(maxlen=max_events)
		self._seq = 0
		self._tick = asyncio.Event()  # set, and replaced, at each event
		self._bus = InMemorySubscriptionBus()
		self._dirty: set[str] = set()  # resources changed, not published yet
		self._flush: asyncio.Task | None = None
		self._open = False
		self._closed = False
		self._stopped = False
		self.server = self._make_server()

	# --- the door's life -----------------------------------------------------------

	async def start(self) -> None:
		"""Start the host, and take commands."""
		if self._open or self._closed:
			raise RuntimeError("a door starts once")
		if self._runner.inbox is not None:
			raise RuntimeError(
				"the runner has an inbox already: another door serves it"
			)
		self._runner.inbox = self._hook
		try:
			await self.host.start()
		except BaseException:
			self._release_inbox()
			raise
		self._open = True
		self._event("campaign_started", actor=CAMPAIGN, name=self.name)

	async def stop(self) -> HostReport:
		"""Stop the host, cancelling the agents still live, and take no more
		commands; the host's report."""
		if not self._open:
			raise RuntimeError("this door is not running")
		self._closed = True
		try:
			report = await self.host.stop(drain=False)
			await asyncio.sleep(0)  # the agents' futures' callbacks run
		finally:
			self._open = False
			self._release_inbox()
			for agent_id in list(self._held):  # they never went on
				del self._held[agent_id]
				self._agents[agent_id].status = "cancelled"
				self._event(
					"agent_ended", actor=CAMPAIGN, agent=agent_id, outcome="cancelled"
				)
			self._event("campaign_stopped", actor=CAMPAIGN)
			# The listeners hear the last changes, the stop included.
			flush, self._flush = self._flush, None
			if flush is not None:
				await asyncio.gather(flush, return_exceptions=True)
			self._stopped = True
			self._dirty.clear()
		return report

	def _release_inbox(self) -> None:
		"""Give the runner back its inbox, if it is still this door's."""
		if self._runner.inbox == self._hook:
			self._runner.inbox = None

	async def __aenter__(self) -> Door:
		await self.start()
		return self

	async def __aexit__(
		self,
		exc_type: type[BaseException] | None,
		exc: BaseException | None,
		tb: TracebackType | None,
	) -> None:
		if self._open:
			await self.stop()

	async def run_stdio(self) -> None:
		"""Start the door, serve it over stdin and stdout until the harness
		closes them, then stop it. Nothing else may write to stdout."""
		async with self:
			await self.server.run_stdio_async()

	# --- commands --------------------------------------------------------------------

	def start_agents(
		self, inputs: list[str], *, id_prefix: str = "agent", actor: str = HARNESS
	) -> dict:
		"""Start one agent for each input; their ids, and the inputs the host
		refused, with why."""
		self._check_open()
		if not inputs:
			raise ValueError("give at least one input")
		if not _ID_PREFIX.fullmatch(id_prefix):
			raise ValueError(
				"id_prefix is 1 to 64 letters, digits, '.', '_' or '-', starting "
				f"with a letter or a digit, not {id_prefix!r}"
			)
		for text in inputs:
			_check_text(text, "an input")
		if self.max_agents is not None and len(self._agents) + len(inputs) > (
			self.max_agents
		):
			raise ValueError(
				f"the campaign holds {len(self._agents)} agents, and may hold "
				f"{self.max_agents}, the most its author set: start fewer"
			)
		started, refused = [], []
		for i, text in enumerate(inputs):
			agent_id = self._new_id(id_prefix)
			rec = _Record(agent_id, text)
			try:
				self._submit(rec, text)
			except Exception as exc:  # QueueFull, or a host that stops
				refused.append({"input": i, "reason": f"{type(exc).__name__}: {exc}"})
				continue
			self._agents[agent_id] = rec
			started.append(agent_id)
			self._event(
				"agent_started", actor=actor, agent=agent_id, input=_short(text)
			)
		return {"started": started, "refused": refused}

	def message_agent(self, agent_id: str, text: str, *, actor: str = HARNESS) -> dict:
		"""Send ``text`` to an agent; how it reaches the agent."""
		self._check_open()
		rec = self._record(agent_id)
		_check_text(text, "a message")
		if len(rec.sent) >= _MAX_MESSAGES:
			raise ValueError(
				f"agent {agent_id} has been sent {len(rec.sent)} messages, the "
				"most a door takes for one agent"
			)
		went = True
		if rec.status == "running":
			delivery = "before its next model call"
		elif rec.status == "waiting_for_human":
			delivery = "when its escalations are decided"
		else:
			# It has ended. Done, it goes on from its history. Failed or
			# cancelled, it keeps no history of that run: it starts again from
			# its input, or from its last decision, and calls its tools again.
			self._check_budget(rec)
			if rec.status == "done":
				delivery = "it goes on from its history"
			elif rec.history is not None:
				delivery = (
					"it starts again from its last decision, and calls again the "
					"tools it called after it"
				)
			else:
				delivery = "it starts again from its input, and calls its tools again"
			start = rec.history if rec.history is not None else rec.input
			try:
				went = self._go_on(rec, start, actor)
			except Exception as exc:  # a host that takes no agents: nothing changes
				raise RuntimeError(
					f"agent {agent_id} could not go on, and the message was not "
					f"sent: {type(exc).__name__}: {exc}"
				) from exc
		# The run cannot read its inbox before this returns: it reads the
		# message before its next model call.
		entry = {"at": _iso(time.time()), "by": actor, "text": text, "delivered": False}
		rec.sent.append(entry)
		rec.inbox.append(entry)
		self._event("message", actor=actor, agent=agent_id, text=_short(text))
		out = {"agent": agent_id, "delivery": delivery}
		if not went:
			out["when"] = _HELD
		return out

	def set_limits(self, max_live_agents: int, *, actor: str = HARNESS) -> dict:
		"""Change the cap on live agents, within 1 and the ceiling."""
		self._check_open()
		if not 1 <= max_live_agents <= self.ceiling:
			raise ValueError(
				f"max_live_agents must be between 1 and {self.ceiling}, the "
				"ceiling the campaign's author set"
			)
		before = self.host.max_live_agents
		self.host.max_live_agents = max_live_agents
		self._event(
			"limits_changed",
			actor=actor,
			max_live_agents=max_live_agents,
			was=before,
		)
		self._go_on_held()
		return {"max_live_agents": max_live_agents, "was": before}

	def decide(
		self,
		escalation_id: str,
		approve: bool,
		note: str = "",
		*,
		actor: str = HARNESS,
	) -> dict:
		"""Approve or deny an escalation. Once all of its agent's escalations
		are decided, the agent goes on, with each decision as its call's
		result."""
		self._check_open()
		_check_text(note, "a note")
		esc = self._escalations.get(escalation_id)
		if esc is None:
			raise KeyError(f"no escalation {escalation_id!r}")
		if esc.status != "pending":
			raise ValueError(f"escalation {escalation_id} is {esc.status} already")
		rec = self._agents[esc.agent]
		esc.status = "approved" if approve else "denied"
		esc.note = note
		esc.decided_at = time.time()
		esc.decided_by = actor
		self._event(
			"decision",
			actor=actor,
			agent=esc.agent,
			escalation=esc.id,
			decision=esc.status,
			note=_short(note),
		)
		left = [e.id for e in rec.waiting if e.status == "pending"]
		if left:
			return {"escalation": esc.id, "decision": esc.status, "waiting_for": left}
		results = {e.call_id: _decision(e) for e in rec.waiting}
		rec.waiting = []
		# What it goes on from, and starts again from if that run fails.
		rec.history = _answered(rec.history or [], results)
		try:
			went = self._go_on(rec, rec.history, actor)
		except Exception as exc:  # a host that cannot take agents
			self._cannot_go_on(rec, exc)
			raise RuntimeError(
				f"the decision is recorded, but agent {rec.id} {rec.error}: "
				"message it to try again"
			) from exc
		return {
			"escalation": esc.id,
			"decision": esc.status,
			"agent": "goes on" if went else f"goes on {_HELD}",
		}

	# --- views -----------------------------------------------------------------------

	def status(self) -> dict:
		"""The campaign now: its agents by outcome and by what they do, the
		slots, the escalations that wait, and the last event's number."""
		counts = self.host.states.counts()
		# Waiting for a slot: in the host's queue, or in the door's when the
		# host's is full.
		now = {"queued": counts[AgentState.PENDING] + len(self._held)}
		for category in ("working", "waiting", "model_request"):
			now[category] = 0
		for state, n in counts.items():
			category = CATEGORY.get(state)
			if category is not None:
				now[category] += n
		slots = self.host.slots()  # the default group's, where the door's agents run
		outcomes = Counter(rec.status for rec in self._agents.values())
		return {
			"campaign": self.name,
			"open": self._open,
			"agents": {
				"total": len(self._agents),
				**{s: outcomes[s] for s in STATUSES},
			},
			"now": now,
			"slots": {
				"max_live_agents": slots.cap,
				"ceiling": self.ceiling,
				"live": slots.live,
				"suspended": slots.suspended,
				"resuming": slots.resuming,
				"waiting": slots.waiting,
			},
			"escalations": [e.view() for e in self._pending()],
			"last_event": self._seq,
		}

	def agent(self, agent_id: str) -> dict:
		"""One agent: its status and state, its answer or error, its
		escalations and the messages it was sent."""
		rec = self._record(agent_id)
		state = None
		if rec.id in self._held:
			state = AgentState.PENDING
		elif rec.status == "running":
			try:
				state = self.host.states.state(agent_id)
			except KeyError:  # it has just ended
				state = None
		return {
			"id": rec.id,
			"status": rec.status,
			"state": None if state is None else _state_name(state),
			"runs": rec.runs,
			"model_calls": rec.model_calls,
			"input": _short(rec.input),
			"answer": rec.answer,
			"error": rec.error,
			"escalations": [self._escalations[e].view() for e in rec.escalations],
			"messages": list(rec.sent),
			"history_length": len(rec.history or ()),
		}

	def escalations(self) -> dict:
		"""The escalations that wait for a decision, and the decided ones."""
		pending = [e.view() for e in self._pending()]
		decided = [
			e.view() for e in self._escalations.values() if e.status != "pending"
		]
		return {"pending": pending, "decided": decided}

	def events(self, after: int = 0, limit: int = _PAGE) -> dict:
		"""The events after number ``after``, at most ``limit``, oldest first."""
		after = min(max(0, after), self._seq)
		kept_from = self._events[0].seq if self._events else self._seq + 1
		out = [e.view() for e in self._events if e.seq > after][:limit]
		return {
			"events": out,
			"last_event": self._seq,
			"more": bool(out) and out[-1]["seq"] < self._seq,
			# events after `after` that the door no longer keeps
			"missed": max(0, kept_from - after - 1),
		}

	async def wait_events(self, after: int = 0, timeout_s: float = 60.0) -> dict:
		"""The events after number ``after``, waiting up to ``timeout_s`` (at
		most 300 s) for one if there is none yet."""
		timeout_s = min(max(0.0, timeout_s), _MAX_WAIT_S)
		after = min(max(0, after), self._seq)  # past the last: the next one
		if self._seq <= after and timeout_s > 0:
			tick = self._tick
			try:
				await asyncio.wait_for(tick.wait(), timeout_s)
			except TimeoutError:
				pass
		return self.events(after)

	# --- agents through the host ---------------------------------------------------

	def _submit(self, rec: _Record, agent_input: object) -> None:
		"""Give the host a run of the agent; if it refuses, nothing changes."""
		future = self.host.submit(Agent(rec.id, agent_input))
		rec.runs += 1
		rec.run_calls = 0
		rec.status = "running"
		rec.future = future
		future.add_done_callback(partial(self._ended, rec))

	def _go_on(self, rec: _Record, agent_input: object, actor: str) -> bool:
		"""Run an agent that has stopped again, from ``agent_input``: whether
		the host took it. When its queue is full, the agent waits in the
		door's, running, and goes on when an agent ends or the cap rises.
		Other refusals raise, and change nothing."""
		try:
			self._submit(rec, agent_input)
		except QueueFull as exc:
			self._held[rec.id] = agent_input
			rec.status = "running"
			self._event(
				"agent_held",
				actor=actor,
				agent=rec.id,
				reason=f"QueueFull: {exc}",
			)
			return False
		self._event("agent_resumed", actor=actor, agent=rec.id, run=rec.runs)
		return True

	def _go_on_held(self) -> None:
		"""Start the agents that wait in the door, in order, while the host
		takes them."""
		while self._held and not self._closed:
			agent_id, agent_input = next(iter(self._held.items()))
			rec = self._agents[agent_id]
			try:
				self._submit(rec, agent_input)
			except QueueFull:
				return
			except Exception as exc:  # a host that cannot take agents
				del self._held[agent_id]
				self._cannot_go_on(rec, exc)
				continue
			del self._held[agent_id]
			self._event("agent_resumed", actor=CAMPAIGN, agent=rec.id, run=rec.runs)

	def _cannot_go_on(self, rec: _Record, exc: BaseException) -> None:
		"""The host refused an agent that should go on, for good: it fails."""
		rec.status = "failed"
		rec.error = f"could not go on: {type(exc).__name__}: {exc}"
		self._event(
			"agent_ended",
			actor=CAMPAIGN,
			agent=rec.id,
			outcome="failed",
			error=rec.error,
		)

	def _check_budget(self, rec: _Record) -> None:
		if rec.model_calls >= self.max_model_calls:
			raise RuntimeError(
				f"agent {rec.id} has made {rec.model_calls} model calls, the most "
				"its author allows an agent (max_model_calls): it cannot go on"
			)

	def _ended(self, rec: _Record, future: asyncio.Future) -> None:
		"""An agent's run has ended: record how, and escalate or go on."""
		if rec.future is not future:
			return
		rec.future = None
		if future.cancelled():
			result, output = AgentResult(rec.id, status="cancelled"), None
		elif (exc := future.exception()) is not None:  # it stopped the host
			error = f"{type(exc).__name__}: {exc}"
			result, output = AgentResult(rec.id, status="failed", error=error), None
		else:
			result, output = future.result()
		if result.status in ("done", "interrupted"):
			rec.reading = []  # in its history now
		else:
			# A run that failed, or was cancelled, keeps no history: what it
			# read goes back to its inbox, unread, for its next run.
			for entry in rec.reading:
				entry["delivered"] = False
			rec.inbox[:0] = rec.reading
			rec.reading = []
		if result.status == "interrupted" and result.interrupts:
			self._escalate(rec, result.interrupts)
			self._go_on_held()
			return
		if result.status == "done":
			rec.status = "done"
			rec.error = None
			if isinstance(output, LoopOutput):
				rec.history = output.messages
				rec.answer = _answer(output)
			else:
				rec.answer = output
		elif result.status == "cancelled":
			rec.status = "cancelled"
		else:
			rec.status = "failed"
			rec.error = result.error or result.callback_error or result.status
		self._event(
			"agent_ended",
			actor=CAMPAIGN,
			agent=rec.id,
			outcome=rec.status,
			**({"error": rec.error} if rec.status == "failed" else {}),
			**({"unread": len(rec.inbox)} if rec.inbox else {}),
		)
		if (
			rec.status == "done"
			and rec.inbox
			and not self._closed
			# A run that asked the inbox: one that did not would leave the
			# messages unread again, and go on without end.
			and rec.run_calls > 0
			and rec.model_calls < self.max_model_calls
		):
			# Messages it finished before reading: it goes on with them. A host
			# that takes no agents leaves it done, its messages unread.
			with contextlib.suppress(Exception):
				self._go_on(rec, rec.history or rec.input, CAMPAIGN)
		self._go_on_held()

	def _escalate(self, rec: _Record, stops: tuple[Any, ...]) -> None:
		rec.waiting = []
		for stop in stops:
			if not isinstance(stop, Interruption):  # a LoopRunner gives these only
				continue
			rec.history = stop.messages
			# The reply that asked was the agent's last model call: the stops
			# of one reply share its count.
			call = stop.tool_call
			call_id = call.get("id", "")
			esc = Escalation(
				id=self._escalation_id(rec.id, rec.model_calls, call_id),
				agent=rec.id,
				call_id=call_id,
				tool=(call.get("function") or {}).get("name", ""),
				request=_bounded(_jsonable(stop.value), _MAX_REQUEST),
				at=time.time(),
			)
			self._escalations[esc.id] = esc
			rec.waiting.append(esc)
			rec.escalations.append(esc.id)
			self._event(
				"escalation",
				actor=CAMPAIGN,
				agent=rec.id,
				escalation=esc.id,
				request=_bounded(esc.request, _EVENT_REQUEST),
			)
		if rec.waiting:
			rec.status = "waiting_for_human"
			return
		rec.status = "failed"  # interrupted, with nothing to ask
		rec.error = "interrupted without an Interruption to escalate"
		self._event(
			"agent_ended",
			actor=CAMPAIGN,
			agent=rec.id,
			outcome="failed",
			error=rec.error,
		)

	def _inbox(self, agent_id: str) -> list[str]:
		"""The runner's inbox, which it asks before each model call: the
		messages an agent has not read yet, once. It counts the agent's model
		calls, and stops the agent at the door's ``max_model_calls``."""
		rec = self._agents.get(agent_id)
		if rec is None:
			return []
		if rec.model_calls >= self.max_model_calls:
			raise ModelCallLimitExceeded(
				f"agent {agent_id!r} has made {rec.model_calls} model calls in all "
				"its runs, the most its door allows (max_model_calls)"
			)
		rec.model_calls += 1
		rec.run_calls += 1
		if not rec.inbox:
			return []
		read, rec.inbox = rec.inbox, []
		for entry in read:
			entry["delivered"] = True
		rec.reading.extend(read)
		self._event("message_read", actor=CAMPAIGN, agent=agent_id, count=len(read))
		return [entry["text"] for entry in read]

	# --- events and their notifications ----------------------------------------------

	def _event(
		self, kind: str, *, actor: str, agent: str | None = None, **detail: object
	) -> Event:
		self._seq += 1
		event = Event(self._seq, time.time(), kind, actor, agent, detail)
		self._events.append(event)
		tick, self._tick = self._tick, asyncio.Event()
		tick.set()
		self._dirty.update((STATUS_URI, EVENTS_URI))
		if agent is not None:
			self._dirty.add(AGENT_URI.format(agent_id=agent))
		if kind in ("escalation", "decision"):
			self._dirty.add(ESCALATIONS_URI)
		self._schedule_flush()
		return event

	def _schedule_flush(self) -> None:
		"""Publish what changed once the current burst of events is over."""
		if self._stopped or (self._flush is not None and not self._flush.done()):
			return
		try:
			loop = asyncio.get_running_loop()
		except RuntimeError:  # no loop: no listener either
			self._dirty.clear()
			return
		self._flush = loop.create_task(self._publish(), name="flowgentic-door")

	async def _publish(self) -> None:
		await asyncio.sleep(0)  # let a burst of events end first
		while self._dirty:
			uris, self._dirty = self._dirty, set()
			for uri in sorted(uris):
				await self._bus.publish(ResourceUpdated(uri=uri))

	# --- helpers ---------------------------------------------------------------------

	def _check_open(self) -> None:
		if not self._open:
			raise RuntimeError("the campaign is not running")

	def _record(self, agent_id: str) -> _Record:
		rec = self._agents.get(agent_id)
		if rec is None:
			raise KeyError(f"no agent {agent_id!r} in this campaign")
		return rec

	def _new_id(self, prefix: str) -> str:
		while True:
			agent_id = f"{prefix}-{self._prefixes[prefix]}"
			self._prefixes[prefix] += 1
			if agent_id not in self._agents:
				return agent_id

	def _escalation_id(self, agent_id: str, calls: int, call_id: str) -> str:
		"""``<agent>:<model calls>:<call id>``: the same across processes, and
		unique even where a server numbers its calls per reply."""
		esc_id = f"{agent_id}:{calls}:{call_id}"
		n = 1
		while esc_id in self._escalations:  # never, but a door must not lose one
			n += 1
			esc_id = f"{agent_id}:{calls}:{call_id}#{n}"
		return esc_id

	def _pending(self) -> list[Escalation]:
		return [e for e in self._escalations.values() if e.status == "pending"]

	# --- the MCP server --------------------------------------------------------------

	def _make_server(self) -> MCPServer:
		server = MCPServer(
			name="flowgentic",
			title=f"Flowgentic campaign {self.name}",
			instructions=INSTRUCTIONS,
			subscriptions=self._bus,
			log_level="WARNING",
		)
		read_only = ToolAnnotations(read_only_hint=True)
		door = self
		# Every function is async: the server runs a sync one on a worker thread,
		# and the door's state and its host belong to the event loop.

		@server.tool()
		async def start_agents(inputs: list[str], id_prefix: str = "agent") -> dict:
			"""Start one agent of the campaign for each input: the task you give
			it, in words. Returns the new agents' ids."""
			return _as_tool(door.start_agents, inputs, id_prefix=id_prefix)

		@server.tool(annotations=read_only)
		async def status() -> dict:
			"""The campaign now: agents by outcome (running, waiting for a human,
			done, failed, cancelled) and by what they do (queued, working,
			waiting, model request), the slots, the escalations waiting for the
			user, and the last event's number."""
			return door.status()

		@server.tool(annotations=read_only)
		async def get_agent(agent_id: str) -> dict:
			"""One agent: its status, its answer or error, its escalations and
			their decisions, and the messages it was sent."""
			return _as_tool(door.agent, agent_id)

		@server.tool()
		async def message_agent(agent_id: str, text: str) -> dict:
			"""Send a message to one agent, to steer it. A running agent reads it
			before its next model call. One that has ended runs again with it:
			from its history if it finished, else from its input or its last
			decision, calling its tools again. The result says which."""
			return _as_tool(door.message_agent, agent_id, text)

		@server.tool(annotations=ToolAnnotations(idempotent_hint=True))
		async def set_limits(max_live_agents: int) -> dict:
			"""Change how many agents may run at once, from 1 up to the ceiling
			the campaign's author set. Lowering it stops no running agent."""
			return _as_tool(door.set_limits, max_live_agents)

		@server.tool(annotations=ToolAnnotations(destructive_hint=True))
		async def decide(escalation_id: str, approve: bool, note: str = "") -> dict:
			"""Approve or deny an agent's escalation, ONLY on the user's explicit
			decision for it: never on your own. Put the user's words in the note;
			the agent reads them with the decision."""
			return _as_tool(door.decide, escalation_id, approve, note)

		@server.tool(annotations=read_only)
		async def wait_events(after: int = 0, timeout_s: float = 60.0) -> dict:
			"""The campaign's events after number `after`, waiting up to
			`timeout_s` seconds (at most 300) for the next one if there is none
			yet. Use it, not repeated status calls, to wait for something to
			happen."""
			return await door.wait_events(after, timeout_s)

		@server.resource(STATUS_URI, mime_type="application/json")
		async def status_resource() -> str:
			"""The campaign's status, as the status tool returns it."""
			return _json(door.status())

		@server.resource(ESCALATIONS_URI, mime_type="application/json")
		async def escalations_resource() -> str:
			"""The escalations waiting for the user, and those decided."""
			return _json(door.escalations())

		@server.resource(EVENTS_URI, mime_type="application/json")
		async def events_resource() -> str:
			"""The campaign's latest events."""
			return _json(door.events(max(0, door._seq - _PAGE)))

		@server.resource(AGENT_URI, mime_type="application/json")
		async def agent_resource(agent_id: str) -> str:
			"""One agent, as get_agent returns it."""
			return _json(door.agent(agent_id))

		@server.prompt()
		async def drive_campaign() -> str:
			"""How to drive this campaign for the user."""
			return DRIVE.format(name=door.name)

		return server


def _as_tool(fn: Callable[..., dict], *args: object, **kwargs: object) -> dict:
	"""Call a command; its refusals become tool errors the model can read."""
	try:
		return fn(*args, **kwargs)
	except (KeyError, ValueError, RuntimeError) as exc:
		message = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
		raise ToolError(str(message)) from exc


def _check_text(text: object, what: str) -> None:
	if not isinstance(text, str):
		raise ValueError(f"{what} is text, not {type(text).__name__}")
	if len(text) > _MAX_TEXT:
		raise ValueError(f"{what} is at most {_MAX_TEXT} characters, not {len(text)}")


# How a go-on that waits in the door is told.
_HELD = "once the host has room: when an agent ends or the cap rises"


def _bounded(value: object, limit: int) -> Any:  # noqa: ANN401  # JSON or text
	"""``value``, or its JSON text cut to ``limit`` characters if longer."""
	text = json.dumps(value, default=str, ensure_ascii=False)
	return value if len(text) <= limit else _short(text, limit)


def _decision(esc: Escalation) -> str:
	text = APPROVED if esc.status == "approved" else DENIED
	return f"{text} {esc.note}".strip()


def _answered(history: list[dict], results: dict[str, str]) -> list[dict]:
	"""``history`` with a tool result for each call in ``results``, the
	results after its last reply in the order of that reply's calls."""
	answers = (
		{"role": "tool", "tool_call_id": c, "content": r} for c, r in results.items()
	)
	out = [*history, *answers]
	for i in range(len(out) - 1, -1, -1):
		if out[i].get("role") == "assistant":
			order = {
				c.get("id"): n for n, c in enumerate(out[i].get("tool_calls") or ())
			}
			last = len(order)
			out[i + 1 :] = sorted(
				out[i + 1 :], key=lambda m: order.get(m.get("tool_call_id"), last)
			)
			break
	return out


def _answer(output: LoopOutput) -> Any:  # noqa: ANN401  # the agent's answer
	if output.structured_response is not None:
		answer = output.structured_response
		dump = getattr(answer, "model_dump", None)
		return dump(mode="json") if callable(dump) else _jsonable(answer)
	for message in reversed(output.messages):
		if message.get("role") == "assistant":
			return message.get("content")
	return None


def _state_name(state: AgentState) -> str:
	return "queued" if state == AgentState.PENDING else state.name.lower()


def _short(value: object, limit: int = 500) -> str:
	text = value if isinstance(value, str) else repr(value)
	return text if len(text) <= limit else text[: limit - 1] + "…"


def _jsonable(value: object) -> Any:  # noqa: ANN401
	"""``value`` as JSON reads it, or its text."""
	try:
		return json.loads(json.dumps(value, default=str))
	except (TypeError, ValueError):
		return str(value)


def _json(value: object) -> str:
	return json.dumps(value, default=str, ensure_ascii=False)


def _iso(t: float) -> str:
	return datetime.fromtimestamp(t, UTC).isoformat(timespec="seconds")
