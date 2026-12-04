"""A campaign's holder: the one process that applies the commands sent to a
campaign, keeps its log, and gives its agents their messages.

``Holder(campaign, host)`` holds a campaign while its host runs its agents.
Anything may send the campaign a command (``Campaign.send``), from this
process or another, such as a front door that a harness drives: the holder
lists them once every ``every`` seconds, or at once with ``poll()``, and
applies each once, in the order sent:

- ``add``: queues agents the campaign does not know, within its ``max_agents``
  ceiling, and gives them to the host.
- ``message``: keeps a message for an agent, which reads it before its next
  model call, through its ``LoopRunner``'s inbox. An agent that has ended
  goes on with it: from its history if it finished, else from its input or
  its last decision; one interrupted, once its escalations are decided, at
  once if they are, and from its input if its record kept none. One that
  finishes before it reads its messages goes on with them, if its run read
  its inbox at all.
- ``answer``: decides one of an interrupted agent's escalations. Once all are
  decided, the agent goes on: an agent loop's from its history, each
  decision its call's result; a graph's from the thread its runner kept,
  each question's ``interrupt()`` returning its decision.
- ``limits``: changes limits within the ceilings its author set
  (``Campaign.open(limits=...)``): any limit given a ceiling, such as the
  host's cap on live agents (``max_live_agents``), the agents the campaign
  may hold (``max_agents``), and the bound on each agent's model calls over
  all its runs (``max_model_calls``).
- ``cancel``: ends an agent as ``cancelled``.
- ``wake``: gives the host an agent, or all, that has not ended, and reopens
  an interrupted one whose escalations are all decided, as when it is
  answered; with no host, names them, for the job a watcher submits
  (``flowgentic.campaign.watch``).

An agent reopened by a message, an answer or a wake starts again from what
it goes on from (``AgentRecord.restart``): the host deletes its runner's
saved state, if any, rather than resume it. But a graph's agent answered
resumes its thread with its decisions (``AgentRecord.answers``).

Messages reach an agent at least once: a holder killed after an agent's
history took a message, before the message left the store, gives it again.
So each goes as ``InboxMessage``, keyed by its command, and the agent loop
takes each key once: the keys its history holds go with it, into its saved
state, its output, its interruptions and the input it goes on from.

Applying a command writes its effect, then its outcome to the log, naming
the command, then deletes it. A holder killed between two of those finds the
command again, and applying it again changes nothing, though its outcome may
say it differently (``already``); the agents it added or reopened wait for
``resume_agents`` or a ``wake``. A command whose store calls fail is tried
again at the next look, and refused at its third; one whose outcome is
logged and whose delete failed is only deleted. A command it cannot apply is
logged as ``refused``, with why. The log (``Campaign.log``) also says when
each agent starts, resumes, ends and escalates, and when it reads its
messages. Only the holder writes it.

The holder holds the campaign from ``start`` to ``stop``, which leaves the
host's agents by default: they go on in the next allocation, under the next
holder. With no host it applies commands to the records alone, and keeps
messages for the next host. It keeps a lease on the campaign meanwhile, so
no other process opens it unless told to take over; a holder taken over is
stale: it stops, its agents left as they are, and applies nothing more.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from flowgentic.campaign import (
	DECISIONS,
	ENDED,
	AgentRecord,
	Campaign,
	CampaignHeld,
	Command,
	_asked_by,
	_escape,
	_record,
	_settle,
	_waits_on_task,
)
from flowgentic.host import _SERVED, Agent, QueueFull
from flowgentic.store import StaleEpoch

if TYPE_CHECKING:
	from types import TracebackType

	from flowgentic.host import AgentHost, HostReport

__all__ = ["Holder"]

log = logging.getLogger(__name__)

CAMPAIGN = "campaign"

# What a command may carry: a message's or a note's length, and the agents
# one ``add`` may queue.
_MAX_TEXT = 100_000
_MAX_ADD = 1_000
# How much of a text, and of an escalation's request as JSON, an entry holds.
_SHORT = 500
_REQUEST = 1_000
# Polls in a row a command may fail in before it is refused.
_TRIES = 3

_GOES_ON = {
	"done": "it goes on from its history",
	"failed": "it starts again from its input or its last decision",
	"cancelled": "it starts again from its input or its last decision",
	"interrupted": "it goes on from its decisions",
}

Effect = tuple[str, dict, "Callable[[], None] | None"]


class _Refused(Exception):  # noqa: N818  # a command's refusal, with why
	pass


class Holder:
	"""Holds ``campaign``, with its ``host`` if given; see the module's
	docstring.

	``host``: a host whose ``campaign`` is this one, started or not; the
	holder starts it if not. Not one running ``run`` or ``run_indexed``,
	whose agents it can neither give nor cancel. Its runner's inbox, if it
	has one (``LoopRunner``), must be free: the holder gives it its own,
	which gives each message as an ``InboxMessage``, keyed by its command,
	and may give it again; the runner must take each key once.
	Another runner's agents are sent no messages. ``every``: seconds between
	two looks for commands, each one listing of the campaign's commands.
	``ttl``: seconds of the lease it keeps on the campaign, renewed every
	third of them: a holder killed holds it that long at most."""

	def __init__(
		self,
		campaign: Campaign,
		host: AgentHost | None = None,
		*,
		every: float = 2.0,
		ttl: float = 60.0,
	) -> None:
		if host is not None and host.campaign is not campaign:
			raise ValueError("the host's campaign is not this campaign object")
		if not every > 0:
			raise ValueError("every must be more than 0 seconds")
		if not ttl > 0:
			raise ValueError("ttl must be more than 0 seconds")
		runner = None if host is None else host.runner
		self._reads = runner is not None and hasattr(runner, "inbox")
		if self._reads and runner.inbox is not None:
			raise ValueError(
				"the runner has an inbox already: a holder gives it its own"
			)
		self.campaign = campaign
		self.host = host
		self.every = every
		self.ttl = ttl
		self.ceilings: dict[str, Any] = {}
		self._pending: dict[str, list[tuple[str, dict]]] = {}  # unread, in order
		self._reading: dict[str, list[tuple[str, dict]]] = {}  # read by its run
		self._asked: set[str] = set()  # agents whose run has asked its inbox
		self._held: list[str] = []  # to give the host once it can take them
		self._full: set[str] = set()  # held, and logged as such
		self._failures: dict[str, int] = {}  # polls each command failed in
		self._logged: set[str] = set()  # commands logged, their deletes left
		self._cancels: dict[str, str] = {}  # live agents cancelled, by command
		self._tasks: set[asyncio.Future] = set()  # reopens and deletes
		self._lock = asyncio.Lock()  # one poll at a time
		self._watch: asyncio.Task | None = None
		self._open = False
		self._closed = False
		self._stopping: asyncio.Future | None = None  # a stale holder's stop
		self._ending: asyncio.Future | None = None  # the one stop

	# --- its life ---------------------------------------------------------

	@property
	def running(self) -> bool:
		"""Whether the holder holds its campaign: from ``start`` to ``stop``."""
		return self._open

	async def start(self, *, take_over: bool = False) -> None:
		"""Take the campaign: open it with a lease (``CampaignHeld`` while
		another process's is live, unless ``take_over``), take its log, finish
		the command a holder before was killed applying, if any, load the
		messages not read yet, set the host's cap from the campaign's
		settings, start the host, and apply the commands waiting; then look
		again every ``every`` seconds."""
		if self._open or self._closed:
			raise RuntimeError("a holder starts once")
		c = self.campaign
		if c._listener is not None:
			raise RuntimeError("another holder holds this campaign object")
		c._listener = self
		try:
			host = self.host
			session = None if host is None else host._session
			if session is not None and session.mode != _SERVED:
				raise ValueError(
					"the host runs a fixed set of agents (run or run_indexed): a "
					"holder needs one started with start(), or not running"
				)
			if not c.opened:
				await c.open(ttl=self.ttl, take_over=take_over)
			elif c.ttl is None:
				await c.hold(self.ttl)
			await c._keep_log()
			c.note("campaign_opened", epoch=c.epoch, owner=c.owner)
			self.ceilings = dict(c.limits)
			if host is not None:
				self.ceilings.setdefault("max_live_agents", host.max_live_agents)
				host.max_live_agents = self._limit("max_live_agents")
				await c.keep_host(
					{
						"reads_messages": self._reads,
						"max_live_agents": self.ceilings["max_live_agents"],
					}
				)
			elif c.last_host.get("max_live_agents") is not None:
				# The next host's, as the last one had it.
				self.ceilings.setdefault(
					"max_live_agents", c.last_host["max_live_agents"]
				)
			await self._recover()
			for agent_id, key, data in await c.messages():
				self._pending.setdefault(agent_id, []).append((key, data))
			await self._drop_taken()
			if self._reads:
				host.runner.inbox = self._inbox
			if host is not None and not host.running:
				await host.start()
		except BaseException as exc:
			self._release()
			with contextlib.suppress(Exception):
				await c.release()
			if isinstance(exc, StaleEpoch):
				raise CampaignHeld(
					f"campaign {c.name}: another process took it over as this holder "
					"started"
				) from exc
			raise
		self._open = True
		try:
			await self.poll()
		except Exception as exc:  # the store's: the next look tries again
			log.warning(
				"campaign %s: could not read its commands (%s: %s): tried again in "
				"%s s",
				c.name,
				type(exc).__name__,
				exc,
				self.every,
			)
		if c.stale:  # taken over as it started: it holds nothing
			with contextlib.suppress(Exception):
				await self.stop(leave=True)
			raise CampaignHeld(
				f"campaign {c.name}: another process took it over as this holder "
				"started"
			)
		if self._closed:  # stopped as it started
			return
		self._watch = asyncio.get_running_loop().create_task(
			self._look(), name="flowgentic-holder"
		)

	async def stop(self, *, leave: bool = True) -> HostReport | None:
		"""Stop applying commands, and stop the host, if it runs: its agents
		leave, to go on under the next holder, or, with ``leave=False``, run
		to their ends first. The host's report; ``None`` without a host.

		The lease goes; the campaign stays its caller's, to flush and read,
		and to close (``Campaign.close``) once the process is done with it."""
		if self._ending is None:
			if not self._open:
				raise RuntimeError("this holder does not hold its campaign")
			self._ending = asyncio.ensure_future(self._stop(leave))
		return await asyncio.shield(self._ending)

	async def _stop(self, leave: bool) -> HostReport | None:
		self._closed = True
		async with self._lock:  # the command being applied, to its end
			# Its look, read now: one ``start`` made meanwhile too.
			watch, self._watch = self._watch, None
			if watch is not None:
				watch.cancel()
		if watch is not None:
			with contextlib.suppress(asyncio.CancelledError):
				await watch
		report = None
		c = self.campaign
		try:
			if self.host is not None and self.host.running:
				report = await self.host.stop(leave=leave, drain=not leave)
			await _settle(lambda: self._tasks)
			c.note("campaign_left" if leave else "campaign_stopped", epoch=c.epoch)
			await c.flush()
			await c._flush_log()
		finally:
			self._open = False
			self._release()
			# Whatever failed: a lease left would be renewed while this
			# process lives.
			with contextlib.suppress(Exception):
				await c.release()
		return report

	def _release(self) -> None:
		c = self.campaign
		if c._listener is self:
			c._listener = None
			c._logging = False
		if self._reads and self.host.runner.inbox == self._inbox:
			self.host.runner.inbox = None

	async def __aenter__(self) -> Holder:
		await self.start()
		return self

	async def __aexit__(
		self,
		exc_type: type[BaseException] | None,
		exc: BaseException | None,
		tb: TracebackType | None,
	) -> None:
		"""``stop``, leaving: the agents go on under the next holder."""
		if self._open or self._ending is not None:
			await self.stop(leave=True)

	async def resume_agents(self) -> list[str]:
		"""Give the host every agent of the campaign that has not ended and
		that it does not hold; their ids. Those its queue has no room for wait
		in the holder, and go as agents end."""
		self._check_host()
		records = await self.campaign.agents()
		ids = [r.id for r in records if not r.ended and not self.host.holds(r.id)]
		self._submit(ids)
		return ids

	async def idle(self) -> None:
		"""Wait until the host holds no agent, and none waits in the holder:
		each has ended, or waits for a human."""
		self._check_host()
		host = self.host
		while self._tasks or (host.running and (host.holds() or self._held)):
			await asyncio.sleep(0.05)
			self._submit_held()

	# --- commands ---------------------------------------------------------

	async def poll(self) -> int:
		"""Apply the commands sent and not applied yet, in the order sent; how
		many. A command whose store calls fail is tried again at the next
		look, with the commands after it, and refused at its third; one whose
		outcome is logged and whose delete failed is only deleted."""
		if not self._open:
			raise RuntimeError("this holder does not hold its campaign")
		async with self._lock:
			self._submit_held()
			applied = 0
			for command in await self.campaign.commands():
				if self._closed or self.campaign.stale:
					break
				try:
					await self._apply(command)
				except Exception as exc:
					tries = self._failures.get(command.key, 0) + 1
					self._failures[command.key] = tries
					# Logged: refusing it would log it twice.
					refuse = tries >= _TRIES and command.key not in self._logged
					log.warning(
						"campaign %s: command %s (%s) failed (%s: %s)%s",
						self.campaign.name,
						command.key,
						command.kind,
						type(exc).__name__,
						exc,
						"; refused" if refuse else "; tried again later",
					)
					if not refuse:
						break
					reason = f"{type(exc).__name__}: {exc}"
					await self._drop(command)
					await self._close(
						command,
						"refused",
						{"command_kind": command.kind, "reason": reason},
					)
				self._failures.pop(command.key, None)
				applied += 1
			return applied

	async def _look(self) -> None:
		while True:
			await asyncio.sleep(self.every)
			try:
				await self.poll()
			except Exception as exc:
				log.warning(
					"campaign %s: could not read its commands (%s: %s)",
					self.campaign.name,
					type(exc).__name__,
					exc,
				)

	async def _apply(self, command: Command) -> None:
		"""Apply one command: its effect, then its outcome, then its delete;
		then what it does live, such as giving the host an agent."""
		if command.key in self._logged:  # its delete failed: the rest is done
			await self._delete(command.key)
			return
		then = None
		try:
			kind, detail, then = await self._effect(command)
		except _Refused as exc:
			kind, detail = "refused", {"command_kind": command.kind, "reason": str(exc)}
		await self._close(command, kind, detail)
		if then is not None:
			then()

	async def _close(self, command: Command, kind: str, detail: dict) -> None:
		"""Log a command's outcome and delete it, after a marker that lets the
		next holder finish this if the process is killed meanwhile."""
		c = self.campaign
		entry = {
			"kind": kind,
			"actor": command.actor or CAMPAIGN,
			"agent": command.agent,
			"detail": {"command": command.key, **detail},
		}
		marker = {"command": command.key, "after": c._log_seq, "entry": entry}
		await c._call("put", _marker(c), marker)
		await self._log(entry)
		self._logged.add(command.key)
		await self._delete(command.key)

	async def _delete(self, key: str) -> None:
		c = self.campaign
		await c._call("delete", c.command_key(key))
		self._logged.discard(key)

	async def _drop(self, command: Command) -> None:
		"""A refused message is not delivered: out of its agent's inbox, if
		its effect put it there."""
		agent_id = command.agent
		if command.kind != "message" or not isinstance(agent_id, str):
			return
		pending = self._pending.get(agent_id)
		if pending:
			pending[:] = [(k, m) for k, m in pending if k != command.key]
		c = self.campaign
		try:
			await c._call("delete", c.message_key(agent_id, command.key))
		except Exception as exc:  # the store's: the next run may read it
			log.warning(
				"campaign %s: refused message %s stays in agent %s's inbox (%s)",
				c.name,
				command.key,
				agent_id,
				exc,
			)

	async def _drop_taken(self) -> None:
		"""Take out of the inbox the messages an agent's record says its
		history holds already: a process killed after the record was written,
		before their deletes, left them there. Those a saved state holds, the
		runner leaves out."""
		for agent_id in list(self._pending):
			record = await self.campaign.record(agent_id)
			if record is not None:
				self._drop_held(agent_id, _taken(record))

	def _drop_held(self, agent_id: str, taken: set[str]) -> None:
		"""Take the messages whose keys are ``taken`` out of the agent's inbox,
		here and in the store."""
		pending = self._pending.get(agent_id)
		if not pending or not taken:
			return
		c = self.campaign
		for key, _ in pending:
			if key in taken:
				self._track(c._call("delete", c.message_key(agent_id, key)))
		left = [(k, m) for k, m in pending if k not in taken]
		if left:
			self._pending[agent_id] = left
		else:
			del self._pending[agent_id]

	async def _recover(self) -> None:
		"""Finish the command the holder before was closing when it ended: log
		its outcome, unless the log has it, and delete it."""
		c = self.campaign
		marker = await c._call("get", _marker(c), None)
		if not isinstance(marker, dict) or not marker.get("command"):
			return
		key = marker["command"]
		if not await c._call("contains", c.command_key(key)):
			return
		after, logged = int(marker.get("after") or 0), False
		while not logged:
			entries = await c.log(after, 1_000)
			if not entries:
				break
			logged = any(e.detail.get("command") == key for e in entries)
			after = entries[-1].seq
		if not logged:
			await self._log(marker["entry"])
		await c._call("delete", c.command_key(key))

	async def _log(self, entry: Mapping[str, Any]) -> None:
		put = self.campaign.note(
			entry["kind"], actor=entry["actor"], agent=entry["agent"], **entry["detail"]
		)
		if put is not None:
			await put

	async def _effect(self, command: Command) -> Effect:
		"""A command's effect, written: its outcome's kind and detail, and what
		to do once the outcome is logged. ``_Refused`` for one it cannot
		apply."""
		handler = {
			"add": self._add,
			"message": self._message,
			"answer": self._answer,
			"limits": self._limits,
			"cancel": self._cancel,
			"wake": self._wake,
		}.get(command.kind)
		if command.detail.get("again"):  # the store failed to read it
			raise RuntimeError(f"cannot read the command: {command.detail['error']}")
		if handler is None:
			reason = command.detail.get("error") or f"no command {command.kind!r}"
			raise _Refused(f"cannot read the command: {reason}")
		return await handler(command)

	async def _add(self, command: Command) -> Effect:
		agents = command.detail.get("agents")
		if not isinstance(agents, list) or not agents:
			raise _Refused("give agents, a list of {'id', 'input'}")
		if len(agents) > _MAX_ADD:
			raise _Refused(f"at most {_MAX_ADD} agents a command, not {len(agents)}")
		ids = []
		for spec in agents:
			agent_id = spec.get("id") if isinstance(spec, Mapping) else None
			if not isinstance(agent_id, str) or not agent_id:
				raise _Refused("each agent is {'id': a non-empty string, 'input': ...}")
			ids.append(agent_id)
		if len(set(ids)) != len(ids):
			raise _Refused("the agents' ids repeat")
		c = self.campaign
		bound = self._limit("max_agents")
		if bound is not None:
			start = f"{c.prefix}agents/"
			have = {k[len(start) :] for k in await c._call("keys", start)}
			new = sum(_escape(i) not in have for i in ids)
			if len(have) + new > bound:
				raise _Refused(
					f"the campaign holds {len(have)} agents, and may hold {bound} "
					f"(max_agents): {new} more is too many"
				)
		added = await c._add(
			[Agent(spec["id"], spec.get("input")) for spec in agents], command.key
		)
		known = [i for i in ids if i not in set(added)]
		then = None if self.host is None else (lambda: self._submit(added))
		return "agents_added", {"added": added, "known": known}, then

	async def _message(self, command: Command) -> Effect:
		agent_id = self._agent_of(command)
		text = command.detail.get("text")
		_check_text(text, "a message")
		if not self._reads and self.host is not None:
			raise _Refused("the host's runner reads no messages: it has no inbox")
		c = self.campaign
		if self.host is None and c.last_host.get("reads_messages") is False:
			raise _Refused(
				"the runner of the campaign's last host read no messages: it has no "
				"inbox"
			)
		data = await c._call("get", c.agent_key(agent_id), None)
		if not isinstance(data, dict):
			if self.host is None or not self.host.holds(agent_id):
				raise _Refused(f"no agent {agent_id!r} in the campaign")
			data = None
		record = None if data is None else _record(agent_id, data)
		# A reopen this command wrote before its holder was killed.
		again = data is not None and data.get("command") == command.key
		goes_on = None
		if record is not None and record.ended:
			goes_on = self._goes_on(record)
		# The message first: a holder killed before the reopen applies the
		# command again, and finds it there.
		message = {"text": text, "actor": command.actor, "at": command.at}
		await c._call("put", c.message_key(agent_id, command.key), message)
		pending = self._pending.setdefault(agent_id, [])
		if all(k != command.key for k, _ in pending):
			pending.append((command.key, message))
		detail: dict[str, Any] = {"text": _short(text), "reopened": False}
		if again and record.status == "queued":
			detail.update(delivery="it goes on with it", reopened=True)
			return "message", detail, self._then_submit(agent_id)
		if record is not None and record.ended and goes_on is None:
			detail["delivery"] = _waits(record)
			return "message", detail, None
		if goes_on is not None:
			change = _reopening(command.key, goes_on[0], record.updated)
			if await c._update(agent_id, change, "reopened") is not None:
				detail.update(delivery=goes_on[1], reopened=True)
				return "message", detail, self._then_submit(agent_id)
		detail["delivery"] = "before its next model call"
		return "message", detail, None

	async def _answer(self, command: Command) -> Effect:
		agent_id = self._agent_of(command)
		d = command.detail
		call_id, decision = d.get("call_id"), d.get("decision")
		note = d.get("note") or ""
		if not isinstance(call_id, str) or not call_id:
			raise _Refused("give the call_id of the escalation's tool call")
		if decision not in DECISIONS:
			raise _Refused(f"decision is one of {sorted(DECISIONS)}, not {decision!r}")
		_check_text(note, "a note")
		asked = d.get("escalation")
		bound = self._limit("max_model_calls")
		out: dict[str, Any] = {}

		def change(old: dict | None) -> dict | None:
			if old is None:
				raise _Refused(f"no agent {agent_id!r} in the campaign")
			record = _record(agent_id, old)
			kept = record.decisions.get(call_id)
			if isinstance(kept, Mapping) and kept.get("command") == command.key:
				# This command, applied before its holder was killed.
				reopened = old.get("command") == command.key
				out.update(escalation=kept.get("escalation"), reopened=reopened)
				return None
			if record.status != "interrupted":
				raise _Refused(
					f"agent {agent_id} is {record.status}: no escalation of it waits "
					"for an answer"
				)
			asking = {_asked_by(s): (e, s) for e, s in record.escalations()}
			if call_id not in asking:
				raise _Refused(
					f"agent {agent_id} has no escalation for call {call_id!r}"
				)
			esc = asking[call_id][0]
			if asked is not None and asked != esc:
				raise _Refused(f"escalation {asked!r} is not the one waiting: {esc}")
			if call_id in record.decisions:
				raise _Refused(f"escalation {esc} is decided already")
			decisions = {
				**record.decisions,
				call_id: {
					"decision": decision,
					"note": note,
					"actor": command.actor,
					"at": command.at,
					"escalation": esc,
					"command": command.key,
				},
			}
			out.update(escalation=esc, reopened=False)
			new = {**old, "decisions": decisions}
			waiting = [asking[k][0] for k in asking if k not in decisions]
			if waiting:
				out["waiting_for"] = waiting
				return new
			if bound is not None and record.model_calls >= bound:
				out["reason"] = (
					f"it has made {record.model_calls} model calls, its bound "
					f"(max_model_calls={bound}): it cannot go on"
				)
				return new
			out["reopened"] = True
			return _reopening(command.key, _decided(asking, decisions))(new)

		await self.campaign._update(agent_id, change, "decided")
		detail = {
			"escalation": out.get("escalation"),
			"decision": decision,
			"note": _short(note),
			"reopened": bool(out.get("reopened")),
		}
		for name in ("waiting_for", "reason"):
			if name in out:
				detail[name] = out[name]
		then = self._then_submit(agent_id) if out.get("reopened") else None
		return "decision", detail, then

	async def _limits(self, command: Command) -> Effect:
		values = dict(command.detail)
		if not values:
			raise _Refused("give at least one limit's new value")
		for name, value in values.items():
			ceiling = self.ceilings.get(name)
			if ceiling is None:
				raise _Refused(
					f"{name} has no ceiling: the campaign's author sets which limits "
					"may change"
				)
			if isinstance(value, bool) or not isinstance(value, int):
				raise _Refused(f"{name} is a whole number, not {value!r}")
			if not 1 <= value <= ceiling:
				raise _Refused(
					f"{name} must be between 1 and {ceiling}, the ceiling the "
					"campaign's author set"
				)
		was = await self.campaign.set_limits(values)
		before = {n: was.get(n, self.ceilings[n]) for n in values}
		then = None
		if self.host is not None and "max_live_agents" in values:

			def then() -> None:
				self.host.max_live_agents = values["max_live_agents"]
				self._submit_held()

		return "limits_changed", {"values": values, "was": before}, then

	async def _cancel(self, command: Command) -> Effect:
		agent_id = self._agent_of(command)
		if agent_id in self._held:
			self._held.remove(agent_id)
		if self.host is not None and self.host.cancel(agent_id):
			self._cancels[agent_id] = command.key  # for its end, which it records
			return "cancel", {"how": "live"}, None
		how = "recorded"

		def change(old: dict | None) -> dict | None:
			nonlocal how
			if old is None:
				raise _Refused(f"no agent {agent_id!r} in the campaign")
			status = old.get("status")
			if status == "cancelled":
				how = "already"
				return None
			if status in ENDED:
				raise _Refused(f"agent {agent_id} has ended already: {status}")
			return {
				**old,
				"status": "cancelled",
				"waits": [],
				"error": None,
				"command": command.key,
			}

		await self.campaign._update(agent_id, change, "ended")
		return "cancel", {"how": how}, None

	async def _wake(self, command: Command) -> Effect:
		c = self.campaign
		if command.agent is not None:
			record = await c.record(command.agent)
			if record is None:
				raise _Refused(f"no agent {command.agent!r} in the campaign")
			records = [record]
		else:
			records = await c.agents()
		reopened = []
		for r in records:
			if r.status != "interrupted":
				continue
			try:
				goes_on = self._goes_on(r)
			except _Refused:
				if command.agent is not None:
					raise
				continue  # at its bound: the others go on
			if goes_on is None:
				continue  # it waits for an answer
			change = _reopening(command.key, goes_on[0], r.updated)
			if await c._update(r.id, change, "reopened") is not None:
				reopened.append(r.id)
		host = self.host
		woken = [
			r.id
			for r in records
			if (not r.ended or r.id in reopened)
			and (host is None or not host.holds(r.id))
		]
		if host is None:  # nothing runs them here: the next host does
			detail: dict[str, Any] = {"woken": [], "waiting": woken}
		else:
			detail = {"woken": woken}
		if reopened:
			detail["reopened"] = reopened
		then = None if host is None else (lambda: self._submit(woken))
		return "wake", detail, then

	# --- agents through the host ------------------------------------------

	def _then_submit(self, agent_id: str) -> Callable[[], None] | None:
		return None if self.host is None else lambda: self._submit([agent_id])

	def _submit(self, ids: list[str]) -> None:
		"""Give the host these agents, each with its recorded input. Those it
		holds still, as one that ends now, wait for their end, and those its
		queue has no room for, for room."""
		for agent_id in ids:
			if agent_id not in self._held:
				self._held.append(agent_id)
		self._submit_held()

	def _submit_held(self) -> None:
		host = self.host
		if host is None or not host.running or self._closed:
			return
		for agent_id in list(self._held):
			if host.holds(agent_id):
				continue
			try:
				future = host.submit(Agent(agent_id, None))
			except QueueFull as exc:
				if agent_id not in self._full:
					self._full.add(agent_id)
					self.campaign.note("agent_held", agent=agent_id, reason=str(exc))
				return
			except (RuntimeError, ValueError) as exc:  # a host that stops
				log.debug("agent %s not given to the host: %s", agent_id, exc)
				return
			self._held.remove(agent_id)
			self._full.discard(agent_id)
			future.add_done_callback(self._ended)

	def _ended(self, future: asyncio.Future) -> None:
		if not future.cancelled():
			future.exception()  # the host's failure: its stop reports it
		self._submit_held()  # its id, and its slot, are free

	def _check_host(self) -> None:
		if self.host is None:
			raise RuntimeError("this holder has no host")

	def _track(self, awaitable: Any) -> None:  # noqa: ANN401
		task = asyncio.ensure_future(awaitable)
		self._tasks.add(task)
		task.add_done_callback(self._tracked)

	def _tracked(self, task: asyncio.Future) -> None:
		self._tasks.discard(task)
		if not task.cancelled() and (exc := task.exception()) is not None:
			log.warning(
				"campaign %s: %s: %s", self.campaign.name, type(exc).__name__, exc
			)

	# --- what the campaign and the runner tell it -------------------------

	def _stale(self) -> None:
		"""A newer epoch holds the campaign: stop, leaving the agents."""
		if self._open and not self._closed:
			log.warning(
				"campaign %s: another process holds it now: the holder stops, and "
				"its agents leave",
				self.campaign.name,
			)
			self._closed = True  # nothing more is applied or submitted
			self._stopping = asyncio.ensure_future(self._stop_stale())

	async def _stop_stale(self) -> None:
		with contextlib.suppress(Exception):
			await self.stop(leave=True)

	def _started(self, agent_id: str, resumed: bool) -> None:
		self._asked.discard(agent_id)
		# Read by a run whose end was not written: this run reads them again.
		left = self._reading.pop(agent_id, None)
		if left:
			self._pending[agent_id] = left + self._pending.get(agent_id, [])
		kind = "agent_resumed" if resumed else "agent_started"
		self.campaign.note(kind, agent=agent_id)

	def _recorded(self, agent_id: str, why: str, data: dict) -> None:
		"""An agent's record has been written. What its run read is in its
		saved state or its end's history, or goes back to its inbox, and so
		do the messages its end's history holds from an earlier run, given
		again; an end is logged; an agent that finished before it read its
		messages goes on with them."""
		try:
			if why not in ("suspended", "ended", "left"):
				return  # the holder's own writes, to an agent that does not run
			status = data.get("status")
			durable = why == "suspended" or status in ("done", "interrupted")
			read = self._reading.pop(agent_id, [])
			c = self.campaign
			if read and durable:
				for key, _ in read:
					self._track(c._call("delete", c.message_key(agent_id, key)))
			elif read:
				self._pending[agent_id] = read + self._pending.get(agent_id, [])
			if why != "ended":
				return
			if durable:
				self._drop_held(agent_id, _taken(_record(agent_id, data)))
			self._note_end(agent_id, data)
			if (
				status == "done"
				and self._pending.get(agent_id)
				and agent_id in self._asked
				and not self._closed
			):
				self._track(self._go_on_unread(agent_id, data))
		except Exception:  # never the record's write's error
			log.exception(
				"campaign %s: agent %s's record", self.campaign.name, agent_id
			)

	async def _go_on_unread(self, agent_id: str, data: dict) -> None:
		"""Reopen an agent that finished before it read its messages: it goes
		on from its history with them."""
		record = _record(agent_id, data)
		try:
			history, _ = self._goes_on(record)
		except _Refused as exc:
			self.campaign.note(
				"messages_unread",
				agent=agent_id,
				count=len(self._pending.get(agent_id, ())),
				reason=str(exc),
			)
			return
		change = _reopening(None, history, record.updated)
		if await self.campaign._update(agent_id, change, "reopened") is None:
			return
		self.campaign.note(
			"agent_reopened",
			agent=agent_id,
			unread=len(self._pending.get(agent_id, ())),
		)
		self._submit([agent_id])

	def _note_end(self, agent_id: str, data: dict) -> None:
		c = self.campaign
		record = _record(agent_id, data)
		detail: dict[str, Any] = {
			"outcome": record.status,
			"model_calls": record.model_calls,
			"suspensions": record.suspensions,
		}
		if record.error or record.callback_error:
			detail["error"] = record.error or record.callback_error
		by = self._cancels.pop(agent_id, None)
		by = data.get("command") or by
		if record.status == "cancelled" and by:
			detail["cancelled_by"] = by
		c.note("agent_ended", agent=agent_id, **detail)
		escalations = record.escalations()
		for esc, stop in escalations:
			call = getattr(stop, "tool_call", None) or {}
			c.note(
				"escalation",
				agent=agent_id,
				escalation=esc,
				call_id=_asked_by(stop),
				tool=(call.get("function") or {}).get("name", ""),
				request=_bounded(getattr(stop, "value", None)),
			)
		for stop in _unanswerable(record):
			c.note(
				"escalation",
				agent=agent_id,
				escalation=None,
				request=_bounded(getattr(stop, "value", stop)),
			)

	def _inbox(self, agent_id: str) -> list[Any]:
		"""The runner's inbox, asked before each model call: the agent's
		messages not read yet, once, each keyed by its command: a run that
		resumes from a state that holds one leaves it out."""
		from flowgentic.loop import InboxMessage  # its runner's: imported by now

		self._asked.add(agent_id)
		pending = self._pending.pop(agent_id, None)
		if not pending:
			return []
		self._reading.setdefault(agent_id, []).extend(pending)
		self.campaign.note(
			"message_read",
			agent=agent_id,
			count=len(pending),
			commands=[key for key, _ in pending],
		)
		return [InboxMessage(key, message["text"]) for key, message in pending]

	# --- helpers ----------------------------------------------------------

	def _limit(self, name: str) -> Any:  # noqa: ANN401
		"""The limit in force: the campaign's setting within this holder's
		ceiling, or the ceiling."""
		ceiling = self.ceilings.get(name)
		setting = self.campaign.settings.get(name)
		if setting is None:
			return ceiling
		return setting if ceiling is None else min(setting, ceiling)

	def _goes_on(self, record: AgentRecord) -> tuple[Any, str] | None:
		"""What an agent that ended goes on from, and how, said: its history,
		if it finished; if interrupted, once all its escalations are decided,
		its history with its decisions, or, for a graph's, the thread its
		runner kept (``_Resume``), or its input if its record kept no
		interrupt; else its input, which is its last decision's history once
		it has one. A history carries the keys of the messages it holds.
		``None`` for an interrupted agent that waits: for an answer, or for
		its runner, whose interrupts no command answers. ``_Refused`` at its
		bound, or with nothing to go on from."""
		asking: dict[str, tuple[str, Any]] = {}
		if record.status == "interrupted":
			asking = {_asked_by(s): (e, s) for e, s in record.escalations()}
			if _unanswerable(record):
				return None
			if any(k not in record.decisions for k in asking):
				return None
		bound = self._limit("max_model_calls")
		if bound is not None and record.model_calls >= bound:
			raise _Refused(
				f"agent {record.id} has made {record.model_calls} model calls, its "
				f"bound (max_model_calls={bound}): it cannot go on"
			)
		if asking:
			return _decided(asking, record.decisions), _GOES_ON["interrupted"]
		if record.status == "done":
			history = getattr(record.output, "messages", None)
			if not isinstance(history, list):
				raise _Refused(
					f"agent {record.id} finished with no history to go on from"
				)
			read = getattr(record.output, "read", ())
			return _carrying(history, read), _GOES_ON["done"]
		if record.input is None:
			raise _Refused(f"agent {record.id} has no input to start again from")
		if record.status == "interrupted":  # no interrupt kept to answer
			return record.input, "it starts again from its input"
		return record.input, _GOES_ON[record.status]

	@staticmethod
	def _agent_of(command: Command) -> str:
		if not isinstance(command.agent, str) or not command.agent:
			raise _Refused(f"a {command.kind} command names its agent")
		return command.agent


def _marker(c: Campaign) -> str:
	"""The key of the command being closed: its outcome, and where the log
	was before it."""
	return f"{c.prefix}applied"


@dataclass(frozen=True, slots=True)
class _Resume:
	"""What a graph's agent goes on from once its questions are decided: the
	thread its runner kept, each interrupt resumed with its decision."""

	answers: dict[str, Any]


def _reopening(
	command: str | None,
	goes_on: Any,  # noqa: ANN401  # what the agent's runner starts from
	updated: float | None = None,
) -> Callable[[dict | None], dict | None]:
	"""A change that reopens an agent that ended: ``queued`` again, to start
	again from ``goes_on`` (``restart``), or, given a ``_Resume``, to resume
	its kept thread with its answers (``answers``); its model calls,
	suspensions and decisions kept. Nothing if it has not ended, or, given
	``updated``, if its record changed since."""

	def change(old: dict | None) -> dict | None:
		if old is None or old.get("status") not in ENDED:
			return None
		if updated is not None and old.get("updated") != updated:
			return None
		new = {
			**old,
			"status": "queued",
			"waits": [],
			"output": None,
			"error": None,
			"callback_error": None,
			"interrupts": [],
			"reopened": int(old.get("reopened") or 0) + 1,
			"command": command,
		}
		if isinstance(goes_on, _Resume):
			new.update(answers=goes_on.answers, restart=False)
		else:
			new.update(input=goes_on, answers={}, restart=True)
		return new

	return change


def _waits(record: AgentRecord) -> str:
	"""When an interrupted agent that waits reads a message."""
	if _unanswerable(record):
		return "once its runner's interrupts are resumed: no command answers them"
	return "once its escalations are decided"


def _unanswerable(record: AgentRecord) -> list[Any]:
	"""An interrupted agent's interrupts that no command answers: neither an
	escalation nor a graph's wait on a task."""
	return [
		s for s in record.interrupts if _asked_by(s) is None and not _waits_on_task(s)
	]


def _decided(
	asking: Mapping[str, tuple[str, Any]], decisions: Mapping[str, Mapping[str, Any]]
) -> Any:  # noqa: ANN401  # a history, or a _Resume
	"""What an interrupted agent goes on from once its escalations, ``asking``
	by call id, are all decided: an agent loop's, its last reply's history,
	with each decision its call's result, and the keys of the messages it
	holds; a graph's, its kept thread, each question's ``interrupt()``
	returning ``{"decision", "note"}``."""
	stop = next(iter(asking.values()))[1]
	if not isinstance(getattr(stop, "tool_call", None), Mapping):
		return _Resume(
			{
				k: {"decision": d["decision"], "note": d.get("note") or ""}
				for k, d in decisions.items()
				if k in asking
			}
		)
	history = _answered(
		list(stop.messages),
		{k: _result(v) for k, v in decisions.items() if k in asking},
	)
	return _carrying(history, getattr(stop, "read", ()))


def _carrying(history: list[dict], read: Any) -> Any:  # noqa: ANN401
	"""An input that starts an agent loop from ``history``, with the keys of
	the inbox's messages it holds, if any (``InboxMessage``)."""
	read = (
		[k for k in read if isinstance(k, str)]
		if isinstance(read, (list, tuple))
		else []
	)
	return {"messages": history, "read": read} if read else history


def _taken(record: AgentRecord) -> set[str]:
	"""The keys of the messages an agent's record says its history holds:
	those of the input it goes on from, of its output, and of its
	interruptions."""
	held = [getattr(s, "read", None) for s in (*record.interrupts, record.output)]
	if isinstance(record.input, dict) and "messages" in record.input:
		held.append(record.input.get("read"))
	return {
		k
		for keys in held
		if isinstance(keys, (list, tuple))
		for k in keys
		if isinstance(k, str)
	}


def _result(decision: Mapping[str, Any]) -> str:
	text = DECISIONS[decision["decision"]]
	return f"{text} {decision.get('note') or ''}".strip()


def _answered(history: list[dict], results: dict[str, str]) -> list[dict]:
	"""``history`` with a tool result for each call in ``results``, after its
	last reply, in the order of that reply's calls."""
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


def _check_text(text: object, what: str) -> None:
	if not isinstance(text, str):
		raise _Refused(f"{what} is text, not {type(text).__name__}")
	if len(text) > _MAX_TEXT:
		raise _Refused(f"{what} is at most {_MAX_TEXT} characters, not {len(text)}")


def _short(text: str, limit: int = _SHORT) -> str:
	return text if len(text) <= limit else text[: limit - 1] + "…"


def _bounded(value: object) -> Any:  # noqa: ANN401  # JSON, or its text cut short
	try:
		text = json.dumps(value, default=str, ensure_ascii=False)
	except (TypeError, ValueError):
		return _short(repr(value), _REQUEST)
	return json.loads(text) if len(text) <= _REQUEST else _short(text, _REQUEST)
