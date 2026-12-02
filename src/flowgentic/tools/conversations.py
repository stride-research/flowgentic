"""Conversations: a called agent that goes on from one message to the next.

A message to another agent may name a conversation (``AgentCall.conversation``,
A2A's context id). The side that serves calls then runs the message as the
next turn of that conversation's agent: the run's input is a ``Turn``, and its
runner loads the agent's state for the conversation from its store, runs the
turn, and saves the state before the run ends. The reply names the
conversation (``AgentReply.conversation``), and a caller sends it with its next
message to go on. A message that names none starts a new conversation, whose
id the serving side makes.

- **State per conversation.** A runner keeps a conversation's state under a
  key of the agent and the conversation, in its own store, through
  Flowgentic's store interface: ``LoopRunner`` under
  ``conversation/<agent>/<conversation>``, ``GraphRunner`` as a thread of that
  name in its graph's checkpointer. A turn's run is a run of its own, as any
  called run: its id is the transport's, and it ends after the message. The
  state outlives it.
- **An answer resumes the step.** An agent that asks a question mid-tool-call
  (an inline tool that raises ``Interrupt``, or LangGraph's ``interrupt()``)
  ends its turn as interrupted: the reply is ``input_required``. The next
  message of the conversation is the answer: it goes back to the tool call
  that asked, as its result, and the turn goes on from there. It is not a new
  user message, which a model server would refuse while a tool call has no
  result.
- **One message at a time per conversation.** A ``Conversations`` registry,
  in the serving process, holds a lock for each conversation with a turn
  running. A second message while one runs is refused with ``busy``: nothing
  runs, and the caller may send it again once the first has its reply. The
  lock is in the process, not in the store: a transport that routes an agent's
  messages to one process, as a2a-hpc's does, needs no more.
- **Conversations expire.** A conversation that no message has used for
  ``idle_s`` seconds since its last turn ended is deleted, and so is every
  conversation at ``aclose()``, the campaign's end. A message that names a
  conversation the registry does not keep, expired or never started here, is
  ``lost``: the caller starts a new one by naming none.
- **A bound.** At most ``max_saved`` conversations are kept at once, those in
  their first turn included. A new conversation past the bound is refused with
  ``busy``, once the expired ones have been deleted: nothing runs, and the
  conversations kept go on. With a registry, every message is a turn of a
  conversation: a call that names none starts one. A store of fixed size,
  such as a Dragon dictionary, holds the conversations of each serving
  process: the processes' ``max_saved`` times the largest state, and on the
  agent loop up to twice that, as a turn that suspends keeps its own state
  until it ends. A runner's ``trim`` bounds a state's size. A state whose
  delete failed is no longer counted.

``InProcessAgents(host, conversations=Conversations(runner, ...))`` serves
conversations in one process; a transport across processes uses the same
registry: ``begin`` before it submits a message's run (with ``new``, under a
conversation id of its own), ``turn`` for the run's input, ``end`` once the
run has ended, or ``release`` if it never submitted it.
"""

from __future__ import annotations

import asyncio
import logging
import math
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from flowgentic import _agents

__all__ = [
	"ConversationRefused",
	"ConversationRunner",
	"Conversations",
	"Turn",
	"TurnOrder",
	"conversation_key",
]

log = logging.getLogger(__name__)


Last = Literal["new", "done", "asked", "stopped"]


@dataclass(frozen=True, slots=True)
class Turn:
	"""One message of a conversation, as the input of the run that serves it.

	``agent_id``: the agent the message is for, not the run's id.
	``conversation``: the conversation's id. ``message``: the message's text,
	which a runner gives an agent that asked a question as the answer.
	``input``: what the runner gives the agent for any other message, if not
	the text: a LangGraph state, such as ``{"messages": [HumanMessage(...)]}``;
	``None`` for the text as a user message.

	``last``: how the conversation's last turn ended, as the registry saw it
	(``Conversations.turn`` fills it in): ``"new"`` for none, ``"done"``,
	``"asked"`` (it asked a question), ``"stopped"`` (it failed or was
	cancelled, maybe mid-way), or ``None`` if unknown. A runner reads no state
	it knows is not there, nor one it does not need. ``answers``: whether the
	message answers the question the last turn asked, if it asked one. A
	transport that can tell an answer from a new request, as A2A tells a
	message on the task that asked from a new task in the same context, sets
	it ``False`` for a new request: the question's tool call is then closed
	with a result that says it was not answered, and the message comes as a
	new user message."""

	agent_id: str
	conversation: str
	message: str
	input: Any = None
	last: Last | None = None
	answers: bool = True


@runtime_checkable
class ConversationRunner(Protocol):
	"""A runner that keeps conversations: it runs a ``Turn`` input as the next
	turn of its conversation, and deletes a conversation's state on demand."""

	async def forget(self, agent_id: str, conversation: str) -> None:
		"""Delete the conversation's saved state; nothing if it has none. A
		run of the conversation may still be running, as one cancelled a
		moment ago: wait for it to end, and for a save it left on its way, so
		that the delete comes after them."""
		...


def conversation_key(prefix: str, agent_id: str, conversation: str) -> str:
	"""``prefix``, then the agent's id and the conversation's, with ``/`` between
	them. A ``/`` or ``%`` in either is written ``%2F`` or ``%25``, so two
	conversations never share a key."""
	return f"{prefix}{_part(agent_id)}/{_part(conversation)}"


def _part(value: str) -> str:
	return str(value).replace("%", "%25").replace("/", "%2F")


class TurnOrder:
	"""One turn of each conversation at a time, in a runner. A transport frees
	a conversation when its turn's run ends, but a run it cancels ends a
	little later than the cancel: the next turn of that conversation, as the
	next message, waits for it in ``enter``, so that two runs never touch the
	conversation's state at once."""

	def __init__(self) -> None:
		self._runs: dict[str, asyncio.Future] = {}

	async def enter(self, key: str, agent_id: str) -> None:
		"""Wait until the run of the conversation ``key``'s last turn has
		ended, then make the current run, the agent ``agent_id`` in its host,
		the conversation's, until it ends. Outside a host nothing waits."""
		while (last := self._runs.get(key)) is not None and not last.done():
			await asyncio.wait({last})  # never cancels the other run's
		end = asyncio.get_running_loop().create_future()
		self._runs[key] = end

		def ended() -> None:
			if not end.done():
				end.set_result(None)
			if self._runs.get(key) is end:
				del self._runs[key]

		if not _agents.at_agent_end(agent_id, ended):
			ended()

	async def ended(self, key: str) -> None:
		"""Wait until the run of the conversation ``key``'s last turn has ended:
		a runner deletes a conversation's state only then, so that a run
		cancelled a moment ago does not write it again after the delete."""
		while (last := self._runs.get(key)) is not None and not last.done():
			await asyncio.wait({last})


class ConversationRefused(Exception):  # noqa: N818  # as QueueFull
	"""``Conversations.begin`` refused a message: ``status`` is ``busy`` (a
	message of the conversation is running, or the registry is at its bound:
	nothing ran) or ``lost`` (the conversation is not kept here: it expired, it
	never started here, or the registry is closed)."""

	def __init__(self, status: Literal["busy", "lost"], text: str) -> None:
		super().__init__(text)
		self.status = status
		self.text = text


Key = tuple[str, str]


class Conversations:
	"""The conversations a serving process keeps; see the module's docstring.

	``runner``: the runner that runs the turns, the serving host's, which
	keeps their state and deletes it (``ConversationRunner``). ``idle_s``: the
	seconds after its last turn ended that a conversation no message uses is
	deleted; ``math.inf`` keeps it until ``aclose``. ``max_saved``: the most
	conversations kept at once, those in their first turn included.

	Use it on one event loop. Deletes run there, as the runner's ``forget``
	calls: an expired conversation is deleted when its time comes, and the
	expired ones at once when a new conversation finds the registry at its
	bound. A delete that fails is logged and counted (``delete_failures``):
	its state may stay in the store, past the bound. The registry is in the
	process's memory: a process that ends without ``aclose`` leaves its
	conversations' states in a store that outlives it."""

	def __init__(self, runner: Any, *, idle_s: float, max_saved: int) -> None:
		if not isinstance(runner, ConversationRunner):
			raise TypeError(
				f"{type(runner).__name__} keeps no conversations: give a runner "
				"with forget(agent_id, conversation), such as a LoopRunner"
			)
		if not idle_s > 0:  # not for a NaN either; math.inf is allowed
			raise ValueError("idle_s must be more than 0 seconds")
		if isinstance(max_saved, bool) or not isinstance(max_saved, int):
			raise TypeError(f"max_saved is a whole number, not {max_saved!r}")
		if max_saved < 1:
			raise ValueError("max_saved must be at least 1")
		self.runner = runner
		self.idle_s = idle_s
		self.max_saved = max_saved
		# Those with a state saved, by when their last turn ended (the loop's
		# clock), oldest first. One with a message running keeps its place
		# until the message's run ends, so a message that never ran leaves it
		# as it was.
		self._saved: OrderedDict[Key, float] = OrderedDict()
		self._running: set[Key] = set()  # a message running: the locks
		self._fresh: set[Key] = set()  # running their first turn, nothing saved
		self._deleting: set[Key] = set()
		self._last: dict[Key, Last] = {}  # how each saved one's last turn ended
		self._loop: asyncio.AbstractEventLoop | None = None
		self._timer: asyncio.TimerHandle | None = None
		self._tasks: set[asyncio.Task] = set()
		self._closed = False
		self.started = 0
		self.turns = 0
		self.expired = 0
		self.busy = 0
		self.full = 0
		self.lost = 0
		self.deleted = 0
		self.delete_failures = 0

	def __len__(self) -> int:
		"""The conversations kept now: saved, in their first turn, and being
		deleted."""
		return len(self._saved) + len(self._fresh) + len(self._deleting)

	def __contains__(self, key: object) -> bool:
		"""Whether ``(agent_id, conversation)`` is kept here."""
		return key in self._saved or key in self._fresh or key in self._deleting

	@property
	def closed(self) -> bool:
		return self._closed

	async def begin(
		self, agent_id: str, conversation: str | None, *, new: bool = False
	) -> str:
		"""Take the conversation's lock for one message, and return its id.
		``conversation`` ``None`` starts a new conversation, whose id the
		registry makes; with ``new``, a transport starts one under an id of its
		own, as A2A's context id, which its server made. Raises
		``ConversationRefused``: ``busy`` if a message of the conversation is
		running, or, for a new one, if the registry is at its bound once the
		expired ones are deleted, or if one of that id is kept here already;
		``lost`` if the conversation is not kept here, or has just expired, or
		if the registry is closed.

		Call ``end`` once the message's run has ended, or ``release`` if it
		never ran; ``turn`` makes the run's input."""
		self._loop = asyncio.get_running_loop()
		if self._closed:
			self.lost += 1
			raise ConversationRefused("lost", "this side keeps no more conversations")
		if conversation is None or new:
			return await self._new(agent_id, conversation)
		key = (agent_id, conversation)
		if key in self._deleting:
			self.lost += 1
			raise ConversationRefused(
				"lost",
				f"conversation {conversation!r} is being deleted: it expired, its "
				"first message failed, or this side is closing",
			)
		if key in self._running:
			self.busy += 1
			raise ConversationRefused(
				"busy",
				f"conversation {conversation!r} has a message running: send this "
				"one once it has its reply",
			)
		used = self._saved.get(key)
		if used is None:
			self.lost += 1
			raise ConversationRefused(
				"lost",
				f"conversation {conversation!r} is not kept here: it expired or "
				"never started here; leave the conversation out to start a new one",
			)
		if self._loop.time() - used >= self.idle_s:
			# Expired, though not deleted yet: as if it had been. The delete
			# goes on if this caller is cancelled meanwhile.
			del self._saved[key]
			await asyncio.shield(self._spawn(self._doomed(key, expired=True)))
			self.lost += 1
			raise ConversationRefused(
				"lost",
				f"conversation {conversation!r} expired after {self.idle_s:g} s "
				"with no message; leave the conversation out to start a new one",
			)
		self._running.add(key)
		self.turns += 1
		return conversation

	async def _new(self, agent_id: str, conversation: str | None) -> str:
		if conversation is not None and (agent_id, conversation) in self:
			self.busy += 1
			raise ConversationRefused(
				"busy",
				f"conversation {conversation!r} is kept here already: go on with "
				"it, or start another",
			)
		if len(self) >= self.max_saved:
			await self.expire()
			# A message that came meanwhile may have taken the room.
			if self._closed:
				self.lost += 1
				raise ConversationRefused(
					"lost", "this side keeps no more conversations"
				)
			if len(self) >= self.max_saved:
				self.full += 1
				raise ConversationRefused(
					"busy",
					f"{len(self)} conversations are kept here, its bound "
					f"(max_saved={self.max_saved}): try again later",
				)
		if conversation is None:
			conversation = uuid.uuid4().hex
		elif (agent_id, conversation) in self:  # started meanwhile
			self.busy += 1
			raise ConversationRefused(
				"busy", f"conversation {conversation!r} is kept here already"
			)
		key = (agent_id, conversation)
		self._fresh.add(key)
		self._running.add(key)
		self.started += 1
		self.turns += 1
		return conversation

	def turn(
		self,
		agent_id: str,
		conversation: str,
		message: str,
		input: Any = None,  # noqa: A002
		*,
		answers: bool = True,
	) -> Turn:
		"""The input of the run of a message ``begin`` took: a ``Turn`` that
		says how the conversation's last turn ended."""
		key = (agent_id, conversation)
		last = "new" if key in self._fresh else self._last.get(key)
		return Turn(agent_id, conversation, message, input, last, answers)

	def end(
		self, agent_id: str, conversation: str, *, kept: bool, asked: bool = False
	) -> None:
		"""The message's run has ended: free the conversation's lock. ``kept``:
		whether the run's turn ended with its state saved, done or
		interrupted; ``asked``: whether it ended asking a question
		(interrupted). A first turn that was not kept leaves no conversation:
		its state is deleted, in case a put the run left on its way lands.
		From any code on the registry's loop, as a run's done callback."""
		key = (agent_id, conversation)
		if key not in self._running or key in self._deleting:
			return
		self._running.discard(key)
		fresh = key in self._fresh
		self._fresh.discard(key)
		if self._closed or not (kept or not fresh):
			self._saved.pop(key, None)
			self._spawn(self._doomed(key))
			return
		self._saved.pop(key, None)
		self._saved[key] = self._now()  # the newest last
		self._last[key] = "asked" if kept and asked else "done" if kept else "stopped"
		self._schedule()

	def release(self, agent_id: str, conversation: str) -> None:
		"""Free the conversation's lock when its message never ran: the
		conversation is as it was before ``begin``, last used when it was then,
		and a new one is not kept. Once the registry is closed, a conversation
		kept is deleted, as ``end`` deletes it."""
		key = (agent_id, conversation)
		if key not in self._running or key in self._deleting:
			return
		self._running.discard(key)
		self.turns -= 1
		if key in self._fresh:
			self._fresh.discard(key)
			self.started -= 1
			return
		if self._closed:
			self._saved.pop(key, None)
			self._spawn(self._doomed(key))
			return
		self._schedule()  # its place, and time, are as they were

	async def expire(self) -> int:
		"""Delete the conversations idle for ``idle_s`` seconds or more, now;
		how many. One with a message running is not idle."""
		if not self._saved or math.isinf(self.idle_s):
			return 0
		now = self._now()
		keys: list[Key] = []
		for key, used in self._saved.items():
			if now - used < self.idle_s:
				break
			if key not in self._running:
				keys.append(key)
		out = []
		for key in keys:
			del self._saved[key]
			out.append(self._doomed(key, expired=True))
		if out:
			# The deletes go on if this caller is cancelled meanwhile.
			await asyncio.shield(self._spawn(asyncio.gather(*out)))
		return len(out)

	async def aclose(self) -> int:
		"""The campaign's end: delete every conversation kept here, and take no
		more messages (``lost``); how many were deleted now. A conversation
		with a turn running is deleted once its run ends, in the background:
		stop the serving host first. Waits for the deletes already under way."""
		self._closed = True
		if self._timer is not None:
			self._timer.cancel()
			self._timer = None
		keys = [key for key in self._saved if key not in self._running]
		for key in keys:
			del self._saved[key]
		if keys:
			# The deletes go on if this caller is cancelled meanwhile.
			out = asyncio.gather(*(self._doomed(k) for k in keys))
			await asyncio.shield(self._spawn(out))
		while self._tasks:
			await asyncio.wait(set(self._tasks))
		return len(keys)

	def stats(self) -> dict:
		"""Conversations kept now, idle and running; started; messages taken;
		refused because a message of the conversation was running (``busy``)
		or the registry was at its bound (``full``); lost; expired; deleted;
		and deletes that failed."""
		return {
			"kept": len(self),
			"idle": len(self._saved) - (len(self._running) - len(self._fresh)),
			"running": len(self._running),
			"started": self.started,
			"turns": self.turns,
			"busy": self.busy,
			"full": self.full,
			"lost": self.lost,
			"expired": self.expired,
			"deleted": self.deleted,
			"delete_failures": self.delete_failures,
		}

	# --- deletes ------------------------------------------------------------------

	def _doomed(self, key: Key, *, expired: bool = False) -> Any:
		"""Mark a conversation, no longer saved nor running, as being deleted,
		now, and return the coroutine that deletes it. Until the delete ends it
		counts against the bound, and a message for it is ``lost``."""
		self._deleting.add(key)
		self._last.pop(key, None)
		return self._delete(key, expired)

	async def _delete(self, key: Key, expired: bool) -> None:
		"""Delete a conversation's state through the runner, and stop keeping
		it."""
		try:
			await self.runner.forget(*key)
		except asyncio.CancelledError:
			self.delete_failures += 1  # its state may stay in the store
			raise
		except Exception as exc:
			self.delete_failures += 1
			log.log(
				logging.WARNING if self.delete_failures == 1 else logging.DEBUG,
				"could not delete conversation %s of agent %s (%s: %s); its state "
				"stays in the store",
				key[1],
				key[0],
				type(exc).__name__,
				exc,
			)
		else:
			self.deleted += 1
			if expired:
				self.expired += 1
		finally:
			self._deleting.discard(key)

	def _spawn(self, coro: Any) -> asyncio.Future:
		task = asyncio.ensure_future(coro)
		self._tasks.add(task)
		task.add_done_callback(self._tasks.discard)
		return task

	def _now(self) -> float:
		loop = self._loop or asyncio.get_running_loop()
		return loop.time()

	def _schedule(self) -> None:
		"""Make sure a sweep comes when the oldest idle conversation expires.
		Those with a message running before it are passed over: each is moved
		to the end when its run ends."""
		if self._timer is not None or not self._saved or math.isinf(self.idle_s):
			return
		oldest = next(
			(used for key, used in self._saved.items() if key not in self._running),
			None,
		)
		if oldest is None:
			return
		loop = self._loop or asyncio.get_running_loop()
		self._timer = loop.call_at(oldest + self.idle_s, self._sweep)

	def _sweep(self) -> None:
		self._timer = None
		if not self._closed:
			self._spawn(self._swept())

	async def _swept(self) -> None:
		await self.expire()
		self._schedule()
