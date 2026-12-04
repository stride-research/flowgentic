"""Calls to other agents over A2A: ``A2AAgents``, the transport of Flowgentic's
agent tools over a2a-hpc's ``AgentClient``.

``ToolRuntime(agents=A2AAgents(client))`` sends each call of an agent tool
(``flowgentic.tools.agent_tool``) as one A2A message, through the process's
one ``AgentClient``, which the application starts and closes:

- **The key is the message's id.** A call sent again with the same key, as
  after a crash between the send and the save of its task id, gets the task
  the endpoint has for it, whatever its state, while the endpoint keeps it
  (a2a-hpc's repeats): it never runs twice. A retry is a new call, with a new
  key: so a call given up, or refused as busy, is never sent again under its
  key.
- **The conversation is the context id**, sent as the call names it, and a
  reply names the context id of its task: a caller goes on with it by naming
  it in its next call.
- **What a call carries.** Its caller's run id, hop count and trace context
  go in a2a-hpc's ``CallMeta``; its deadline, as the seconds it has left. A
  call with no deadline gets the client's ``timeout_s``: a2a-hpc gives every
  call one, and the callee stops at it.
- **``send`` returns once the endpoint has the task**, with its id, which a
  suspended caller saves with its state. The call goes on in the background,
  waiting for its reply by a2a-hpc's push, and ``fetch`` waits for it there.
  A resubmission to an endpoint that restarted gives the call a new task id:
  the latest is kept, and the reply names it.
- **A dropped wait never cancels the callee.** Each call is sent with
  ``cancel_on_give_up=False``, so a caller that suspends, a host that stops
  or an event loop that ends leaves the callee's task running, for a caller
  that resumes to fetch. The runtime cancels the task when it gives the call
  up, with ``cancel``. A ``send`` cancelled before the endpoint had the task,
  as at the call's deadline, cancels the task once its id comes.
- **``fetch`` in another process**, as after the caller resumed elsewhere,
  asks the endpoint its task id names (``GetTask``): a task it no longer keeps
  is ``lost``, and is never sent again; an ended one gives its reply; one
  still running is sent again under its key, which attaches this process to
  it, to wait for its push.

How a reply reads: a completed task, ``completed``, with its artifacts' text;
input-required or auth-required, ``input_required``, with what it asks;
failed, ``failed``, or ``timeout`` when the callee gave up at the caller's
deadline (``DEADLINE_PASSED``); canceled, ``canceled``; rejected, ``busy`` when
the callee said ``BUSY``, as ``FlowgenticAgents`` does when its host is full,
else ``rejected``. An endpoint that refused the work until the deadline (load
shedding) is ``busy``; one it could not reach, ``lost``; an agent the table
cannot place, or that the endpoint does not serve, ``rejected``.
"""

from __future__ import annotations

import asyncio
import logging
from collections import OrderedDict
from functools import partial
from typing import Any

from flowgentic._agents import ToolSetupError
from flowgentic.a2a import _wire
from flowgentic.a2a.adapter import BUSY, DEADLINE_PASSED
from flowgentic.tools.agents import AgentCall, AgentReply

__all__ = ["A2AAgents"]

log = logging.getLogger(__name__)

# Task states, by name (``_wire.state``).
_ENDED = {"COMPLETED", "FAILED", "CANCELED", "REJECTED"}
_ASKING = {"INPUT_REQUIRED", "AUTH_REQUIRED"}


class _Out:
	"""A call this transport has out: the background call, its latest task id,
	and whether the endpoint has accepted it."""

	__slots__ = ("accepted", "cancelled", "job", "task_id", "undo")

	def __init__(self, accepted: asyncio.Future) -> None:
		self.accepted = accepted  # done once on_task first fires
		self.job: asyncio.Task | None = None
		self.task_id: str | None = None
		self.undo = False  # its send was cancelled: cancel its task
		self.cancelled: set[str] = set()  # task ids cancelled for undo


class A2AAgents:
	"""The transport of agent tools over a2a-hpc: see the module's docstring.

	``client``: a2a-hpc's ``AgentClient``, started; the application owns it.
	``request_s``: the most seconds one ``GetTask`` or ``CancelTask`` may take.
	``poll_s``: in ``fetch``, the longest wait between two ``GetTask`` of an
	endpoint that did not answer in time. ``retained``: how many ended calls
	this transport remembers by key, for a ``fetch`` or a ``send`` of one again
	in this process; older ones are asked of their endpoint."""

	def __init__(
		self,
		client: Any,
		*,
		request_s: float = 10.0,
		poll_s: float = 5.0,
		retained: int = 10_000,
	) -> None:
		if not request_s > 0:
			raise ValueError("request_s must be more than 0 seconds")
		if not poll_s > 0:
			raise ValueError("poll_s must be more than 0 seconds")
		if retained < 0:
			raise ValueError("retained must be at least 0")
		self._api = _wire.api()
		self.client = client
		self.request_s = request_s
		self.poll_s = poll_s
		self.retained = retained
		self._out: dict[str, _Out] = {}
		self._ended: OrderedDict[str, None] = OrderedDict()
		self._cancels: set[asyncio.Task] = set()
		self.sent = 0  # calls sent
		self.repeats = 0  # sends of a key this transport had out already
		self.attached = 0  # fetches that sent a running task's key again
		self.cancelled = 0  # tasks cancelled, for the runtime or for an undo

	# --- the protocol ---------------------------------------------------------

	async def send(self, call: AgentCall) -> AgentReply:
		out = self._out.get(call.key)
		if out is not None:
			self.repeats += 1
		else:
			out = self._start(call)
			self.sent += 1
		try:
			await asyncio.wait(
				{out.accepted, out.job}, return_when=asyncio.FIRST_COMPLETED
			)
		except asyncio.CancelledError:
			# Given up before the endpoint had the task: cancel the task when
			# its id comes, as the runtime has none to cancel.
			if not out.job.done():
				out.undo = True
				if out.task_id is not None:
					self._undo(out, out.task_id)
			raise
		if out.job.done():
			return out.job.result()  # ended before an endpoint had it, or at once
		return AgentReply("working", task_id=out.task_id)

	async def fetch(self, call: AgentCall, task_id: str) -> AgentReply:
		out = self._out.get(call.key)
		if out is None:
			return await self._fetch_elsewhere(call, task_id)
		# Cancelling fetch only stops the wait: the call goes on.
		await asyncio.wait({out.job})
		return out.job.result()

	async def cancel(self, call: AgentCall, task_id: str) -> None:
		try:
			await self.client.cancel(task_id, deadline_s=self.request_s)
		except LookupError:  # its id names no endpoint of the table
			return
		except Exception as exc:
			if _wire.sdk_error(exc, "TaskNotCancelableError", "TaskNotFoundError"):
				return  # it has ended, or is not kept
			raise
		self.cancelled += 1

	def stats(self) -> dict:
		"""Calls sent, sent again under a key out already, attached to from
		another process, and cancelled; calls out now."""
		return {
			"sent": self.sent,
			"repeats": self.repeats,
			"attached": self.attached,
			"cancelled": self.cancelled,
			"out": sum(1 for o in self._out.values() if not o.job.done()),
		}

	# --- one call ---------------------------------------------------------------

	def _start(self, call: AgentCall) -> _Out:
		"""Send the call in the background, and keep it under its key."""
		loop = asyncio.get_running_loop()
		out = _Out(loop.create_future())
		self._out[call.key] = out
		self._ended.pop(call.key, None)
		out.job = loop.create_task(self._call(call, out))
		out.job.add_done_callback(partial(self._done, call.key, out))
		return out

	async def _call(self, call: AgentCall, out: _Out) -> AgentReply:
		"""The call, to its reply: never raises for the call's own failure."""
		api = self._api
		meta = api.CallMeta(caller=call.caller or "", hops=call.hops, trace=call.trace)
		try:
			task = await self.client.call(
				call.agent_id,
				call.message,
				context_id=call.conversation,
				deadline_s=call.deadline_s,
				message_id=call.key,
				meta=meta,
				on_task=partial(self._on_task, out),
				cancel_on_give_up=False,
			)
		except api.EndpointBusy as exc:
			return AgentReply("busy", f"{exc}: nothing ran", out.task_id)
		except api.EndpointLost as exc:
			return AgentReply("lost", str(exc), out.task_id)
		except TimeoutError as exc:  # CallTimeout names the task
			task_id = getattr(exc, "task_id", None) or out.task_id
			return AgentReply("timeout", str(exc) or "timed out", task_id)
		except (LookupError, ValueError) as exc:  # nothing was sent
			return AgentReply("rejected", f"{type(exc).__name__}: {exc}"[:500])
		except RuntimeError as exc:  # the client was not started
			raise ToolSetupError(f"the a2a-hpc client: {exc}") from exc
		except Exception as exc:
			if not _wire.sdk_error(exc, "A2AError"):
				raise
			# The endpoint refused the message, as for an agent it does not
			# serve or a token it does not take: nothing ran.
			return AgentReply("rejected", f"{type(exc).__name__}: {exc}"[:500])
		return _reply(task)

	def _on_task(self, out: _Out, task_id: str) -> None:
		"""The endpoint has the call's task: called again with a new id when a
		resubmission reaches an endpoint that restarted."""
		out.task_id = task_id
		if not out.accepted.done():
			out.accepted.set_result(None)
		if out.undo:
			self._undo(out, task_id)

	def _undo(self, out: _Out, task_id: str) -> None:
		"""Cancel the task of a call whose send was cancelled, in the
		background."""
		if task_id in out.cancelled:
			return
		out.cancelled.add(task_id)
		job = asyncio.get_running_loop().create_task(self._cancel_quietly(task_id))
		self._cancels.add(job)
		job.add_done_callback(self._cancels.discard)

	async def _cancel_quietly(self, task_id: str) -> None:
		try:
			await self.client.cancel(task_id, deadline_s=self.request_s)
		except Exception:
			log.debug("could not cancel task %s", task_id, exc_info=True)
		else:
			self.cancelled += 1

	def _done(self, key: str, out: _Out, job: asyncio.Task) -> None:
		"""A call has ended: keep it a while, by key, then forget it."""
		if not out.accepted.done():
			out.accepted.cancel()
		if not job.cancelled():
			job.exception()  # read here too, for a send cancelled meanwhile
		if self._out.get(key) is not out:
			return
		self._ended[key] = None
		self._ended.move_to_end(key)
		while len(self._ended) > self.retained:
			old, _ = self._ended.popitem(last=False)
			gone = self._out.get(old)
			if gone is not None and gone.job.done():
				del self._out[old]

	# --- fetch in another process ------------------------------------------------

	async def _fetch_elsewhere(self, call: AgentCall, task_id: str) -> AgentReply:
		"""The reply of a task this process did not send: ask its endpoint,
		and attach to it if it still runs."""
		loop = asyncio.get_running_loop()
		end = None if call.deadline_s is None else loop.time() + call.deadline_s
		wait = 0.1
		while True:
			left = None if end is None else end - loop.time()
			if left is not None and left <= 0:
				return AgentReply(
					"timeout",
					"the call's deadline passed while its endpoint was slow",
					task_id,
				)
			try:
				task = await self.client.get_task(
					task_id,
					deadline_s=self.request_s
					if left is None
					else min(self.request_s, left),
				)
			except TimeoutError:
				# Slow, not gone: as in a burst of resumes. Ask again.
				pause = wait if left is None else min(wait, max(0.0, end - loop.time()))
				await asyncio.sleep(pause)
				wait = min(wait * 2, self.poll_s)
				continue
			except (self._api.EndpointLost, LookupError) as exc:
				return AgentReply("lost", str(exc), task_id)
			except Exception as exc:
				if not _wire.sdk_error(exc, "A2AError"):
					raise
				return AgentReply("lost", f"{type(exc).__name__}: {exc}"[:500], task_id)
			if _wire.state(task) in _ENDED | _ASKING:
				return _reply(task)
			break
		# Still running: send its key again, which the endpoint answers with
		# that task, and wait for it here.
		out = self._out.get(call.key)
		if out is None:
			self.attached += 1
			out = self._start(call)
		await asyncio.wait({out.job})
		return out.job.result()


def _reply(task: Any) -> AgentReply:
	"""What a task says, as a reply."""
	name = _wire.state(task)
	reply = partial(AgentReply, task_id=task.id, conversation=task.context_id or None)
	if name == "COMPLETED":
		parts = [p for a in task.artifacts for p in a.parts]
		others = _wire.others(parts)
		return reply("completed", "\n".join(_wire.texts(parts)), data=others or None)
	said = _wire.status_text(task)
	if name in _ASKING:
		return reply("input_required", said)
	if name == "FAILED":
		return reply("timeout" if said == DEADLINE_PASSED else "failed", said)
	if name == "CANCELED":
		return reply("canceled", said)
	if name == "REJECTED":
		return reply("busy" if said.startswith(BUSY) else "rejected", said)
	if name in ("SUBMITTED", "WORKING"):
		return reply("working", said)
	return reply("failed", f"the task is in state {name}: {said}")
