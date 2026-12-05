"""The tool bridge: a ``ToolRuntime``'s tools, served over MCP to agents that
run in an engine (experimental). See ``ToolBridge``.

Importing this module imports neither the MCP SDK nor its web stack: making a
bridge does, and says how to install them if they are missing.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import functools
import hmac
import inspect
import json
import logging
import os
import secrets
import socket
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import quote, unquote

from pydantic import ValidationError

from flowgentic import _agents, _rhapsody, _telemetry
from flowgentic._agents import AgentState, ToolSetupError
from flowgentic.fleet._transport import _sendable
from flowgentic.loop import (
	ERROR,
	NOT_A_TOOL,
	Interrupt,
	_failed,
	_Inline,
	_inline,
	_signature_schema,
	_tool_schema,
	_validate,
)
from flowgentic.tools import (
	AgentTool,
	McpTool,
	TaskTool,
	ToolRuntime,
	_canonical,
	_key_part,
)

if TYPE_CHECKING:
	from flowgentic.campaign import Campaign, TaskOutcome
	from flowgentic.remote import RemoteRunner

log = logging.getLogger("flowgentic.remote")

# Where the agent's id, read from the request's path, goes in its ASGI scope.
_AGENT = "flowgentic.agent_id"
# Hosts that listen on every address: their URLs name the machine instead.
_WILDCARDS = frozenset({"", "0.0.0.0", "::", "[::]"})
# The SDK's modules that a missing install names.
_STACK = ("mcp", "mcp_types", "uvicorn", "starlette", "anyio")


# --- what the runner keeps of a turn's calls ----------------------------------------


@dataclass(frozen=True, slots=True)
class _Made:
	"""A task tool's call of a turn in this process: its call id, its tool and
	its arguments as JSON (``None``: they have none, and match nothing)."""

	call_id: str
	tool: str
	args: str | None


@dataclass(slots=True, eq=False)
class _TurnCalls:
	"""The tool calls of one turn of an agent, in this process, across the
	turn's sends: the runner keeps them until its run of the agent ends.

	``count`` numbers the turn's calls. ``made``: its task tools' calls.
	``send``: the uid of the send that ``free`` serves: the task calls of the
	earlier sends that no call of this send has taken. ``kept``: the tasks of
	the turn that the campaign keeps from earlier processes, that no call in
	this process has taken, read once (``listing``)."""

	key: str
	count: int = 0
	made: list[_Made] = field(default_factory=list)
	send: str | None = None
	free: list[_Made] = field(default_factory=list)
	kept: list[tuple[TaskOutcome, str | None]] | None = None
	listing: asyncio.Future | None = None


@dataclass(frozen=True, slots=True)
class _InFlight:
	"""An agent's send in flight: its turn's key, its uid, the agent's
	context, and its turn's calls."""

	key: str
	uid: str
	context: contextvars.Context
	calls: _TurnCalls


# --- the bridge ---------------------------------------------------------------------


class ToolBridge:
	"""Serves a ``ToolRuntime``'s tools over MCP to agents that run in an engine
	behind RHAPSODY's agent contract, such as Dragon's agents
	(``dragon.ai.agent.batch``), whose turns a ``RemoteRunner`` sends
	(experimental).

	Such an engine runs an agent's tool calls inside its turn, and reaches
	tools over MCP. An MCP call does not name its agent, so each agent has a
	URL of its own, ``http://<advertise>:<port>/agents/<agent id>/mcp``, with
	the id URL-quoted (``url``), and its spec names it
	(``server(agent_id)``: RHAPSODY's ``MCPServer``, with the bridge's
	token). The bridge serves MCP over streamable HTTP, statelessly, until it
	stops: ``async with bridge:``, or ``await bridge.start()`` and ``await
	bridge.stop()`` in one task.

	``tools``, as ``LoopRunner`` takes them: ``task_tool`` and ``mcp_tool``
	declarations, which need ``runtime``, and inline tools. Agent tools are
	refused: a turn in an engine cannot wait on another agent's.

	- **As the agent.** Each call runs as the agent of its URL, in the context
		of the runner's send in flight: ``current_agent()`` is that agent, the
		task it asks for is registered for it, and its spans are children of
		the turn's. A call for an agent with no turn in flight is refused.
	- **Task tools** run as tasks of the runtime's session or engine, keyed,
		admitted, placed and recorded as for any agent, and their outcomes kept
		in the runtime's campaign. A call returns when its task ends: an engine
		cannot suspend a turn, so a tool that suspends its agent under
		``LoopRunner`` holds the call here.
	- **MCP tools** go through the runtime's tool service; **inline tools** run
		in this process, an ``async`` one on the event loop, any other on the
		bridge's threads, in a copy of the agent's context.
	- **Keys.** A call's key is ``<turn key>/<n>``, by the agent: n numbers the
		turn's calls in this process, as ``<epoch>.<count>`` with a campaign, so
		that no two processes share one. A turn sent again, after its agent's
		session ended, makes its calls again: a task call with the tool and the
		arguments of an earlier send's call takes that call's task, running or
		ended, rather than run another. In a campaign's later process, it takes
		the outcome of a task the same turn ran in an earlier one
		(``ToolRuntime.recall_turn``), as ``LoopRunner``'s model calls made
		again do. Each earlier call goes to one call of a send at most.
	- **Errors go to the model**: a tool that raises, arguments its schema
		refuses, a tool that does not exist, a failed task or MCP call: each
		returns an MCP result with ``isError``, as ``LoopRunner``'s errors
		become tool results. A runtime set up wrong cannot fail an agent whose
		turn runs in an engine: its call returns an error too, logged, and
		counted in ``stats()``'s ``setup_errors``.
	- **Security.** Every request needs the bridge's bearer token, made fresh
		for each bridge (``token``); others get HTTP 401. Listen (``host``) on
		an address the engine's workers reach, and name it in the URLs
		(``advertise``): by default the host, or the machine's name for a host
		that listens on every address.

	``port`` 0 takes a free port, known once the bridge serves. ``name`` is
	the MCP server's name. ``stop_timeout``: the seconds ``stop`` gives the
	calls in flight, and then the server's connections, to end.
	"""

	def __init__(
		self,
		runtime: ToolRuntime | None,
		tools: Iterable[object] = (),
		*,
		runner: RemoteRunner,
		host: str = "127.0.0.1",
		port: int = 0,
		advertise: str | None = None,
		name: str = "flowgentic-tools",
		stop_timeout: float = 5.0,
	) -> None:
		if not callable(getattr(runner, "_send_in_flight", None)):
			raise TypeError(
				"runner is the flowgentic.remote.RemoteRunner whose agents call the "
				f"bridge, not {type(runner).__name__}"
			)
		if not isinstance(port, int) or not 0 <= port <= 65535:
			raise ValueError(f"port is 0 (any free port) to 65535, not {port!r}")
		if stop_timeout < 0:
			raise ValueError("stop_timeout must be 0 or more")
		_server_stack()  # the MCP SDK and its web stack, or how to install them
		self.runtime = runtime
		self.runner = runner
		self.host = host
		self.advertise = advertise or (
			socket.gethostname() if host in _WILDCARDS else host
		)
		self.name = name
		self.stop_timeout = stop_timeout
		self._asked_port = port
		self._port: int | None = None
		self._token = secrets.token_urlsafe(32)

		self._tools: dict[str, TaskTool | McpTool | _Inline] = {}
		self._schemas: dict[str, Any] = {}
		self._listed: list[tuple[str, str, dict]] = []
		for tool in tools:
			if isinstance(tool, AgentTool):
				raise ValueError(
					f"{tool.name} is an agent tool: the bridge serves no calls to "
					"other agents, which a turn in an engine cannot wait on"
				)
			if isinstance(tool, (TaskTool, McpTool)):
				if runtime is None:
					raise ValueError(
						f"{tool.name} is a task or MCP tool: the bridge needs a "
						"ToolRuntime"
					)
				if isinstance(tool, TaskTool):
					if runtime.session is None and runtime.engine is None:
						raise ValueError(
							f"{tool.name} is a task tool: the bridge's ToolRuntime "
							"needs a RHAPSODY session or an AsyncFlow engine"
						)
					runtime.check(tool)  # set up wrong: fails here, not in a call
				elif runtime.service is None:
					raise ValueError(
						f"{tool.name} is an MCP tool: the bridge's ToolRuntime needs a "
						"tool service client (service=...)"
					)
				schema = tool.args_schema
				if schema is None and isinstance(tool, TaskTool):
					schema = _signature_schema(tool.name, tool.fn)
				tool_name, description, runs = tool.name, tool.description, tool
			else:
				runs = _inline(tool)
				tool_name, description, schema = (
					runs.name,
					runs.description,
					runs.schema,
				)
			if tool_name in self._tools:
				raise ValueError(f"two tools are named {tool_name!r}")
			self._tools[tool_name] = runs
			self._schemas[tool_name] = schema
			parameters = _tool_schema(tool_name, description, schema)["function"][
				"parameters"
			]
			self._listed.append((tool_name, description, parameters))

		self._serving: asyncio.Task | None = None
		self._http: Any = None  # uvicorn's server
		self._stopping = False
		self._active: set[asyncio.Task] = set()  # the calls in flight
		self._threads = min(32, (os.cpu_count() or 1) + 4)
		self._executor: ThreadPoolExecutor | None = None
		self.calls = 0
		self.ok = 0
		self.errors = 0
		self.refused = 0
		self.unauthorized = 0
		self.task_calls = 0
		self.service_calls = 0
		self.inline_calls = 0
		self.matched = 0
		self.recalled = 0
		self.setup_errors = 0

	# --- where agents reach it ------------------------------------------------------

	@property
	def token(self) -> str:
		"""The bearer token every request needs: fresh for each bridge."""
		return self._token

	@property
	def port(self) -> int | None:
		"""The port the bridge listens on, once it serves; else None."""
		return self._port

	def url(self, agent_id: str) -> str:
		"""The agent's URL: ``http://<advertise>:<port>/agents/<agent id>/mcp``,
		with the id URL-quoted. Known once the bridge serves."""
		if not isinstance(agent_id, str) or not agent_id:
			raise ValueError(f"an agent id is a non-empty string, not {agent_id!r}")
		if self._port is None:
			raise RuntimeError(
				"the tool bridge does not serve yet: its URLs are known once it "
				"does (async with bridge, or await bridge.start())"
			)
		host = self.advertise
		if ":" in host and not host.startswith("["):
			host = f"[{host}]"  # an IPv6 address
		return f"http://{host}:{self._port}/agents/{quote(agent_id, safe='')}/mcp"

	def server(self, agent_id: str, *, alias: str = "flowgentic", **fields: Any) -> Any:  # noqa: ANN401  # RHAPSODY's MCPServer
		"""The agent's MCP server, for its ``AgentSpec.mcp_servers``: RHAPSODY's
		``MCPServer`` with the agent's URL and the bridge's token. ``alias``
		scopes the tools' names in the engine; ``fields`` are ``MCPServer``'s
		others, such as ``timeout``."""
		return _rhapsody.mcp_server(
			url=self.url(agent_id), alias=alias, token=self._token, **fields
		)

	# --- serving --------------------------------------------------------------------

	async def __aenter__(self) -> ToolBridge:
		await self.start()
		return self

	async def __aexit__(self, *exc_info: object) -> None:
		await self.stop()

	async def start(self) -> None:
		"""Listen, and serve MCP over streamable HTTP until ``stop``. Raises
		``OSError`` if the address cannot be bound."""
		if self._serving is not None or self._stopping:
			raise RuntimeError("a tool bridge serves once: make a new one")
		Server, Manager, Http = _server_stack()  # noqa: N806  # classes
		sock = _bind(self.host, self._asked_port)
		server = Server(
			self.name, on_list_tools=self._list_tools, on_call_tool=self._call_tool
		)
		# Stateless: tools need no session, and an engine's agents, many and
		# short-lived, leave none open. Responses stream as SSE, whose pings
		# keep a long task's call open.
		manager = Manager(app=server, stateless=True)
		self._http = Http(self._asgi(manager), self.stop_timeout)
		self._port = sock.getsockname()[1]
		self._serving = asyncio.ensure_future(self._serve(manager, sock))
		ready = asyncio.ensure_future(self._http.ready.wait())
		try:
			await asyncio.wait(
				{ready, self._serving}, return_when=asyncio.FIRST_COMPLETED
			)
		finally:
			ready.cancel()
		if self._serving.done():
			self._port = None
			self._serving.result()  # its error
			raise RuntimeError("the tool bridge's server ended as it started")

	async def _serve(self, manager: Any, sock: socket.socket) -> None:  # noqa: ANN401  # the SDK's
		try:
			async with manager.run():
				await self._http.serve(sockets=[sock])
		finally:
			sock.close()

	async def stop(self) -> None:
		"""Stop serving. The calls in flight return an error to their agents,
		within ``stop_timeout``; their tasks run on, as tasks do whose agent
		stops waiting. Safe to await again, and while its caller is being
		cancelled: the server then stops on its own."""
		serving = self._serving
		first = not self._stopping
		self._stopping = True
		if serving is None:
			return
		try:
			if first:
				calls = list(self._active)
				for call in calls:
					call.cancel()  # each returns an error: no request is left to cut
				if calls:
					await asyncio.wait(calls, timeout=self.stop_timeout)
		finally:
			self._http.should_exit = True  # cancelled too: the server stops
		try:
			await asyncio.wait({serving})
		finally:
			executor, self._executor = self._executor, None
			if executor is not None:
				executor.shutdown(wait=False)
		if not serving.cancelled() and serving.exception() is not None:
			log.error(
				"the tool bridge's server failed",
				exc_info=serving.exception(),
			)

	def _asgi(self, manager: Any) -> Callable[..., Any]:  # noqa: ANN401  # the SDK's
		"""The ASGI app: the bridge's token, then the agent's path, then MCP."""
		expected = f"Bearer {self._token}".encode()

		async def app(scope: dict, receive: Callable, send: Callable) -> None:
			if scope["type"] != "http":
				return
			given = _header(scope, b"authorization")
			if given is None or not hmac.compare_digest(given, expected):
				self.unauthorized += 1
				await _respond(send, 401, b"a bearer token is needed", b"Bearer")
				return
			agent_id = _agent_of(scope)
			if agent_id is None:
				await _respond(send, 404, b"not an agent's path: /agents/<id>/mcp")
				return
			await manager.handle_request({**scope, _AGENT: agent_id}, receive, send)

		return app

	# --- MCP ------------------------------------------------------------------------

	async def _list_tools(self, ctx: Any, params: Any) -> Any:  # noqa: ANN401  # the SDK's
		from mcp_types import ListToolsResult, Tool

		return ListToolsResult(
			tools=[
				Tool(name=name, description=description, input_schema=parameters)
				for name, description, parameters in self._listed
			]
		)

	async def _call_tool(self, ctx: Any, params: Any) -> Any:  # noqa: ANN401  # the SDK's
		"""One MCP call: run it as the agent of its URL, in its own task in a
		copy of the agent's context, and answer with its result."""
		self.calls += 1
		request = getattr(ctx, "request", None)
		agent_id = None if request is None else request.scope.get(_AGENT)
		if self._stopping:
			return self._refuse("Error: the tool bridge is stopping.")
		flight = None if agent_id is None else self.runner._send_in_flight(agent_id)
		if agent_id is None or flight is None:
			return self._refuse(
				f"Error: agent {agent_id!r} has no turn in flight, so its tools "
				"cannot run now."
			)
		call = asyncio.get_running_loop().create_task(
			self._call(agent_id, flight, params.name, dict(params.arguments or {})),
			context=flight.context.copy(),
		)
		self._active.add(call)
		call.add_done_callback(self._active.discard)
		try:
			await asyncio.wait({call})
		except asyncio.CancelledError:
			call.cancel()  # the request went: its client left, or the server stops
			raise
		if call.cancelled():
			text, error = (
				"Error: the call was cancelled: the tool bridge stopped.",
				True,
			)
		else:
			try:
				text, error = call.result()
			except Exception as exc:
				log.exception("a tool bridge call failed: %s", params.name)
				text, error = ERROR.format(error=repr(exc)), True
		if error:
			self.errors += 1
		else:
			self.ok += 1
		return _result(text, error)

	def _refuse(self, text: str) -> Any:  # noqa: ANN401  # the SDK's
		self.refused += 1
		self.errors += 1
		return _result(text, True)

	async def _call(
		self, agent_id: str, flight: _InFlight, name: str, arguments: dict
	) -> tuple[str, bool]:
		"""Run one call: its text for the model, and whether it is an error."""
		calls = flight.calls
		n = calls.count
		calls.count += 1
		epoch = self._epoch()
		call_id = str(n) if epoch is None else f"{epoch}.{n}"
		tool = self._tools.get(name)
		if tool is None:
			return NOT_A_TOOL.format(name=name, names=", ".join(self._tools)), True
		try:
			args = _validate(self._schemas[name], arguments)
		except ValidationError as exc:
			return ERROR.format(error=f"ValidationError: {exc}"), True
		if isinstance(tool, TaskTool):
			self.task_calls += 1
			return await self._task(agent_id, flight, call_id, tool, args)
		if isinstance(tool, McpTool):
			self.service_calls += 1
			return await self._service(agent_id, flight, call_id, tool, args)
		self.inline_calls += 1
		return await self._run_inline(f"{flight.key}/{call_id}", tool, args)

	def _epoch(self) -> int | None:
		"""The campaign's epoch of this process, which a call's id holds: None
		without a campaign, whose keys outlive no process."""
		campaign = getattr(self.runtime, "campaign", None)
		return None if campaign is None else campaign.epoch

	async def _task(
		self,
		agent_id: str,
		flight: _InFlight,
		call_id: str,
		tool: TaskTool,
		args: dict,
	) -> tuple[str, bool]:
		runtime = cast("ToolRuntime", self.runtime)  # a task tool's: checked when made
		call_id = await self._match(agent_id, flight, call_id, tool, args)
		try:
			job = runtime.submit(tool, agent_id, call_id, args, scope=flight.key)
		except ToolSetupError as exc:
			return self._setup_error(tool.name, exc)
		except Exception as exc:  # a prepare that raises: the model reads it
			return ERROR.format(error=repr(exc)), True
		if not job.done():
			with _agents.activity(AgentState.TOOL_WAIT):
				# A task not admitted yet is withdrawn if the call goes.
				await _agents.wait((job,))
		if job.cancelled():
			return f"{tool.name} failed: its task was cancelled", True
		error = job.exception()
		if isinstance(error, ToolSetupError):  # placed wrong
			return self._setup_error(tool.name, error)
		if error is not None:
			return f"{tool.name} failed: {type(error).__name__}: {error}"[:500], True
		try:
			value = job.result()
			if tool.output is not None:
				value = tool.output(value)
		except Exception as exc:
			return ERROR.format(error=repr(exc)), True
		return _text(value), False

	async def _match(
		self,
		agent_id: str,
		flight: _InFlight,
		call_id: str,
		tool: TaskTool,
		args: dict,
	) -> str:
		"""The call id a task call runs under: an earlier send's call with the
		same tool and arguments, which this send has not taken, so that its
		task, running or ended, answers this call too; else ``call_id``, after
		the runtime has read back, in a campaign's later process, the outcome
		of a task of the same tool and arguments that the turn ran in an
		earlier one."""
		calls = flight.calls
		args_json = _canonical(args)
		if calls.send != flight.uid:  # this send's first task call
			calls.send = flight.uid
			calls.free = list(calls.made)
		if args_json is not None:
			for i, made in enumerate(calls.free):
				if made.tool == tool.name and made.args == args_json:
					del calls.free[i]
					self.matched += 1
					return made.call_id
		calls.made.append(_Made(call_id, tool.name, args_json))
		campaign = getattr(self.runtime, "campaign", None)
		if args_json is None or campaign is None or campaign.epoch <= 1:
			return call_id
		kept = await self._kept(calls, agent_id, flight.key, campaign)
		for i, (outcome, kept_json) in enumerate(kept):
			if outcome.tool == tool.name and kept_json == args_json:
				del kept[i]
				runtime = cast("ToolRuntime", self.runtime)
				if await runtime.recall_turn(
					agent_id, flight.key, [(tool, call_id, args)], [outcome.key]
				):
					self.recalled += 1
				break
		return call_id

	async def _kept(
		self, calls: _TurnCalls, agent_id: str, scope: str, campaign: Campaign
	) -> list[tuple[TaskOutcome, str | None]]:
		"""The tasks the campaign keeps of the turn from earlier processes, that
		no call in this process has taken: read once per turn and process."""
		if calls.kept is None:
			if calls.listing is None:
				calls.listing = asyncio.ensure_future(
					_kept_of(campaign, agent_id, scope)
				)
			kept = await asyncio.shield(calls.listing)
			if calls.kept is None:
				calls.kept = kept
		return calls.kept

	async def _service(
		self,
		agent_id: str,
		flight: _InFlight,
		call_id: str,
		tool: McpTool,
		args: dict,
	) -> tuple[str, bool]:
		runtime = cast("ToolRuntime", self.runtime)  # an MCP tool's: checked when made
		with _agents.activity(AgentState.TOOL_CALL):
			try:
				value = await runtime.call_service(
					tool, agent_id, call_id, args, scope=flight.key
				)
			except ToolSetupError as exc:
				return self._setup_error(tool.name, exc)
			except Exception as exc:
				return f"{tool.name} failed: {type(exc).__name__}: {exc}"[:500], True
		return _text(value), False

	async def _run_inline(
		self, key: str, tool: _Inline, args: dict
	) -> tuple[str, bool]:
		"""Run an inline tool in an ``execute_tool`` span, as ``LoopRunner``
		does: an ``async`` one on the event loop, any other on the bridge's
		threads, in a copy of the agent's context."""
		t = time.monotonic()
		outcome = "error"
		with _telemetry.tracer.start_as_current_span(
			f"{_telemetry.EXECUTE_TOOL} {tool.name}",
			attributes={
				_telemetry.GEN_AI_OPERATION_NAME: _telemetry.EXECUTE_TOOL,
				_telemetry.GEN_AI_TOOL_NAME: tool.name,
				_telemetry.GEN_AI_TOOL_CALL_ID: key,
				_telemetry.TOOL_KIND: "inline",
			},
		) as span:
			try:
				kwargs = {**args, "_call_id": key} if tool.with_call_id else args
				if tool.is_async:
					out = tool.fn(**kwargs)
				else:
					run = partial(contextvars.copy_context().run, tool.fn, **kwargs)
					out = await asyncio.get_running_loop().run_in_executor(
						self._pool(), run
					)
				if inspect.isawaitable(out):
					out = await out
				outcome = "ok"
			except Interrupt as exc:
				outcome = "interrupted"
				_failed(span, exc)
				return (
					ERROR.format(
						error=f"{tool.name} asked for a human (Interrupt), which an "
						"agent that runs in an engine cannot wait for"
					),
					True,
				)
			except asyncio.CancelledError:
				outcome = "cancelled"
				raise
			except ValidationError as exc:
				_failed(span, exc)
				return ERROR.format(error=f"ValidationError: {exc}"), True
			except Exception as exc:  # the model reads what went wrong
				_failed(span, exc)
				return ERROR.format(error=repr(exc)), True
			finally:
				span.set_attribute(_telemetry.TOOL_OUTCOME, outcome)
				_telemetry.TOOL_DURATION.record(
					time.monotonic() - t,
					{
						_telemetry.GEN_AI_TOOL_NAME: tool.name,
						_telemetry.TOOL_KIND: "inline",
						_telemetry.TOOL_OUTCOME: outcome,
					},
				)
		return _text(out), False

	def _setup_error(self, name: str, exc: BaseException) -> tuple[str, bool]:
		self.setup_errors += 1
		log.error("tool %s is set up wrong for the tool bridge: %s", name, exc)
		return f"{name} failed: it is set up wrong: {exc}"[:500], True

	def _pool(self) -> ThreadPoolExecutor:
		if self._executor is None:
			self._executor = ThreadPoolExecutor(
				max_workers=self._threads, thread_name_prefix="flowgentic-bridge"
			)
		return self._executor

	def stats(self) -> dict:
		"""The calls served: in all, ``ok`` and ``errors`` (``isError``
		results); ``refused``, for an agent with no turn in flight or while
		stopping; by kind (``task_calls``, ``service_calls``,
		``inline_calls``); task calls ``matched`` to an earlier send's task in
		this process, and outcomes ``recalled`` from a campaign;
		``setup_errors``; requests refused without the token
		(``unauthorized``); and the calls ``active`` now."""
		return {
			"calls": self.calls,
			"ok": self.ok,
			"errors": self.errors,
			"refused": self.refused,
			"task_calls": self.task_calls,
			"service_calls": self.service_calls,
			"inline_calls": self.inline_calls,
			"matched": self.matched,
			"recalled": self.recalled,
			"setup_errors": self.setup_errors,
			"unauthorized": self.unauthorized,
			"active": len(self._active),
		}


# --- helpers ------------------------------------------------------------------------


async def _kept_of(
	campaign: Campaign, agent_id: str, scope: str
) -> list[tuple[TaskOutcome, str | None]]:
	"""The outcomes the campaign keeps of the tasks of the agent's turn
	``scope`` that earlier processes ran, with their arguments as JSON, in the
	order they ended, the earliest process's first. Empty if they cannot be
	read, which is logged."""
	prefix = f"{_key_part(agent_id)}/{_key_part(scope)}/"
	mine = f"{campaign.epoch}."
	try:
		keys = await campaign.task_keys(prefix)
	except Exception as exc:
		log.warning(
			"could not list the tasks of agent %s's turn %s in campaign %s "
			"(%s: %s); its calls run again",
			agent_id,
			scope,
			campaign.name,
			type(exc).__name__,
			exc,
		)
		return []
	keys = [k for k in keys if not k[len(prefix) :].startswith(mine)]
	outcomes = await asyncio.gather(
		*(campaign.task_outcome(k) for k in keys), return_exceptions=True
	)
	kept = []
	for key, outcome in zip(keys, outcomes, strict=True):
		if isinstance(outcome, BaseException):
			log.warning(
				"could not read task %s's outcome from campaign %s (%s: %s); a "
				"call it would answer runs again",
				key,
				campaign.name,
				type(outcome).__name__,
				outcome,
			)
		elif outcome is not None:
			kept.append((outcome, _canonical(outcome.args)))
	kept.sort(key=lambda k: (k[0].epoch, k[0].t_end, k[0].key))
	return kept


def _text(value: object) -> str:
	"""A tool's value as the model reads it, as ``LoopRunner`` gives it."""
	text = (
		value
		if isinstance(value, str)
		else json.dumps(value, default=str, ensure_ascii=False)
	)
	return _sendable(text)


def _result(text: str, error: bool) -> Any:  # noqa: ANN401  # the SDK's CallToolResult
	from mcp_types import CallToolResult, TextContent

	return CallToolResult(content=[TextContent(type="text", text=text)], is_error=error)


def _header(scope: dict, name: bytes) -> bytes | None:
	for key, value in scope.get("headers") or ():
		if key.lower() == name:
			return value
	return None


def _agent_of(scope: dict) -> str | None:
	"""The agent's id in a path ``/agents/<quoted id>/mcp``; None for another
	path. Read from the raw path, in which a quoted ``/`` stays quoted."""
	raw = scope.get("raw_path")
	path = raw.decode("latin-1") if raw else quote(scope.get("path", ""))
	if not (path.startswith("/agents/") and path.endswith("/mcp")):
		return None
	quoted = path[len("/agents/") : -len("/mcp")]
	if not quoted or "/" in quoted:
		return None
	return unquote(quoted) or None


async def _respond(
	send: Callable, status: int, body: bytes, authenticate: bytes | None = None
) -> None:
	headers = [(b"content-type", b"text/plain; charset=utf-8")]
	if authenticate is not None:
		headers.append((b"www-authenticate", authenticate))
	await send({"type": "http.response.start", "status": status, "headers": headers})
	await send({"type": "http.response.body", "body": body})


def _bind(host: str, port: int) -> socket.socket:
	"""A listening socket on ``host`` and ``port``; ``OSError`` if it cannot."""
	address = host.strip("[]")
	family = socket.AF_INET6 if ":" in address else socket.AF_INET
	return socket.create_server((address, port), family=family)


@functools.cache
def _server_stack() -> tuple[type, type, type]:
	"""The MCP SDK's low-level server and its streamable HTTP manager, and an
	HTTP server for them; ``ModuleNotFoundError``, saying how to install them,
	without the ``mcp`` extra."""
	try:
		import uvicorn
		from mcp.server.lowlevel import Server
		from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
	except ModuleNotFoundError as exc:
		if (exc.name or "").split(".")[0] not in _STACK:
			raise
		raise ModuleNotFoundError(
			'flowgentic.remote.ToolBridge needs the MCP SDK: install "flowgentic[mcp]"',
			name=exc.name,
		) from exc

	class Http(uvicorn.Server):
		"""uvicorn's server, quiet, and without its signal handlers: the
		bridge serves in the application's process, whose Ctrl-C stays the
		application's. ``ready`` is set once it listens."""

		def __init__(self, app: Any, stop_timeout: float) -> None:  # noqa: ANN401  # an ASGI app
			super().__init__(
				uvicorn.Config(
					app,
					lifespan="off",
					ws="none",
					log_config=None,
					log_level=None,
					access_log=False,
					server_header=False,
					date_header=False,
					timeout_graceful_shutdown=max(stop_timeout, 0.1),  # type: ignore[arg-type]
				)
			)
			self.ready = asyncio.Event()

		@contextlib.contextmanager
		def capture_signals(self) -> Any:  # noqa: ANN401  # a context manager
			yield

		async def startup(self, sockets: list[socket.socket] | None = None) -> None:
			await super().startup(sockets=sockets)
			self.ready.set()

	return Server, StreamableHTTPSessionManager, Http
