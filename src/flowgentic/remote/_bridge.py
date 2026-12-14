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
import hashlib
import hmac
import inspect
import ipaddress
import itertools
import json
import logging
import math
import numbers
import os
import secrets
import socket
import time
from collections.abc import Callable, Iterable, Mapping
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
	from flowgentic.campaign import Campaign
	from flowgentic.remote import RemoteRunner

log = logging.getLogger("flowgentic.remote")

# Where the agent's id, read from the request's path, goes in its ASGI scope.
_AGENT = "flowgentic.agent_id"
# The SDK's modules that a missing install names.
_STACK = ("mcp", "mcp_types", "uvicorn", "starlette", "anyio")
# What a call's id starts with out of a campaign: this process's own, so that
# no two processes share a key, in a tool service that outlives them.
_PROCESS = secrets.token_hex(4)


# --- what the runner keeps of a turn's calls ----------------------------------------


@dataclass(frozen=True, slots=True)
class _Made:
	"""A task or MCP tool's call of a turn in this process, once it reached the
	runtime: its call id, its tool and its arguments' digest (``_digest``;
	``None``: they have none, and match nothing)."""

	call_id: str
	tool: str
	args: bytes | None


@dataclass(frozen=True, slots=True)
class _Kept:
	"""A task of the turn that the campaign keeps from an earlier process: its
	key, its tool, its arguments' digest (``_digest``; ``None``: they have
	none, and match nothing), and when it ended (``order``: its process's
	epoch, its end, its key). Its outcome stays in the campaign, for
	``recall_turn``."""

	key: str
	tool: str
	args: bytes | None
	order: tuple[int, float, str]


@dataclass(slots=True, eq=False)
class _TurnCalls:
	"""The tool calls of one turn of an agent in this process, across its
	sends and the agent's runs (``turn_calls``): kept until the turn is saved,
	or a run of the agent ends that no run goes on from, as the runner keeps
	the count of the turn's sends. A run that leaves, or fails with its state
	kept, may go on in a later run in this process, through another session
	or runner: its turn's calls stay, trimmed (``keep_turn_calls``), until a
	later run saves the turn or ends for good, or the process ends. They hold
	no tool's value, nor its arguments: each call's id, tool and arguments'
	digest.

	``count`` numbers the turn's calls. ``made``: its task and MCP tools'
	calls. ``send``: the send in flight (``_InFlight.n``) that ``free``
	serves: the earlier calls that no call of this send has taken, until the
	send ends. ``kept``: the tasks of the turn that the campaign keeps from
	earlier processes, once listed, but for those whose outcome could not be
	read (``unread``); ``reading``: the read under way. ``spent``: the keys
	of the kept tasks that calls in this process took."""

	key: str
	count: int = 0
	made: list[_Made] = field(default_factory=list)
	send: int | None = None
	free: list[_Made] = field(default_factory=list)
	kept: list[_Kept] | None = None
	unread: list[str] = field(default_factory=list)
	reading: asyncio.Future[None] | None = None
	spent: set[str] = field(default_factory=set)


@dataclass(frozen=True, slots=True)
class _InFlight:
	"""An agent's send in flight: its turn's key, its uid, the agent's
	context, its turn's calls, the bridge's calls of the send that have not
	returned (``active``), which its end cancels (``end_send``), and its
	number in this process (``n``): a send's uid may repeat, in a new
	``Session``."""

	key: str
	uid: str
	context: contextvars.Context
	calls: _TurnCalls
	active: set[asyncio.Task] = field(default_factory=set)
	n: int = field(default_factory=lambda: next(_SEND_NUMBERS))


_SEND_NUMBERS = itertools.count()


# Each turn's calls in this process, by agent and turn key.
_TURNS: dict[tuple[str, str], _TurnCalls] = {}


def turn_calls(agent_id: str, key: str) -> _TurnCalls:
	"""The calls of the agent's turn ``key`` in this process: a turn sent
	again, in this run or a later one, numbers its calls on, and its calls
	take the earlier sends' tasks."""
	calls = _TURNS.get((agent_id, key))
	if calls is None:
		calls = _TURNS[agent_id, key] = _TurnCalls(key)
	return calls


def drop_turn_calls(agent_id: str, key: str) -> None:
	"""Forget the calls of a turn no run sends again."""
	_TURNS.pop((agent_id, key), None)


def keep_turn_calls(agent_id: str, key: str) -> None:
	"""The run whose turn ``key`` was in flight has ended, its state kept: a
	later run in this process may send the turn again. Keep only what its
	calls need then: their count, the calls made, and the kept tasks they
	took; the campaign's are read again."""
	calls = _TURNS.get((agent_id, key))
	if calls is None:
		return
	if calls.reading is not None:
		calls.reading.cancel()
	calls.send, calls.free = None, []
	calls.kept, calls.unread, calls.reading = None, [], None


def end_send(flight: _InFlight) -> None:
	"""The send has ended: its calls that have not returned are cancelled,
	since no turn reads them, so that their tasks not yet admitted are
	withdrawn, as an agent's are when it stops. The turn's next send, if any,
	frees its earlier calls anew."""
	for call in list(flight.active):
		call.cancel()
	calls = flight.calls
	if calls.send == flight.n:
		calls.send = None
		calls.free = []


# --- the bridge ---------------------------------------------------------------------


class ToolBridge:
	"""Serves a ``ToolRuntime``'s tools over MCP to agents that run in an engine
	behind RHAPSODY's agent contract, such as Dragon's agents
	(``dragon.ai.agent.batch``), whose turns a ``RemoteRunner`` sends
	(experimental).

	Such an engine runs inside its turn the tool calls it does not suspend
	on (Dragon runs them all), and reaches tools over MCP. An MCP call does
	not name its agent, so each agent has a URL of its own,
	``http://<advertise>:<port>/agents/<agent id>/mcp``, with
	the id URL-quoted (``url``), and its spec names it
	(``server(agent_id)``: RHAPSODY's ``MCPServer``, with the bridge's
	token). An engine's worker cannot share an MCP client among its agents,
	then, nor bound their calls together: only the agents with a turn in
	flight make calls, as many at once as their engine lets each. The bridge
	serves MCP over streamable HTTP, statelessly, until it stops: ``async
	with bridge:``, or ``await bridge.start()`` and ``await bridge.stop()``
	in one task.

	``tools``, as ``LoopRunner`` takes them: ``task_tool`` and ``mcp_tool``
	declarations, which need ``runtime``, and inline tools. Agent tools are
	refused: a turn in an engine cannot wait on another agent's.

	- **As the agent.** Each call runs as the agent of its URL, in the context
		of the runner's send in flight: ``current_agent()`` is that agent, the
		task it asks for is registered for it, and its spans are children of
		the turn's. A call for an agent with no turn in flight is refused.
	- **Task tools** run as tasks of the runtime's session or engine, keyed,
		admitted, placed and recorded as for any agent, and their outcomes kept
		in the runtime's campaign. A call returns when its task ends. It
		comes over MCP from inside the agent's turn, and the bridge cannot
		suspend that turn, so a tool that suspends its agent under
		``LoopRunner`` holds the call here: its ``suspend`` is ignored.
	- **MCP tools** go through the runtime's tool service; **inline tools** run
		in this process, an ``async`` one on the event loop, any other on the
		bridge's threads, ``min(32, CPUs + 4)`` of them, as ``LoopRunner``'s
		do, in a copy of the agent's context. A sync tool's call cancelled
		while it runs returns at once; its thread is busy until the tool
		returns.
	- **Keys.** A call's key is ``<turn key>/<id>``, by the agent. Its id is
		``<epoch>.<n>`` in a campaign (the runtime's, or the host's), else
		``<process>.<n>`` with a token of this process, so that no two
		processes share a key; n numbers the turn's calls in this process,
		across its sends and its agent's runs. A turn sent again, after its
		agent's session ended or in a later run, makes its calls again: a task
		or MCP call with the tool and the arguments of an earlier send's call
		takes that call's id, and so its task, running or ended, or the tool
		service's answer, rather than run again. In a campaign's later
		process, a task call takes the outcome of a task of the same tool and
		arguments that the turn ran in an earlier one
		(``ToolRuntime.recall_turn``), as ``LoopRunner``'s model calls made
		again do. Each earlier call goes to one call of a send at most, but
		a call whose request goes before it returns, as when the engine's
		client gives up on it, frees its earlier call, or the call it made,
		for the send's next call of the same tool and arguments: the model's
		call made again. An inline call has no task to take: it runs again.
	- **Errors go to the model**: a tool that raises, arguments its schema
		refuses, a tool that does not exist, a failed task or MCP call: each
		returns an MCP result with ``isError``, as ``LoopRunner``'s errors
		become tool results. A runtime set up wrong cannot fail an agent whose
		turn runs in an engine: its call returns an error too, logged, and
		counted in ``stats()``'s ``setup_errors``.
	- **The call's end.** A call whose send ends before it returns, as when
		the agent's session ends or the agent stops, is cancelled: its task
		runs on if its order admitted it, else it is withdrawn.
	- **The engine's timeout.** ``server()`` gives each agent's
		``MCPServer`` a ``timeout`` of ``server_timeout`` seconds, 600 by
		default, as ``AgentSpec.turn_timeout``'s default: a timeout as long as
		the turn's cuts no call before the turn's own would. RHAPSODY documents
		the field as one connection attempt's, but an engine may apply it to
		every request, tool calls included, as Dragon's does: one shorter than
		a task cuts the task's call short. Give each agent its spec's
		``turn_timeout`` (``server(agent_id, timeout=...)``), or, for a turn
		with no limit, a bound longer than any of its tasks. The bridge itself
		ends no call at this timeout.
	- **Idle connections.** The bridge keeps a connection with no request
		in flight open ``keep_alive`` seconds, 75 by default, so that its
		clients close their idle connections first. The MCP SDK's client
		keeps one 5 s (httpx2's ``keepalive_expiry``), as uvicorn's server
		does by default: with both at 5 s, a call sent as they time out can
		go out on a connection the server is closing. The client fails the
		call, and with the MCP SDK 2.3 its whole session; an engine that
		keeps one client for each agent and does not replace a dead one, as
		Dragon's, leaves that agent without its tools for the rest of its
		run. 75 s is well above how long Python's HTTP clients keep an idle
		connection (httpx's and httpx2's 5 s, aiohttp's 15 s), with room for
		delays on either side, such as event loops that stall for seconds
		under thousands of agents. Each connection the bridge keeps holds one
		of the process's open files, and a client closes its idle ones only at
		its next request, or never. A client opens a connection for each call
		it has in flight, so the bridge holds about one for each call an agent
		had in flight at once in the last ``keep_alive`` seconds. Give the
		process an open-file limit above the agents it serves times their
		parallel tool calls (``ulimit -n``). A longer ``keep_alive`` holds
		them longer: 600 s, eight times as long.
	- **Security.** Every request needs the bridge's bearer token, made fresh
		for each bridge (``token``); others get HTTP 401. The bridge serves
		plain HTTP, so the token crosses the network in the clear: listen
		(``host``) on an address only the engine's workers reach, and name it
		in the URLs (``advertise``): by default the host, or the machine's name
		for a host that listens on every address.

	``port`` 0 takes a free port, known once the bridge serves. ``name`` is
	the MCP server's name. ``server_timeout``: the seconds ``server()`` gives
	an agent's ``MCPServer.timeout``, unless its call says otherwise.
	``keep_alive``: the seconds the bridge keeps an idle connection open,
	longer than its clients keep one.
	``stop_timeout``: the seconds ``stop`` gives the calls in flight, and then
	the server's connections, to end.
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
		server_timeout: float = 600.0,
		keep_alive: float = 75.0,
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
		self.server_timeout = _seconds("server_timeout", server_timeout)
		self.keep_alive = _seconds("keep_alive", keep_alive)
		_server_stack()  # the MCP SDK and its web stack, or how to install them
		self.runtime = runtime
		self.runner = runner
		self.host = host
		self.advertise = advertise or (
			socket.gethostname() if _everywhere(host) else host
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
		self.dropped = 0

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
		with the id URL-quoted. Known once the bridge serves. An id ``.`` or
		``..`` is refused: clients resolve it as a path segment."""
		if not isinstance(agent_id, str) or not agent_id:
			raise ValueError(f"an agent id is a non-empty string, not {agent_id!r}")
		if agent_id in (".", ".."):
			raise ValueError(
				f"agent id {agent_id!r} cannot be in a URL's path: HTTP clients "
				"resolve it as a path segment"
			)
		if self._port is None:
			raise RuntimeError(
				"the tool bridge does not serve yet: its URLs are known once it "
				"does (async with bridge, or await bridge.start())"
			)
		host = self.advertise
		if ":" in host and not host.startswith("["):
			host = f"[{host}]"  # an IPv6 address
		return f"http://{host}:{self._port}/agents/{quote(agent_id, safe='')}/mcp"

	def server(
		self,
		agent_id: str,
		*,
		alias: str = "flowgentic",
		timeout: float | None = None,
		**fields: Any,  # noqa: ANN401  # MCPServer's other fields
	) -> Any:  # noqa: ANN401  # RHAPSODY's MCPServer
		"""The agent's MCP server, for its ``AgentSpec.mcp_servers``: RHAPSODY's
		``MCPServer`` with the agent's URL and the bridge's token. ``alias``
		scopes the tools' names in the engine; ``fields`` are ``MCPServer``'s
		others, such as ``max_retries``.

		``timeout``: the seconds the engine's MCP client may give a request,
		which an engine may apply to each tool call, as Dragon's does, and not
		only to connecting, as RHAPSODY documents it: give the agent's
		``AgentSpec.turn_timeout``, so that no task's call is cut short before
		its turn is. ``None`` is the bridge's ``server_timeout``, not "no
		limit" as for ``turn_timeout``: for a turn with no limit, give a bound
		longer than any of its tasks. An engine may also wait up to
		``max_retries`` times this timeout to find a bridge it cannot reach."""
		if timeout is None:
			timeout = _seconds("server_timeout", self.server_timeout)
		else:
			timeout = _seconds("timeout", timeout)
		return _rhapsody.mcp_server(
			url=self.url(agent_id),
			alias=alias,
			token=self._token,
			timeout=timeout,
			**fields,
		)

	# --- serving --------------------------------------------------------------------

	async def __aenter__(self) -> ToolBridge:
		await self.start()
		return self

	async def __aexit__(self, *exc_info: object) -> None:
		await self.stop()

	async def start(self) -> None:
		"""Listen, and serve MCP over streamable HTTP until ``stop``. Raises
		``OSError`` if the address cannot be bound. A start cancelled, or
		that fails, leaves nothing serving."""
		if self._serving is not None or self._stopping:
			raise RuntimeError("a tool bridge serves once: make a new one")
		Server, Manager, Http = _server_stack()  # noqa: N806  # classes
		server = Server(
			self.name, on_list_tools=self._list_tools, on_call_tool=self._call_tool
		)
		# Stateless: tools need no session, and an engine's agents, many and
		# short-lived, leave none open. Responses stream as SSE, whose pings
		# keep a long task's call open.
		manager = Manager(app=server, stateless=True)
		keep_alive = _seconds("keep_alive", self.keep_alive)
		http = Http(self._asgi(manager), self.stop_timeout, keep_alive)
		sock = _bind(self.host, self._asked_port)  # last: nothing left to fail
		self._http = http
		self._port = sock.getsockname()[1]
		serving = self._serving = asyncio.ensure_future(self._serve(manager, sock))
		ready = asyncio.ensure_future(http.ready.wait())
		try:
			await asyncio.wait({ready, serving}, return_when=asyncio.FIRST_COMPLETED)
		except BaseException:  # cancelled: serve nothing
			self._stopping = True
			self._port = None
			http.should_exit = True
			serving.cancel()  # its socket closes as it ends
			raise
		finally:
			ready.cancel()
		if serving.done():
			self._port = None
			serving.result()  # its error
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
			try:
				if first:
					calls = list(self._active)
					for call in calls:
						call.cancel()  # each returns an error: its request stays
					if calls:
						await asyncio.wait(calls, timeout=self.stop_timeout)
			finally:
				self._http.should_exit = True  # cancelled too: the server stops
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
		held: list[_Made] = []  # the earlier call it takes, or the call it makes
		call = asyncio.get_running_loop().create_task(
			self._call(
				agent_id, flight, params.name, dict(params.arguments or {}), held
			),
			context=flight.context.copy(),
		)
		self._active.add(call)
		call.add_done_callback(self._active.discard)
		flight.active.add(call)
		call.add_done_callback(flight.active.discard)
		try:
			await asyncio.wait({call})
		except asyncio.CancelledError:
			self.dropped += 1
			call.cancel()  # the request went: its client left, or the server stops
			self._give_back(flight, held)
			raise
		if call.cancelled():
			text = (
				"Error: the call was cancelled: the tool bridge stopped."
				if self._stopping
				else "Error: the call was cancelled: its turn is over."
			)
			error = True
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
		self,
		agent_id: str,
		flight: _InFlight,
		name: str,
		arguments: dict,
		held: list[_Made],
	) -> tuple[str, bool]:
		"""Run one call: its text for the model, and whether it is an error.
		A task or MCP call puts in ``held`` the earlier call it takes, or the
		call it makes once it reaches the runtime."""
		calls = flight.calls
		n = calls.count
		calls.count += 1
		call_id = f"{self._prefix()}.{n}"
		tool = self._tools.get(name)
		if tool is None:
			return NOT_A_TOOL.format(name=name, names=", ".join(self._tools)), True
		try:
			args = _validate(self._schemas[name], arguments)
		except ValidationError as exc:
			return ERROR.format(error=f"ValidationError: {exc}"), True
		if isinstance(tool, TaskTool):
			self.task_calls += 1
			return await self._task(agent_id, flight, call_id, tool, args, held)
		if isinstance(tool, McpTool):
			self.service_calls += 1
			return await self._service(agent_id, flight, call_id, tool, args, held)
		self.inline_calls += 1
		return await self._run_inline(f"{flight.key}/{call_id}", tool, args)

	def _prefix(self) -> str:
		"""What this process's call ids start with: its epoch of the campaign,
		the runtime's or else the host's, read in the agent's context; out of a
		campaign, this process's token. The turn's key is the same in every
		process that sends it again: the prefix keeps their calls apart, in
		the campaign and in a tool service that outlives them."""
		campaign = getattr(self.runtime, "campaign", None) or _agents.campaign()
		epoch = getattr(campaign, "epoch", 0)
		return str(epoch) if isinstance(epoch, int) and epoch > 0 else _PROCESS

	def _take(self, flight: _InFlight, name: str, args: bytes | None) -> _Made | None:
		"""An earlier call of the turn with this tool and these arguments,
		which no call of this send has taken: an earlier send's, or one of this
		send's whose request went (``_give_back``); else None."""
		calls = flight.calls
		if calls.send != flight.n:  # this send's first call to take one
			calls.send = flight.n
			calls.free = list(calls.made)
		if args is None:
			return None
		for i, made in enumerate(calls.free):
			if made.tool == name and made.args == args:
				del calls.free[i]
				self.matched += 1
				return made
		return None

	def _give_back(self, flight: _InFlight, held: list[_Made]) -> None:
		"""A call's request went before it returned, as when the engine's
		client gave up on it: the earlier call it took, or the call it made, is
		free again for this send, so that the model's call made again, with
		the same tool and arguments, takes its task, running or ended, or the
		tool service's call, rather than run it again. A later send of the
		turn frees every call made before it anyway."""
		calls = flight.calls
		if calls.send == flight.n:
			calls.free.extend(held)
		held.clear()

	async def _task(
		self,
		agent_id: str,
		flight: _InFlight,
		call_id: str,
		tool: TaskTool,
		args: dict,
		held: list[_Made],
	) -> tuple[str, bool]:
		runtime = cast("ToolRuntime", self.runtime)  # a task tool's: checked when made
		digest = _digest(args)
		taken = self._take(flight, tool.name, digest)
		if taken is not None:
			held.append(taken)
			call_id = taken.call_id
		else:
			await self._recall(agent_id, flight, call_id, tool, args, digest)
		try:
			job = runtime.submit(tool, agent_id, call_id, args, scope=flight.key)
		except ToolSetupError as exc:
			return self._setup_error(tool.name, exc)
		except Exception as exc:  # a prepare that raises: the model reads it
			return ERROR.format(error=repr(exc)), True
		if taken is None:
			# Once submitted, with no await since its recall: a call cut before
			# leaves nothing for a later call to take.
			made = _Made(call_id, tool.name, digest)
			flight.calls.made.append(made)
			held.append(made)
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

	async def _recall(
		self,
		agent_id: str,
		flight: _InFlight,
		call_id: str,
		tool: TaskTool,
		args: dict,
		digest: bytes | None,
	) -> None:
		"""In a campaign's later process, read back for this call the outcome
		of a task of the same tool and arguments that the turn ran in an
		earlier one, which no call in this process has taken, so that
		``submit`` returns it and runs nothing."""
		runtime = cast("ToolRuntime", self.runtime)
		campaign = runtime.campaign
		if digest is None or campaign is None or campaign.epoch <= 1:
			return
		calls = flight.calls
		for kept in await self._kept(calls, agent_id, flight.key, campaign):
			if kept.key in calls.spent or (kept.tool, kept.args) != (tool.name, digest):
				continue
			calls.spent.add(kept.key)
			try:
				recalled = await runtime.recall_turn(
					agent_id, flight.key, [(tool, call_id, args)], [kept.key]
				)
			except BaseException:
				calls.spent.discard(kept.key)  # read back nothing
				raise
			self.recalled += recalled
			return

	async def _kept(
		self, calls: _TurnCalls, agent_id: str, scope: str, campaign: Campaign
	) -> list[_Kept]:
		"""The tasks the campaign keeps of the turn from earlier processes:
		read once per turn and process, by one call at a time; a later call
		reads again what could not be read, the listing or an outcome."""
		if calls.kept is None or calls.unread:
			reading = calls.reading
			if reading is None or reading.done():
				reading = calls.reading = asyncio.ensure_future(
					_read_kept(calls, campaign, agent_id, scope)
				)
			await asyncio.shield(reading)
		return calls.kept or []

	async def _service(
		self,
		agent_id: str,
		flight: _InFlight,
		call_id: str,
		tool: McpTool,
		args: dict,
		held: list[_Made],
	) -> tuple[str, bool]:
		runtime = cast("ToolRuntime", self.runtime)  # an MCP tool's: checked when made
		digest = _digest(args)
		taken = self._take(flight, tool.name, digest)
		if taken is not None:
			# The service answers a repeated key from the earlier call, running
			# or ended, rather than call the tool again.
			held.append(taken)
			call_id = taken.call_id
		else:
			made = _Made(call_id, tool.name, digest)
			flight.calls.made.append(made)
			held.append(made)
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
		``inline_calls``); task and MCP calls ``matched`` to an earlier call
		of the turn in this process (an earlier send's, or a call of the same
		send whose request went), and outcomes ``recalled`` from a campaign;
		``setup_errors``; requests refused without the token
		(``unauthorized``); calls whose request went before they returned
		(``dropped``), as when the engine's client gave up on them or its
		worker died; and the calls ``active`` now."""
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
			"dropped": self.dropped,
			"active": len(self._active),
		}


# --- helpers ------------------------------------------------------------------------


async def _read_kept(
	calls: _TurnCalls, campaign: Campaign, agent_id: str, scope: str
) -> None:
	"""Read into ``calls`` the tasks the campaign keeps of the agent's turn
	``scope`` that earlier processes ran, in the order they ended, the
	earliest process's first: list them, or, once listed, read again those
	whose outcome could not be read. What cannot be read is logged, and left
	for a later call to read again."""
	if calls.kept is None:
		prefix = f"{_key_part(agent_id)}/{_key_part(scope)}/"
		mine = f"{campaign.epoch}."
		try:
			keys = await campaign.task_keys(prefix)
		except Exception as exc:
			log.warning(
				"could not list the tasks of agent %s's turn %s in campaign %s "
				"(%s: %s); the calls that wait on the listing run their tasks, "
				"and a later call lists them again",
				agent_id,
				scope,
				campaign.name,
				type(exc).__name__,
				exc,
			)
			return
		keys = [k for k in keys if not k[len(prefix) :].startswith(mine)]
		known: list[_Kept] = []
	else:
		keys, known = calls.unread, calls.kept
	outcomes = await asyncio.gather(
		*(campaign.task_outcome(k) for k in keys), return_exceptions=True
	)
	read, unread = [], []
	for key, outcome in zip(keys, outcomes, strict=True):
		if isinstance(outcome, BaseException):
			unread.append(key)
			log.warning(
				"could not read task %s's outcome from campaign %s (%s: %s); a "
				"call it would answer now runs its task, and a later call reads "
				"it again",
				key,
				campaign.name,
				type(outcome).__name__,
				outcome,
			)
		elif outcome is not None:
			order = (outcome.epoch, outcome.t_end, outcome.key)
			read.append(_Kept(outcome.key, outcome.tool, _digest(outcome.args), order))
	calls.kept = sorted([*known, *read], key=lambda kept: kept.order)
	calls.unread = unread


def _digest(args: Mapping[str, Any]) -> bytes | None:
	"""The digest of a call's arguments, to match calls: of their JSON form
	with sorted keys (``_canonical``), so that a turn's calls keep a few bytes
	each, whatever their arguments; None for arguments with no JSON form,
	which match nothing."""
	text = _canonical(args)
	if text is None:
		return None
	return hashlib.sha256(text.encode("utf-8", "surrogatepass")).digest()


def _text(value: object) -> str:
	"""A tool's value as the model reads it, as ``LoopRunner`` gives it."""
	if isinstance(value, str):
		return value
	return json.dumps(value, default=str, ensure_ascii=False)


def _result(text: str, error: bool) -> Any:  # noqa: ANN401  # the SDK's CallToolResult
	from mcp_types import CallToolResult, TextContent

	# As UTF-8 can carry it: an error's text may hold a lone surrogate too.
	text = _sendable(text)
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


def _seconds(name: str, value: object) -> float:
	"""``value`` as seconds: a positive finite number; else
	``ValueError`` naming ``name``."""
	if (
		isinstance(value, bool)
		or not isinstance(value, numbers.Real)
		or not math.isfinite(value)
		or value <= 0
	):
		raise ValueError(
			f"{name} is a positive finite number of seconds, not {value!r}"
		)
	return float(value)


def _everywhere(host: str) -> bool:
	"""Whether ``host`` listens on every address, as the IPv4 and IPv6
	unspecified addresses and the empty host do: its URLs name the machine
	instead."""
	if not host:
		return True
	try:
		return ipaddress.ip_address(host.strip("[]")).is_unspecified
	except ValueError:
		return False  # a name


def _bind(host: str, port: int) -> socket.socket:
	"""A listening socket on ``host`` and ``port``; ``OSError`` if it cannot."""
	address = host.strip("[]")
	if ":" not in address:
		return socket.create_server((address, port))
	# Every address, IPv4's too, where the system can: the URLs name the
	# machine, which may resolve to either.
	both = address == "::" and socket.has_dualstack_ipv6()
	return socket.create_server(
		(address, port), family=socket.AF_INET6, dualstack_ipv6=both
	)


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
		application's. ``ready`` is set once it listens. It keeps an idle
		connection open ``keep_alive`` seconds, not uvicorn's 5: longer than
		its clients keep one, so that none sends a call on a connection it
		is closing (``ToolBridge``'s "Idle connections")."""

		def __init__(self, app: Any, stop_timeout: float, keep_alive: float) -> None:  # noqa: ANN401  # an ASGI app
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
					timeout_keep_alive=keep_alive,  # type: ignore[arg-type]  # a delay: any seconds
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
