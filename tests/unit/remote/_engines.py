"""An engine for flowgentic.remote's tests: RHAPSODY's echo engine
(``rhapsody.testing.echo_agent``), with what a test needs of an engine.

RHAPSODY's agent contract is in no release yet: these tests need RHAPSODY at
the commit ``requirements-rhapsody-agents.txt`` pins. Without it they skip, as
in Flowgentic's main CI jobs; with ``FLOWGENTIC_RHAPSODY_AGENTS_REQUIRED=1``,
as in the CI job that installs it, they fail instead, so that they cannot pass
by skipping."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
from typing import TYPE_CHECKING

import pytest

if os.environ.get("FLOWGENTIC_RHAPSODY_AGENTS_REQUIRED") == "1":
    from rhapsody.testing import echo_agent
else:
    echo_agent = pytest.importorskip(
        "rhapsody.testing.echo_agent",
        reason="needs RHAPSODY's agent contract: pip install -r requirements-rhapsody-agents.txt",
    )

from rhapsody import Session
from rhapsody.api.errors import TaskExecutionError
from rhapsody.backends.agents import AgentSpec, AgentState, TurnResult

if TYPE_CHECKING:
    import httpx2

__all__ = [
    "AgentSpec",
    "AgentState",
    "Engine",
    "ToolEngine",
    "mcp_calls",
    "mcp_tools",
    "session_on",
    "tools_prompt",
]


class Engine(echo_agent.EchoAgentBackend):
    """The echo engine: each turn answers ``"<agent_id> re: <prompt>"``, and
    the agent keeps its conversation. Beyond it:

    - ``specs``: every spec ``start_agents`` took, in order; ``stops``: every
      ``stop_agents`` call, as (ids, timeout).
    - ``takes_history=False`` refuses a spec with ``initial_messages``, as Dragon's
      engine does until its ``AgentSpec`` takes one (D5).
    - ``end[prompt] = k``: the next k turns with that prompt end their agent's
      session: the agent is DEAD, and the turn FAILED with ``session_ended``.
      ``quiet_end[prompt] = k`` does the same without ``session_ended``: only
      the agent's state says so. ``end_done[prompt] = k``: the turn ends DONE,
      and ends the agent's session with it.
    - ``fail[prompt] = k``: the next k turns with that prompt fail, and the
      agent goes on.
    - ``no_usage``: prompts whose turn reports no usage; ``partial``: prompts
      whose turn reports partial usage.
    - A turn's ``new_messages`` start after its prompt, as the contract asks
      since radical-cybertools/rhapsody#195; ``prompt_in_new=True`` puts the
      prompt first, as engines did before, which the runner also takes.
      Either holds whatever form the echo engine gives.
    - ``start_gate``, set, holds every start until it is set.
    - ``refuse_stop``: ids whose stop reports a failure; ``stop_gate``, set,
      holds every stop until it is set.
    - ``max_alive``: the most agents alive at once, after a start.
    """

    def __init__(self, name: str = "agents", *, takes_history: bool = True, prompt_in_new: bool = False) -> None:
        super().__init__(name)
        self.takes_history = takes_history
        self.prompt_in_new = prompt_in_new
        self.quiet_end: dict[str, int] = {}
        self.end_done: dict[str, int] = {}
        self.partial: set[str] = set()
        self.start_gate: asyncio.Event | None = None
        self.specs: list[AgentSpec] = []
        self.stops: list[tuple[list[str], float | None]] = []
        self.end: dict[str, int] = {}
        self.fail: dict[str, int] = {}
        self.no_usage: set[str] = set()
        self.refuse_stop: set[str] = set()
        self.stop_gate: asyncio.Event | None = None
        self.max_alive = 0

    def spec_of(self, agent_id: str) -> AgentSpec:
        """The last spec the agent started from."""
        return [s for s in self.specs if s.agent_id == agent_id][-1]

    def conversation(self, agent_id: str) -> list[dict]:
        """The conversation the live agent keeps."""
        return list(self._agents[agent_id].history)

    async def start_agents(self, specs):
        specs = self._check_specs(specs)
        self.specs.extend(specs)
        if self.start_gate is not None:
            await self.start_gate.wait()
        refused = {}
        if not self.takes_history:
            refused = {
                s.agent_id: NotImplementedError(
                    "this engine starts no agent from initial_messages (D5)"
                )
                for s in specs
                if s.initial_messages
            }
        started = await super().start_agents([s for s in specs if s.agent_id not in refused])
        alive = sum(state is AgentState.ALIVE for state in self.agents.values())
        self.max_alive = max(self.max_alive, alive)
        return {**refused, **started}

    async def stop_agents(self, agent_ids=None, timeout=None):
        ids = list(self._agents) if agent_ids is None else list(agent_ids)
        self.stops.append((ids, timeout))
        await self._stop_gate()
        failures = await super().stop_agents(agent_ids, timeout)
        for agent_id in ids:
            if agent_id in self.refuse_stop:
                failures[agent_id] = RuntimeError("the engine would not stop it")
        return failures

    async def _turn(self, agent, task) -> None:
        prompt = task["prompt"]
        if self.end.get(prompt, 0) > 0:
            self.end[prompt] -= 1
            self._end_session(agent, task)
            return
        if self.quiet_end.get(prompt, 0) > 0:
            self.quiet_end[prompt] -= 1
            self._end_session(agent, task, flag=False)
            return
        if self.fail.get(prompt, 0) > 0:
            self.fail[prompt] -= 1
            try:
                agent_id = agent.spec.agent_id
                task["return_value"] = TurnResult(agent_id, agent.turns, None, "it broke")
                task["exception"] = TaskExecutionError(task["uid"], "the turn broke")
                self._callback_func(task, "FAILED")
            finally:
                agent.running = None
                self._run_next(agent)
            return
        await super()._turn(agent, task)

    def register_callback(self, func) -> None:
        def callback(task, state):
            if state == "DONE" and task.get("prompt") in self.no_usage:
                task["usage"] = None
            if state == "DONE" and task.get("prompt") in self.partial:
                task["usage"] = {**task["usage"], "partial": True}
            prompt = task.get("prompt")
            if state == "DONE" and self.end_done.get(prompt, 0) > 0:
                self.end_done[prompt] -= 1
                task["return_value"].session_ended = True
                self._agents[task["agent_id"]].state = AgentState.DEAD
            if state == "DONE" and isinstance(prompt, str):
                result = task["return_value"]
                asked = {"role": "user", "content": prompt}
                first = bool(result.new_messages) and result.new_messages[0] == asked
                if self.prompt_in_new and not first:
                    result.new_messages = [asked, *result.new_messages]
                elif first and not self.prompt_in_new:
                    result.new_messages = result.new_messages[1:]
            func(task, state)

        super().register_callback(callback)

    async def _stop_gate(self) -> None:
        if self.stop_gate is not None:
            await self.stop_gate.wait()

    def _end_session(self, agent, task, flag: bool = True) -> None:
        agent_id = agent.spec.agent_id
        agent.state = AgentState.DEAD
        task["return_value"] = TurnResult(
            agent_id, agent.turns, None, "the session ended", session_ended=flag
        )
        task["exception"] = TaskExecutionError(task["uid"], "the agent's session ended")
        self._callback_func(task, "FAILED")
        while agent.queue:
            self._fail(agent.queue.popleft(), "the agent's session ended")
        agent.running = None


def session_on(engine: Engine, tmp_path, **kwargs) -> Session:
    """A RHAPSODY session on the engine."""
    return Session([engine], work_dir=str(tmp_path), **kwargs)


async def settle() -> None:
    """Let the callbacks and tasks on their way run."""
    for _ in range(5):
        await asyncio.sleep(0)


TOOLS = "tools: "


def tools_prompt(*calls) -> str:
    """A prompt that makes ``ToolEngine``'s turn call tools: each call a
    ``(tool, arguments)`` pair, all at once."""
    return TOOLS + json.dumps([list(call) for call in calls])


class ToolEngine(Engine):
    """The tests' engine with tools over MCP, at the URLs of its agents' MCP
    servers. It is not Dragon's engine, whose agents keep an MCP client for
    each server and call their tools one after another: here a turn opens a
    client of its own, and calls its tools at once, unless ``one_by_one``.

    It takes specs with ``mcp_servers``, which the echo engine refuses (D5).
    A turn whose prompt is ``tools_prompt(...)`` calls those tools at once on
    the agent's first MCP server, over streamable HTTP with the server's
    token, and answers with their results, as JSON: one ``{"error": bool,
    "text": str}`` per call. Any other prompt is echoed.

    - ``cut[prompt] = k``: the next k turns with that prompt make their
      calls, wait for ``cut_gate`` (set by the test once the calls reached
      their tasks), then drop the calls and end the agent's session: the turn
      fails with ``session_ended``, as an engine whose worker died.
    - ``cut_open[prompt] = k`` does the same, but leaves the calls open, as
      an engine whose stop leaves its requests open: ``left_open`` keeps
      them, to await.
    - ``one_by_one[prompt] = k``: that prompt's turns make their calls one
      at a time, in order for its first k sends in this engine, then in the
      reverse order.
    - A tools turn whose calls take longer than its spec's ``turn_timeout``
      fails, as an engine that enforces it fails the turn, with the agent's
      session going on; its requests are left open, in ``left_open``.
    - ``hold(prompt)`` holds a tools turn once its calls have returned, and
      adds its ``(agent_id, prompt)`` to ``gated``: a test that stops a held
      turn waits for it there, since a stop that reaches the turn while the
      MCP client reads its answers may be taken by the client's task group
      for its own, and the turn then goes on.
    - ``answers``: each tools turn's results, in order.
    - ``servers``: each agent's MCP servers, from its last spec. A tools
      turn gives each call the server's ``timeout``, as Dragon's MCP client
      does; here a call that takes longer fails the turn (an engine might
      instead give the model an error).
    """

    def __init__(self, name: str = "agents", **kwargs) -> None:
        super().__init__(name, **kwargs)
        self.servers: dict[str, list] = {}
        self.cut: dict[str, int] = {}
        self.cut_gate = asyncio.Event()
        self.cut_open: dict[str, int] = {}
        self.left_open: list[asyncio.Future] = []
        self.one_by_one: dict[str, int] = {}
        self.tools_sends: dict[str, int] = {}
        self.answers: list[list[dict]] = []
        self.gated: set[tuple[str, str]] = set()

    async def start_agents(self, specs):
        specs = self._check_specs(specs)
        servers = {s.agent_id: list(s.mcp_servers) for s in specs}
        failures = await super().start_agents([dataclasses.replace(s, mcp_servers=[]) for s in specs])
        # The specs as given, with their servers.
        self.specs[-len(specs) :] = specs
        for agent_id, given in servers.items():
            if agent_id not in failures:
                self.servers[agent_id] = given
        return failures

    async def _turn(self, agent, task) -> None:
        prompt = task["prompt"]
        if not prompt.startswith(TOOLS):
            await super()._turn(agent, task)
            return
        calls = json.loads(prompt[len(TOOLS) :])
        agent_id = agent.spec.agent_id
        self.started.add((agent_id, prompt))
        sends = self.tools_sends[prompt] = self.tools_sends.get(prompt, 0) + 1
        try:
            if self.cut.get(prompt, 0) > 0 or self.cut_open.get(prompt, 0) > 0:
                left_open = self.cut_open.get(prompt, 0) > 0
                cuts = self.cut_open if left_open else self.cut
                cuts[prompt] -= 1
                made = asyncio.ensure_future(self.call_tools(agent_id, calls))
                await self.cut_gate.wait()
                if left_open:
                    self.left_open.append(made)
                else:
                    made.cancel()
                    await asyncio.gather(made, return_exceptions=True)
                self._end_session(agent, task)
                return
            made = asyncio.ensure_future(self._calls(agent_id, prompt, calls, sends))
            limit = agent.spec.turn_timeout
            try:
                done, _ = await asyncio.wait({made}, timeout=limit)
            except asyncio.CancelledError:
                made.cancel()
                raise
            if not done:  # the turn took too long: it fails, its requests left open
                self.left_open.append(made)
                self._fail(task, f"the turn took more than its turn_timeout, {limit} s")
                agent.running = None
                self._run_next(agent)
                return
            results = made.result()
            if prompt in self.gates:  # held once its calls have returned
                self.gated.add((agent_id, prompt))
                task_now = asyncio.current_task()
                if task_now is not None and task_now.cancelling():
                    raise asyncio.CancelledError  # a stop the MCP client swallowed
                await self.gates[prompt].wait()
        except asyncio.CancelledError:
            self._fail(task, "agent stopped")
            agent.running = None
            self._run_next(agent)
            return
        except Exception as exc:  # noqa: BLE001  # the turn fails with it
            self._fail(task, f"the tool calls failed: {exc!r}")
            agent.running = None
            self._run_next(agent)
            return
        self.answers.append(results)
        answer = json.dumps(results)
        new = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
        agent.history.extend(new)
        usage = {"prompt_tokens": len(agent.history), "output_tokens": 1, "cached_prompt_tokens": 0}
        usage.update(model_calls=1, partial=False)
        task["return_value"] = TurnResult(agent_id, agent.turns, answer, None, new, 0.0, usage)
        task["response"], task["usage"] = answer, usage
        agent.turns += 1
        self._callback_func(task, "DONE")
        agent.running = None
        self._run_next(agent)

    async def _calls(self, agent_id: str, prompt: str, calls, sends: int) -> list[dict]:
        if prompt not in self.one_by_one:
            return await self.call_tools(agent_id, calls)
        order = list(range(len(calls)))
        if sends > self.one_by_one[prompt]:
            order.reverse()
        server = self.servers[agent_id][0]
        got = {}
        for i in order:
            (got[i],) = await mcp_calls(server.url, server.token, [calls[i]], timeout=server.timeout)
        return [got[i] for i in range(len(calls))]

    async def call_tools(self, agent_id: str, calls) -> list[dict]:
        """Call each ``[tool, arguments]`` at once, through the agent's first
        MCP server, as its engine would, each within the server's
        ``timeout``."""
        server = self.servers[agent_id][0]
        return await mcp_calls(server.url, server.token, calls, timeout=server.timeout)


def _http(token: str | None) -> httpx2.AsyncClient:
    """An HTTP client for the MCP SDK's client, with ``token``, as the SDK
    makes its own (a long read timeout: a tool's answer may take a while)."""
    import httpx2

    headers = {} if token is None else {"Authorization": f"Bearer {token}"}
    return httpx2.AsyncClient(headers=headers, follow_redirects=True, timeout=httpx2.Timeout(30.0, read=300.0))


async def mcp_calls(
    url: str, token: str | None, calls, *, mode: str | None = None, timeout: float | None = None
) -> list[dict]:
    """Call each ``[tool, arguments]`` at once, at ``url`` over streamable
    HTTP, with ``token``: one ``{"error": bool, "text": str}`` per call.
    ``mode="legacy"`` makes the client use the initialize handshake, as an
    engine's MCP SDK 1.x client does. ``timeout``: the seconds each call
    may take."""
    from mcp import Client
    from mcp.client.streamable_http import streamable_http_client

    options: dict = {} if mode is None else {"mode": mode}
    if timeout is not None:
        options["read_timeout_seconds"] = timeout
    async with _http(token) as http:
        async with Client(streamable_http_client(url, http_client=http), **options) as client:
            results = await asyncio.gather(*(client.call_tool(name, args) for name, args in calls))
    return [{"error": bool(r.is_error), "text": getattr(r.content[0], "text", None)} for r in results]


async def mcp_tools(url: str, token: str) -> list:
    """The tools the MCP server at ``url`` lists."""
    from mcp import Client
    from mcp.client.streamable_http import streamable_http_client

    async with _http(token) as http:
        async with Client(streamable_http_client(url, http_client=http)) as client:
            return list((await client.list_tools()).tools)
