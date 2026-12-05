"""An engine for flowgentic.remote's tests: RHAPSODY's echo engine
(``rhapsody.testing.echo_agent``), with what a test needs of an engine.

RHAPSODY's agent contract is in no release yet: these tests need RHAPSODY at
the commit ``requirements-rhapsody-agents.txt`` pins. Without it they skip, as
in Flowgentic's main CI jobs; with ``FLOWGENTIC_RHAPSODY_AGENTS_REQUIRED=1``,
as in the CI job that installs it, they fail instead, so that they cannot pass
by skipping."""

from __future__ import annotations

import asyncio
import os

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

__all__ = ["AgentSpec", "AgentState", "Engine", "session_on"]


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
