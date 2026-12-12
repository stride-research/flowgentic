"""A screening campaign behind its front door: an MCP server that a harness,
such as Claude Code, starts over stdio, and drives.

Each agent screens one target: it runs a simulation, an inline tool that
stands in for an HPC task, and asks the user's approval before the full study.
The user answers through the harness. Run alone, the script serves the door on
stdin and stdout until they close:

    uv run --extra mcp python examples/campaign-door/campaign.py

Add it to Claude Code, from the repository's root:

    claude mcp add flowgentic-demo -- uv run --directory "$PWD" --extra mcp \
        python examples/campaign-door/campaign.py

By default the agents' model is scripted, so the demo needs no model server.
To use a real one, an OpenAI-compatible server such as vLLM or Ollama, set
``FLOWGENTIC_MODEL`` and ``FLOWGENTIC_BASE_URL`` (``OPENAI_API_KEY`` too if it
needs one). The campaign lives in this process: it ends when the harness
closes the server.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re

import flowgentic
from flowgentic.door import Door, request_approval
from flowgentic.fleet import HTTPTransport, Reply, ToolCall
from flowgentic.host import AgentHost
from flowgentic.loop import LoopRunner

SYSTEM = """\
You screen one target for a materials campaign. First run `simulate` on it. \
If its score is above 0.5, ask the user's approval with `request_approval` \
before the full study, which costs 16 nodes for 12 hours. Then answer in one \
sentence: the score, and whether the full study goes ahead. Read any message \
from the user and follow it."""

SIMULATION_S = float(os.environ.get("FLOWGENTIC_DEMO_SIMULATION_S", "3"))


async def simulate(target: str) -> dict:
	"""Run the screening simulation of a target; its score, from 0 to 1."""
	await asyncio.sleep(SIMULATION_S)  # stands in for an HPC task
	digest = hashlib.sha256(target.encode()).digest()
	return {"target": target, "score": round(digest[0] / 255, 2)}


class ScriptedModel:
	"""A model that follows SYSTEM by rule, for a demo without a model server."""

	model = "scripted"

	async def complete(
		self, messages: list[dict], tools: object = None, **kwargs: object
	) -> Reply:
		await asyncio.sleep(0.2)
		target = re.sub(r"^\W*(screen\W+)?", "", messages[1]["content"], flags=re.I)
		results = [m for m in messages if m["role"] == "tool"]
		last = messages[-1]
		if last["role"] == "user" and len(messages) > 2:
			return _say(f"{target}: noted, {last['content']}")
		if not results:
			return _call("simulate", {"target": target})
		if len(results) == 1:
			score = float(re.search(r'"score": ([\d.]+)', results[0]["content"])[1])
			if score <= 0.5:
				return _say(f"{target} scored {score}: below 0.5, no full study.")
			args = {
				"action": f"run the full study of {target} on 16 nodes for 12 hours",
				"reason": f"its screening score is {score}",
			}
			return _call("request_approval", args)
		decision = results[-1]["content"]
		go = decision.startswith("Approved")
		verdict = "the full study goes ahead" if go else "no full study"
		return _say(f"{target}: {verdict} ({decision})")


def _call(name: str, args: dict) -> Reply:
	return Reply(content="", tool_calls=(ToolCall(f"call-{name}", name, args),))


def _say(text: str) -> Reply:
	return Reply(content=text)


def model() -> object:
	name, url = (
		os.environ.get("FLOWGENTIC_MODEL"),
		os.environ.get("FLOWGENTIC_BASE_URL"),
	)
	if name and url:
		return HTTPTransport(
			name, base_url=url, api_key=os.environ.get("OPENAI_API_KEY")
		)
	return ScriptedModel()


async def main() -> None:
	# stdout carries the MCP messages: logs go to stderr.
	flowgentic.configure_logging(logging.WARNING)
	runner = LoopRunner(
		model(),
		[simulate, request_approval],
		system_prompt=SYSTEM,
		max_model_calls=10,
	)
	host = AgentHost(runner, max_live_agents=4)
	door = Door(host, name="screening", max_live_agents_ceiling=8)
	await door.run_stdio()


if __name__ == "__main__":
	asyncio.run(main())
