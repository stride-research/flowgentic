"""A campaign's resume job: the program its batch script, ``job.sbatch``,
runs. It holds the campaign, resumes the agents that have not ended, applies
the commands sent meanwhile, and leaves when its agents are idle, or after
``--for`` seconds, for the next job to go on.

A demo, with the watcher (``flowgentic.campaign.watch``) and ``send.py``:

    export FLOWGENTIC_ROOT=~/campaigns FLOWGENTIC_PYTHON=$(which python)
    python examples/campaign-watch/send.py --campaign screen add a "fold" b "dock"
    python -m flowgentic.campaign.watch --root $FLOWGENTIC_ROOT --campaign screen \
        --once --sbatch-args "--partition=cpu" examples/campaign-watch/job.sbatch
    python examples/campaign-watch/send.py --campaign screen log

By default the agents' model is scripted, so the demo needs no model server.
To use a real one, an OpenAI-compatible server such as vLLM, set
``FLOWGENTIC_MODEL`` and ``FLOWGENTIC_BASE_URL``.
"""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path

from flowgentic.campaign import Campaign, Holder
from flowgentic.fleet import HTTPTransport, Reply
from flowgentic.host import AgentHost
from flowgentic.loop import LoopRunner
from flowgentic.store import FileStore

CALL_S = float(os.environ.get("FLOWGENTIC_DEMO_CALL_S", "1"))


class ScriptedModel:
	"""Answers with what the user said, for a demo without a model server."""

	model = "scripted"

	async def complete(
		self, messages: list[dict], tools: object = None, **kwargs: object
	) -> Reply:
		await asyncio.sleep(CALL_S)
		said = [m["content"] for m in messages if m["role"] == "user"]
		return Reply(content="done: " + " / ".join(said), finish_reason="stop")


def model() -> object:
	name = os.environ.get("FLOWGENTIC_MODEL")
	if not name:
		return ScriptedModel()
	return HTTPTransport(model=name, base_url=os.environ["FLOWGENTIC_BASE_URL"])


async def main() -> None:
	parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
	parser.add_argument("--root", default=os.environ.get("FLOWGENTIC_ROOT"))
	parser.add_argument(
		"--campaign", default=os.environ.get("FLOWGENTIC_CAMPAIGN", "screen")
	)
	parser.add_argument(
		"--for",
		dest="seconds",
		type=float,
		default=float(os.environ.get("FLOWGENTIC_DEMO_FOR", "0")) or None,
		help="seconds before the job leaves (FLOWGENTIC_DEMO_FOR)",
	)
	args = parser.parse_args()
	campaign = Campaign(FileStore(Path(args.root).expanduser()), args.campaign)
	runner = LoopRunner(model(), [], store=campaign.store)
	host = AgentHost(runner, campaign=campaign, max_live_agents=8)
	async with Holder(campaign, host) as holder:
		print(f"epoch {campaign.epoch}, job {os.environ.get('SLURM_JOB_ID')}")
		print("resumed:", await holder.resume_agents())
		try:
			await asyncio.wait_for(holder.idle(), args.seconds)
		except asyncio.TimeoutError:
			print("leaving: the next job goes on")
	for record in await campaign.agents():
		output = getattr(record.output, "messages", [{}])[-1].get("content")
		print(f"{record.id}: {record.status} {output or ''}")


if __name__ == "__main__":
	asyncio.run(main())
