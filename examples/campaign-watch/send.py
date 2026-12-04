"""Send a campaign commands, and read its log and its agents, from any
process that reaches its store:

    python send.py --campaign screen add a "fold" b "dock"
    python send.py --campaign screen message a "and then dock it"
    python send.py --campaign screen wake
    python send.py --campaign screen log
    python send.py --campaign screen agents
"""

from __future__ import annotations

import argparse
import asyncio
import getpass
import os
from pathlib import Path

from flowgentic.campaign import Campaign
from flowgentic.store import FileStore


async def main() -> None:
	parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
	parser.add_argument("--root", default=os.environ.get("FLOWGENTIC_ROOT"))
	parser.add_argument("--campaign", default="screen")
	parser.add_argument("what", choices=["add", "message", "wake", "log", "agents"])
	parser.add_argument("words", nargs="*")
	args = parser.parse_args()
	campaign = Campaign(FileStore(Path(args.root).expanduser()), args.campaign)
	actor = getpass.getuser()
	w = args.words
	if args.what == "add":
		agents = [{"id": i, "input": x} for i, x in zip(w[::2], w[1::2], strict=True)]
		print(await campaign.send("add", actor=actor, agents=agents))
	elif args.what == "message":
		print(await campaign.send("message", actor=actor, agent=w[0], text=w[1]))
	elif args.what == "wake":
		print(await campaign.send("wake", actor=actor))
	elif args.what == "log":
		for e in await campaign.log(0, 10_000):
			print(e.seq, e.epoch, e.kind, e.actor, e.agent or "", e.detail)
	else:
		for r in await campaign.agents():
			print(r.id, r.status, r.epoch, r.model_calls)
	campaign.close()


if __name__ == "__main__":
	asyncio.run(main())
