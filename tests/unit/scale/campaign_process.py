"""The first allocation of a campaign, in a process of its own: its agents
call a simulation that outlasts the allocation, and once they all wait for
it, the process says so and waits to be killed, as a batch job at its time
limit is, with no leave and nothing cleaned up.

Usage: ``python campaign_process.py <store directory> <agents>``."""

import asyncio
import sys

from _basics import FAST, inputs, thread_session, transport, until

from flowgentic.campaign import Campaign
from flowgentic.host import AgentHost, AgentState
from flowgentic.loop import LoopRunner
from flowgentic.store import FileStore
from flowgentic.tools import ToolRuntime, task_tool


async def long_sim(x: float) -> dict:
    """A simulation that runs longer than its allocation."""
    await asyncio.sleep(3600)
    return {"y": 2 * x}


async def main(root: str, n: int) -> None:
    campaign = Campaign(FileStore(root), "killed")
    session = await thread_session()
    runtime = ToolRuntime(session, campaign=campaign)
    runner = LoopRunner(
        transport(("long_sim", {"x": 1.0})),
        [task_tool(long_sim, suspend=True)],
        runtime=runtime,
        store=campaign.store,
    )
    host = AgentHost(runner, stagger=FAST, campaign=campaign)
    await host.start()
    for agent in inputs(n):
        host.submit(agent)
    # The host counts an agent waiting once the record of its suspension is in.
    await until(lambda: host.states.counts()[AgentState.TOOL_WAIT] == n, 30)
    print("suspended", flush=True)
    await asyncio.sleep(3600)  # until killed


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], int(sys.argv[2])))
