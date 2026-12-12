"""The first allocation of a campaign of LangGraph agents, in a process of
its own: its agents call a simulation that outlasts the allocation, and once
they all wait for it, the process says so and waits to be killed, as a batch
job at its time limit is, with no leave and nothing cleaned up. Each agent's
thread is in the campaign's store.

Usage: ``python campaign_graph_process.py <store directory> <agents>``."""

import asyncio
import sys

from _basics import FAST, count, thread_session, until
from _support import Scripted, calls_then_answer, react_graph
from langchain_core.messages import HumanMessage

from flowgentic.campaign import Campaign
from flowgentic.host import Agent, AgentHost, AgentState
from flowgentic.langgraph import GraphRunner, KeyValueSaver, bind_tools
from flowgentic.store import FileStore
from flowgentic.tools import ToolRuntime, task_tool


async def long_sim(x: float) -> dict:
    """A simulation that runs longer than its allocation."""
    await asyncio.sleep(3600)
    return {"y": 2 * x}


def note(text: str) -> str:
    """A note, run as a task that does not suspend the agent."""
    count("note")
    return f"noted {text}"


async def main(root: str, n: int) -> None:
    campaign = Campaign(FileStore(root), "killed")
    session = await thread_session()
    runtime = ToolRuntime(session, campaign=campaign)
    tools = bind_tools(runtime, [task_tool(long_sim, suspend=True), task_tool(note)])
    model = Scripted(script=calls_then_answer(("long_sim", {"x": 1.0}), ("note", {"text": "hi"})))
    graph = react_graph(model, tools, KeyValueSaver(campaign.store))
    host = AgentHost(GraphRunner(graph), stagger=FAST, campaign=campaign)
    await host.start()
    for i in range(n):
        host.submit(Agent(f"agent-{i}", {"messages": [HumanMessage("go")]}))
    # Each agent waits on its simulation once the record of its suspension is
    # in; one waiting on its note is in TOOL_WAIT too, but has no record yet.
    records = campaign.backend.keys
    await until(
        lambda: len(records(campaign.prefix + "agents/")) == n
        and host.states.counts()[AgentState.TOOL_WAIT] == n,
        30,
    )
    print("suspended", flush=True)
    await asyncio.sleep(3600)  # until killed


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], int(sys.argv[2])))
