"""Flowgentic agents over A2A, through a2a-hpc.

a2a-hpc makes many agents reachable over A2A: endpoints, routing, load
shedding, security, retention of ended tasks. This package is how Flowgentic
uses it, on both sides of a call:

- **Being called.** ``FlowgenticAgents(host)`` is an a2a-hpc ``Agents``: an
  endpoint gives it each message for the agents it serves, and it runs the
  message as an agent of ``host``, a Flowgentic ``AgentHost``, in a group of
  slots of its own if the host has one. The run learns of its call from
  ``flowgentic.tools.Incoming``: its caller, hop count, deadline, trace,
  conversation and key. So its own calls carry one hop more and at most its
  time left, its ``invoke_agent`` span joins its caller's trace, and its
  ``AgentResult`` names its caller. A2A's CancelTask cancels the run and the
  calls it has out. With a ``Conversations`` registry, a message goes on with
  its conversation, A2A's context id.
- **Calling.** ``A2AAgents(client)`` is the transport of Flowgentic's agent
  tools (``flowgentic.tools.agent_tool``, ``ToolRuntime(agents=...)``) over
  a2a-hpc's ``AgentClient``. A call's key is the A2A message's id, its
  conversation the context id, and its caller, hop count and trace go in
  a2a-hpc's ``CallMeta``; its deadline goes as the seconds it has left.

Flowgentic owns the values and the rules: deadlines, hop counts and their
limit, and when a call is given up. a2a-hpc owns how a call travels: this
package writes and reads a call's metadata only through ``CallMeta``, and
imports a2a-hpc's stable API, ``a2a_hpc.api``, and nothing else of a2a-hpc or
of the a2a-sdk under it. The SDK's objects that a2a-hpc hands over, a request's
message, a task and a task's updater, are used as they are.

The application builds a2a-hpc's client and endpoints, with their table,
certificates and token, and hands them in: this package never builds them.
Being called, as a population of a campaign serves its agents::

    from a2a_hpc.api import Endpoint
    from flowgentic.a2a import FlowgenticAgents
    from flowgentic.host import AgentHost, Stagger

    serving = AgentHost(runner, max_live_agents=5_000, stagger=None)
    agents = FlowgenticAgents(serving, accepts=lambda agent_id: ...)
    async with Endpoint(settings, agents=agents):  # starts and drains the host
        ...

Calling, from any Flowgentic agent of the process::

    from a2a_hpc.api import AgentClient
    from flowgentic.a2a import A2AAgents
    from flowgentic.tools import ToolRuntime, agent_tool

    async with AgentClient(table, settings.client, security) as client:
        runtime = ToolRuntime(engine, agents=A2AAgents(client), max_hops=8)
        runner = LoopRunner(
            fleet,
            [agent_tool(suspend=True, deadline_s=600)],
            runtime=runtime,
            store=store,
        )

a2a-hpc is not on PyPI yet, so this package's extra is not declared: install
a2a-hpc at the commit Flowgentic is tested with, from ``requirements-a2a.txt``
in Flowgentic's repository. Its 0.1 minor is required: within a minor, its API
only grows. a2a-hpc is imported when ``A2AAgents`` or ``FlowgenticAgents`` is
made, not with this package, since it imports the a2a-sdk, gRPC and uvicorn.
"""

from __future__ import annotations

from flowgentic.a2a.adapter import (
	BUSY,
	DEADLINE_PASSED,
	FlowgenticAgents,
	message_input,
	message_text,
	run_id,
)
from flowgentic.a2a.transport import A2AAgents

__all__ = [
	"BUSY",
	"DEADLINE_PASSED",
	"A2AAgents",
	"FlowgenticAgents",
	"message_input",
	"message_text",
	"run_id",
]
