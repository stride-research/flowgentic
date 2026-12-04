# Agents over A2A

`flowgentic.a2a` runs Flowgentic's agent calls over
[A2A](https://a2a-protocol.org/) through
[a2a-hpc](https://github.com/radical-collaboration/a2a-hpc), which makes many
agents reachable over A2A on HPC machines: endpoints, routing, load shedding,
security, and retention of ended tasks. It works on both sides of a call:

- **Calling.** `A2AAgents(client)` is the transport of
  [agent tools](tools.md#calls-to-other-agents) over a2a-hpc's
  `AgentClient`.
- **Being called.** `FlowgenticAgents(host)` serves the agents of an
  [agent host](agent-host.md) at an a2a-hpc endpoint.

Flowgentic owns the values and the rules: deadlines, hop counts and their
limit, and when a call is given up. a2a-hpc owns how a call travels. The
package imports only a2a-hpc's stable API, `a2a_hpc.api`, and nothing else of
a2a-hpc or of the a2a-sdk under it. It reads and writes a call's metadata only
through a2a-hpc's `CallMeta`. The application builds a2a-hpc's client and
endpoints, with their table, certificates and token, and hands them in: the
package never builds them.

## Install

a2a-hpc is not on PyPI yet, so Flowgentic declares no `a2a` extra yet. Install
a2a-hpc beside Flowgentic, at the commit Flowgentic is tested with, from
`requirements-a2a.txt` in Flowgentic's repository:

```bash
pip install "flowgentic[agents]" -r requirements-a2a.txt
```

a2a-hpc's 0.1 minor is required: within a minor, its API only grows.
`flowgentic.a2a` imports without a2a-hpc, and imports it when `A2AAgents` or
`FlowgenticAgents` is made, since a2a-hpc imports the a2a-sdk, gRPC and
uvicorn.

## Calling: `A2AAgents`

```python
from a2a_hpc.api import AgentClient
from flowgentic.a2a import A2AAgents
from flowgentic.loop import LoopRunner
from flowgentic.tools import ToolRuntime, agent_tool

async with AgentClient(table, settings.client, security) as client:
    runtime = ToolRuntime(agents=A2AAgents(client), max_hops=8)
    runner = LoopRunner(fleet, [agent_tool(suspend=True, deadline_s=600)],
                        runtime=runtime, store=store)
    ...
```

- **The key is the message's id.** A call sent again with its key, as after a
  crash between the send and the save of its task id, gets the task the
  endpoint has for it, whatever its state, while the endpoint retains it: it
  never runs twice. A call given up, or refused as busy, is never sent again
  under its key: a retry is a new call.
- **The conversation is the context id.** A call sends the conversation it
  names as the message's context id. A2A gives every task a context id,
  whether or not the agent keeps a conversation under it, so a reply names
  its task's context id only with `A2AAgents(client, conversations=True)`:
  set it when the agents called keep conversations, as `FlowgenticAgents`
  with a registry does. The caller sends that id with its next message to go
  on. Without it, a reply names no conversation, as from a callee that keeps
  none, and an agent tool tells its model that a conversation it named was
  not kept.
- **What a call carries.** Its caller's run id, hop count and trace context go
  in `CallMeta`; its deadline, as the seconds it has left. A call with no
  deadline gets the client's `timeout_s`: a2a-hpc gives every call one.
- **`send` returns once the endpoint has the task**, with its id, which a
  suspended caller saves. The call goes on in the background, waiting for its
  reply by a2a-hpc's push. A resubmission to an endpoint that restarted gives
  the call a new task id: the latest is kept, and the reply names it.
- **A dropped wait never cancels the callee.** Calls are sent with
  `cancel_on_give_up=False`: a caller that suspends, a host that stops, or an
  event loop that ends leaves the callee's task running, for a resume to
  fetch. The runtime cancels the task when it gives the call up: the
  transport cancels the call's latest task too, if a resubmission gave it a
  new one, and any it gets after. A send given up before the endpoint had
  the task, at the call's deadline or with the run that sent it, cancels the
  task once its id comes, unless the call is sent again under its key
  meanwhile. Any other cancel of a send, as when the event loop ends or a
  run leaves its host, leaves the task to run on, and the call sent again
  under its key attaches to it.
- **A fetch in another process** asks the endpoint its task id names. A task
  the endpoint no longer keeps is `lost`, and is not sent again. An ended task
  gives its reply. A running one is sent again under its key, which attaches
  the process to it.

How a reply reads:

| The task, or the client | The reply |
|---|---|
| completed | `completed`, with its artifacts' text |
| input-required, auth-required | `input_required`, with what it asks |
| failed | `failed`; `timeout` when the callee gave up at the caller's deadline; `lost` when the run left its host to resume elsewhere |
| canceled | `canceled` |
| rejected | `busy` when the callee was full, else `rejected` |
| `EndpointBusy`: refused until the deadline | `busy`: nothing ran |
| `EndpointLost`: not reachable | `lost` |
| no reply before the deadline | `timeout` |
| an agent the table cannot place, or the endpoint does not serve | `rejected`: nothing ran |
| an error after the endpoint had the task, or an endpoint that answered without one | `failed`, with the task's id if any |
| a client not started | `ToolSetupError`: the calling agent fails |

## Being called: `FlowgenticAgents`

```python
from a2a_hpc.api import Endpoint
from flowgentic.a2a import FlowgenticAgents
from flowgentic.host import AgentHost

serving = AgentHost(runner, max_live_agents=5_000, groups={"called": 1_000},
                    count_suspended=False, stagger=None)
agents = FlowgenticAgents(serving, accepts=lambda agent_id: ..., group="called")
async with Endpoint(settings, agents=agents):  # starts and drains the host
    ...
```

Each message runs as an agent of the host, submitted with `host.submit`, under
the run id `<agent id>:<task id>:<message id>`, so two messages to one agent
run side by side. How the run ends becomes the task's state: done, a `reply`
artifact; interrupted, input-required with what it asks; failed, failed with
its error; cancelled, canceled.

- **Lineage.** The run starts in an `Incoming` made from the message: its
  caller, hop count, trace, deadline, the agent it named, its conversation
  and its key. Its own calls carry one hop more, the same trace and at most
  its time left. Its `AgentResult` names its caller, as calls made and calls
  served join on the key.
- **Groups.** `group="called"` submits the runs to the host's group of that
  name, so they never wait behind the host's other agents for a slot.
- **Giving up.** A2A's CancelTask cancels the run, and so does the caller's
  deadline. The run's own calls are given up first, so a cancel passes down a
  chain of calls. A run still waiting for a slot just before its caller's
  deadline never starts.
- **Busy.** A message whose group holds its cap, with the host's `max_queued`
  agents waiting, is rejected as busy at once: nothing ran. `pressure()`
  tells the endpoint's load shedding to refuse new messages before that, once
  `max_waiting` runs wait for a slot.
- **Conversations.** With `conversations=Conversations(runner, ...)`, made
  with the host's runner, a message is a turn of its conversation, the
  context id. An answer to a question the agent asked resumes the step that
  asked. A2A gives every message a context id, so one this side does not keep
  starts a new conversation under that id: a caller is not told that a
  conversation it went on with had expired, as it is in one process
  (`lost`). A message to a conversation whose turn runs is rejected as busy.
  The application closes the registry after the endpoint and the host have
  stopped.
- **The host.** The endpoint starts the host before it serves and drains it
  when it stops, unless `owns_host=False`: the application then starts and
  stops it. A host that tunes and freezes the garbage collector, as with
  Flowgentic's default `Collector()`, owns it (`owns_collector`), and the
  endpoint leaves the collector alone.
