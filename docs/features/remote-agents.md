# Remote agents

!!! warning "Experimental"
    `flowgentic.remote` follows RHAPSODY's agent contract, which no RHAPSODY
    release has yet. Its interface may change with the contract.

`flowgentic.remote` runs the agents of an [agent host](agent-host.md) in an
engine behind RHAPSODY's engine-neutral agent contract
(`rhapsody.backends.agents`), such as Dragon's agents
(`dragon.ai.agent.batch`). The engine runs each agent's model calls and tool
calls, and keeps its conversation while it lives. Flowgentic owns the agent:
its id, its conversation, and its place in a [campaign](campaigns.md).

`RemoteRunner(session, spec)` is the host's runner. For each agent it:

- builds the agent's `AgentSpec` with `spec(agent)`, and starts the agent on
  the session's agent backend;
- sends each turn as one `AITask(agent_id=...)` through the RHAPSODY
  `Session`, one turn of an agent at a time;
- keeps the agent's turns in a store, after each turn;
- starts the agent again from its conversation when its session ends;
- stops the agent when it ends, however it ends.

## Install

Install RHAPSODY with its agent contract beside Flowgentic, at the commit
Flowgentic is tested with, from `requirements-rhapsody-agents.txt` in
Flowgentic's repository:

```bash
pip install "flowgentic[rhapsody]" -r requirements-rhapsody-agents.txt
```

`flowgentic.remote` imports without RHAPSODY. Making a `RemoteRunner` without
the contract raises a `ModuleNotFoundError` that says how to install it.
The [tool bridge](#flowgentics-tools-the-tool-bridge) needs the `mcp` extra
too: `pip install "flowgentic[rhapsody,mcp]" -r requirements-rhapsody-agents.txt`.

## Running agents

```python
from rhapsody import Session
from rhapsody.backends.agents import AgentSpec
from rhapsody.testing.echo_agent import EchoAgentBackend  # an engine for tests

from flowgentic.host import Agent, AgentHost
from flowgentic.remote import RemoteRunner

session = Session([EchoAgentBackend()])


def spec(agent):
    return AgentSpec(agent_id=agent.id, role="You screen materials.")


def then(agent_id, record):
    return "Now rank them." if record.n == 0 else None


runner = RemoteRunner(session, spec, then=then)
outputs = {}
report = await AgentHost(
    runner,
    max_live_agents=1000,
    on_done=lambda result, output: outputs.__setitem__(result.id, output),
).run([Agent(f"agent-{i}", f"Screen batch {i}.") for i in range(10_000)])
await runner.aclose()
await session.close()
```

- **The agent's input** is its first turn's prompt: a string, or a list that
  holds one user message.
- **`then(agent_id, record)`** gives the next turn's prompt after the turn
  `record`, or `None` to end the agent. It may be a coroutine function.
  Without it, each agent runs one turn. `max_turns` (20) bounds an agent's
  turns over every process.
- **`spec(agent)`** returns the agent's `AgentSpec`, whose `agent_id` is
  `agent.id`. It may be a coroutine function, and is called at each start of
  the agent. Settings only one engine has, such as `DragonAgentOptions` in
  `AgentSpec.options`, pass through as given.
- **The output** of a finished agent is a `RemoteOutput`: the last turn's
  `answer`, and its `turns`, each a `TurnRecord` with its input, answer,
  `new_messages` and usage. `RemoteOutput.messages` is the conversation, in
  the form `AgentSpec.initial_messages` takes.
- **The host's `max_live_agents`** caps the live agents, and with them the
  engine's open sessions: an agent holds its slot until the engine has
  stopped it.
- **Several runners**, each with its own spec factory, may share one
  `Session`. Runners that share a store need a `key_prefix` each.

## Keys and uids

A turn's key, `<token>/<n>`, is the same for every send of the turn, in every
process that resumes the agent. `n` counts the agent's turns from 0. The token
is taken when the agent starts afresh: the campaign's
(`Campaign.take_token`) in a campaign, else the runner's own. A send's uid is
`flowgentic.turn/<key>`, with `_r<k>` for the k-th send again of the turn
through the same `Session`: after a restart, or when the agent runs again in
this process, as one resubmitted after it left a host. A RHAPSODY `Session`
attaches a task to the earlier task with its uid, while it keeps that task,
and gives it that task's outcome; a send again must run, since the agent it
goes to started again from a conversation without that turn. In another
process, through another `Session`, the first send of a turn has its key's
uid again.

## The store and campaigns

After each turn that ends DONE, unless it suspended, the agent's state goes
to the store, with one put: its token, its turns and its restarts. The store
is a `MemoryStore` by default. In a campaign, give the runner the campaign's
store (`store=campaign.store`), so that an agent's state outlives its
process:

- An agent that leaves its process (`host.stop(leave=True)`) keeps its
  state, even if it had ended while its stop waited. The next process starts
  it from its conversation, and sends the turn that was in flight again, with
  its key; or, if `then` gives `None` after its last turn, ends it with no
  turn sent.
- An agent that finishes or is cancelled has its state deleted, once the
  host has recorded its end.
- An agent that fails keeps its state, to debug or retry it, unless
  `keep_failed=False`.
- A put that fails makes the agent leave, whatever `keep_failed`, to resume
  from the last turn saved.
- A saved state of a version this runner does not read fails its agent, and
  stays in the store.

Out of a campaign, a failed agent's state is deleted too.

## Restarts

A turn that failed as its session ended (`TurnResult.session_ended`, or an
agent the backend reports DEAD) makes the runner stop the agent, start it
again from its conversation, and send the turn again, up to `max_restarts`
times in a run (3). A turn that ended DONE and ended its session is kept: the
agent starts again before its next turn, if `then` gives one, and that counts
as a restart too. The conversation is the spec's `initial_messages`, then each turn's
input and `new_messages`. `rebuild(history)`, given, returns the conversation
to start from instead, as a summary of it.

An engine that cannot start an agent from a history refuses it (the
contract's D5), as Dragon's does until its `AgentSpec` takes one. The agent
then fails with `SessionEnded`, unless its session ended in its first turn,
which needs no history.

## Usage and model calls

Each turn's usage (`task["usage"]`, as RHAPSODY's `USAGE_KEYS`) goes in its
record and in `stats()`'s sums. Its `model_calls` are added to the host's
count of the agent's model requests (`AgentResult.model_calls`), after the
turn. A campaign's bound on them (`max_model_calls`) is checked before each
turn, so one turn can go past it. A turn the engine ran with no usage, or a
partial one, is counted in `usage_partial`.

## Cancel, leave and close

A cancelled agent, or one that leaves, is stopped at once
(`stop_agents(..., timeout=0)`): an engine may not cancel a turn that runs
(the contract's D6), so the runner does not wait for it. An agent that ends by
itself is stopped with `stop_timeout` (30 s), and holds its slot until the
engine has stopped it. `await runner.aclose()` waits for the stops on their
way, and stops any agent still live; a stop still on its way after its
`timeout` is in `stats()`'s `unstopped`. A new start of an agent id waits for
its earlier stop.

## What it reports

`on_turn(event)` is called once per send, as it ends, with a `TurnEvent`: its
key, uid, state, the engine's `TurnResult`, the record of a DONE turn, the
usage, and whether the session ended. Each send is also a `flowgentic.turn`
span, with the turn's key, the send's uid and its usage.

`runner.stats()` counts the agents started, not started, stopped and not
stopped (`unstopped`, by id, with why); the turns sent, done and failed; the
sessions that ended, the restarts and the sends again; the turns' usage; and
the store's calls.

The errors that end an agent are `AgentNotStarted` (the spec factory raised,
the spec named another agent, or the backend refused the agent),
`TurnFailed` (a turn failed and the agent's session goes on), `SessionEnded`
and `TurnLimitExceeded`.

## Flowgentic's tools: the tool bridge

An engine runs inside its turn the tool calls it does not suspend on
(Dragon runs them all), and reaches tools over MCP. `ToolBridge` serves a
`ToolRuntime`'s tools to the runner's agents over MCP, from the runner's
process: task tools, which run as tasks of the runtime's session or engine;
MCP tools, through its tool service; and inline tools, in this process.

```python
from flowgentic.remote import RemoteRunner, ToolBridge
from flowgentic.tools import ToolRuntime, task_tool

runtime = ToolRuntime(tasks)  # the RHAPSODY session that runs the task tools
TURN = 3600.0  # seconds: the longest turn, its tasks included


def spec(agent):
    return AgentSpec(
        agent_id=agent.id,
        role="You screen materials.",
        turn_timeout=TURN,
        mcp_servers=[bridge.server(agent.id, alias="lab", timeout=TURN)],
    )


runner = RemoteRunner(session, spec, then=then)
bridge = ToolBridge(
    runtime,
    [task_tool(simulate), note],  # a task tool and an inline tool
    runner=runner,
    host="10.0.0.12",  # this machine's address on the workers' network
)
async with bridge:
    report = await AgentHost(runner, max_live_agents=1000).run(agents)
    await runner.aclose()
```

- **One URL per agent.** An MCP call does not name its agent, so each agent
  has a URL of its own, `http://<advertise>:<port>/agents/<agent id>/mcp`,
  with the id URL-quoted (`bridge.url(agent_id)`).
  `bridge.server(agent_id)` is RHAPSODY's `MCPServer` with that URL and the
  bridge's token, for the agent's `AgentSpec.mcp_servers`. `advertise` names
  the bridge's host in the URLs: by default `host`, or the machine's name
  when `host` listens on every address. `port=0`, the default, takes a free
  port, known once the bridge serves.
  An engine that shares an MCP client among agents with the same server
  cannot share it here: a worker keeps a client for each agent it runs.
  Dragon's keeps each client until the worker's last agent ends, and bounds
  the calls each agent makes at once, not those of all its agents. Only the
  agents with a turn in flight make calls, so the host's `max_live_agents`,
  times the calls each may make at once, bounds the calls the bridge serves.
- **As the agent.** Each call runs as the agent of its URL, in the context
  of its turn in flight: `current_agent()` is the agent, the tasks it asks
  for are the agent's, and its spans are children of the turn's
  `flowgentic.turn` span. A call for an agent with no turn in flight is
  refused.
- **Keys.** A call is keyed by its agent, its turn's key and an id,
  `<epoch>.<n>` in a campaign (the runtime's, or the host's), else
  `<process>.<n>` with a token of this process, so that no two processes
  share a key (`ToolRuntime.key`); n numbers the turn's calls in the
  process, across its sends and its agent's runs. A turn sent again, after
  its agent's session ended or in a later run, makes its calls again: a
  task or MCP call with the tool and the arguments of an earlier send's call
  takes that call's id, and so its task, running or ended, or the tool
  service's answer, rather than run again. In a campaign's later process, a
  task call takes the outcome a task of the same tool and arguments had in
  an earlier process, as `LoopRunner`'s model calls made again do
  (`ToolRuntime.recall_turn`). Each earlier call answers one call of a send
  at most, but for a call made again in the same send: when the engine's
  client gives up on a call, as at its timeout, and the bridge sees its
  request go before the call returns, the model's call made again, with the
  same tool and arguments, takes the first one's task or answer. A client
  that gives up but keeps its request open leaves the first call running,
  and its call made again runs again.
- **Inline tools run again.** An inline call has no task to take: a turn
  sent again runs its inline calls again, as does a call made again after
  its client gave up. Make an inline tool safe to run twice, or make it a
  task tool. A sync inline tool runs on the bridge's threads, `min(32,
  CPUs + 4)` of them, as `LoopRunner`'s do; a call cancelled while it runs
  returns at once, but its thread is busy until the tool returns.
- **What the bridge keeps.** A turn's calls stay in the process while a run
  of its agent may send the turn again: until the turn ends, or the run
  ends for good. An agent that leaves, or fails with its state kept, may run
  again in this process, even through another session or runner, so its
  turn in flight stays until a later run saves it or ends for good, or the
  process ends. What stays is small: the number of the turn's calls, each
  task and MCP call's id, tool and a digest of its arguments, and the keys
  of the campaign's kept tasks they took. No argument and no tool's value.
- **Errors go to the model.** A tool that raises, arguments its schema
  refuses, a tool that does not exist, a failed task or MCP call: each
  returns an MCP result with `isError`, and the turn goes on. A runtime set
  up wrong cannot fail an agent whose turn runs in an engine: its calls
  return an error too, logged, and counted in `stats()`'s `setup_errors`.
- **A task tool holds its call** until its task ends, since the call comes
  over MCP from inside the agent's turn and the bridge cannot suspend that
  turn. The turn's clock runs meanwhile: give the agent's
  `AgentSpec.turn_timeout` (600 s by default) room for its longest tasks,
  and give its `MCPServer` the same timeout:
  `bridge.server(agent.id, timeout=...)`. RHAPSODY documents
  `MCPServer.timeout` as one connection attempt's, but an engine may apply
  it to every request, tool calls included, as Dragon's does: a timeout
  shorter than a task cuts its call short. `server()` gives the bridge's
  `server_timeout`, 600 s by default (as `turn_timeout`'s), unless told
  otherwise; RHAPSODY's own default is 5 s. A `timeout` of `None` means
  that default, not "no limit" as for `turn_timeout`: for a turn with no
  limit, give a bound longer than any of its tasks. An engine may wait up
  to `max_retries` times the timeout to report a bridge it cannot reach, so
  check `advertise` first, or lower `max_retries`.
  A task tool's `suspend` is ignored: its call holds as any other's, and the
  agent keeps its engine's slot while it waits.
  A call whose send ends first, as when the turn times out or the agent
  stops, is cancelled: its task runs on if it was admitted, and a send of
  the turn again takes it. Agent tools are refused, and an inline tool that
  raises `Interrupt` returns an error: a turn in an engine can wait for
  neither.
- **Idle connections.** The bridge keeps a connection with no request in
  flight open `keep_alive` seconds, 75 by default, so that its clients
  close their idle connections first. The MCP SDK's client keeps one 5 s
  (httpx2's `keepalive_expiry`), as uvicorn, which serves the bridge, does
  by default: with both at 5 s, a call sent as they time out can go out on
  a connection the server is closing. The client fails the call, and with
  the MCP SDK 2.3 its whole session; an engine that keeps one client for
  each agent and does not replace a dead one, as Dragon's, leaves that
  agent without its tools for the rest of its run. Give a longer
  `keep_alive` to an engine whose client keeps an idle connection longer
  than 75 s, as clients outside Python may.
  Each connection the bridge keeps holds one of the process's open files,
  and a client closes its idle ones only at its next request, or never. A
  client opens a connection for each call it has in flight, so the bridge
  holds about one for each call an agent had in flight at once in the last
  `keep_alive` seconds: 1,000 agents whose turns run 4 tool calls at once
  leave about 4,000 open. Give the process an open-file limit above the
  agents it serves times their parallel tool calls (`ulimit -n`), such as
  its hard limit. A longer `keep_alive` holds them longer: 600 s, eight
  times as long.
  An MCP server of your own, which agents or the tool service call, needs
  the same: with uvicorn, `timeout_keep_alive=75`.
- **Security.** Every request needs the bridge's bearer token, made fresh
  for each bridge (`bridge.token`); others get HTTP 401. The bridge serves
  plain HTTP, so the token crosses the network in the clear: listen on an
  address only the engine's workers reach, on a network you trust.
- **Stop.** `await bridge.stop()`, or the end of `async with`, answers the
  calls in flight with an error, within `stop_timeout` (5 s), and stops
  serving, closing its idle connections at once. Their tasks run on.

`bridge.stats()` counts the calls: those that returned a result and those
that returned an error, those refused, by kind, the task and MCP calls that
took an earlier call (an earlier send's, or one of the same send whose
request went) or a campaign's kept outcome, the setup errors, the requests
without the token, and the calls whose request went before they returned,
as when the engine's client gave up on them or its worker died.

## Not yet

- A turn that suspends on tool calls for the owner to run (the contract's
  D3) fails its agent: the runner does not run such calls yet. RHAPSODY's
  Dragon backend never suspends a turn.
- An agent in an engine calls no other agent through Flowgentic: the tool
  bridge refuses agent tools.
