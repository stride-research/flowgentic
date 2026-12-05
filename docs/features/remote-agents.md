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

After each turn that ends DONE, the agent's state goes to the store, with one
put: its token, its turns and its restarts. The store is a `MemoryStore` by
default. In a campaign, give the runner the campaign's store
(`store=campaign.store`), so that an agent's state outlives its process:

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

## Not yet

- A turn that suspends on tool calls for the owner to run, which RHAPSODY's
  contract reserves, fails its agent: the runner does not run them yet.
- An agent's tools run in the engine. Flowgentic's own tools, run for a
  remote agent, are not supported yet.
