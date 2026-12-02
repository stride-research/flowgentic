# Front door

A scientist works in a harness: Claude Code, or another client that speaks
the Model Context Protocol (MCP). They tell their agent what they want. With
Flowgentic's front door, that agent can start a campaign of Flowgentic agents,
see what they are doing, steer them, and bring their questions back to the
scientist. `flowgentic.door.Door` is the campaign's MCP server.

```python
from flowgentic.door import Door, request_approval
from flowgentic.host import AgentHost
from flowgentic.loop import LoopRunner

runner = LoopRunner(model, [simulate, request_approval], system_prompt=SYSTEM)
door = Door(AgentHost(runner, max_live_agents=4), name="screening")
await door.run_stdio()   # serves until the harness closes stdin
```

`flowgentic.door` needs the `mcp` extra (or `agents`, which includes it).
A door serves the agents of one `AgentHost` whose runner is a `LoopRunner`.

## What the harness sees

The server exposes the campaign's verbs and nothing else: no shell, no job
submission, no code from the harness. What the harness sends is text and
numbers: inputs, messages, decisions and limits. The inputs and messages
become the agents' prompts, though, and the agents choose their tools from
them: see [What a harness can do](#what-a-harness-can-do).

| Tool | What it does |
| --- | --- |
| `start_agents(inputs, id_prefix)` | Starts one agent for each input; returns their ids. At most `max_agents` agents in all (`Door(..., max_agents=1_000)` by default). |
| `status()` | Agents by outcome (running, waiting for a human, done, failed, cancelled) and by what they do now (queued, working, waiting, model request); the slots, as `AgentHost.slots()` reads them, with the ceiling; the escalations that wait; the last event's number. |
| `get_agent(agent_id)` | One agent: its answer or error, its escalations and their decisions, the messages it was sent. |
| `message_agent(agent_id, text)` | Steers an agent. A running agent reads the message before its next model call. One that finished goes on from its history with it. One that failed, or was cancelled, starts again from its input or its last decision, and calls its tools again; the result says which. At most 100 messages for each agent. |
| `set_limits(max_live_agents)` | Changes how many agents run at once, up to a ceiling the campaign's author sets in code (`Door(..., max_live_agents_ceiling=8)`). |
| `decide(escalation_id, approve, note)` | Approves or denies an escalation. The agent goes on with the decision, and the note, as its question's answer. |
| `wait_events(after, timeout_s)` | The campaign's events after number `after`, waiting up to `timeout_s` (at most 300 s) for the next one. |

Resources: `flowgentic://campaign/status`, `flowgentic://campaign/escalations`,
`flowgentic://campaign/events`, and `flowgentic://campaign/agents/{agent_id}`.
When an event changes one, the door publishes an update to the clients that
listen for it (`subscriptions/listen`, MCP 2026-07-28). The prompt
`drive_campaign`, and the server's instructions, tell the harness's model how
to drive the campaign: wait on events rather than poll, show escalations word
for word, and never decide one without the user.

## Escalations

An agent asks a human with an inline tool that raises
`flowgentic.loop.Interrupt`. `request_approval(action, reason)` is one: the
agent says what it wants to do and why. The host ends the agent as
interrupted, so it holds no slot while a human thinks. The door records an
escalation, named `<agent>:<model calls>:<call id>` (for example
`agent-1:2:call-request_approval`): the model calls are all the agent's,
in all its runs, failed ones included. It publishes the change. Once the
user decides, the door starts the agent again from its history, with
"Approved by the user." or "Denied by the user.", and the note, as the tool's
result. An agent that asked several questions in one reply goes on once all
of them are decided.

The human gate is the harness's own, and only as strong as its settings.
Claude Code asks before each MCP tool call that its settings do not allow, so
leave `decide` out of your allowed tools: each decision is then your click,
not the model's choice. Leave `start_agents` and `message_agent` out too:
they spend what the agents' tools spend. A rule that allows the whole server
(`mcp__flowgentic-demo`), or a mode that skips permission prompts, lets the
model decide alone. The door cannot tell: it records every decision as the
harness's.

## Steering, events and provenance

The door gives the runner its inbox (`LoopRunner(inbox=...)`): a message to a
running agent joins its history before its next model call. A message the
agent finished before reading makes it go on. A run that fails keeps no
history, so the messages it read go back to its inbox, for its next run.
One runner takes one door.

When an agent should go on, after a message or a decision, and the host's
queue is full (`max_queued`), it waits in the door, queued, and goes on when
an agent ends or the cap rises. The message or the decision is kept, and
read once.

Every start, end, escalation, decision, message and change of limits is an
event: its number (`seq`), its time (`at`), its `kind`, its `actor`, its
`agent`, and a `detail` of its own. The actor is `harness` for what came
through the door, `campaign` for what the agents did. `wait_events` reads
this log; it never asks the batch scheduler anything.

## Where it runs

The door runs in the campaign's own process, and the harness starts that
process as a local MCP server over stdio. The campaign lives in memory: it
ends when the harness closes the server, and a door refuses a host with a
durable campaign ([Campaigns](campaigns.md)) for now. Run it where the
campaign may run.
On a cluster's login node, that means light campaigns only: facilities keep
login nodes for light work.

The door holds no credentials. The campaign runs as you, and its model and
service credentials stay in its own environment.

## What a harness can do

Through the door, a harness steers this campaign and nothing else, within
the bounds its author set in code: `max_agents`; `max_model_calls`, for each
agent across all its runs (the runner's `max_model_calls` by default, since a
runner counts each run's from 0); the ceiling on live agents; and the host's
`max_queued`, which bounds the agents waiting for a slot. Set them for what
the campaign may spend. Within those bounds, the inputs and messages a
harness sends are the agents' prompts: they decide which tools the agents
call, HPC tasks included, and a message to an agent that failed makes it call
its tools again. A harness whose model is misled, by a document it read, say,
can spend the campaign's allocation that way. Read what it sends, as you read
its other tool calls.

Trust runs the other way too. What the agents say reaches the harness's
model: their requests, answers and errors. An agent that read a hostile
document can ask the harness's model to start or message agents, or to
approve its request. The door bounds the inputs, messages and notes a
harness sends (100,000 characters) and the requests it shows (10,000
characters of JSON), but it cannot judge them: that is the harness's
permission prompt, and you.

## Demo: Claude Code drives a screening campaign

`examples/campaign-door/campaign.py` is a small campaign: each agent screens
one target with a simulation, and asks approval before a full study, which
would cost 16 nodes for 12 hours. Its model is scripted, so it needs no model
server; set `FLOWGENTIC_MODEL` and `FLOWGENTIC_BASE_URL` to use an
OpenAI-compatible one.

Add it to Claude Code, from the repository's root:

```bash
claude mcp add flowgentic-demo -- uv run --directory "$PWD" --extra mcp python examples/campaign-door/campaign.py
```

Then, in Claude Code, ask for a campaign. In this session, Claude called
`start_agents` with the three targets (it chose the prefix `target`), then
`wait_events` twice, rather than polling `status`, and `get_agent` for each
agent:

> **You:** Use the flowgentic-demo campaign. Start one agent per target:
> LiFePO4, NaCl and MgB2. Wait until each has either finished or escalated to
> me, then tell me the results and show me any escalation word for word.
>
> **Claude:** All three agents have stopped. LiFePO4 (target-0) finished:
> "LiFePO4 scored 0.38: below 0.5, no full study." NaCl (target-1) escalated,
> waiting on you: action "run the full study of NaCl on 16 nodes for 12
> hours", reason "its screening score is 0.86". MgB2 (target-2) escalated,
> waiting on you: action "run the full study of MgB2 on 16 nodes for 12
> hours", reason "its screening score is 0.8". Let me know how you want to
> decide, and I'll submit them via `decide`.
>
> **You:** Approve the NaCl escalation with the note 'use 8 nodes, not 16'.
> Deny the other one: 'not this quarter'. Then wait for both agents to finish
> and give me the final answers.
>
> **Claude:** All three targets are done. NaCl: approved with your note, "the
> full study goes ahead (Approved by the user. use 8 nodes, not 16)". MgB2:
> denied with your note, "no full study (Denied by the user. not this
> quarter)".

For the second turn Claude called `decide` on
`target-1:2:call-request_approval` and `target-2:2:call-request_approval`,
with your words as the notes, then `wait_events` and `get_agent`. That session
allowed `decide` up front, as the second message was the user's decision;
interactive Claude Code asks you before each `decide`, unless you allowed it.

## What comes next

The door is the first part of a campaign that outlives the harness and the
batch job: a campaign record that keeps agents, escalations and events across
allocations, a thin door that attaches to a campaign running in a batch job,
decisions asked of the user directly through the harness (MCP elicitation),
and LangGraph agents.
