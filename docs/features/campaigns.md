# Campaigns

A campaign runs for longer than its batch jobs. `flowgentic.campaign.Campaign`
keeps a small, durable record of a campaign's agents in a store that outlives
the process, the batch job and the allocation. An agent suspended in one
allocation resumes in the next from where it was, and a task that ended is
not run again.

```python
from flowgentic.campaign import Campaign
from flowgentic.host import AgentHost
from flowgentic.loop import LoopRunner
from flowgentic.store import FileStore
from flowgentic.tools import ToolRuntime, task_tool

campaign = Campaign(FileStore("/project/me/campaigns"), "screening")
runtime = ToolRuntime(session, campaign=campaign)
runner = LoopRunner(
    fleet,
    [task_tool(simulate, suspend=True)],
    runtime=runtime,
    store=campaign.store,  # where the runner keeps each agent's state
)
async with AgentHost(runner, campaign=campaign) as host:
    futures = [host.submit(agent) for agent in agents]
    await asyncio.wait(futures, timeout=time_left - 300)
    await host.stop(leave=True)  # the rest go on in the next allocation
```

The next allocation runs the same code. Each agent goes on from its record:

| The record says | What the host does |
| --- | --- |
| it ended (`done`, `failed`, `interrupted`, `cancelled`) | nothing runs; its future and `on_done` get the recorded result, with `recorded=True`, and output |
| anything else, and the runner holds its state | the runner resumes it from its state; its pending tasks that ended are found, and the others run again under the same keys |
| anything else, and no state | the runner starts it; an agent submitted with no input takes its recorded one |

The runner's state decides whether an agent resumes, not its record, which
can lag: a process killed after the runner saved an agent's state and before
the host wrote its record leaves a record one suspension behind. `LoopRunner`
and `GraphRunner` say whether they hold an agent's state (`saved`); a runner
without `saved` starts every agent that has not ended.

## LangGraph agents

A `GraphRunner` keeps each agent's state in its graph's checkpointer. Give it
one on the campaign's store, and its agents resume in the next allocation
from their threads:

```python
from flowgentic.langgraph import GraphRunner, KeyValueSaver, bind_tools

tools = bind_tools(runtime, [task_tool(simulate, suspend=True)])
graph = build_graph(model, tools).compile(checkpointer=KeyValueSaver(campaign.store))
async with AgentHost(GraphRunner(graph), campaign=campaign) as host:
    ...
```

The graph goes on from its last checkpoint, as LangGraph's own fault
tolerance does. A tool call that suspended runs again, under the same key:
from the same checkpoint, LangGraph gives a step's tasks the same ids. Its
task is looked up in the campaign first: one that ended is not run again,
and the tool returns its outcome without suspending; one that did not, as
one cancelled with its allocation, runs again under the same uid. Calls that
ended before the run stopped are not made again: LangGraph saved their
results with the checkpoint. An agent that left in the middle of a step goes
on from the last step it finished. A thread whose run finished, or stopped
on another interrupt, ends its agent as it did, without running: the
process before ended it, but its record lost the end. But one stopped on
questions (`interrupt()` in a tool or a node) that `answer` commands have
decided goes on from that thread, its questions answered (see the commands
below). One whose run failed runs its failed step again.

LangGraph gives a task's resume values to its interrupts by their order. A
`ToolNode` runs all of a reply's calls as one task: when one call suspends
the agent, the others go on running, and a value can reach a call it was not
meant for, from this process or kept in the thread by another. So each task
call that suspends asks for a value in every run of its task, as on a resume
in one process, which keeps a later interrupt of the task, as a question to
a human, in its place. One whose task has ended never suspends, even when
LangGraph has no value for it; one whose task still runs asks until
LangGraph has none left for it: the agent suspends on it rather than wait
with its slot.

Each checkpoint names the campaign that saved it, in its metadata
(`CAMPAIGN_KEY`). A thread whose last checkpoint names another campaign, as
on a checkpointer two campaigns share, is deleted with a warning, and the
agent starts from its input.

`KeyValueSaver` carries the name forward. A checkpoint written over a
campaign's thread with a plain config, as by `aupdate_state` or a debugging
`ainvoke`, takes the name of the checkpoint it follows, and a fork
(`aupdate_state(config, None, as_node="__copy__")`) the name of the
checkpoint it copies, so the thread stays the campaign's: the agent goes on
from where that write left it, and if a run outside the host finished it,
its output is the agent's. A thread that names no campaign was made outside
the campaign, as by a run that deleted the agent's thread and ran again on
its id: it is deleted, with a warning, and the agent starts from its input.
The saver knows the name from the read that starts each run, update or
fork, so carrying it costs no store call. It assumes one writer per thread:
a write that follows a checkpoint another saver object has deleted since
may still take that checkpoint's name.

Another checkpointer, as LangGraph's own, does not carry the name. There, a
thread whose last checkpoint names none is the campaign's, with a warning,
if the campaign records the agent as run in an earlier process (suspended,
or with model calls made) and not ended; otherwise it is deleted. The record
cannot tell every case apart:

- a thread deleted and made again outside the campaign is taken as the
  agent's when the campaign records the agent as run;
- an agent the campaign has no run recorded for loses its thread to one
  write with a plain config: one whose model reports no model calls, as a
  plain LangChain model, left before its first suspension.

Give each campaign a checkpointer of its own, `KeyValueSaver(campaign.store)`.
On another checkpointer, give writes to a campaign's thread the campaign's
uid, read from its meta (a script that opened the campaign would take it
over, with a new epoch):

```python
from flowgentic.langgraph import CAMPAIGN_KEY

uid = (await Campaign(store, name).meta())["uid"]
config = {"configurable": {"thread_id": agent_id}, "metadata": {CAMPAIGN_KEY: uid}}
await graph.aupdate_state(config, {"messages": [note]})
```

A fork cannot take the uid this way: LangGraph puts the copy with a config
of its own, so on another checkpointer a forked thread names no campaign,
and the campaign's record decides.

A checkpointer that cannot delete threads (LangGraph's base class raises
`NotImplementedError`) fails the agent rather than start it on another's
thread: the error names the checkpointer and the thread.

The model calls since the last checkpoint are made again, and so are the
tasks of the steps after it: made again from an earlier checkpoint, a step
gives its tasks new ids. With `durability="exit"`, `GraphRunner`'s default,
a run saves its thread only when it stops, as at a suspension or a leave. A
process killed in a run that resumed after a suspension goes back to that
suspension, and the tasks of its later steps run again. Give the runner
`durability="sync"` (or `"async"`), which saves each step, when tasks that do
not suspend are costly.

With `delete_finished=True`, a finished agent's thread goes once the host
has recorded its end.

## Ids across processes

The agent loop keys each task call by the agent, its turn (the number of the
model call that made it) and the call's id. In a campaign, a turn is named
by the agent's token in the campaign (`Campaign.token`), derived from the
campaign's uid and the agent's id, the same in every process, and by the
process's epoch (`Campaign.take_token`): `<token>.<epoch>-<turn>`. So when a
later process makes a model call again, as for an agent that never
suspended and starts again from its input, or one resumed from an earlier
state than the process before reached, its task calls look for what the
same turn ran in every earlier process. A model server gives each reply's
calls new ids, so the calls are matched by tool and arguments
(`ToolRuntime.recall_turn`):

- A call with the same tool and arguments as a task the turn ran before gets
  that task's outcome, and runs nothing; any other call runs, under a key of
  this process. Arguments are compared as the tool's schema reads them, as
  JSON with sorted keys and sorted sets, so values with the same JSON form
  are the same: an enum and its value, a pydantic model and a dict of its
  fields, a date and its ISO string. A call whose arguments have no JSON
  form matches nothing, and runs. (A pending call found by its key,
  `ToolRuntime.recall`, compares its arguments with `==`.)
- The kept tasks are a multiset: each answers one call at most. A kept task
  with the call's id goes first, then the kept tasks in the order they
  ended, the earliest process's first; identical calls in one turn take them
  in that order.
- The outcome may be the task's own error: the call gets it, as a call
  recalled by its key does, and the model reads it.
- The rest of the remade turn does not matter: a call with the same tool and
  arguments is taken as already run, even if the model's other calls or
  its text differ this time. A tool whose result is not set by its
  arguments, as one that samples, returns the old result.

The epoch keeps a key, and so a task's uid, from naming two calls: a server
that numbers its calls per reply gives a remade turn's other call the same
id.

The runner lists an agent's kept tasks once per run, from the campaign's
second process on: a directory listing on a `FileStore`. The listing serves
the run until the agent's first suspension in this process: a model call
made again after the agent resumed here runs its tasks again.

Only task calls are matched. A remade turn's MCP calls and agent calls get
keys of this process, so they are made and sent again: in this slice, a call
to another agent is never sent twice only when the agent resumes from the
state it saved, not when it makes the model call again.

The token goes only to an agent whose host records it in the campaign, the
runtime's own `Campaign` object: give the host and the `ToolRuntime` the
same one. The host warns when its `Campaign` and its runner's `runtime`
hold two objects; it cannot see the runtime of a `GraphRunner`'s tools. A
second run of an agent id in one process, as one resubmitted after it left a
host, keys its turns by a token of its own, so that its calls never meet the
first run's; so does a conversation's turn.

## Rebuilding the history

No KV cache outlives the wait between allocations: the first model call
after a resume in a new process pays its whole prompt again.
`LoopRunner(rebuild=...)`, if given, is called once then, with the agent's
messages, and returns its history from then on: what the model sees, what
later suspensions save, and what the output holds. A rebuild must keep each
tool call with its result. None is the default: the history stays whole.

`prune_results` keeps the task, every reply, and the results of the calls
the agent resumes on, and replaces the content of older tool results with a
short note (`DROPPED`). Use it when prompts are long and older results are
no longer needed: a tool the model calls again for a dropped result runs
again, under its new turn.

A graph prunes its history in its own nodes, as before a model call:
`GraphRunner` has no `rebuild`, since a change of a thread's state makes a new
checkpoint, whose tasks have new ids, and so new keys.

## Model calls and limits

`AgentRecord.model_calls` counts an agent's model requests over all its runs
and processes, failed runs included, as its host counted them: one per
`MODEL_REQUEST` its runner reports, as the agent loop and a fleet do (a
LangChain chat model in a graph reports none unless it is the fleet's
`FleetChatModel`). A fleet reports each request it sends, so a resend after
an outage counts too. The host writes the total at each suspension, at the
end, and when the agent leaves its process. Requests a killed process made
after its last write are made again, and count again: they are real
requests. `AgentResult.model_calls` carries the same count.

`await campaign.open(limits={...})` before the host starts keeps the
campaign's limits in its meta. An `open` without `limits` keeps those the
meta holds. With `max_model_calls`, the host stops an agent at its next model
request once it has made that many over all its runs: the run fails with
`ModelCallLimitExceeded`, before it waits for a fleet's admission, and not
counted as the fleet's error. Its record counts the calls made, and nothing
reopens it until the bound is raised. The limits are ceilings: a `limits`
command (below) sets a value within one, kept in the meta's `settings`, and
`campaign.limit(name)` gives the value in force.

In a campaign an id names one agent, in every process: an agent submitted
again after it ended, in the same process or a later one, gets its recorded
end and does not run.

## Where it lives

`FileStore(root)` keeps one file per key under `root`. Put it on a filesystem
every allocation sees, such as home or project space, not on a node's own
disk. A put writes a file of its own, flushes it, and renames it over the
key's file, so a process killed during a put leaves the old value. Values are
pickled: use a directory only you can write.

A campaign's keys start with `campaign/<name>/`: `meta` (its uid, epoch,
owner, limits and settings), `agents/<id>` (one record per agent),
`tasks/<task key>` (each ended task's outcome), `state/`, where the runner
keeps its agents' state, and, for its holder (below), `events/<key>` (the
commands not applied yet), `log/<number>` (the log), `inbox/<id>/<key>` (the
messages not read for good yet) and `applied` (the command being closed);
then `epochs/<number>` (one per process that opened it), `lease` (the
holder's, below) and `watch` (the watcher's last job).
`campaign.agents()` lists the records, `campaign.record(id)` reads one, and
`campaign.add(agents)` queues agents before any runs. Listing needs a store
that lists its keys, as `FileStore` and `MemoryStore` do.

## What is kept, and when

- **Agents.** The host writes an agent's record when it suspends (with the
  task keys it waits on) and when it ends (with its output), after `on_done`
  and before the runner deletes the agent's state: an `on_done` that raises
  makes the record `failed`, with its `callback_error`. An agent resumed from a
  suspension stays `suspended` in its record until its next suspension or its
  end. A record keeps the agent's input, not its `config`; an input or output
  that cannot be pickled is left out, and logged.
- **Tasks.** `ToolRuntime(campaign=...)` keeps each task's outcome, its value
  or its own error, before its agent is told. A resumed agent's pending task
  that ended in the earlier allocation is found there, and nothing runs. A
  task cancelled by its allocation's end, refused by its order, lost with its
  worker (only a tool with `retry_on` tells a lost worker) or placed wrong is
  not kept: it runs again, under the same uid. An outcome the store cannot
  read is logged, and the task runs again.
- **Model calls** made since an agent's last suspension are made again when
  it resumes, and pay their prompt in full: no KV cache survives the wait.

## Leaving, and being killed

`stop(leave=True)` ends the host without ending its agents. Each live agent
leaves as `left`: its runner keeps its state, its record keeps its last
suspension, and its tasks run on, except those its task order has not
admitted yet, which are withdrawn. Agents not started yet are withdrawn as
`left`. `on_done` receives none of them. An agent that answers as the host
leaves has ended, and is recorded so. `stop(leave=True)` also ends a `run`,
called from outside its agents.

A store's error as the runner saves an agent's state is the store's, not the
agent's: the agent leaves, with a warning, and resumes from the state saved
before, or starts again if there is none (`StateNotSaved`).

End an allocation in this order: leave, then close the RHAPSODY session,
whose end cancels the tasks still running, then `await campaign.flush()`, for
the outcomes of tasks that ended meanwhile, and `await runner.aclose()`, for
the states still on their way to the store, and the deletes of ended agents'
states; then stop the models, and `campaign.close()`, which ends the
campaign's threads. A holder's `stop` releases its lease, but leaves the
campaign to its caller. The tasks
cancelled with the session are not kept, and run again in the next
allocation.

A process killed without a leave, as by the scheduler at its time limit,
leaves its agents at their last suspension too. In a campaign, so does any
cancel nobody asked for: a host that fails, a `run` or `stop` cancelled from
outside, as by a signal handler that cancels the main task, an `async with
host:` block that raises, and `asyncio.run` ending with the host still
running. The agents leave. Only an explicit cancel ends them:
`stop(drain=False)`, or a caller that cancels an agent's future. They end as
`cancelled`, and the campaign records them as ended, those still waiting for
a slot too.

## Commands, the log and the holder

A campaign takes commands from any process that reaches its store, such as a
front door that a harness drives, while its agents run elsewhere. The
process that runs the agents holds the campaign with a `Holder`, which applies
the commands, keeps the log and gives the agents their messages:

```python
from flowgentic.campaign import Campaign, Holder

campaign = Campaign(FileStore("/project/campaigns"), "screen")
host = AgentHost(LoopRunner(model, tools, store=campaign.store), campaign=campaign)
async with Holder(campaign, host) as holder:  # leaves its agents at the end
    await holder.resume_agents()  # those that have not ended
    await holder.idle()  # until none is live, or each waits for a human
campaign.close()  # its threads: the holder releases its lease, not the campaign
```

Elsewhere, `await Campaign(store, "screen").send(kind, actor=..., ...)` sends
a command and returns its key. `actor` names who sends it, as the log will.
The holder looks for commands every `every` seconds (2 by default), with one
listing, or at once with `await holder.poll()`. It applies each command once,
in the order sent, and logs its outcome under the command's key:

| Command | Arguments | Outcome |
|---|---|---|
| `add` | `agents`: a list of `{"id", "input"}`, at most 1,000 | `agents_added`: the ids queued, and those the campaign knew. Within the `max_agents` ceiling, if one is set. The host gets the new agents. |
| `message` | `agent`, `text` (at most 100,000 characters) | `message`: when it is delivered. A live or suspended agent reads it before its next model call, as a user message, through its `LoopRunner`'s inbox. One that finished goes on from its history with it; one that failed or was cancelled starts again from its input, or from its last decision. One interrupted reads it once its escalations are decided: at once if they are, as when they were answered at its bound, and from its input if its record kept none. A holder with no host keeps it for the next host. |
| `answer` | `agent`, `call_id` (the tool call's id, or a graph's interrupt id), `decision` (`approved` or `denied`), `note`, and, to check it, `escalation` | `decision`. Once each escalation of the agent is decided, it goes on. An agent loop's goes on from its history: each call's result is `Approved by the user.` or `Denied by the user.`, then the note. A graph's resumes the thread its checkpointer kept: each question's `interrupt()` returns `{"decision": "approved" or "denied", "note": ...}`. |
| `limits` | each limit's new value | `limits_changed`: the values, and those before. Any limit with a ceiling, from 1 up to it, such as `max_model_calls`, `max_agents` and `max_live_agents`. A `max_live_agents` ceiling in the meta replaces the host's cap, raising it too; with none, the host's cap when the holder starts is the ceiling. |
| `cancel` | `agent` | `cancel`: a live or waiting agent ends as `cancelled`; a recorded one is recorded `cancelled`. |
| `wake` | `agent`, or none for all | `wake`: the host gets those that have not ended and that it does not hold, and an interrupted one whose escalations are all decided goes on from them, as after an `answer` (`reopened`). With no host, `woken` is empty and `waiting` names the agents that have not ended, for the next host: the watcher submits a job, even after jobs that were lost. |

A command the holder cannot apply is logged as `refused`, with its kind and
why. An agent that has made its `max_model_calls` cannot go on: a message or
an answer leaves it as it is. A message, an answer or a wake that reopens an
agent sets its record's `restart`: the host starts it from what it goes on
from, and deletes its runner's saved state, if any (the runner's `discard`),
rather than resume it. A cancelled agent's tasks are not run again.

An escalation is a tool call that raised `Interrupt`, in an agent loop, or
a graph's question: an interrupt raised by LangGraph's `interrupt()`, in a
tool or a node, but not one a Flowgentic task tool raises to wait on its
task. Its id is `<agent>:<model calls>:<call id>` (`escalation_id`), with the
tool call's id or the interrupt's own, the same in every process. The log
has an `escalation` entry for each, with its call id, its tool (empty for a
graph's) and its request, and `AgentRecord.escalations()` lists those of an
interrupted agent. Several asked at once wait until each is decided, in
this process or a later one: the calls of one reply, when each runs as a
task of its own (one `Send` per call, as `route_tool_calls` does), or
parallel nodes. LangGraph's `ToolNode` runs a reply's calls in one task,
so its questions stop the agent one at a time, each answered before the
next is asked, and LangGraph gives the task's answers to its
`interrupt()` calls in the order they come. `ToolNode` runs sync tools in
threads, at once, so that order can change from one run to the next, and
one tool's question can take another's answer: give tools that ask a task
each (`route_tool_calls`). A tool that asks again once answered (a second
`interrupt()`) stops the agent again, on an escalation with an id of its
own; LangGraph gives each `interrupt()` of a task its own id from 1.2.20,
which the `langgraph` extra requires. Other runners' interrupts are logged as
`escalation` entries with no id: no command answers them.
`AgentRecord.decisions` holds an agent's answers until it goes on; its next
suspension or end writes a record without them, and the log keeps them all.

An answered graph's agent resumes its kept thread with
`Command(resume=...)`: its record is reopened `queued` with `answers`, the
value each interrupt resumes with, by id, not `restart`. Its tasks that the
same step started are found in the campaign, as on any resume. A
checkpointer that lost the thread fails the agent, rather than start it
again without its answers.

**The log.** `await campaign.log(after, limit)` reads the entries after number
`after`, oldest first, without listing: each a `LogEntry` with its number,
time, epoch, kind, actor, agent and detail. Only the holder writes it,
numbered from 1, a few entries at a time (the campaign's threads): reading
stops at the first missing number, and a later read goes on from there.
Besides the commands' outcomes, it notes `campaign_opened` and
`campaign_left` (or `campaign_stopped`), and, for each agent,
`agent_started`, `agent_resumed`, `message_read`, `agent_ended` (its outcome
and model calls), `escalation`, `agent_reopened` and `agent_held` (one its
host's queue had no room for yet). An entry whose put fails three times is
lost, with a warning, and written as `lost` before the next entry, once the
store takes it; the next holder writes as `lost` the numbers a killed one
left empty. Each entry is a key of its own, and the log keeps them all: a
holder lists them when it starts.

**Once.** The holder writes a command's effect, then a marker that holds its
outcome, then the log entry, then deletes the command. A holder killed in
between leaves the command for the next, which logs the outcome if the log
lacks it, or applies the command again, which changes nothing twice; its
outcome may say it differently, as `already` for a cancel. The agents it added
or reopened wait for `resume_agents()` or a `wake`. A command whose store
calls fail is tried again at the next look, and refused at the third, its
message, if any, taken out of the inbox; one whose outcome is logged and
whose delete failed is only deleted.

**Messages.** A message stays in the store until the agent's next suspension
or end is recorded after it read it: a run that fails, is cancelled or leaves
reads it again in its next run. An agent that finishes before it reads its
messages, though its run read its inbox, goes on with them. A failed or
cancelled one keeps them for the run the next `message` starts.

So a message reaches an agent at least once, but joins its history once.
A process killed after the agent's state, which holds a message, was saved,
and before the record was, leaves the message in the store; so does one
killed after its end was recorded, before the message's delete. The holder
gives each message as an `InboxMessage` keyed by its command, and the agent
loop takes each key once: the keys its history holds go with it, in its
saved state, its `LoopOutput.read`, each `Interruption.read`, and the input
it goes on from. A holder that starts takes out of the inbox the messages an
agent's record says its history holds; a resumed agent leaves out those its
state holds. The log may then note `message_read` for a message twice, once
in each process.

`stop(leave=True)`, the default and what `async with` does, makes the host's
agents leave; `stop(leave=False)` lets them end first, and waits for the log.
A holder takes a host whose `LoopRunner` has no inbox of its own, started
with `start()` or not running: not one running `run` or `run_indexed`.
Another runner's agents are sent no messages: a `message` to one is refused.
A holder with a host keeps in the meta whether its runner reads messages,
and its cap on live agents. A holder with no host keeps messages for the
next host, but refuses them when the last host's runner read none, and
takes the last host's cap as the ceiling of `max_live_agents`, if the
campaign's author set none.

## Holding a campaign, one process at a time

Each `open` claims the campaign's next epoch, once: the store creates
`epochs/<number>` only if it is absent, so two processes that open at once
get two epochs. A holder also keeps a lease, `{epoch, owner, expires, ttl}`,
renewed every third of its `ttl` (`Holder(..., ttl=60.0)`, `open(ttl=...)`).
While a process's lease is live, `open` refuses another with `CampaignHeld`,
which says who holds it and for how long. `stop()` ends the lease, so the
next job opens the campaign at once; a process killed leaves its lease to
lapse, `ttl` seconds at most. To take over a campaign whose holder hangs, or
runs in a job that will not end:

```python
await Holder(campaign, host).start(take_over=True)
```

The process taken over is stale: a newer epoch holds the campaign. It writes
nothing more: its writes raise `StaleEpoch`, and it notes nothing in the
log. Its holder stops, and its agents leave as they are, for the new holder
to resume. When it finds out depends on the store:

- `MemoryStore` and the service store (below) fence writes. Each write of
  the stale process is refused at once, its check and its write made as one,
  so nothing it writes lands after the newer epoch's claim.
- `FileStore` does not. The stale process finds out when it next renews its
  lease, within a third of its `ttl`, and refuses its own writes from then
  on. Until then its writes land: take over a hung process, or one whose
  writes can wait, not one at work.

Two processes that open at once, neither told to take over, both claim an
epoch, and the later claim wins: as with `take_over`, the older is stale. It
mostly finds out before it writes anything: `open`, `hold` or
`Holder.start()` raises `CampaignHeld`. If the newer claim lands only after
the older took its lease, the older finds out at its next write (a store
that fences) or renewal (a `FileStore`), and its holder stops.

A process that renews no lease for its `ttl`, its store failing, is stale
too: another may have opened the campaign meanwhile. One that opens its
campaign again while it holds it keeps its lease, for its new epoch. A stale
process still sends commands (`send`): a command is input for whichever
process holds the campaign, not a write of its own epoch.

Expiry is by each machine's clock: hosts that share a campaign keep their
clocks in step. A host with no holder opens its campaign with no lease, as
before, and `open` still refuses while a holder's lease is live.

### A store on a service

`FileStore` needs a filesystem every job sees. Where jobs run on machines that
share none, or a campaign needs writes fenced, one process serves a
`FileStore` and the jobs reach it:

```bash
python -m flowgentic.store.service --root ~/campaigns --listen 127.0.0.1:7461
```

It prints its address, and writes a token to `<root>/.token` (mode 0600)
unless given `--token-file`. `--listen` takes `host:port`, or the path of a
socket file. A job opens the store with the token:

```python
from flowgentic.store.service import ServiceStore

store = ServiceStore("127.0.0.1:7461", token_file="~/campaigns/.token")
campaign = Campaign(store, "screen")
```

`ServiceStore` is a `KeyValueStore`: it lists keys and creates a key only if
absent, as `FileStore` does, and fences a campaign's writes. Each thread
keeps one connection; a call whose connection broke is made once more on a
new one. Values travel pickled, and the service stores them as they are,
never unpickling them; only clients with the token connect. Nothing is
encrypted: the service listens on a loopback address or a socket file, and
other machines reach it through an SSH tunnel, such as
`ssh -L 7461:127.0.0.1:7461 <the service's machine>`. It refuses any other
address unless given `--allow-network` (`allow_network=True`), for a network
you trust, and then logs a warning: whoever reads the token on the network
can put values that every job unpickles. The token comes only from its
file, and the service and `ServiceStore` warn of a file others can read.
The service fences only the writes it serves: a `FileStore` on the same
directory may take turns with it, not write at the same time.

A client has 10 s to send the token, in a frame of 4 KiB at most, and the
service keeps 1,024 connections at most; it asks TCP to find out the
connections of jobs that died. A socket file is the user's alone (mode
0600), and the service removes it when it stops; it never replaces a file
that is not a socket. Stopping the service closes its clients' connections:
a client's next call connects again. `ServiceStore.close()` closes every
connection of the client, and a process forked from one that used it makes
its own. A value too large for a frame, about 750 MiB, is a `ValueError`.

## The watcher: resume jobs

Between jobs nothing runs a campaign. The watcher submits the next job when
its agents need one: when commands wait, or agents have not ended, and no
process holds the campaign and no job of it is queued. Run one per
campaign, where it may stay, such as on a login node, or once a minute with
`--once` from `scrontab` or cron. The job's batch script comes last, but for
sbatch's options, which follow it:

```bash
python -m flowgentic.campaign.watch --root ~/campaigns --campaign screen \
    job.sbatch --partition=PARTITION --time=02:00:00
```

`--service ADDR --token-file FILE` watches a campaign on the store service
instead. At each look the watcher reads the lease and its own record, then
runs one `squeue`. If none stops it, it holds the campaign for a moment,
with a `Holder` that has no host, which applies the commands waiting to the
records, keeps messages for the next host, and reopens agents a message or
an answer calls for. Holding, it reads its record again: a job another
watcher submitted meanwhile ends the look. Then it logs `resume_job`, with
the job's name and the agents that have not ended, notes in its record
that it submits a job (a second watcher's look then finds the job on its
way), releases the campaign, and submits the job with `sbatch`, named
`flowgentic-<campaign>-e<epoch>` after the epoch it expects the job to take:
another process may take that epoch first. It submits nothing if a process
took the campaign over meanwhile.

The job inherits the watcher's environment, with `FLOWGENTIC_CAMPAIGN`,
`FLOWGENTIC_EPOCH` and `FLOWGENTIC_JOB_DIR`, the batch script's directory,
added, and without the Slurm variables of a job the watcher runs in, as
under `scrontab`. sbatch's options may not set the job's name, its
environment or its cluster: the watcher sets the first two, and its
`squeue` sees one cluster. The watcher runs `squeue` without the user's
`SQUEUE_*` variables, and takes no campaign whose name has a comma, a `|` or
a control character.

The job is the author's: a program that holds the campaign with its host,
resumes the agents, and leaves when they are idle or its time is nearly up,
as `examples/campaign-watch/job.py` does. Its `job.sbatch` asks Slurm for a
TERM a minute before the time limit (`#SBATCH --signal=B:TERM@60`), and
`exec`s Python, which gets it:

```python
campaign = Campaign(FileStore("/project/campaigns"), os.environ["FLOWGENTIC_CAMPAIGN"])
host = AgentHost(LoopRunner(model, tools, store=campaign.store), campaign=campaign)
async with Holder(campaign, host) as holder:  # leaves at the end
    await holder.resume_agents()
    idle = asyncio.ensure_future(holder.idle())
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, idle.cancel)
    with contextlib.suppress(TimeoutError, asyncio.CancelledError):
        await asyncio.wait_for(idle, timeout=3_000)  # before the job's limit
await host.runner.aclose()  # the states still on their way to the store
campaign.close()  # its threads: the holder left the campaign to the job
```

With no process holding the campaign, nothing runs its agents' tasks: the
job runs again those whose outcomes are not kept. A job killed before it
leaves holds its lease until it lapses (`ttl`, 60 seconds by default); the
watcher then submits the next.

A job is lost when no agent's record was written under its epoch, or a
later one: its script failed, or it was killed each time before any agent
suspended, ended or left. The next look logs it as `resume_job_lost`. After
three in a row (`--max-failures`) the watcher logs `resume_jobs_stopped`,
with the failures, and submits no more until a `wake` command comes; an
agent's record written meanwhile, by a job `squeue` could not see, ends that
too. A job pending for a reason that may never let it run, such as a hold,
is warned about at each look.

What a look costs: a read of the lease and of the watcher's record, and an
`squeue`, while a process holds the campaign or its job waits. With no job
queued, a listing of the commands and of the agents, and a read of the
meta; the agents' records are read only when they may have changed since a
look found them all ended, or to check a job's progress. A look that
submits a job also takes an epoch, reads the watcher's record again, and
logs `campaign_opened`, `resume_job` and `campaign_left`, after the outcomes
of the commands it applied.

## Limits

- Hosts with no holder keep no lease: nothing stops a second such process
  while the first runs. It resumes the agents the first still runs, runs
  their pending tasks again, and deletes states the first reads: an agent the
  first finished can end `failed` in the second, and the record keeps
  whichever end lands last. Hold the campaign with a `Holder` to stop it.
- An agent that never suspended restarts from its input in the next
  allocation, and its model calls are made again: their tasks are found only
  if the model asks for the same tools with the same arguments in the same
  turns. Recovery is at least once.
- A LangGraph agent that starts again from its input, as one whose process
  was killed before its first suspension, runs its tasks again: a new run's
  tasks have new ids, and the graph runner matches no calls by tool and
  arguments.
- A call to another agent (`agent_tool`) lasts only as long as its
  transport keeps it. A resumed caller fetches the reply by the callee's task
  id, which it saved, but `InProcessAgents` keeps its calls in the process:
  in the next allocation the call is `lost`. The campaign does not keep
  agent calls' replies yet.
- A `GraphRunner` whose checkpointer does not outlive the process, as
  LangGraph's `InMemorySaver`, starts its agents again in the next one.
- On a `FileStore`, a process taken over writes on until it next renews
  its lease, within a third of its `ttl`: its writes and the new holder's can
  cross meanwhile. The service store fences them at once.
- A job that starts right after a holder was killed gets `CampaignHeld`
  until the dead holder's lease lapses, `ttl` seconds at most: it waits, or
  takes over.
- The store service makes every write, of every campaign it serves, one at a
  time, each with its fence's check; on a `FileStore` that syncs, each is two
  syncs. Many busy campaigns on one service wait on each other.
- The front door (`Door`) does not take a host with a campaign yet: it keeps
  its campaign in memory, and its events differ from the log's in places.
- An `interrupted` agent has ended: its record keeps its interruptions, and
  submitting its id again returns the recorded result rather than run it.
  An `answer` that decides its last escalation reopens it.
- Each suspension waits for its record's write, and each task's end for its
  outcome's, through the campaign's threads (4 by default), while the agent
  holds its slot. On a parallel filesystem, large fleets may wait on them.
