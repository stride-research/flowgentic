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
says whether it holds an agent's state (`saved`); a runner without `saved`
starts every agent that has not ended.

In a campaign an id names one agent, in every process: an agent submitted
again after it ended, in the same process or a later one, gets its recorded
end and does not run.

## Where it lives

`FileStore(root)` keeps one file per key under `root`. Put it on a filesystem
every allocation sees, such as home or project space, not on a node's own
disk. A put writes a file of its own, flushes it, and renames it over the
key's file, so a process killed during a put leaves the old value. Values are
pickled: use a directory only you can write.

A campaign's keys start with `campaign/<name>/`: `meta` (its epoch and owner),
`agents/<id>` (one record per agent), `tasks/<task key>` (each ended task's
outcome) and `state/`, where the runner keeps its agents' state.
`campaign.agents()` lists the records, `campaign.record(id)` reads one, and
`campaign.add(agents)` queues agents before any runs. Listing needs a store
that lists its keys, as `FileStore` and `MemoryStore` do.

## What is kept, and when

- **Agents.** The host writes an agent's record when it suspends (with the
  task keys it waits on) and when it ends (with its output). An agent resumed
  from a suspension stays `suspended` in its record until its next suspension
  or its end.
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

End an allocation in this order: leave, then close the RHAPSODY session,
whose end cancels the tasks still running, then `await campaign.flush()`, for
the outcomes of tasks that ended meanwhile, and `await runner.aclose()`, for
the states still on their way to the store; then stop the models. The tasks
cancelled with the session are not kept, and run again in the next
allocation.

A process killed without a leave, as by the scheduler at its time limit,
leaves its agents at their last suspension too. In a campaign, so does any
cancel nobody asked for: a host that fails, a `run` or `stop` cancelled from
outside, as by a signal handler that cancels the main task, an `async with
host:` block that raises, and `asyncio.run` ending with the host still
running. The agents leave. Only an explicit cancel ends them:
`stop(drain=False)`, or a caller that cancels an agent's future. They end as
`cancelled`, and the campaign records them as ended.

## Limits

- One host process holds a campaign at a time. Each `open` (the host opens
  its campaign as it starts) takes the next epoch, and the records carry it,
  but nothing yet stops an older process still running.
- An agent that never suspended restarts from its input in the next
  allocation, and its tasks run again. So does one whose runner deleted its
  state as it ended, in a process that died before the host recorded the end:
  recovery is at least once.
- A call to another agent (`agent_tool`) lasts only as long as its
  transport keeps it. A resumed caller fetches the reply by the callee's task
  id, which it saved, but `InProcessAgents` keeps its calls in the process:
  in the next allocation the call is `lost`. The campaign does not keep
  agent calls' replies yet.
- `GraphRunner` keeps its agents' state through its checkpointer, but has no
  `saved` yet: in a new process its agents start again from their input, on
  the thread the checkpointer kept.
- An `interrupted` agent has ended: its record keeps its interruptions, and
  submitting its id again returns the recorded result rather than run it.
- Each suspension waits for its record's write, and each task's end for its
  outcome's, through the campaign's threads (4 by default), while the agent
  holds its slot. On a parallel filesystem, large fleets may wait on them.
