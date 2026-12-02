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
| `suspended` | the runner resumes it from its state; its pending tasks that ended are found, and the others run again under the same keys |
| `queued`, or nothing | the runner starts it; an agent submitted with no input takes its recorded one |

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
  task cancelled by its allocation's end, refused, lost with its worker or
  placed wrong is not kept: it runs again, under the same uid.
- **Model calls** made since an agent's last suspension are made again when
  it resumes, and pay their prompt in full: no KV cache survives the wait.

## Leaving, and being killed

`stop(leave=True)` ends the host without ending its agents. Each live agent
leaves as `left`: its runner keeps its state, its record keeps its last
suspension, and its tasks are not cancelled for it. Agents not started yet are
withdrawn as `left`. `on_done` receives none of them.

A process killed without a leave, as by the scheduler at its time limit,
leaves its agents at their last suspension too. A cancel is not a leave:
`stop(drain=False)`, or cancelling `run`, ends the agents as `cancelled`, and
the campaign records them as ended.

## Limits

- One host process holds a campaign at a time. Each `open` (the host opens
  its campaign as it starts) takes the next epoch, and the records carry it,
  but nothing yet stops an older process still running.
- An agent that never suspended restarts from its input in the next
  allocation, and its tasks run again.
- `GraphRunner` keeps its agents' state through its checkpointer, but does
  not yet resume them in another process.
