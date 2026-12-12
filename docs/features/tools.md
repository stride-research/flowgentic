# Tool placement

An agent's tools do different kinds of work. A note or a parser takes
microseconds; a simulation takes minutes and wants a core of its own; a
database lookup lives behind an MCP server. Flowgentic lets each tool say where
it runs, and runs it there, so the agent's process stays free for agents.

```python
from flowgentic.langgraph import bind_tools
from flowgentic.tools import ToolRuntime, mcp_tool, task_tool

def simulate(x: float) -> dict:          # a top-level function, importable by workers
    """Run a simulation of x."""
    ...

runtime = ToolRuntime(session, service)  # a RHAPSODY Session; a ToolServiceClient
tools = bind_tools(runtime, [
    task_tool(simulate, suspend=True),   # a RHAPSODY task; the agent suspends meanwhile
    mcp_tool("lookup", description="Look a material up.", args_schema=LookupArgs,
             idempotent=True),           # through the tool service
    take_note,                           # a LangChain @tool: inline
])
```

| Tool | Made with | Runs | For |
| --- | --- | --- | --- |
| Inline | the framework's own, such as LangChain's `@tool` | in the agent's process, on its event loop | short Python |
| Task | `task_tool(fn)` | as a function task: in the process's RHAPSODY session, or on a backend of the application's AsyncFlow engine | compute the agent waits for |
| Service | `mcp_tool(name, ...)` | in the tool service, through its MCP pool | tools on MCP servers |
| Agent | `agent_tool()` | wherever the called agent runs, through the runtime's transport | asking another agent |

A task tool's function must be importable by the workers: a top-level
function. It may be `async def`; the worker then runs it on an event loop of
its own, until it ends, as RHAPSODY does with a coroutine function. A service
tool's arguments reach the tool service as JSON values, so the service needs
none of the agent's classes.

`flowgentic.tools` needs no extra to import. Task tools need the `rhapsody`
extra when they run on a session, and the `asyncflow` extra on an engine. MCP
tools need the [tool service](tool-service.md), and `bind_tools` needs the
`langgraph` extra. Flowgentic never creates a RHAPSODY backend: the application
creates the `Session` on whatever fits its machine, such as a thread pool on a
laptop or Dragon on an HPC allocation.

## In an AsyncFlow application

An application whose workflow runs on AsyncFlow can run its agents' task tools
as tasks of its own engine. What an agent decides then runs beside the
workflow's other tasks, on the same backends, and shows in the same telemetry:

```python
from radical.asyncflow import WorkflowEngine

flow = await WorkflowEngine.create(backend=[compute, ai])  # the application's engine
runtime = ToolRuntime(engine=flow, backend="compute")
tools = bind_tools(runtime, [
    task_tool(run_kernel, suspend=True),                  # on "compute"
    task_tool(score, backend="ai"),                       # a tool may name its own backend
])
```

Each call of a task tool submits one AsyncFlow function task, on the backend
the tool names, else on the runtime's `backend`, else on the engine's default.
Suspension, repeat safety and the host's registrations work as on a session.
The function may be `async def`, and its arguments may have any names, those of
AsyncFlow's own call keywords included. AsyncFlow knows the task by the
function's name, and gives it its uid, such as `task.000007`, when the runtime
submits it.

Agents that use an engine's task tools run on the engine's event loop: in a
coroutine, a block or an agent host the application runs there, not inside an
AsyncFlow task (as `bind_agent` runs an agent), whose function runs on an event
loop of its own in a pool thread. A task tool called off the engine's loop
raises `ToolSetupError`, a `RuntimeError`, which fails its agent: AsyncFlow would never register
the task.

On an engine, a tool's task fields are `backend` and
`task_backend_specific_kwargs`, the backend's own fields such as resources,
which AsyncFlow passes to the backend as the task's `task_description`. Any
other field is a `ValueError`, and so is a backend the engine lacks: when the
runtime is made, for its own `backend`, or when the tool is bound
(`bind_tools`, through `ToolRuntime.check`), for the tool's. On a session,
`backend` names the RHAPSODY backend, checked in the same way against the
session's backends. A tool called without being bound, on a runtime that
cannot run it, raises `ToolSetupError`, which fails its agent. A runtime has a
session or an engine, not both.

AsyncFlow runs only `async def` tasks, so the runtime wraps a sync function
in one; the function itself is called as on a session, with no event loop
running in its thread, so it may run one of its own, as `asyncio.run` does.

The engine is the application's: Flowgentic neither starts it nor shuts it
down. AsyncFlow 0.7 and 0.8 keep every task, with its arguments and value, or
a failed task's exception and its traceback, until the engine shuts down, so a
campaign's memory grows with the tasks its agents ask for. A task still
running when the engine shuts down ends with `TaskCancelled`, and so does one
asked for after.

A task belongs to the workflow scope or block its agent runs in, as if the
agent had called it there: AsyncFlow labels the task with that scope's id,
which its telemetry reports, and makes a task asked for in a block one of the
block's. Cancelling the block cancels the task, which ends with
`TaskCancelled`, whether its agent waits for it in memory or is suspended in a
host the block runs.

## Suspension

A task tool made with `suspend=True` suspends its agent while the task runs:
the agent's state goes to the [checkpointer](checkpointer.md) and leaves memory,
and the [agent host](agent-host.md) resumes the agent when the task ends.
`suspend` may also be a function of the agent's id and the call's arguments,
for example to suspend only for long simulations. Without suspension, the
agent waits in memory, which costs nothing to save and restore.

With LangGraph, the task tool submits its task, then calls `interrupt()`. On
resume, LangGraph runs the tool again; the runtime finds the task already
submitted, and the tool returns its result. The user's function runs once, in
a RHAPSODY worker. With `route_tool_calls`, each tool call is its own step, so
the agent's other tool calls do not run again either.

## Repeat safety

A task or service call is keyed by its agent, the LangGraph task that runs the
tool, and the tool call's id: `agent/task/call`. A call made again with the
same key, as a framework does when it resumes an agent, gets the first call's
result and runs nothing: LangGraph gives a task the same id when it runs
again. A later turn that reuses a call id, as a model server that numbers its
tool calls per message does, runs in a new task, so it makes a new call.
Outside a LangGraph run the key is `agent/call`. A part may hold a `/`, as an
agent id such as `team/a1` does: the key writes each `/` in a part as `%2F`,
and each `%` as `%25`, so a key always has three parts, or two, and two calls
never share one. Agent `team/a1`'s key is `team%2Fa1/<task>/<call>`, and
`urllib.parse.unquote` turns a part back into what it was. The runtime keeps
the outcomes of the last `retained` ended tasks (100,000 by default): each
one's value, its exception, or that it was cancelled, but not the asyncio
task. A call made again after its task ended gets a new future, already done,
with that outcome. An outcome with a small value costs the runtime a few
hundred bytes, the value included: about 170 on CPython 3.12 and 400 on 3.11
in one probe. A failed task's costs more. Its exception keeps its traceback,
and each frame there keeps its locals, the call's arguments among them: about
5 KB with small arguments, but as much as the arguments with large ones, so
100,000 kept failures with 1 MB arguments hold 100 GB. If many calls may fail
with large arguments, pass the inputs by path, or lower `retained`. The
runtime does not clear the frames' locals: on CPython 3.11 and 3.12 that
closes any coroutine still running whose frame the traceback passed through,
such as a backend's own loop. A call made again gets the same exception,
raised with the traceback the task ended with. An agent in a host finds the
tasks it asked for until it ends, however many have ended since. The tool
service keeps its own answers, by the same key.

The task tells turns apart only when each turn's tools run in a LangGraph task
of their own, as they do in a `ToolNode` node, with `route_tool_calls`, or in a
subgraph built that way. A node that loops between the model and its tools
itself runs every turn in one task: there, a model server that numbers its tool
calls per message gets an earlier turn's result for a later call with the same
id. Give the tools a node of their own, or use a model server that makes unique
call ids, as vLLM and OpenAI do.

Cancelling an agent, or a task tool's wait, leaves a task that has started
running: the task belongs to every call with its key, and RHAPSODY does not
stop a task that has started. On an engine, cancelling the AsyncFlow block the
agent runs in cancels its tasks too (see
[In an AsyncFlow application](#in-an-asyncflow-application)). The task keeps its place in its `TaskOrder` until
it ends, and the call made again gets its result. A task its order has not
admitted yet is withdrawn once no call waits for it, such as when every agent
that asked for it is cancelled or its host stops: it never reaches RHAPSODY,
and the call made again submits it afresh.

A task that RHAPSODY or AsyncFlow cancels, or whose session closes or engine
shuts down before it ends, ends with `TaskCancelled`: its place in its order is
given back, and the model reads that the call failed. A task that its order
admits after the session has closed, or the engine has shut down, fails at
once, in the same way. On an engine, cancelling the future that
`runtime.submit` returned also asks the task's backend to cancel it. A thread
or process pool, on an engine or a session, cannot stop a function that has
started: it runs to its end, while the task has already ended `cancelled` and
given back its place in its order.

A task's RHAPSODY uid is `flowgentic.` and its key, with `/` written `.`, `_`
written `__`, and any character other than a letter, a digit or `-` written
`_x<hex>_`, so different calls never share a uid. AsyncFlow names its tasks
itself; the [decision record](#the-decision-record) holds each one's uid.

An MCP call that lost its connection may or may not have run on the server. It
is sent again only for a tool declared `idempotent=True`, such as a lookup.

## What the model sees, and what the worker runs

A task tool's arguments for the model can differ from its function's:

- `args_schema`, a pydantic model, gives the arguments the model sees;
- `prepare(agent_id, call_id, args)` returns the keyword arguments the
  function is called with, adding what the model must not see, such as where
  to write a result;
- `output(value)` turns the function's result into what the model reads.

`prepare` runs once per task, when the task is submitted: an agent that
resumes finds its task and does not call it again. A model server that numbers
its tool calls per message reuses call ids on later turns, so a `prepare` that
names a file after the call should not use `call_id` alone; a random part,
such as a `uuid4()`, is safe, since `prepare` runs once. A failed, refused or lost
call reaches the model as the tool's error, so the agent can read it and
decide what to do. A runtime set up wrong, without the session or engine, or the
started service client, that a tool needs, raises `ToolSetupError`, a
`RuntimeError`, instead: with `ToolNode`'s default error handling, the agent
fails. The agent loop fails its agent on that error only; any other error of
a tool, a `RuntimeError` of its own included, reaches the model.

## Order of tasks

When tasks reach RHAPSODY or AsyncFlow is a policy, a `TaskOrder`: `admit(info)` returns
when a task may be submitted, or raises to refuse it, and `done(info)` is
called when an admitted task ends. `Immediate()`, the default, submits every
task at once. A policy can hold tasks and release them in an order of its
choosing, such as a campaign's priorities, or refuse them, as a budget does.
It can also refuse a task's run again after a lost worker, with an optional
`again(info)` ([A lost worker](#a-lost-worker)).

## Where each task runs

A tool's task fields are the same for every call. `ToolRuntime(place=...)`
chooses them per call: `place(info)` gets each task's `TaskInfo` once its
order admits it, just before the runtime submits it, and returns fields to
add to the tool's own, or `None` for the tool's own. A `backend` it returns
replaces the tool's; the backend's own fields, `task_backend_specific_kwargs`,
go over the tool's key by key. The merge is shallow, so a placement cannot
drop one of the tool's backend fields: `{"task_backend_specific_kwargs":
None}` drops them all, and `{"backend": None}` gives the runtime's backend,
not the tool's.

The fields are checked as a tool's are, and a placement set up wrong is a
runtime set up wrong: a `place` that raises, or fields that the session or
engine cannot take, such as a backend it lacks, fail the task with
`ToolSetupError`, which fails its agent, as a tool's unknown backend does. The
model never reads the error, so a mistyped GPU does not cost every agent its
turns.

Where a task runs belongs to the process, not to the tool: one tool list
serves processes that have different GPUs, and the agents of an
[agent loop](agent-loop.md), which share one tool list, spread their calls
over a process's GPUs. `info.tool` names the tool, for a placement that moves
only some tools' tasks.

Each run `place` places ends in one [decision record](#the-decision-record),
so a placement by load counts a task when it places it, and again when the
task's record arrives. The record arrives when the runtime sees the task end:
a task cancelled while it runs has its record at once, though RHAPSODY does
not stop a started task, so its GPU may still be busy while the count says it
is free. A task that runs again after a [lost worker](#a-lost-worker) is
placed again, for its new run:

```python
--8<-- "tests/unit/scale/test_tool_runtime.py:least-loaded"
```

Under Dragon, RHAPSODY's native backend runs a function task on a pool worker
pinned to a GPU when the task's `process_template` holds only a policy that
names the node and the GPU:

```python
import socket

from dragon.infrastructure.policy import Policy

node = socket.gethostname()  # a node this process's workers run on
gpus = [0, 1, 2, 3]  # its GPUs


def on_gpu(gpu: int) -> dict:
    policy = Policy(placement=Policy.Placement.HOST_NAME, host_name=node, gpu_affinity=[gpu])
    return {"task_backend_specific_kwargs": {"process_template": {"policy": policy}}}


placement = LeastLoaded({gpu: on_gpu(gpu) for gpu in gpus})  # the class above
runtime = ToolRuntime(session, place=placement)  # session: RHAPSODY's, on Dragon
runtime.add_listener(placement.ended)
```

## A lost worker

A task's worker can die under it: the kernel kills it for its memory, or a
crash in native or GPU code takes it down. The backend fails that task, and
by default its agent reads the error, as it reads any failed task's. A task
tool can run such a task again instead:

```python
def lost_worker(error: Exception) -> bool:
    """RHAPSODY's native Dragon backend names the dead worker in its error."""
    text = str(error)
    return isinstance(error, RuntimeError) and text.startswith("Dragon worker ") and " while running " in text

simulate_tool = task_tool(simulate, retries=2, retry_on=lost_worker)
```

This `retry_on` reads RHAPSODY's error text, which may change with a
RHAPSODY release, until its backends raise a typed error for a lost worker.

`retry_on(error)` says only whether a run's error means its worker was lost,
and `retries` how many times, at most, the task runs again. Only the
application can tell a lost worker by its backend's error, so Flowgentic
recognises none itself, and runs nothing again without `retry_on`. The
runtime asks `retry_on` once for each run that fails, its last too, and
decides whether the run runs again, with the task's order, below, so every
lost worker that `retry_on` recognises is recorded `lost`. `retry_on` must be synchronous, as it
runs on the agents' event loop, and fast. A tool with an `async` one is
refused when it is made. A budget belongs in the task's order, below, not in
`retry_on`: a `retry_on` that says no for another reason makes the run it
stops end `error`, not `lost`. An error that `retry_on` does not take, such as
the function's own, fails the task at once: a deterministic error would only
fail again. A
`TaskCancelled` task never runs again.

The task runs again under the call's same future, so its agent, whether it
waits in memory or is suspended, sees only the last run's outcome. Each run
is a new task in RHAPSODY or AsyncFlow, with its own uid
(`ToolRuntime.uid(key, attempt)` on a session), and its own record: a run
whose worker was lost ends `lost`, and the next run has the next `attempt`.
On an AsyncFlow engine, a lost run is also a failed task among the engine's.
A task that loses its worker on its last run ends `lost`, and its agent reads
that run's error, so `lost` records count every lost worker that `retry_on`
recognised.

A run again is submitted at once, with no backoff. It is placed again
(`ToolRuntime(place=...)`), and `place` sees which run it is
(`info.attempt`), where the run before had its worker (`info.lost_on`, the
fields it ran with, such as its GPU) and its error (`info.lost_error`), so it
can move the run elsewhere.

The order admits the task once, for all its runs. An order may also refuse a
run again, with an optional `again(info)`, synchronous, asked before each run
again that the tool's `retries` allow, with that run's `TaskInfo`. A budget
shared by many tasks, such as a population's, returns `False` once it is
spent: the task then ends with the lost run's error, and that run's record
says `lost`. Orders without `again` let every run again go ahead.

```python
--8<-- "tests/unit/scale/test_tool_runtime.py:run-again-at-most"
```

A task whose agent has ended, as when its host stopped, and for which no call
waits any more, does not run again: its lost run ends it.

The function must be safe to run again with the same arguments: its value the
same, its side effects written again, not added to. `prepare` runs once per
call, so every run gets the same keyword arguments, an output path or a seed
among them, and a run again may find what the lost run left there, such as a
partial file. A worker that the backend reports lost may also still be
running, so the function can run twice at once.

## The decision record

Each task ends in a `TaskRecord`, which `runtime.add_listener(listener)` hands
to each listener before the task's agent is told. It ties the task to the
decision that asked for it, the agent (`record.info.agent_id`) and its tool
call (`record.info.call_id`), and says where the task ran and when:

| Field | What |
| --- | --- |
| `uid` | The task's uid in AsyncFlow or RHAPSODY; `None` if it was never submitted |
| `backend` | The backend it was for: the tool's, else the runtime's, else, on an engine, the engine's default, and on a session the one the session sent it to |
| `t_commit` | When the agent committed to the call: when the model reply that made the call reached the agent, for a model run through a [fleet](fleet.md), or through the [agent loop](agent-loop.md)'s transport, in an agent the [host](agent-host.md) runs; otherwise `t_submit` |
| `t_submit` | When the runtime got the call: the same for each run of a task |
| `t_admit` | When its order admitted it and the runtime submitted it; for a run again after a lost worker, when the runtime submitted that run; `None` if it never was |
| `t_start` | When the backend reported it running: AsyncFlow's `TaskStarted` event, from the telemetry the runtime was given |
| `t_finish` | When it ended: when the agent's process saw AsyncFlow resolve the task |
| `t_end` | When the runtime saw it end, just before its agent is told |
| `outcome` | `ok`, `error`, `lost` (its worker was lost, as its tool's `retry_on` says), `refused` or `cancelled`, with its `value` or `error` |
| `attempt` | Which run of the task this is, from 1: a task that runs again after a [lost worker](#a-lost-worker) has a record for each run, with the same `info`, and each run's own `uid` and times |

Times are `time.time()` in the agent's process, which on an engine is the
engine's too. A withdrawn task is `cancelled` with no admission time.

The fleet notes each reply with the ids of its tool calls, so a call that no
reply made, such as one a graph node makes itself, commits when the runtime
gets it. Some servers number the calls of each reply (`call_0`, `call_1`), so
if one agent's parallel branches get replies that reuse an id, each such call
is dated by the latest of those replies.

`t_finish` is stamped on the event loop's first pass after AsyncFlow resolves
the task's future, which it does as the backend reports the task's end, just
before it emits its own end event. It needs no telemetry. On a session it is
`None`.

`t_start` comes from AsyncFlow's telemetry, which the application starts and
hands to the runtime:

```python
telemetry = await flow.start_telemetry()  # needs rhapsody-py[telemetry]
runtime = ToolRuntime(engine=flow, backend="compute", telemetry=telemetry)
```

The telemetry must be that engine's own: the engine emits to no other, so
another engine's is a `ValueError`.

The telemetry is RHAPSODY's `TelemetryManager`, which keeps every event and
every span of the engine's session in memory for as long as the manager
lives, after `stop()` too, where its `summary()` and `task_spans()` read
them: a few kilobytes a task, with no bound in RHAPSODY 0.8. With telemetry
on, a process's memory grows with the tasks it runs: about 1 GB for 300,000
tasks. The engine's `shutdown()` does not stop the telemetry, so the
application stops it once the engine has shut down,
which ends its resource polling and flushes what it exports:

```python
try:
    ...  # the run
finally:
    await flow.shutdown()
    await telemetry.stop()
```

The telemetry delivers its events in batches, after the fact. A task whose
`TaskStarted` event has not arrived when the task ends, as can happen in a
burst of thousands of tasks, has no `t_start` in its record; the event is still
in the telemetry, under the record's `uid`, for a join after the run. A backend
that never reports a task running, such as AsyncFlow's own
`LocalExecutionBackend`, gives no `t_start`. Without telemetry, and on a
session, `t_start` is `None`. `t_start` is when the backend reports the task
running, which is not always when its function starts: RHAPSODY's thread and
process pools report it when they hand the task to their pool, which runs it
once a worker is free.

From one agent's records: the time from a decision to its task's
submission is `t_admit - t_commit` of its first run (`attempt` 1), the
framework's way from the model's reply to the tool call and then the order's
wait; the backend holds each run for `t_finish - t_start`, which on RHAPSODY's
pools includes its wait for a free worker; and the runtime hands its result
over `t_end - t_finish` after it ends. A run again keeps its call's
`t_commit` and `t_submit`, so for it `t_admit - t_commit` also holds the runs
before. The time an agent takes to decide again, once a task's result has
reached it, is the record of its next call's `t_commit` minus the `t_end` of
this call's last run, less the host's resume when the agent suspended.

## Calls to other agents

An agent tool sends a message to another agent and returns its reply. The
model calls it as `call_agent(agent_id, message)`. It runs on a runtime given
a transport, beside task and MCP tools:

```python
from flowgentic.host import AgentHost
from flowgentic.loop import LoopRunner
from flowgentic.tools import InProcessAgents, ToolRuntime, agent_tool, task_tool

serving = AgentHost(None, count_suspended=False)  # runs the called agents; runner below
runtime = ToolRuntime(session, agents=InProcessAgents(serving), max_hops=8)
runner = LoopRunner(fleet, [task_tool(simulate), agent_tool(suspend=True, deadline_s=600)],
                    runtime=runtime, store=store)
serving.runner = runner                   # called agents run the same way
async with serving:                       # serves calls while the batch runs
    report = await AgentHost(runner).run(agents)
```

`InProcessAgents` calls agents of the same process. Across processes and
nodes, `A2AAgents` makes the same calls over A2A, and `FlowgenticAgents` serves
them: see [Agents over A2A](a2a.md).

- **Keyed.** A call is keyed as a task call is, and the key is the message's
  id. A resume or a retry finds the call by its key and sends nothing: LangGraph
  runs a suspending tool again when it resumes an agent, and the message goes
  once. A transport answers a key it has seen with the task it already has,
  but only while the callee's side keeps the task: an A2A endpoint keeps ended
  tasks for a while, in memory. Past that, or after the callee's side
  restarts, the same key runs the call again, so a call is delivered at least
  once: a callee with side effects must allow for a second run.
- **Suspended or held.** With `suspend=True` (or a function of the agent's id
  and the arguments), the caller suspends once its call is sent, so that its
  saved state holds the callee's task id: the [agent loop](agent-loop.md)
  saves it under `agent_tasks`, and LangGraph's checkpoint in the interrupt's
  value, which the tool reads back with `saved_interrupt(key)`. On resume the
  caller reads the reply. A resume that finds no reply in the runtime, as in
  another process, fetches it by that task id and sends nothing. The saved state also holds the seconds the call has left, since a
  deadline on one process's clock means nothing on another's. Held, the
  default, the agent waits in memory and reads the reply at once: fine for
  calls of seconds, one level deep.
- **Calls among one host's agents.** When a host's agents call agents of the
  same host, callers can fill its slots while their calls wait to start. Give
  the called runs a group of slots of their own,
  `AgentHost(..., groups={"called": N})` with
  `InProcessAgents(host, group="called")`, and submit the batch to the
  started host (`submit`, not `run`: a host that runs a fixed set of agents
  takes no calls, which reply `lost`). Callers one level deep, held or
  suspended, then get their replies. When called runs call in turn, a
  called run that waits for its call holds its group's slot, so chains of
  calls need `suspend=True` on a host that does not count suspended agents
  against their caps (`count_suspended=False`): each caller gives its slot
  back while its call is out, and the chains end, as long as the agents with
  no slot stay under the host's `max_suspended`. The same holds for a
  serving host of the called runs' own, as in the example above. Called runs
  that wait for their own calls in place keep their slots, and so do
  suspended ones on a host that counts them, so they can fill their group
  and wait on one another until their deadlines: they are not covered. A
  batch agent may wait in place for called runs that suspend.
  [Agents that call agents](agent-host.md#agents-that-call-agents) sets out
  both settings.
- **A hop limit.** A call carries its hop count, the calls before it in its
  chain: 0 from an agent that no call started, and a called run's own plus
  one. A call with the runtime's `max_hops` calls before it (8 by default) is
  not sent, and the model reads why. The limit bounds a chain's depth, not
  its breadth: an agent may make many calls at once, which the runtime's
  order can bound.
- **Deadlines.** A tool's `deadline_s` bounds each of its calls, from when the
  runtime gets it to the reply. A called run's calls get no more than what is
  left of its own deadline. Each call carries the seconds it has left when it
  is sent, not a time, so clocks on different nodes do not matter.
- **Cancel on a give-up only.** At a call's deadline, or when its transport
  fails it after the send, the runtime gives the call up and cancels its task
  at the callee, in the background, so a cancel that hangs holds no caller.
  When a called run is given up by its own caller, as by A2A's CancelTask, the
  calls it has out are cancelled too, so the cancel passes down a chain of
  calls. Dropping a wait never cancels a call once it is sent: not a
  suspension, not a host's stop, not the end of the event loop. The call runs
  on, as a started task does, and a caller that resumes from its saved task id
  finds its reply. A call that no one waits for before its order admits it is
  withdrawn, never sent.
- **Admission.** The runtime's [order](#order-of-tasks) admits calls as it
  admits tasks, with a `TaskInfo` whose `tool` is the agent tool's name and
  whose `kwargs` hold the `agent_id` and the `message`, so an application can
  bound the calls in flight. A call holds its admission until it ends, so on
  a runtime whose called runs call in turn, an order that bounds all calls in
  flight can fill up with callers whose callees' calls it cannot admit: in
  `a -> b -> c`, `b`'s call needs a second admission while `a`'s holds the
  first. Give such an order room for the chains' depth, or bound the calls of
  each caller (`info.agent_id`).
- **Records.** Each call ends in an `AgentCallRecord`, which
  `runtime.add_listener` hands to the same listeners as task records.
- **Lineage.** A called run carries the call that started it: its caller's
  run id, the agent id the call named (the run's logical agent, as distinct
  from its own run id), the conversation the message continues, the call's
  hop count and the call's key, the message's id. Its host records them in
  the run's `AgentResult` (`caller`, `callee`, `conversation`, `hops` and
  `call_key`), which its future and `on_done` receive, also when the run is
  withdrawn or cancelled before it starts, and on its `invoke_agent` span, a
  child of the caller's `execute_tool` span, in the caller's trace. The
  result names them as the caller's call record does, and matches its
  `caller`, `callee`, `hops` and `info.key`: calls made and calls served
  join on the key, even two calls of one caller to one agent, whatever run
  ids the transport gives. Each is `None` when the transport carried none: a
  called run has a `callee` when its transport names the agent it called,
  as `InProcessAgents` does. A run that no call started has `None` for each,
  and 0 hops, as has a run that such a run called directly: only the second
  has a `callee`. An agent that a called run submits to a host itself is not
  a called run: it has no lineage, though its own calls carry the called
  run's hop count and deadline.

The model reads a completed reply's text, or what the tool's `output(reply)`
makes of it. Any other reply reaches it as the call's failure, with the
reply's status: `failed`, `rejected`, `canceled`, `busy` (nothing ran),
`lost` (the callee's side is gone, or no longer keeps the task, or the
called run left its host with `stop(leave=True)`), `timeout`, or
`input_required`, a question the callee asked, or a request for
authorization. A call never sent says why: past
the hop limit or refused by its order (`failed`), or with no time left
(`timeout`). A runtime with no transport, or an agent tool whose
`args_schema` lacks an `agent_id` or a `message`, fails when the tool is
bound, as one set up wrong for a task tool does.

### Conversations

A called agent can go on from one message to the next, as one agent in a
conversation, rather than start afresh for each. The side that serves calls
keeps conversations when its transport has a registry of them. Without one,
every call starts afresh: a conversation it names only labels its run's
lineage, and the reply names no conversation. A model that named one reads
that the agent started afresh.

```python
from flowgentic.tools import Conversations, InProcessAgents, agent_tool

conversations = Conversations(runner, idle_s=600, max_saved=1_000)  # the serving host's runner
agents = InProcessAgents(serving, group="called", conversations=conversations)
call = agent_tool(suspend=True, conversations=True)  # the model may name a conversation
...
await serving.stop()
await conversations.aclose()  # the campaign's end: every conversation's state goes
```

- **A message names its conversation.** A call that names none starts a new
  one, whose id the serving side makes; its reply carries it
  (`AgentReply.conversation`), and a call that names it goes on with it
  (`AgentCall.conversation`, A2A's context id). With
  `agent_tool(conversations=True)`, the model's arguments take an optional
  `conversation`, and what it reads of a reply ends with the reply's
  conversation. Without, the tool is as before: each call is a new
  conversation. With a registry, every call is one: a call that names none
  starts a conversation, kept for `idle_s` after its turn and counted against
  `max_saved`, so size both for every caller, not only those that go on. A
  call that never goes on costs the store a put, and a delete when it
  expires.
- **State per conversation, through the store.** Each message runs as a
  called run of its own, whose input is a `Turn`: the agent, the
  conversation and the message, and how its last turn ended. The runner
  reads the conversation's state, runs the turn, and saves the state before
  the run ends. The [agent loop](agent-loop.md#conversations) keeps the
  messages under `conversation/<agent>/<conversation>` in its store, one get
  and one put a message, and no get for a new one; `GraphRunner` keeps a
  LangGraph thread of that name in its graph's checkpointer. Neither keeps anything of a conversation in the process
  between messages. A turn's model calls through a fleet name the
  conversation as their spans' `gen_ai.conversation.id`.
- **An answer resumes the step.** An agent that asks a question mid-tool-call,
  with an inline tool that raises `Interrupt` (or LangGraph's `interrupt()`),
  ends its turn as interrupted, and the reply is `input_required`. The next
  message of the conversation is the answer: it becomes the result of the tool
  call that asked, and the turn goes on, rather than arriving as a new user
  message, which a model server refuses while a call has no result. A task or
  a call of the reply that asked is never made twice: the agent loop waits
  for them before it asks, and on LangGraph the answer's run finds a task
  still running by its key and waits for it. A transport that can tell an
  answer from a new request, as A2A tells a message on the task that asked
  from a new task in the same context, says so in the `Turn`
  (`answers=False`): the question is then closed as not answered, and the
  message comes as a new user message.
- **One message at a time.** A message to a conversation whose turn is
  running gets `busy`: nothing runs, and the caller sends it again once it has
  the first's reply. The lock is in the serving process, since a transport
  such as a2a-hpc's sends an agent's messages to one process. A message the
  transport has already, by its key, gets its task, as any call does. A turn
  cancelled by its caller frees the conversation at once; the next turn waits
  for the cancelled run to end before it reads the state.
- **Conversations expire.** A conversation that no message has used for
  `idle_s` seconds since its last turn ended is deleted, when its time comes;
  `aclose()` deletes every one, at the campaign's end. A message that names a
  conversation the serving side does not keep, expired or never started
  there, gets `lost`: the caller starts a new one by naming none. A message
  that never ran, as one the host refused as `busy`, does not make its
  conversation younger, so a retry past `idle_s` gets `lost`.
- **A bound.** At most `max_saved` conversations are kept at once, those in
  their first turn included. A new conversation past the bound deletes the
  expired ones first; if there is still no room, it gets `busy`, nothing runs,
  and the conversations kept go on. A conversation whose delete is under way
  counts until the delete ends. A store of fixed size, as a Dragon
  dictionary is, then needs room for each serving process's `max_saved` times
  the largest state; on the agent loop, a turn that suspends also keeps its
  own state under its run's id until it ends, so up to twice that. A state
  is the conversation's whole history, so it grows with each message: only
  the agent loop's `trim` bounds it, and a campaign on a store of fixed size
  needs one. A state whose delete failed (`stats()["delete_failures"]`) is no
  longer counted, and stays past the bound.

A turn that fails, or is cancelled before its state goes in, leaves the
conversation as its last turn left it on the agent loop, and as LangGraph
saved it on `GraphRunner` (see each). A turn cancelled while its state goes
in is kept, though its reply is `canceled`: the next message sees it. A
first turn that fails leaves no conversation. The registry is in the serving
process's memory: a process that ends without `aclose()` leaves its
conversations' states in a store that outlives it.

A transport across processes uses the same registry:

- `begin(agent, conversation)` before it submits a message's run returns the
  conversation's id, or raises `ConversationRefused` (`busy` or `lost`). With
  `new=True` it starts a conversation under an id the transport has already,
  as an A2A server's context id for a new task: `busy` if one of that id is
  kept.
- `turn(agent, conversation, message, input, answers=...)` makes the run's
  input, a `Turn` that says how the last turn ended.
- `end(agent, conversation, kept=..., asked=...)` once the run has ended:
  whether its state was saved (done or interrupted), and whether it asked.
- `release(agent, conversation)` if it never submitted the run.

### The transport

A transport implements three calls, each with the `AgentCall` it is about:
`send(call)` returns once the callee has the call, with its task id;
`fetch(call, task_id)` waits for the task's reply, from any process; and
`cancel(call, task_id)` cancels it. The call carries the callee's id, the
message, the key, the caller's run id, the hop count, the seconds it has left
and the trace context of its `execute_tool` span. Flowgentic's core imports no
transport's package.

A `send` cancelled before it returns, at the call's deadline or when its
caller's run is given up, must undo itself: the runtime has no task id to
cancel, so if the callee may already have the message, the transport cancels
that task by the call's key. The runtime runs `cancel` in the background, so
a transport bounds its own, and a cancel that raises is logged at debug
level: most often the task has just ended.

`InProcessAgents(host)` is the one Flowgentic ships: each call runs as an
agent of `host`, a started `AgentHost` in the same process, and needs no
network. A host's agents that call other agents of the same host can wait
for a slot behind each other, so called runs get a host of their own, as in
the example above, or a group of slots of their own:
`InProcessAgents(host, group="called")` submits each called run to that
group. Either fixes calls one level deep; chains of calls also need
`count_suspended=False` on the host that serves them. The host must have the
group when the transport is made, and one that started without it rejects
the calls. `accepts(agent_id)` says which agents may be called;
`input(call)` makes a called run's input of the call, the message by
default, as a LangGraph state for a `GraphRunner` (with `conversations`, the
`Turn`'s `input`, for any message but an answer):

```python
InProcessAgents(serving, input=lambda call: {"messages": [HumanMessage(call.message)]})
```

The transport keeps the replies of its last `retained` ended tasks.

A transport across processes serves its calls the same way: it submits each
called run to its host, in a group for called runs if the host has one, in
`Incoming(caller, hops, deadline, trace, agent_id, conversation, key).context()`,
with the deadline on the run's event loop's clock, so the run's own calls find
it (`incoming()`), its host records its lineage, and the run's spans join the
caller's trace. `Incoming`'s fields mirror the call's (`AgentCall`). Over A2A,
`agent_id` is the agent the request names, `conversation` its context id and
`key` its message's id. `Incoming` takes a hop count that is an `int` of 0 or
more, and ids that are strings: an empty one, as a2a-hpc sends for no
caller, is `None`. When the run's
caller gives the call up, it calls `incoming.give_up()` before it cancels the
run, as `InProcessAgents.cancel` does: the run's own calls are cancelled, and
those it sends later. A transport's `fetch` that is cancelled stops waiting,
and leaves the task running: the runtime calls `cancel` itself, only on a
give-up. `fetch`'s reply carries the task's latest id, which changes when a
transport sends a call again to a callee's side that restarted.

A transport carries the trace context as a dict of strings, a W3C carrier
(`traceparent`, and `tracestate` if any). `AgentCall.trace` holds the call's,
from its `execute_tool` span. Two helpers write and read such a dict, for the
transport's own messages and spans:

```python
from opentelemetry import trace

from flowgentic.tools import read_trace, write_trace

metadata["trace"] = write_trace()  # the current span's trace context; {} with none
write_trace(headers)  # or into a dict of the transport's own, which it returns

tracer = trace.get_tracer("my-transport")
with tracer.start_as_current_span("serve", context=read_trace(metadata["trace"])):
    ...  # a span in the caller's trace; one with no trace context starts its own
```

A called run needs neither: `Incoming.context()` makes the trace in
`Incoming.trace` current for it.

### The call record

| Field | What |
| --- | --- |
| `info` | The caller (`info.agent_id`, also `caller`), its tool call (`info.call_id`) and the call's key (`info.key`), as for a task |
| `callee`, `hops`, `deadline_s` | What the call carried |
| `task_id` | The callee's task, once it had one |
| `t_commit`, `t_submit`, `t_admit` | As for a task |
| `t_send` | When the callee had the call; `None` if it was never sent, or was resumed by its task id |
| `t_end` | When the runtime had the reply, or gave the call up |
| `outcome` | The reply's status, or `refused` for a call past its hop limit or refused by its order |
| `reply` | The reply; `None` for a call stopped from outside, as by the end of the event loop |

## What it reports

- `runtime.add_listener(listener)` receives each task's
  [decision record](#the-decision-record).
- `runtime.stats()` counts the tasks submitted, asked for again, failed and
  refused, the runs whose worker was lost (`lost`), the runs again after one
  (`retries`), and the outcomes read back from a campaign (`recalled`, see
  [Campaigns](campaigns.md)). With a transport, it also counts the calls to other agents
  made, made again, answered, refused, timed out, and whose tasks the
  runtime cancelled at the callee.
- Each call to another agent is an `execute_tool` span too, with
  `flowgentic.tool.kind` `agent`, the callee in `flowgentic.tool.callee` and
  the hop count in `flowgentic.tool.hops`. Its trace context goes with the
  call, so the called run's `invoke_agent` span is its child, and carries the
  run's [lineage](telemetry.md#the-agent-hosts-spans).
- Each task or service call is an `execute_tool` span, inside its agent's
  trace, with `gen_ai.tool.name`, `gen_ai.tool.call.id`,
  `flowgentic.tool.kind` (`task` or `service`, and `inline` for an inline
  tool on the [agent loop](agent-loop.md)) and `flowgentic.tool.outcome`. A
  task tool with `retry_on` adds how many times its task ran
  (`flowgentic.tool.attempts`), and each run again a `flowgentic.tool.retry`
  event, with the lost run's `flowgentic.tool.attempt` and `error.type`, and
  a log line at INFO.
- `flowgentic.tool.duration` is a histogram of the time from a call's
  submission to its result, by tool, kind and outcome: one value per call,
  however many times its task ran.
- `flowgentic.tool.retries` counts the tasks run again after a lost worker,
  by tool and kind.
