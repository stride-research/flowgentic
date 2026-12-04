# Project status

Flowgentic runs LLM agents on HPC resources with the RADICAL stack: as
AsyncFlow workflow tasks, and, from 0.5.0, as agents at scale whose tools run
as RHAPSODY tasks and whose state lives in RaDEX. Agents at scale run on
Flowgentic's own agent loop and OpenAI-compatible model servers; LangGraph is
optional. The two paths are at different stages.

## Agents at scale: in active development

0.5.0 added the parts that run many thousands of agents per process on an HPC
allocation: the [agent host](features/agent-host.md), the
[checkpointer](features/checkpointer.md), [tool placement](features/tools.md),
the [tool service](features/tool-service.md) and the [fleet](features/fleet.md)
client for model servers. 0.6.0 makes Flowgentic's own [agent
loop](features/agent-loop.md), on OpenAI-format messages and the fleet's
transports, the path's runner, and LangGraph optional: its graphs run on the
same parts with the `langgraph` extra, through LangChain's adapter. This breaks
the fleet's API; the [changelog](changelog.md#migrating-from-05) says what to
change. 0.6.0 also runs task tools as tasks of an application's own AsyncFlow
engine, each with a record of when its agent decided on it and when it ran
([Tool placement](features/tools.md#in-an-asyncflow-application)), gives
runners of an application's own the host's helpers ([A runner of your
own](features/agent-host.md#a-runner-of-your-own)), and records each of the
fleet's model calls as a span and metrics, which `flowgentic.telemetry` reads
back and checks after a run ([Telemetry](features/telemetry.md)), or which
`flowgentic.otlp`, with the `otlp` extra, streams to an OpenTelemetry collector
while it runs, for the live dashboard in `examples/live-dashboard/` ([Live
dashboard](features/live-dashboard.md)).

0.7.0 lets a host take agents one at a time, as a server's messages arrive,
and answer each with a future ([Agents on
demand](features/agent-host.md#agents-on-demand)); splits each model server's
caps exactly among a campaign's agent processes, and can give each process a
few servers only ([Many agent processes](features/fleet.md#many-agent-processes));
places task tools call by call ([Where each task
runs](features/tools.md#where-each-task-runs)); and runs a task again when its
worker is lost ([A lost worker](features/tools.md#a-lost-worker)). It only
adds to 0.6.0: an application on 0.6.0 needs no change.

0.7.1 is the first release on PyPI. Its loop calls the store off the event
loop, so that a slow store holds the agents that wait on it, not the
process's others, and `RadexStore`'s async calls wait only for the manager of
their key ([Agents at scale](guides/agents-at-scale.md#a-worked-example)). It
installs beside RHAPSODY 0.8 and AsyncFlow 0.8. An application on 0.7.0 needs
no change, unless it gives the loop a store of its own that is not
thread-safe; the [changelog](changelog.md) says why.

0.7.2 fixes one bug: Flowgentic imports with opentelemetry-api 1.46.0, which
takes the Logs API's `get_logger` version by keyword only, and no longer imports
the deprecated module `opentelemetry._logs`. An application on 0.7.1 needs no
change.

[Agents at scale](guides/agents-at-scale.md) shows the parts together, in an
example that runs on a laptop, with or without LangGraph. Their interfaces
may still change before 1.0, as the changelog will say.

## AsyncFlow path: maintenance mode

The AsyncFlow path is in maintenance mode: it gets fixes, not features. 0.3.0
preserved the July 2026 work as a documented, tested snapshot, and 0.3.1 fixed
defects that 0.3.0 documented. 0.4.0 removed features that 0.3 shipped broken
or unsafe, or that did not serve Flowgentic's purpose, and added acceptance of
agent outputs and one trace across decisions, tasks and model calls. The
[changelog](changelog.md) lists each change, and what replaces each feature it
removes.

The LangGraph execution adapter (`LangGraphIntegration` and its `asyncflow`
decorators) is frozen and gets no new features. The decision follows the
[substitution experiment](evaluation/substitution.md), which ran the agentic
demo with and without the adapter. Without it, the demo kept the same
results, task identity, cancellation, service reuse, backend placement, tool
selection and handoffs, in about the same code and with 32 fewer third-party
packages. The adapter's only distinct contribution was an implicit retry and
timeout on every call and graph node, which re-ran scientific work; 0.4.0
removed them.

`bind_agent`, which binds an agent component to an AsyncFlow task, remains a
documented recipe: [Augment an AsyncFlow application](guides/augment-asyncflow-app.md).
`accept` accepts or rejects an agent's output on explicit checks, with
re-asks and a deterministic fallback: [Acceptance](features/acceptance.md).
A LangGraph application can also run on AsyncFlow without Flowgentic:
[LangGraph on AsyncFlow directly](guides/langgraph-direct.md). So can an
application that calls Academy agents from its tasks:
[Academy actions as AsyncFlow tasks](guides/academy-on-asyncflow.md), which
replaces the `flowgentic.academy` module that 0.4.0 removed. 0.4.0 also
removed the memory manager and the mutable graph, which served none of this.
LangChain's middleware bounds an agent's history. LangGraph routes within a
run, and a graph that should change between runs is built anew as a
`StateGraph`; see the [changelog](changelog.md).

## Supported configuration

| Path | Agent framework | Runs tasks on | Python |
| --- | --- | --- | --- |
| Agents at scale | Flowgentic's agent loop; LangGraph 1.x, optional | RHAPSODY 0.7 and 0.8 on a thread pool, in CI; RHAPSODY's native Dragon backend, released in 0.8, by hand | 3.11, 3.12, 3.13 |
| AsyncFlow | LangGraph 1.x | RADICAL AsyncFlow 0.7 and 0.8, local backends | 3.11, 3.12, 3.13 |

Tested environment, from `uv.lock`: httpx 0.29.0, openai 3.60.0, LangGraph
1.2.24, langgraph-checkpoint 4.3.2, langchain-core 1.8.5, langchain 1.5.2,
rhapsody-py 0.8.0, mcp 2.3.0, radical-asyncflow 0.8.0, academy-py 1.0.0, and
the OpenTelemetry API, SDK and OTLP/HTTP exporter 1.46.1. CI runs the
test suite on Python 3.11, 3.12 and 3.13, and on Python 3.11 with the lowest
versions the dependency ranges allow; it also installs the wheel with the
`agents` extra alone, without LangGraph, LangChain or the `openai` SDK, and
runs the agent loop's tests, the default transport's and the agents-at-scale
example there. A weekly workflow runs the
suite, and builds the docs, on the newest releases within the ranges.

Flowgentic is on PyPI from 0.7.1: `pip install flowgentic` installs the core,
and `pip install "flowgentic[agents]"` the core with the `agents` extra.

The core requires `pydantic`, `opentelemetry-api>=1.43,<2`, for its spans and
metrics, and `httpx>=0.27,<1`, for the fleet's default transport,
`HTTPTransport`. Each path is an extra:

- `langgraph`: `langgraph>=1.2.20,<2.0`, `langgraph-checkpoint>=4.3,<5`, and
  `langchain-core`, `langchain`, `langchain-openai` and `langchain-ollama` at
  `>=1.0,<2.0`.
- `openai`: `openai>=1.109,<4`, for `OpenAITransport`, the transport over the
  `openai` SDK.
- `rhapsody`: `rhapsody-py>=0.7,<0.9`, for task tools.
- `mcp`: `mcp>=2.3,<2.4`, for the tool service's MCP clients.
- `asyncflow`: `radical-asyncflow>=0.7,<0.9`, because before 1.0 an AsyncFlow
  minor release may break. 0.7 is the floor: it sets a task's uid when the
  task is called, which task tools on an engine record, and its task spans
  name the backend each task ran on.
- `agents`: `rhapsody` and `mcp`, for agents at scale.
- `otlp`: `opentelemetry-sdk>=1.43,<2` and
  `opentelemetry-exporter-otlp-proto-http>=1.43,<2`, for `flowgentic.otlp`,
  which streams a process's telemetry to an OpenTelemetry collector.

Agents at scale need `flowgentic[agents]`, and `flowgentic[agents,langgraph]`
to run LangGraph graphs. The LangGraph integration on AsyncFlow needs
`langgraph` and `asyncflow`, and `bind_agent` needs `asyncflow`, as do task
tools on an AsyncFlow engine. Without an extra it needs, importing a part
raises an error that names the extra.
`flowgentic.host`, `flowgentic.store`, `flowgentic.tools`, `flowgentic.fleet` and
`flowgentic.loop` import with no extra. The agents-at-scale example needs
`agents` only. The `examples` extra, for the AsyncFlow path's demos, adds
`langgraph` and `asyncflow`, with
`academy-py>=1.0,<2` for the Academy example, and the OpenTelemetry SDK,
OpenTelemetry's GenAI instrumentation for LangChain and OpenAI (1.3b0, below
1.4) and `rhapsody-py[telemetry]` for the demos' traces.

## Known limitations

Agents at scale:

- CI runs no part under Dragon: `RadexStore` is tested against a stand-in for
  RaDEX's client, task tools run on RHAPSODY's thread-pool backend, and the
  tool service's queues are the standard library's. For each release since
  0.5.0, 0.7.0 included, the parts were tested under Dragon by hand: the
  store's contract on RaDEX, an agent suspended by one Dragon process and
  resumed by another, the tool service in a Dragon process serving two agent
  processes over Dragon's queues, and the worked example adapted to Dragon,
  with 1,000 agents in two processes, every suspension resumed from RaDEX. For
  0.7.0 the example ran on the agent loop and, with `--runner graph`, as
  LangGraph graphs, and, with 200 agents arriving one at a time, on hosts that
  took them as they came. They passed under Dragon 0.15.0 on Python 3.12, with
  RHAPSODY at commit `9e103fd`, before RHAPSODY 0.8.0 released its native
  Dragon backend, and RaDEX at commit `9f9b0df`. For 0.7.1, whose store calls
  RaDEX from threads, the tests marked `dragon` passed under Dragon 0.15.0 on
  Python 3.12, with RHAPSODY 0.8.0 from PyPI and RaDEX at commit `50449a0`.
  The tests marked `dragon` make these checks, the last one with the
  example's `--dragon` flag on the loop, with 200 agents; the contributing
  guide says how to run them.
- RaDEX has no package: `RadexStore` needs RaDEX's Python client built from
  source with its C++ core. It is not on PyPI, and no Flowgentic extra
  installs it.
- An agent resumes only in the process that suspended it, because that
  process awaits the agent's tasks.
- A host that serves agents on demand keeps, until `stop`, the task
  registrations made outside an agent (`register_pending`) that no agent
  took.
- LangGraph's checkpoints:
    - A finished agent's last checkpoint stays in the store by default, so the
      store grows with the campaign, not with the agents live at once, and in
      a host that serves agents on demand for days, with every agent it has
      served. On a
      Dragon dictionary, whose size is fixed when it is created, run the agents
      with `GraphRunner(graph, delete_finished=True)`, which deletes each
      finished agent's thread.
- Tools:
    - A repeated task or MCP call is told apart from a new one by its
      LangGraph task and the tool call's id. A node that loops between the
      model and its tools itself runs every turn in one task, so a model
      server that numbers its tool calls per message gets an earlier call's
      result there for a later call with the same id. Servers that make
      unique ids, as vLLM and OpenAI do, are not affected.
    - `ToolRuntime(retained=...)` bounds what Flowgentic keeps of ended tasks,
      not what RHAPSODY keeps. Flowgentic drops a task's arguments and result
      from its description once it has read them, but RHAPSODY 0.7 and 0.8
      still keep each task's description for the life of its session, so a
      process's memory still grows with the tasks it runs, by a few kilobytes
      a task. With its telemetry on, RHAPSODY 0.8 also keeps every event and
      span of the session, a few kilobytes more a task, and an AsyncFlow
      engine's `shutdown()` does not stop it: see
      [Tool placement](features/tools.md#the-decision-record).
- The fleet:
    - Model admission is split among agent processes in static parts, exact
      with `Fleet(process=...)`: a process with fewer agents, or whose agents
      have ended, leaves some of its part unused. With `Fleet(share=...)`, as
      in 0.6.0, the parts are also rounded down, to at least 1, so many
      processes may use less than a replica's caps, or more.
    - With `Fleet(process=...)`, the processes agree on their parts without
      talking to each other, so every process must be given the same
      replicas, in the same order, the same admission, and the same
      `processes` and `layout`, and each index once. Nothing checks it. A
      replica added or removed means restarting every process with the new
      list, and replicas with different caps cannot each have their own: one
      admission holds for all.
    - The fleet does not know where the model servers run. A process's
      replicas are on its node only with `layout="pack"`, the replicas and
      the processes listed in the order of their nodes, and as many
      replicas and processes on every node. Finding the servers again after
      their job is requeued is the application's work.
    - A call whose context is larger than a process's part of a replica's
      token cap is still admitted, alone, once nothing else from that process
      is in flight at that replica. One such call takes the replica past its
      cap while the other processes use their parts. With `process=`, a
      process's token part follows its requests, the token cap ÷ the request
      cap for each, so the smallest part can be below the token cap ÷ the
      processes that `share` gave: 1,835 of 235,000 tokens, where `share`
      gave 2,350, for 100 processes over 4 replicas of 256 requests. The
      largest context must fit in the smallest part; a request cap of at
      most the token cap ÷ the largest context makes every part fit (see
      [Fleet](features/fleet.md#the-smallest-part)). Each gate counts such
      calls (`oversize` in `fleet.stats()["gates"]`), and the fleet logs the
      first as a warning.
- The OpenTelemetry SDK costs the agent processes CPU: with 5,000 agents on the
  loop in one process, metrics add 6 to 8 %, and every span about 50 %, or 17 %
  with the configuration that
  [Telemetry](features/telemetry.md#what-it-costs-and-how-to-cut-it) recommends
  at scale. Streaming it over OTLP costs what writing files costs.
- The live dashboard (`examples/live-dashboard/`) starts its stack per user,
  with its ports on 127.0.0.1, a Grafana login and a token for the
  collector. On a shared node, 127.0.0.1 is closed to other machines, not to
  other users of the same node: keep the login and the token, and cross a
  network through an SSH tunnel, since neither Grafana nor the collector uses
  TLS there. Its own limitations are on the
  [Live dashboard](features/live-dashboard.md#limitations) page.
- Python 3.14 is not tested. The host's collector settings were measured on
  CPython 3.12, and 3.14 has a new, incremental collector.

The AsyncFlow path:

- ADR mode is not supported. The demos' `--controller adr` needs an ADR source
  checkout (`ADR_SRC`), because ADR is not released.
- Not validated: the LangGraph integration on an engine that the caller
  creates (the integration always creates its own), and any remote or HPC
  backend. Task tools on the application's engine
  ([Tool placement](features/tools.md#in-an-asyncflow-application)) are tested
  on RHAPSODY's thread-pool and process-pool backends and AsyncFlow's own
  `LocalExecutionBackend` only. Cancellation reaching in-flight
  AsyncFlow tasks is validated on local backends only.
- Task tools on an AsyncFlow engine: AsyncFlow 0.7 and 0.8 keep every task,
  with its arguments and value, or a failed task's exception and its
  traceback, until the engine shuts down, so a campaign's memory grows with
  the tasks its agents ask for.
- A task's record has a finish time only on an AsyncFlow engine, and a start
  time only when the application hands the runtime the engine's telemetry, on
  a backend that reports a task running (RHAPSODY's do; AsyncFlow's own
  `LocalExecutionBackend` does not), and if the start event arrives before the
  task ends: in a burst of thousands of tasks, some arrive later and are found
  in the telemetry by the record's uid. On a RHAPSODY session, both are
  `None`. The start is when the backend reported the task running, which on
  RHAPSODY's thread and process pools is when the pool got the task, not when
  a worker began it. Its commitment time is a model reply's only when the
  model runs through a fleet in an agent the host runs; parallel branches of
  one agent whose replies reuse a call id are dated by the latest of them.
- A cancelled task tool's function keeps running on a thread or process pool,
  on an engine as on a session: the pool cannot stop it, and its order has
  its place back at once.
- The recipe for calling Academy agents from AsyncFlow tasks is tested with
  Academy's local exchange and AsyncFlow's local backend only; see
  [Academy actions as AsyncFlow tasks](guides/academy-on-asyncflow.md#limitations).
- AsyncFlow 0.7 and 0.8 have no per-task retry or timeout, so applications
  wrap the task calls that need them. A task tool's task can run again after its
  worker was lost (`task_tool(fn, retries=..., retry_on=...)`), but nothing
  runs a task again after its own error, and nothing times it out. See
  [Retries and timeouts](guides/retries-and-timeouts.md).
- A task run again after a lost worker is told by its application's
  `retry_on`, which reads the backend's error text until RHAPSODY raises a
  typed error for a lost worker. It runs again at once, with no backoff, and
  a worker reported lost may still be running, so its function can run twice
  at once.
- Tracing (see [Telemetry](features/telemetry.md)):
    - A model call inside an AsyncFlow task is a sibling of the task's span, not
      its child.
    - AsyncFlow block spans hang from the application's span that was current
      when the engine was created, or from the session span if none was; not
      from the caller's.
    - No cost that a provider reports is recorded.
    - Acceptance's evaluation events are log records, emitted through Python's
      OpenTelemetry Logs API, public as `opentelemetry.logs` from
      opentelemetry-api 1.46 (`opentelemetry._logs` before). An application
      sees them only once it configures a logger provider.
    - RHAPSODY's Dragon-vLLM endpoint reports word counts as token counts.
- Live runs of the design-pattern examples need a model provider and
  credentials. CI runs three of them with a scripted chat model in place of the
  provider (`tests/integration/test_design_patterns_offline.py`), which shows
  that they complete, not what a live model makes of them.
  `make tests-integration-llm` runs two of them live, given
  `OPEN_ROUTER_API_KEY`, and the LLM examples workflow does the same on
  GitHub when a maintainer starts it. The interactive chatbot runs in neither.

## Retired

Flowgentic no longer plans the framework × backend matrix that earlier releases announced (CrewAI, AG2 and the OpenAI Agents SDK, on Pegasus, Parsl and Academy), nor universal agent abstractions of its own.

The abstractions' prototype is kept in `archive/feat/abstractions_redesign`,
and the `AGENT_TOOL_AS_MCP` flow type in `archive/feature/mcp`; see
[Archived branches](#archived-branches).

## Archived branches

The branches inactive at the 0.3.0 consolidation are archived as annotated
tags, `archive/<branch>`, on their last commit, and deleted from GitHub. No
commit was lost.

| Tag | Commit |
| --- | --- |
| `archive/hotfix/benchmarking_redesign` | `45268b5a73e2` |
| `archive/hotfix/benchmarking-engine-and-backends` | `44d5a4132ee7` |
| `archive/experiment/exp3-benchmarking-hotfix` | `8bf7270425d6` |
| `archive/refactor/decoupling_tests` | `0940607b41ca` |
| `archive/feat/cluster_docs` | `feecf47f54b4` |
| `archive/experiment1a` | `613b536586c8` |
| `archive/coordination_overhead_plot` | `5c0905438b68` |
| `archive/feat/abstractions_redesign` | `1ec100eaeb10` |
| `archive/refactor/worload_old_interface` | `9a1d45b02d87` |
| `archive/feat/benchmarking` | `4289a01d9e25` |
| `archive/feature/telemetry` | `7ff024df1ed1` |
| `archive/feature/distributed-memory` | `40fffaf3f861` |
| `archive/feature/mcp` | `73333a4a7652` |
| `archive/feature/observe-integration` | `0b121d045415` |
| `archive/example/chemcrow` | `1972bcc0c656` |

Four more branches, `hotfix/deafult-settings`, `docs/memory`, `feature/memory`
and `features/supervisor`, were already part of `main` and were deleted
without a tag.

To work on an archived branch, fetch the tags and create a local branch from
one:

```bash
git fetch origin --tags
git switch -c feature/mcp archive/feature/mcp
```

A maintainer restores the branch on GitHub by pushing the tag's commit to it:
`git push origin 'archive/<branch>^{commit}:refs/heads/<branch>'`.

The tag `snapshot/radical-demo-2026-08` marks the July 2026 demos as they
stood before they were merged into `main`: commit `dd27bd8b7e6e` (19 August
2026), the tip of the former `demo/radical` branch, which was deleted on
22 October 2026.

## Earlier releases

Tags `v0.1.0` (23 September 2025) and `0.2.0` (2 October 2025) predate the
[changelog](changelog.md).
