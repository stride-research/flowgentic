"""The host with its defaults runs agents exactly as Flowgentic 0.7.1 did: the
same starts, resumes and ends, each in the same pass of the event loop, and the
same outcomes, in runs, indexed runs and started hosts, with staggers, the
collector, suspensions, refusals, cancellations and stops.

``host_defaults_0_7_1.json`` is this scenario's trace from ``flowgentic==0.7.1``
installed from PyPI; it was the same on CPython 3.11, 3.12 and 3.13. The
defaults are no groups and ``count_suspended=True``. A change to how the
defaults run, made on purpose, fails this test: record the trace again from the
release that makes it, and say so in the changelog."""

import asyncio
import json
from pathlib import Path

from flowgentic.host import (
    Agent,
    AgentHost,
    AgentState,
    Collector,
    Finished,
    Interrupted,
    QueueFull,
    Stagger,
    Suspended,
    register_pending,
)

RECORDED = Path(__file__).with_name("host_defaults_0_7_1.json")

KINDS = [("ok", 1), ("susp", 0), ("fail", 2), ("ok", 0), ("int", 1), ("susp", 3), ("ok", 4)]


def kind(i):
    return KINDS[i % len(KINDS)]


class Trace:
    """Events, each with the pass of the event loop it happened in."""

    def __init__(self):
        self.events = []
        self.ticks = 0

    def note(self, *event):
        self.events.append([self.ticks, *event])

    def tick(self, loop):
        self.ticks += 1
        loop.call_soon(self.tick, loop)


class Runner:
    """Agents of a few kinds: ``(kind, n)`` yields ``n`` times, then ends,
    fails, stops on an interrupt, suspends on a gate the test opens, or calls
    another agent of its host and suspends on it."""

    def __init__(self, trace):
        self.trace = trace
        self.host = None
        self.gates = {}

    async def start(self, agent):
        self.trace.note("start", agent.id)
        kind, n = agent.input
        for _ in range(n):
            await asyncio.sleep(0)
        loop = asyncio.get_running_loop()
        if kind == "fail":
            raise ValueError("bad")
        if kind == "int":
            return Interrupted(("ask",))
        if kind == "susp":
            future = loop.create_future()
            self.gates[agent.id] = future
            register_pending(f"g/{agent.id}", future)
            return Suspended((("i", f"g/{agent.id}"),))
        if kind == "call":
            future = self.host.submit(Agent(agent.id + ".c", ("ok", 2)))
            register_pending(f"c/{agent.id}", future)
            return Suspended((("i", f"c/{agent.id}"),))
        self.trace.note("end", agent.id)
        return Finished(agent.id)

    async def resume(self, agent, done):
        self.trace.note("resume", agent.id)
        await asyncio.sleep(0)
        self.trace.note("end", agent.id)
        return Finished(agent.id + "+")


async def opener(trace, runner, every=3, rounds=400):
    """Opens the gates in the order they were made, one every few passes."""
    opened = set()
    for _ in range(rounds):
        for _ in range(every):
            await asyncio.sleep(0)
        for key, gate in list(runner.gates.items()):
            if key not in opened:
                opened.add(key)
                gate.set_result(1)
                trace.note("open", key)
                break


def results(report):
    return [[a.id, a.status, a.suspensions, a.error] for a in report.agents]


async def scenario(trace):
    loop = asyncio.get_running_loop()
    loop.call_soon(trace.tick, loop)
    note = trace.note

    def on_done(r, out):
        note("on_done", r.id, r.status, r.suspensions, repr(out))

    # A: run, staggered, with the collector, a cap below the batch.
    runner = Runner(trace)
    host = AgentHost(runner, max_live_agents=4, stagger=Stagger(batch=2, interval_s=0),
                     collector=Collector(), on_done=on_done)
    runner.host = host
    o = asyncio.create_task(opener(trace, runner))
    report = await host.run(Agent(f"A{i}", kind(i)) for i in range(14))
    o.cancel()
    note("A", report.outcomes, results(report), report.finished)

    # B: run_indexed, staggered.
    runner = Runner(trace)
    host = AgentHost(runner, max_live_agents=3, stagger=Stagger(batch=3, interval_s=0),
                     collector=None, on_done=on_done)
    o = asyncio.create_task(opener(trace, runner))
    report = await host.run_indexed(range(11), lambda i: kind(i), id_prefix="B")
    o.cancel()
    note("B", report.outcomes, report.finished)

    # C: started, no stagger, max_queued, refusals, cancellations, agents that
    # call agents, a drained stop.
    runner = Runner(trace)
    host = AgentHost(runner, max_live_agents=3, max_queued=4, collector=None, on_done=on_done)
    runner.host = host
    await host.start()
    o = asyncio.create_task(opener(trace, runner, every=2))
    futures = []
    for i in range(20):
        k = ("call", 1) if i % 5 == 0 else kind(i)
        try:
            futures.append(host.submit(Agent(f"C{i}", k)))
            note("submitted", f"C{i}", host.states.counts()[AgentState.PENDING])
        except QueueFull as exc:
            note("full", f"C{i}", str(exc))
        if i % 6 == 5:
            futures[-2].cancel()
            note("cancel", len(futures) - 2)
        if i % 3 == 2:
            await asyncio.sleep(0)
    for f in futures:
        try:
            r, out = await f
            note("future", r.id, r.status, r.t_start > 0, repr(out))
        except asyncio.CancelledError:
            note("future-cancelled")
    report = await host.stop()
    o.cancel()
    note("C", report.outcomes, report.errors, report.finished)

    # D: started with a stagger and the collector; stop(drain=False) part way.
    runner = Runner(trace)
    host = AgentHost(runner, max_live_agents=4, stagger=Stagger(batch=2, interval_s=0),
                     collector=Collector(), on_done=on_done)
    runner.host = host
    async with host:
        o = asyncio.create_task(opener(trace, runner, every=5))
        futures = [host.submit(Agent(f"D{i}", kind(i + 1))) for i in range(12)]
        for _ in range(12):
            await asyncio.sleep(0)
        report = await host.stop(drain=False)
        o.cancel()
    for f in futures:
        r, out = f.result()
        note("future", r.id, r.status, r.t_start > 0, repr(out))
    note("D", report.outcomes, report.finished)

    # E: suspended agents keep their slots while others arrive.
    runner = Runner(trace)
    host = AgentHost(runner, max_live_agents=2, collector=None, on_done=on_done)
    async with host:
        s = [host.submit(Agent(f"E{i}", ("susp", 0))) for i in range(2)]
        await asyncio.sleep(0)
        a = [host.submit(Agent(f"Ea{i}", ("ok", 1))) for i in range(3)]
        for _ in range(5):
            await asyncio.sleep(0)
        note("E-counts", {k.name: v for k, v in host.states.counts().items()})
        runner.gates["E1"].set_result(1)
        runner.gates["E0"].set_result(1)
        await asyncio.gather(*s, *a)


def test_the_defaults_run_agents_exactly_as_0_7_1_did():
    trace = Trace()
    asyncio.run(scenario(trace))
    # Through JSON, as recorded: tuples become lists, dict keys strings.
    now = json.loads(json.dumps(trace.events))
    recorded = json.loads(RECORDED.read_text())
    assert len(now) == len(recorded)
    for i, (event, then) in enumerate(zip(now, recorded)):
        assert event == then, f"event {i}: {event} now, {then} in 0.7.1"
