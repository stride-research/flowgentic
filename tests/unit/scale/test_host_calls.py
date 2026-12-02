"""Agents that call agents of their own host, as A2A calls would: the deadlock
with the defaults, groups of slots for called runs, suspended agents that give
back their slots, the counts, and the defaults kept as they were."""

import asyncio
import random
import time

import pytest

from flowgentic import _agents
from flowgentic.host import (
    Agent,
    AgentHost,
    AgentResult,
    AgentState,
    Finished,
    QueueFull,
    Slots,
    Stagger,
    Suspended,
    activity,
    register_pending,
)


class Caller:
    """Agents that call fresh agents of their own host, one level deeper each
    time, until ``depth`` levels: an agent's input is its level. An agent above
    the last level makes ``calls`` calls in turn, each submitted to ``group``,
    and suspends on each (``hold=False``) or waits for it in place
    (``hold=True``). An agent at the last level works ``work_s`` and ends.
    Each agent ends with how many agents ended done below it, itself
    included. ``most`` keeps the most agents seen holding a slot in each group,
    and ``over`` any moment a group held more than its cap."""

    def __init__(self, *, depth=1, calls=1, hold=False, group=None, work_s=0.001):
        self.depth = depth
        self.calls = calls
        self.hold = hold
        self.group = group
        self.work_s = work_s
        self.host: AgentHost | None = None
        self.made: dict[str, list[asyncio.Future]] = {}
        self.most: dict = {}
        self.over: list = []

    def _note(self) -> None:
        if not hasattr(self.host, "slots"):
            return  # the host as it was: no counts to read
        for name in (None, *self.host.groups):
            slots = self.host.slots(name)
            self.most[name] = max(self.most.get(name, 0), slots.live)
            if slots.live > slots.cap:
                self.over.append((name, slots))

    async def start(self, agent):
        self.made[agent.id] = []
        return await self._go(agent)

    async def resume(self, agent, done):
        return await self._go(agent)

    async def _go(self, agent):
        self._note()
        level = agent.input
        made = self.made[agent.id]
        if level >= self.depth:
            await asyncio.sleep(self.work_s)
            del self.made[agent.id]
            return Finished(1)
        kwargs = {} if self.group is None else {"group": self.group}
        while len(made) < self.calls:
            callee = Agent(f"{agent.id}.{len(made)}", level + 1)
            future = self.host.submit(callee, **kwargs)
            made.append(future)
            if not self.hold:
                key = f"call/{callee.id}"
                register_pending(key, future)
                return Suspended((("reply", key),))
            with activity(AgentState.TOOL_WAIT):
                await future
            self._note()
        below = sum(out for result, out in (f.result() for f in made) if result.status == "done")
        del self.made[agent.id]
        return Finished(1 + below)


def batch(n: int) -> list[Agent]:
    return [Agent(f"b{i}", 0) for i in range(n)]


def agents_in(depth: int, calls: int) -> int:
    """The agents one batch agent's calls make, itself included."""
    return sum(calls**level for level in range(depth + 1))


def nothing_held(session) -> bool:
    """Whether a period's groups hold no agent and no turn to resume, once
    its host has stopped: a stopped host's ``slots`` reads zeros anyway."""
    return not session.unslotted and all(
        (g.live, g.suspended, g.resuming, len(g.queue), len(g.resumers)) == (0, 0, 0, 0, 0)
        for g in session.groups.values()
    )


async def ends_or_sticks(host: AgentHost, futures, seconds: float = 0.5) -> bool:
    """Whether every future ended within ``seconds``. If not, the host must be
    deadlocked: every agent that holds a slot waits, and agents wait to
    start."""
    _, pending = await asyncio.wait(futures, timeout=seconds)
    if not pending:
        return True
    counts = host.states.counts()
    live = sum(counts[s] for s in (AgentState.WORKING, AgentState.TOOL_CALL,
                                   AgentState.MODEL_QUEUED, AgentState.MODEL_REQUEST))
    assert live == 0 and counts[AgentState.TOOL_WAIT] and counts[AgentState.PENDING], counts
    return False


# --- the deadlock, with the defaults as in 0.7.1 ----------------------------------------


@pytest.mark.parametrize("hold", [False, True], ids=["suspend", "hold"])
async def test_calls_deadlock_once_callers_fill_the_cap(hold):
    """Suspended agents keep their slots, and the queue is in the order agents
    came: once the cap is full of callers, the called runs wait behind callers
    that cannot start, for good."""
    runner = Caller(hold=hold)
    host = AgentHost(runner, max_live_agents=4, stagger=None, collector=None)
    runner.host = host
    await host.start()
    futures = [host.submit(a) for a in batch(8)]
    assert not await ends_or_sticks(host, futures)
    counts = host.states.counts()
    assert counts[AgentState.TOOL_WAIT] == 4  # b0..b3, each waiting on its call
    assert counts[AgentState.PENDING] == 8  # b4..b7, then the calls of b0..b3
    report = await host.stop(drain=False)
    assert report.outcomes == {"cancelled": 12}


async def test_calls_end_while_the_callers_leave_room_under_the_cap():
    """Below the cap, one host runs its batch and answers its calls."""
    runner = Caller()
    host = AgentHost(runner, max_live_agents=16, stagger=None, collector=None)
    runner.host = host
    await host.start()
    results = await asyncio.gather(*(host.submit(a) for a in batch(8)))
    report = await host.stop()
    assert [out for _, out in results] == [2] * 8
    assert report.outcomes == {"done": 16}


# --- a group of slots for called runs ------------------------------------------------------


def host_for(runner: Caller, **kwargs) -> AgentHost:
    kwargs.setdefault("max_live_agents", 4)
    kwargs.setdefault("stagger", None)
    kwargs.setdefault("collector", None)
    host = AgentHost(runner, **kwargs)
    runner.host = host
    return host


@pytest.mark.parametrize("hold", [False, True], ids=["suspend", "hold"])
async def test_a_group_for_called_runs_ends_calls_one_level_deep(hold):
    """Called runs in a group of their own never wait for the batch's slots,
    so callers that fill the cap, held or suspended, get their replies."""
    runner = Caller(hold=hold, group="called")
    host = host_for(runner, groups={"called": 2})
    await host.start()
    results = await asyncio.gather(*(host.submit(a) for a in batch(8)))
    report = await host.stop()
    assert [out for _, out in results] == [2] * 8
    assert report.outcomes == {"done": 16}
    assert runner.most == {None: 4, "called": 2} and not runner.over


@pytest.mark.parametrize("hold", [False, True], ids=["suspend", "hold"])
async def test_a_group_alone_deadlocks_once_called_runs_call_in_turn(hold):
    """A called run that calls in turn holds its group's slot while it waits:
    once the group is full of such callers, their calls wait for good."""
    runner = Caller(depth=2, hold=hold, group="called")
    host = host_for(runner, groups={"called": 2})
    await host.start()
    futures = [host.submit(a) for a in batch(8)]
    assert not await ends_or_sticks(host, futures)
    assert host.slots(None) == Slots(cap=4, live=4, suspended=0, resuming=0, waiting=4)
    called = host.slots("called")
    assert (called.live, called.suspended) == (2, 0) and called.waiting == 4
    await host.stop(drain=False)


# --- suspended agents give back their slots ------------------------------------------------


@pytest.mark.parametrize("groups", [{}, {"called": 2}], ids=["no-group", "called-group"])
async def test_suspended_agents_that_give_back_their_slots_end_nested_calls(groups):
    """A suspended agent holds no slot: callers at every level free their
    slots while their calls are out, so calls three levels deep all end."""
    runner = Caller(depth=3, calls=2, group="called" if groups else None)
    host = host_for(runner, groups=groups, count_suspended=False)
    await host.start()
    results = await asyncio.gather(*(host.submit(a) for a in batch(8)))
    report = await host.stop()
    each = agents_in(3, 2)
    assert [out for _, out in results] == [each] * 8
    assert report.outcomes == {"done": 8 * each}
    assert runner.most[None] == 4 and not runner.over
    if groups:
        assert runner.most["called"] == 2
    assert all(r.suspensions == 2 for r, _ in results)


async def test_held_calls_keep_their_slots_when_suspended_agents_give_theirs_back():
    """Giving back slots is for agents that suspend: one that waits for its
    call in place stays live, so held calls that nest still deadlock."""
    runner = Caller(depth=2, hold=True, group="called")
    host = host_for(runner, groups={"called": 2}, count_suspended=False)
    await host.start()
    futures = [host.submit(a) for a in batch(8)]
    assert not await ends_or_sticks(host, futures)
    assert host.slots("called").live == 2 and host.slots("called").suspended == 0
    await host.stop(drain=False)


class Gated:
    """Agents that suspend once on a future the test ends, ``gates[id]``,
    after working ``work_s`` (by id, or ``0``). ``log`` keeps each start,
    resume and end, in order."""

    def __init__(self, work_s=None):
        self.work_s = work_s or {}
        self.gates: dict[str, asyncio.Future] = {}
        self.log: list[tuple[str, str]] = []

    async def start(self, agent):
        self.log.append(("start", agent.id))
        await asyncio.sleep(self.work_s.get(agent.id, 0))
        if agent.input == "suspend":
            future = asyncio.get_running_loop().create_future()
            self.gates[agent.id] = future
            register_pending(f"gate/{agent.id}", future)
            return Suspended((("gate", f"gate/{agent.id}"),))
        self.log.append(("end", agent.id))
        return Finished(agent.id)

    async def resume(self, agent, done):
        self.log.append(("resume", agent.id))
        await asyncio.sleep(self.work_s.get(f"{agent.id}+", 0))
        self.log.append(("end", agent.id))
        return Finished(agent.id)


async def test_a_resumed_agent_takes_the_next_free_slot_before_new_agents_start():
    runner = Gated(work_s={"long": 0.05})
    host = AgentHost(runner, max_live_agents=1, stagger=None, collector=None,
                     count_suspended=False)
    await host.start()
    first = host.submit(Agent("s", "suspend"))
    await asyncio.sleep(0.01)  # s suspends and gives back its slot
    long = host.submit(Agent("long", None))
    later = [host.submit(Agent(f"n{i}", None)) for i in range(2)]
    await asyncio.sleep(0.01)
    assert host.slots() == Slots(cap=1, live=1, suspended=1, resuming=0, waiting=2)
    runner.gates["s"].set_result(1)  # s may resume, but long holds the one slot
    await asyncio.sleep(0.01)
    assert host.slots() == Slots(cap=1, live=1, suspended=0, resuming=1, waiting=2)
    assert host.states.state("s") == AgentState.TOOL_WAIT
    await asyncio.gather(first, long, *later)
    await host.stop()
    assert runner.log == [
        ("start", "s"), ("start", "long"), ("end", "long"),
        ("resume", "s"), ("end", "s"),  # before n0 and n1, which came first
        ("start", "n0"), ("end", "n0"), ("start", "n1"), ("end", "n1"),
    ]


async def test_a_resumed_agent_takes_a_free_slot_at_once():
    runner = Gated()
    host = AgentHost(runner, max_live_agents=2, stagger=None, collector=None,
                     count_suspended=False)
    await host.start()
    first = host.submit(Agent("s", "suspend"))
    await asyncio.sleep(0.01)
    assert host.slots() == Slots(cap=2, live=0, suspended=1, resuming=0, waiting=0)
    runner.gates["s"].set_result(1)
    result, _ = await first
    assert result.status == "done" and result.suspensions == 1
    assert host.slots() == Slots(cap=2, live=0, suspended=0, resuming=0, waiting=0)
    await host.stop()


async def test_max_suspended_bounds_the_agents_that_hold_no_slot():
    """Past ``max_suspended``, an agent that suspends keeps its slot, as with
    the defaults; the bound holds every group's suspended agents together."""
    runner = Gated()
    host = AgentHost(runner, max_live_agents=2, stagger=None, collector=None,
                     count_suspended=False, max_suspended=3, groups={"called": 1})
    await host.start()
    futures = [host.submit(Agent("c", "suspend"), group="called")]
    await asyncio.sleep(0.01)
    futures += [host.submit(Agent(f"s{i}", "suspend")) for i in range(8)]
    await asyncio.sleep(0.05)
    # c, s0 and s1 suspended with no slot; then s2 and s3 keep theirs.
    assert host.slots("called") == Slots(cap=1, live=0, suspended=1, resuming=0, waiting=0)
    assert host.slots() == Slots(cap=2, live=2, suspended=2, resuming=0, waiting=4)
    assert host.states.counts()[AgentState.TOOL_WAIT] == 5
    for gate in list(runner.gates.values()):
        gate.set_result(1)
    while not all(f.done() for f in futures):
        for gate in runner.gates.values():
            if not gate.done():
                gate.set_result(1)
        await asyncio.sleep(0.01)
    report = await host.stop()
    assert report.outcomes == {"done": 9}


@pytest.mark.parametrize(("bound", "ends"), [(3, False), (24, True)], ids=["under", "over"])
async def test_calls_deadlock_again_once_max_suspended_is_reached(bound, ends, caplog):
    """Past ``max_suspended``, an agent that suspends keeps its slot, as with
    the defaults: once callers fill a group's slots that way, their calls wait
    for good, and the host warns, once. A bound above the agents that can
    wait on calls at once, here the 8 batch agents and their 16 calls that
    call in turn, never makes one keep its slot."""
    runner = Caller(depth=2, calls=2, group="called")
    host = host_for(runner, groups={"called": 2}, count_suspended=False,
                    max_suspended=bound)
    await host.start()
    futures = [host.submit(a) for a in batch(8)]
    with caplog.at_level("WARNING", logger="flowgentic.host"):
        assert await ends_or_sticks(host, futures) is ends
    warned = [r for r in caplog.records if "max_suspended" in r.getMessage()]
    if ends:
        assert not warned
        await host.stop()
    else:
        assert len(warned) == 1
        called = host.slots("called")
        assert called.live == 2 and called.waiting  # held by callers past the bound
        await host.stop(drain=False)


async def test_a_resumed_agent_given_a_slot_counts_as_live_only():
    """The slot an ending agent frees passes to the agent waiting to resume:
    it counts as live from then on, and no longer as resuming, before it runs
    again."""
    runner = Gated(work_s={"long": 0.05})
    host = AgentHost(runner, max_live_agents=1, stagger=None, collector=None,
                     count_suspended=False)
    seen = []
    async with host:
        s = host.submit(Agent("s", "suspend"))
        await asyncio.sleep(0.01)
        long = host.submit(Agent("long", None))
        await asyncio.sleep(0.01)
        runner.gates["s"].set_result(1)
        await asyncio.sleep(0.01)
        assert host.slots() == Slots(cap=1, live=1, suspended=0, resuming=1, waiting=0)
        tasks = {held.result.id: task for task, held in host._session.tasks.items()}
        # Runs right after the host's own callback has passed long's slot to
        # s, and before s runs again.
        tasks["long"].add_done_callback(lambda _task: seen.append(host.slots()))
        await asyncio.gather(s, long)
    assert seen == [Slots(cap=1, live=1, suspended=0, resuming=0, waiting=0)]


async def test_run_gives_back_slots_too():
    """A fixed set of agents that all wait on one another's suspension: with
    the defaults, the cap stops them; giving back slots lets them all start."""

    class AllWait:
        def __init__(self, n):
            self.n = n
            self.suspended = 0
            self.all = None

        async def start(self, agent):
            if self.all is None:
                self.all = asyncio.get_running_loop().create_future()
            self.suspended += 1
            if self.suspended == self.n:
                self.all.set_result(1)
            register_pending(f"all/{agent.id}", self.all)
            return Suspended((("all", f"all/{agent.id}"),))

        async def resume(self, agent, done):
            return Finished(agent.id)

    agents = [Agent(f"a{i}", None) for i in range(6)]
    stuck = AgentHost(AllWait(6), max_live_agents=2, collector=None)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(stuck.run(agents), 0.3)

    host = AgentHost(AllWait(6), max_live_agents=2, collector=None, count_suspended=False)
    report = await host.run(agents)
    assert [a.status for a in report.agents] == ["done"] * 6
    assert [a.suspensions for a in report.agents] == [1] * 6


# --- the stagger ---------------------------------------------------------------------------


async def test_a_staggered_batch_does_not_hold_back_called_runs():
    """The host's stagger is the default group's: a called run starts at once,
    while the batch's first wave still starts a batch at a time."""
    starts: dict[str, float] = {}

    class Timed:
        async def start(self, agent):
            starts[agent.id] = time.monotonic()
            await asyncio.sleep(agent.input)
            return Finished(agent.id)

        async def resume(self, agent, done):
            raise AssertionError

    host = AgentHost(Timed(), max_live_agents=5, collector=None,
                     stagger=Stagger(batch=1, interval_s=0.25), groups={"called": 2})
    await host.start()
    futures = [host.submit(Agent(f"b{i}", 0.0)) for i in range(5)]
    await asyncio.sleep(0.01)
    futures.append(host.submit(Agent("call", 0.0), group="called"))
    await asyncio.gather(*futures)
    await host.stop()
    # The call comes about 0.01 s after b0, and b1 about 0.25 s after it.
    assert starts["b0"] < starts["call"] < starts["b1"]
    assert starts["b4"] - starts["b0"] > 0.75  # four intervals apart, 1 s


async def test_without_a_group_a_called_run_waits_for_the_staggered_batch():
    """The same, with the called run in the default group: it is the batch's
    sixth admission, and waits for a slot."""
    starts: dict[str, float] = {}

    class Timed:
        async def start(self, agent):
            starts[agent.id] = time.monotonic()
            await asyncio.sleep(agent.input)
            return Finished(agent.id)

        async def resume(self, agent, done):
            raise AssertionError

    host = AgentHost(Timed(), max_live_agents=5, collector=None,
                     stagger=Stagger(batch=1, interval_s=0.1))
    await host.start()
    futures = [host.submit(Agent(f"b{i}", 0.3)) for i in range(5)]
    futures.append(host.submit(Agent("call", 0.0)))
    await asyncio.gather(*futures)
    await host.stop()
    assert starts["call"] > starts["b4"]  # once b0 has ended


# --- the counts, the checks and each result's group ------------------------------------------


async def test_slots_count_each_groups_agents():
    runner = Gated(work_s={"w": 0.05})
    host = AgentHost(runner, max_live_agents=2, stagger=None, collector=None,
                     groups={"called": 3})
    assert host.slots() == Slots(cap=2, live=0, suspended=0, resuming=0, waiting=0)
    assert host.slots("called") == Slots(cap=3, live=0, suspended=0, resuming=0, waiting=0)
    await host.start()
    futures = [host.submit(Agent(f"s{i}", "suspend")) for i in range(2)]
    futures += [host.submit(Agent(f"q{i}", None)) for i in range(2)]
    futures.append(host.submit(Agent("w", None), group="called"))
    await asyncio.sleep(0.01)
    # With the defaults, the suspended agents hold the default group's slots.
    assert host.slots() == Slots(cap=2, live=2, suspended=0, resuming=0, waiting=2)
    assert host.slots("called") == Slots(cap=3, live=1, suspended=0, resuming=0, waiting=0)
    for gate in runner.gates.values():
        gate.set_result(1)
    await asyncio.gather(*futures)
    assert host.slots() == Slots(cap=2, live=0, suspended=0, resuming=0, waiting=0)
    await host.stop()


async def test_slots_count_a_runs_agents_not_started_as_waiting():
    seen = []

    class Note:
        async def start(self, agent):
            seen.append(host.slots())
            await asyncio.sleep(0.01)
            return Finished(None)

        async def resume(self, agent, done):
            raise AssertionError

    host = AgentHost(Note(), max_live_agents=2, stagger=None, collector=None)
    await host.run(Agent(f"a{i}", None) for i in range(5))
    assert seen[0] == Slots(cap=2, live=2, suspended=0, resuming=0, waiting=3)
    assert seen[-1].waiting == 0


async def test_each_result_names_its_group():
    ended = []
    runner = Gated()
    host = AgentHost(runner, stagger=None, collector=None, groups={"called": 1},
                     on_done=lambda r, _out: ended.append((r.id, r.group)))
    async with host:
        a = await host.submit(Agent("a", None))
        b = await host.submit(Agent("b", None), group="called")
    assert a[0].group is None and b[0].group == "called"
    assert sorted(ended) == [("a", None), ("b", "called")]
    assert AgentResult("x").group is None


async def test_an_agent_withdrawn_before_it_starts_names_its_group():
    """``stop(drain=False)`` withdraws the agents waiting in each group: their
    results name the group too."""
    runner = Gated()
    host = AgentHost(runner, stagger=None, collector=None, groups={"called": 1})
    await host.start()
    held = host.submit(Agent("h", "suspend"), group="called")  # keeps the one slot
    waiting = host.submit(Agent("w", None), group="called")
    await asyncio.sleep(0.01)
    await host.stop(drain=False)
    result, _ = await waiting
    assert (result.status, result.group, result.t_start) == ("cancelled", "called", 0.0)
    assert (await held)[0].group == "called"


def test_groups_and_the_bound_on_suspended_agents_are_checked():
    runner = Gated()
    with pytest.raises(ValueError, match="at least 1"):
        AgentHost(runner, groups={"called": 0})
    with pytest.raises(TypeError, match="name"):
        AgentHost(runner, groups={None: 2})
    with pytest.raises(ValueError, match="name"):
        AgentHost(runner, groups={"": 2})
    with pytest.raises(TypeError, match="whole number"):
        AgentHost(runner, groups={"called": 2.0})
    with pytest.raises(TypeError, match="whole number"):
        AgentHost(runner, groups={"called": True})
    with pytest.raises(TypeError, match="maps"):
        AgentHost(runner, groups=[("called", 2)])
    with pytest.raises(ValueError, match="count_suspended=False"):
        AgentHost(runner, max_suspended=10)
    with pytest.raises(ValueError, match="max_suspended"):
        AgentHost(runner, count_suspended=False, max_suspended=-1)
    with pytest.raises(TypeError, match="whole number"):
        AgentHost(runner, count_suspended=False, max_suspended=True)
    with pytest.raises(TypeError, match="whole number"):
        AgentHost(runner, count_suspended=False, max_suspended=2.5)
    with pytest.raises(ValueError, match="no group"):
        AgentHost(runner).slots("called")


def test_caps_and_the_bound_may_be_any_integer_type():
    np = pytest.importorskip("numpy")
    host = AgentHost(Gated(), groups={"called": np.int64(2)}, count_suspended=False,
                     max_suspended=np.int32(3))
    assert host.groups == {"called": 2} and type(host.groups["called"]) is int
    assert host.max_suspended == 3


async def test_the_bound_on_suspended_agents_is_checked_as_the_host_starts():
    """``max_suspended`` is read as each agent suspends: one set after the
    host was made is checked as a run, or ``start``, begins."""
    host = AgentHost(Gated(), stagger=None, collector=None)
    host.max_suspended = 5
    with pytest.raises(ValueError, match="count_suspended=False"):
        await host.start()
    with pytest.raises(ValueError, match="count_suspended=False"):
        await host.run([Agent("a", None)])
    host.max_suspended = None
    async with host:
        assert (await host.submit(Agent("a", None)))[0].status == "done"


async def test_submit_to_a_group_the_host_does_not_have_is_refused():
    host = AgentHost(Gated(), stagger=None, collector=None, groups={"called": 1})
    async with host:
        with pytest.raises(ValueError, match="no group 'other'"):
            host.submit(Agent("a", None), group="other")
        with pytest.raises(ValueError, match="no group"):
            host.slots("other")


async def test_an_id_is_unique_across_groups():
    runner = Gated()
    host = AgentHost(runner, stagger=None, collector=None, groups={"called": 1})
    async with host:
        first = host.submit(Agent("a", "suspend"))
        with pytest.raises(ValueError, match="live or waiting"):
            host.submit(Agent("a", None), group="called")
        await asyncio.sleep(0.01)
        runner.gates["a"].set_result(1)
        await first


async def test_max_queued_bounds_each_group_on_its_own():
    runner = Gated()
    host = AgentHost(runner, max_live_agents=1, stagger=None, collector=None,
                     max_queued=1, groups={"called": 2})
    async with host:
        futures = [host.submit(Agent(f"s{i}", "suspend")) for i in range(2)]
        with pytest.raises(QueueFull, match="max_live_agents \\+ max_queued = 2"):
            host.submit(Agent("s2", None))
        futures += [host.submit(Agent(f"c{i}", "suspend"), group="called") for i in range(3)]
        with pytest.raises(QueueFull, match="group 'called'"):
            host.submit(Agent("c3", None), group="called")
        await asyncio.sleep(0.01)
        while not all(f.done() for f in futures):
            for gate in runner.gates.values():
                if not gate.done():
                    gate.set_result(1)
            await asyncio.sleep(0.01)


async def test_max_queued_leaves_out_agents_that_gave_back_their_slots():
    runner = Gated()
    host = AgentHost(runner, max_live_agents=1, stagger=None, collector=None,
                     max_queued=0, count_suspended=False)
    async with host:
        futures = [host.submit(Agent("s0", "suspend"))]
        await asyncio.sleep(0.01)  # s0 gives back its slot
        futures.append(host.submit(Agent("s1", "suspend")))
        await asyncio.sleep(0.01)
        futures.append(host.submit(Agent("s2", "suspend")))
        with pytest.raises(QueueFull):
            host.submit(Agent("s3", None))
        await asyncio.sleep(0.01)
        while not all(f.done() for f in futures):
            for gate in runner.gates.values():
                if not gate.done():
                    gate.set_result(1)
            await asyncio.sleep(0.01)


# --- stops and cancellations ----------------------------------------------------------------


async def test_stop_without_drain_cancels_agents_waiting_for_a_slot():
    runner = Gated(work_s={"long": 5})
    host = AgentHost(runner, max_live_agents=1, stagger=None, collector=None,
                     count_suspended=False, groups={"called": 1})
    await host.start()
    s = host.submit(Agent("s", "suspend"))
    c = host.submit(Agent("c", "suspend"), group="called")
    await asyncio.sleep(0.01)
    long = host.submit(Agent("long", None))
    waiting = host.submit(Agent("w", None))
    await asyncio.sleep(0.01)
    runner.gates["s"].set_result(1)
    await asyncio.sleep(0.01)
    assert host.slots().resuming == 1 and host.slots("called").suspended == 1
    session = host._session
    report = await host.stop(drain=False)
    assert report.outcomes == {"cancelled": 4}
    assert [f.result()[0].status for f in (s, c, long, waiting)] == ["cancelled"] * 4
    assert nothing_held(session)
    assert not _agents._pending


async def test_cancelling_an_agent_waiting_for_a_slot_frees_no_slot_it_did_not_hold():
    runner = Gated(work_s={"long": 0.05})
    host = AgentHost(runner, max_live_agents=1, stagger=None, collector=None,
                     count_suspended=False)
    async with host:
        s = host.submit(Agent("s", "suspend"))
        await asyncio.sleep(0.01)
        long = host.submit(Agent("long", None))
        await asyncio.sleep(0.01)
        runner.gates["s"].set_result(1)
        await asyncio.sleep(0.01)
        assert host.slots().resuming == 1
        s.cancel()
        await asyncio.sleep(0.01)
        assert host.slots() == Slots(cap=1, live=1, suspended=0, resuming=0, waiting=0)
        later = host.submit(Agent("later", None))
        assert host.slots().waiting == 1  # long still holds the one slot
        await asyncio.gather(long, later)
    assert ("resume", "s") not in runner.log


async def test_an_agent_granted_a_slot_then_cancelled_gives_the_slot_back():
    """The slot passes to a resuming agent as another agent ends; cancelled
    before it runs again, it ends and frees the slot it was given."""
    runner = Gated(work_s={"long": 0.05})
    host = AgentHost(runner, max_live_agents=1, stagger=None, collector=None,
                     count_suspended=False)
    async with host:
        s = host.submit(Agent("s", "suspend"))
        await asyncio.sleep(0.01)
        long = host.submit(Agent("long", None))
        await asyncio.sleep(0.01)
        runner.gates["s"].set_result(1)
        await asyncio.sleep(0.01)
        assert host.slots().resuming == 1
        tasks = {held.result.id: task for task, held in host._session.tasks.items()}
        # Runs right after the host's own callback has passed long's slot to
        # s, and before s runs again.
        tasks["long"].add_done_callback(lambda _task: tasks["s"].cancel())
        (result, _), _ = await asyncio.gather(s, long)
        assert result.status == "cancelled"
        assert ("resume", "s") not in runner.log
        assert host.slots() == Slots(cap=1, live=0, suspended=0, resuming=0, waiting=0)
        after, _ = await host.submit(Agent("after", None))
        assert after.status == "done"


@pytest.mark.parametrize("seed", range(6))
async def test_stress_groups_and_give_back_keep_every_slot_counted(seed):
    """Random calls, nested and not, held and suspended, cancellations and
    stops: no group ever holds more than its cap, and every count is back to
    zero at the end."""
    rng = random.Random(seed)
    me = asyncio.current_task()
    over = []

    class Chaotic:
        def __init__(self):
            self.made = {}

        def note(self):
            for name in (None, "called"):
                slots = host.slots(name)
                if slots.live > slots.cap:
                    over.append((name, slots))

        async def start(self, agent):
            self.made[agent.id] = 0
            return await self.go(agent)

        async def resume(self, agent, done):
            return await self.go(agent)

        async def go(self, agent):
            self.note()
            await asyncio.sleep(rng.choice((0, 0, 0.001, 0.003)))
            level = agent.input
            if rng.random() < 0.05:
                raise ValueError("boom")
            if level < 3 and self.made[agent.id] < rng.choice((0, 1, 2)):
                self.made[agent.id] += 1
                try:
                    future = host.submit(Agent(f"{agent.id}.{self.made[agent.id]}", level + 1),
                                         group="called")
                except (QueueFull, RuntimeError):
                    return Finished(None)
                if rng.random() < 0.3:
                    with activity(AgentState.TOOL_WAIT):
                        await future
                    return await self.go(agent)
                register_pending(f"c/{agent.id}/{self.made[agent.id]}", future)
                return Suspended((("r", f"c/{agent.id}/{self.made[agent.id]}"),))
            return Finished(level)

    for round_ in range(3):
        count_suspended = rng.random() < 0.3
        host = AgentHost(
            Chaotic(),
            max_live_agents=rng.choice((1, 3, 8)),
            stagger=rng.choice((None, Stagger(batch=2, interval_s=0.001))),
            collector=None,
            count_suspended=count_suspended,
            max_suspended=None if count_suspended else rng.choice((None, 0, 5, 50)),
            groups={"called": rng.choice((1, 2, 6))},
            max_queued=rng.choice((None, 20)),
        )
        await host.start()
        futures = []
        for i in range(rng.randrange(20, 60)):
            try:
                futures.append(host.submit(Agent(f"r{round_}-{i}", 0)))
            except QueueFull:
                pass
            if rng.random() < 0.05 and futures:
                futures[rng.randrange(len(futures))].cancel()
            if rng.random() < 0.3:
                await asyncio.sleep(rng.choice((0, 0.001, 0.003)))
        await asyncio.sleep(rng.choice((0, 0.01, 0.05)))
        session = host._session
        if rng.random() < 0.5:
            report = await host.stop(drain=False)
        else:
            draining = asyncio.create_task(host.stop())
            await asyncio.sleep(rng.choice((0, 0.005, 0.02)))
            if draining.done():  # it drained in time
                report = draining.result()
            else:  # it may never: held calls that nest can deadlock
                report = await host.stop(drain=False)
                assert await draining is report
        assert all(f.done() for f in futures)
        assert not over, over
        assert nothing_held(session)
        assert not host.states._state
        assert sum(report.outcomes.values()) >= len(futures)
        await asyncio.sleep(0)
        assert asyncio.all_tasks() == {me}, asyncio.all_tasks()

    assert not _agents._pending and not _agents._unowned and not _agents._waits


# --- the defaults, as in 0.7.1 ---------------------------------------------------------------


def test_the_defaults_count_suspended_agents_and_have_no_groups():
    host = AgentHost(Gated())
    assert host.count_suspended is True
    assert host.max_suspended is None
    assert host.groups == {}
