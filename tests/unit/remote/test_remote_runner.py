"""flowgentic.remote's RemoteRunner: agents that run in an engine behind
RHAPSODY's agent contract, on RHAPSODY's echo engine (``_engines.Engine``).
Each turn of an agent is one AITask through a RHAPSODY Session; the runner
starts and stops the agent, keeps its turns in the store, and starts it again
from its conversation when its session ends."""

import asyncio
import pickle

import pytest
from _basics import FAST, until
from _engines import AgentSpec, AgentState, Engine, session_on, settle

from flowgentic.campaign import Campaign
from flowgentic.host import Agent, AgentHost
from flowgentic.remote import (
    AgentNotStarted,
    RemoteOutput,
    RemoteRunner,
    SessionEnded,
    TurnEvent,
    TurnFailed,
    TurnLimitExceeded,
    TurnRecord,
)
from flowgentic.store import FileStore, MemoryStore


def spec_for(**fields):
    """A spec factory: each agent's AgentSpec, with ``fields``."""
    return lambda agent: AgentSpec(agent_id=agent.id, role="a test agent", **fields)


def turns_until(n: int):
    """A ``then`` that asks for turns ``turn 1`` to ``turn <n - 1>``."""
    return lambda agent_id, record: f"turn {record.n + 1}" if record.n + 1 < n else None


def kept(outputs: dict):
    def done(result, output):
        outputs[result.id] = (result, output)

    return done


async def run_agents(runner, agents, **host_kwargs):
    outputs = {}
    report = await AgentHost(runner, stagger=FAST, on_done=kept(outputs), **host_kwargs).run(agents)
    return report, outputs


def user(text):
    return {"role": "user", "content": text}


def assistant(text):
    return {"role": "assistant", "content": text}


@pytest.fixture
def engine():
    return Engine()


@pytest.fixture
async def session(engine, tmp_path):
    session = session_on(engine, tmp_path)
    yield session
    await session.close()


# --- one agent, its turns --------------------------------------------------------------


async def test_an_agent_runs_its_turn_in_the_engine_and_is_stopped(engine, session):
    runner = RemoteRunner(session, spec_for())
    report, outputs = await run_agents(runner, [Agent("a", "hello")])
    assert report.outcomes == {"done": 1}
    result, output = outputs["a"]
    assert isinstance(output, RemoteOutput) and output.answer == "a re: hello"
    (turn,) = output.turns
    token = turn.key.rsplit("/", 1)[0]
    assert (turn.n, turn.key, turn.uid) == (0, f"{token}/0", f"flowgentic.turn/{token}/0")
    assert turn.input == "hello" and turn.answer == "a re: hello"
    # new_messages start after the prompt, and the record keeps them whole.
    assert turn.new_messages == (assistant("a re: hello"),)
    assert output.messages == [user("hello"), assistant("a re: hello")]
    assert turn.usage == {
        "prompt_tokens": 1,
        "output_tokens": 1,
        "cached_prompt_tokens": 0,
        "model_calls": 1,
        "partial": False,
    }
    assert result.model_calls == 1  # the engine's, counted by the host
    # Started from the factory's spec, as given, and stopped once it ended.
    (spec,) = engine.specs
    assert spec.agent_id == "a" and spec.role == "a test agent" and spec.initial_messages == []
    assert engine.agents == {"a": AgentState.STOPPED}
    assert engine.stops == [(["a"], 30.0)]
    stats = runner.stats()
    assert {k: stats[k] for k in ("agents_started", "agents_stopped", "turns_sent", "turns_done")} == {
        "agents_started": 1,
        "agents_stopped": 1,
        "turns_sent": 1,
        "turns_done": 1,
    }
    assert stats["unstopped"] == {} and stats["turns_failed"] == stats["start_failures"] == 0
    assert stats["store_puts"] == 1 and stats["store_deletes"] == 1
    assert runner.store.keys() == []  # its state went with its end
    await runner.aclose()


@pytest.mark.parametrize("kind", ["function", "coroutine function"])
async def test_then_gives_each_next_prompt_and_the_engine_keeps_the_conversation(engine, session, kind):
    seen = []

    def then(agent_id, record):
        seen.append((agent_id, record.n, record.answer))
        return turns_until(3)(agent_id, record)

    async def athen(agent_id, record):
        await asyncio.sleep(0)
        return then(agent_id, record)

    runner = RemoteRunner(session, spec_for(), then=then if kind == "function" else athen)
    report, outputs = await run_agents(runner, [Agent("a", "go")])
    assert report.outcomes == {"done": 1}
    result, output = outputs["a"]
    assert seen == [("a", 0, "a re: go"), ("a", 1, "a re: turn 1"), ("a", 2, "a re: turn 2")]
    assert [t.input for t in output.turns] == ["go", "turn 1", "turn 2"]
    token = output.turns[0].key.rsplit("/", 1)[0]
    assert [t.key for t in output.turns] == [f"{token}/{n}" for n in range(3)]
    assert [t.engine_turn for t in output.turns] == [0, 1, 2]
    assert output.answer == "a re: turn 2"
    # One agent in the engine for all three turns, whose conversation is the output's.
    assert len(engine.specs) == 1 and engine.conversation("a") == output.messages
    stats = runner.stats()
    # The engine counts the conversation it sends: 1, then 3, then 5 messages.
    assert (stats["prompt_tokens"], stats["output_tokens"], stats["model_calls"]) == (9, 3, 3)
    assert result.model_calls == 3
    assert stats["store_puts"] == 3  # one put per turn


async def test_input_may_be_one_user_message(engine, session):
    runner = RemoteRunner(session, spec_for())
    report, outputs = await run_agents(runner, [Agent("a", [user("hi")])])
    assert report.outcomes == {"done": 1} and outputs["a"][1].answer == "a re: hi"


@pytest.mark.parametrize("value", [42, "", [user("a"), user("b")], [assistant("x")], [{"role": "user"}]])
async def test_an_input_that_is_no_prompt_fails_before_any_start(engine, session, value):
    runner = RemoteRunner(session, spec_for())
    report, outputs = await run_agents(runner, [Agent("a", value)])
    assert report.outcomes == {"failed": 1}
    assert report.agents[0].error.startswith("TypeError: a remote agent's input")
    assert engine.specs == [] and runner.stats()["turns_sent"] == 0


@pytest.mark.parametrize("value", ["", 42])
async def test_then_must_give_a_prompt_or_none(engine, session, value):
    runner = RemoteRunner(session, spec_for(), then=lambda agent_id, record: value)
    report, _ = await run_agents(runner, [Agent("a", "go")])
    assert report.outcomes == {"failed": 1}
    assert report.agents[0].error.startswith("TypeError: then returned")
    assert engine.agents == {"a": AgentState.STOPPED}
    assert runner.store.keys() == []  # out of a campaign, a failed agent's state goes


async def test_max_turns_bounds_an_agents_turns(engine, session):
    runner = RemoteRunner(session, spec_for(), then=lambda agent_id, record: "again", max_turns=2)
    report, _ = await run_agents(runner, [Agent("a", "go")])
    assert report.outcomes == {"failed": 1}
    assert report.agents[0].error.startswith("TurnLimitExceeded: agent 'a' asked for turn 3")
    assert runner.stats()["turns_done"] == 2 and engine.agents == {"a": AgentState.STOPPED}


def test_the_runners_arguments_are_checked(engine, tmp_path):
    session = session_on(engine, tmp_path)
    with pytest.raises(ValueError, match="no agent backend 'other': its agent backends are 'agents'"):
        RemoteRunner(session, spec_for(), backend="other")
    with pytest.raises(TypeError, match="spec is a function"):
        RemoteRunner(session, None)
    for bad in ({"max_turns": 0}, {"max_restarts": -1}, {"stop_timeout": -1}, {"store_threads": -1}):
        with pytest.raises(ValueError):
            RemoteRunner(session, spec_for(), **bad)


# --- keys, uids and what each send reports ----------------------------------------------


async def test_each_run_takes_a_token_of_its_own_and_runners_share_a_session(engine, session):
    first = RemoteRunner(session, spec_for())
    second = RemoteRunner(session, spec_for())
    _, one = await run_agents(first, [Agent("a", "go")])
    _, two = await run_agents(first, [Agent("a", "go")])
    _, three = await run_agents(second, [Agent("b", "go")])
    keys = [out[1].turns[0].key for out in (one["a"], two["a"], three["b"])]
    assert len(set(keys)) == 3  # never one uid for two turns
    assert keys[0].split("-")[0] == keys[1].split("-")[0] != keys[2].split("-")[0]
    assert keys[0].endswith("-0/0") and keys[1].endswith("-1/0")


async def test_on_turn_hears_every_send_once(engine, session):
    events = []
    runner = RemoteRunner(session, spec_for(), then=turns_until(2), on_turn=events.append)
    engine.fail["turn 1"] = 1
    report, _ = await run_agents(runner, [Agent("a", "go"), Agent("b", "go")])
    assert report.outcomes == {"done": 1, "failed": 1}
    assert all(isinstance(e, TurnEvent) for e in events)
    by_agent = {(e.agent_id, e.n, e.state) for e in events}
    assert len(events) == 4 and len(by_agent) == 4
    done = [e for e in events if e.state == "DONE"]
    assert all(e.record is not None and e.record.uid == e.uid and e.exception is None for e in done)
    assert all(e.usage["model_calls"] == 1 and e.result.answer == e.record.answer for e in done)
    (failed,) = [e for e in events if e.state == "FAILED"]
    assert failed.n == 1 and failed.record is None and not failed.session_ended
    assert failed.result.error == "it broke" and "the turn broke" in str(failed.exception)
    assert failed.uid == f"flowgentic.turn/{failed.key}" and failed.resend == 0


async def test_a_turn_that_fails_fails_its_agent_and_the_agent_is_stopped(engine, session):
    engine.fail["go"] = 1
    runner = RemoteRunner(session, spec_for())
    report, outputs = await run_agents(runner, [Agent("a", "go")])
    assert report.outcomes == {"failed": 1} and outputs["a"][1] is None
    error = report.agents[0].error
    assert error.startswith("TurnFailed: turn ") and "of agent 'a'" in error and "the turn broke" in error
    stats = runner.stats()
    assert (stats["turns_failed"], stats["sessions_ended"], stats["restarts"]) == (1, 0, 0)
    assert engine.agents == {"a": AgentState.STOPPED} and stats["agents_stopped"] == 1


async def test_a_turn_with_no_usage_counts_as_partial(engine, session):
    engine.no_usage.add("go")
    runner = RemoteRunner(session, spec_for())
    report, outputs = await run_agents(runner, [Agent("a", "go")])
    assert report.outcomes == {"done": 1}
    assert outputs["a"][1].turns[0].usage is None and report.agents[0].model_calls == 0
    stats = runner.stats()
    assert stats["usage_partial"] == 1 and stats["model_calls"] == 0


# --- starts ---------------------------------------------------------------------------


async def test_an_agent_the_engine_refuses_fails_without_a_stop(engine, session):
    runner = RemoteRunner(session, spec_for(tools="package.module:tools"))
    report, _ = await run_agents(runner, [Agent("a", "go")])
    assert report.outcomes == {"failed": 1}
    assert report.agents[0].error.startswith("AgentNotStarted: agent 'a' did not start: NotImplementedError")
    stats = runner.stats()
    assert (stats["start_failures"], stats["agents_started"], stats["turns_sent"]) == (1, 0, 0)
    assert engine.stops == []  # nothing started, nothing to stop


async def test_the_spec_factory_may_be_async_and_its_errors_fail_the_agent(engine, session):
    async def factory(agent):
        await asyncio.sleep(0)
        if agent.id == "broken":
            raise LookupError("no model for it")
        return AgentSpec(agent_id="someone else" if agent.id == "wrong" else agent.id)

    runner = RemoteRunner(session, factory)
    agents = [Agent("a", "go"), Agent("broken", "go"), Agent("wrong", "go")]
    report, outputs = await run_agents(runner, agents)
    assert {i for i, (r, _) in outputs.items() if r.status == "done"} == {"a"}
    errors = {r.id: r.error for r in report.agents if r.error}
    assert errors["broken"] == (
        "AgentNotStarted: agent 'broken' did not start: its spec factory raised LookupError: no model for it"
    )
    assert errors["wrong"] == "AgentNotStarted: agent 'wrong' did not start: its spec names agent 'someone else'"
    assert runner.stats()["start_failures"] == 2 and [s.agent_id for s in engine.specs] == ["a"]


async def test_max_live_agents_caps_the_engines_live_agents(engine, session):
    runner = RemoteRunner(session, spec_for(), then=turns_until(3))
    agents = [Agent(f"agent-{i}", "go") for i in range(8)]
    report, outputs = await run_agents(runner, agents, max_live_agents=2)
    assert report.outcomes == {"done": 8} and len(outputs) == 8
    # A slot is held until its agent has stopped in the engine.
    assert engine.max_alive == 2
    assert set(engine.agents.values()) == {AgentState.STOPPED}
    stats = runner.stats()
    assert (stats["agents_started"], stats["agents_stopped"], stats["turns_done"]) == (8, 8, 24)


# --- restarts -------------------------------------------------------------------------


async def test_an_agent_whose_session_ends_starts_again_from_its_conversation(engine, session):
    events, rebuilt = [], []
    engine.end["turn 1"] = 1

    def rebuild(history):
        rebuilt.append(list(history))
        return [user("a summary"), assistant("noted"), *history[2:]]

    start = [user("context"), assistant("ok")]
    runner = RemoteRunner(
        session,
        spec_for(initial_messages=start),
        then=turns_until(3),
        on_turn=events.append,
        rebuild=rebuild,
    )
    report, outputs = await run_agents(runner, [Agent("a", "go")])
    assert report.outcomes == {"done": 1}
    output = outputs["a"][1]
    assert [t.input for t in output.turns] == ["go", "turn 1", "turn 2"]
    first, second = engine.specs
    assert first.initial_messages == start
    # The conversation it started from again: the spec's, then each turn's.
    assert rebuilt == [[*start, user("go"), assistant("a re: go")]]
    assert second.initial_messages == [user("a summary"), assistant("noted"), user("go"), assistant("a re: go")]
    # The turn sent again has its key, and a uid of its own.
    ended, again = [e for e in events if e.n == 1]
    assert ended.state == "FAILED" and ended.session_ended and ended.resend == 0
    assert again.state == "DONE" and again.resend == 1 and again.key == ended.key
    assert (ended.uid, again.uid) == (f"flowgentic.turn/{ended.key}", f"flowgentic.turn/{ended.key}_r1")
    assert output.turns[1].uid == again.uid
    # The output's conversation is the turns', without the spec's or the rebuild's.
    assert output.messages[:2] == [user("go"), assistant("a re: go")]
    stats = runner.stats()
    assert (stats["sessions_ended"], stats["restarts"], stats["resends"]) == (1, 1, 1)
    assert (stats["agents_started"], stats["agents_stopped"], stats["turns_sent"]) == (2, 2, 4)


async def test_a_turn_that_ends_done_and_ends_its_session_is_kept_and_the_agent_starts_again(engine, session):
    events = []
    engine.end_done["turn 1"] = 1
    runner = RemoteRunner(session, spec_for(), then=turns_until(3), on_turn=events.append)
    report, outputs = await run_agents(runner, [Agent("a", "go")])
    assert report.outcomes == {"done": 1}
    output = outputs["a"][1]
    assert [t.input for t in output.turns] == ["go", "turn 1", "turn 2"]
    assert [(e.n, e.state, e.session_ended, e.resend) for e in events] == [
        (0, "DONE", False, 0),
        (1, "DONE", True, 0),
        (2, "DONE", False, 0),
    ]
    # Started again before turn 2, from the conversation with turn 1 in it:
    # no send went to the ended agent.
    assert engine.specs[1].initial_messages == output.messages[:4]
    stats = runner.stats()
    assert (stats["turns_sent"], stats["turns_failed"], stats["resends"]) == (3, 0, 0)
    assert (stats["sessions_ended"], stats["restarts"], stats["agents_started"]) == (1, 1, 2)
    assert stats["agents_stopped"] == 2


async def test_a_turn_that_ends_done_and_ends_its_session_needs_no_restart_if_it_is_the_last(engine, session):
    engine.end_done["go"] = 1
    runner = RemoteRunner(session, spec_for(), max_restarts=0)
    report, outputs = await run_agents(runner, [Agent("a", "go")])
    assert report.outcomes == {"done": 1} and outputs["a"][1].answer == "a re: go"
    stats = runner.stats()
    assert (stats["sessions_ended"], stats["restarts"], stats["agents_started"]) == (1, 0, 1)


async def test_with_no_restarts_left_a_session_ended_by_a_done_turn_ends_the_agent(engine, session):
    engine.end_done["go"] = 1
    runner = RemoteRunner(session, spec_for(), then=turns_until(2), max_restarts=0)
    report, _ = await run_agents(runner, [Agent("a", "go")])
    assert report.outcomes == {"failed": 1}
    error = report.agents[0].error
    assert error.startswith("SessionEnded: agent 'a''s session ended with its last turn, before turn ")
    assert error.endswith("; no restarts left (max_restarts=0)")
    assert runner.stats()["turns_sent"] == 1  # nothing sent to the ended agent


async def test_restarts_are_bounded(engine, session):
    engine.end["go"] = 3
    runner = RemoteRunner(session, spec_for(), max_restarts=2)
    report, _ = await run_agents(runner, [Agent("a", "go")])
    assert report.outcomes == {"failed": 1}
    error = report.agents[0].error
    assert error.startswith("SessionEnded: turn ") and "no restarts left (max_restarts=2)" in error
    stats = runner.stats()
    assert (stats["sessions_ended"], stats["restarts"], stats["agents_started"]) == (3, 2, 3)
    assert stats["agents_started"] == stats["agents_stopped"]


async def test_an_engine_that_starts_no_agent_from_a_history_ends_it(tmp_path):
    """As Dragon's engine until its AgentSpec takes a conversation: a session
    that ends in the first turn starts again, from nothing; one that ends
    later cannot."""
    engine = Engine(takes_history=False)
    session = session_on(engine, tmp_path)
    engine.end["go"] = 1
    engine.end["turn 1"] = 1
    runner = RemoteRunner(session, spec_for(), then=turns_until(3))
    report, _ = await run_agents(runner, [Agent("a", "go")])
    await session.close()
    assert report.outcomes == {"failed": 1}
    error = report.agents[0].error
    assert error.startswith("SessionEnded: agent 'a''s session ended in turn ")
    assert "could not start again from its conversation: NotImplementedError" in error
    stats = runner.stats()
    assert (stats["sessions_ended"], stats["restarts"], stats["start_failures"]) == (2, 1, 1)
    assert [bool(s.initial_messages) for s in engine.specs] == [False, False, True]
    assert stats["agents_started"] == stats["agents_stopped"] == 2


# --- cancel, leave and close ----------------------------------------------------------------


async def test_a_cancelled_agent_is_stopped_at_once_and_aclose_waits(engine, session):
    held = engine.hold("go")
    runner = RemoteRunner(session, spec_for())
    host = AgentHost(runner, stagger=FAST)
    await host.start()
    future = host.submit(Agent("a", "go"))
    await until(lambda: ("a", "go") in engine.started)
    key = runner.turn_in_flight("a")
    assert key is not None and key.endswith("/0")
    future.cancel()
    report = await host.stop()
    assert report.outcomes == {"cancelled": 1}
    assert runner.turn_in_flight("a") is None
    await runner.aclose()
    # Stopped with no time for its turn (D6): the engine ended the turn.
    assert engine.stops == [(["a"], 0.0)] and engine.agents == {"a": AgentState.STOPPED}
    assert not held.is_set()
    stats = runner.stats()
    assert stats["agents_stopped"] == 1 and stats["unstopped"] == {} and stats["turns_done"] == 0


async def test_an_agent_the_engine_does_not_stop_is_reported(engine, session):
    engine.refuse_stop.add("a")
    runner = RemoteRunner(session, spec_for())
    report, _ = await run_agents(runner, [Agent("a", "go"), Agent("b", "go")])
    assert report.outcomes == {"done": 2}
    stats = runner.stats()
    assert stats["unstopped"] == {"a": "RuntimeError: the engine would not stop it"}
    assert (stats["stop_failures"], stats["agents_stopped"]) == (1, 1)


async def test_aclose_stops_what_is_live_and_reports_what_did_not_stop(engine, session):
    held = engine.hold("go")
    runner = RemoteRunner(session, spec_for())
    run = asyncio.ensure_future(runner.start(Agent("a", "go")))
    await until(lambda: ("a", "go") in engine.started)
    engine.stop_gate = asyncio.Event()
    run.cancel()
    await asyncio.gather(run, return_exceptions=True)
    await runner.aclose(timeout=0.2)
    assert runner.stats()["unstopped"] == {"a": "its stop was still on its way after 0.2 s"}
    engine.stop_gate.set()
    await until(lambda: runner.stats()["agents_stopped"] == 1)
    assert runner.stats()["unstopped"] == {} and not held.is_set()


async def test_a_closed_session_ends_the_turn_and_the_agent(engine, session):
    async def then(agent_id, record):
        await session.close()
        return "more"

    runner = RemoteRunner(session, spec_for(), then=then)
    report, _ = await run_agents(runner, [Agent("a", "go")])
    assert report.outcomes == {"failed": 1}
    assert report.agents[0].error == "TaskCancelled: the RHAPSODY session is closed"
    stats = runner.stats()
    assert (stats["turns_done"], stats["turns_failed"], stats["restarts"]) == (1, 1, 0)
    assert stats["usage_partial"] == 0  # the engine never ran the second send


async def test_a_new_run_of_an_id_waits_for_its_earlier_stop(engine, session):
    held = engine.hold("first")
    runner = RemoteRunner(session, spec_for())
    run = asyncio.ensure_future(runner.start(Agent("a", "first")))
    await until(lambda: ("a", "first") in engine.started)
    engine.stop_gate = asyncio.Event()
    run.cancel()
    await asyncio.gather(run, return_exceptions=True)
    again = asyncio.ensure_future(runner.start(Agent("a", "second")))
    await settle()
    assert not again.done() and len(engine.specs) == 1  # it waits for the stop
    engine.stop_gate.set()
    step = await again
    assert step.output.answer == "a re: second" and len(engine.specs) == 2
    await runner.aclose()
    assert not held.is_set()


# --- the store and campaigns -------------------------------------------------------------


class FailingPuts(MemoryStore):
    def put(self, key, value):
        raise OSError("the disk is full")


async def test_a_put_that_fails_fails_the_agent_out_of_a_campaign(engine, session):
    runner = RemoteRunner(session, spec_for(), store=FailingPuts())
    report, _ = await run_agents(runner, [Agent("a", "go")])
    assert report.outcomes == {"failed": 1}
    assert report.agents[0].error == "OSError: the disk is full"
    assert engine.agents == {"a": AgentState.STOPPED}


async def allocation(store, tmp_path, *, name="c", then=None, **runner_kwargs):
    """One process's campaign, engine, session and runner, on ``store``."""
    campaign = Campaign(store, name)
    engine = Engine()
    session = session_on(engine, tmp_path)
    runner = RemoteRunner(session, spec_for(), store=campaign.store, then=then, **runner_kwargs)
    return campaign, engine, session, runner


async def test_an_agent_that_left_resumes_in_the_next_process_from_its_conversation(tmp_path):
    store = FileStore(tmp_path / "store", fsync=False)
    campaign, engine, session, runner = await allocation(store, tmp_path, then=turns_until(4))
    held = engine.hold("turn 2")
    host = AgentHost(runner, stagger=FAST, campaign=campaign)
    await host.start()
    future = host.submit(Agent("a", "go"))
    await until(lambda: ("a", "turn 2") in engine.started)
    key = runner.turn_in_flight("a")
    report = await host.stop(leave=True)
    assert report.outcomes == {"left": 1} and future.result()[0].status == "left"
    await runner.aclose()
    await session.close()
    assert engine.agents == {"a": AgentState.STOPPED} and not held.is_set()
    # Its two turns that ended are kept, with the campaign's token.
    (stored,) = campaign.store.keys()
    state = campaign.store.get(stored)
    token = campaign.token("a")
    assert state["token"] == f"{token}.1" and key == f"{token}.1/2"
    assert [t["input"] for t in state["turns"]] == ["go", "turn 1"]

    campaign, engine, session, runner = await allocation(store, tmp_path, then=turns_until(4))
    events = []
    runner.on_turn = events.append
    outputs = {}
    report = await AgentHost(runner, stagger=FAST, campaign=campaign, on_done=kept(outputs)).run([Agent("a", "go")])
    await runner.aclose()
    await session.close()
    assert report.outcomes == {"done": 1}
    output = outputs["a"][1]
    assert [t.input for t in output.turns] == ["go", "turn 1", "turn 2", "turn 3"]
    # It started from its conversation, and sent the turn in flight again,
    # with its key and its first uid: the earlier process's session is gone.
    (spec,) = engine.specs
    assert spec.initial_messages == [user("go"), assistant("a re: go"), user("turn 1"), assistant("a re: turn 1")]
    assert [e.key for e in events] == [f"{token}.1/2", f"{token}.1/3"]
    assert events[0].uid == f"flowgentic.turn/{token}.1/2"
    assert runner.stats()["store_gets"] == 1
    assert campaign.store.keys() == []  # its state went once its end was recorded
    (record,) = await campaign.agents()
    assert record.status == "done" and record.model_calls == 4


@pytest.mark.parametrize("runner_again", ["same runner", "new runner"])
async def test_an_agent_that_left_and_runs_again_in_the_same_process_sends_its_turn_anew(
    tmp_path, runner_again
):
    """The session still holds the turn the stop failed: the turn sent again
    takes a uid of its own, and runs, rather than get that failure."""
    store = FileStore(tmp_path / "store", fsync=False)
    campaign, engine, session, runner = await allocation(store, tmp_path, then=turns_until(3))
    held = engine.hold("turn 1")
    host = AgentHost(runner, stagger=FAST, campaign=campaign)
    await host.start()
    host.submit(Agent("a", "go"))
    await until(lambda: ("a", "turn 1") in engine.started)
    key = runner.turn_in_flight("a")
    await host.stop(leave=True)
    await runner.aclose()
    assert not held.is_set()
    del engine.gates["turn 1"]
    if runner_again == "new runner":
        runner = RemoteRunner(session, spec_for(), store=campaign.store, then=turns_until(3))
    events, outputs = [], {}
    runner.on_turn = events.append
    report = await AgentHost(runner, stagger=FAST, campaign=campaign, on_done=kept(outputs)).run([Agent("a", "go")])
    await runner.aclose()
    await session.close()
    assert report.outcomes == {"done": 1}
    assert [t.input for t in outputs["a"][1].turns] == ["go", "turn 1", "turn 2"]
    assert (events[0].key, events[0].uid, events[0].resend) == (key, f"flowgentic.turn/{key}_r1", 1)
    assert events[0].state == "DONE" and runner.stats()["resends"] == 1


async def test_a_turn_done_but_not_saved_runs_again_when_its_agent_does(tmp_path):
    """Its agent left before the turn was saved: the engine's conversation it
    starts from again lacks the turn, so the turn runs again, rather than
    take the session's result."""
    store = FileStore(tmp_path / "store", fsync=False)
    campaign, engine, session, runner = await allocation(store, tmp_path, then=turns_until(2))
    puts = []

    class Store(MemoryStore):
        def put(self, key, value):
            puts.append(len(value["turns"]))
            if len(puts) == 2 and len(value["turns"]) == 2:
                raise OSError("the disk is full")
            campaign.store.put(key, value)

        def get(self, key, default=None):
            return campaign.store.get(key, default)

        def delete(self, key):
            campaign.store.delete(key)

    runner.store = Store()
    report = await AgentHost(runner, stagger=FAST, campaign=campaign).run([Agent("a", "go")])
    assert report.outcomes == {"left": 1}
    events, outputs = [], {}
    runner.on_turn = events.append
    report = await AgentHost(runner, stagger=FAST, campaign=campaign, on_done=kept(outputs)).run([Agent("a", "go")])
    await runner.aclose()
    await session.close()
    assert report.outcomes == {"done": 1}
    assert [(e.n, e.resend) for e in events] == [(1, 1)]
    assert ("a", "turn 1") in engine.started
    assert engine.conversation("a") == outputs["a"][1].messages


@pytest.mark.parametrize("keep_failed", [True, False])
async def test_in_a_campaign_a_failed_agents_state_is_kept_unless_told(tmp_path, keep_failed):
    store = FileStore(tmp_path / "store", fsync=False)
    campaign, engine, session, runner = await allocation(
        store, tmp_path, then=turns_until(3), keep_failed=keep_failed
    )
    engine.fail["turn 2"] = 1
    report = await AgentHost(runner, stagger=FAST, campaign=campaign).run([Agent("a", "go")])
    await runner.aclose()
    await session.close()
    assert report.outcomes == {"failed": 1}
    assert campaign.store.keys() == (["remote/a"] if keep_failed else [])


async def test_a_campaigns_bound_on_model_calls_is_checked_before_each_turn(tmp_path):
    store = FileStore(tmp_path / "store", fsync=False)
    await Campaign(store, "c").open(limits={"max_model_calls": 2})
    campaign, engine, session, runner = await allocation(store, tmp_path, then=lambda a, r: "more")
    report = await AgentHost(runner, stagger=FAST, campaign=campaign).run([Agent("a", "go")])
    await runner.aclose()
    await session.close()
    assert report.outcomes == {"failed": 1}
    assert report.agents[0].error.startswith("ModelCallLimitExceeded: agent 'a' has made 2 model calls")
    assert runner.stats()["turns_sent"] == 2 and report.agents[0].model_calls == 2


class FailingStatePuts(FileStore):
    def put(self, key, value, *args, **kwargs):
        if "/state/" in key:
            raise OSError("the disk is full")
        return super().put(key, value, *args, **kwargs)


async def test_in_a_campaign_a_put_that_fails_makes_the_agent_leave(tmp_path):
    store = FailingStatePuts(tmp_path / "store", fsync=False)
    campaign, engine, session, runner = await allocation(store, tmp_path)
    report = await AgentHost(runner, stagger=FAST, campaign=campaign).run([Agent("a", "go")])
    await runner.aclose()
    await session.close()
    assert report.outcomes == {"left": 1}
    assert engine.agents == {"a": AgentState.STOPPED}


# --- telemetry and pickling -------------------------------------------------------------


async def test_each_send_is_a_span(engine, session, span_exporter):
    engine.end["turn 1"] = 1
    runner = RemoteRunner(session, spec_for(), then=turns_until(2))
    await run_agents(runner, [Agent("a", "go")])
    spans = [s for s in span_exporter.get_finished_spans() if s.name == "flowgentic.turn"]
    assert len(spans) == 3
    attrs = [dict(s.attributes) for s in spans]
    assert [a["flowgentic.task.uid"].endswith("_r1") for a in attrs] == [False, False, True]
    assert attrs[1]["flowgentic.turn.key"] == attrs[2]["flowgentic.turn.key"]
    assert all(a["gen_ai.agent.id"] == "a" for a in attrs)
    assert attrs[0]["gen_ai.usage.input_tokens"] == 1 and attrs[0]["flowgentic.turn.model_calls"] == 1
    assert [a["flowgentic.turn.usage.partial"] for a in attrs] == [False, True, False]
    assert [s.status.is_ok for s in spans] == [True, False, True]
    assert "error.type" in attrs[1]


def test_records_outputs_and_errors_pickle():
    record = TurnRecord(0, "t/0", "flowgentic.turn/t/0", "go", "a re: go", (assistant("a re: go"),))
    output = RemoteOutput("a re: go", (record,))
    assert pickle.loads(pickle.dumps(output)) == output
    error = TurnFailed("it failed", agent_id="a", key="t/0", uid="u", result=object(), cause=ValueError("x"))
    again = pickle.loads(pickle.dumps(error))
    assert again.args == ("it failed",) and again.agent_id == "a" and again.key == "t/0"
    assert again.result is None and again.cause == "ValueError('x')"
    assert isinstance(pickle.loads(pickle.dumps(SessionEnded("s", agent_id="a"))), SessionEnded)
    assert pickle.loads(pickle.dumps(AgentNotStarted("n", agent_id="a"))).agent_id == "a"
    assert isinstance(TurnLimitExceeded("x"), RuntimeError)


# --- edges: leaves, stops and the store's calls ------------------------------------------


async def test_an_agent_that_leaves_while_its_last_stop_waits_keeps_its_state(tmp_path):
    """It had finished, but its host records it as left: the next process
    finds its state, and ends it with no turn sent."""
    store = FileStore(tmp_path / "store", fsync=False)
    campaign, engine, session, runner = await allocation(store, tmp_path, then=turns_until(2))
    engine.stop_gate = asyncio.Event()
    host = AgentHost(runner, stagger=FAST, campaign=campaign)
    await host.start()
    host.submit(Agent("a", "go"))
    await until(lambda: engine.stops)  # finished: its stop waits
    report = await host.stop(leave=True)
    engine.stop_gate.set()
    await runner.aclose()
    await session.close()
    assert report.outcomes == {"left": 1}
    assert campaign.store.keys() == ["remote/a"]

    campaign, engine, session, runner = await allocation(store, tmp_path, then=turns_until(2))
    outputs = {}
    report = await AgentHost(runner, stagger=FAST, campaign=campaign, on_done=kept(outputs)).run([Agent("a", "go")])
    await runner.aclose()
    await session.close()
    assert report.outcomes == {"done": 1}
    assert [t.input for t in outputs["a"][1].turns] == ["go", "turn 1"]
    assert engine.specs == [] and runner.stats()["turns_sent"] == 0
    assert campaign.store.keys() == []


@pytest.mark.parametrize("keep_failed", [True, False])
async def test_a_put_that_fails_in_a_campaign_keeps_the_last_state_saved(tmp_path, keep_failed):
    """The host makes the agent leave, whatever ``keep_failed``: the next
    process goes on from the last turn saved, and sends the next again."""
    store = FileStore(tmp_path / "store", fsync=False)
    campaign, engine, session, runner = await allocation(
        store, tmp_path, then=turns_until(3), keep_failed=keep_failed
    )
    puts = []
    put = campaign.store.put

    def failing_put(key, value):
        puts.append(len(value["turns"]))
        if len(puts) == 2:
            raise OSError("the disk is full")
        put(key, value)

    campaign.store.put = failing_put
    report = await AgentHost(runner, stagger=FAST, campaign=campaign).run([Agent("a", "go")])
    await runner.aclose()
    await session.close()
    assert report.outcomes == {"left": 1}
    assert [t["input"] for t in campaign.store.get("remote/a")["turns"]] == ["go"]

    campaign, engine, session, runner = await allocation(store, tmp_path, then=turns_until(3))
    outputs = {}
    report = await AgentHost(runner, stagger=FAST, campaign=campaign, on_done=kept(outputs)).run([Agent("a", "go")])
    await runner.aclose()
    await session.close()
    assert report.outcomes == {"done": 1}
    assert [t.input for t in outputs["a"][1].turns] == ["go", "turn 1", "turn 2"]
    assert engine.specs[0].initial_messages == [user("go"), assistant("a re: go")]


async def test_in_a_campaign_the_state_goes_once_the_end_is_recorded(tmp_path):
    store = FileStore(tmp_path / "store", fsync=False)
    campaign, engine, session, runner = await allocation(store, tmp_path)
    seen = []

    def done(result, output):
        seen.append(campaign.store.keys())

    report = await AgentHost(runner, stagger=FAST, campaign=campaign, on_done=done).run([Agent("a", "go")])
    await runner.aclose()
    await session.close()
    assert report.outcomes == {"done": 1}
    assert seen == [["remote/a"]]  # on_done comes before the record, the delete after
    assert campaign.store.keys() == []


async def test_a_finished_agent_holds_its_slot_until_the_engine_has_stopped_it(engine, session):
    engine.stop_gate = asyncio.Event()
    runner = RemoteRunner(session, spec_for())
    host = AgentHost(runner, stagger=FAST, max_live_agents=1)
    await host.start()
    for i in range(2):
        host.submit(Agent(f"agent-{i}", "go"))
    await until(lambda: engine.stops)
    await settle()
    assert [s.agent_id for s in engine.specs] == ["agent-0"]  # the second waits for the slot
    engine.stop_gate.set()
    report = await host.stop()
    await runner.aclose()
    assert report.outcomes == {"done": 2} and engine.max_alive == 1


async def test_a_cancelled_agent_has_its_state_deleted(engine, session):
    engine.hold("turn 1")
    runner = RemoteRunner(session, spec_for(), then=turns_until(2))
    run = asyncio.ensure_future(runner.start(Agent("a", "go")))
    await until(lambda: ("a", "turn 1") in engine.started)
    assert runner.store.keys() == ["remote/a"]
    run.cancel()
    await asyncio.gather(run, return_exceptions=True)
    await runner.aclose()
    assert runner.store.keys() == [] and runner.stats()["store_deletes"] == 1


async def test_a_start_cancelled_on_its_way_is_stopped_once_it_has_started(engine, session):
    engine.start_gate = asyncio.Event()
    runner = RemoteRunner(session, spec_for())
    run = asyncio.ensure_future(runner.start(Agent("a", "go")))
    await until(lambda: engine.specs)
    run.cancel()
    await asyncio.gather(run, return_exceptions=True)
    engine.start_gate.set()
    await runner.aclose()
    stats = runner.stats()  # counted by the time aclose returns
    assert (stats["agents_started"], stats["agents_stopped"], stats["turns_sent"]) == (1, 1, 0)
    assert engine.agents == {"a": AgentState.STOPPED}


async def test_aclose_stops_an_agent_whose_turn_runs(engine, session):
    engine.hold("go")
    runner = RemoteRunner(session, spec_for())
    run = asyncio.ensure_future(runner.start(Agent("a", "go")))
    await until(lambda: ("a", "go") in engine.started)
    await runner.aclose()
    assert engine.stops == [(["a"], 0.0)]
    with pytest.raises(TurnFailed, match="agent stopped"):
        await run


async def test_an_agent_the_backend_reports_dead_starts_again(engine, session):
    engine.quiet_end["turn 1"] = 1
    runner = RemoteRunner(session, spec_for(), then=turns_until(2))
    report, outputs = await run_agents(runner, [Agent("a", "go")])
    assert report.outcomes == {"done": 1}
    assert [t.uid.endswith("_r1") for t in outputs["a"][1].turns] == [False, True]
    assert runner.stats()["sessions_ended"] == 1 and len(engine.specs) == 2


async def test_partial_usage_is_counted(engine, session):
    engine.partial.add("go")
    runner = RemoteRunner(session, spec_for())
    await run_agents(runner, [Agent("a", "go")])
    stats = runner.stats()
    assert stats["usage_partial"] == 1 and stats["model_calls"] == 1


# new_messages start after the prompt, as the contract asks since
# radical-cybertools/rhapsody#195, or with it first, as engines did before:
# the runner keeps the same turn either way.
@pytest.mark.parametrize("prompt_in_new", [False, True])
async def test_a_turn_is_kept_the_same_with_the_prompt_in_new_messages_or_not(tmp_path, prompt_in_new):
    engine = Engine(prompt_in_new=prompt_in_new)
    session = session_on(engine, tmp_path)
    engine.end["turn 1"] = 1
    runner = RemoteRunner(session, spec_for(), then=turns_until(2))
    report, outputs = await run_agents(runner, [Agent("a", "go")])
    await session.close()
    output = outputs["a"][1]
    assert output.turns[0].new_messages == (assistant("a re: go"),)
    assert engine.specs[1].initial_messages == [user("go"), assistant("a re: go")]
    assert engine.conversation("a") == output.messages


async def test_a_turn_that_suspends_on_tool_calls_fails_its_agent(engine, session):
    # D3: the turn ends DONE with pending_tool_calls, which this runner does not run yet.
    engine.suspend("go")
    runner = RemoteRunner(session, spec_for())
    report, outputs = await run_agents(runner, [Agent("a", "go")])
    assert report.outcomes == {"failed": 1} and outputs["a"][1] is None
    error = report.agents[0].error
    assert error.startswith("TurnFailed: turn ") and "of agent 'a'" in error
    assert "suspended on tool calls for the owner to run" in error
    stats = runner.stats()
    assert (stats["turns_failed"], stats["turns_done"], stats["restarts"]) == (1, 0, 0)
    assert engine.agents == {"a": AgentState.STOPPED} and stats["agents_stopped"] == 1


async def test_the_store_is_called_off_the_event_loop_unless_told(engine, session):
    import threading

    threads = []

    class Store(MemoryStore):
        def put(self, key, value):
            threads.append(threading.current_thread())
            super().put(key, value)

    for store_threads in (8, 0):
        runner = RemoteRunner(session, spec_for(), store=Store(), store_threads=store_threads)
        await run_agents(runner, [Agent(f"a{store_threads}", "go")])
        await runner.aclose()
    assert threads[0] is not threading.main_thread() and threads[1] is threading.main_thread()


async def test_a_cancel_during_a_put_lets_the_put_end_then_deletes(engine, session):
    import threading

    gate, calls = threading.Event(), []

    class Store(MemoryStore):
        def put(self, key, value):
            calls.append("put on its way")
            gate.wait(10)
            super().put(key, value)
            calls.append("put")

        def delete(self, key):
            super().delete(key)
            calls.append("delete")

    runner = RemoteRunner(session, spec_for(), store=Store())
    run = asyncio.ensure_future(runner.start(Agent("a", "go")))
    await until(lambda: calls)
    run.cancel()
    await asyncio.gather(run, return_exceptions=True)
    gate.set()
    await runner.aclose()
    assert calls == ["put on its way", "put", "delete"] and runner.store.keys() == []


@pytest.mark.parametrize("where", ["on_turn", "then"])
async def test_a_listener_or_then_that_raises_fails_the_agent_and_stops_it(engine, session, where):
    def broken(*args):
        raise LookupError("broken")

    runner = RemoteRunner(session, spec_for(), **{where: broken})
    report, _ = await run_agents(runner, [Agent("a", "go")])
    assert report.outcomes == {"failed": 1} and report.agents[0].error == "LookupError: broken"
    assert engine.agents == {"a": AgentState.STOPPED} and runner.store.keys() == []


async def test_runners_that_share_a_store_keep_their_states_under_their_prefixes(engine, session):
    store = MemoryStore()
    first = RemoteRunner(session, spec_for(), store=store, key_prefix="one/", then=turns_until(2))
    second = RemoteRunner(session, spec_for(), store=store, key_prefix="two/", then=turns_until(2))
    held = [engine.hold("turn 1")]
    runs = [asyncio.ensure_future(r.start(Agent(i, "go"))) for r, i in ((first, "a"), (second, "b"))]
    await until(lambda: {("a", "turn 1"), ("b", "turn 1")} <= engine.started)
    assert store.keys() == ["one/a", "two/b"]
    held[0].set()
    await asyncio.gather(*runs)
    assert store.keys() == []


async def test_a_resumed_agent_at_its_turn_limit_fails_before_any_start(tmp_path):
    store = FileStore(tmp_path / "store", fsync=False)
    campaign, engine, session, runner = await allocation(store, tmp_path, then=turns_until(3))
    engine.hold("turn 2")
    host = AgentHost(runner, stagger=FAST, campaign=campaign)
    await host.start()
    host.submit(Agent("a", "go"))
    await until(lambda: ("a", "turn 2") in engine.started)
    await host.stop(leave=True)
    await runner.aclose()
    await session.close()

    campaign, engine, session, runner = await allocation(
        store, tmp_path, then=turns_until(3), max_turns=2, keep_failed=False
    )
    report = await AgentHost(runner, stagger=FAST, campaign=campaign).run([Agent("a", "go")])
    await runner.aclose()
    await session.close()
    assert report.outcomes == {"failed": 1}
    assert report.agents[0].error.startswith("TurnLimitExceeded: agent 'a' asked for turn 3")
    assert engine.specs == [] and campaign.store.keys() == []


async def test_a_dragon_like_engine_in_a_campaign_keeps_or_deletes_by_keep_failed(tmp_path):
    for keep_failed in (True, False):
        store = FileStore(tmp_path / f"store-{keep_failed}", fsync=False)
        campaign = Campaign(store, "c")
        engine = Engine(takes_history=False)
        session = session_on(engine, tmp_path)
        engine.end["turn 1"] = 1
        runner = RemoteRunner(
            session, spec_for(), store=campaign.store, then=turns_until(2), keep_failed=keep_failed
        )
        report = await AgentHost(runner, stagger=FAST, campaign=campaign).run([Agent("a", "go")])
        await runner.aclose()
        await session.close()
        assert report.agents[0].error.startswith("SessionEnded:")
        assert campaign.store.keys() == (["remote/a"] if keep_failed else [])
