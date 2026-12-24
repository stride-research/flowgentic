"""A LangGraph run with a checkpointer is freed when it ends.

LangGraph 1.3's loop keeps a bound method of its own as an attribute, so a
finished run waits for the cycle collector; importing ``flowgentic.langgraph``
makes the loop drop it on exit. Each check runs with the collector off, so only
reference counts can free the run.
"""

import gc
import weakref

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

import flowgentic.langgraph  # noqa: F401  (installs the fix)
from flowgentic.langgraph import _loop_cycle


def answer(state: MessagesState) -> dict:
	return {"messages": [AIMessage("done")]}


async def aanswer(state: MessagesState) -> dict:
	return {"messages": [AIMessage("done")]}


def graph(node):
	g = StateGraph(MessagesState)
	g.add_node("answer", node)
	g.add_edge(START, "answer")
	g.add_edge("answer", END)
	return g.compile(checkpointer=InMemorySaver())


@pytest.mark.parametrize("durability", ["sync", "async", "exit"])
async def test_an_async_run_is_freed_when_it_ends_and_keeps_its_checkpoint(durability):
	app = graph(aanswer)
	config = {"configurable": {"thread_id": "t"}}
	gc.collect()
	gc.disable()
	try:
		out = await app.ainvoke(
			{"messages": [HumanMessage("go")]}, config, durability=durability
		)
		kept = [weakref.ref(m) for m in out["messages"]]
		del out
		assert [m() for m in kept] == [None, None]
	finally:
		gc.enable()
	state = await app.aget_state(config)
	assert [m.content for m in state.values["messages"]] == ["go", "done"]


@pytest.mark.parametrize("durability", ["sync", "async", "exit"])
def test_a_sync_run_is_freed_when_it_ends_and_keeps_its_checkpoint(durability):
	app = graph(answer)
	config = {"configurable": {"thread_id": "t"}}
	gc.collect()
	gc.disable()
	try:
		out = app.invoke(
			{"messages": [HumanMessage("go")]}, config, durability=durability
		)
		kept = [weakref.ref(m) for m in out["messages"]]
		del out
		assert [m() for m in kept] == [None, None]
	finally:
		gc.enable()
	state = app.get_state(config)
	assert [m.content for m in state.values["messages"]] == ["go", "done"]


def test_installing_twice_wraps_the_exits_once():
	from langgraph.pregel import _loop

	before = (_loop.SyncPregelLoop.__exit__, _loop.AsyncPregelLoop.__aexit__)
	_loop_cycle.install()
	assert (_loop.SyncPregelLoop.__exit__, _loop.AsyncPregelLoop.__aexit__) == before


class Loop:
	def put(self):
		pass


def test_only_a_bound_method_of_the_loop_itself_is_cleared():
	loop, other = Loop(), Loop()
	loop._checkpointer_put_after_previous = other.put
	_loop_cycle._clear(loop)
	assert loop._checkpointer_put_after_previous == other.put
	loop._checkpointer_put_after_previous = loop.put
	_loop_cycle._clear(loop)
	assert loop._checkpointer_put_after_previous is None


def test_only_a_finished_checkpoint_save_is_cleared():
	from concurrent.futures import Future

	loop = Loop()
	loop._put_checkpoint_fut = pending = Future()
	_loop_cycle._clear(loop)
	assert loop._put_checkpoint_fut is pending
	pending.set_result(None)
	_loop_cycle._clear(loop)
	assert loop._put_checkpoint_fut is None
