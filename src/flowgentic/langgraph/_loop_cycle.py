"""Free a finished LangGraph run when it ends, not when the cycle collector runs.

Since LangGraph 1.3, a run with a checkpointer refers to itself, in two ways:

- the loop keeps its own bound method ``_put_checkpoint_after_previous`` as the
  attribute ``_checkpointer_put_after_previous``;
- a synchronous run keeps its last checkpoint save, ``_put_checkpoint_fut``, a
  ``concurrent.futures.Future`` whose done callback, the loop's bound method
  ``_record_put_checkpoint_error``, the future keeps after calling it.

So when the run ends, its ``PregelLoop``, with its channels (the agent's
messages), runtime and tasks, is not freed: it waits for Python's cycle
collector. An agent's run lasts as long as its tool calls, which on HPC can be
minutes, so by the time it ends its loop has usually reached the oldest
generation, which is collected least often. Across many agents, finished runs
pile up between collections.

When a loop exits, Flowgentic sets the first attribute to ``None``, as LangGraph
itself does for a loop without a checkpointer, and the second too once the save
is done. LangGraph reads both only while the run goes on; checkpoint saves
still pending at exit were handed the bound method when they were submitted,
and the loop's exit waits for them. Before 1.3, LangGraph kept neither
reference, so clearing them there changes nothing.

This patches a private LangGraph module for the whole process. Remove it once
LangGraph's loop no longer refers to itself: the tests in
``tests/unit/scale/test_langgraph_loop_cycle.py`` then pass without it.
"""

import functools

_PUT = "_checkpointer_put_after_previous"
_FUT = "_put_checkpoint_fut"
_MARK = "_flowgentic_clears_loop_cycle"


def _clear(loop: object) -> None:
	"""Drop the loop's references to itself, if it keeps them."""
	attrs = getattr(loop, "__dict__", {})
	if getattr(attrs.get(_PUT), "__self__", None) is loop:
		setattr(loop, _PUT, None)
	fut = attrs.get(_FUT)
	done = getattr(fut, "done", None)
	if callable(done) and done():
		setattr(loop, _FUT, None)


def _wrap_exit(cls: type) -> None:
	original = cls.__dict__.get("__exit__")
	if original is None or getattr(original, _MARK, False):
		return

	@functools.wraps(original)
	def __exit__(self: object, *args: object, **kwargs: object) -> object:  # noqa: N807
		try:
			return original(self, *args, **kwargs)
		finally:
			_clear(self)

	setattr(__exit__, _MARK, True)
	cls.__exit__ = __exit__


def _wrap_aexit(cls: type) -> None:
	original = cls.__dict__.get("__aexit__")
	if original is None or getattr(original, _MARK, False):
		return

	@functools.wraps(original)
	async def __aexit__(self: object, *args: object, **kwargs: object) -> object:  # noqa: N807
		try:
			return await original(self, *args, **kwargs)
		finally:
			_clear(self)

	setattr(__aexit__, _MARK, True)
	cls.__aexit__ = __aexit__


def install() -> None:
	"""Make LangGraph's loops drop their reference to themselves on exit.

	Idempotent. Does nothing if LangGraph's loop module is not where it is
	expected.
	"""
	try:
		from langgraph.pregel import _loop
	except ImportError:
		return
	sync_loop = getattr(_loop, "SyncPregelLoop", None)
	async_loop = getattr(_loop, "AsyncPregelLoop", None)
	if isinstance(sync_loop, type):
		_wrap_exit(sync_loop)
	if isinstance(async_loop, type):
		_wrap_aexit(async_loop)
