"""What both sides share: a2a-hpc's API, loaded on demand, and the SDK's objects
it hands over, read and made without importing the SDK.

a2a-hpc's seam passes the a2a-sdk's own objects: a request's message, a task,
a task's updater, and the SDK's errors. This package imports ``a2a_hpc.api``
alone, so it uses those objects as they come: it reads their fields, makes a
message with the updater's ``new_agent_message`` and adds text parts to it,
names a task's state from its enum's descriptor, and knows the SDK's errors by
their class names.
"""

from __future__ import annotations

import importlib.metadata
import re
from types import ModuleType
from typing import Any

# a2a-hpc's API version is its minor: within one, names are only added.
_MINOR = (0, 1)

INSTALL = (
	"pip install -r requirements-a2a.txt, from Flowgentic's repository: a2a-hpc "
	"is not on PyPI yet"
)


def api() -> ModuleType:
	"""``a2a_hpc.api``, once a2a-hpc of the right minor is found: ``ImportError``
	otherwise. Imported on first use, as it imports the a2a-sdk, gRPC and
	uvicorn."""
	try:
		from a2a_hpc import api as module
	except ImportError as exc:
		raise ImportError(
			f"flowgentic.a2a needs a2a-hpc {_MINOR[0]}.{_MINOR[1]} ({INSTALL})"
		) from exc
	try:
		version = importlib.metadata.version("a2a-hpc")
	except importlib.metadata.PackageNotFoundError:  # a checkout on the path
		return module
	found = re.match(r"(\d+)\.(\d+)", version)
	if found is None or (int(found[1]), int(found[2])) != _MINOR:
		raise ImportError(
			f"flowgentic.a2a needs a2a-hpc {_MINOR[0]}.{_MINOR[1]}, not {version} "
			f"({INSTALL})"
		)
	return module


# --- the SDK's objects ------------------------------------------------------------


def texts(parts: Any) -> list[str]:
	"""The text of each text part, in order."""
	return [p.text for p in parts if p.HasField("text")]


def others(parts: Any) -> list[Any]:
	"""The parts that are not text: data, files, raw bytes."""
	return [p for p in parts if not p.HasField("text")]


def state(task: Any) -> str:
	"""A task's state, as its name without ``TASK_STATE_``: ``COMPLETED``,
	``FAILED``, ``INPUT_REQUIRED`` and so on."""
	field = task.status.DESCRIPTOR.fields_by_name["state"]
	value = field.enum_type.values_by_number.get(task.status.state)
	name = value.name if value is not None else str(task.status.state)
	return name.removeprefix("TASK_STATE_")


def status_text(task: Any) -> str:
	"""The text of a task's status message, if it has one."""
	if not task.status.HasField("message"):
		return ""
	return "".join(texts(task.status.message.parts))


def sdk_error(exc: BaseException, *names: str) -> bool:
	"""Whether ``exc`` is one of the a2a-sdk's errors of those class names, or
	a subclass of one: ``A2AError`` for any of them."""
	return any(
		k.__name__ in names and k.__module__.split(".", 1)[0] == "a2a"
		for k in type(exc).__mro__
	)


def say(updater: Any, text: str) -> Any:
	"""A message of the task's agent, with ``text`` as its one part."""
	message = updater.new_agent_message([])
	message.parts.add(text=text)
	return message


def text_parts(updater: Any, text: str) -> list[Any]:
	"""``text`` as a list of one text part, as an artifact takes it."""
	return list(say(updater, text).parts)
