"""
What a plain install of Flowgentic can import, and what each extra adds.

Each check runs in its own interpreter, with the extras' packages made
unimportable, as on a machine where they are not installed.
"""

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest


def run_without(blocked: list[str], code: str) -> subprocess.CompletedProcess:
	"""Run ``code`` in a new interpreter in which ``blocked`` cannot be imported."""
	prelude = textwrap.dedent(f"""
		import sys

		class BlockImports:
		    def find_spec(self, fullname, path, target=None):
		        if fullname in {blocked!r}:
		            raise ModuleNotFoundError(f"No module named {{fullname!r}}", name=fullname)

		sys.meta_path.insert(0, BlockImports())
	""")
	return subprocess.run(
		[sys.executable, "-c", prelude + textwrap.dedent(code)],
		capture_output=True,
		text=True,
		check=False,
	)


LANGGRAPH = [
	"langgraph",
	"langchain",
	"langchain_core",
	"langchain_openai",
	"langchain_ollama",
]
ASYNCFLOW = ["radical", "radical.asyncflow"]
MCP = ["mcp", "mcp_types"]
RHAPSODY = ["rhapsody"]
OPENAI = ["openai"]


def test_the_core_needs_no_extra() -> None:
	"""Without any extra, the core imports and works."""
	result = run_without(
		LANGGRAPH + ASYNCFLOW + MCP + RHAPSODY,
		"""
		import flowgentic
		from flowgentic.acceptance import accept
		from flowgentic.store import MemoryStore, RadexStore
		from flowgentic.tools import ToolRuntime, mcp_tool, task_tool
		from flowgentic.tools.service import ToolServiceClient
		flowgentic.configure_logging()
		MemoryStore().put("k", 1)
		print("ok")
		""",
	)
	assert result.returncode == 0, result.stderr
	assert result.stdout.strip() == "ok"


def test_the_asyncflow_path_names_its_extra() -> None:
	result = run_without(ASYNCFLOW, "import flowgentic.agent")
	assert result.returncode != 0
	assert "ModuleNotFoundError" in result.stderr
	assert "install flowgentic[asyncflow]" in result.stderr


def test_the_langgraph_integration_names_its_extras() -> None:
	result = run_without(
		ASYNCFLOW, "from flowgentic.langgraph import LangGraphIntegration"
	)
	assert result.returncode != 0
	assert "install flowgentic[langgraph,asyncflow]" in result.stderr.splitlines()[-1]
	result = run_without(
		LANGGRAPH, "from flowgentic.langgraph import LangGraphIntegration"
	)
	assert result.returncode != 0
	last = result.stderr.splitlines()[-1]
	assert "install flowgentic[langgraph]" in last and "flowgentic[asyncflow]" in last


def test_the_graph_runner_needs_langgraph_only() -> None:
	"""The agent host's LangGraph runner imports without AsyncFlow, and names
	its own extra without LangGraph; the host itself needs neither."""
	result = run_without(
		ASYNCFLOW,
		"""
		from flowgentic.host import AgentHost
		from flowgentic.langgraph import GraphRunner, route_tool_calls
		print("ok")
		""",
	)
	assert result.returncode == 0, result.stderr
	result = run_without(LANGGRAPH, "from flowgentic.langgraph import GraphRunner")
	assert result.returncode != 0
	assert "install flowgentic[langgraph]" in result.stderr.splitlines()[-1]
	result = run_without(LANGGRAPH + ASYNCFLOW, "import flowgentic.host; print('ok')")
	assert result.returncode == 0, result.stderr


def test_a_star_import_of_the_langgraph_parts_needs_langgraph_only() -> None:
	"""``import *`` brings what the installed extras provide: the agent host's
	parts without AsyncFlow, and the AsyncFlow integration too with it."""
	result = run_without(
		ASYNCFLOW,
		"""
		from flowgentic.langgraph import *
		print(sorted(n for n in dir() if not n.startswith("_")))
		""",
	)
	assert result.returncode == 0, result.stderr
	names = result.stdout.strip()
	assert "GraphRunner" in names and "KeyValueSaver" in names
	assert "LangGraphIntegration" not in names
	result = run_without(
		[],
		"""
		from flowgentic.langgraph import *
		print(LangGraphIntegration.__name__, GraphRunner.__name__)
		""",
	)
	assert result.returncode == 0, result.stderr
	assert result.stdout.split() == ["LangGraphIntegration", "GraphRunner"]


def test_the_checkpointer_names_its_extras() -> None:
	result = run_without(LANGGRAPH, "from flowgentic.langgraph import KeyValueSaver")
	assert result.returncode != 0
	assert "install flowgentic[langgraph]" in result.stderr


def test_the_fleet_needs_no_extra() -> None:
	"""The fleet imports and calls a transport with no extra; its OpenAI
	transport names the openai extra, and its LangChain chat model, or a
	LangChain replica, the langgraph extra."""
	result = run_without(
		LANGGRAPH + ASYNCFLOW + MCP + RHAPSODY + OPENAI,
		"""
		import asyncio
		from flowgentic.fleet import Fleet, Reply

		class Echo:
			async def complete(self, messages, tools=None, **kwargs):
				return Reply(messages[-1]["content"].upper())

		reply = asyncio.run(Fleet([Echo()]).ainvoke("a", [{"role": "user", "content": "hi"}]))
		print(reply.content)
		""",
	)
	assert result.returncode == 0, result.stderr
	assert result.stdout.strip() == "HI"
	result = run_without(OPENAI, "from flowgentic.fleet import OpenAITransport; OpenAITransport('m')")
	assert result.returncode != 0
	assert "install flowgentic[openai]" in result.stderr.splitlines()[-1]
	chat_model = """
		from flowgentic.fleet import Fleet, Reply

		class Echo:
			async def complete(self, messages, tools=None, **kwargs):
				return Reply()

		Fleet([Echo()]).chat_model()
		"""
	langchain_replica = """
		from flowgentic.fleet import Fleet

		class ChatModel:
			async def ainvoke(self, messages):
				return None

		Fleet([ChatModel()])
		"""
	for code in (chat_model, langchain_replica):
		result = run_without(LANGGRAPH, code)
		assert result.returncode != 0, code
		assert "install flowgentic[langgraph]" in result.stderr.splitlines()[-1], result.stderr


def test_the_agent_loop_needs_no_extra() -> None:
	"""Flowgentic's own loop runs agents that suspend on a RHAPSODY task, on
	OpenAI-format messages and a transport, with LangChain, LangGraph, the
	openai SDK, AsyncFlow and MCP all blocked, and loads none of them."""
	result = run_without(
		LANGGRAPH + ASYNCFLOW + MCP + OPENAI,
		"""
		import asyncio, sys
		from concurrent.futures import ThreadPoolExecutor
		from rhapsody import Session
		from rhapsody.backends import ConcurrentExecutionBackend
		from flowgentic.fleet import Reply, ToolCall
		from flowgentic.host import Agent, AgentHost
		from flowgentic.loop import LoopRunner
		from flowgentic.tools import ToolRuntime, task_tool

		def double(x: float) -> float:
			return 2 * x

		class Scripted:
			async def complete(self, messages, tools=None, **kwargs):
				results = [m for m in messages if m["role"] == "tool"]
				if not results:
					return Reply(tool_calls=(ToolCall("c1", "double", {"x": 2.0}),))
				return Reply(results[0]["content"])

		async def main():
			session = Session(backends=[await ConcurrentExecutionBackend(ThreadPoolExecutor(2))])
			answers = []
			runner = LoopRunner(Scripted(), [task_tool(double, suspend=True)], runtime=ToolRuntime(session))
			host = AgentHost(runner, on_done=lambda r, out: answers.append(out.messages[-1]["content"]))
			report = await host.run([Agent(f"a{i}", "go") for i in range(3)])
			await session.close()
			return report, answers

		report, answers = asyncio.run(main())
		loaded = sorted(
			m for m in sys.modules
			if m.split(".")[0] in {"langchain_core", "langgraph", "langchain", "openai"}
		)
		print(report.outcomes, sum(a.suspensions for a in report.agents), answers, loaded)
		""",
	)
	assert result.returncode == 0, result.stderr
	assert result.stdout.strip() == "{'done': 3} 3 ['4.0', '4.0', '4.0'] []"


def test_the_agents_path_imports_without_langgraph() -> None:
	"""The parts of the agents-at-scale path import with LangGraph, LangChain and
	the openai SDK blocked, and load none of them: the loop, the fleet and its
	default transport, which calls a server, the tools, the tool service, the
	host and the store."""
	result = run_without(
		LANGGRAPH + OPENAI,
		"""
		import asyncio, json, sys
		from pathlib import Path
		import httpx
		import flowgentic.fleet, flowgentic.host, flowgentic.loop, flowgentic.store
		import flowgentic.tools, flowgentic.tools.mcp, flowgentic.tools.service
		from flowgentic.fleet import Fleet, HTTPTransport

		Fleet([HTTPTransport("m", base_url="http://node-1:8000/v1")])
		answer = {"choices": [{"message": {"role": "assistant", "content": "hi"}}]}
		server = httpx.MockTransport(lambda request: httpx.Response(200, json=answer))
		transport = HTTPTransport(
			"m", base_url="http://node-1:8000/v1", client=httpx.AsyncClient(transport=server)
		)
		reply = asyncio.run(transport.complete([{"role": "user", "content": "hi"}]))
		print(reply.content, sorted(
			m for m in sys.modules
			if m.split(".")[0] in {"langchain_core", "langgraph", "langchain", "openai"}
		))
		""",
	)
	assert result.returncode == 0, result.stderr
	assert result.stdout.strip() == "hi []"


def test_the_agents_extra_installs_the_path_without_langgraph() -> None:
	"""``flowgentic[agents]``: RHAPSODY and MCP. The fleet's default transport
	needs httpx, which the core has; the openai SDK is the ``openai`` extra's,
	for ``OpenAITransport``. LangGraph is the ``langgraph`` extra's, and the
	AsyncFlow demos' ``examples`` keep it. The ``otlp`` extra adds the SDK and
	its OTLP/HTTP exporter, for ``flowgentic.otlp``."""
	import tomllib

	pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
	project = tomllib.loads(pyproject.read_text())["project"]
	extras = project["optional-dependencies"]
	assert any(d.startswith("httpx") for d in project["dependencies"])
	assert extras["agents"] == ["flowgentic[rhapsody,mcp]"]
	assert extras["dev"][0] == "flowgentic[examples,agents,openai,otlp]"
	assert [d.split(">")[0] for d in extras["otlp"]] == [
		"opentelemetry-sdk",
		"opentelemetry-exporter-otlp-proto-http",
	]
	assert "langgraph" in extras["examples"][0]


def test_the_fleet_imports_with_a_star_without_langchain() -> None:
	"""``from flowgentic.fleet import *`` works on the agents extra.
	``FleetChatModel``, LangChain's, is not there, ``hasattr`` says so, and
	naming it says which extra to install."""
	result = run_without(
		LANGGRAPH,
		"""
		import flowgentic.fleet as fleet
		from flowgentic.fleet import *
		print(hasattr(fleet, "FleetChatModel"), "FleetChatModel" in fleet.__all__)
		try:
			fleet.FleetChatModel
		except AttributeError as exc:
			print(exc)
		""",
	)
	assert result.returncode == 0, result.stderr
	first, second = result.stdout.strip().splitlines()
	assert first == "False False"
	assert "install flowgentic[langgraph]" in second


def test_the_fleet_still_names_fleet_chat_model_with_langchain() -> None:
	pytest.importorskip("langchain_core")
	import flowgentic.fleet
	import flowgentic.langchain

	assert flowgentic.fleet.FleetChatModel is flowgentic.langchain.FleetChatModel


def test_the_examples_graph_version_names_its_extra() -> None:
	"""``campaign.py --runner graph`` on the agents extra stops at once, saying
	which extra to install."""
	example = Path(__file__).resolve().parents[2] / "examples" / "agents-at-scale" / "campaign.py"
	result = run_without(
		LANGGRAPH,
		f"""
		import importlib.util
		spec = importlib.util.spec_from_file_location("campaign", {str(example)!r})
		module = importlib.util.module_from_spec(spec)
		spec.loader.exec_module(module)
		module.main(["--runner", "graph", "--agents", "1"])
		""",
	)
	assert result.returncode != 0
	assert "install flowgentic[langgraph]" in result.stderr.strip().splitlines()[-1]


@pytest.mark.parametrize(
	"missing", ["langchain_core", "langchain_openai", "langchain_ollama"]
)
def test_chat_provider_names_its_extra(missing: str) -> None:
	result = run_without([missing], "from flowgentic.utils import ChatLLMProvider")
	assert result.returncode != 0
	assert "install flowgentic[langgraph]" in result.stderr.splitlines()[-1]


def test_the_mcp_pool_names_its_extra() -> None:
	for blocked in (MCP, ["mcp_types"]):
		result = run_without(blocked, "import flowgentic.tools.mcp")
		assert result.returncode != 0
		assert "install flowgentic[mcp]" in result.stderr.splitlines()[-1], blocked


def test_the_door_names_its_extra() -> None:
	for blocked in (MCP, ["mcp_types"]):
		result = run_without(blocked, "import flowgentic.door")
		assert result.returncode != 0
		assert "install flowgentic[mcp]" in result.stderr.splitlines()[-1], blocked


TASK = """
import asyncio
from flowgentic.tools import ToolRuntime, task_tool

def double(x):
	return 2 * x

async def main():
	await ToolRuntime(session=object()).submit(task_tool(double), "a", "c1", {"x": 1})

asyncio.run(main())
"""


def test_task_tools_name_their_extra_when_they_run() -> None:
	result = run_without(RHAPSODY, TASK)
	assert result.returncode != 0
	assert "install flowgentic[rhapsody]" in result.stderr.splitlines()[-1]
	result = run_without(["rhapsody.api"], TASK)  # a broken install, not a missing one
	assert result.stderr.splitlines()[-1] == "ModuleNotFoundError: No module named 'rhapsody.api'"


def test_langgraph_tools_need_langgraph_only() -> None:
	result = run_without(
		ASYNCFLOW + MCP + RHAPSODY,
		"""
		from flowgentic.langgraph import bind_tools
		from flowgentic.tools import ToolRuntime, task_tool
		print("ok")
		""",
	)
	assert result.returncode == 0, result.stderr


def test_chat_provider_imports_without_asyncflow() -> None:
	result = run_without(ASYNCFLOW, "from flowgentic.utils import ChatLLMProvider")
	assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
	("module", "missing"),
	[
		("flowgentic.agent", "opentelemetry"),
		("flowgentic.agent", "radical.asyncflow.data"),
		("flowgentic.langgraph.main", "radical.asyncflow.data"),
		("flowgentic.langgraph", "langgraph.types"),
		("flowgentic.langgraph", "langgraph.checkpoint.base"),
		("flowgentic.utils", "langchain_core.language_models"),
		("flowgentic.langchain", "langchain_core.messages"),
		("flowgentic.tools.mcp", "mcp.client"),
		("flowgentic.tools.mcp", "anyio"),
		("flowgentic.door", "mcp.server.mcpserver"),
	],
)
def test_other_import_errors_are_not_reworded(module: str, missing: str) -> None:
	result = run_without([missing], f"import {module}")
	assert result.returncode != 0
	assert (
		result.stderr.splitlines()[-1]
		== f"ModuleNotFoundError: No module named {missing!r}"
	)


def test_the_package_marks_itself_typed():
	"""Type checkers read a package's annotations only if it ships ``py.typed``
	(PEP 561), and the build includes it as package data."""
	from importlib.resources import files

	assert (files("flowgentic") / "py.typed").is_file()


A2A = ["a2a_hpc", "a2a"]


def test_the_a2a_package_imports_without_a2a_hpc() -> None:
	"""``flowgentic.a2a`` imports a2a-hpc only when its transport or its agents
	are made, and then says how to install it."""
	result = run_without(
		A2A,
		"""
		import sys
		import flowgentic.a2a
		from flowgentic.a2a import A2AAgents, FlowgenticAgents
		assert "a2a_hpc" not in sys.modules and "a2a" not in sys.modules
		try:
			A2AAgents(object())
		except ImportError as exc:
			print(exc)
		""",
	)
	assert result.returncode == 0, result.stderr
	assert "requirements-a2a.txt" in result.stdout


REMOTE = """
import sys

import flowgentic.remote
from flowgentic.remote import RemoteRunner

assert "rhapsody" not in sys.modules
RemoteRunner(object(), lambda agent: None)
"""


@pytest.mark.parametrize("blocked", [RHAPSODY, ["rhapsody.backends.agents"]])
def test_remote_agents_import_without_rhapsody_and_name_what_to_install(
	blocked: list[str],
) -> None:
	"""``flowgentic.remote`` imports without RHAPSODY; a runner, made without
	RHAPSODY's agent contract, says how to install it."""
	result = run_without(blocked, REMOTE)
	assert result.returncode != 0
	last = result.stderr.splitlines()[-1]
	assert last.startswith("ModuleNotFoundError: Flowgentic's remote agents need")
	assert "requirements-rhapsody-agents.txt" in last
