"""Loopback a2a-hpc endpoints and clients for the tests of ``flowgentic.a2a``,
built from a2a-hpc's stable API (``a2a_hpc.api``) alone, as the package is.

The tests that need a2a-hpc skip without it, as in Flowgentic's main CI jobs,
where it is not installed: ``requirements-a2a.txt`` installs it. With
``FLOWGENTIC_A2A_REQUIRED=1``, as in the CI job that installs it, they fail
instead, so that they cannot pass by skipping."""

from __future__ import annotations

import contextlib
import os


def a2a_api():
	"""``a2a_hpc.api``; skips the test without a2a-hpc, unless it is required."""
	import pytest

	if os.environ.get("FLOWGENTIC_A2A_REQUIRED") == "1":
		import a2a_hpc.api

		return a2a_hpc.api
	return pytest.importorskip("a2a_hpc.api")


def settings(name: str = "e0", **endpoint):
	"""An endpoint's settings on 127.0.0.1, any free port, no TLS, no token."""
	api = a2a_api()
	endpoint.setdefault("port", 0)
	return api.Settings(
		security=api.SecurityConfig(tls=False, jwt=False),
		endpoint=api.EndpointConfig(
			name=name, host="127.0.0.1", public_host="127.0.0.1", **endpoint
		),
	)


def client_for(*endpoints, timeout_s: float = 30.0, **config):
	"""A client of these endpoints, named ``e0``, ``e1``, ... in their order,
	with its receiver on 127.0.0.1."""
	api = a2a_api()
	table = api.Table(
		[api.Entry(f"e{i}", http=ep.http_url) for i, ep in enumerate(endpoints)]
	)
	return api.AgentClient(
		table,
		api.ClientConfig(
			receiver_host="127.0.0.1",
			receiver_public_host="127.0.0.1",
			timeout_s=timeout_s,
			**config,
		),
	)


@contextlib.asynccontextmanager
async def loopback(agents, *, timeout_s: float = 30.0, **endpoint):
	"""One endpoint, ``e0``, serving ``agents``, and a client of it."""
	api = a2a_api()
	async with api.Endpoint(settings(**endpoint), agents=agents) as ep:
		async with client_for(ep, timeout_s=timeout_s) as client:
			yield ep, client


class Later:
	"""A client that is not there yet: the served agents' transport needs a
	client, and the client the endpoint's address, known once it serves."""

	def __init__(self) -> None:
		self.client = None

	async def call(self, *args, **kwargs):
		return await self.client.call(*args, **kwargs)

	async def get_task(self, *args, **kwargs):
		return await self.client.get_task(*args, **kwargs)

	async def cancel(self, *args, **kwargs):
		return await self.client.cancel(*args, **kwargs)
