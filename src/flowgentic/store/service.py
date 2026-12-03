"""A store on a service: one process that holds a ``FileStore`` (or a
dictionary) and serves it to the processes of many jobs, on many machines,
for campaigns that cross them.

Start it where every job can reach it, such as on a login node:

    python -m flowgentic.store.service --root ~/campaigns --listen 127.0.0.1:7461

It writes a token to ``<root>/.token`` (mode 0600) unless given one, and
prints its address. A client, ``ServiceStore(address, token_file=...)``, is a
``KeyValueStore`` that lists its keys and creates a key only if absent, as a
``FileStore`` does, and gives a view whose writes the service refuses
(``StaleEpoch``) once a newer epoch of a campaign is claimed (``fenced``):
it checks and writes under one lock, so a stale holder cannot write between
the two. A ``FileStore`` and the service may take turns on one directory,
but not at once: the service fences only the writes it serves.

What it speaks: frames of a 4-byte length and JSON. A client first sends
the token, then requests; values travel as the bytes a client pickled,
base64-encoded, and the service stores them as they are, never unpickling
them. Nothing is encrypted: listen on a loopback address or a socket file,
and reach it from other machines through an SSH tunnel.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import hmac
import json
import logging
import os

# Values were pickled by the clients of a service that holds their token.
import pickle  # nosec B403
import secrets
import socket
import struct
import threading
from pathlib import Path
from typing import Any

from flowgentic.store import (
	_EPOCH,
	MISSING,
	FileStore,
	MemoryStore,
	StaleEpoch,
)

__all__ = ["ServiceStore", "StoreService", "main"]

log = logging.getLogger(__name__)

_HEADER = struct.Struct(">I")
_MAX_FRAME = 1 << 30  # bytes: a value of up to about 750 MiB, base64-encoded
_ERRORS: dict[str, type[Exception]] = {
	"StaleEpoch": StaleEpoch,
	"KeyError": KeyError,
	"ValueError": ValueError,
}


class StoreService:
	"""Serves ``store``, a ``FileStore`` or a ``MemoryStore``, to the clients
	that know ``token``, on ``address``: ``host:port``, or the path of a
	socket file. ``start`` listens; ``address`` then holds the address taken
	(a port 0 becomes a free one)."""

	def __init__(
		self, store: FileStore | MemoryStore, address: str, token: str
	) -> None:
		if not token:
			raise ValueError("a service needs a token")
		self.store = store
		self.address = address
		self._token = token.encode()
		self._server: asyncio.base_events.Server | None = None
		self._writes = asyncio.Lock()  # a fence's check and its write, at once
		self._newest: dict[str, int] = {}  # each campaign's newest epoch, read

	async def start(self) -> None:
		path = _socket_path(self.address)
		if path is not None:
			with contextlib.suppress(FileNotFoundError):
				os.unlink(path)
			self._server = await asyncio.start_unix_server(self._serve, path=path)
			os.chmod(path, 0o600)
			return
		host, port = _host_port(self.address)
		self._server = await asyncio.start_server(self._serve, host, port)
		bound = self._server.sockets[0].getsockname()
		self.address = f"{host}:{bound[1]}"

	async def stop(self) -> None:
		if self._server is not None:
			self._server.close()
			await self._server.wait_closed()
			self._server = None

	async def serve_forever(self) -> None:
		if self._server is None:
			await self.start()
		async with self._server:
			await self._server.serve_forever()

	async def _serve(
		self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
	) -> None:
		try:
			hello = await _read_frame(reader)
			token = str(hello.get("token", "")).encode()
			if not hmac.compare_digest(token, self._token):
				await _write_frame(
					writer, {"error": "PermissionError", "message": "bad token"}
				)
				return
			await _write_frame(writer, {"ok": True})
			while True:
				try:
					request = await _read_frame(reader)
				except asyncio.IncompleteReadError:
					return  # the client went
				await _write_frame(writer, await self._answer(request))
		except (ConnectionError, asyncio.IncompleteReadError, ValueError) as exc:
			log.debug("store service: a client's connection ended: %s", exc)
		finally:
			writer.close()
			with contextlib.suppress(Exception):
				await writer.wait_closed()

	async def _answer(self, request: dict) -> dict:
		op = request.get("op")
		key = request.get("key", "")
		try:
			if op == "get":
				data = await asyncio.to_thread(self.store.get_pickled, key)
				return {"ok": True, "data": None if data is None else _b64(data)}
			if op == "contains":
				return {
					"ok": True,
					"found": await asyncio.to_thread(self.store.contains, key),
				}
			if op == "keys":
				prefix = request.get("prefix", "")
				return {
					"ok": True,
					"keys": await asyncio.to_thread(self.store.keys, prefix),
				}
			if op in ("put", "create", "delete"):
				return await self._write(op, key, request)
			return {"error": "ValueError", "message": f"no operation {op!r}"}
		except Exception as exc:  # the client's error, not the service's
			return {"error": type(exc).__name__, "message": str(exc)}

	async def _write(self, op: str, key: str, request: dict) -> dict:
		if not isinstance(key, str) or not key:
			raise ValueError("a write names its key")
		fence = request.get("fence")
		async with self._writes:
			if fence is not None:
				await self._check(str(fence[0]), int(fence[1]))
			if op == "delete":
				await asyncio.to_thread(self.store.delete, key)
				return {"ok": True}
			data = base64.b64decode(request["data"])
			if op == "put":
				await asyncio.to_thread(self.store.put_pickled, key, data)
				created = True
			else:
				created = await asyncio.to_thread(self.store.create_pickled, key, data)
			found = _EPOCH.match(key)
			if created and found is not None:
				prefix, n = found.group(1), int(found.group(2))
				self._newest[prefix] = max(await self._newest_of(prefix), n)
			return {"ok": True, "created": created}

	async def _check(self, prefix: str, epoch: int) -> None:
		newest = await self._newest_of(prefix)
		if newest > epoch:
			raise StaleEpoch(
				f"epoch {epoch} of campaign {prefix!r} is stale: "
				f"epoch {newest} holds it"
			)

	async def _newest_of(self, prefix: str) -> int:
		if prefix not in self._newest:
			keys = await asyncio.to_thread(self.store.keys, prefix + "epochs/")
			found = [_EPOCH.match(k) for k in keys]
			self._newest[prefix] = max((int(m.group(2)) for m in found if m), default=0)
		return self._newest[prefix]


class ServiceStore:
	"""A ``KeyValueStore`` on a ``StoreService`` at ``address``, with its
	``token`` or the file that holds it. Each thread keeps a connection of
	its own; a call whose connection broke is made again, once, on a new one.
	A ``create`` made again after its answer was lost answers ``False``.
	``timeout``: seconds a call waits for the service."""

	def __init__(
		self,
		address: str,
		*,
		token: str | None = None,
		token_file: str | os.PathLike[str] | None = None,
		timeout: float = 30.0,
	) -> None:
		if token is None:
			if token_file is None:
				raise ValueError("give the service's token, or the file that holds it")
			token = Path(token_file).expanduser().read_text().strip()
		self.address = address
		self.timeout = timeout
		self._token = token
		self._local = threading.local()

	def get(self, key: str, default: Any = MISSING) -> Any:  # noqa: ANN401
		data = self._call({"op": "get", "key": key})["data"]
		if data is None:
			if default is MISSING:
				raise KeyError(key)
			return default
		# Pickled by a client of the same service, which holds its token.
		return pickle.loads(base64.b64decode(data))  # nosec B301

	def put(self, key: str, value: Any, fence: tuple[str, int] | None = None) -> None:  # noqa: ANN401
		self._call({"op": "put", "key": key, "data": _pickled(value), "fence": fence})

	def create(
		self,
		key: str,
		value: Any,  # noqa: ANN401
		fence: tuple[str, int] | None = None,
	) -> bool:
		"""Put ``value`` under ``key`` if it has none, at once; whether it did."""
		reply = self._call(
			{"op": "create", "key": key, "data": _pickled(value), "fence": fence}
		)
		return bool(reply["created"])

	def delete(self, key: str, fence: tuple[str, int] | None = None) -> None:
		self._call({"op": "delete", "key": key, "fence": fence})

	def contains(self, key: str) -> bool:
		return bool(self._call({"op": "contains", "key": key})["found"])

	def keys(self, prefix: str = "") -> list[str]:
		"""The keys that start with ``prefix``, sorted."""
		return list(self._call({"op": "keys", "prefix": prefix})["keys"])

	def fenced(self, prefix: str, epoch: int) -> _ServiceFenced:
		"""This store, its writes refused by the service once an epoch newer
		than ``epoch`` is claimed for the campaign whose keys start with
		``prefix``."""
		return _ServiceFenced(self, (prefix, epoch))

	def close(self) -> None:
		"""Close this thread's connection."""
		sock = getattr(self._local, "sock", None)
		self._local.sock = None
		if sock is not None:
			sock.close()

	def _call(self, request: dict) -> dict:
		if request.get("fence") is None:
			request.pop("fence", None)
		for attempt in (1, 2):
			sock = self._socket()
			try:
				_send(sock, request)
				reply = _receive(sock)
				break
			except (OSError, ValueError) as exc:
				self.close()
				if attempt == 2:
					raise ConnectionError(
						f"store service at {self.address}: {type(exc).__name__}: {exc}"
					) from exc
		if "error" in reply:
			error = _ERRORS.get(reply["error"], RuntimeError)
			raise error(reply.get("message", reply["error"]))
		return reply

	def _socket(self) -> socket.socket:
		sock = getattr(self._local, "sock", None)
		if sock is not None:
			return sock
		path = _socket_path(self.address)
		if path is not None:
			sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
			target: Any = path
		else:
			host, port = _host_port(self.address)
			sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
			target = (host, port)
		sock.settimeout(self.timeout)
		try:
			sock.connect(target)
			_send(sock, {"token": self._token})
			hello = _receive(sock)
		except BaseException:
			sock.close()
			raise
		if not hello.get("ok"):
			sock.close()
			raise PermissionError(
				f"store service at {self.address}: {hello.get('message')}"
			)
		self._local.sock = sock
		return sock


class _ServiceFenced:
	"""A ``ServiceStore`` whose writes carry a campaign's epoch."""

	def __init__(self, store: ServiceStore, fence: tuple[str, int]) -> None:
		self.store = store
		self.fence = fence

	def get(self, key: str, default: Any = MISSING) -> Any:  # noqa: ANN401
		return self.store.get(key, default)

	def contains(self, key: str) -> bool:
		return self.store.contains(key)

	def keys(self, prefix: str = "") -> list[str]:
		return self.store.keys(prefix)

	def put(self, key: str, value: Any) -> None:  # noqa: ANN401
		self.store.put(key, value, self.fence)

	def create(self, key: str, value: Any) -> bool:  # noqa: ANN401
		return self.store.create(key, value, self.fence)

	def delete(self, key: str) -> None:
		self.store.delete(key, self.fence)


# --- frames ------------------------------------------------------------


def _b64(data: bytes) -> str:
	return base64.b64encode(data).decode("ascii")


def _pickled(value: Any) -> str:  # noqa: ANN401
	return _b64(pickle.dumps(value, protocol=5))


def _encode(message: dict) -> bytes:
	body = json.dumps(message).encode()
	if len(body) > _MAX_FRAME:
		raise ValueError(f"a frame of {len(body)} bytes, more than {_MAX_FRAME}")
	return _HEADER.pack(len(body)) + body


def _decode(body: bytes) -> dict:
	message = json.loads(body)
	if not isinstance(message, dict):
		raise ValueError("a frame is a JSON object")
	return message


async def _read_frame(reader: asyncio.StreamReader) -> dict:
	(size,) = _HEADER.unpack(await reader.readexactly(_HEADER.size))
	if size > _MAX_FRAME:
		raise ValueError(f"a frame of {size} bytes, more than {_MAX_FRAME}")
	return _decode(await reader.readexactly(size))


async def _write_frame(writer: asyncio.StreamWriter, message: dict) -> None:
	writer.write(_encode(message))
	await writer.drain()


def _send(sock: socket.socket, message: dict) -> None:
	sock.sendall(_encode(message))


def _receive(sock: socket.socket) -> dict:
	(size,) = _HEADER.unpack(_exactly(sock, _HEADER.size))
	if size > _MAX_FRAME:
		raise ValueError(f"a frame of {size} bytes, more than {_MAX_FRAME}")
	return _decode(_exactly(sock, size))


def _exactly(sock: socket.socket, n: int) -> bytes:
	parts, left = [], n
	while left:
		part = sock.recv(min(left, 1 << 20))
		if not part:
			raise ConnectionError("the service closed the connection")
		parts.append(part)
		left -= len(part)
	return b"".join(parts)


def _socket_path(address: str) -> str | None:
	if address.startswith("unix:"):
		return address[len("unix:") :]
	return address if "/" in address else None


def _host_port(address: str) -> tuple[str, int]:
	host, sep, port = address.rpartition(":")
	if not sep or not port.isdigit():
		raise ValueError(
			f"an address is host:port, or a socket file's path: {address!r}"
		)
	return host.strip("[]") or "127.0.0.1", int(port)


# --- the command line --------------------------------------------------


def main(argv: list[str] | None = None) -> None:
	"""``python -m flowgentic.store.service``: serve a directory."""
	parser = argparse.ArgumentParser(
		prog="python -m flowgentic.store.service",
		description="Serve a FileStore to the processes of many jobs.",
	)
	parser.add_argument("--root", required=True, help="the FileStore's directory")
	parser.add_argument(
		"--listen",
		default="127.0.0.1:7461",
		help="host:port, or a socket file's path (default 127.0.0.1:7461)",
	)
	parser.add_argument(
		"--token-file", help="the file that holds the token (default <root>/.token)"
	)
	args = parser.parse_args(argv)
	logging.basicConfig(level=logging.INFO)
	store = FileStore(args.root)
	token_file = Path(args.token_file or Path(args.root) / ".token")
	if not token_file.exists():
		fd = os.open(token_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
		with os.fdopen(fd, "w") as f:
			f.write(secrets.token_hex(32))
	token = token_file.read_text().strip()

	async def run() -> None:
		service = StoreService(store, args.listen, token)
		await service.start()
		print(f"serving {args.root} on {service.address}", flush=True)  # noqa: T201
		await service.serve_forever()

	with contextlib.suppress(KeyboardInterrupt):
		asyncio.run(run())


if __name__ == "__main__":
	main()
