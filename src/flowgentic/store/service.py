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
them.

How the connection is protected: nothing is encrypted, so the service
listens on a loopback address, the default, or a socket file (mode 0600),
and processes on other machines reach it through an SSH tunnel, such as
``ssh -L 7461:127.0.0.1:7461 <the service's machine>``, whose encryption and
authentication are SSH's. A service refuses any other address unless it is
allowed to (``allow_network``, ``--allow-network``), on a network its user
trusts, and then logs a warning: whoever reads the token there can put
values that every client unpickles. The token keeps out the machine's other
users: it is read from a file, never from the command line, a file others
can read is warned of, and no log, error or repr holds it.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import hmac
import ipaddress
import json
import logging
import os

# Values were pickled by the clients of a service that holds their token.
import pickle  # nosec B403
import secrets
import socket
import stat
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
_MAX_HELLO = 4_096  # bytes: a client's first frame, its token
_HELLO_WAIT = 10.0  # seconds a new connection has to send its token
_MAX_CLIENTS = 1_024  # connections at once
_CLOSE_WAIT = 5.0  # seconds stop waits for the connections it closed to end
_ERRORS: dict[str, type[Exception]] = {
	"StaleEpoch": StaleEpoch,
	"KeyError": KeyError,
	"ValueError": ValueError,
}


class StoreService:
	"""Serves ``store``, a ``FileStore`` or a ``MemoryStore``, to the clients
	that know ``token``, on ``address``: ``host:port``, or the path of a
	socket file. ``start`` listens; ``address`` then holds the address taken
	(a port 0 becomes a free one). A client has 10 s to send the token, in a
	frame of 4 KiB at most, and the service keeps 1,024 connections at
	most. ``allow_network``: listen on a TCP address other than loopback,
	where the token and the values cross the network unencrypted; else
	``start`` refuses one."""

	def __init__(
		self,
		store: FileStore | MemoryStore,
		address: str,
		token: str,
		*,
		allow_network: bool = False,
	) -> None:
		if not token:
			raise ValueError("a service needs a token")
		self.store = store
		self.address = address
		self.allow_network = allow_network
		self._token = token.encode()
		self._server: asyncio.base_events.Server | None = None
		self._writes = asyncio.Lock()  # a fence's check and its write, at once
		self._newest: dict[str, int] = {}  # each campaign's newest epoch, read
		self._clients: set[asyncio.StreamWriter] = set()
		self._socket_file: str | None = None  # to remove at the end

	async def start(self) -> None:
		path = _socket_path(self.address)
		if path is not None:
			with contextlib.suppress(FileNotFoundError):
				if not stat.S_ISSOCK(os.lstat(path).st_mode):
					raise FileExistsError(f"{path} is there, and is no socket")
				os.unlink(path)  # one a service before left
			mask = os.umask(0o177)  # the socket file is the user's alone
			try:
				self._server = await asyncio.start_unix_server(self._serve, path=path)
			finally:
				os.umask(mask)
			os.chmod(path, 0o600)
			self._socket_file = path
			return
		host, port = _host_port(self.address)
		if not _loopback(host) and not self.allow_network:
			raise ValueError(
				f"store service on {self.address}: nothing is encrypted, so it "
				"listens on a loopback address or a socket file, reached from other "
				"machines through an SSH tunnel; allow_network=True "
				"(--allow-network) listens on others, on a network you trust"
			)
		self._server = await asyncio.start_server(self._serve, host, port)
		bound = self._server.sockets[0].getsockname()
		self.address = f"{host}:{bound[1]}"
		if not _loopback(host):
			log.warning(
				"store service on %s: nothing is encrypted, and the token and the "
				"values cross the network as they are. Listen on a loopback address "
				"or a socket file, and reach it from other machines through an SSH "
				"tunnel",
				self.address,
			)

	async def stop(self) -> None:
		"""Stop listening, and close the clients' connections."""
		if self._server is not None:
			server, self._server = self._server, None
			server.close()
			# From Python 3.12, wait_closed waits for every connection.
			for writer in list(self._clients):
				writer.close()
			close_clients = getattr(server, "close_clients", None)  # 3.13 on
			if close_clients is not None:
				close_clients()  # those not served yet too
			try:
				await asyncio.wait_for(server.wait_closed(), _CLOSE_WAIT)
			except asyncio.TimeoutError:
				log.warning(
					"store service: connections still open after %g s: stopped anyway",
					_CLOSE_WAIT,
				)
		if self._socket_file is not None:
			with contextlib.suppress(FileNotFoundError):
				os.unlink(self._socket_file)
			self._socket_file = None

	async def serve_forever(self) -> None:
		"""Serve until cancelled, then ``stop``. Not the server's own
		``serve_forever``: cancelled, from Python 3.12, it waits for the
		clients to close their connections before ``stop`` closes them."""
		if self._server is None:
			await self.start()
		try:
			await asyncio.get_running_loop().create_future()  # served meanwhile
		finally:
			await self.stop()

	async def _serve(
		self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
	) -> None:
		if len(self._clients) >= _MAX_CLIENTS:
			log.warning("store service: %d connections: one more refused", _MAX_CLIENTS)
			writer.close()
			return
		self._clients.add(writer)
		sock = writer.get_extra_info("socket")
		if sock is not None and sock.family in (socket.AF_INET, socket.AF_INET6):
			# A job that died without closing its connection is found out.
			with contextlib.suppress(OSError):
				sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
		try:
			hello = await asyncio.wait_for(_read_frame(reader, _MAX_HELLO), _HELLO_WAIT)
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
		except (
			ConnectionError,
			asyncio.IncompleteReadError,
			asyncio.TimeoutError,
			ValueError,
		) as exc:
			# Its name only: an error's repr may hold the frame, and the token.
			log.debug(
				"store service: a client's connection ended (%s)", type(exc).__name__
			)
		finally:
			self._clients.discard(writer)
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
	its own, and a process forked makes its own; a call whose connection
	broke is made again, once, on a new one. A ``create`` made again after
	its answer was lost answers ``False``. A value too large for a frame is
	a ``ValueError``. ``timeout``: seconds a call waits for the service."""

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
			token = _read_token(Path(token_file).expanduser())
		self.address = address
		self.timeout = timeout
		self._token = token
		self._local = threading.local()
		self._socks: set[socket.socket] = set()  # every thread's
		self._socks_lock = threading.Lock()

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
		"""Close every thread's connection: a later call makes a new one."""
		with self._socks_lock:
			socks, self._socks = self._socks, set()
		for sock in socks:
			with contextlib.suppress(OSError):
				sock.close()

	def _drop(self) -> None:
		"""Close this thread's connection."""
		held = getattr(self._local, "sock", None)
		self._local.sock = None
		if held is not None and held[0] == os.getpid():
			with self._socks_lock:
				self._socks.discard(held[1])
			held[1].close()

	def _call(self, request: dict) -> dict:
		if request.get("fence") is None:
			request.pop("fence", None)
		frame = _encode(request)  # too large: a ValueError, sent to no one
		for attempt in (1, 2):
			sock = self._socket()
			try:
				sock.sendall(frame)
				reply = _receive(sock)
				break
			except (OSError, ValueError) as exc:
				self._drop()
				if attempt == 2:
					raise ConnectionError(
						f"store service at {self.address}: {type(exc).__name__}: {exc}"
					) from exc
		if "error" in reply:
			error = _ERRORS.get(reply["error"], RuntimeError)
			raise error(reply.get("message", reply["error"]))
		return reply

	def _socket(self) -> socket.socket:
		held = getattr(self._local, "sock", None)
		if held is not None and held[0] == os.getpid() and held[1].fileno() != -1:
			return held[1]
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
		self._local.sock = (os.getpid(), sock)
		with self._socks_lock:
			self._socks.add(sock)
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


async def _read_frame(reader: asyncio.StreamReader, limit: int = _MAX_FRAME) -> dict:
	(size,) = _HEADER.unpack(await reader.readexactly(_HEADER.size))
	if size > limit:
		raise ValueError(f"a frame of {size} bytes, more than {limit}")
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


def _read_token(path: Path) -> str:
	"""The token in the file at ``path``; a warning if others than its owner
	can read the file."""
	if path.stat().st_mode & 0o077:
		log.warning(
			"the token file %s can be read by others than its owner: chmod 600 it",
			path,
		)
	return path.read_text().strip()


def _loopback(host: str) -> bool:
	if host == "localhost":
		return True
	try:
		return ipaddress.ip_address(host).is_loopback
	except ValueError:  # a name: it may reach any address
		return False


def _host_port(address: str) -> tuple[str, int]:
	host, sep, port = address.rpartition(":")
	if not sep or not port.isdigit():
		raise ValueError(
			f"an address is host:port, or a socket file's path: {address!r}"
		)
	return host.strip("[]") or "127.0.0.1", int(port)


# --- the command line --------------------------------------------------


def _parsed(
	parser: argparse.ArgumentParser, argv: list[str] | None
) -> argparse.Namespace:
	"""``argv`` parsed. An error names the options it does not know, never
	their values, which may be a token typed by mistake."""
	args, unknown = parser.parse_known_args(argv)
	if unknown:
		named = sorted(
			{
				a.split("=", 1)[0] if a.startswith("--") else a[:2]  # -tVALUE: -t
				for a in unknown
				if a.startswith("-")
			}
		)
		parser.error(
			f"unrecognized options: {' '.join(named)}"
			if named
			else "unexpected arguments"
		)
	return args


def main(argv: list[str] | None = None) -> None:
	"""``python -m flowgentic.store.service``: serve a directory."""
	parser = argparse.ArgumentParser(
		prog="python -m flowgentic.store.service",
		description="Serve a FileStore to the processes of many jobs.",
		allow_abbrev=False,  # --token would be --token-file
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
	parser.add_argument(
		"--allow-network",
		action="store_true",
		help="listen on an address other than loopback: nothing is encrypted, so "
		"only on a network you trust",
	)
	args = _parsed(parser, argv)
	logging.basicConfig(level=logging.INFO)
	store = FileStore(args.root)
	token_file = Path(args.token_file or Path(args.root) / ".token")
	if not token_file.exists():
		fd = os.open(token_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
		with os.fdopen(fd, "w") as f:
			f.write(secrets.token_hex(32))
	token = _read_token(token_file)

	async def run() -> None:
		service = StoreService(
			store, args.listen, token, allow_network=args.allow_network
		)
		await service.start()
		print(f"serving {args.root} on {service.address}", flush=True)  # noqa: T201
		await service.serve_forever()

	with contextlib.suppress(KeyboardInterrupt):
		asyncio.run(run())


if __name__ == "__main__":
	main()
