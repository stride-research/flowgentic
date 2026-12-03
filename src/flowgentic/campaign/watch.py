"""The watcher: a small process that keeps a campaign going between its jobs.

Run it where it may stay, such as on a login node, or once a minute from
``scrontab`` or cron with ``--once``::

    python -m flowgentic.campaign.watch --root ~/campaigns --campaign screen \\
        --sbatch-args "--time=02:00:00" resume.sbatch

At each look it reads the campaign, and does nothing while a process holds it
(its lease is live) or a job of the campaign waits or runs in the queue.
Otherwise, if commands wait or agents have not ended, it holds the campaign
for a moment, with a ``Holder`` that has no host: the holder applies the
commands to the records. Then, if agents have not ended, it logs
``resume_job``, releases the campaign, and submits the resume job, named
``flowgentic-<campaign>-e<epoch>`` after the epoch it will take. The job is
the author's script: a host and a holder that open the campaign and resume
its agents (``Holder.resume_agents``). With no process holding the campaign,
nothing runs its agents' tasks: an agent suspended on tasks whose outcomes
are not kept runs them again in the job.

A look costs one read of the lease and one ``squeue``, while a process holds
the campaign or its job waits; else, one listing of its commands and one of
its agents, and a read of each agent's record.

A job that never opens the campaign, as one whose script fails, is logged as
``resume_job_lost`` at the next look; after ``max_failures`` in a row the
watcher submits no more until a ``wake`` command comes. What it submitted is
kept under ``campaign/<name>/watch``.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import getpass
import logging
import os
import shlex
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol

from flowgentic.campaign import Campaign, CampaignHeld
from flowgentic.campaign.holder import Holder
from flowgentic.store import FileStore, KeyValueStore

__all__ = ["Scheduler", "Slurm", "Watcher", "job_name", "main"]

log = logging.getLogger(__name__)

# How many agents' ids a ``resume_job`` entry names.
_NAMED = 100


def job_name(campaign: str, epoch: int) -> str:
	"""The name of the job that resumes ``campaign`` at ``epoch``."""
	return f"flowgentic-{campaign}-e{epoch}"


class Scheduler(Protocol):
	"""What the watcher asks of a batch scheduler."""

	async def queued(self, prefix: str) -> list[str]:
		"""The names of this user's jobs that start with ``prefix`` and wait
		or run."""
		...

	async def submit(self, name: str, env: Mapping[str, str]) -> str:
		"""Submit the resume job, named ``name``, with ``env`` added to its
		environment; its id."""
		...


class Slurm:
	"""Slurm, through ``squeue`` and ``sbatch``: submits ``script`` with
	``args``, sbatch's options, such as ``--time`` or ``--partition``.
	``timeout``: seconds a command may take."""

	def __init__(
		self,
		script: str | os.PathLike[str],
		args: Sequence[str] = (),
		*,
		user: str | None = None,
		timeout: float = 60.0,
	) -> None:
		self.script = str(script)
		self.args = list(args)
		self.user = user or getpass.getuser()
		self.timeout = timeout

	async def queued(self, prefix: str) -> list[str]:
		out = await self._run(
			"squeue",
			"--noheader",
			f"--user={self.user}",
			"--format=%j|%T",
		)
		names = []
		for line in out.splitlines():
			name, _, state = line.strip().rpartition("|")
			# A completing job has ended its work, and its holder with it.
			if name.startswith(prefix) and state != "COMPLETING":
				names.append(name)
		return names

	async def submit(self, name: str, env: Mapping[str, str]) -> str:
		exports = ",".join(["ALL", *(f"{k}={v}" for k, v in env.items())])
		out = await self._run(
			"sbatch",
			"--parsable",
			f"--job-name={name}",
			f"--export={exports}",
			*self.args,
			self.script,
		)
		return out.strip().split(";")[0]

	async def _run(self, *argv: str) -> str:
		process = await asyncio.create_subprocess_exec(
			*argv,
			stdout=asyncio.subprocess.PIPE,
			stderr=asyncio.subprocess.PIPE,
		)
		try:
			out, err = await asyncio.wait_for(process.communicate(), self.timeout)
		except asyncio.TimeoutError:
			with contextlib.suppress(ProcessLookupError):
				process.kill()
			await process.wait()
			raise RuntimeError(f"{argv[0]} took more than {self.timeout} s") from None
		if process.returncode != 0:
			raise RuntimeError(
				f"{argv[0]} failed ({process.returncode}): {err.decode().strip()}"
			)
		return out.decode()


class Watcher:
	"""Watches the campaign ``name`` in ``store``, and submits a job through
	``scheduler`` when its agents need one; see the module's docstring.
	``every``: seconds between two looks, for ``run``. ``ttl``: seconds of
	the lease it keeps while it holds the campaign, for a moment.
	``max_failures``: jobs in a row that never open the campaign before it
	submits no more."""

	def __init__(
		self,
		store: KeyValueStore,
		name: str,
		scheduler: Scheduler,
		*,
		every: float = 60.0,
		ttl: float = 30.0,
		max_failures: int = 3,
	) -> None:
		if not every > 0:
			raise ValueError("every must be more than 0 seconds")
		if max_failures < 1:
			raise ValueError("max_failures must be at least 1")
		Campaign(store, name)  # checks the name
		self.store = store
		self.name = name
		self.scheduler = scheduler
		self.every = every
		self.ttl = ttl
		self.max_failures = max_failures
		self._prefix = job_name(name, 0)[:-1]  # flowgentic-<name>-e

	async def run(self) -> None:
		"""Look every ``every`` seconds, until cancelled."""
		while True:
			try:
				found = await self.look()
				log.info("campaign %s: %s", self.name, found)
			except Exception as exc:
				log.warning(
					"campaign %s: the watcher's look failed (%s: %s)",
					self.name,
					type(exc).__name__,
					exc,
				)
			await asyncio.sleep(self.every)

	async def look(self) -> str:
		"""Look once, and submit a job if one is due. What it found:
		``held`` (a process holds the campaign), ``queued`` (its job waits or
		runs), ``idle`` (no command waits, and every agent has ended),
		``failing`` (``max_failures`` jobs in a row never opened it),
		``submitted`` (a job), or ``unknown`` (the queue could not be read)."""
		reader = Campaign(self.store, self.name)
		if await reader.lease() is not None:
			return "held"
		try:
			queued = [
				n
				for n in await self.scheduler.queued(self._prefix)
				if n[len(self._prefix) :].isdigit()
			]
		except Exception as exc:
			log.warning("campaign %s: could not read the queue (%s)", self.name, exc)
			return "unknown"
		if queued:
			return "queued"
		commands = await reader.commands()
		if not commands and all(r.ended for r in await reader.agents()):
			return "idle"
		watch = await reader._call("get", reader.prefix + "watch", None) or {}
		failures = int(watch.get("failures", 0))
		if watch.get("epoch") is not None and not watch.get("checked"):
			meta = await reader.meta() or {}
			lost = int(meta.get("epoch", 0)) < int(watch["epoch"])
			failures = failures + 1 if lost else 0
			# A lost job is logged when the watcher next holds the campaign.
			watch = watch | {"checked": True, "failures": failures, "logged": not lost}
		if any(c.kind == "wake" for c in commands):
			failures = 0  # someone asks for a job
		if failures >= self.max_failures:
			await self._keep_watch(watch)
			log.warning(
				"campaign %s: %d resume jobs in a row never opened it: the "
				"watcher submits no more until a wake command",
				self.name,
				failures,
			)
			return "failing"
		campaign = Campaign(self.store, self.name)
		holder = Holder(campaign, None, every=3600.0, ttl=self.ttl)
		try:
			await holder.start()  # applies the commands waiting
		except CampaignHeld:
			return "held"  # a process opened it meanwhile
		try:
			if not watch.get("logged", True):
				campaign.note(
					"resume_job_lost",
					actor="watcher",
					job=watch.get("job"),
					job_id=watch.get("id"),
					failures=watch.get("failures"),
				)
			waiting = [r.id for r in await campaign.agents() if not r.ended]
			epoch = campaign.epoch + 1
			name = job_name(self.name, epoch)
			if waiting:
				campaign.note(
					"resume_job",
					actor="watcher",
					job=name,
					epoch=epoch,
					agents=waiting[:_NAMED],
					count=len(waiting),
				)
		finally:
			await holder.stop()
		if not waiting:
			await self._keep_watch(watch | {"failures": failures})
			return "idle"
		env = {"FLOWGENTIC_CAMPAIGN": self.name, "FLOWGENTIC_EPOCH": str(epoch)}
		kept = {"job": name, "epoch": epoch, "failures": failures, "submitted": None}
		try:
			kept["id"] = await self.scheduler.submit(name, env)
			kept["submitted"] = time.time()
		finally:
			# A job not submitted never opens the campaign: lost, at the next.
			await self._keep_watch(kept)
		return "submitted"

	async def _keep_watch(self, watch: dict) -> None:
		# Not the holder's to write: the watcher's own, at any epoch.
		writer = Campaign(self.store, self.name)
		await writer._call("put", writer.prefix + "watch", watch)


def _store(args: argparse.Namespace) -> KeyValueStore:
	if args.service:
		from flowgentic.store.service import ServiceStore

		return ServiceStore(args.service, token_file=args.token_file)
	return FileStore(Path(args.root).expanduser())


def main(argv: list[str] | None = None) -> None:
	"""``python -m flowgentic.campaign.watch``: watch a campaign."""
	parser = argparse.ArgumentParser(
		prog="python -m flowgentic.campaign.watch",
		description="Submit a campaign's resume job when its agents need one.",
	)
	where = parser.add_mutually_exclusive_group(required=True)
	where.add_argument("--root", help="the FileStore's directory")
	where.add_argument("--service", help="the store service's address")
	parser.add_argument(
		"--token-file", help="the store service's token file (with --service)"
	)
	parser.add_argument("--campaign", required=True, help="the campaign's name")
	parser.add_argument("script", help="the resume job's batch script")
	parser.add_argument(
		"--sbatch-args", default="", help="sbatch's options, as one string"
	)
	parser.add_argument("--every", type=float, default=60.0, help="seconds (60)")
	parser.add_argument("--once", action="store_true", help="look once, and end")
	parser.add_argument("--ttl", type=float, default=30.0, help="seconds (30)")
	parser.add_argument("--max-failures", type=int, default=3)
	args = parser.parse_args(argv)
	if args.service and not args.token_file:
		parser.error("--service needs --token-file")
	logging.basicConfig(level=logging.INFO)
	watcher = Watcher(
		_store(args),
		args.campaign,
		Slurm(args.script, shlex.split(args.sbatch_args)),
		every=args.every,
		ttl=args.ttl,
		max_failures=args.max_failures,
	)

	async def once() -> None:
		print(await watcher.look(), flush=True)  # noqa: T201

	with contextlib.suppress(KeyboardInterrupt):
		asyncio.run(once() if args.once else watcher.run())


if __name__ == "__main__":
	main()
