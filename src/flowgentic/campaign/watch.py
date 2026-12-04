"""The watcher: a small process that keeps a campaign going between its jobs.

Run it where it may stay, such as on a login node, or once a minute from
``scrontab`` or cron with ``--once``. The resume job's batch script comes
last but sbatch's options, which follow it::

    python -m flowgentic.campaign.watch --root ~/campaigns --campaign screen \\
        resume.sbatch --time=02:00:00 --partition=PARTITION

At each look it reads the campaign, and does nothing while a process holds it
(its lease is live) or a job of the campaign waits or runs in the queue.
Otherwise, if commands wait or agents have not ended, it holds the campaign
for a moment, with a ``Holder`` that has no host: the holder applies the
commands to the records. Holding, it reads its record again, and ends the
look if another watcher submitted a job meanwhile. Then, if agents have
not ended, it logs
``resume_job``, notes that it submits a job, releases the campaign, and
submits the resume job, named ``flowgentic-<campaign>-e<epoch>`` after the
epoch it expects the job to take. The job is the author's script: a host
and a holder that open the campaign and resume its agents
(``Holder.resume_agents``). With no process holding the campaign, nothing
runs its agents' tasks: an agent suspended on tasks whose outcomes are not
kept runs them again in the job.

A look costs one read of the lease and of the watcher's record, and one
``squeue``, while a process holds the campaign or its job waits; else, one
listing of its commands and one of its agents, and a read of the meta; and a
read of each agent's record when the agents may have changed since the last
look found them all ended, or when a job's progress is checked.

A job whose epoch wrote no agent's record, as one whose script fails, or one
killed each time before any agent suspends or ends, is lost: it is logged as
``resume_job_lost`` at the next look. After ``max_failures`` lost in a row,
the watcher logs ``resume_jobs_stopped`` and submits no more until a
``wake`` command comes. What it submitted is kept under
``campaign/<name>/watch``. Run one watcher per campaign.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import getpass
import logging
import os
import re
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol

from flowgentic.campaign import Campaign, CampaignHeld
from flowgentic.campaign.holder import Holder
from flowgentic.store import FileStore, KeyValueStore, epoch_key

__all__ = ["Scheduler", "Slurm", "Watcher", "job_name", "main"]

log = logging.getLogger(__name__)

# How many agents' ids a ``resume_job`` entry names.
_NAMED = 100
# Seconds a submission another look makes counts as a job queued: sbatch's
# timeout, and a margin.
_SUBMITTING = 120.0
# Not in a campaign's name the watcher submits jobs for: what would split a
# job's name or squeue's lines.
_UNSAFE_NAME = re.compile(r"[\x00-\x1f\x7f,|]")
# sbatch's options the watcher sets itself, or that hide the job from squeue.
_OWN_OPTIONS = ("--job-name", "--export", "--clusters", "--cluster")
_OWN_SHORT = ("-J", "-M")
# Why a pending job may never run.
_STUCK = (
	"JobHeld",
	"DependencyNeverSatisfied",
	"BadConstraints",
	"PartitionTimeLimit",
	"PartitionNodeLimit",
	"PartitionConfig",
)


def job_name(campaign: str, epoch: int) -> str:
	"""The name of the job that resumes ``campaign`` at ``epoch``."""
	return f"flowgentic-{campaign}-e{epoch}"


class Scheduler(Protocol):
	"""What the watcher asks of a batch scheduler."""

	async def queued(self, prefix: str) -> list[str]:
		"""The names of this user's jobs that start with ``prefix`` and wait,
		run, or end."""
		...

	async def submit(self, name: str, env: Mapping[str, str]) -> str:
		"""Submit the resume job, named ``name``, with ``env`` added to its
		environment; its id."""
		...


class Slurm:
	"""Slurm, through ``squeue`` and ``sbatch``: submits ``script`` with
	``args``, sbatch's options, such as ``--time`` or ``--partition``, but
	not the job's name, its environment or its cluster, which the watcher
	sets. ``timeout``: seconds a command may take.

	The job gets the watcher's environment, but the variables of a Slurm job
	the watcher runs in (under ``scrontab``), and ``FLOWGENTIC_CAMPAIGN``,
	``FLOWGENTIC_EPOCH`` and ``FLOWGENTIC_JOB_DIR``, the script's
	directory."""

	def __init__(
		self,
		script: str | os.PathLike[str],
		args: Sequence[str] = (),
		*,
		user: str | None = None,
		timeout: float = 60.0,
	) -> None:
		for arg in args:
			if arg.startswith("--token"):  # named, never with its value
				raise ValueError(
					"--token… after the script would go to sbatch, and its command "
					"line: the store's token comes only from --token-file, before "
					"the script"
				)
			if (
				arg in _OWN_OPTIONS
				or arg.startswith(tuple(f"{o}=" for o in _OWN_OPTIONS))
				or (not arg.startswith("--") and arg.startswith(_OWN_SHORT))
			):
				raise ValueError(
					f"sbatch's {arg.split('=')[0]} is the watcher's to set, or hides "
					"the job from its squeue"
				)
		self.script = str(script)
		self.args = list(args)
		self.user = user or getpass.getuser()
		self.timeout = timeout

	async def queued(self, prefix: str) -> list[str]:
		# A user's SQUEUE_* defaults would hide jobs from this squeue.
		env = {k: v for k, v in os.environ.items() if not k.startswith("SQUEUE_")}
		out = await self._run(
			"squeue",
			"--noheader",
			f"--user={self.user}",
			"--format=%j|%T|%r",
			env=env,
		)
		names = []
		for line in out.splitlines():
			name, state, reason = (line.strip().rsplit("|", 2) + ["", ""])[:3]
			if not name.startswith(prefix):
				continue
			# Completing, it may be requeued: one look's delay at most.
			names.append(name)
			if state == "PENDING" and reason.startswith(_STUCK):
				log.warning("job %s pends, and may never run: %s", name, reason)
		return names

	async def submit(self, name: str, env: Mapping[str, str]) -> str:
		inherited = os.environ
		if "SLURM_JOB_ID" in inherited:  # a job's, as under scrontab: not passed on
			inherited = {
				k: v
				for k, v in inherited.items()
				if not k.startswith("SLURM_") or k == "SLURM_CONF"
			}
		job_dir = str(Path(self.script).resolve().parent)
		out = await self._run(
			"sbatch",
			"--parsable",
			*self.args,  # before the watcher's own: sbatch keeps the last
			f"--job-name={name}",
			"--export=ALL",
			self.script,
			env={**inherited, **env, "FLOWGENTIC_JOB_DIR": job_dir},
		)
		return out.strip().split(";")[0]

	async def _run(self, *argv: str, env: Mapping[str, str]) -> str:
		process = await asyncio.create_subprocess_exec(
			*argv,
			stdout=asyncio.subprocess.PIPE,
			stderr=asyncio.subprocess.PIPE,
			env=dict(env),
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
				f"{argv[0]} failed ({process.returncode}): "
				f"{err.decode(errors='replace').strip()}"
			)
		return out.decode(errors="replace")


class Watcher:
	"""Watches the campaign ``name`` in ``store``, and submits a job through
	``scheduler`` when its agents need one; see the module's docstring.
	``every``: seconds between two looks, for ``run``. ``ttl``: seconds of
	the lease it keeps while it holds the campaign, for a moment.
	``max_failures``: jobs lost in a row before it submits no more."""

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
		if not ttl > 0:
			raise ValueError("ttl must be more than 0 seconds")
		if max_failures < 1:
			raise ValueError("max_failures must be at least 1")
		Campaign(store, name)  # checks the name
		if _UNSAFE_NAME.search(name):
			raise ValueError(
				f"the watcher takes no campaign whose name has a comma, a '|' or a "
				f"control character: {name!r}"
			)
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
		runs, or another look submits one), ``idle`` (no command waits, and
		every agent has ended), ``failing`` (``max_failures`` jobs in a row
		were lost), ``submitted`` (a job), or ``unknown`` (the queue could
		not be read)."""
		with contextlib.ExitStack() as made:
			# The campaign objects it makes end their threads with it: a
			# watcher looks for as long as the campaign lasts.
			return await self._look(made)

	async def _look(self, made: contextlib.ExitStack) -> str:
		reader = made.enter_context(contextlib.closing(Campaign(self.store, self.name)))
		if await reader.lease() is not None:
			return "held"
		watch = await reader._call("get", reader.prefix + "watch", None) or {}
		since = watch.get("submitting")
		if since is not None and time.time() - since < _SUBMITTING:
			return "queued"  # another look submits its job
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
		meta = await reader.meta() or {}
		agents = None
		if not commands:
			keys = await reader._call("keys", reader.prefix + "agents/")
			# Records change only under a newer epoch, or by an add, a key.
			mark = [int(meta.get("epoch", 0)), len(keys)]
			if watch.get("idle") == mark:
				return "idle"
			agents = await reader.agents()
			if all(r.ended for r in agents):
				await self._keep_watch(watch | {"idle": mark})
				return "idle"
		failures = int(watch.get("failures", 0))
		expected = watch.get("epoch")
		if expected is not None and not watch.get("checked"):
			agents = agents if agents is not None else await reader.agents()
			lost = not any(r.epoch >= expected for r in agents)
			failures = failures + 1 if lost else 0
			# A lost job is logged when the watcher next holds the campaign.
			watch = watch | {"checked": True, "failures": failures, "logged": not lost}
			# Kept now: a hold that fails after it applied a command leaves a
			# record at the epoch the lost job expected.
			await self._keep_watch(watch)
		elif failures >= self.max_failures and watch.get("after") is not None:
			# A process wrote a record since the watcher stopped: a job of the
			# campaign ran where its squeue cannot see.
			after = int(watch["after"])
			if int(meta.get("epoch", 0)) > after:
				agents = agents if agents is not None else await reader.agents()
				if any(r.epoch > after for r in agents):
					failures = 0
		if any(c.kind == "wake" for c in commands):
			failures = 0  # someone asks for a job
		if failures >= self.max_failures:
			if watch.get("after") is None:
				# Once, in the log: the door tells its users to send a wake.
				after = await self._log_stopped(watch, failures)
				if after is None:
					return "held"
				watch = watch | {"logged": True, "after": after}
				await self._keep_watch(watch)
			log.warning(
				"campaign %s: %d resume jobs in a row were lost: the watcher "
				"submits no more until a wake command",
				self.name,
				failures,
			)
			return "failing"
		campaign = made.enter_context(
			contextlib.closing(Campaign(self.store, self.name))
		)
		holder = Holder(campaign, None, every=3600.0, ttl=self.ttl)
		try:
			await holder.start()  # applies the commands waiting
		except CampaignHeld:
			return "held"  # a process opened it meanwhile
		try:
			# Read again, holding: a look that read the record before another
			# marked its job, and holds after it released, finds the job now.
			again = await reader._call("get", reader.prefix + "watch", None) or {}
			since = again.get("submitting")
			if again.get("epoch") != watch.get("epoch") or (
				since is not None and time.time() - since < _SUBMITTING
			):
				return "queued"
			self._note_lost(campaign, watch)
			waiting = [r.id for r in await campaign.agents() if not r.ended]
			epoch = campaign.epoch + 1
			name = job_name(self.name, epoch)
			kept = {"job": name, "epoch": epoch, "failures": failures}
			if waiting:
				campaign.note(
					"resume_job",
					actor="watcher",
					job=name,
					epoch=epoch,
					agents=waiting[:_NAMED],
					count=len(waiting),
				)
				# While it holds: a look from now on finds the job coming.
				await self._keep_watch(kept | {"submitting": time.time()})
		finally:
			await holder.stop()
		if not waiting:
			await self._keep_watch(watch | {"failures": failures, "logged": True})
			return "idle"
		if campaign.stale or await reader._call(
			"contains", epoch_key(reader.prefix, epoch)
		):
			# Taken over: the process that holds it runs the agents.
			await self._keep_watch(watch | {"failures": failures, "logged": True})
			return "held"
		env = {"FLOWGENTIC_CAMPAIGN": self.name, "FLOWGENTIC_EPOCH": str(epoch)}
		kept["submitted"] = None
		try:
			kept["id"] = await self.scheduler.submit(name, env)
			kept["submitted"] = time.time()
		finally:
			# A job not submitted writes no record: lost, at the next look.
			await self._keep_watch(kept)
		return "submitted"

	def _note_lost(self, campaign: Campaign, watch: Mapping) -> None:
		if not watch.get("logged", True):
			campaign.note(
				"resume_job_lost",
				actor="watcher",
				job=watch.get("job"),
				job_id=watch.get("id"),
				failures=watch.get("failures"),
			)

	async def _log_stopped(self, watch: Mapping, failures: int) -> int | None:
		"""Hold the campaign a moment to log the last job lost and that the
		watcher submits no more; the epoch it held, or ``None`` if a process
		holds it."""
		with contextlib.closing(Campaign(self.store, self.name)) as campaign:
			holder = Holder(campaign, None, every=3600.0, ttl=self.ttl)
			try:
				await holder.start()
			except CampaignHeld:
				return None
			try:
				self._note_lost(campaign, watch)
				campaign.note(
					"resume_jobs_stopped",
					actor="watcher",
					failures=failures,
					reason=f"{failures} resume jobs in a row were lost: send a wake "
					"command to submit another",
				)
			finally:
				await holder.stop()
			return campaign.epoch

	async def _keep_watch(self, watch: Mapping) -> None:
		# Not the holder's to write: the watcher's own, at any epoch.
		with contextlib.closing(Campaign(self.store, self.name)) as writer:
			await writer._call("put", writer.prefix + "watch", dict(watch))


def _store(args: argparse.Namespace) -> KeyValueStore:
	if args.service:
		from flowgentic.store.service import ServiceStore

		return ServiceStore(args.service, token_file=args.token_file)
	return FileStore(Path(args.root).expanduser())


def main(argv: list[str] | None = None) -> None:
	"""``python -m flowgentic.campaign.watch``: watch a campaign."""
	from flowgentic.store.service import _parsed

	parser = argparse.ArgumentParser(
		prog="python -m flowgentic.campaign.watch",
		description="Submit a campaign's resume job when its agents need one.",
		allow_abbrev=False,  # --token would be --token-file
	)
	where = parser.add_mutually_exclusive_group(required=True)
	where.add_argument("--root", help="the FileStore's directory")
	where.add_argument("--service", help="the store service's address")
	parser.add_argument(
		"--token-file", help="the store service's token file (with --service)"
	)
	parser.add_argument("--campaign", required=True, help="the campaign's name")
	parser.add_argument("--every", type=float, default=60.0, help="seconds (60)")
	parser.add_argument("--once", action="store_true", help="look once, and end")
	parser.add_argument("--ttl", type=float, default=30.0, help="seconds (30)")
	parser.add_argument("--max-failures", type=int, default=3)
	parser.add_argument("script", help="the resume job's batch script")
	parser.add_argument(
		"sbatch_args",
		nargs=argparse.REMAINDER,
		help="sbatch's options, after the script",
	)
	args = _parsed(parser, argv)  # names options, not values: no token
	if args.service and not args.token_file:
		parser.error("--service needs --token-file")
	if args.token_file and not args.service:
		parser.error("--token-file goes with --service")
	try:
		watcher = Watcher(
			_store(args),
			args.campaign,
			Slurm(args.script, args.sbatch_args),
			every=args.every,
			ttl=args.ttl,
			max_failures=args.max_failures,
		)
	except ValueError as exc:
		parser.error(str(exc))
	logging.basicConfig(level=logging.INFO)

	async def once() -> None:
		print(await watcher.look(), flush=True)  # noqa: T201

	with contextlib.suppress(KeyboardInterrupt):
		asyncio.run(once() if args.once else watcher.run())


if __name__ == "__main__":
	main()
