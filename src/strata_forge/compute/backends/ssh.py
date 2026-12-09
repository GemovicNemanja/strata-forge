"""SSH-backed compute backend.

Submits :class:`Task` instances to a remote host via ``asyncssh``.
The remote side runs the task as a background process under
``nohup``, in a process GROUP of its own, and Forge polls that group
with ``kill -0``. The group is the unit because a job is not one
process: the recorded pid is a bookkeeping shell, and the work below
it is what holds the hardware — so ``cancel`` signals the group, not
the pid. Stdout / stderr land in files inside a per-job remote
working directory.

The ``asyncssh`` SDK is imported lazily inside the constructor
(behind the ``[compute]`` extra) so ``import strata_forge.compute`` works
without it. The :class:`ImportError` surfaces only when a caller
actually constructs the backend.

This backend ignores :attr:`Task.resources` — the remote host's
hardware is fixed; if you need to provision GPUs on demand, use
the SkyPilot backend.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import shlex
import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from collections.abc import Callable

from strata_forge.compute.backends.base import (
    MAX_CONSOLE_CHUNK_BYTES,
    MAX_READ_FILE_BYTES,
    CleanupError,
    SubmitCleanupError,
    safe_workdir_relpath,
    secrets_guarded_script,
)
from strata_forge.compute.job import ConsoleChunk, Job, JobStatus
from strata_forge.compute.task import SECRETS_FILE_NAME, Task, render_secrets_payload

__all__ = ["REMOTE_COMMANDS", "SSHBackend"]

#: Every program, other than shell builtins, that the scripts this backend runs on the remote host
#: invoke. They are the backend's prerequisites on that host, published as the SSH tools of
#: :func:`strata_forge.compute.runner_requirements`; a test holds the scripts to this list and the
#: list to the published one, so a script that starts using another program fails until both say so.
REMOTE_COMMANDS: Final[tuple[str, ...]] = (
    "base64",
    "bash",
    "cat",
    "chmod",
    "find",
    "head",
    "mkdir",
    "nohup",
    "ps",
    "rm",
    "seq",
    "sh",
    "sleep",
    "tail",
    "touch",
    "tr",
    "wc",
)


_PID_FILE = "forge.pid"
_EXIT_FILE = "forge.exit"
# Written by `cancel` BEFORE it signals, so `status` can tell a cancellation from a process the
# machine killed. Both look identical afterwards — pid gone, no exit file — and guessing
# "cancelled" for every such job reported an OOM kill, a reboot, or a segfault as something the
# user asked for. The lie is not free downstream: an orchestrator that captures diagnostics only
# for FAILED jobs discards the logs of exactly the deaths nobody chose.
_CANCELLED_FILE = "forge.cancelled"
# Prefixes the console read's size header for the same reason `_REPORT_MARKER` prefixes the
# launch report: a login shell may print a banner or an rc file's chatter first.
_CONSOLE_MARKER = "__forge_console__"
# Room for the header line, base64 padding and the two trailing newlines when sizing how much
# of the reply is worth reading at all.
_CONSOLE_FRAME_SLACK = 256
# Beyond this a reported stream size is not a measurement, it is a fabrication or a bug. Well
# under 2**53 so the value stays exact through JSON and inside the remote shell's 64-bit
# arithmetic, which wraps silently rather than failing.
_MAX_PLAUSIBLE_BYTES = 1 << 48
_STDOUT_FILE = "stdout.log"
_STDERR_FILE = "stderr.log"
_FORGE_REMOTE_ROOT = ".forge-compute"
# Prefixes the launcher's structured report so it can be picked out of whatever the login shell
# printed first — a banner, an rc file's chatter, a motd. Parsing the last line was fragile for
# the same reason.
_REPORT_MARKER = "__forge_launch__"
# How long a cancelled job's group may take to honour SIGTERM before SIGKILL. The runner spends
# it shutting the model server down; the server runs in its own session, so a SIGKILL that
# preempted that teardown would leave the GPU held by the very process cancel exists to stop.
_CANCEL_GRACE_S = 10


def _report_fields(stdout: str) -> dict[str, str]:
    """Parse the launcher's ``key=value`` report out of the remote's chatter.

    A login shell may print a banner or motd before anything of ours runs, so the report is
    found by its marker rather than by position.
    """
    for line in reversed(stdout.splitlines()):
        if not line.startswith(_REPORT_MARKER):
            continue
        fields: dict[str, str] = {}
        for token in line[len(_REPORT_MARKER) :].split():
            key, _, value = token.partition("=")
            fields[key] = value
        return fields
    return {}


# Bound every SSH op so an unresponsive / black-holed host can't stall a caller (e.g. a polling
# loop) indefinitely. Connect/login cap the handshake; the command timeout caps each remote command
# — read_file's bounded ``head -c`` (<= MAX_READ_FILE_BYTES) is the longest and sits well under it.
_CONNECT_TIMEOUT_S = 30.0
_LOGIN_TIMEOUT_S = 30.0
_COMMAND_TIMEOUT_S = 120.0
#: How long to wait for a closed channel to finish tearing down. Short and separate from the
#: command deadline because it runs AFTER that deadline may already have been spent.
_CLOSE_DRAIN_S = 5.0
#: How long a failed submit may spend removing the workdir it created. Short for the same reason:
#: it runs after the caller's own deadline or cancellation may already have fired, and a host
#: that cannot answer a one-line `rm` in this long is not going to.
_DISCARD_TIMEOUT_S = 10.0
#: A secrets file older than this in a workdir that has no pid file belongs to a submit that never
#: launched: the file is written immediately before the launch, which writes the pid file, and
#: one remote command (``_COMMAND_TIMEOUT_S``) separates the two. Every submit sweeps such files,
#: so one a dead connection stranded is gone before any later job's setup can read it.
_ORPHAN_SECRETS_AGE_MIN = 10


class SSHBackend:
    """Submit Forge tasks to an SSH-accessible host.

    Args:
        host: Hostname or IP of the remote machine.
        username: SSH login user.
        port: SSH port. Default 22.
        client_keys: Optional list of private-key paths. ``asyncssh``
            picks them up in order; defaults to the user's
            ``~/.ssh/id_*`` files.
        known_hosts: Path to a ``known_hosts`` file. Pass
            ``None`` to disable host-key checking (only safe in
            tightly controlled networks).
        passphrase: Optional passphrase for encrypted keys.
        remote_root: Directory under ``~`` where Forge creates
            per-job workdirs. Default ``".forge-compute"``. It must
            be a directory DEDICATED to Forge and owned by the login
            user: every submit narrows it to mode 0700 and removes
            stranded secrets files from the job directories in it.
        name: Backend identifier reported via :attr:`name`. Default
            ``"ssh"``.
        connection: Optional pre-built ``asyncssh.SSHClientConnection``
            (handy for tests and for callers who want to share a
            connection across multiple submits). When set, the other
            connection-related args are ignored.
    """

    def __init__(
        self,
        *,
        host: str = "",
        username: str = "",
        port: int = 22,
        client_keys: list[str] | None = None,
        known_hosts: str | None = None,
        passphrase: str | None = None,
        remote_root: str = _FORGE_REMOTE_ROOT,
        name: str = "ssh",
        connection: Any | None = None,
    ) -> None:
        if not name:
            err = "SSHBackend: name must be non-empty"
            raise ValueError(err)
        if connection is None and (not host or not username):
            err = "SSHBackend: pass either an explicit `connection` or both `host` and `username`."
            raise ValueError(err)
        self._host = host
        self._username = username
        self._port = port
        self._client_keys = list(client_keys or [])
        self._known_hosts = known_hosts
        self._passphrase = passphrase
        self._remote_root = remote_root
        self._name = name
        self._explicit_connection = connection
        self._connection: Any | None = None

    @property
    def name(self) -> str:
        return self._name

    async def _get_connection(self) -> Any:
        if self._explicit_connection is not None:
            return self._explicit_connection
        if self._connection is not None:
            return self._connection
        try:
            asyncssh_mod: Any = __import__("asyncssh")
        except ImportError as exc:
            msg = (
                "The [compute] extra is required for SSHBackend. "
                "Install it with: pip install 'strata-forge[compute]'."
            )
            raise ImportError(msg) from exc
        kwargs: dict[str, Any] = {
            "host": self._host,
            "username": self._username,
            "port": self._port,
            "known_hosts": self._known_hosts,
            "connect_timeout": _CONNECT_TIMEOUT_S,
            "login_timeout": _LOGIN_TIMEOUT_S,
        }
        if self._client_keys:
            kwargs["client_keys"] = self._client_keys
        if self._passphrase is not None:
            kwargs["passphrase"] = self._passphrase
        self._connection = await asyncssh_mod.connect(**kwargs)
        return self._connection

    async def _run_remote_bounded(
        self, command: str, limit: int, complete: Callable[[str], bool]
    ) -> str:
        """Run ``command`` and read AT MOST ``limit`` characters of its stdout.

        ``connection.run()`` collects the entire reply into memory before returning it, and the
        reply is composed by a shell on a machine the user controls -- so a cap expressed only in
        that shell is a cap the remote side is free to ignore. This is the control plane's own
        bound, and it matters because this command is polled for the whole life of every run from
        one process shared by every account.

        Read in a LOOP, because ``SSHReader.read(n)`` is a `read up to n` and not a `read n`: it
        returns the moment any data is buffered. The reply this bound exists for is composed by
        several separate writes on the remote side -- a header line, then two base64 frames -- so a
        single call reliably returns the header alone. The caller then sees payloads whose decoded
        length does not match the byte counts the header promised, treats the whole chunk as one
        that did not arrive intact, and refuses to advance its offsets: correct behaviour on a
        corrupt read, and permanent silence when every read is truncated the same way.

        The loop stops on ``complete``, not on EOF, and that distinction is the difference between
        a fast poll and a service-wide stall. EOF arrives when the remote closes the channel, which
        it does not do while ANY process still holds stdout -- a login shell that backgrounds a
        daemon, a tmux, or simply a hostile one. Waiting for it would turn every poll of that
        target into a full ``_COMMAND_TIMEOUT_S`` stall, and the orchestrator polls runs
        sequentially in one process shared by every account: a single such target would stop other
        people's runs being reconciled at all. The reply is self-delimiting, so there is no need to
        ask the remote to hang up before believing it has finished talking.
        """
        connection = await self._get_connection()
        async with asyncio.timeout(_COMMAND_TIMEOUT_S):
            process = await connection.create_process(command)
            try:
                pieces: list[str] = []
                remaining = limit
                while remaining > 0:
                    piece = str(await process.stdout.read(remaining) or "")
                    if not piece:  # EOF -- the remote hung up, which is also an ending
                        break
                    pieces.append(piece)
                    remaining -= len(piece)
                    if complete("".join(pieces)):
                        break
                return "".join(pieces)
            finally:
                process.close()
                # Bounded, because the deadline above has already been spent. `asyncio.timeout`
                # cancels this task ONCE, at the deadline; by the time a cancellation has unwound
                # into this `finally` there is no timer left to interrupt a fresh await, so an
                # unbounded drain here would hang the poller with nothing to stop it -- on exactly
                # the half-open connection that made the read time out in the first place.
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(process.wait_closed(), _CLOSE_DRAIN_S)

    async def _run_remote(
        self, command: str, *, check: bool = False, stdin: str | None = None
    ) -> tuple[int, str, str]:
        """Run ``command`` on the remote host; return (exit, stdout, stderr).

        ``stdin`` is written to the command's standard input and then closed. It is how file
        CONTENTS reach the remote: a command string is visible to every user on the host in
        ``/proc/<pid>/cmdline`` for as long as the command runs, and stdin is not.
        """
        connection = await self._get_connection()
        if stdin is None:
            result = await connection.run(command, check=check, timeout=_COMMAND_TIMEOUT_S)
        else:
            result = await connection.run(
                command, check=check, timeout=_COMMAND_TIMEOUT_S, input=stdin
            )
        # asyncssh reports no exit status (None) when the channel closed without one: the
        # connection dropped, or the remote was killed by a signal. That is not a success, and
        # reading it as 0 would let the workdir checks and the private writes fail open.
        exit_status = -1 if result.exit_status is None else int(result.exit_status)
        return (exit_status, str(result.stdout or ""), str(result.stderr or ""))

    async def _write_private_file(
        self, remote_workdir: str, name: str, content: str, what: str
    ) -> None:
        """Create ``name`` in the job's workdir, mode 0600, with ``content`` sent over stdin.

        ``umask 077`` is set by the command itself rather than inherited, so a permissive umask
        in the login shell cannot widen the mode. The command first changes INTO the workdir and
        checks it is the login user's own, then writes by bare name: the path is resolved once,
        and a path component swapped after that cannot redirect the write. Anything already at
        the name is refused outright — ``set -C`` alone would not do, because bash's noclobber
        still opens an existing FIFO or device for writing — and ``set -C`` then makes the create
        itself exclusive.
        """
        quoted = shlex.quote(name)
        script = (
            f"umask 077 && cd -P -- {shlex.quote(remote_workdir)} && test -O . "
            f"&& test ! -e {quoted} && test ! -L {quoted} && set -C && cat > {quoted}"
        )
        exit_status, _stdout, _stderr = await self._run_remote(
            f"bash -c {shlex.quote(script)}", stdin=content
        )
        if exit_status != 0:
            # Neither the content nor the remote's stderr is echoed: the first may be a secret,
            # and the second is composed by a shell on a machine this process does not control.
            err = f"SSHBackend: could not write the job's {what} (exit {exit_status})"
            raise RuntimeError(err)

    async def _make_private_workdir(self, remote_workdir: str) -> None:
        """Create the job's workdir mode 0700, refusing one that already exists.

        The root is created if missing and must be owned by the login user, and is narrowed to
        0700: a root another user controls could rename a job's directory away and put one of
        theirs in its place between this step and the next. The leaf is created WITHOUT ``-p``,
        so a directory or symlink already at the path fails the step rather than being reused —
        the job's secrets are about to be written into it. The checks run under an explicit
        ``bash`` because ``test -O`` is not portable across the login shells sshd may pick.

        The same step sweeps the root for secrets files stranded by submits that never launched
        (see ``_ORPHAN_SECRETS_AGE_MIN``) — before this job's setup, which runs as the same user,
        could read one.
        """
        root = shlex.quote(_not_an_option(self._remote_root))
        workdir = shlex.quote(_not_an_option(remote_workdir))
        # A job directory with a pid file was launched, and its own wrapper (or `cleanup`) owns
        # its secrets file; only an old file with no pid file beside it is an orphan.
        sweep = (
            f"for f in {root}/*/{SECRETS_FILE_NAME}; do "
            f'd="${{f%/*}}"; if [ -f "$f" ] && [ ! -e "$d/{_PID_FILE}" ] '
            f'&& [ -n "$(find "$f" -mmin +{_ORPHAN_SECRETS_AGE_MIN} 2>/dev/null)" ]; '
            f'then rm -f "$f"; fi; done'
        )
        script = (
            f"umask 077 && mkdir -p {root} && test -d {root} && test -O {root} "
            f"&& chmod 700 {root} && {{ {sweep}; true; }} && mkdir -m 700 {workdir} "
            f"&& test ! -L {workdir} && test -O {workdir}"
        )
        exit_status, _stdout, _stderr = await self._run_remote(f"bash -c {shlex.quote(script)}")
        if exit_status != 0:
            err = (
                f"SSHBackend: could not create a private workdir {remote_workdir!r} "
                f"(exit {exit_status}): it already exists, or {self._remote_root!r} is not a "
                f"directory owned by the login user"
            )
            raise RuntimeError(err)

    async def _populate_and_launch(self, task: Task, remote_workdir: str) -> tuple[str, bool]:
        """Write the job's files into its fresh workdir and launch it; return (pid, own_group)."""
        await self._write_private_file(
            remote_workdir, "wrapper.sh", _wrapper_script(task), "wrapper script"
        )
        if task.secrets:
            # Through stdin, never a command string or the wrapper: those are readable by any
            # user on the host while they exist, and the wrapper outlives the run. Written LAST,
            # immediately before the launch, so a submit that fails earlier leaves no secret
            # behind at all, and the window in which one could be stranded is a single command.
            await self._write_private_file(
                remote_workdir,
                SECRETS_FILE_NAME,
                render_secrets_payload(task.secrets),
                "secrets file",
            )

        # Launch detached, capture the PID, write the exit code on exit.
        #
        # sshd keeps the session channel open until it sees EOF on the command's stdout AND
        # stderr, not when the command exits — and every process in a backgrounded tree inherits
        # those descriptors. asyncssh's run() in turn resolves on channel close rather than on
        # exit-status, so a launcher that leaves them open makes submit() block for the entire
        # lifetime of the job it just launched. Redirecting the backgrounded subshell's OWN
        # descriptors is what releases the channel; the inner per-command redirections still win,
        # so the job's stdout/stderr keep landing in their log files.
        #
        # The brace group is load-bearing, not cosmetic: `&` binds looser than `&&`, so without it
        # the shell backgrounds the whole `cd … && ( … )` and-list and forks an OUTER subshell that
        # inherits the channel anyway — the redirection alone does not fix the hang. It also keeps
        # `cd` in the foreground shell, so the pid file is written inside the workdir instead of
        # $HOME, where concurrent submits would otherwise overwrite each other's handle.
        #
        # `trap '' HUP` covers the bookkeeping subshell at session teardown, which nohup does not:
        # nohup protects only the process it execs, so without the trap a hangup between launch and
        # completion loses the exit code and leaves a live job indistinguishable from a cancelled
        # one. `< /dev/null` detaches stdin so a long bootstrap that reads it sees EOF rather than
        # EIO once the channel is gone.
        # `set -m` (job control) is what gives the job a process group of its OWN, whose id equals
        # the pid recorded here — so cancel can stop the entire tree with a single kill. Without
        # it the subshell just joins the sshd session's group and the recorded pid names no group
        # at all, so `kill -- -PID` fails with ESRCH and stops nothing. That is the whole bug:
        # the recorded pid is a bookkeeper, and the work — the wrapper, the runner, the inference
        # engine holding the GPU — lives below it.
        #
        # It runs under an explicit `bash -c` because sshd hands the command to the user's LOGIN
        # shell, and job control does not survive that lottery: dash and sh accept `set -m` but
        # still leave background jobs in the session's group, and zsh rejects the option outright
        # and exits without launching anything. bash is already required here (the job runs as
        # `bash wrapper.sh`), so naming it adds no new dependency.
        launch_script = (
            "set -m; "
            f"cd {shlex.quote(remote_workdir)} && {{ "
            f'( trap "" HUP; nohup bash wrapper.sh > {_STDOUT_FILE} 2> {_STDERR_FILE}; '
            f"echo $? > {_EXIT_FILE} ) < /dev/null > /dev/null 2>&1 & "
            f"p=$!; echo $p > {_PID_FILE}; "
            # Job control is REPORTED, not assumed. `$-` carries `m` only if the shell really
            # enabled it, and `ps` corroborates that the job actually landed in a group of its
            # own. A shell built without job control therefore marks the job legacy and keeps the
            # single-pid probe instead of group-signalling into nothing. `ps` may find the job
            # already gone (a task that outran the probe), which says nothing either way, so an
            # empty reading defers to `$-`.
            "case $- in *m*) m=1;; *) m=0;; esac; "
            'g=$(ps -o pgid= -p "$p" 2>/dev/null | tr -dc 0-9); '
            f'printf "{_REPORT_MARKER} pid=%s m=%s g=%s\\n" "$p" "$m" "$g"; }}'
        )
        _exit, stdout, _stderr = await self._run_remote(
            f"bash -c {shlex.quote(launch_script)}", check=True
        )
        fields = _report_fields(stdout)
        pid = fields.get("pid", "")
        if not pid.isdigit():
            err = f"SSHBackend: unexpected pid output from remote: {stdout!r}"
            raise RuntimeError(err)
        measured_pgid = fields.get("g", "")
        own_group = fields.get("m") == "1" and measured_pgid in ("", pid)
        return pid, own_group

    async def _discard_workdir(self, job_id: str) -> bool:
        """Remove the workdir a failed submit created; return whether it is known to be gone.

        Bounded by ``_DISCARD_TIMEOUT_S`` rather than the command timeout, and it never raises:
        the submit's own failure is the one the caller must see.
        """
        try:
            exit_status, _stdout, _stderr = await asyncio.wait_for(
                self._run_remote(_remove_dir_command(self._remote_root, job_id)),
                _DISCARD_TIMEOUT_S,
            )
        except Exception:  # any failure here means "not known to be gone"
            return False
        return exit_status == 0

    async def submit(self, task: Task) -> Job:
        if task.num_nodes != 1:
            err = f"SSHBackend can only run single-node tasks; got num_nodes={task.num_nodes}"
            raise ValueError(err)
        # A task built with `model_copy(update=...)` skipped every validator; nothing is
        # delivered until its secrets have been through them.
        task = task.revalidated()

        job_id = uuid.uuid4().hex
        remote_workdir = f"{self._remote_root}/{job_id}"

        await self._make_private_workdir(remote_workdir)
        try:
            pid, own_group = await self._populate_and_launch(task, remote_workdir)
        except Exception as exc:
            # A submit that raises hands back no job, so nothing would ever clean this workdir —
            # and it may hold the secrets file, which only a wrapper that ran would have removed.
            if not await self._discard_workdir(job_id):
                handle = Job(
                    id=job_id,
                    backend=self._name,
                    task_name=task.name,
                    metadata={
                        "remote_workdir": remote_workdir,
                        "host": self._host,
                        "submitted_at": datetime.now(UTC).isoformat(),
                    },
                )
                err = (
                    f"SSHBackend: submit failed ({type(exc).__name__}) and its workdir "
                    f"{remote_workdir!r} could not be removed; pass this error's job to cleanup"
                )
                raise SubmitCleanupError(err, handle) from exc
            raise
        except BaseException:
            # A cancellation is re-raised as itself, whatever the discard managed: swallowing it
            # would break the caller's own timeout. The next submit's sweep is the backstop.
            await self._discard_workdir(job_id)
            raise

        return Job(
            id=job_id,
            backend=self._name,
            task_name=task.name,
            metadata={
                "pid": pid,
                # Whether `pid` also names the job's process GROUP. Jobs submitted before this
                # existed carry no flag, and must keep the single-pid probe: their pid is not a
                # pgid, so a group probe would report a live job as gone and a group signal would
                # stop nothing. Drop the flag and the legacy branches once such jobs have drained.
                "pgroup": own_group,
                "remote_workdir": remote_workdir,
                "host": self._host,
                "submitted_at": datetime.now(UTC).isoformat(),
            },
        )

    def _job_workdir(self, job: Job) -> str:
        if job.backend != self._name:
            err = f"SSHBackend: job belongs to backend {job.backend!r}, not {self._name!r}"
            raise ValueError(err)
        workdir = job.metadata.get("remote_workdir")
        if not isinstance(workdir, str) or not workdir:
            err = f"SSHBackend: job {job.id!r} missing remote_workdir metadata"
            raise ValueError(err)
        # Confined here rather than in each caller, so every method that composes a remote path
        # from it inherits the guard `cleanup` already asks for. A record whose metadata said
        # "../../../../etc" would otherwise have `logs`/`console`/`read_file` reading /etc.
        #
        # The part below the root must name ONE directory directly in it, which is all `submit`
        # ever creates. Not the root itself: "root/", "root/." and "root//" all pass a prefix
        # check, and `cleanup`'s `rm -rf` of any of them removes every job's workdir, a running
        # job's secrets file included. And not deeper: `cleanup` verifies the removal from inside
        # the root, which proves nothing about a directory between the root and the job's.
        prefix = self._remote_root + "/"
        below = workdir[len(prefix) :] if workdir.startswith(prefix) else ""
        if ".." in workdir.split("/") or below in ("", ".", "..") or "/" in below:
            err = (
                f"SSHBackend: job {job.id!r} workdir {workdir!r} is not under "
                f"remote_root {self._remote_root!r}"
            )
            raise ValueError(err)
        return workdir

    def _job_pid(self, job: Job) -> str:
        pid = job.metadata.get("pid")
        if not isinstance(pid, str) or not pid:
            err = f"SSHBackend: job {job.id!r} missing pid metadata"
            raise ValueError(err)
        return pid

    def _signal_target(self, job: Job) -> str:
        """What `kill` should address: the job's whole process group, or just its pid.

        A leading `-` makes `kill` treat the number as a process GROUP, which is what reaches the
        wrapper, the runner and the engine below it. Only jobs whose launcher CONFIRMED it got
        its own group are addressed that way — see the `pgroup` marker in submit.
        """
        pid = self._job_pid(job)
        return f"-{pid}" if job.metadata.get("pgroup") is True else pid

    async def status(self, job: Job) -> JobStatus:
        workdir = self._job_workdir(job)
        # Liveness is asked of the GROUP where there is one. The bookkeeping subshell can die
        # while the runner it launched keeps holding the GPU, and a pid-only probe calls that
        # job finished — so a partially-killed job would read terminal while its work continues.
        pid = self._signal_target(job)
        # Probe liveness, then check for the exit-code file the wrapper
        # writes when it terminates.
        # `cat` of an EMPTY exit file succeeds with no output, so MISSING must not be reached by
        # `||` alone — the marker is echoed only when the file is absent. Without that, an empty
        # file produced empty output that matched neither branch below and crashed the parse.
        probe_cmd = (
            f"kill -0 {shlex.quote(pid)} 2>/dev/null && echo RUNNING || "
            f"{{ test -f {shlex.quote(workdir)}/{_CANCELLED_FILE} && echo CANCELLED; }} || "
            f"{{ test -f {shlex.quote(workdir)}/{_EXIT_FILE} "
            f"&& cat {shlex.quote(workdir)}/{_EXIT_FILE}; }} || echo MISSING"
        )
        _exit, stdout, _stderr = await self._run_remote(_bash(probe_cmd))
        text = stdout.strip()
        submitted_at_raw = job.metadata.get("submitted_at")
        started_at: datetime | None = None
        if isinstance(submitted_at_raw, str):
            try:
                started_at = datetime.fromisoformat(submitted_at_raw)
            except ValueError:
                started_at = None

        if text == "RUNNING":
            return JobStatus(state="running", started_at=started_at)
        if text == "CANCELLED":
            # `cancel` left its marker, so this death was ASKED FOR. Nothing else may claim that.
            return JobStatus(
                state="cancelled",
                started_at=started_at,
                finished_at=datetime.now(UTC),
                message="cancelled",
            )
        if text == "MISSING":
            # Process gone, no exit file, and nobody cancelled it: the machine took it — an OOM
            # kill, a reboot, a segfault in the interpreter itself. That is a FAILURE, and calling
            # it "cancelled" both misreported it and (because diagnostics are captured only for
            # failures) threw away the logs of the one kind of death nobody can otherwise explain.
            return JobStatus(
                state="failed",
                started_at=started_at,
                finished_at=datetime.now(UTC),
                message="process died without recording an exit code (killed, or the host went away)",
            )
        # text should be a numeric exit code. An EMPTY read is the write-in-progress race, not a
        # verdict: the wrapper creates the file and writes to it as two steps, so a poll landing
        # between them sees an empty file. Reporting non-terminal keeps the job alive for one more
        # poll rather than inventing an outcome — and rather than crashing, which is what
        # `splitlines()[-1]` did on empty input (IndexError, which `except ValueError` never caught).
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if not lines:
            return JobStatus(
                state="running",
                started_at=started_at,
                message="exit file not written yet",
            )
        try:
            exit_code = int(lines[-1].strip())
        except ValueError:
            return JobStatus(
                state="failed",
                started_at=started_at,
                message=f"unparseable exit-file content: {text!r}",
            )
        return JobStatus(
            state="succeeded" if exit_code == 0 else "failed",
            exit_code=exit_code,
            started_at=started_at,
            finished_at=datetime.now(UTC),
            message="" if exit_code == 0 else f"non-zero exit ({exit_code})",
        )

    async def logs(self, job: Job, *, tail: int | None = None) -> str:
        workdir = self._job_workdir(job)
        if tail is not None and tail <= 0:
            err = f"tail must be >= 1 when set; got {tail}"
            raise ValueError(err)
        if tail is None:
            cmd = (
                f"cat {shlex.quote(workdir)}/{_STDOUT_FILE} 2>/dev/null; "
                f"cat {shlex.quote(workdir)}/{_STDERR_FILE} 2>/dev/null"
            )
        else:
            cmd = (
                f"tail -n {tail} {shlex.quote(workdir)}/{_STDOUT_FILE} "
                f"2>/dev/null; "
                f"tail -n {tail} {shlex.quote(workdir)}/{_STDERR_FILE} "
                f"2>/dev/null"
            )
        _exit, stdout, _stderr = await self._run_remote(_bash(cmd))
        return stdout

    async def read_file(self, job: Job, path: str, *, tail: int | None = None) -> str:
        workdir = self._job_workdir(job)
        rel = safe_workdir_relpath(path)
        if tail is not None:
            tail = int(tail)
            if tail <= 0:
                err = f"tail must be >= 1 when set; got {tail}"
                raise ValueError(err)
        # `rel` is validated workdir-relative and the full target is shlex-quoted, so the
        # path can't break the command. `head -c` byte-caps the result so a huge file
        # can't exhaust the polling process. Missing file -> errors swallowed -> "".
        target = shlex.quote(f"{workdir}/{rel}")
        if tail is None:
            cmd = f"head -c {MAX_READ_FILE_BYTES} {target} 2>/dev/null"
        else:
            cmd = f"tail -n {tail} {target} 2>/dev/null | head -c {MAX_READ_FILE_BYTES}"
        _exit, stdout, _stderr = await self._run_remote(_bash(cmd))
        return stdout

    async def console(
        self,
        job: Job,
        *,
        stdout_offset: int = 0,
        stderr_offset: int = 0,
        max_bytes: int = MAX_CONSOLE_CHUNK_BYTES,
    ) -> ConsoleChunk:
        workdir = self._job_workdir(job)
        budget = _console_budget(max_bytes)
        out_off, err_off = max(0, int(stdout_offset)), max(0, int(stderr_offset))
        # Every early return hands back the offsets UNCHANGED. Advancing past bytes that did not
        # arrive intact would lose them permanently; repeating a poll costs one round trip.
        unread = ConsoleChunk(stdout_offset=out_off, stderr_offset=err_off)

        raw = await self._run_remote_bounded(
            _bash(_console_command(workdir, out_off, err_off, budget)),
            _reply_limit(budget),
            _console_complete,
        )
        sizes, payloads = _console_frames(raw)
        if sizes is None or not _plausible(sizes, budget):
            return unread
        total_out, total_err, take_out, take_err = sizes
        out, err = _b64_text(payloads[0], take_out), _b64_text(payloads[1], take_err)
        if out is None or err is None:
            return unread

        dropped = (_unread_bytes(total_out, out_off) - take_out) + (
            _unread_bytes(total_err, err_off) - take_err
        )
        return ConsoleChunk(
            stdout=out,
            stderr=err,
            # The offsets advance to each file's CURRENT size, not to what was read: the skipped
            # middle is reported as dropped and must not be re-offered, or a busy job would keep
            # the reader permanently behind, forever re-dropping the same bytes.
            stdout_offset=total_out,
            stderr_offset=total_err,
            dropped_bytes=max(0, dropped),
        )

    async def cancel(self, job: Job) -> None:
        target = self._signal_target(job)
        workdir = self._job_workdir(job)
        # The marker is written BEFORE the signal, and deliberately not after: between the two the
        # process is already dying, and a `status` landing in that window would otherwise read the
        # death as one nobody asked for. Signalling the group also takes the bookkeeping subshell
        # with it, so no exit code is ever written on this path — the marker is the ONLY evidence
        # that this death was asked for.
        #
        # SIGTERM first, then SIGKILL, and the grace period is not merely politeness: the runner
        # uses it to tear down the model server it started, which lives in a session of its own
        # and is therefore not in this group. Killing outright would strand exactly the process
        # that holds the GPU.
        quoted = shlex.quote(target)
        cmd = (
            f"touch {shlex.quote(workdir)}/{_CANCELLED_FILE} 2>/dev/null; "
            f"kill -TERM -- {quoted} 2>/dev/null; "
            # Poll rather than sleeping the full grace: a job that goes down promptly should not
            # hold the caller open, and one that needs the time still gets it.
            f"for _ in $(seq 1 {_CANCEL_GRACE_S * 2}); do "
            f"kill -0 -- {quoted} 2>/dev/null || break; sleep 0.5; done; "
            f"kill -KILL -- {quoted} 2>/dev/null; "
            # The wrapper's trap removes the secrets file on SIGTERM, but a legacy job (no group
            # of its own) signals only the bookkeeping shell, and SIGKILL skips every trap. The
            # job is down by now, so whatever is still there has no reader left.
            f"rm -f {shlex.quote(_not_an_option(workdir))}/{SECRETS_FILE_NAME}; "
            "true"
        )
        await self._run_remote(_bash(cmd))

    async def cleanup(self, job: Job) -> None:
        """Remove the job's workdir and confirm it is gone; raise :class:`CleanupError` if not.

        The workdir may still hold the job's secrets file (a SIGKILL skips the wrapper's trap),
        so a removal that failed has to be visible to a caller that retries until one succeeds.
        """
        # `_job_workdir` confines to ONE directory directly in the remote_root, which is what makes
        # this `rm -rf` safe and lets the removal be checked from inside the root.
        workdir = self._job_workdir(job)
        name = workdir[len(self._remote_root) + 1 :]
        exit_status, _stdout, _stderr = await self._run_remote(
            _remove_dir_command(self._remote_root, name)
        )
        # The status is checked here rather than with `check=True`. asyncssh raises only on a
        # NONZERO status, so a channel that closed with none (a dropped connection, a killed
        # shell) would pass; and its error carries the remote's stderr, which names the files
        # `rm` could not remove. Neither the stderr nor the path's contents are echoed. A status
        # of -1 (no status at all) says nothing about the workdir, hence "not confirmed".
        if exit_status != 0:
            err = (
                f"SSHBackend: job {job.id!r}'s workdir was not confirmed removed "
                f"(exit {exit_status})"
            )
            raise CleanupError(err)

    async def close(self) -> None:
        """Close the underlying SSH connection if we own it."""
        if self._connection is not None and self._explicit_connection is None:
            self._connection.close()
            await self._connection.wait_closed()
            self._connection = None


def _not_an_option(path: str) -> str:
    """``path``, made unable to read as a command option.

    ``./`` rather than ``--``: the BSD userland's ``chmod`` has no ``--``.
    """
    return f"./{path}" if path.startswith("-") else path


# Removes "$1/$2" and exits 0 only if nothing is left there. `test` cannot tell "absent" from
# "cannot look": a stat that fails with EACCES reads as absent. So every check runs from INSIDE a
# directory the shell has just entered, which proves it can search it, and therefore that a
# negative `test` there means absent. Without that, a root at mode 000 made BSD `rm -rf root/job`
# exit 0 and both tests pass while the workdir and its secrets file stayed.
#
# A root that cannot be entered proves the job's directory absent only when the root itself is
# absent, and that is proved the same way, one directory up; the walk goes up until a directory
# can be entered, and exits 1 at the top. `-L` as well as `-e` because `test -e` follows a
# symlink and a dangling one would read as gone. CDPATH is unset because it would send a
# relative `cd` to a directory of the same name elsewhere. POSIX `sh` only.
_REMOVE_DIR_SCRIPT = (
    "unset CDPATH; "
    'if cd -P "$1" >/dev/null 2>&1; then '
    'rm -rf "./$2" && test ! -e "./$2" && test ! -L "./$2"; exit; fi; '
    "p=$1; while :; do "
    "case $p in */*) d=${p%/*} b=${p##*/} ;; *) d=. b=$p ;; esac; "
    '[ -n "$d" ] || d=/; '
    'if cd -P "$d" >/dev/null 2>&1; then test ! -e "./$b" && test ! -L "./$b"; exit; fi; '
    '[ "$d" != "$p" ] || exit 1; p=$d; done'
)


def _bash(script: str) -> str:
    """``script`` run by bash rather than by the login shell sshd hands the command to.

    That shell is whatever the account has: fish and tcsh reject the POSIX syntax these scripts
    use (``for ... do ... done``, ``$((...))``, ``${o:-0}``, ``2>/dev/null``), and a status, log,
    console or cancel command that fails there leaves a job unobservable or unstoppable. bash is
    already required (every job runs as ``bash wrapper.sh``), so naming it adds no prerequisite.
    The script travels as ONE quoted argument, so the login shell parses nothing of it.
    """
    return f"bash -c {shlex.quote(script)}"


def _remove_dir_command(root: str, name: str) -> str:
    """A command that removes ``root/name`` and exits 0 only if nothing is left at it.

    ``name`` is ONE path component: the checks run in ``root`` (see ``_REMOVE_DIR_SCRIPT``), and
    a deeper path would put an unsearchable directory back between them and what they test.
    ``rm -rf`` exits 0 for a path that is absent, which is what makes a repeated removal a
    success. Both go in as arguments, never as script text.
    """
    if not name or "/" in name or name in (".", ".."):
        err = f"SSHBackend: {name!r} is not a single directory name"
        raise ValueError(err)
    return (
        f"sh -c {shlex.quote(_REMOVE_DIR_SCRIPT)} sh "
        f"{shlex.quote(_not_an_option(root))} {shlex.quote(name)}"
    )


def _wrapper_script(task: Task) -> str:
    """The script the job runs as: the env, then setup and run, behind the secrets file's trap.

    It carries no secret. When the task has secrets the wrapper names only the PATH of the file
    they were written to, and its first act is a trap that removes that file on exit, so the
    file goes even when setup fails before the runner (which deletes it on read) ever starts.
    The trap lives in the wrapper's own shell and everything else runs in a subshell below it,
    so a trap the task's commands set cannot displace it (see
    :func:`~strata_forge.compute.backends.base.secrets_guarded_script`). The path is resolved
    when the wrapper starts, which is always inside the workdir.
    """
    exports = [f"export {k}={shlex.quote(v)}" for k, v in task.env.items()]
    if task.secrets:
        guarded = secrets_guarded_script(
            f'"$(pwd -P)/{SECRETS_FILE_NAME}"',
            task.setup,
            task.run,
            prelude=["set -e", *exports],
        )
        return f"#!/usr/bin/env bash\n{guarded}\n"
    body = f"{task.setup} && {task.run}" if task.setup else task.run
    return "\n".join(["#!/usr/bin/env bash", "set -e", *exports, body]) + "\n"


def _console_budget(max_bytes: int) -> int:
    """The per-STREAM slice budget. ``max_bytes`` is the total for the call, split evenly.

    Split rather than applied to each stream separately, so the ceiling a caller sizes a frame or
    a database column against is the one it actually gets. Evenly rather than first-come, because
    stderr is where a failure announces itself and a chatty stdout must not be able to starve it.

    Coerced and clamped rather than trusted: a value that arrived through JSON is a float, and
    ``[ "$n" -gt 65536.0 ]`` is not a comparison the remote shell can make -- it errors, leaves
    the slice length uncapped, and the cap silently ceases to exist.
    """
    try:
        cap = int(max_bytes)
    except TypeError, ValueError:
        cap = 0
    if cap < 2:
        err = f"max_bytes must be >= 2; got {max_bytes!r}"
        raise ValueError(err)
    return min(cap, MAX_CONSOLE_CHUNK_BYTES) // 2


def _reply_limit(budget: int) -> int:
    """How much of the remote's reply is worth reading: two base64 frames plus the header."""
    return 2 * (4 * ((budget + 2) // 3) + _CONSOLE_FRAME_SLACK) + _CONSOLE_FRAME_SLACK


def _unread_bytes(total: int, offset: int) -> int:
    """How much of a stream the caller has not seen.

    ``total < offset`` means the file SHRANK -- truncated by a restart that opened it with `>`,
    by logrotate, or by the user. Everything now in it is unread, and reporting the subtraction's
    negative result as zero would claim a continuous transcript across a hole.
    """
    return total - offset if total >= offset else total


def _plausible(sizes: tuple[int, int, int, int], budget: int) -> bool:
    """Is this header one a working remote could have produced?

    The reply is composed on the user's own machine, so it is input rather than instruction. A
    negative size reaches ``ConsoleChunk``'s ``ge=0`` and raises a ``ValidationError`` out of a
    backend method no caller is catching; a huge one is persisted as a resume cursor and then
    interpolated back into remote arithmetic that WRAPS at 64 bits rather than failing, which
    turns the next read into a replay.
    """
    if any(value < 0 or value > _MAX_PLAUSIBLE_BYTES for value in sizes):
        return False
    _total_out, _total_err, take_out, take_err = sizes
    return take_out <= budget and take_err <= budget


def _console_command(workdir: str, out_off: int, err_off: int, cap: int) -> str:
    """Compose the one-round-trip incremental console read.

    Sizes are measured and the slice lengths computed REMOTELY, in the same shell, so the two
    always describe the same instant. Measuring here and slicing there would race a job that is
    still writing, and the frame lengths would no longer match the payloads.

    The payloads are base64 so that byte counts survive the transport: the SSH channel hands back
    decoded text, and a raw slice that cut a multi-byte character mid-sequence would arrive with a
    length no longer equal to the number of bytes it represents — which is the one invariant the
    offsets depend on.
    """
    out = shlex.quote(f"{workdir}/{_STDOUT_FILE}")
    err = shlex.quote(f"{workdir}/{_STDERR_FILE}")
    return (
        # `tr -dc 0-9` because `wc -c` pads its output with spaces on BSD userlands; the default
        # covers a file the job has not created yet, which is not an error.
        f"o=$(wc -c < {out} 2>/dev/null | tr -dc 0-9); o=${{o:-0}}; "
        f"e=$(wc -c < {err} 2>/dev/null | tr -dc 0-9); e=${{e:-0}}; "
        # A negative pending count means the file SHRANK below where the reader was -- a
        # truncation or a rotation. Everything in it now is unread, so read from the start.
        f'no=$((o-{out_off})); [ "$no" -lt 0 ] && no=$o; [ "$no" -gt {cap} ] && no={cap}; '
        f'ne=$((e-{err_off})); [ "$ne" -lt 0 ] && ne=$e; [ "$ne" -gt {cap} ] && ne={cap}; '
        # Anchor each slice to its START. `tail -c N` counts back from the END OF THE FILE, and
        # the file is still being written -- so a job that appended between `wc` and `tail` would
        # hand back a window shifted off the one the header describes, losing bytes at the front
        # and re-delivering bytes at the back. Both are exactly what the offsets exist to prevent.
        # When the slice was capped this start is still the newest `cap` bytes.
        f"so=$((o-no+1)); se=$((e-ne+1)); "
        f'printf "{_CONSOLE_MARKER} %s %s %s %s\\n" "$o" "$e" "$no" "$ne"; '
        f'if [ "$no" -gt 0 ]; then tail -c +"$so" {out} 2>/dev/null | head -c "$no" '
        f'| base64 | tr -d "\\n"; fi; echo; '
        f'if [ "$ne" -gt 0 ]; then tail -c +"$se" {err} 2>/dev/null | head -c "$ne" '
        f'| base64 | tr -d "\\n"; fi; echo'
    )


def _console_complete(raw: str) -> bool:
    """Has the whole reply arrived, judged from the reply itself?

    Counted in NEWLINES rather than lines, because the two differ exactly when it matters: a
    payload still being written splits into a final element that looks like a complete line, so
    counting lines would call a half-delivered frame finished and hand the caller a base64 string
    shorter than its header promised -- the failure this read exists to avoid.

    Three terminators after the marker: the one ending the header line, and one for each of the
    two payload lines the command emits with `echo` whether or not the slice was empty.
    """
    start = raw.rfind(_CONSOLE_MARKER)
    return start >= 0 and raw.count("\n", start) >= 3


def _console_frames(raw: str) -> tuple[tuple[int, int, int, int] | None, tuple[str, str]]:
    """Split the reply into (sizes, payloads), or (None, ...) if the marker never arrived.

    Located by marker for the same reason `submit` does it: a login shell may print a banner, a
    motd or an rc file's chatter before anything this command wrote.
    """
    lines = raw.splitlines()
    index = next(
        (i for i in range(len(lines) - 1, -1, -1) if lines[i].startswith(_CONSOLE_MARKER)), None
    )
    if index is None:
        return None, ("", "")
    fields = lines[index].split()
    if len(fields) != 5:
        return None, ("", "")
    try:
        sizes = (int(fields[1]), int(fields[2]), int(fields[3]), int(fields[4]))
    except ValueError:
        return None, ("", "")
    tail = lines[index + 1 :]
    return sizes, (tail[0] if tail else "", tail[1] if len(tail) > 1 else "")


def _b64_text(payload: str, expected: int) -> str | None:
    """Decode one base64 frame, or None if it is not the ``expected`` number of bytes.

    None is not the same as empty: it means the payload did not arrive intact -- a remote with no
    `base64` binary, a reply cut short by the command timeout, a stray CR the alphabet forbids --
    and the caller must NOT advance its offset past bytes it never actually read.
    """
    if expected == 0:
        return ""
    try:
        data = base64.b64decode(payload, validate=True)
    except ValueError:  # binascii.Error subclasses it
        return None
    if len(data) != expected:
        return None
    # A byte slice can cut a multi-byte character in half; that boundary is cosmetic, not fatal.
    return data.decode("utf-8", errors="replace")
