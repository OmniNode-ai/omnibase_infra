# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The files under the state root that hold ``onex delegate`` runs (OMN-20288).

Caller slots: a lane has at most the stored number of runs published and
unanswered at once. A slot is an exclusive ``flock`` on one of N files in the
lane's own folder. The system releases it when the process ends, so a killed
caller leaves nothing to clean up.

Detached runs: ``--detach`` starts the command in its own session, so it goes on
when the caller's shell ends the caller. A supervisor holds a lock on the run
folder for as long as the command runs, keeps its stdout and stderr there and
records its exit code; ``--read-run`` replays the three.

A program that calls the command without ``--detach`` gets the same: its run is a
detached one from the start, and the command only waits for it. The shell that
stops the command, by a signal or a kill, ends the wait and never the run.
"""

from __future__ import annotations

import contextlib
import importlib
import os
import shlex
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextvars import ContextVar
from pathlib import Path

import click

from omnibase_infra.handlers.store_delegate_caller_limit import read_caller_limit

#: omnimarket's reader of the stored number (OMN-18873).
BOUND_READER_MODULE = "omnimarket.handlers.delegation_caller_bound_reader"
SLOTS_DIRNAME = "caller-slots"
STDOUT_FILE = "detached.stdout"
STDERR_FILE = "detached.stderr"
STDIN_FILE = "detached.stdin"
EXIT_FILE = "detached.exit"
LOCK_FILE = "detached.lock"
#: ``run_id,correlation_id`` handed to the detached command, which pops it.
DETACHED_IDS_ENV = "ONEX_DELEGATE_DETACHED_IDS"
EXIT_STILL_RUNNING = 75
#: Run with ``-m`` as the supervisor of a detached run.
_MODULE = "omnibase_infra.handlers.store_delegate_run_control"
#: ``click.Context.meta`` keys of what a detached start needs.
_ARGUMENTS_META_KEY = "omnibase_infra.delegate.arguments"
_IS_DETACHED_META_KEY = "omnibase_infra.delegate.is_detached"
_WAITS_APART_META_KEY = "omnibase_infra.delegate.waits_apart"
_UNATTRIBUTED_PREFIX = "unattributed:"
_POLL_SECONDS = 0.2
#: Where Linux names the unit (service or scope) a process runs in.
_CGROUP_FILE = Path("/proc/self/cgroup")

#: A duplicate of the caller's stderr, kept while the run's own output is held back.
_CALLER_STDERR: ContextVar[int | None] = ContextVar("caller_stderr", default=None)


@contextlib.contextmanager
def keeping_caller_stderr() -> Iterator[None]:
    """Keep a way to the caller's stderr across a capture of file descriptor 2."""
    descriptor = os.dup(2)
    token = _CALLER_STDERR.set(descriptor)
    try:
        yield
    finally:
        _CALLER_STDERR.reset(token)
        os.close(descriptor)


def _say_to_caller(line: str) -> None:
    descriptor = _CALLER_STDERR.get()
    if descriptor is None:
        click.echo(line, err=True)
    else:
        os.write(descriptor, f"{line}\n".encode())


def _open_private(path: Path, flags: int) -> int:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    flags |= os.O_CREAT
    return os.open(path, flags, 0o600)


def _try_lock(path: Path) -> int | None:
    """The descriptor holding an exclusive lock on ``path``, or ``None`` if held."""
    import fcntl  # POSIX only, so not at import time

    descriptor = _open_private(path, os.O_RDWR)
    try:
        mode = fcntl.LOCK_EX
        mode |= fcntl.LOCK_NB
        fcntl.flock(descriptor, mode)
    except BlockingIOError:
        os.close(descriptor)
        return None
    return descriptor


def read_caller_bound() -> int | None:
    """The stored number of runs one lane may have in flight; ``None`` is no bound.

    An install whose omnimarket has no reader, or a store that names no number,
    is unbounded. A reader that raises is not caught: a stored value that cannot
    be read is never treated as absent.
    """
    try:
        reader = importlib.import_module(BOUND_READER_MODULE).read_caller_runs_in_flight
    except (ImportError, AttributeError):
        return None
    bound = reader()
    if bound is None:
        return None
    if int(bound) < 1:
        raise click.ClickException(
            f"the stored number of runs in flight per caller is {bound}; "
            "it must be 1 or more"
        )
    return int(bound)


@contextlib.contextmanager
def caller_slot(
    state_root: Path, caller_lane: str | None, bound: int | None
) -> Iterator[None]:
    """Hold one of the lane's ``bound`` slots, waiting while all are held.

    A run with no bound, no lane or only the derived ``unattributed:`` name takes
    none: there is no one caller to count.
    """
    if (
        bound is None
        or caller_lane is None
        or caller_lane.startswith(_UNATTRIBUTED_PREFIX)
    ):
        yield
        return
    folder = state_root / SLOTS_DIRNAME / caller_lane
    said = False
    while True:
        for number in range(bound):
            descriptor = _try_lock(folder / f"slot-{number}.lock")
            if descriptor is None:
                continue
            try:
                yield
            finally:
                os.close(descriptor)
            return
        if not said:
            _say_to_caller(
                f"onex delegate: {bound} runs of caller lane {caller_lane} are open "
                f"on this host (the bound is {bound}); nothing was sent yet, "
                "waiting for one to end"
            )
            said = True
        time.sleep(_POLL_SECONDS)


def start_detached(
    state_root: Path,
    run_id: str,
    command: Sequence[str],
    stdin_bytes: bytes | None,
    *,
    environ: dict[str, str] | None = None,
) -> None:
    """Start ``command`` in its own session, its output kept in the run folder."""
    run_dir = (state_root / "runs" / run_id).resolve()
    lock = _try_lock(run_dir / LOCK_FILE)
    if lock is None:
        raise click.ClickException(f"run {run_id} is already running")
    try:
        stdin_path: Path | None = None
        if stdin_bytes is not None:
            stdin_path = run_dir / STDIN_FILE
            with os.fdopen(_open_private(stdin_path, os.O_WRONLY), "wb") as handle:
                handle.write(stdin_bytes)
        with (
            open(stdin_path or os.devnull, "rb") as stdin,
            os.fdopen(_open_private(run_dir / STDOUT_FILE, os.O_WRONLY), "wb") as out,
            os.fdopen(_open_private(run_dir / STDERR_FILE, os.O_WRONLY), "wb") as err,
        ):
            # The supervisor inherits the lock, so the run reads as running from
            # before this function returns until the supervisor exits.
            started = subprocess.Popen(
                [sys.executable, "-P", "-m", _MODULE, str(run_dir), *command],
                stdin=stdin,
                stdout=out,
                stderr=err,
                env=environ,
                pass_fds=(lock,),
                start_new_session=True,
            )
        # It hands over to a child of its own and ends, so the supervisor is no
        # descendant of the caller: a kill that walks the process tree misses it.
        if started.wait() != 0:
            raise click.ClickException(f"run {run_id} could not be started")
    finally:
        os.close(lock)


def read_detached(state_root: Path, run_id: str, wait_seconds: float) -> int:
    """Replay a finished detached run and return its exit code; 75 while it runs."""
    run_dir = (state_root / "runs" / run_id).resolve()
    if not (run_dir / LOCK_FILE).is_file():
        click.echo(
            f"onex delegate: no detached run {run_id} under {state_root}", err=True
        )
        return 1
    if not _wait_for_end(run_dir, wait_seconds):
        click.echo(
            f"onex delegate: run {run_id} is still running; read it again with "
            "--read-run, or add --wait <seconds>",
            err=True,
        )
        return EXIT_STILL_RUNNING
    return _replay(run_dir)


def _wait_for_end(run_dir: Path, wait_seconds: float | None) -> bool:
    """Whether the run ended within ``wait_seconds``; ``None`` waits until it ends."""
    deadline = None if wait_seconds is None else time.monotonic() + wait_seconds
    while True:
        lock = _try_lock(run_dir / LOCK_FILE)
        if lock is not None:
            os.close(lock)
            return True
        if deadline is not None and time.monotonic() >= deadline:
            return False
        time.sleep(_POLL_SECONDS)


def _replay(run_dir: Path) -> int:
    """Print what a finished run printed and return its exit code."""
    for name, stream in ((STDERR_FILE, sys.stderr), (STDOUT_FILE, sys.stdout)):
        stream.write((run_dir / name).read_text(encoding="utf-8", errors="replace"))
        stream.flush()
    try:
        return int((run_dir / EXIT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        click.echo(
            f"onex delegate: run {run_dir.name} ended without recording an exit code; "
            f"see {run_dir / 'receipt.json'}",
            err=True,
        )
        return 1


class DelegateTimeoutExceededError(BaseException):
    """The CLI-level hard timeout backstop fired (OMN-14397).

    ``RuntimeLocal`` enforces its own timeout cooperatively via
    ``asyncio.wait_for`` (``omnibase_core.runtime.runtime_local``), which only
    preempts at an ``await`` point. A response-listener stuck in a
    synchronous, non-cooperative blocking call (e.g. a raw blocking socket
    read on the Kafka path) never yields control back to the event loop, so
    that timeout silently never fires and the CLI process hangs past its own
    declared ``--timeout``, requiring a manual ``kill`` (observed on a
    lab lane). This exception signals the ``SIGALRM``-based backstop below,
    which fires unconditionally after the grace window regardless of what the
    process is doing — including inside a blocking syscall.

    Deliberately subclasses :class:`BaseException`, not :class:`Exception`
    (round-2 fix, OMN-14397). ``run_receipt_mode`` wraps the exact call that
    hangs in a broad ``except Exception as exc:`` (``receipt_mode.py`` — logs
    and continues rather than re-raising, by design, for genuine runtime
    failures); an ``Exception``-based timeout signal fired mid-call would be
    silently swallowed there, and the CLI's ``except
    DelegateTimeoutExceededError`` in :func:`run_delegate` would never see
    it — the exact same reason :class:`KeyboardInterrupt` and
    :class:`SystemExit` are direct ``BaseException`` subclasses rather than
    ``Exception`` subclasses. A signal-driven abort must not be catchable by
    ordinary application error handling anywhere on the call path, including
    inside ``RuntimeLocal`` (``omnibase_core.runtime.runtime_local``, which
    has its own ``except Exception`` blocks around the hang) and inside
    ``run_receipt_mode``'s own follow-on artifact/telemetry I/O
    (``receipt_mode.py`` lines ~600-732, which run after the guarded call and
    would otherwise have zero timeout coverage once the one-shot
    ``signal.alarm`` had already fired and been swallowed once).
    """


@contextlib.contextmanager
def hard_timeout(seconds: int) -> Iterator[None]:
    """Enforce a hard wall-clock timeout via ``SIGALRM`` (POSIX only).

    Unlike ``asyncio.wait_for``, ``SIGALRM`` interrupts blocking syscalls, so
    it aborts a hung delegation call even when the hang is inside
    non-cooperative blocking I/O (OMN-14397). No-ops on platforms without
    ``SIGALRM`` (e.g. Windows) — timeout enforcement there is best-effort via
    ``RuntimeLocal``'s internal ``asyncio.wait_for`` only.
    """
    if not hasattr(signal, "SIGALRM"):
        yield
        return

    def _on_alarm(signum: int, frame: object) -> None:
        raise DelegateTimeoutExceededError(
            f"onex delegate: exceeded hard timeout of {seconds}s "
            "(declared --timeout plus grace window) — aborting hung call."
        )

    previous_handler = signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)


def _read_process_facts(signum: int) -> dict[str, object]:
    """The signal, and this process's parent id, group and unit, to trace a sender.

    Numbers and a unit name only: no command line and no environment. A fact the
    system does not give is left out, never filled in.
    """
    facts: dict[str, object] = {
        "signal": signal.Signals(signum).name,
        "parent_pid": os.getppid(),
    }
    if hasattr(os, "getpgrp"):
        facts["process_group_id"] = os.getpgrp()
    with contextlib.suppress(OSError, UnicodeDecodeError):
        for line in _CGROUP_FILE.read_text(encoding="utf-8").splitlines():
            parts = reversed(line.split(":", 2)[-1].split("/"))
            unit = next((x for x in parts if x.endswith((".service", ".scope"))), "")
            if unit:
                facts["unit"] = unit
                break
    return facts


class DelegateCallerInterruptedError(BaseException):
    """The caller ended this process with a signal it lets a process answer (OMN-17427).

    A caller's own timeout is the common way a delegation ends with no terminal:
    ``landing_text.py`` gives the command 300 s and kills it. ``SIGTERM`` and
    ``SIGHUP`` (and ``SIGINT`` from a terminal) can be answered, so this
    process writes its receipt before it exits; ``SIGKILL`` cannot, which is why
    the provisional receipt is filed before the wait as well.

    A :class:`BaseException` for the same reason as
    :class:`DelegateTimeoutExceededError`: ``run_receipt_mode`` and the runtime
    wrap the blocking call in broad ``except Exception`` blocks that would
    otherwise swallow the signal.
    """

    def __init__(self, signum: int) -> None:
        self.signum = signum
        # Read as the signal arrives: a parent that exits next is replaced.
        self.process_facts = _read_process_facts(signum)
        super().__init__(f"onex delegate: ended by {signal.Signals(signum).name}")


@contextlib.contextmanager
def caller_interrupt_guard() -> Iterator[None]:
    """Turn the signals a caller ends a command with into one typed exception."""
    caught = tuple(
        getattr(signal, name)
        for name in ("SIGTERM", "SIGHUP", "SIGINT")
        if hasattr(signal, name)
    )

    def _on_signal(signum: int, frame: object) -> None:
        raise DelegateCallerInterruptedError(signum)

    previous = {signum: signal.signal(signum, _on_signal) for signum in caught}
    try:
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler if handler is not None else signal.SIG_DFL)


def begin_command(
    ctx: click.Context, arguments: Sequence[str]
) -> tuple[uuid.UUID, uuid.UUID]:
    """The ids of the run this command is for; keeps what a detached start needs."""
    given = detached_identity()
    ctx.meta[_ARGUMENTS_META_KEY] = list(arguments)
    ctx.meta[_IS_DETACHED_META_KEY] = given is not None
    return given or (uuid.uuid4(), uuid.uuid4())


def is_no_run_of_its_own(ctx: click.Context) -> bool:
    """Whether the run this command names happens in another process."""
    params = ctx.params
    ctx.meta[_WAITS_APART_META_KEY] = not ctx.meta[
        _IS_DETACHED_META_KEY
    ] and called_by_a_program(params.get("prompt_file"))
    return bool(
        ctx.meta[_WAITS_APART_META_KEY]
        or params.get("detach")
        or params.get("read_run") is not None
    )


def detached_identity() -> tuple[uuid.UUID, uuid.UUID] | None:
    """The ids the detaching process gave this one, taken once."""
    given = os.environ.pop(DETACHED_IDS_ENV, "")
    if not given:
        return None
    run_id, correlation_id = given.split(",")
    return uuid.UUID(run_id), uuid.UUID(correlation_id)


def detach_options[F: Callable[..., object]](command: F) -> F:
    """Add ``--detach``, ``--read-run`` and ``--wait`` to a click command."""
    wait = click.option(
        "--wait",
        "wait_seconds",
        type=click.FloatRange(min=0),
        default=None,
        help="With --read-run, wait up to this many seconds for the run to end.",
    )
    read_run = click.option(
        "--read-run",
        "read_run",
        type=click.UUID,
        default=None,
        help=(
            "Print what a --detach run printed, with its exit code; exits 75 "
            "while it is still running."
        ),
    )
    detach = click.option(
        "--detach",
        is_flag=True,
        default=False,
        help="Start the run in its own session, print its run id and exit.",
    )
    return detach(read_run(wait(command)))


def called_by_a_program(prompt_file: str | None) -> bool:
    """Whether this call is one whose run must outlive it.

    A person at a terminal keeps the run in the foreground, where Ctrl-C ends it.
    A prompt file that is no regular file (a shell's ``<(...)``) belongs to this
    process and could not be read by another one.
    """
    if not hasattr(os, "fork") or sys.stdout.isatty() or sys.stderr.isatty():
        return False
    return prompt_file in (None, "-") or Path(str(prompt_file)).is_file()


def _pending_line(run_id: uuid.UUID, correlation_id: uuid.UUID) -> str:
    return (
        f'{{"skill_name": "delegate", "run_id": "{run_id}", '
        f'"correlation_id": "{correlation_id}", "status": "pending"}}'
    )


def _wait_for_own_run(
    start: Callable[[], None],
    *,
    state_root: Path,
    run_id: uuid.UUID,
    correlation_id: uuid.UUID,
    json_output: bool,
    result_only: bool,
) -> int:
    """Start the run and wait for it as long as the caller's shell allows.

    Returns the run's own exit code after printing what it printed, or 75 with
    the command that reads the answer later.
    """
    run_dir = (state_root / "runs" / str(run_id)).resolve()
    command = (
        f"onex delegate --read-run {run_id} "
        f"--state-root {shlex.quote(str(state_root.resolve()))}"
    )
    started = False
    ended = False
    try:
        with caller_interrupt_guard():
            start()
            started = True
            limit = read_caller_limit()
            if limit.may_be_stopped and not result_only:
                click.echo(
                    f"onex delegate: if this shell stops, the run goes on; read its "
                    f"answer with: {command}",
                    err=True,
                )
            ended = _wait_for_end(run_dir, limit.seconds_left)
    except DelegateCallerInterruptedError as exc:
        if not started:
            click.echo(f"{exc}; nothing was sent", err=True)
            return 128 + exc.signum
    if ended:
        return _replay(run_dir)
    # The caller may have closed its end already; the run does not depend on it.
    with contextlib.suppress(OSError):
        click.echo(
            f"onex delegate: run {run_id} is still running and goes on without this "
            f"shell; read its answer with: {command}",
            err=True,
        )
        if json_output:
            click.echo(_pending_line(run_id, correlation_id))
    return EXIT_STILL_RUNNING


def detach_or_read(
    ctx: click.Context,
    command: Sequence[str],
    state_root: Path,
    run_id: uuid.UUID,
    correlation_id: uuid.UUID,
) -> int | None:
    """Do what ``--detach`` or ``--read-run`` asks, or wait for a run of its own.

    A call without either option that a program made is the last. ``None`` means
    that the run happens in this process.
    """
    params = ctx.params
    arguments: list[str] = ctx.meta[_ARGUMENTS_META_KEY]
    detach = bool(params["detach"])
    read_run: uuid.UUID | None = params["read_run"]
    wait_seconds: float | None = params["wait_seconds"]
    json_output = bool(params["force_json"])
    if detach and read_run is not None:
        raise click.UsageError("--detach and --read-run are mutually exclusive.")
    if wait_seconds is not None and read_run is None:
        raise click.UsageError("--wait needs --read-run.")
    if read_run is not None:
        return read_detached(state_root, str(read_run), wait_seconds or 0)
    if not detach and not ctx.meta[_WAITS_APART_META_KEY]:
        return None
    end = arguments.index("--") if "--" in arguments else len(arguments)
    forwarded = [a for a in arguments[:end] if a != "--detach"] + list(arguments[end:])
    reads_stdin = "-" in (params["prompt"], params["prompt_file"])
    stdin_bytes = sys.stdin.buffer.read() if reads_stdin else None

    def _start() -> None:
        start_detached(
            state_root,
            str(run_id),
            [*command, *forwarded],
            stdin_bytes,
            environ={**os.environ, DETACHED_IDS_ENV: f"{run_id},{correlation_id}"},
        )

    if not detach:
        return _wait_for_own_run(
            _start,
            state_root=state_root,
            run_id=run_id,
            correlation_id=correlation_id,
            json_output=json_output,
            result_only=bool(params["result_only"]),
        )
    _start()
    click.echo(_pending_line(run_id, correlation_id) if json_output else str(run_id))
    return 0


def _supervise(run_dir: Path, command: Sequence[str]) -> int:
    """Run ``command`` to its end and record its exit code in ``run_dir``."""
    code = subprocess.run(command, check=False).returncode
    if code < 0:
        code = 128 - code
    pending = run_dir / f"{EXIT_FILE}.tmp"
    pending.write_text(str(code), encoding="utf-8")
    pending.replace(run_dir / EXIT_FILE)
    return code


if __name__ == "__main__":
    if os.fork():
        os._exit(0)
    sys.exit(_supervise(Path(sys.argv[1]), sys.argv[2:]))
