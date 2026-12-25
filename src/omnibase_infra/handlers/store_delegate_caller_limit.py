# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""How long the shell around ``onex delegate`` lets it wait (OMN-20288).

Two limits are looked for. A ``timeout`` command among this process's ancestors
can be read from the process table. An agent's shell tool has a limit of its own
that no child can see; for a command in such a shell the settings store may name
a waiting time, which omnimarket's reader hands over.
"""

from __future__ import annotations

import importlib
import os
import re
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import click

#: omnimarket's reader of the stored waiting time.
WAIT_READER_MODULE = "omnimarket.handlers.delegation_caller_bound_reader"
#: Set by the agent's shell tool for every command it starts.
AGENT_SHELL_ENV = "CLAUDECODE"
_TIMEOUT_COMMANDS = frozenset({"timeout", "gtimeout"})
_OPTIONS_WITH_VALUE = frozenset({"-k", "--kill-after", "-s", "--signal"})
_DURATION = re.compile(r"(\d+(?:\.\d+)?)([smhd]?)")
_UNIT_SECONDS = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}


class ProcessRow(NamedTuple):
    """One line of the process table."""

    parent: int
    group: int
    age: float
    argv: tuple[str, ...]


def _age_seconds(elapsed: str) -> float:
    """``[[dd-]hh:]mm:ss`` as seconds."""
    days, _, clock = elapsed.rpartition("-")
    seconds = 0
    for part in clock.split(":"):
        seconds = seconds * 60 + int(part)
    return float(seconds + int(days or 0) * _UNIT_SECONDS["d"])


def read_process_table() -> dict[int, ProcessRow]:
    """The processes of this host by id; empty where ``ps`` cannot be run."""
    try:
        listed = subprocess.run(
            ["ps", "-A", "-o", "pid=,ppid=,pgid=,etime=,args="],
            capture_output=True,
            text=True,
            errors="replace",
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return {}
    table: dict[int, ProcessRow] = {}
    for line in listed.splitlines():
        cells = line.split()
        if len(cells) < 5:
            continue
        table[int(cells[0])] = ProcessRow(
            int(cells[1]), int(cells[2]), _age_seconds(cells[3]), tuple(cells[4:])
        )
    return table


def timeout_command_seconds(argv: Sequence[str]) -> float | None:
    """The duration of a ``timeout`` command line; ``None`` for any other command."""
    if Path(argv[0]).name not in _TIMEOUT_COMMANDS:
        return None
    words = iter(argv[1:])
    for word in words:
        if word in _OPTIONS_WITH_VALUE:
            next(words, None)
        elif not word.startswith("-"):
            duration = _DURATION.fullmatch(word)
            if duration is None:
                return None
            # A duration of 0 switches the limit off.
            seconds = float(duration[1]) * _UNIT_SECONDS[duration[2]]
            return seconds or None
    return None


def read_stored_wait() -> float | None:
    """The stored waiting time; ``None`` with no reader or no stored value."""
    try:
        reader = importlib.import_module(WAIT_READER_MODULE).read_caller_wait_seconds
    except (ImportError, AttributeError):
        return None
    stored = reader()
    return None if stored is None else float(stored)


def _at_most(age: float) -> float:
    """The most a process can be old: ``ps`` cuts its age to whole seconds."""
    return age + 1


class CallerLimit(NamedTuple):
    """What is known of the caller's shell when the wait begins."""

    #: Seconds until the wait has to end; ``None`` when no limit is known.
    seconds_left: float | None
    #: Whether the caller may be stopped with no chance to say a last word.
    may_be_stopped: bool


def read_caller_limit(
    *,
    pid: int | None = None,
    environ: Mapping[str, str] | None = None,
    table: Mapping[int, ProcessRow] | None = None,
    stored_wait: Callable[[], float | None] = read_stored_wait,
) -> CallerLimit:
    """The time the wait may still take.

    Before a limit that was read, as much time is kept free as this command took
    to get here: that is how slow the host is now, and the last line has to be
    written before the limit.

    The stored time counts from the start of the shell command, which is the
    leader of this process's group. A shell already older than the stored time
    has a longer limit than the shortest one, so the stored time says nothing
    about it. Nor does it about a command that leads its own group: the agent's
    shell did not start that one, a program with a limit of its own did.
    """
    environ = os.environ if environ is None else environ
    table = read_process_table() if table is None else table
    pid = os.getpid() if pid is None else pid
    started = pid
    own = table.get(started)
    kept_free = _at_most(own.age if own is not None else 0.0)
    left: list[float] = []
    seen: set[int] = set()
    while pid in table and pid not in seen:
        seen.add(pid)
        row = table[pid]
        limit = timeout_command_seconds(row.argv)
        if limit is not None:
            left.append(limit - _at_most(row.age) - kept_free)
        pid = row.parent
    if left:
        return CallerLimit(max(0.0, min(left)), True)
    if not environ.get(AGENT_SHELL_ENV) or (own is not None and own.group == started):
        return CallerLimit(None, False)
    try:
        stored = stored_wait()
    except (OSError, RuntimeError, ValueError) as exc:
        # The run goes on without this caller, so an unread setting costs no answer.
        click.echo(
            "onex delegate: the stored waiting time could not be read "
            f"({type(exc).__name__}); waiting until the run ends",
            err=True,
        )
        stored = None
    if stored is None:
        return CallerLimit(None, True)
    leader = table.get(own.group) if own is not None else None
    age = leader.age if leader is not None else 0.0
    return CallerLimit(stored - age if age < stored else None, True)
