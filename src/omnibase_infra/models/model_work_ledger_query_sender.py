# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Who is asking the work-ledger query node (OMN-27953).

The node counts each request it answers. It counted 990 unfiltered paged row reads in 10 minutes in
bursts of 140 to 195 pages about once a minute, and the request named no caller, so the owner of the
burst could not be read. The shared client stamps the caller's own name from its environment.

The name is, in order: ``ONEX_LEDGER_SENDER`` (a unit that declares its own name), ``ONEX_LANE`` (a
lane), the launchd job label in ``XPC_SERVICE_NAME`` (a login session carries ``0`` or an
``application.`` label, which names nobody), and last the process and the command that started it,
``proc:<process>:<parent>``. The name is a bounded token with no whitespace; the node cuts any sender
to its own bound and never refuses one.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import PurePath
from typing import Self

from pydantic import BaseModel, ConfigDict, Field

MAX_SENDER_CHARS = 128
_UNSAFE = re.compile(r"[^A-Za-z0-9_.:/@-]")
_NAMING_ENV = ("ONEX_LEDGER_SENDER", "ONEX_LANE")
_LOGIN_LABEL_PREFIX = "application."
_INTERPRETERS = frozenset({"python", "python3", "bash", "sh", "zsh", "env", "uv"})


def _token(value: str) -> str:
    return _UNSAFE.sub("_", value.strip())[:MAX_SENDER_CHARS]


def _process_name(argv: Sequence[str]) -> str:
    """The program or package a process runs: ``__main__.py`` is named by its package."""
    if not argv or not argv[0]:
        return ""
    path = PurePath(argv[0])
    if path.name == "__main__.py" and path.parent.name:
        return path.parent.name
    return path.name


def _command_name(command: str) -> str:
    """The module (``-m``) or script a command line runs, else its program."""
    words = command.split()
    for index, word in enumerate(words):
        if word == "-m" and index + 1 < len(words):
            return words[index + 1].rsplit(".", 1)[-1]
    for word in words:
        name = PurePath(word).name
        if name and not word.startswith("-") and name not in _INTERPRETERS:
            return name
    return PurePath(words[0]).name if words else ""


@cache
def _command_of(pid: int, wait_s: float) -> str | None:
    """The command line of a process, or None when it cannot be read within ``wait_s``.

    Read once per process: a paged read sends a request per page and the parent does not change.
    """
    try:
        done = subprocess.run(
            ["ps", "-o", "command=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=wait_s,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = done.stdout.strip()
    return text if done.returncode == 0 and text else None


class ModelWorkLedgerQuerySender(BaseModel):
    """The caller's name as the node's counting line prints it: a bounded token, no whitespace."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    token: str = Field(min_length=1, max_length=MAX_SENDER_CHARS)

    @classmethod
    def resolve(
        cls, environ: Mapping[str, str], argv: Sequence[str], parent: str | None
    ) -> Self | None:
        """The sender for a request, or None when nothing names the caller."""
        for name in _NAMING_ENV:
            if declared := _token(environ.get(name, "")):
                return cls(token=declared)
        label = environ.get("XPC_SERVICE_NAME", "").strip()
        if label and label != "0" and not label.startswith(_LOGIN_LABEL_PREFIX):
            return cls(token=_token(label))
        if not (own := _token(_process_name(argv))):
            return None
        caller = _token(_command_name(parent)) if parent else ""
        return cls(token=f"proc:{own}:{caller}" if caller else f"proc:{own}")

    @classmethod
    def of_this_process(cls, wait_s: float) -> Self | None:
        """The sender of the running process: its environment, arguments and parent.

        ``wait_s`` bounds the one read of the parent's command line; the caller's own request
        timeout is the bound a read of this kind can be given.
        """
        return cls.resolve(os.environ, sys.argv, _command_of(os.getppid(), wait_s))
