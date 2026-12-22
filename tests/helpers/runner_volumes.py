# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The answer of a runner host whose declared volumes all have room (OMN-28173)."""

from __future__ import annotations

import shlex

_MOUNTS = ("/mnt/h051-nvme", "/mnt/h053-nvme2", "/mnt/h053-nvme", "/data", "/scratch")


def asked_paths(command: str) -> list[str]:
    """The folders a volume reading asks about: the words of its one shell loop."""
    words = command.split("for p in ", 1)[1].split("; do ", 1)[0]
    return shlex.split(words)


def roomy_volumes(command: str) -> str:
    lines = ["volumes\t"]
    for path in asked_paths(command):
        mount = next((m for m in _MOUNTS if path.startswith(f"{m}/")), "/")
        lines.append(f"{path}\t{mount}\t50\t400000000\t/dev/x")
    return "\n".join(lines) + "\n"
