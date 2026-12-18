# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The runtime image must ship compiled bytecode (OMN-17427).

RED on the parent commit: the runtime stage sets ``PYTHONDONTWRITEBYTECODE=1``, the
deployed root file system is read-only, the ``python:slim`` base ships no ``.pyc``
for the standard library, and the builder stage deletes the venv's ``__pycache__``
directories. So no ``.pyc`` existed anywhere in the image and every process start
re-compiled every module it imported (a work-ledger store read in a lab pod spent
2.5 to 3.4 s of 3.3 to 4.7 s in imports, against 0.9 to 1.0 s with the cache).

The assertions read the Dockerfile, with no Docker daemon: a compile step exists in
the runtime stage, covers the standard library, the venv and the source tree, and
sits after the last ``COPY`` that can change any of them.
"""

from __future__ import annotations

import re

import pytest

from tests.unit.docker.conftest import DOCKER_DIR

pytestmark = [pytest.mark.unit]

_COMPILE_RE = re.compile(
    r"^RUN\s+python\s+-m\s+compileall\b(?P<args>.*)$", re.MULTILINE
)
_REQUIRED_TREES = ("/usr/local/lib/python3.12", "/app/.venv", "/app/src")


def _runtime_stage() -> str:
    source = (DOCKER_DIR / "Dockerfile.runtime").read_text(encoding="utf-8")
    marker = re.search(r"^FROM\s+\S+\s+AS\s+runtime\s*$", source, re.MULTILINE)
    assert marker is not None, "no `AS runtime` stage in Dockerfile.runtime"
    return source[marker.end() :]


def test_runtime_stage_compiles_stdlib_venv_and_source() -> None:
    matches = list(_COMPILE_RE.finditer(_runtime_stage()))
    assert len(matches) == 1, (
        "the runtime stage needs exactly one `RUN python -m compileall` step "
        f"(found {len(matches)}): without it the image ships no .pyc and every "
        "process start re-compiles its imports"
    )
    args = matches[0].group("args")
    for tree in _REQUIRED_TREES:
        assert tree in args, f"compileall must cover {tree}: {args.strip()}"


def test_compile_step_follows_every_copy_into_a_compiled_tree() -> None:
    stage = _runtime_stage()
    compile_match = _COMPILE_RE.search(stage)
    assert compile_match is not None
    later_copies = [
        line
        for line in stage[compile_match.end() :].splitlines()
        if re.match(r"^COPY\b", line) and "/app/src" in line
    ]
    assert later_copies == [], (
        "a COPY into /app/src after the compile step leaves uncompiled or stale "
        f"bytecode: {later_copies}"
    )
