# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The runtime image ships compiled handler sources (OMN-26322 AC7).

A runtime image with no ``.pyc`` files compiles every handler module on the event
loop the first time wiring imports it. The image sets
``PYTHONDONTWRITEBYTECODE=1``, so nothing is written later either: the compile has
to happen in the build.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

_DOCKERFILE = Path(__file__).resolve().parents[2] / "docker" / "Dockerfile.runtime"
_SRC = "/app/src"
_SITE_PACKAGES = "/app/.venv/lib/python3.12/site-packages"
_PYTHON = "/app/.venv/bin/python"


def _runtime_stage() -> list[str]:
    """Instructions of the last build stage, comments dropped, continuations joined."""
    lines = [
        line
        for line in _DOCKERFILE.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    ]
    joined = re.sub(r"\\\n", " ", "\n".join(lines))
    instructions = [line.strip() for line in joined.splitlines() if line.strip()]
    last_from = max(i for i, x in enumerate(instructions) if x.startswith("FROM "))
    return instructions[last_from:]


def _compile_step() -> tuple[int, str]:
    steps = [
        (i, x.removeprefix("RUN ").strip())
        for i, x in enumerate(_runtime_stage())
        if x.startswith("RUN ") and "compileall" in x
    ]
    assert len(steps) == 1, f"runtime stage needs one compileall step, found {steps}"
    return steps[0]


def _run_compile_step(src: Path, site: Path) -> subprocess.CompletedProcess[str]:
    """Run the Dockerfile's own command against stand-ins for the image paths."""
    argv = [
        {_PYTHON: sys.executable, _SRC: str(src), _SITE_PACKAGES: str(site)}.get(a, a)
        for a in shlex.split(_compile_step()[1])
    ]
    return subprocess.run(
        argv,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        check=False,
    )


def _write(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return path


@pytest.mark.unit
def test_compile_step_follows_every_python_source_and_is_kept() -> None:
    stage = _runtime_stage()
    index, command = _compile_step()
    sources = [
        i
        for i, x in enumerate(stage)
        if x.startswith("COPY ") and (x.endswith((" /app/src/", " /app/.venv")))
    ]
    assert len(sources) == 2, "expected the venv and src COPY in the runtime stage"
    assert index > max(sources)
    assert {_SRC, _SITE_PACKAGES} <= set(shlex.split(command))
    assert "||" not in command and ";" not in command, "a failed compile must fail"
    assert not any("__pycache__" in x or ".pyc" in x for x in stage[index + 1 :])


@pytest.mark.unit
def test_compile_step_writes_bytecode_for_handler_sources(tmp_path: Path) -> None:
    src, site = tmp_path / "src", tmp_path / "site"
    handler = _write(src / "pkg" / "handlers" / "handler_x.py", "X = 1\n")
    dependency = _write(site / "dep" / "mod.py", "Y = 2\n")
    # aenum ships a Python 2 module that no Python 3 can compile.
    _write(site / "aenum" / "_py2.py", "print 'python 2'\n")

    result = _run_compile_step(src, site)

    assert result.returncode == 0, result.stdout + result.stderr
    for source in (handler, dependency):
        assert Path(importlib.util.cache_from_source(str(source))).is_file()


@pytest.mark.unit
def test_compile_step_fails_the_build_on_a_broken_handler(tmp_path: Path) -> None:
    src, site = tmp_path / "src", tmp_path / "site"
    site.mkdir()
    _write(src / "pkg" / "handler_broken.py", "def (:\n")

    assert _run_compile_step(src, site).returncode != 0
