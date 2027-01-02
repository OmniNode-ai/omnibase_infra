# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28606: what Docker Compose renders for a kernel is one statement about its store.

The unit check reads the compose files itself. This one runs the real
``docker compose config`` over every stack that check finds and judges the
environment each kernel container would be given: a named settings store, or the
declared absence of one, never both and never neither. A lane whose overlay names
a store is layered over a file that declares the absence, so only the rendered
result shows which of the two a container holds.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.ci.test_every_kernel_declares_its_settings_store import (
    DOCKER,
    _declaration,
    _is_kernel,
    _services,
    _stacks,
    _started,
)

pytestmark = pytest.mark.integration

_REQUIRED = re.compile(r"\$\{([A-Z0-9_]+):?\?")


def _placeholder(name: str) -> str:
    """A value of the shape compose demands of the variable; none is a real setting."""
    if re.search(r"MEM(ORY|_|$)", name):
        return "1g"
    if any(part in name for part in ("CPU", "PORT", "REPLICAS")):
        return "1"
    return "/placeholder"


def _projects() -> list[str]:
    """The stacks compose can start: every service of their files can be run.

    A file the unit check also reads alone, but that only adds keys to services of
    another file, is judged through its layered stack.
    """
    found = []
    for stack, files in _stacks().items():
        merged: dict[str, set[str]] = {}
        for file in files:
            for name, service in _services(file).items():
                merged.setdefault(name, set()).update(service or {})
        if all({"image", "build", "extends"} & keys for keys in merged.values()):
            found.append(stack)
    return found


def test_every_file_left_out_is_judged_over_the_files_it_layers_on() -> None:
    left_out = set(_stacks()) - set(_projects())
    assert "base" not in left_out
    for stack in left_out:
        assert stack.replace("alone:", "layered:") in _projects(), stack


def _rendered(files: tuple[str, ...], home: Path) -> dict[str, dict[str, object]]:
    env = {
        name: _placeholder(name)
        for file in files
        for name in _REQUIRED.findall((DOCKER / file).read_text(encoding="utf-8"))
    }
    env |= {"HOME": str(home), "PATH": os.environ["PATH"]}
    command = ["docker", "compose", "--env-file", os.devnull, "--profile", "*"]
    for file in files:
        command += ["-f", str(DOCKER / file)]
    result = subprocess.run(
        [*command, "config", "--format", "json"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    services = json.loads(result.stdout)["services"]
    return {
        name: {**service, "environment": service.get("environment") or {}}
        for name, service in services.items()
    }


@pytest.mark.skipif(
    shutil.which("docker") is None, reason="docker CLI is not installed"
)
@pytest.mark.parametrize("stack", _projects())
def test_each_rendered_kernel_holds_one_statement(stack: str, tmp_path: Path) -> None:
    files = _stacks()[stack]
    rendered = _rendered(files, tmp_path)
    found = {
        name: _declaration(service["environment"])
        for name, service in rendered.items()
        if _is_kernel(service)
    }
    assert found, f"{stack}: no kernel was rendered, so nothing was judged"
    wrong = {n: d for n, d in found.items() if d not in ("store", "absent")}
    assert not wrong, f"{stack}: {wrong}"
    started = _started(files)
    if "store" in started.values():
        held = {name: found.get(name) for name in started}
        assert set(held.values()) == {"store"}, f"{stack}: {held}"
