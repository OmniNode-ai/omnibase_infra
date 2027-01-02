# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26105: the paged GitHub reads work with a ``gh`` that has no ``--slurp`` (2.45.0 on the runner host).

A stub ``gh`` on ``PATH`` rejects the flag as 2.45.0 does and otherwise prints one JSON document per page with no
separator, which the handlers read through their real subprocess seam.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from omnibase_infra.handlers.handler_deploy_runners import HandlerDeployRunners
from omnibase_infra.handlers.handler_runner_image_roll import (
    HandlerRunnerImageRoll,
    RunnerRollError,
)
from omnibase_infra.handlers.handler_runner_pool_retire import (
    HandlerRunnerPoolRetire,
    RunnerRetireError,
)
from omnibase_infra.models.model_runner_image_roll_request import (
    ModelRunnerImageRollRequest,
)

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
NAME = "hp053-ci-runner-101"


def _runner(number: int) -> dict[str, object]:
    return {
        "id": number,
        "name": f"hp053-ci-runner-{number}",
        "status": "online",
        "busy": True,
    }


def _page(total: int, *numbers: int) -> str:
    return json.dumps({"total_count": total, "runners": [_runner(n) for n in numbers]})


def _stub_gh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stdout: str) -> None:
    (tmp_path / "stdout.txt").write_text(stdout)
    stub = tmp_path / "gh"
    stub.write_text(
        "#!/bin/sh\n"
        'for arg in "$@"; do\n'
        '  [ "$arg" = --slurp ] && { echo "unknown flag: --slurp" >&2; exit 1; }\n'
        "done\n"
        f"cat '{tmp_path}/stdout.txt'\n"
    )
    stub.chmod(0o700)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")


async def _roll_read() -> object:
    request = ModelRunnerImageRollRequest(
        host="h053",
        prefix="hp053-ci-runner",
        repo_root=ROOT,
        fleet_config=ROOT / "config/runner_fleet.yaml",
    )
    return await HandlerRunnerImageRoll()._registry("OmniNode-ai", NAME, request)


async def _retire_read() -> object:
    return await HandlerRunnerPoolRetire()._registry("OmniNode-ai", NAME)


@pytest.mark.asyncio
async def test_roll_finds_a_runner_on_the_second_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_gh(tmp_path, monkeypatch, _page(2, 1) + _page(2, 101))
    assert await _roll_read() == ("online", True)


@pytest.mark.asyncio
async def test_retire_finds_a_runner_on_the_second_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_gh(tmp_path, monkeypatch, _page(2, 1) + "\n" + _page(2, 101))
    assert await _retire_read() == (101, "online", True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stdout",
    [
        "",
        _page(2, 1) + _page(2, 101)[:-9],
        _page(2, 1),
        _page(1, 1) + "not json",
    ],
    ids=["empty", "cut-off-page", "missing-page", "trailing-text"],
)
async def test_a_short_or_unreadable_read_refuses(
    stdout: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_gh(tmp_path, monkeypatch, stdout)
    with pytest.raises(RunnerRollError, match="Could not decode"):
        await _roll_read()
    with pytest.raises(RunnerRetireError, match="Could not decode"):
        await _retire_read()


@pytest.mark.asyncio
async def test_runner_groups_are_read_across_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pages = [
        {"total_count": 2, "runner_groups": [{"name": name}]} for name in ("a", "b")
    ]
    _stub_gh(tmp_path, monkeypatch, "".join(json.dumps(page) for page in pages))
    assert await HandlerDeployRunners()._read_runner_groups("OmniNode-ai", 10) == pages


def _audit_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "audit_runner_routing_old_gh", ROOT / "scripts/audit-runner-routing.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_audit_reads_every_repository_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pages = [
        [{"name": name, "private": True, "archived": False}] for name in ("one", "two")
    ]
    _stub_gh(tmp_path, monkeypatch, "".join(json.dumps(page) for page in pages))
    assert _audit_module()._live_repository_visibility() == [
        ("one", True),
        ("two", True),
    ]
