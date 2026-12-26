# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26105: one drift pass carries an image lock bump to one runner, through the real pass and roll handler.

Only the process boundary (``_command``: SSH and ``gh``) is a fake host. The fleet file, the pool Compose file, the
image lock and the disk thresholds are the repository's own.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from omnibase_infra.handlers.handler_runner_image_roll import HandlerRunnerImageRoll
from omnibase_infra.nodes.node_deploy_runners import runtime_runner_config_drift as cron

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[2]
FLEET = ROOT / "config/runner_fleet.yaml"
PREFIX = "hp053-ci-runner"
RUNNER = f"{PREFIX}-1"
KB_PER_GB = 1024 * 1024


class _Fleet:
    """Every runner is on the lock's image except ``hp053-ci-runner-1``, and no host holds the built image yet."""

    def __init__(self, free_gb: int) -> None:
        self.free_kb = str(free_gb * KB_PER_GB)
        self.current = " ".join(HandlerRunnerImageRoll._image_lock(ROOT))
        self.built = False
        self.recreated = False
        self.builds = 0

    async def command(
        self, *argv: str, stdin: bytes | None = None, timeout: int = 30
    ) -> tuple[int, str]:
        if argv[0] == "gh":
            names = [f"{PREFIX}-{i}" for i in range(1, 33)]
            rows = [{"name": n, "status": "online", "busy": False} for n in names]
            return 0, json.dumps([{"runners": rows}])
        script = argv[-1]
        if "onex-cached-credentials-probe" in script:
            return 0, "cached"
        if "DockerRootDir" in script:
            return 0, self.free_kb
        if "mktemp -d" in script:
            return 0, "build.abcd1234"
        if "build_runner_image.sh --tag" in script:
            self.built, self.builds = True, self.builds + 1
            return 0, ""
        if "--force-recreate" in script:
            self.recreated = True
            return 0, ""
        if "docker image inspect" in script:
            if "sha256:old" in script:
                return 0, f"{self.current.split()[0]} {'0' * 32}"
            if "sha256:" in script:
                return 0, self.current
            return (0, f"sha256:new {self.current}") if self.built else (1, "")
        if "onex-roll-preflight" in script:
            return 0, "\n".join(f"{PREFIX}-{i}" for i in range(1, 33))
        if "onex-drift-probe" in script:
            rendered = {"volumes": [], "tmpfs": [], "environment": {}}
            running = {"mounts": [], "tmpfs": {}, "environment": {}}
            return 0, f"{json.dumps(rendered)}\n{json.dumps(running)}"
        if "docker inspect --type container --format" in script:
            name = script.rstrip("'").split()[-1]
            prefix = name.rsplit("-", 1)[0]
            if name != RUNNER:
                state = ("id-current", "sha256:current")
            elif self.recreated:
                state = ("id-new", "sha256:new")
            else:
                state = ("id-old", "sha256:old")
            return 0, f"{state[0]} {state[1]} running {prefix} {name}"
        return 0, ""


def _pass(monkeypatch: pytest.MonkeyPatch, fleet: _Fleet) -> tuple[int, list[str]]:
    handler = HandlerRunnerImageRoll()

    async def no_table(*_args: object) -> None:
        return None

    monkeypatch.setattr(handler, "_command", fleet.command)
    monkeypatch.setattr(handler, "_converge_lab_host_table", no_table)
    rows: list[str] = []
    code = cron.main(
        ["--repo-root", str(ROOT), "--fleet-config", str(FLEET)],
        handler=handler,
        append_row=rows.append,
    )
    return code, rows


def test_image_bump_pass_builds_once_and_recreates_the_one_stale_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fleet = _Fleet(free_gb=500)
    code, rows = _pass(monkeypatch, fleet)
    assert code == 0, rows
    assert fleet.builds == 1 and fleet.recreated
    (row,) = rows
    assert f"installed=h053:{RUNNER}" in row
    assert f"observed={RUNNER}=in-sync" in row


def test_image_bump_pass_on_a_full_host_builds_and_recreates_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fleet = _Fleet(free_gb=1)
    code, rows = _pass(monkeypatch, fleet)
    assert code == 1
    assert fleet.builds == 0 and not fleet.recreated
    (row,) = rows
    assert "installed=none" in row and "disk" in row
