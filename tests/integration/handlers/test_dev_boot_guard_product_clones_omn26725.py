# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The boot guard's wait names an empty product clone and passes a pinned one (OMN-26725).

``HandlerDevBootGuard.wait`` is real, reading containers through the same host
command seam as a deploy. Only Docker is substituted: ``docker exec`` is answered by
real git over a directory standing for /app, so no daemon or declared lane is touched.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from omnibase_infra.handlers import handler_dev_boot_guard as guard_mod
from tests.unit.handlers.test_handler_dev_boot_guard_companion_lane import (
    OLD_REVISION,
    _family,
    _guard,
    _Host,
)
from tests.unit.handlers.test_handler_dev_boot_guard_product_clones_omn26725 import (
    DECLARED_ROOTS,
    PIN_FILE,
    _clone,
)

pytestmark = pytest.mark.integration


class _HostWithClones(_Host):
    root: Path
    pins: dict[str, str]

    def execution(self) -> ModuleType:
        module = super().execution()
        module.__dict__.update(
            load_dev_boot_guard=lambda _effect: SimpleNamespace(
                product_clone_roots=lambda _execution: DECLARED_ROOTS
            )
        )
        return module

    def run(
        self,
        argv: list[str],
        timeout: int,
        env: dict[str, str] | None = None,
        **_kw: Any,
    ) -> subprocess.CompletedProcess[str]:
        if argv[1] != "exec":
            return super().run(argv, timeout, env)
        inner = argv[3:]
        if inner[0] == "cat":
            assert inner[1] == PIN_FILE
            body = {
                "version": 1,
                "pins": [
                    {"repo_root": f"/app/{n}", "pinned_sha": s}
                    for n, s in self.pins.items()
                ],
            }
            return subprocess.CompletedProcess(argv, 0, json.dumps(body), "")
        target = self.root / inner[2].removeprefix("/app/")
        found = subprocess.run(
            ["git", "-C", str(target), *inner[3:]],
            check=False,
            capture_output=True,
            text=True,
            env={"GIT_CEILING_DIRECTORIES": str(self.root), "PATH": "/usr/bin:/bin"},
        )
        return subprocess.CompletedProcess(
            argv,
            found.returncode,
            found.stdout.replace(str(self.root), "/app"),
            found.stderr,
        )


def _host(root: Path, repos: list[str], pins: dict[str, str]) -> _HostWithClones:
    host = _HostWithClones(containers=_family(OLD_REVISION))
    host.root = root
    host.pins = pins
    host.containers[0]["Mounts"] = [
        {"Type": "bind", "Destination": f"/app/{n}", "RW": False} for n in repos
    ]
    return host


def test_wait_names_an_empty_product_clone(tmp_path: Path) -> None:
    sha = _clone(tmp_path / "omnimarket")
    (tmp_path / "omnidash").mkdir()
    host = _host(
        tmp_path, ["omnimarket", "omnidash"], {"omnimarket": sha, "omnidash": "a" * 40}
    )
    guard = _guard(host, tmp_path / "state")

    with pytest.raises(
        guard_mod.DevProductCloneUnreadableError, match="/app/omnidash"
    ) as raised:
        guard.wait()

    assert "omnimarket" not in str(raised.value)


def test_wait_passes_a_pinned_readable_clone(tmp_path: Path) -> None:
    sha = _clone(tmp_path / "omnimarket")
    host = _host(tmp_path, ["omnimarket"], {"omnimarket": sha})
    _guard(host, tmp_path / "state").wait()


def test_wait_does_not_judge_read_only_mounts_that_are_not_declared_clones(
    tmp_path: Path,
) -> None:
    """OMN-26122: /app/contracts and the log volumes hold no clone and are not judged."""
    sha = _clone(tmp_path / "omnimarket")
    others = ["contracts", "skills", "effects-logs"]
    for name in others:
        (tmp_path / name).mkdir()
    host = _host(tmp_path, ["omnimarket", *others], {"omnimarket": sha})
    _guard(host, tmp_path / "state").wait()
