# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The candidate-image preflight parses every contract route (OMN-26883)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from deploy_agent import executor as executor_mod

guard_mod = executor_mod.load_dev_boot_guard()

pytestmark = [pytest.mark.unit, pytest.mark.dev_boot_guard]

VALID = """\
handler:
  module: omnibase_infra.handlers.handler_x
  name: HandlerX
http_routes:
  - operation: receive
    methods: [POST]
    path: /v1/thing
    auth: anonymous
"""

OLD_DIALECT = """\
handler:
  module: omnibase_infra.handlers.handler_x
  name: HandlerX
http_route:
  method: POST
  path: /v1/thing
  authorization: bearer
"""


PACKAGE = "candidate_pkg_omn26883"

MOUNT = """\
http_mount:
  factory: candidate_pkg_omn26883.app:create_app
  path_prefix: /v1/thing
"""


def _run(
    *contracts: Path, site: Path | None = None
) -> subprocess.CompletedProcess[str]:
    env = {**os.environ}
    env.pop("BIFROST_CONTRACT_PATH", None)
    env.pop("ONEX_ACTIVE_RUNTIME_PACKAGES", None)
    if site is not None:
        env["ONEX_ACTIVE_RUNTIME_PACKAGES"] = f"omnibase_infra,{PACKAGE}"
        env["PYTHONPATH"] = os.pathsep.join(
            x for x in (str(site), env.get("PYTHONPATH", "")) if x
        )
    return subprocess.run(
        [
            sys.executable,
            "-c",
            guard_mod.candidate_preflight_script(executor_mod),
            *map(str, contracts),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def _node(root: Path, name: str, text: str) -> Path:
    path = root / name / "contract.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(text)
    return path


def test_old_dialect_route_is_refused_naming_the_contract(tmp_path: Path) -> None:
    bad = _node(tmp_path, "node_bad", OLD_DIALECT)
    _node(tmp_path, "node_good", VALID)
    done = _run(tmp_path)
    assert done.returncode != 0
    lines = [x for x in done.stderr.splitlines() if x.startswith("HTTP_ROUTE_CONTRACT")]
    assert len(lines) == 1
    assert str(bad) in lines[0]
    assert "node_good" not in done.stderr


def test_valid_routes_pass_unchanged(tmp_path: Path) -> None:
    _node(tmp_path, "node_good", VALID)
    done = _run(tmp_path)
    assert done.returncode == 0, done.stderr


def _package_node(site: Path, name: str, text: str) -> Path:
    (site / PACKAGE).mkdir(exist_ok=True)
    (site / PACKAGE / "__init__.py").touch()
    return _node(site / PACKAGE / "nodes", name, text)


def test_bad_route_in_an_active_package_is_refused(tmp_path: Path) -> None:
    bad = _package_node(tmp_path, "node_bad", OLD_DIALECT)
    _package_node(tmp_path, "node_good", VALID)
    done = _run(site=tmp_path)
    assert done.returncode != 0
    lines = [x for x in done.stderr.splitlines() if x.startswith("HTTP_ROUTE_CONTRACT")]
    assert len(lines) == 1
    assert str(bad) in lines[0]


def test_valid_routes_in_an_active_package_pass(tmp_path: Path) -> None:
    _package_node(tmp_path, "node_good", VALID)
    done = _run(site=tmp_path)
    assert done.returncode == 0, done.stderr


def test_route_served_by_another_contracts_mount_is_not_parsed(
    tmp_path: Path,
) -> None:
    """The ingress leaves a mounted path out before it reads the route."""
    _package_node(tmp_path, "node_mount", MOUNT)
    _package_node(tmp_path, "node_mounted", OLD_DIALECT)
    done = _run(site=tmp_path)
    assert done.returncode == 0, done.stderr


def test_route_outside_every_mount_is_still_refused(tmp_path: Path) -> None:
    _package_node(tmp_path, "node_mount", MOUNT)
    bad = _package_node(
        tmp_path, "node_bad", OLD_DIALECT.replace("/v1/thing", "/v1/thingother")
    )
    done = _run(site=tmp_path)
    assert done.returncode != 0
    assert str(bad) in done.stderr


def test_settings_prefixed_mount_defers_only_its_own_routes(tmp_path: Path) -> None:
    unprefixed = MOUNT.replace(
        "path_prefix: /v1/thing", "path_prefix_dependency: prefix"
    )
    _package_node(tmp_path, "node_own", unprefixed + OLD_DIALECT)
    bad = _package_node(tmp_path, "node_bad", OLD_DIALECT)
    done = _run(site=tmp_path)
    lines = [x for x in done.stderr.splitlines() if x.startswith("HTTP_ROUTE_CONTRACT")]
    assert len(lines) == 1, done.stderr
    assert str(bad) in lines[0]


def test_in_repo_contracts_all_pass() -> None:
    done = _run()
    assert done.returncode == 0, done.stderr
