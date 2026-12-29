# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The retired lane list reaches the installed host report (AC51, OMN-24239).

The report units set no ``ONEX_WORKSPACE_CONFIG_ROOT`` and no
``OMNINODE_CENSUS_MANIFEST``, so the report has to find the private lane manifest
from what the host does declare: the config root written into the census owner's
installed lane-census unit. These tests drive the real script with that layout
and nothing else naming the manifest.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from tests.unit.scripts.test_omninode_system_slack_report import (
    FIXED_SCRIPT,
    HEALTHY_BODY,
    PROBED_LANE_PORT_KEYS,
    _make_stub_bin,
    _policy_port,
    _run,
)

pytestmark = pytest.mark.integration

MANIFEST_REL = Path("config/lab/lane-census/lane-manifest.yaml")
DROPIN_REL = Path(".config/systemd/user/onex-disk-gc.service.d/20-lane-census.conf")


def _report(tmp_path: Path, config_root: Path, extra_env: dict[str, str]) -> str:
    """Run the report with one lane declared retired under ``config_root``."""
    lane = sorted(PROBED_LANE_PORT_KEYS)[-1]
    manifest = config_root / MANIFEST_REL
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            {"lanes": {lane: {"compose_project": "fx-old-copy", "retired": True}}}
        )
    )
    http = {
        _policy_port(key): (200, HEALTHY_BODY)
        for name, key in PROBED_LANE_PORT_KEYS.items()
        if name != lane
    }
    containers = [
        {
            "name": f"{project}-svc",
            "status": "Exited (137) 2 hours ago",
            "labels": {"com.docker.compose.project": project},
        }
        for project in ("fx-old-copy", "fx-live-stack")
    ]
    bin_dir = _make_stub_bin(
        tmp_path, http=http, docker_state={"containers": containers}
    )
    report = _run(
        FIXED_SCRIPT,
        tmp_path,
        bin_dir,
        extra_env={
            # No such user, so the census owner's home is this HOME.
            "OMNINODE_CENSUS_OWNER": "no-such-census-owner",
            "HOME": str(tmp_path / "home"),
            "OMNINODE_CENSUS_MANIFEST": "",
            "ONEX_WORKSPACE_CONFIG_ROOT": "",
            "OMNINODE_CENSUS_PYTHON": sys.executable,
            **extra_env,
        },
    )
    assert f"runtime-{lane}-" not in report, report
    assert "fx-old-copy-svc" not in report, report
    # Positive control: what is not declared retired still alerts.
    assert "exited_nonzero=fx-live-stack-svc " in report, report
    return report


def _declare_root(tmp_path: Path, root: Path) -> None:
    dropin = tmp_path / "home" / DROPIN_REL
    dropin.parent.mkdir(parents=True)
    dropin.write_text(f"[Service]\nEnvironment=ONEX_WORKSPACE_CONFIG_ROOT={root}\n")


def test_retired_copy_is_read_from_the_root_the_census_unit_declares(
    tmp_path: Path,
) -> None:
    declared = tmp_path / "declared-config-root"
    _declare_root(tmp_path, declared)

    _report(tmp_path, declared, {})


def test_retired_copy_is_read_from_a_named_config_root_first(tmp_path: Path) -> None:
    _declare_root(tmp_path, tmp_path / "unused-declared-root")
    named = tmp_path / "named-config-root"

    _report(tmp_path, named, {"ONEX_WORKSPACE_CONFIG_ROOT": str(named)})
