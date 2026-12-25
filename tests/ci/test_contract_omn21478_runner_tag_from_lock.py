# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-21478: ``contracts/OMN-21478.yaml`` reads the runner image tag from the lock file.

The deploy check for the runner image tag must not hard-code a version string.
Instead it reads the tag from ``docker/runners/runner-image.lock.json`` so that
the contract stays in sync with the actual lock. This test verifies the check
value references the lock file, does not embed a hard-coded tag, and correctly
passes or fails depending on whether the rendered compose image tag matches the
lock.
"""

from __future__ import annotations

import json
import os
import re
import stat
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[2]
_CONTRACT = "contracts/OMN-21478.yaml"
_DOD_ITEM_ID = "dod-omn21478-deploy-runner-image-tag"
_LOCK = "docker/runners/runner-image.lock.json"


def _working_tree_contract() -> dict[str, Any]:
    """Return the contract from the working tree."""
    text = (_ROOT / _CONTRACT).read_text(encoding="utf-8")
    document = yaml.safe_load(text)
    assert isinstance(document, dict)
    return document


def _check_value() -> str:
    """Extract the single check_value from the deploy runner image tag DoD item."""
    contract = _working_tree_contract()
    dod_evidence = contract.get("dod_evidence", [])
    matching = [item for item in dod_evidence if item.get("id") == _DOD_ITEM_ID]
    assert len(matching) == 1, (
        f"Expected exactly one dod_evidence item with id {_DOD_ITEM_ID!r}, "
        f"found {len(matching)}"
    )
    checks = matching[0].get("checks", [])
    assert len(checks) == 1, (
        f"Expected exactly one check in {_DOD_ITEM_ID!r}, found {len(checks)}"
    )
    check_value = checks[0].get("check_value")
    assert isinstance(check_value, str), (
        f"check_value must be a string, got {type(check_value).__name__}"
    )
    return check_value


def _lock_image_version_and_digest() -> tuple[str, str]:
    """Read image_version and identity_digest from the runner lock file."""
    lock_path = _ROOT / _LOCK
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    return lock["image_version"], lock["identity_digest"]


def _run_check(check_value: str, fake_docker_output: str, tmp_path: Path) -> int:
    """Run *check_value* via shell with a fake ``docker`` on PATH.

    The fake docker script prints *fake_docker_output* when invoked.
    Returns the process exit code.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    docker_script = bin_dir / "docker"
    docker_script.write_text(
        f"#!/bin/sh\necho '{fake_docker_output}'\n",
        encoding="utf-8",
    )
    docker_script.chmod(
        docker_script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
    )

    env = os.environ.copy()
    env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")

    result = subprocess.run(
        ["sh", "-c", check_value],
        cwd=_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode


def test_check_reads_tag_from_lock() -> None:
    """The check_value references the lock file and does not embed a hard-coded tag."""
    check_value = _check_value()
    assert "runner-image.lock.json" in check_value, (
        "check_value must reference runner-image.lock.json"
    )
    assert re.search(r"v\d+-[0-9a-f]{32}", check_value) is None, (
        "check_value must not contain a hard-coded image tag like v16-<32hex>"
    )


def test_check_passes_when_compose_renders_the_lock_tag(tmp_path: Path) -> None:
    """The check exits 0 when the rendered image tag matches the lock file."""
    image_version, identity_digest = _lock_image_version_and_digest()
    good_tag = (
        f"omninode-runner-hp051-omnibase-ci-runner:v{image_version}-{identity_digest}"
    )
    check_value = _check_value()
    rc = _run_check(check_value, good_tag, tmp_path)
    assert rc == 0, f"Expected exit code 0 when docker reports the lock tag, got {rc}"


def test_check_fails_when_compose_renders_a_stale_tag(tmp_path: Path) -> None:
    """The check exits non-zero when the rendered image tag is stale."""
    stale_tag = (
        "omninode-runner-hp051-omnibase-ci-runner:v16-121ce060c4d77a83e61e26c7f7d7fee0"
    )
    check_value = _check_value()
    rc = _run_check(check_value, stale_tag, tmp_path)
    assert rc != 0, (
        f"Expected non-zero exit code when docker reports a stale tag, got {rc}"
    )


def test_check_supplies_every_variable_the_compose_file_requires() -> None:
    """The compose file's required variables are all set by the check's own env.

    ``docker compose config`` refuses to render while any ``${VAR:?...}`` is unset, so
    a check that omits one exits 1 whatever the tag is.
    """
    compose = (
        _ROOT / "docker/docker-compose.runners-hp051-omnibase-ci-runner-ephemeral.yml"
    ).read_text(encoding="utf-8")
    # Every ``${NAME:?...}``, whatever NAME holds: a letters-only pattern skipped
    # RUNNER_MEM_LIMIT_HP051_OMNIBASE_CI_RUNNER, so the check exited 1 unnoticed.
    required = set(re.findall(r"\$\{([^}:]+):\?", compose))
    assert required, "compose file declares no required variables"
    missing = {name for name in required if f"{name}=" not in _check_value()}
    assert not missing, missing
