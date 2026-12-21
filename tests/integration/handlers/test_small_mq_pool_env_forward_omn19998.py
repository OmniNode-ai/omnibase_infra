# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19998: the forwarded group and org URL survive a real shell and reach the small-pool compose files' names."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from omnibase_infra.models.model_runner_lab_host_table_policy import (
    ModelRunnerLabHostTablePolicy,
)

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[3]
COMPOSES = (
    REPO_ROOT / "docker" / "docker-compose.runners-omnidad-ci-mq-runner.yml",
    REPO_ROOT / "docker" / "docker-compose.runners-omni-minipc1-ci-mq-runner.yml",
)


@pytest.mark.parametrize("compose", COMPOSES, ids=lambda p: p.name)
def test_forwarded_names_export_through_a_real_shell(compose: Path) -> None:
    group = "private group's name"
    prefix = ModelRunnerLabHostTablePolicy().pool_env_prefix(
        compose.read_text(encoding="utf-8"),
        environ={"MQ_RUNNER_GROUP": group, "GITHUB_ORG_URL": ""},
    )
    assert "export MQ_RUNNER_GROUP=" in prefix
    assert "GITHUB_ORG_URL" not in prefix
    out = subprocess.run(
        ["bash", "-c", prefix + 'printf %s "$MQ_RUNNER_GROUP"'],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    ).stdout
    assert out == group
