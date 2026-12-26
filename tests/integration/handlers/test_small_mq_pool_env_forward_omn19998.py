# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19998: the forwarded group and org URL survive a real shell for a pool that reads nothing from the store."""

from __future__ import annotations

import subprocess

import pytest

from omnibase_infra.models.model_runner_lab_host_table_policy import (
    ModelRunnerLabHostTablePolicy,
)

pytestmark = pytest.mark.integration

COMPOSE = """\
services:
  example-runner-1:
    environment:
      GITHUB_ORG_URL: ${GITHUB_ORG_URL:?set it}
      RUNNER_GROUP: ${MQ_RUNNER_GROUP:?set it}
"""


def test_forwarded_names_export_through_a_real_shell() -> None:
    group = "private group's name"
    prefix = ModelRunnerLabHostTablePolicy().pool_env_prefix(
        COMPOSE,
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
