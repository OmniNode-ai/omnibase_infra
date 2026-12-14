# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-20266: the pool env prefix reads exactly what each merge-queue compose names."""

from __future__ import annotations

from pathlib import Path

import pytest

from omnibase_infra.models.model_runner_lab_host_table_policy import (
    ModelRunnerLabHostTablePolicy,
)

DOCKER = Path(__file__).resolve().parents[2] / "docker"


@pytest.mark.integration
@pytest.mark.parametrize(
    "compose", sorted(DOCKER.glob("docker-compose.runners-hp05*-ci-mq-runner.yml"))
)
def test_omn20266_real_merge_queue_compose_prefix_reads_group_and_key(
    compose: Path,
) -> None:
    table = ModelRunnerLabHostTablePolicy()
    prefix = table.pool_env_prefix(compose.read_text())
    assert table.mq_group_setting in prefix
    assert table.signing_key_setting in prefix
