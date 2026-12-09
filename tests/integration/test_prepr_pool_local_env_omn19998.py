# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The laptop env file is written from the repo's real templates on disk (OMN-19998)."""

from __future__ import annotations

from pathlib import Path

import pytest

from omnibase_infra.models.docker.model_local_env_file import ModelLocalEnvFile
from omnibase_infra.models.prepr_pool.model_prepr_pool_placement import (
    ModelPreprPoolPlacement,
)

pytestmark = pytest.mark.integration
REPO = Path(__file__).resolve().parents[2]


def test_the_real_templates_produce_a_private_env_file_and_overlay(
    tmp_path: Path,
) -> None:
    env_file = tmp_path / "w" / "local.env"
    overlay = tmp_path / "w" / "local.bifrost.yaml"
    done = ModelLocalEnvFile.write(REPO, env_file, overlay)
    assert len(done) == 2
    assert env_file.stat().st_mode & 0o777 == 0o600
    assert (
        overlay.read_bytes()
        == (REPO / "docker/lane-overlays/local.bifrost.example.yaml").read_bytes()
    )
    again = ModelLocalEnvFile.write(REPO, env_file, overlay)
    assert "Keeping existing model overlay" in again[0]


def test_a_taken_block_moves_to_the_first_free_offset() -> None:
    ports = (19092, 9085)
    free = ModelPreprPoolPlacement.free_block(
        ports, frozenset({19092}), (0, 1000, 2000)
    )
    assert free == 1000
