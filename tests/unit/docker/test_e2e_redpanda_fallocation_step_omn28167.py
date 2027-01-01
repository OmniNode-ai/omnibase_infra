# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28167: the end-to-end test stack declares a small preallocation step.

The disk reading itself needs a daemon and is in
``tests/integration/docker/test_e2e_redpanda_allocated_size_omn28167.py``; this
holds the declaration on a runner that has none.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

COMPOSE_FILE = Path(__file__).parents[3] / "docker" / "docker-compose.e2e.yml"
FLAG = "--set redpanda.segment_fallocation_step="


def test_e2e_broker_declares_a_small_segment_fallocation_step() -> None:
    compose = yaml.safe_load(COMPOSE_FILE.read_text(encoding="utf-8"))
    command = compose["services"]["redpanda"]["command"]

    steps = [int(arg.removeprefix(FLAG)) for arg in command if arg.startswith(FLAG)]

    assert steps == [1024 * 1024]
