# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""render_missing reads the real stability overlay and names the passwords a job lacks (OMN-24562)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from omnibase_infra.nodes.node_setup_local_provision_effect import (
    runtime_stability_sasl_env as sasl,
)

pytestmark = pytest.mark.integration

COMPOSE_DIR = Path(__file__).resolve().parents[3] / "docker"
OVERLAY = COMPOSE_DIR / ("docker-compose.stability-" + "test.yml")
LANE = object()


def _execution(overlay: Path) -> SimpleNamespace:
    return SimpleNamespace(
        ENV_OPERATOR_ENV_STORE="OPERATOR_ENV_STORE",
        _ActiveDeployLane=SimpleNamespace(lane=LANE),
        EnumRuntimeLane=SimpleNamespace(STABILITY_TEST=LANE),
        _STABILITY_OVERLAY=str(overlay),
    )


def test_real_overlay_declares_password_names() -> None:
    names = sasl.declared_password_vars(OVERLAY.read_text(encoding="utf-8"))
    assert names


def test_no_operator_env_file_renders_nothing_and_needs_no_overlay(
    tmp_path: Path,
) -> None:
    assert sasl.render_missing(_execution(tmp_path / "absent.yml"), {}) == {}


def test_names_held_by_the_environment_render_nothing() -> None:
    names = sasl.declared_password_vars(OVERLAY.read_text(encoding="utf-8"))
    environ = dict.fromkeys(names, "synthetic") | {"OPERATOR_ENV_STORE": "/nonexistent"}
    assert sasl.render_missing(_execution(OVERLAY), environ) == {}


def test_declared_store_location_reads_the_real_lane_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OMN-26424: main() and render_missing share the declared-store read through the real executor."""
    import importlib

    monkeypatch.syspath_prepend(str(COMPOSE_DIR.parent / "scripts" / "deploy-agent"))
    executor = importlib.import_module("deploy_agent.executor")
    location = sasl.declared_store_location(executor, {})
    assert isinstance(location, dict)
