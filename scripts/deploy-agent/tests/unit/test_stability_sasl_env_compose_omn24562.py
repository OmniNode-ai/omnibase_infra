# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A stability job's compose environment carries the broker SASL passwords from the store (OMN-24562).

Job 4dddb312 of 2026-11-30T08:00Z failed ``REQUIRED_COMPOSE_ENV_MISSING`` for two
``STABILITY_TEST_KAFKA_SASL_PASSWORD_*`` names that omnibase_infra#6420 added to the stability
overlay. That change rendered them only inside ``refresh_stability_lane.sh``; the deploy agent's
stability job reads ``_compose_env`` and never ran the renderer. ``_compose_env`` now takes the
names its environment lacks from the same declared renderer. Every value here is synthetic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from deploy_agent import executor as executor_mod
from deploy_agent.executor import EnumRuntimeLane, active_deploy_lane

pytestmark = pytest.mark.unit

AGENT_ACTIONS = "STABILITY_TEST_KAFKA_SASL_PASSWORD_AGENT_ACTIONS_CONSUMER"
SKILL_LIFECYCLE = "STABILITY_TEST_KAFKA_SASL_PASSWORD_SKILL_LIFECYCLE_CONSUMER"
HELD = "STABILITY_TEST_KAFKA_SASL_PASSWORD_OMNINODE_RUNTIME"
STORED = {AGENT_ACTIONS: "synthetic-aa", SKILL_LIFECYCLE: "synthetic-sl"}


@pytest.fixture
def sasl() -> Any:
    return executor_mod.load_dev_boot_guard(executor_mod._SASL_ENV_MODULE)


class _Store:
    """The secret store: holds ``held`` and records every name asked for."""

    def __init__(self, held: dict[str, str]) -> None:
        self.held = held
        self.asked: list[str] = []

    async def get_secret(self, name: str) -> str | None:
        self.asked.append(name)
        return self.held.get(name)

    async def set_secret(self, name: str, value: str) -> bool:
        self.held[name] = value
        return True


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sasl: Any) -> _Store:
    overlay = tmp_path / "overlay.yml"
    overlay.write_text(
        "services:\n  x:\n    environment:\n"
        + "".join(
            f"      {n}: ${{{n}:?{n} must be set}}\n"
            for n in (AGENT_ACTIONS, SKILL_LIFECYCLE, HELD)
        ),
        encoding="utf-8",
    )
    (tmp_path / "operator.env").write_text("SYNTHETIC=1\n", encoding="utf-8")
    store = _Store(dict(STORED))
    monkeypatch.setattr(executor_mod, "_STABILITY_OVERLAY", str(overlay))
    monkeypatch.setattr(sasl, "build_store", lambda operator_env: store)
    return store


def _env(tmp_path: Path, **held: str) -> dict[str, str]:
    return {executor_mod.ENV_OPERATOR_ENV_STORE: str(tmp_path / "operator.env"), **held}


def test_a_stability_job_takes_the_missing_names_from_the_store(
    world: _Store, sasl: Any, tmp_path: Path
) -> None:
    with active_deploy_lane(EnumRuntimeLane.STABILITY_TEST):
        rendered = sasl.render_missing(executor_mod, _env(tmp_path, **{HELD: "set"}))
    assert rendered == STORED
    assert HELD not in world.asked


def test_nothing_is_read_when_the_environment_holds_every_name(
    world: _Store, sasl: Any, tmp_path: Path
) -> None:
    held = {AGENT_ACTIONS: "a", SKILL_LIFECYCLE: "b", HELD: "c"}
    with active_deploy_lane(EnumRuntimeLane.STABILITY_TEST):
        assert sasl.render_missing(executor_mod, _env(tmp_path, **held)) == {}
    assert world.asked == []


def test_a_dev_job_and_an_agent_with_no_operator_store_render_nothing(
    world: _Store, sasl: Any, tmp_path: Path
) -> None:
    with active_deploy_lane(EnumRuntimeLane.DEV):
        assert sasl.render_missing(executor_mod, _env(tmp_path)) == {}
    with active_deploy_lane(EnumRuntimeLane.STABILITY_TEST):
        assert sasl.render_missing(executor_mod, {}) == {}
    assert world.asked == []


def test_a_store_that_cannot_be_built_stops_the_job_with_names_only(
    monkeypatch: pytest.MonkeyPatch, world: _Store, sasl: Any, tmp_path: Path
) -> None:
    def refuse(operator_env: dict[str, str]) -> Any:
        raise RuntimeError("operator env lacks: STABILITY_TEST_SASL_STORE_HOST")

    monkeypatch.setattr(sasl, "build_store", refuse)
    with active_deploy_lane(EnumRuntimeLane.STABILITY_TEST):
        with pytest.raises(
            RuntimeError, match="STABILITY_SASL_RENDER_FAILED"
        ) as raised:
            sasl.render_missing(executor_mod, _env(tmp_path))
    assert "synthetic" not in str(raised.value)


def test_compose_env_of_a_stability_job_carries_the_rendered_names(
    world: _Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(
        executor_mod.ENV_OPERATOR_ENV_STORE, str(tmp_path / "operator.env")
    )
    for name in (AGENT_ACTIONS, SKILL_LIFECYCLE, HELD):
        monkeypatch.delenv(name, raising=False)
    with active_deploy_lane(EnumRuntimeLane.STABILITY_TEST):
        env = executor_mod._compose_env()
    assert env[AGENT_ACTIONS] == "synthetic-aa"
    with active_deploy_lane(EnumRuntimeLane.DEV):
        assert AGENT_ACTIONS not in executor_mod._compose_env()
