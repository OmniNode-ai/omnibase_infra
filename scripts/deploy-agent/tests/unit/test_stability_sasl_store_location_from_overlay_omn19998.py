# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A stability job addresses the SASL store from the overlay home, not the host env (OMN-19998).

Stability deploy jobs failed at compose_gen with ``STABILITY_SASL_RENDER_FAILED`` on
2026-11-30T20:00:22Z, 23:48:54Z, 2026-12-01T00:17:40Z and 01:13:44Z: the operator env file of
the deploy host lacked ``STABILITY_TEST_SASL_STORE_HOST``, ``_PROJECT_ID`` and ``_ENVIRONMENT``,
although the overlay home's ``runtime_lane_env`` overlay declares the stability lane's store
location (OMN-26789). Two defects hid the declaration: the fragment allowlist refused the four
names, and ``render_missing`` read only the operator env file. The store location lives in the
overlay; the operator env keeps only the write identity. Every value here is synthetic.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest
from deploy_agent import executor as executor_mod
from deploy_agent.executor import EnumRuntimeLane, active_deploy_lane

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env

pytestmark = pytest.mark.unit

NAME = "STABILITY_TEST_KAFKA_SASL_PASSWORD_AGENT_ACTIONS_CONSUMER"
STORE_ENV = {
    "STABILITY_TEST_SASL_STORE_HOST": "http://store.invalid:8880",
    "STABILITY_TEST_SASL_STORE_PROJECT_ID": "00000000-0000-4000-8000-000000000000",
    "STABILITY_TEST_SASL_STORE_ENVIRONMENT": "dev",
    "STABILITY_TEST_SASL_STORE_PATH": "/shared/env",
}
LANE = EnumRuntimeLane.STABILITY_TEST.value
OVERLAY_YAML = (
    f"schema_version: runtime_lane_env.v1\nlanes:\n  {LANE}:\n"
    "    description: where the stability lane reads the broker SASL passwords\n    env:\n"
    + "".join(f"      {k}: {v}\n" for k, v in STORE_ENV.items())
)
# The deploy host's operator env as recorded: the write identity and no store location.
OPERATOR_ENV = (
    "INFISICAL_CLIENT_ID=synthetic-id\nINFISICAL_CLIENT_SECRET=synthetic-secret\n"
)


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), *args],
        env=scrub_git_location_env(),
        check=True,
        capture_output=True,
    )


@pytest.fixture
def overlay_clone(tmp_path: Path) -> Path:
    repo = tmp_path / "overlay-home"
    lane_env = executor_mod.load_dev_boot_guard(executor_mod._LANE_ENV)
    path = repo / str(lane_env.declaration(executor_mod)["overlay_path"])
    path.parent.mkdir(parents=True)
    path.write_text(OVERLAY_YAML, encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "overlay")
    _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    return repo


class _Store:
    async def get_secret(self, name: str) -> str | None:
        return "synthetic-value"

    async def set_secret(self, name: str, value: str) -> bool:
        return True


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[dict[str, str]]:
    sasl: Any = executor_mod.load_dev_boot_guard(executor_mod._SASL_ENV_MODULE)
    overlay = tmp_path / "overlay.yml"
    overlay.write_text(
        f"services:\n  x:\n    environment:\n      {NAME}: ${{{NAME}:?{NAME} must be set}}\n",
        encoding="utf-8",
    )
    (tmp_path / "operator.env").write_text(OPERATOR_ENV, encoding="utf-8")
    monkeypatch.setattr(executor_mod, "_STABILITY_OVERLAY", str(overlay))
    given: list[dict[str, str]] = []

    def build(operator_env: dict[str, str]) -> _Store:
        given.append(dict(operator_env))
        return _Store()

    monkeypatch.setattr(sasl, "build_store", build)
    return given


def _environ(tmp_path: Path, clone: Path | None) -> dict[str, str]:
    environ = {executor_mod.ENV_OPERATOR_ENV_STORE: str(tmp_path / "operator.env")}
    if clone is not None:
        environ["DEPLOY_AGENT_OVERLAY_HOME_CLONE"] = str(clone)
    return environ


def _overlay_path() -> str:
    lane_env = executor_mod.load_dev_boot_guard(executor_mod._LANE_ENV)
    return str(lane_env.declaration(executor_mod)["overlay_path"])


def test_the_stability_lane_env_may_set_only_the_store_location(
    seen: list[dict[str, str]], overlay_clone: Path, tmp_path: Path
) -> None:
    sasl: Any = executor_mod.load_dev_boot_guard(executor_mod._SASL_ENV_MODULE)
    stray = OVERLAY_YAML + "      SYNTHETIC_STRAY: x\n"
    (overlay_clone / _overlay_path()).write_text(stray, encoding="utf-8")
    _git(overlay_clone, "commit", "-qam", "stray")
    _git(overlay_clone, "update-ref", "refs/remotes/origin/main", "HEAD")
    with active_deploy_lane(EnumRuntimeLane.STABILITY_TEST):
        with pytest.raises(
            RuntimeError, match="STABILITY_SASL_RENDER_FAILED"
        ) as raised:
            sasl.render_missing(executor_mod, _environ(tmp_path, overlay_clone))
    assert "SYNTHETIC_STRAY" in str(raised.value)
    assert seen == []


def test_a_stability_job_addresses_the_store_from_the_overlay_home(
    seen: list[dict[str, str]], overlay_clone: Path, tmp_path: Path
) -> None:
    sasl: Any = executor_mod.load_dev_boot_guard(executor_mod._SASL_ENV_MODULE)
    with active_deploy_lane(EnumRuntimeLane.STABILITY_TEST):
        rendered = sasl.render_missing(executor_mod, _environ(tmp_path, overlay_clone))
    assert rendered == {NAME: "synthetic-value"}
    (operator_env,) = seen
    assert {k: operator_env.get(k) for k in STORE_ENV} == STORE_ENV
    assert operator_env["INFISICAL_CLIENT_ID"] == "synthetic-id"


def test_with_no_overlay_home_the_operator_env_is_all_the_store_is_addressed_by(
    seen: list[dict[str, str]], tmp_path: Path
) -> None:
    sasl: Any = executor_mod.load_dev_boot_guard(executor_mod._SASL_ENV_MODULE)
    with active_deploy_lane(EnumRuntimeLane.STABILITY_TEST):
        sasl.render_missing(executor_mod, _environ(tmp_path, None))
    (operator_env,) = seen
    assert not set(STORE_ENV) & set(operator_env)
