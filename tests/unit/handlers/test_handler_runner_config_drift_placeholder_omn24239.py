# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-24239: the drift render exports a placeholder for the signing key so compose can render without the real secret."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from omnibase_infra.handlers.handler_runner_image_roll import (
    HandlerRunnerImageRoll,
)
from omnibase_infra.models.model_runner_image_roll_request import (
    ModelRunnerImageRollRequest,
)
from omnibase_infra.models.model_runner_lab_host_table_policy import (
    ModelRunnerLabHostTablePolicy,
)

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
FLEET = ROOT / "config/runner_fleet.yaml"


def _request(**fields: object) -> ModelRunnerImageRollRequest:
    return ModelRunnerImageRollRequest(
        host="h051",
        prefix="hp051-ci-runner",
        repo_root=ROOT,
        fleet_config=FLEET,
        token_path=Path("/nonexistent"),
        **fields,
    )


@pytest.mark.asyncio
async def test_drift_script_exports_signing_key_placeholder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The drift render script exports LOCAL_LLM_SHARED_SECRET=onex-drift-probe before docker compose."""
    handler = HandlerRunnerImageRoll()
    scripts: list[str] = []

    async def remote(
        _host: str, script: str, *, stdin: bytes | None = None, timeout: int = 30
    ) -> tuple[int, str]:
        scripts.append(script)
        assert stdin is None
        return 0, (
            json.dumps({"volumes": [], "tmpfs": [], "environment": {}})
            + "\n"
            + json.dumps({"mounts": [], "tmpfs": {}, "environment": {}})
        )

    monkeypatch.setattr(handler, "_remote", remote)
    drift = await handler._config_drift(
        _request(), "hp051-ci-runner-1", "container-id", ("RUNNER_TOKEN",)
    )
    assert drift == ()
    (script,) = scripts
    assert "LOCAL_LLM_SHARED_SECRET=onex-drift-probe" in script
    # The placeholder appears before the docker compose config command.
    placeholder_pos = script.index("LOCAL_LLM_SHARED_SECRET=onex-drift-probe")
    compose_pos = script.index("docker compose")
    assert placeholder_pos < compose_pos


def test_drift_probe_exports_returns_placeholder_when_signing_key_named() -> None:
    """drift_probe_exports returns the placeholder export for compose text that names the signing key."""
    policy = ModelRunnerLabHostTablePolicy()
    compose_with_key = "services:\n  runner:\n    environment:\n      LOCAL_LLM_SHARED_SECRET: ${LOCAL_LLM_SHARED_SECRET:?}\n"
    result = policy.drift_probe_exports(compose_with_key)
    assert result == "LOCAL_LLM_SHARED_SECRET=onex-drift-probe "


def test_drift_probe_exports_returns_empty_when_signing_key_not_named() -> None:
    """drift_probe_exports returns empty string for compose text that does not name the signing key."""
    policy = ModelRunnerLabHostTablePolicy()
    compose_without_key = (
        "services:\n  runner:\n    environment:\n      RUNNER_TOKEN: ${RUNNER_TOKEN}\n"
    )
    result = policy.drift_probe_exports(compose_without_key)
    assert result == ""


@pytest.mark.asyncio
async def test_drift_script_never_reads_signing_key_from_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The drift script uses a placeholder, never a store read of the signing key."""
    handler = HandlerRunnerImageRoll()
    scripts: list[str] = []

    async def remote(
        _host: str, script: str, *, stdin: bytes | None = None, timeout: int = 30
    ) -> tuple[int, str]:
        scripts.append(script)
        assert stdin is None
        return 0, (
            json.dumps({"volumes": [], "tmpfs": [], "environment": {}})
            + "\n"
            + json.dumps({"mounts": [], "tmpfs": {}, "environment": {}})
        )

    monkeypatch.setattr(handler, "_remote", remote)
    await handler._config_drift(
        _request(), "hp051-ci-runner-1", "container-id", ("RUNNER_TOKEN",)
    )
    (script,) = scripts
    policy = ModelRunnerLabHostTablePolicy()
    # The store read fragment for the signing key must not appear.
    store_read = policy.store_read_fragment((policy.signing_key_setting,))
    assert store_read not in script
