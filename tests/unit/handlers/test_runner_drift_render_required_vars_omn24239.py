# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-24239: every required variable in a pool's Compose file is covered by the drift render script.

Seam between the pool Compose files under ``docker/`` and ``HandlerRunnerImageRoll._config_drift``: a Compose file that
declares a variable required (``${NAME:?...}``) renders only when the script exports it (a placeholder or a settings
store read). The pools checked are the cron pass's secondary CI pools whose Compose file takes its settings from the
store, plus ``hp051-ci-runner`` (the pool of the drift item OMN-24239 cites; its class is ``action-multiarch``, so the
cron pass does not list it). A pool whose Compose file still reads a host ``docker/.env`` (the pool being
retired) supplies those names from that file, not from the script, and is not judged here.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from omnibase_infra.handlers.handler_runner_image_roll import HandlerRunnerImageRoll
from omnibase_infra.models.model_runner_image_roll_request import (
    ModelRunnerImageRollRequest,
)
from omnibase_infra.models.model_runner_lab_host_table_policy import (
    ModelRunnerLabHostTablePolicy,
)
from omnibase_infra.nodes.node_deploy_runners.runtime_runner_config_drift import (
    secondary_ci_pools,
)

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
FLEET = ROOT / "config/runner_fleet.yaml"
STORE_MARK = "settings store /shared/env"


def _store_pool(host: str, prefix: str) -> bool:
    request = ModelRunnerImageRollRequest(
        host=host, prefix=prefix, repo_root=ROOT, fleet_config=FLEET
    )
    compose = ROOT / "docker" / HandlerRunnerImageRoll._layout(request)[0]
    return STORE_MARK in compose.read_text()


_POOLS = [pool for pool in secondary_ci_pools(FLEET) if _store_pool(*pool)]
if ("h051", "hp051-ci-runner") not in _POOLS:
    _POOLS.append(("h051", "hp051-ci-runner"))


def missing_required_vars(script: str, compose_text: str) -> list[str]:
    """Return required var names from compose that are neither assigned nor read in script."""
    required = set(re.findall(r"\$\{([A-Z0-9_]+):\?", compose_text))
    assigned = set(re.findall(r"(?:^|\s)([A-Z0-9_]+)=", script))
    after_unset = script.split("--only-unset")[-1] if "--only-unset" in script else ""
    store_read = set(re.findall(r"[A-Z0-9_]{3,}", after_unset))
    return sorted(required - assigned - store_read)


@pytest.mark.parametrize(
    ("host", "prefix"), _POOLS, ids=[f"{h}:{p}" for h, p in _POOLS]
)
@pytest.mark.asyncio
async def test_drift_render_covers_required_vars(
    monkeypatch: pytest.MonkeyPatch, host: str, prefix: str
) -> None:
    request = ModelRunnerImageRollRequest(
        host=host,
        prefix=prefix,
        repo_root=ROOT,
        fleet_config=FLEET,
        token_path=Path("/nonexistent"),
    )
    handler = HandlerRunnerImageRoll()
    scripts: list[str] = []

    async def remote(
        _host: str, script: str, *, stdin: bytes | None = None, timeout: int = 30
    ) -> tuple[int, str]:
        scripts.append(script)
        return 0, (
            json.dumps({"volumes": [], "tmpfs": [], "environment": {}})
            + "\n"
            + json.dumps({"mounts": [], "tmpfs": {}, "environment": {}})
        )

    monkeypatch.setattr(handler, "_remote", remote)
    _, _, token_vars = handler._pool_plan(request)
    await handler._config_drift(request, f"{prefix}-1", "container-id", token_vars)
    (script,) = scripts
    compose_file = handler._layout(request)[0]
    compose_text = (ROOT / "docker" / compose_file).read_text()
    assert missing_required_vars(script, compose_text) == []


@pytest.mark.asyncio
async def test_control_missing_var_when_placeholder_removed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hp051 = next((h, p) for h, p in _POOLS if "hp051" in p)
    host, prefix = hp051
    request = ModelRunnerImageRollRequest(
        host=host,
        prefix=prefix,
        repo_root=ROOT,
        fleet_config=FLEET,
        token_path=Path("/nonexistent"),
    )
    handler = HandlerRunnerImageRoll()
    scripts: list[str] = []

    async def remote(
        _host: str, script: str, *, stdin: bytes | None = None, timeout: int = 30
    ) -> tuple[int, str]:
        scripts.append(script)
        return 0, (
            json.dumps({"volumes": [], "tmpfs": [], "environment": {}})
            + "\n"
            + json.dumps({"mounts": [], "tmpfs": {}, "environment": {}})
        )

    monkeypatch.setattr(handler, "_remote", remote)
    monkeypatch.setattr(
        ModelRunnerLabHostTablePolicy, "drift_probe_exports", lambda self, text: ""
    )
    _, _, token_vars = handler._pool_plan(request)
    await handler._config_drift(request, f"{prefix}-1", "container-id", token_vars)
    (script,) = scripts
    compose_file = handler._layout(request)[0]
    compose_text = (ROOT / "docker" / compose_file).read_text()
    assert "LOCAL_LLM_SHARED_SECRET" in missing_required_vars(script, compose_text)
