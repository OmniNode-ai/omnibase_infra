# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-24239: a token-free roll refuses a runner whose GitHub registration is gone.

GitHub removes a runner that stays offline. Its credential volume still holds the cached entry, so the
cache probe alone reads it as restorable, and the roll would recreate a runner that can never come online.
The registry answers below go through the handler's own ``_registry`` over a snapshot file, in the
``gh api --paginate --slurp`` shape, so a change to that shape fails here.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from omnibase_infra.handlers.handler_runner_image_roll import HandlerRunnerImageRoll
from omnibase_infra.models.model_runner_image_roll_request import (
    ModelRunnerImageRollRequest,
)
from omnibase_infra.models.model_runner_image_roll_result import (
    ModelRunnerImageRollResult,
)
from omnibase_infra.observability.runner_health.model_runner_fleet_config import (
    load_runner_fleet_config,
)

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
FLEET = ROOT / "config/runner_fleet.yaml"
_ROW = next(
    row
    for row in load_runner_fleet_config(FLEET).hosts
    if row.compose_service_prefix is not None
)
HOST = _ROW.host
PREFIX = _ROW.runner_name_prefix
RUNNER = f"{PREFIX}-1"
OTHER = f"{PREFIX}-2"
SERVICE = f"{_ROW.compose_service_prefix}-1"
IMAGE_ID = "sha256:newimage"


def _request(
    tmp_path: Path, listed: tuple[str, ...], **extra: object
) -> ModelRunnerImageRollRequest:
    snapshot = tmp_path / "registry.json"
    snapshot.write_text(
        json.dumps(
            [
                {
                    "total_count": len(listed),
                    "runners": [
                        {"name": name, "status": "offline", "busy": False}
                        for name in listed
                    ],
                }
            ]
        )
    )
    return ModelRunnerImageRollRequest.model_validate(
        {
            "host": HOST,
            "prefix": PREFIX,
            "repo_root": ROOT,
            "fleet_config": FLEET,
            "only": RUNNER,
            "registry_snapshot": str(snapshot),
            **extra,
        }
    )


class _Host:
    """A host whose runner is stopped and whose credential volume holds a cached entry."""

    def __init__(self) -> None:
        self.recreated = False
        self.scripts: list[str] = []

    async def _command(
        self, *argv: str, stdin: bytes | None = None, timeout: int = 30
    ) -> tuple[int, str]:
        return 0, ""

    async def _remote(
        self,
        host: str,
        script: str,
        *,
        stdin: bytes | None = None,
        timeout: int = 30,
    ) -> tuple[int, str]:
        self.scripts.append(script)
        if "onex-cached-credentials-probe" in script:
            return 0, "cached"
        if "tar -x" in script:
            return 0, ""
        if "mktemp -d build." in script:
            return 0, "build.AbCd1234"
        if "image inspect" in script:
            version, identity = HandlerRunnerImageRoll._image_lock(ROOT)
            return 0, f"{IMAGE_ID} {version} {identity}"
        if "config --format json | jq -r" in script:
            return 0, RUNNER
        if "--force-recreate" in script:
            self.recreated = True
            return 0, ""
        if "docker inspect --type container --format" in script:
            if self.recreated:
                return 0, f"newid {IMAGE_ID} running {PREFIX} {SERVICE}"
            return 0, f"oldid sha256:oldimage exited {PREFIX} {SERVICE}"
        if "docker logs" in script:
            return 0, "Listening for Jobs"
        return 0, ""


def _roll(
    host: _Host, request: ModelRunnerImageRollRequest, monkeypatch: pytest.MonkeyPatch
) -> ModelRunnerImageRollResult:
    handler = HandlerRunnerImageRoll()
    for name in ("_command", "_remote"):
        monkeypatch.setattr(handler, name, getattr(host, name))
    return asyncio.run(handler.handle(request))


@pytest.mark.parametrize("dry_run", [False, True])
def test_tokenless_roll_refuses_a_removed_registration(
    dry_run: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _Host()
    result = _roll(host, _request(tmp_path, (OTHER,), dry_run=dry_run), monkeypatch)

    assert result.success is False
    assert result.recreated == ()
    assert result.planned == ()
    assert result.error_message is not None
    assert RUNNER in result.error_message
    assert "--token-file" in result.error_message
    # Nothing on the host was changed: no sync, no lock, no recreate.
    assert not [s for s in host.scripts if "--force-recreate" in s]
    assert not [s for s in host.scripts if "tar -x" in s or s.startswith("mkdir")]


def test_tokenless_roll_recreates_a_listed_offline_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Control: offline but still registered, the cached credential is enough."""
    host = _Host()
    result = _roll(host, _request(tmp_path, (RUNNER,)), monkeypatch)

    assert result.success is True, result.error_message
    assert result.recreated == (RUNNER,)


def test_token_roll_recreates_a_removed_registration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Control: with a token file the entrypoint registers anew, so the roll proceeds."""
    token = tmp_path / "token"
    token.write_text("not-a-real-token\n")
    token.chmod(0o600)
    host = _Host()
    result = _roll(host, _request(tmp_path, (OTHER,), token_path=token), monkeypatch)

    assert result.success is True, result.error_message
    assert result.recreated == (RUNNER,)
