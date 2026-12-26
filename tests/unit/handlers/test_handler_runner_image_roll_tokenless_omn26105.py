# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-26105: a token-free rolling roll of a pool whose runners hold cached credentials.

When ``token_path`` is ``None`` the handler probes each target runner's credential volume
for a cached entry before rolling.  If every target is cached the roll proceeds without a
token file; otherwise it refuses with a ``--token-file`` hint.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from omnibase_infra.handlers import handler_runner_image_roll as module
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
SERVICE = f"{_ROW.compose_service_prefix}-1"
IMAGE_ID = "sha256:newimage"


def _request(tmp_path: Path) -> ModelRunnerImageRollRequest:
    """Build a request with no token file (``token_path`` omitted / ``None``)."""
    return ModelRunnerImageRollRequest.model_validate(
        {
            "host": HOST,
            "prefix": PREFIX,
            "repo_root": ROOT,
            "fleet_config": FLEET,
            "only": RUNNER,
        }
    )


class _Host:
    """Fake host that answers ``_remote`` calls by script substring.

    ``probe_answer`` controls the cached-credentials probe response:
    ``"cached"`` (exit 0) means the credential volume holds the entry;
    ``""`` (exit 0) or a nonzero exit means not cached.
    """

    def __init__(
        self,
        state: str = "running",
        registry: tuple[str, bool | None] = ("online", False),
        probe_answer: str = "cached",
        probe_rc: int = 0,
    ) -> None:
        self.state = state
        self.registry = registry
        self.probe_answer = probe_answer
        self.probe_rc = probe_rc
        self.recreated = False
        self.recreate_scripts: list[str] = []
        self.probe_scripts: list[str] = []
        self.probe_timeouts: list[int] = []

    async def _registry(
        self, org: str, name: str, request: ModelRunnerImageRollRequest
    ) -> tuple[str, bool | None]:
        return self.registry if not self.recreated else ("online", False)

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
        if "onex-cached-credentials-probe" in script:
            self.probe_scripts.append(script)
            self.probe_timeouts.append(timeout)
            return self.probe_rc, self.probe_answer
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
            self.recreate_scripts.append(script)
            self.recreated = True
            return 0, ""
        if "docker inspect --type container --format" in script:
            if self.recreated:
                return 0, f"newid {IMAGE_ID} running {PREFIX} {SERVICE}"
            return 0, f"oldid sha256:oldimage {self.state} {PREFIX} {SERVICE}"
        if "docker logs" in script:
            return 0, "Listening for Jobs"
        return 0, ""


def _roll(
    host: _Host, request: ModelRunnerImageRollRequest, monkeypatch: pytest.MonkeyPatch
) -> ModelRunnerImageRollResult:
    handler = HandlerRunnerImageRoll()
    for name in ("_registry", "_command", "_remote"):
        monkeypatch.setattr(handler, name, getattr(host, name))
    return asyncio.run(handler.handle(request))


# ---------------------------------------------------------------------------
# Test 1 — all targets cached → roll proceeds, no token guard in recreate
# ---------------------------------------------------------------------------


def test_tokenless_roll_all_cached_proceeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no token file and every target cached, the roll recreates the runner.

    The recreate script must NOT contain ``test -n "$handle"`` (no token guard),
    ``result.success`` is True and ``result.recreated`` equals ``(RUNNER,)``.
    """
    host = _Host(state="running", registry=("online", False), probe_answer="cached")
    result = _roll(host, _request(tmp_path), monkeypatch)

    # The probe ran and reported cached.
    assert len(host.probe_scripts) >= 1
    assert "onex-cached-credentials-probe" in host.probe_scripts[0]
    # OMN-28167: a running runner answers from inside; a new container took more than 180 s on a stalled disk.
    probe = host.probe_scripts[0]
    assert f'if [ "$state" = running ]; then docker exec {RUNNER} test -d' in probe
    assert probe.index("docker exec") < probe.index("else docker run --rm")
    assert min(host.probe_timeouts) > 64

    # The roll recreated the runner.
    assert result.success is True
    assert result.recreated == (RUNNER,)
    assert len(host.recreate_scripts) == 1

    # The recreate script must NOT contain the token guard.
    script = host.recreate_scripts[0]
    assert 'test -n "$handle"' not in script
    assert "--force-recreate" in script


# ---------------------------------------------------------------------------
# Test 2 — a target is NOT cached → success False, error mentions --token-file
# ---------------------------------------------------------------------------


def test_tokenless_roll_not_cached_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the probe reports not cached, the roll refuses with a ``--token-file`` hint.

    No ``--force-recreate`` script is executed.
    """
    host = _Host(
        state="running",
        registry=("online", False),
        probe_answer="",
        probe_rc=1,
    )
    result = _roll(host, _request(tmp_path), monkeypatch)

    assert result.success is False
    assert result.recreated == ()
    assert result.error_message is not None
    assert "--token-file" in result.error_message
    assert host.recreate_scripts == []


# ---------------------------------------------------------------------------
# Test 3 — probe returns unexpected output (not "cached") → treated as not cached
# ---------------------------------------------------------------------------


def test_tokenless_roll_probe_unexpected_output_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A probe that exits 0 but prints something other than ``cached`` is not cached.

    The roll must refuse, matching the behaviour for a nonzero exit.
    """
    host = _Host(
        state="running",
        registry=("online", False),
        probe_answer="missing",
        probe_rc=0,
    )
    result = _roll(host, _request(tmp_path), monkeypatch)

    assert result.success is False
    assert result.recreated == ()
    assert result.error_message is not None
    assert "--token-file" in result.error_message
    assert host.recreate_scripts == []


# ---------------------------------------------------------------------------
# Test 4 — dry_run with no token: probe still runs, nothing recreated, success
# ---------------------------------------------------------------------------


def test_tokenless_roll_dry_run_probes_but_does_not_recreate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In dry-run mode with no token the probe still executes, nothing is recreated,
    and ``success`` is True when the credential is cached.
    """
    host = _Host(state="running", registry=("online", False), probe_answer="cached")
    request = _request(tmp_path).model_copy(update={"dry_run": True})
    result = _roll(host, request, monkeypatch)

    # The probe ran.
    assert len(host.probe_scripts) >= 1
    assert "onex-cached-credentials-probe" in host.probe_scripts[0]

    # Nothing was recreated.
    assert host.recreate_scripts == []

    # Dry run succeeds when cached.
    assert result.success is True
