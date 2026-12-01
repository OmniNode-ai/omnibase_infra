# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-19998: the image roll reads a host row's compose file and service prefix from the fleet file.

The secondary verify host row declares ``compose_service_prefix: verify-runner`` while its runner registers (and
its container is named) ``<runner_name_prefix>-1``. The roll required service names equal to the runner names, so
``--rolling --only=<runner>-1`` refused with "Compose services disagree with the declared pool".
The row is the single source of truth, so the roll now reads the same two fields ``deploy-runners.sh`` reads.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
import yaml

from omnibase_infra.handlers.handler_runner_image_roll import HandlerRunnerImageRoll
from omnibase_infra.models.model_runner_image_roll_request import (
    ModelRunnerImageRollRequest,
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


@pytest.fixture
def token_file(tmp_path: Path) -> Path:
    path = tmp_path / "token"
    path.touch(mode=0o600)
    path.write_text("dry-run-placeholder\n")
    return path


def _request(
    token_file: Path, *, repo_root: Path = ROOT, fleet: Path = FLEET, **extra: object
) -> ModelRunnerImageRollRequest:
    return ModelRunnerImageRollRequest.model_validate(
        {
            "host": HOST,
            "prefix": PREFIX,
            "repo_root": repo_root,
            "fleet_config": fleet,
            "token_path": token_file,
            "only": RUNNER,
            "dry_run": True,
            **extra,
        }
    )


def test_rolling_dry_run_plans_the_declared_service_runner(token_file: Path) -> None:
    result = asyncio.run(HandlerRunnerImageRoll().handle(_request(token_file)))
    assert result.error_message is None
    assert result.success
    assert result.planned == (RUNNER,)


def test_branch_compose_service_is_the_declared_prefix_not_the_runner_name() -> None:
    compose = yaml.safe_load(
        (ROOT / f"docker/docker-compose.runners-{PREFIX}.yml").read_text()
    )
    assert set(compose["services"]) == {SERVICE}
    assert compose["services"][SERVICE]["container_name"] == RUNNER


def test_compose_naming_the_runner_under_a_foreign_service_still_refuses(
    token_file: Path, tmp_path: Path
) -> None:
    """Known bad: a compose whose service is neither the declared name nor the derived one is refused."""
    repo = tmp_path / "repo"
    (repo / "docker").mkdir(parents=True)
    source = (ROOT / f"docker/docker-compose.runners-{PREFIX}.yml").read_text()
    (repo / "docker" / f"docker-compose.runners-{PREFIX}.yml").write_text(
        source.replace(f"  {SERVICE}:", "  stray-runner-1:")
    )
    result = asyncio.run(
        HandlerRunnerImageRoll().handle(_request(token_file, repo_root=repo))
    )
    assert not result.success
    assert "Compose services disagree" in (result.error_message or "")
