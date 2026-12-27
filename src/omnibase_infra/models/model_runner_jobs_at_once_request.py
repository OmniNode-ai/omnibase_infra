# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Request for the number of runners a deploy stands up on a declared host (OMN-26093)."""

from functools import cache
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

_CONTRACT = (
    Path(__file__).resolve().parents[1]
    / "nodes"
    / "node_deploy_runners"
    / "contract.yaml"
)


@cache
def _declared() -> dict[str, object]:
    document = yaml.safe_load(_CONTRACT.read_text(encoding="utf-8"))
    block: dict[str, object] = document["runner_jobs_at_once"]
    return block


def _store_timeout_seconds() -> int:
    return int(str(_declared()["store_timeout_seconds"]))


def _ssh_timeout_seconds() -> int:
    return int(str(_declared()["ssh_timeout_seconds"]))


class ModelRunnerJobsAtOnceRequest(BaseModel):
    """Which fleet host, and which of its further pools when the deploy names one."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fleet_config: Path
    host: str = Field(min_length=1)
    pool: str = ""
    store_timeout_seconds: int = Field(default_factory=_store_timeout_seconds, gt=0)
    ssh_timeout_seconds: int = Field(default_factory=_ssh_timeout_seconds, gt=0)
