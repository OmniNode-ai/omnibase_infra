# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Local installer request for a secondary runner pool image roll."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ModelRunnerImageRollRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    operation: Literal["runner.image.roll"] = "runner.image.roll"
    host: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9.-]*$")
    prefix: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    repo_root: Path
    fleet_config: Path
    # OMN-26105: no token file means the roll recreates only runners whose credential volume holds a cached
    # registration; a runner without one is refused and the refusal names --token-file. OMN-24239: so is a runner
    # the organization registry no longer lists, because GitHub has removed that cached registration.
    token_path: Path | None = None
    only: str = ""
    # OMN-27592: a container name. The run changes nothing and only proves that runner: a write to its temporary
    # folder and one successful job. deploy-runners.sh --rolling counts a primary runner on this answer.
    prove: str = Field(default="", pattern=r"^[A-Za-z0-9_.-]*$")
    # How long the proof waits for the job; 0 takes the image build limit of the roll.
    job_wait_seconds: int = Field(default=0, ge=0, le=3600)
    # OMN-26105: read every running runner of the pool against the synced Compose and report; recreate nothing, take no token.
    drift_report: bool = False
    limit: int = Field(default=0, ge=0)
    # OMN-28182: how long the roll waits, at one runner, for a moment between two jobs. 0 takes only a runner that is idle now.
    drain_wait_seconds: int = Field(default=0, ge=0, le=3600)
    dry_run: bool = False
    skip_build: bool = False
    # OMN-26098: replaces the overlay projection path the lab host table is copied from (see ModelRunnerLabHostTablePolicy).
    lab_host_table_projection: str = ""
    # OMN-24139: a lab lane's GitHub shim refuses the raw org registry read, so the orchestrator supplies the registry
    # as a file (the output of `gh api --paginate --slurp /orgs/<org>/actions/runners?per_page=100`). Empty keeps the
    # direct `gh` read. A snapshot older than the age limit is refused, never used.
    registry_snapshot: str = ""
    registry_snapshot_max_age_seconds: int = Field(default=3600, ge=1)
