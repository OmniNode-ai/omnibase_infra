# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Typed request for runner TMPDIR preparation."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ModelDeployRunnersRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    operation: Literal["runner.tmp.prepare"] = "runner.tmp.prepare"
    host: str
    host_dir: str
    compose_file: str
    prefix: str
    count: int = Field(ge=0)
    dry_run: bool = False
    secondary: bool = True
    # OMN-24299: where the fleet declaration and the canonical clones are; both
    # set => the host's action-archive cache is filled and synced after the dirs.
    fleet_config: str | None = None
    clone_root: str | None = None
    # OMN-26098: replaces the overlay projection path the lab host table is copied from (absolute, or relative to the
    # runner host user's home). deploy-runners.sh fills it from RUNNER_LAB_HOST_TABLE_PROJECTION; unset keeps the
    # declared default of ModelRunnerLabHostTablePolicy.
    lab_host_table_projection: str = ""
    # OMN-19998: the merge-queue group and org URL the installer's own environment holds, passed on so the compose
    # preflight renders when the settings store cannot be read (ModelRunnerLabHostTablePolicy.forwarded_setting_names).
    forwarded_environment: dict[str, str] = Field(default_factory=dict)
    # OMN-28190: read the runner group of every service in compose_file and refuse one that admits public
    # repositories, does not exist or cannot be read, before any preparation. org is the fleet's GitHub org.
    group_check: bool = False
    org: str = ""
    # OMN-24239: on the primary host the preparation also cleans docker/.env (no lab host table copy is involved).
    env_file_converge: bool = False

    @model_validator(mode="after")
    def _secondary_prepares_at_least_one(self) -> Self:
        # OMN-28190: the primary host's general pool is retired (count 0) and only asks for the group check.
        if self.secondary and self.count < 1:
            raise ValueError("a secondary preparation needs count >= 1")
        return self
