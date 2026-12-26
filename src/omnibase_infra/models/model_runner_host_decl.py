# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Optional per-host declarations a runner host row carries (OMN-19998)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from omnibase_infra.models.model_runner_host_git_mirror import (
    ModelRunnerHostGitMirror,
)
from omnibase_infra.models.model_runner_host_volume import ModelRunnerHostVolume


class ModelRunnerHostDecl(BaseModel):
    """Fields of a runner host row that name where its runners are declared.

    ``compose_file`` and ``compose_service_prefix`` let ``deploy-runners.sh``
    find a row's compose declarations when they are not the names it derives
    from ``runner_name_prefix`` (``docker-compose.runners-<prefix>.yml`` and
    services ``<prefix>-<N>``). The runner registers under
    ``runner_name_prefix`` either way. The two host-root fields are the
    directories the deploy preparation effect creates runner-owned: the action
    archive cache root, and the root of each runner's job workspace, TMPDIR and
    caches (OMN-26093), one ``<N>/`` directory per runner of the row's own pool.
    """

    compose_file: str | None = Field(default=None, pattern=r"^[\w.-]+\.yml$")
    compose_service_prefix: str | None = Field(
        default=None, pattern=r"^[a-z0-9][\w.-]*$"
    )
    action_archive_host_root: str | None = Field(default=None, pattern=r"^/")
    job_dir_host_root: str | None = Field(default=None, pattern=r"^/")
    # OMN-28173: the host's volumes and what each may hold. A row that declares none is installed unchecked, with a warning.
    volumes: tuple[ModelRunnerHostVolume, ...] = ()
    # OMN-28212: the mirror the host's runners seed their workspaces from.
    git_mirror: ModelRunnerHostGitMirror | None = None
    #: OMN-24239: the host's short name, the prefix of its settings store keys. Read on that host alone when it
    #: declares no ONEX_LEDGER_HOST_NAME.
    short_name: str | None = Field(default=None, pattern=r"^[a-z0-9-]+$")
    # OMN-26093: read the general pool's count of jobs at once from the settings store at deploy time; expected_count is
    # then only the number of runner services declared.
    jobs_at_once_from_store: bool = False


__all__ = ["ModelRunnerHostDecl"]
