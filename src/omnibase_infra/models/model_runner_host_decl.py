# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Optional per-host declarations a runner host row carries (OMN-19998)."""

from __future__ import annotations

from pydantic import BaseModel, Field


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


__all__ = ["ModelRunnerHostDecl"]
