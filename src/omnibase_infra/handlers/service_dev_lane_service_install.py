# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Dev-lane service installs: a compose service named by a pinned compose file (OMN-19998).

THE GAP
-------
omnibase_infra#6393 adds a new dev service (the settings store's own Valkey). A file
record only copies files into an EXISTING running container, and the pre-PR slot
starts a fixed service list, so no declared pre-merge path could start a service that
does not exist yet.

WHAT THIS IS
------------
A service record sits beside the file records in the same store (same expiry bound of
seven days, same hash pinning, same audit lines). It names the repository, PR, branch
and head, the ticket and lane, the compose file's path in the repository and its
sha256 (the bytes are kept content addressed beside the record) and the one service
in that file. The deploy agent:

* starts it with ``docker compose up -d --no-deps <service>`` over the lane's own
  compose files, the pinned file standing in for the lane's file of the same name,
  whenever the service has no running container (so after every recreate);
* reads it back (one running container) and reports FAILED when it is not;
* on expiry removes it with ``docker compose rm -s -f <service>`` and drops the record
  only when the removal worked, so a failed removal is retried;
* on merge drops the record and leaves the service to the lane's own compose file.

Never a hand ``docker run``. Dev lane only, like every branch install.
"""

from __future__ import annotations

import logging
import posixpath
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from omnibase_infra.enums.enum_dev_lane_branch_install_file_state import (
    EnumDevLaneBranchInstallFileState,
)
from omnibase_infra.enums.enum_dev_lane_branch_install_release_reason import (
    EnumDevLaneBranchInstallReleaseReason,
)
from omnibase_infra.enums.enum_dev_lane_branch_install_state import (
    EnumDevLaneBranchInstallState,
)
from omnibase_infra.handlers.store_dev_lane_install import (
    DEV_LANE,
    MAX_LIFETIME,
    RESTART_TIMEOUT_SECONDS,
    DevLaneBranchInstallBlobs,
    DevLaneBranchInstallRefusedError,
    StoreDevLaneBranchInstall,
    _utc,
    sha256_of,
)
from omnibase_infra.models.model_dev_lane_branch_install_file_readback import (
    ModelDevLaneBranchInstallFileReadback,
)
from omnibase_infra.models.model_dev_lane_branch_install_readback import (
    ModelDevLaneBranchInstallReadback,
)
from omnibase_infra.models.model_dev_lane_branch_install_release import (
    ModelDevLaneBranchInstallRelease,
)
from omnibase_infra.models.model_dev_lane_service_install import (
    ModelDevLaneServiceInstall,
)

logger = logging.getLogger(__name__)

#: The key a service install's rows are kept under: install id, service, compose path.
ServiceKey = tuple[str, str, str]


class ProtocolServiceContainers(Protocol):
    """Reads the running containers of one compose service."""

    def containers(self, service: str) -> tuple[list[str], str]: ...


class ProtocolServiceCommands(Protocol):
    """Runs one argv and waits for a container to be healthy."""

    blobs: DevLaneBranchInstallBlobs
    last_error: str

    def cmd_ok(
        self, argv: Sequence[str], timeout: float = ...
    ) -> subprocess.CompletedProcess[str] | None: ...

    def await_running(self, container: str) -> bool: ...


def register_service(
    store: StoreDevLaneBranchInstall,
    *,
    lane: str,
    install_id: str | None,
    repo: str,
    pr: int | None,
    branch: str,
    head: str,
    ticket: str,
    registered_by: str,
    service: str,
    compose_path: str,
    compose_source: Path,
    expires_at: datetime,
    replace: bool = False,
    expected_sha256: str | None = None,
    now: datetime | None = None,
) -> ModelDevLaneServiceInstall:
    """Declare one compose service by the branch's compose file, keeping its bytes.

    ``compose_path`` is the file's path in the repository at ``head``;
    ``compose_source`` is the local copy of exactly that file. The deploy agent runs
    ``docker compose up`` of ``service`` from the kept copy, never from a path that
    can change under it.
    """
    if lane != DEV_LANE:
        raise DevLaneBranchInstallRefusedError(
            f"lane {lane!r} refused: branch installs are for the dev lane only"
        )
    install_id = install_id or f"{service}-{head[:12]}"
    when = (now or datetime.now(UTC)).astimezone(UTC)
    expires = expires_at.astimezone(UTC)
    if expires <= when:
        raise DevLaneBranchInstallRefusedError(
            f"expires_at {_utc(expires)} is not in the future"
        )
    if expires > when + MAX_LIFETIME:
        raise DevLaneBranchInstallRefusedError(
            f"expires_at {_utc(expires)} is more than {MAX_LIFETIME.days} days out"
        )
    if not compose_source.is_file():
        raise DevLaneBranchInstallRefusedError(f"source {compose_source} is not a file")
    digest = sha256_of(compose_source)
    if expected_sha256 is not None and expected_sha256 != digest:
        raise DevLaneBranchInstallRefusedError(
            f"{compose_path}: source hashes to {digest[:12]}, expected "
            f"{expected_sha256[:12]}"
        )
    try:
        install = ModelDevLaneServiceInstall(
            id=install_id,
            repo=repo,
            pr=pr,
            branch=branch,
            head=head,
            ticket=ticket,
            registered_by=registered_by,
            service=service,
            compose_path=compose_path,
            compose_sha256=digest,
            registered_at=when,
            expires_at=expires,
        )
    except ValueError as exc:
        raise DevLaneBranchInstallRefusedError(str(exc)) from exc
    with store.locked():
        records = store.load()
        if any(i.id == install_id for i in records.installs):
            raise DevLaneBranchInstallRefusedError(
                f"install {install_id!r} is already declared as a file install"
            )
        existing = next(
            (s for s in records.service_installs if s.id == install_id), None
        )
        if existing is not None and not replace:
            raise DevLaneBranchInstallRefusedError(
                f"install {install_id!r} is already declared; release it or pass replace"
            )
        store.blobs.save(compose_source)
        if existing is not None:
            store.append_released(
                existing,
                ModelDevLaneBranchInstallRelease(
                    install_key=install_id,
                    reason=EnumDevLaneBranchInstallReleaseReason.REPLACED,
                    detail=f"replaced by head {head[:12]}",
                    released_at=when,
                ),
            )
        kept = tuple(s for s in records.service_installs if s.id != install_id)
        store.save(records.model_copy(update={"service_installs": (*kept, install)}))
    return install


class ServiceDevLaneInstalls:
    """Reads, starts and removes the declared compose services of one dev project."""

    def __init__(
        self,
        compose_project: str,
        compose_files: Sequence[str],
        reader: ProtocolServiceContainers,
        writer: ProtocolServiceCommands,
    ) -> None:
        self.compose_project = compose_project
        self._compose_files = compose_files
        self._reader = reader
        self._writer = writer

    def readback(
        self, install: ModelDevLaneServiceInstall
    ) -> ModelDevLaneBranchInstallReadback:
        """Whether the declared service has its one running container."""
        ids, why = self._reader.containers(install.service)
        present = bool(ids)
        row = ModelDevLaneBranchInstallFileReadback(
            service=install.service,
            container=ids[0] if present else "",
            path=install.compose_path,
            expected_sha256=install.compose_sha256,
            observed_sha256=install.compose_sha256 if present else "",
            state=EnumDevLaneBranchInstallFileState.PRESENT
            if present
            else EnumDevLaneBranchInstallFileState.NO_CONTAINER,
            detail="" if present else why,
        )
        return ModelDevLaneBranchInstallReadback(
            install_key=install.id,
            repo=install.repo,
            pr=install.pr,
            head=install.head,
            ticket=install.ticket,
            expires_at=install.expires_at,
            state=EnumDevLaneBranchInstallState.PRESENT
            if present
            else EnumDevLaneBranchInstallState.MISSING,
            files=(row,),
        )

    def compose_argv(
        self, install: ModelDevLaneServiceInstall, verb: Sequence[str]
    ) -> tuple[list[str], str]:
        """``docker compose`` over the lane's files with the pinned file in place of its twin.

        The pinned file replaces the lane file of the same name, and that file's
        directory is the project directory, so relative paths resolve as they do for
        the lane. Nothing is guessed: a lane with no file of that name, or a stored
        copy that no longer hashes to the record, is a problem and no command is built.
        """
        blob = self._writer.blobs.path(install.compose_sha256)
        if not blob.is_file() or sha256_of(blob) != install.compose_sha256:
            return (
                [],
                f"stored copy {install.compose_sha256[:12]} is missing or corrupt",
            )
        name = posixpath.basename(install.compose_path)
        files: list[str] = []
        workdir = ""
        for lane_file in self._compose_files:
            if not workdir and posixpath.basename(lane_file) == name:
                files.append(str(blob))
                workdir = posixpath.dirname(lane_file)
            else:
                files.append(lane_file)
        if not workdir:
            return [], f"the lane's compose files hold none named {name}"
        argv = [
            "docker",
            "compose",
            "-p",
            self.compose_project,
            "--project-directory",
            workdir,
        ]
        for path in files:
            argv += ["-f", path]
        return [*argv, *verb], ""

    def _run(self, install: ModelDevLaneServiceInstall, verb: Sequence[str]) -> str:
        argv, problem = self.compose_argv(install, verb)
        if problem:
            return problem
        if self._writer.cmd_ok(argv, RESTART_TIMEOUT_SECONDS) is None:
            return self._writer.last_error or f"docker compose {verb[0]} failed"
        return ""

    def start(self, install: ModelDevLaneServiceInstall) -> str:
        """Start only the declared service from the pinned file; "" when it is running healthy."""
        problem = self._run(install, ("up", "-d", "--no-deps", install.service))
        if problem:
            return problem
        ids, why = self._reader.containers(install.service)
        if not ids:
            return why or "no container after compose up"
        if not self._writer.await_running(ids[0]):
            return "container not running and healthy after compose up"
        return ""

    def remove(self, install: ModelDevLaneServiceInstall) -> bool:
        """Remove an expired service's container; False keeps the record so the next pass retries."""
        ids, why = self._reader.containers(install.service)
        if not ids and why.startswith("0 running"):
            return True
        problem = self._run(install, ("rm", "-s", "-f", install.service))
        if problem:
            logger.error(
                "branch install service removal FAILED: id=%s service=%s error=%s "
                "friction_type=branch_install_service_remove_failed",
                install.id,
                install.service,
                problem,
            )
            return False
        return True

    def final(
        self,
        install: ModelDevLaneServiceInstall,
        was: Mapping[ServiceKey, EnumDevLaneBranchInstallFileState],
        failed: Mapping[ServiceKey, str],
    ) -> ModelDevLaneBranchInstallReadback:
        """The readback after an apply: REAPPLIED when it was started, FAILED when it is not whole."""
        after = self.readback(install)
        key = (install.id, install.service, install.compose_path)
        row = after.files[0]
        if row.state is EnumDevLaneBranchInstallFileState.PRESENT:
            if key in was:
                row = row.model_copy(
                    update={"state": EnumDevLaneBranchInstallFileState.REAPPLIED}
                )
                state = EnumDevLaneBranchInstallState.REAPPLIED
            else:
                state = EnumDevLaneBranchInstallState.PRESENT
        else:
            row = row.model_copy(
                update={
                    "state": EnumDevLaneBranchInstallFileState.FAILED,
                    "detail": failed.get(key) or row.detail or row.state.value,
                }
            )
            state = EnumDevLaneBranchInstallState.FAILED
        return after.model_copy(update={"files": (row,), "state": state})
