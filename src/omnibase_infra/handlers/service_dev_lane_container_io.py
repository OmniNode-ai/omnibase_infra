# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Container readers and writers of the dev-lane branch installs (OMN-19998).

Split from the handler so the compose service installs can use the concrete
classes without importing a handler module.
"""

from __future__ import annotations

import subprocess
import time
from collections.abc import Sequence

from omnibase_infra.enums.enum_dev_lane_branch_install_file_state import (
    EnumDevLaneBranchInstallFileState,
)
from omnibase_infra.enums.enum_dev_lane_branch_install_state import (
    EnumDevLaneBranchInstallState,
)
from omnibase_infra.handlers.store_dev_lane_install import (
    DOCKER_TIMEOUT_SECONDS,
    RESTART_POLL_SECONDS,
    RESTART_WAIT_SECONDS,
    DevLaneBranchInstallBlobs,
    Runner,
    Sleeper,
    sha256_of,
)
from omnibase_infra.handlers.util_dev_lane_branch_install_entry_points import (
    entry_point_rows,
    entry_point_rows_no_container,
)
from omnibase_infra.models.model_dev_lane_branch_install import (
    ModelDevLaneBranchInstall,
)
from omnibase_infra.models.model_dev_lane_branch_install_file import (
    SHA256_PATTERN,
    ModelDevLaneBranchInstallFile,
)
from omnibase_infra.models.model_dev_lane_branch_install_file_readback import (
    ModelDevLaneBranchInstallFileReadback,
)
from omnibase_infra.models.model_dev_lane_branch_install_readback import (
    ModelDevLaneBranchInstallReadback,
)
from omnibase_infra.utils import util_error_sanitization as sanitize

WHOLE_FILE_STATES = (
    EnumDevLaneBranchInstallFileState.PRESENT,
    EnumDevLaneBranchInstallFileState.REAPPLIED,
)


class DevLaneContainerReader:
    """Reads the files of one compose project's running containers; writes nothing."""

    def __init__(self, compose_project: str, run: Runner) -> None:
        self.compose_project = compose_project
        self._run = run

    def containers(self, service: str) -> tuple[list[str], str]:
        try:
            result = self._run(
                [
                    "docker",
                    "ps",
                    "-q",
                    "--no-trunc",
                    "--filter",
                    f"label=com.docker.compose.project={self.compose_project}",
                    "--filter",
                    f"label=com.docker.compose.service={service}",
                ],
                timeout=DOCKER_TIMEOUT_SECONDS,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return [], f"docker ps failed: {type(exc).__name__}"
        if result.returncode != 0:
            return [], f"docker ps exited {result.returncode}"
        ids = result.stdout.split()
        if len(ids) != 1:
            return [], f"{len(ids)} running containers for service {service}"
        return ids, ""

    def read_sha(
        self, container: str, path: str
    ) -> tuple[str, EnumDevLaneBranchInstallFileState, str]:
        """The file's sha256 in the container, or why it could not be read."""
        try:
            result = self._run(
                ["docker", "exec", container, "sha256sum", "--", path],
                timeout=DOCKER_TIMEOUT_SECONDS,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return "", EnumDevLaneBranchInstallFileState.UNREADABLE, type(exc).__name__
        if result.returncode != 0:
            if "No such file" in (result.stderr or ""):
                return "", EnumDevLaneBranchInstallFileState.MISSING, "file absent"
            return (
                "",
                EnumDevLaneBranchInstallFileState.UNREADABLE,
                f"sha256sum exited {result.returncode}",
            )
        tokens = result.stdout.split()
        token = tokens[0] if tokens else ""
        if not SHA256_PATTERN.match(token):
            return (
                "",
                EnumDevLaneBranchInstallFileState.UNREADABLE,
                "sha256sum printed no hash",
            )
        return token, EnumDevLaneBranchInstallFileState.PRESENT, ""

    def readback(
        self, install: ModelDevLaneBranchInstall
    ) -> ModelDevLaneBranchInstallReadback:
        """Read every file of one install in the container of every service."""
        rows: list[ModelDevLaneBranchInstallFileReadback] = []
        for service in install.services:
            ids, why = self.containers(service)
            if not ids:
                rows.extend(
                    ModelDevLaneBranchInstallFileReadback(
                        service=service,
                        container="",
                        path=f.path,
                        expected_sha256=f.sha256,
                        observed_sha256="",
                        state=EnumDevLaneBranchInstallFileState.NO_CONTAINER,
                        detail=why,
                    )
                    for f in install.files
                )
                rows.extend(entry_point_rows_no_container(service, install, why))
                continue
            container = ids[0]
            for f in install.files:
                observed, state, detail = self.read_sha(container, f.path)
                if (
                    state is EnumDevLaneBranchInstallFileState.PRESENT
                    and observed != f.sha256
                ):
                    state, detail = (
                        EnumDevLaneBranchInstallFileState.DRIFTED,
                        "sha256 differs",
                    )
                rows.append(
                    ModelDevLaneBranchInstallFileReadback(
                        service=service,
                        container=container,
                        path=f.path,
                        expected_sha256=f.sha256,
                        observed_sha256=observed,
                        state=state,
                        detail=detail,
                    )
                )
            rows.extend(
                entry_point_rows(
                    self._run, service, container, install, DOCKER_TIMEOUT_SECONDS
                )
            )
        whole = all(r.state in WHOLE_FILE_STATES for r in rows)
        return ModelDevLaneBranchInstallReadback(
            install_key=install.id,
            repo=install.repo,
            pr=install.pr,
            head=install.head,
            ticket=install.ticket,
            expires_at=install.expires_at,
            state=EnumDevLaneBranchInstallState.PRESENT
            if whole
            else EnumDevLaneBranchInstallState.MISSING,
            files=tuple(rows),
        )


class DevLaneContainerWriter:
    """Puts stored bytes into a running container and restarts it."""

    def __init__(
        self, blobs: DevLaneBranchInstallBlobs, run: Runner, sleep: Sleeper
    ) -> None:
        self.blobs = blobs
        self._run = run
        self.last_error = ""
        self._sleep = sleep

    def cmd_ok(
        self, argv: Sequence[str], timeout: float = DOCKER_TIMEOUT_SECONDS
    ) -> subprocess.CompletedProcess[str] | None:
        try:
            result = self._run(list(argv), timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as exc:
            self.last_error = sanitize.sanitize_error_message(exc)
            return None
        if result.returncode == 0:
            return result
        detail = (result.stderr or result.stdout).strip()
        self.last_error = sanitize.sanitize_error_string(
            f"{argv[1]} exit {result.returncode}: {detail}"
        )
        return None

    def copy_in(self, container: str, f: ModelDevLaneBranchInstallFile) -> str:
        """Put one file into one container keeping the owner and mode it had; "" is success."""
        blob = self.blobs.path(f.sha256)
        if not blob.is_file() or sha256_of(blob) != f.sha256:
            return f"stored copy {f.sha256[:12]} is missing or corrupt"
        stat = self.cmd_ok(
            ["docker", "exec", "-u", "0", container, "stat", "-c", "%u:%g %a", f.path]
        )
        owner_mode = (stat.stdout.strip() if stat is not None else "") or "0:0 644"
        cp = ["docker", "cp", str(blob), f"{container}:{f.path}"]
        if any(self.cmd_ok(a) is None for a in (*f.prepare_argv(container), cp)):
            return "docker cp or the destination directory failed"
        owner, _, mode = owner_mode.partition(" ")
        if not (
            self.cmd_ok(
                ["docker", "exec", "-u", "0", container, "chown", owner, f.path]
            )
            and self.cmd_ok(
                ["docker", "exec", "-u", "0", container, "chmod", mode, f.path]
            )
        ):
            return "owner or mode could not be restored"
        return ""

    def await_running(self, container: str) -> bool:
        deadline = time.monotonic() + RESTART_WAIT_SECONDS
        while True:
            state = self.cmd_ok(
                [
                    "docker",
                    "inspect",
                    "-f",
                    "{{.State.Status}}|{{if .State.Health}}{{.State.Health.Status}}{{end}}",
                    container,
                ]
            )
            if state is not None:
                status, _, health = state.stdout.strip().partition("|")
                if status == "running" and health in ("", "healthy"):
                    return True
            if time.monotonic() >= deadline:
                return False
            self._sleep(RESTART_POLL_SECONDS)


__all__ = ["WHOLE_FILE_STATES", "DevLaneContainerReader", "DevLaneContainerWriter"]
