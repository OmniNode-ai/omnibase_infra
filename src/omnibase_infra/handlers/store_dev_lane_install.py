# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The record store under the dev-lane branch installs: records, bytes and their hashes (OMN-17427).

Split from the handler (OMN-19998) so the file records and the service records share one
store without either handler importing the other.
"""

from __future__ import annotations

import contextlib
import fcntl
import functools
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

from omnibase_infra.models.model_dev_lane_branch_install import (
    ModelDevLaneBranchInstall,
)
from omnibase_infra.models.model_dev_lane_branch_install_file import SHA256_PATTERN
from omnibase_infra.models.model_dev_lane_branch_install_receipt import (
    ModelDevLaneBranchInstallReceipt,
)
from omnibase_infra.models.model_dev_lane_branch_install_records import (
    SCHEMA,
    ModelDevLaneBranchInstallRecords,
)
from omnibase_infra.models.model_dev_lane_branch_install_release import (
    ModelDevLaneBranchInstallRelease,
)
from omnibase_infra.models.model_dev_lane_compose_install import (
    ModelDevLaneComposeInstall,
)
from omnibase_infra.models.operational_timeouts import TIMEOUTS

#: A file install or a compose install: the fields every declared install shares.
DevLaneInstallRecord = ModelDevLaneBranchInstall | ModelDevLaneComposeInstall

#: The one lane a branch install is registered on.
DEV_LANE = "dev"
#: A record lives at most this long past its registration.
MAX_LIFETIME = timedelta(days=7)

STORE_DIRNAME = "branch-installs"
RECORDS_FILE = "records.json"
LOCK_FILE = "records.lock"
RELEASED_FILE = "released.jsonl"
STATUS_FILE = "status.json"
CONTENT_DIRNAME = "content"

DOCKER_TIMEOUT_SECONDS = TIMEOUTS.dev_lane_docker_seconds
RESTART_TIMEOUT_SECONDS = TIMEOUTS.dev_lane_restart_seconds
RESTART_WAIT_SECONDS = TIMEOUTS.dev_lane_restart_wait_seconds
RESTART_POLL_SECONDS = TIMEOUTS.dev_lane_restart_poll_seconds

EXIT_OK = 0
EXIT_REFUSED = 3
EXIT_NOT_WHOLE = 4

#: Runs one argv with a timeout; the default captures text and never raises on a
#: non-zero exit. Tests and the agent pass their own.
Runner = Callable[..., "subprocess.CompletedProcess[str]"]
Sleeper = Callable[[float], None]

DEFAULT_RUN: Runner = functools.partial(
    subprocess.run, capture_output=True, text=True, check=False
)


class DevLaneBranchInstallRefusedError(Exception):
    """A condition under which nothing is written or copied; the message names it."""


def _utc(value: datetime) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class DevLaneBranchInstallBlobs:
    """The bytes of every declared file, kept by sha256 beside the record."""

    def __init__(self, content_dir: Path) -> None:
        self.content = content_dir

    def path(self, sha256: str) -> Path:
        return self.content / sha256

    def save(self, source: Path) -> str:
        """Keep a copy of ``source`` by its sha256 and return the hash."""
        digest = sha256_of(source)
        target = self.path(digest)
        if not target.exists():
            self.content.mkdir(parents=True, exist_ok=True)
            handle, tmp_name = tempfile.mkstemp(dir=str(self.content), prefix=".blob.")
            os.close(handle)
            tmp = Path(tmp_name)
            shutil.copyfile(source, tmp)
            tmp.chmod(0o644)
            tmp.replace(target)
        if sha256_of(target) != digest:
            raise DevLaneBranchInstallRefusedError(
                f"blob {digest} did not read back from {target}"
            )
        return digest

    def drop_unreferenced(self, records: ModelDevLaneBranchInstallRecords) -> None:
        if not self.content.is_dir():
            return
        keep = {f.sha256 for install in records.installs for f in install.files}
        keep |= {s.compose_sha256 for s in records.service_installs}
        for path in self.content.iterdir():
            if path.name not in keep and SHA256_PATTERN.match(path.name):
                path.unlink(missing_ok=True)


class StoreDevLaneBranchInstall:
    """The records and their content, under ``<state dir>/branch-installs``."""

    def __init__(self, state_dir: Path) -> None:
        self.root = state_dir / STORE_DIRNAME
        self.records_path = self.root / RECORDS_FILE
        self.status_path = self.root / STATUS_FILE
        self.released_path = self.root / RELEASED_FILE
        self.blobs = DevLaneBranchInstallBlobs(self.root / CONTENT_DIRNAME)

    @contextlib.contextmanager
    def locked(self) -> Iterator[None]:
        """Serialise the agent's read-modify-writes with the registrar's."""
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / LOCK_FILE).open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def load(self) -> ModelDevLaneBranchInstallRecords:
        """The declared installs; an absent file is none, an unreadable one a refusal."""
        try:
            text = self.records_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return ModelDevLaneBranchInstallRecords()
        try:
            records = ModelDevLaneBranchInstallRecords.model_validate_json(text)
        except ValueError as exc:
            raise DevLaneBranchInstallRefusedError(
                f"{self.records_path} is not a valid record file: {exc}"
            ) from exc
        if records.schema_version != SCHEMA:
            raise DevLaneBranchInstallRefusedError(
                f"{self.records_path} has schema {records.schema_version!r}, "
                f"expected {SCHEMA!r}"
            )
        return records

    def _write_atomic(self, path: Path, text: str, mode: int = 0o644) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        handle, tmp_name = tempfile.mkstemp(
            dir=str(path.parent), prefix=f".{path.name}."
        )
        tmp = Path(tmp_name)
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as out:
                out.write(text)
                out.flush()
                os.fsync(out.fileno())
            tmp.chmod(mode)
            tmp.replace(path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def save(self, records: ModelDevLaneBranchInstallRecords) -> None:
        """Write the records, keep the previous file, and read the new one back."""
        backup = self.records_path.with_suffix(".json.bak")
        if self.records_path.exists():
            shutil.copy2(self.records_path, backup)
        self._write_atomic(self.records_path, records.model_dump_json(indent=2) + "\n")
        if self.load() != records:
            raise DevLaneBranchInstallRefusedError(
                f"{self.records_path} did not read back as written; the previous "
                f"file is {backup}"
            )

    def append_released(
        self,
        install: DevLaneInstallRecord,
        release: ModelDevLaneBranchInstallRelease,
    ) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        line = json.dumps(
            {
                "release": json.loads(release.model_dump_json()),
                "install": json.loads(install.model_dump_json()),
            },
            sort_keys=True,
        )
        with self.released_path.open("a", encoding="utf-8") as out:
            out.write(line + "\n")
            out.flush()
            os.fsync(out.fileno())

    def write_status(self, receipt: ModelDevLaneBranchInstallReceipt) -> None:
        self._write_atomic(self.status_path, receipt.model_dump_json(indent=2) + "\n")

    def read_status(self) -> dict[str, object] | None:
        try:
            payload = json.loads(self.status_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return payload if isinstance(payload, dict) else None
