# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Whether a runner folder may be installed where a Compose file puts it (OMN-28173).

Each path of a runner pool was written by hand in its Compose file, and nothing compared it with the volumes of the
host. One pool of 20 runners stayed on a slow disk past its mark while the host's fast disk had 338 GB free. A host row
of ``config/runner_fleet.yaml`` now declares its volumes and the writers each may hold; the value
``RUNNER_HOST_VOLUMES`` of the host's settings store, a JSON list of the same shape, replaces the declaration.
"""

from __future__ import annotations

import json
import shlex
from collections.abc import Callable, Mapping

from pydantic import BaseModel, ConfigDict

from omnibase_infra.enums.enum_host_volume_writer import EnumHostVolumeWriter
from omnibase_infra.models.model_runner_host_volume import ModelRunnerHostVolume

STORE_NAME = "RUNNER_HOST_VOLUMES"
_STORE_LINE = "volumes\t"
_GIB_KB = 1024 * 1024


class ModelRunnerHostVolumePolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    host: str
    declared: tuple[ModelRunnerHostVolume, ...]

    @staticmethod
    def reading_script(
        paths: tuple[str, ...], store_read: Callable[[tuple[str, ...]], str]
    ) -> str:
        """The remote command: the store's value on one line, then per path the volume it sits on, its use and free KiB.

        A folder that does not exist yet is read at its nearest existing parent.
        """
        words = " ".join(shlex.quote(path) for path in paths)
        return (
            f"{store_read((STORE_NAME,))}"
            f"printf 'volumes\\t%s\\n' \"${{{STORE_NAME}:-}}\"; "
            f'for p in {words}; do d="$p"; while [ ! -e "$d" ]; do d="$(dirname -- "$d")"; done; '
            'LC_ALL=C df -Pk -- "$d" | awk -v p="$p" \'NR==2 {sub(/%/, "", $5); print p "\\t" $6 "\\t" $5 "\\t" $4}\'; done'
        )

    def refusal(
        self, writers: Mapping[str, EnumHostVolumeWriter], reading: str
    ) -> str | None:
        """Why the install is refused, naming the volume, its free space and the setting; ``None`` when it may go on."""
        volumes, source = self.declared, "config/runner_fleet.yaml volumes"
        rows: dict[str, tuple[str, int, int]] = {}
        for line in reading.splitlines():
            if line.startswith(_STORE_LINE):
                stored = line.removeprefix(_STORE_LINE).strip()
                if stored:
                    volumes = tuple(
                        ModelRunnerHostVolume.model_validate(row)
                        for row in json.loads(stored)
                    )
                    source = f"settings store {STORE_NAME}"
            elif line.count("\t") == 3:
                read_path, read_mount, percent, available = line.split("\t")
                rows[read_path] = (read_mount, int(percent), int(available))
        by_mount = {volume.mount: volume for volume in volumes}
        for path, writer in sorted(writers.items()):
            if path not in rows:
                return f"RUNNER-VOLUME-UNREAD host={self.host} path={path}: its volume could not be read."
            mount, used, free_kb = rows[path]
            where = (
                f"host={self.host} path={path} volume={mount} used={used}% "
                f"free={free_kb // _GIB_KB}GiB setting={source}"
            )
            volume = by_mount.get(mount)
            if volume is None:
                return f"RUNNER-VOLUME-UNDECLARED {where}: the host declares no such volume."
            if writer not in volume.writers:
                return f"RUNNER-VOLUME-WRITER {where}: the volume may not hold {writer.value}."
            if used >= volume.page_percent:
                return f"RUNNER-VOLUME-FULL {where}: past its mark of {volume.page_percent}%."
        return None


__all__ = ["STORE_NAME", "ModelRunnerHostVolumePolicy"]
