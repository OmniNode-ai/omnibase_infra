# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""When a lab host may build the runner image, and at what disk priority."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field


class ModelRunnerImageBuildPolicy(BaseModel):
    """OMN-26105: the free-space floor of an image build, read from the declared disk guard thresholds.

    ``scripts/disk-watermark-thresholds.json`` is the one declaration of the floor (``crit_free_gb``); a missing or
    malformed file raises and nothing is built. ``priority_prefix`` lowers the CPU and IO priority of the build script
    and its ``docker build`` client. The daemon writes the layers at its own priority.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    crit_free_gb: int = Field(gt=0)

    thresholds_path: ClassVar[str] = "scripts/disk-watermark-thresholds.json"
    priority_prefix: ClassVar[str] = (
        'low="nice -n 19"; if command -v ionice >/dev/null; then low="ionice -c3 $low"; fi; '
    )
    # POSIX ``df -Pk`` prints 1024-byte blocks on every host; column 4 is the free space of the drive holding the layers.
    # With the containerd image store the layers sit under containerd's root, else under Docker's data root (OMN-28167).
    free_space_command: ClassVar[str] = (
        "set -eo pipefail; layers=$(docker info --format '{{.DockerRootDir}}'); "
        "store=$(docker info --format '{{.DriverStatus}}'); "
        'case "$store" in *io.containerd.snapshotter*) '
        "layers=$(containerd config dump | awk -F\"['\\\"]\" '/^root = /{print $2}');; esac; "
        "df -Pk \"$layers\" | awk 'NR==2 {print $4}'"
    )

    @classmethod
    def from_repo(cls, repo_root: Path) -> ModelRunnerImageBuildPolicy:
        return cls.model_validate_json((repo_root / cls.thresholds_path).read_bytes())

    def refusal(self, free_kb: str) -> str:
        """Why a host with ``free_kb`` free may not build; empty when it may."""
        if not free_kb.isdigit():
            return "the free disk space of the drive holding image layers could not be read"
        free_gb = int(free_kb) // (1024 * 1024)
        if free_gb < self.crit_free_gb:
            return f"{free_gb} GB of disk free is under the declared floor of {self.crit_free_gb} GB"
        return ""
