# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27930 AC1 -- the merge build pushes the cloud-migrate bundle under the merge tag, all four images or none.

The lab roll resolves cloud-migrate to the roll's own tag. A merge build that pushed only the
runtime, infra-migrate and onex-api images left a tag the roll could not apply (measured
2026-12-19: a database lacked a column a migration adds). The build step now builds
the bundle from the overlay tree it already archives, and a failed build pushes nothing.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from .test_lab_build_attest_build_step_omn27641 import (
    SHA,
    STAMP,
    TAG,
    Applier,
    _runtime,
)

pytestmark = pytest.mark.unit


def test_the_cloud_migrate_bundle_is_built_from_the_overlay_tree_under_the_merge_tag(
    tmp_path: Path,
) -> None:
    """OMN-27930: the lab roll resolves cloud-migrate to the roll's own tag, so the build pushes it."""
    applier = Applier()

    _runtime(tmp_path, applier).push_attest(SHA, STAMP)

    builds = [c for c in applier.calls if c[:2] == ["docker", "build"]]
    assert [
        "docker",
        "build",
        "docker/Dockerfile.migrate",
        "omninode-cloud-migrate:" + TAG,
    ] in builds


def test_a_failed_cloud_migrate_build_pushes_nothing(tmp_path: Path) -> None:
    """A tag without its migrate bundle is the tag a roll cannot apply: all four images or none."""

    class CloudMigrateFails(Applier):
        def build_and_import(self, **kwargs: Any) -> None:
            if str(kwargs["target"]).startswith("omninode-cloud-migrate:"):
                raise subprocess.SubprocessError("build failed")
            super().build_and_import(**kwargs)

    applier = CloudMigrateFails()

    _runtime(tmp_path, applier).push_attest(SHA, STAMP)

    assert not [c for c in applier.calls if c[:2] == ["docker", "push"]]
    assert not list((tmp_path / "lab-attestations").glob("*.json"))
