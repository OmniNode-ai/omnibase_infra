# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Every general CI pool that mounts the settings store reader carries ``lab-store`` (OMN-27700).

A job that reads a login from the settings store (the delegation regression lab) needs a
runner whose container mounts the host store reader. Runners of one pool share their
labels, so a pool rolled before the mount existed looks identical to one rolled after it.
``lab-store`` is the label a workflow's ``runs-on`` names to reach only a runner built from
a compose that mounts the reader. This test keeps the label and the mount in step: a pool
file that mounts the reader without the label, or the label without the mount, fails.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

DOCKER_DIR = Path(__file__).resolve().parents[2] / "docker"
LABEL = "lab-store"
GENERAL_POOLS = [
    path
    for path in sorted(DOCKER_DIR.glob("docker-compose.runners-*.yml"))
    if re.search(
        r"^\s+RUNNER_LABELS: .*\bomnibase-ci\b(?!-)", path.read_text("utf-8"), re.M
    )
]


def _labels(text: str) -> list[set[str]]:
    return [
        set(match.group(1).split(","))
        for match in re.finditer(r"^\s+RUNNER_LABELS: (\S+)$", text, re.M)
    ]


def test_general_pools_are_found() -> None:
    assert len(GENERAL_POOLS) >= 6


@pytest.mark.parametrize("path", GENERAL_POOLS, ids=lambda p: p.name)
def test_label_follows_the_store_reader_mount(path: Path) -> None:
    text = path.read_text("utf-8")
    mounts_reader = "runtime_host_store_env.py" in text
    labelled = [LABEL in labels for labels in _labels(text)]
    assert labelled, f"{path.name} declares no RUNNER_LABELS"
    assert all(labelled) == mounts_reader, (
        f"{path.name}: store reader mounted={mounts_reader}, "
        f"{LABEL} on every RUNNER_LABELS={all(labelled)}"
    )
