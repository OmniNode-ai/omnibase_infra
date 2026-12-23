# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28190: the merge queue pool files name the property the runner group must have."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
POOL_FILES = sorted((ROOT / "docker").glob("docker-compose.runners-*-ci-mq-runner.yml"))


def _prose(path: Path) -> str:
    """The file as one line, comment markers dropped, so a wrapped phrase is found."""
    lines = (line.strip().lstrip("#").strip() for line in path.read_text().splitlines())
    return re.sub(r"\s+", " ", " ".join(lines)).lower()


def test_mq_group_text_covers_every_pool_file() -> None:
    assert len(POOL_FILES) == 5, [path.name for path in POOL_FILES]


@pytest.mark.parametrize("path", POOL_FILES, ids=lambda path: path.name)
def test_mq_group_text_names_property_and_setting(path: Path) -> None:
    prose = _prose(path)
    for phrase in ("admits no public repository", "mq_runner_group", "settings store"):
        assert phrase in prose, phrase


@pytest.mark.parametrize("path", POOL_FILES, ids=lambda path: path.name)
def test_mq_group_text_asks_for_no_separate_group(path: Path) -> None:
    prose = _prose(path)
    asks = re.findall(
        r"private-only|operator[ -]placed|operator places|group the operator|after the group exists",
        prose,
    )
    assert not asks, asks
