# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""The migrate image carries the forward runner and every file it reads (OMN-28271).

A database whose applied set is in the runner's ledgers can only be migrated by the
runner. The image held the SQL files alone, so a Job had no way to migrate one.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
DOCKERFILE = REPO_ROOT / "docker/Dockerfile.migrate"
RUNNER = REPO_ROOT / "scripts/run-forward-migrations.sh"


def _copies() -> dict[str, str]:
    """Destination to source of every COPY in the image."""
    text = DOCKERFILE.read_text(encoding="utf-8")
    return {
        destination: source
        for source, destination in re.findall(r"^COPY (\S+) (\S+)$", text, re.MULTILINE)
    }


@pytest.mark.unit
def test_the_image_carries_the_runner_and_its_skip_list() -> None:
    copies = _copies()
    assert copies["/migrations/forward/"] == "docker/migrations/forward/"
    runner = copies["/migrations/run-forward-migrations.sh"]
    skips = copies["/migrations/skip-manifest.yaml"]
    assert (REPO_ROOT / runner) == RUNNER
    assert (REPO_ROOT / skips).is_file()


@pytest.mark.unit
def test_the_skip_list_is_where_the_runner_looks_for_it() -> None:
    # The runner drops /forward from MIGRATIONS_DIR; a missing list skips nothing, silently.
    assert 'SKIP_MANIFEST="${MIGRATIONS_DIR%/forward}/skip-manifest.yaml"' in (
        RUNNER.read_text(encoding="utf-8")
    )
