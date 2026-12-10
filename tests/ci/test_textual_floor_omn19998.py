# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19998: the textual floor and the locked textual admit the onex setup screen.

The dispatch and workspace venvs are built from this repository's uv.lock, and
omnimarket is installed on top with no dependencies, so the locked textual is the
one the onex setup screen runs on. The setup screen tests of omnimarket
(tests/unit/nodes/node_onex_setup_effect) fail on textual 0.89.1 and on every
release through 8.2.4, and pass on 8.2.5 (lab sweep, 2026-12-01).
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[2]
FLOOR = Version("8.2.5")
KNOWN_BAD = Version("0.89.1")


def _declared() -> Requirement:
    manifest = tomllib.loads((ROOT / "pyproject.toml").read_text())
    found = [
        Requirement(item)
        for item in manifest["project"]["dependencies"]
        if Requirement(item).name == "textual"
    ]
    assert len(found) == 1
    return found[0]


def test_declared_floor_is_the_lowest_passing_release() -> None:
    spec = _declared().specifier
    assert spec.contains(str(FLOOR))
    assert not spec.contains(str(KNOWN_BAD))
    assert not spec.contains("8.2.4")


def test_locked_textual_is_at_or_above_the_floor() -> None:
    locked = tomllib.loads((ROOT / "uv.lock").read_text())
    packages = [p for p in locked["package"] if p["name"] == "textual"]
    assert len(packages) == 1
    assert Version(packages[0]["version"]) >= FLOOR
    assert _declared().specifier.contains(packages[0]["version"])
