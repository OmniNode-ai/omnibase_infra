# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Each ``onex.cli.help`` entry builds as an importlib.metadata entry point (OMN-24239).

``importlib_metadata`` 8.x parses every entry point value as ``module:attr`` and
raises ValueError on help text. This test builds each declared entry through the
same ``EntryPoint`` class and loads it, so a value that is not a reference to a
string fails here and not at ``onex --help``.
"""

from __future__ import annotations

import tomllib
from importlib.metadata import EntryPoint
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

GROUP = "onex.cli.help"
ROOT = Path(__file__).resolve().parents[3]


def _declared() -> dict[str, str]:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)["project"]["entry-points"][GROUP]


@pytest.mark.parametrize("name", sorted(_declared()))
def test_help_entry_builds_and_loads_a_string(name: str) -> None:
    entry = EntryPoint(name=name, value=_declared()[name], group=GROUP)
    assert entry.attr
    line = entry.load()
    assert isinstance(line, str)
    assert line.strip()
