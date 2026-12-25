# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""src is the folder the packages sit in, never a package of its own (OMN-28367).

An empty ``src/__init__.py`` made code graph tools read every module as
``src.omnibase_infra``, so no contract could be linked to its handler.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import omnibase_infra

ROOT = Path(__file__).resolve().parents[3]
BASELINE = ROOT / ".onex_ratchets" / "canonical_file_shape_baseline.txt"


@pytest.mark.integration
def test_src_holds_no_package_marker() -> None:
    assert not (ROOT / "src" / "__init__.py").exists()


@pytest.mark.integration
def test_the_baseline_no_longer_lists_it() -> None:
    assert "src/__init__.py" not in BASELINE.read_text().splitlines()


@pytest.mark.integration
def test_the_package_is_imported_by_its_own_name() -> None:
    assert omnibase_infra.__name__ == "omnibase_infra"
    assert (ROOT / "src" / "omnibase_infra" / "__init__.py").is_file()
