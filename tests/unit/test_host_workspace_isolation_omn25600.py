# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A test never sees the host's workspace root (OMN-25600).

The ``onex`` commands read ``$OMNIBASE_PATH`` and may run that workspace's venv
reconciler. A host that runs this suite can export it.
"""

from __future__ import annotations

import os
from collections.abc import Generator
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module", autouse=True)
def _host_exports_a_workspace_root(
    tmp_path_factory: pytest.TempPathFactory,
) -> Generator[Path, None, None]:
    """Stand in for the host: set before any function-scoped fixture runs."""
    root = tmp_path_factory.mktemp("host-workspace")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("OMNIBASE_PATH", str(root))
        yield root


def test_host_workspace_root_is_not_visible_to_a_test() -> None:
    assert "OMNIBASE_PATH" not in os.environ
