# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The C15 check reads a receipt when the working directory is read-only (OMN-28023).

The lab dev runtime pod has a read-only root filesystem, and the ``chain_canary`` skill wrote
its capture files under ``.onex_state`` in the working directory, so every tick left no readable
receipt. This runs the real skill command from a read-only working directory and holds that the
check still reads a typed receipt from it.

Ticket: OMN-28023
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from omnibase_infra.handlers.handler_chain_canary_check import _receipt_text
from omnibase_infra.models.model_chain_canary_check_request import (
    ModelChainCanaryCheckRequest,
)

pytestmark = pytest.mark.integration


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_a_read_only_working_directory_still_leaves_a_readable_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "readonly"
    work.mkdir()
    work.chmod(stat.S_IRUSR | stat.S_IXUSR)
    monkeypatch.chdir(work)
    try:
        receipt = _receipt_text(
            ModelChainCanaryCheckRequest(
                probe_url="http://127.0.0.1:9", timeout_seconds=120.0
            )
        )
    finally:
        work.chmod(stat.S_IRWXU)

    envelope = json.loads(receipt)
    assert isinstance(envelope, dict)
    assert "status" in envelope
    assert not (work / ".onex_state").exists()
