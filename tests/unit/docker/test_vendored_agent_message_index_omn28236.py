# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28236: the runner carries the one-row-per-agent-message index, declared with its digest and class."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[3]
FORWARD = REPO / "docker" / "migrations" / "forward"
NAME = "nodes/node_projection_agent_message/0002_agent_messages_one_row_per_message.sql"


def test_the_vendored_file_is_declared_with_its_digest_and_as_a_barrier() -> None:
    body = (FORWARD / NAME).read_bytes()
    assert (
        b"CREATE UNIQUE INDEX IF NOT EXISTS uq_agent_messages_sender_message_id" in body
    )
    ledger = (FORWARD / "_ledger" / "application-migrations.tsv").read_text()
    (row,) = [line for line in ledger.splitlines() if line.startswith(NAME + "\t")]
    assert row.split("\t")[-1] == hashlib.sha256(body).hexdigest()
    classes = (REPO / "config" / "migration_classes.yaml").read_text()
    assert f"  forward/{NAME}: forward-only" in classes
