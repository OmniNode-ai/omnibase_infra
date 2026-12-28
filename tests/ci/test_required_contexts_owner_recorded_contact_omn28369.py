# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The recorded pinned declaration of the required_contexts sequence (OMN-28369).

The Migration Integration Test job reads the sequence owner from omnimarket at
the committed pin. This replays the entries recorded from that manifest through
the same SQL gate, with no checkout and no database.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tests.integration.migrations.test_required_contexts_sequence_owner_omn28369 import (
    grant_violations,
)


@pytest.mark.live_contact(
    "tests/ci/fixtures/required_contexts_sequence_owner_omn28369.json"
)
def test_the_recorded_pinned_declaration_satisfies_the_gate(
    recorded_response: dict[str, object], tmp_path: Path
) -> None:
    manifest = tmp_path / "ownership.yaml"
    manifest.write_text(yaml.safe_dump(recorded_response["manifest"]), encoding="utf-8")

    assert (
        grant_violations(
            tmp_path,
            "omninode_internal.required_contexts_projection_cursor_seq",
            manifest,
        )
        == ()
    )
