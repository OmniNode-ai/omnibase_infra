# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27237: the tier check accepts the recorded lab stable pin and refuses it with a tag.

The fixture is the pin record the dev lane host was read to run at
2026-12-11T03:00Z (docker inspect digests), replayed through the checker's own
pin rule: a digest-only record passes and the same record with a tag fails.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from omnibase_infra.validation.checker_lab_runtime_tiers import PIN, _pin_violations

pytestmark = pytest.mark.unit

ARTIFACT = "tests/ci/fixtures/omn27237_lab_stable_pin_record.json"


def _tree(tmp_path: Path, recorded: dict[str, Any]) -> Path:
    record = {k: v for k, v in recorded.items() if k != "_provenance"}
    (tmp_path / PIN).parent.mkdir(parents=True)
    (tmp_path / PIN).write_text(yaml.safe_dump(record), encoding="utf-8")
    return tmp_path


@pytest.mark.live_contact(ARTIFACT)
def test_the_recorded_pin_passes(
    tmp_path: Path, recorded_response: dict[str, Any]
) -> None:
    assert _pin_violations(_tree(tmp_path, recorded_response)) == []


@pytest.mark.live_contact(ARTIFACT)
def test_the_recorded_pin_with_a_tag_is_refused(
    tmp_path: Path, recorded_response: dict[str, Any]
) -> None:
    bad = yaml.safe_load(yaml.safe_dump(recorded_response))
    bad["images"][0]["current"]["digest"] = "latest"
    violations = _pin_violations(_tree(tmp_path, bad))
    assert any("pin record" in v for v in violations)
