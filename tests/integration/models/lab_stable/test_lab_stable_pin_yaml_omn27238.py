# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27238 AC3: a pin record written as YAML loads through the schema.

Writes a pin to disk as YAML, reads it back the way a consumer would, and
validates it; a tag in place of a digest is refused after the round trip.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from omnibase_infra.models.lab_stable import ModelLabStablePin

_DIGEST_A = "sha256:" + "a" * 64
_DIGEST_B = "sha256:" + "b" * 64


def _record(current_digest: str) -> dict[str, object]:
    def build(digest: str) -> dict[str, str]:
        return {"digest": digest, "release": "v0.0.0-fixture", "receipt": "r-1"}

    return {
        "schema_version": "1.0.0",
        "promoted_at": "2026-01-01T00:00:00Z",
        "bootstrap": "complete",
        "verified": True,
        "images": [
            {
                "name": "omninode-runtime",
                "current": build(current_digest),
                "rollback_target": build(_DIGEST_B),
            }
        ],
    }


def test_pin_yaml_round_trip_validates(tmp_path: Path) -> None:
    path = tmp_path / "pin.yaml"
    path.write_text(yaml.safe_dump(_record(_DIGEST_A)), encoding="utf-8")
    pin = ModelLabStablePin.model_validate(yaml.safe_load(path.read_text("utf-8")))
    assert pin.images[0].current.digest == _DIGEST_A


def test_pin_yaml_with_a_tag_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "pin.yaml"
    path.write_text(yaml.safe_dump(_record("latest")), encoding="utf-8")
    with pytest.raises(ValidationError):
        ModelLabStablePin.model_validate(yaml.safe_load(path.read_text("utf-8")))
