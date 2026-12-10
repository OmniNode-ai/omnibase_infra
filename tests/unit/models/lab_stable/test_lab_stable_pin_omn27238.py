# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27238 AC3: the lab stable pin record names digest, release, receipt and rollback.

A pin whose image carries a tag in place of a digest, or lacks a release, a
receipt id or a rollback target, is refused. The committed record at
``config/lab/lab-stable-pin.yaml``, when present, passes the same schema.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from omnibase_infra.models.lab_stable import ModelLabStablePin

pytestmark = pytest.mark.unit

PIN_PATH = (
    Path(__file__).resolve().parents[4] / "config" / "lab" / "lab-stable-pin.yaml"
)
DIGEST_A = "sha256:" + "a" * 64
DIGEST_B = "sha256:" + "b" * 64


def _build(digest: str) -> dict[str, Any]:
    return {"digest": digest, "release": "v0.0.0-fixture", "receipt_id": "receipt-1"}


def _pin() -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "promoted_at": "2026-01-01T00:00:00Z",
        "bootstrap": "complete",
        "images": [
            {
                "name": "omninode-runtime",
                "current": _build(DIGEST_A),
                "rollback_target": _build(DIGEST_B),
            }
        ],
    }


def test_a_complete_pin_validates() -> None:
    pin = ModelLabStablePin.model_validate(_pin())
    assert pin.images[0].current.digest == DIGEST_A
    assert pin.images[0].rollback_target.digest == DIGEST_B


@pytest.mark.parametrize("field", ["digest", "release", "receipt_id"])
@pytest.mark.parametrize("slot", ["current", "rollback_target"])
def test_a_missing_build_field_is_refused(slot: str, field: str) -> None:
    data = _pin()
    del data["images"][0][slot][field]
    with pytest.raises(ValidationError):
        ModelLabStablePin.model_validate(data)


def test_a_missing_rollback_target_is_refused() -> None:
    data = _pin()
    del data["images"][0]["rollback_target"]
    with pytest.raises(ValidationError):
        ModelLabStablePin.model_validate(data)


@pytest.mark.parametrize("tag", ["latest", "onex-runtime:c35559b9", "sha256:abc"])
@pytest.mark.parametrize("slot", ["current", "rollback_target"])
def test_a_tag_in_place_of_a_digest_is_refused(slot: str, tag: str) -> None:
    data = _pin()
    data["images"][0][slot]["digest"] = tag
    with pytest.raises(ValidationError, match="digest"):
        ModelLabStablePin.model_validate(data)


def test_an_unknown_bootstrap_state_is_refused() -> None:
    data = _pin()
    data["bootstrap"] = "half-done"
    with pytest.raises(ValidationError):
        ModelLabStablePin.model_validate(data)


def test_a_pin_with_no_images_is_refused() -> None:
    data = _pin()
    data["images"] = []
    with pytest.raises(ValidationError):
        ModelLabStablePin.model_validate(data)


def test_duplicate_image_names_are_refused() -> None:
    data = _pin()
    data["images"].append(data["images"][0])
    with pytest.raises(ValidationError, match="duplicate"):
        ModelLabStablePin.model_validate(data)


def test_the_committed_pin_record_validates_when_present() -> None:
    if not PIN_PATH.exists():
        # No released digest set with a passing receipt was eligible on
        # 2026-12-10, so no record is committed; the schema cases above hold.
        assert not PIN_PATH.exists()
        return
    ModelLabStablePin.model_validate(yaml.safe_load(PIN_PATH.read_text()))
