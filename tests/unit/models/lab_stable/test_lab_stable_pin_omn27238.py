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
from omnibase_infra.models.lab_stable.model_lab_stable_released_build import (
    UNRECEIPTED,
)

pytestmark = pytest.mark.unit

PIN_PATH = (
    Path(__file__).resolve().parents[4] / "config" / "lab" / "lab-stable-pin.yaml"
)
DIGEST_A = "sha256:" + "a" * 64
DIGEST_B = "sha256:" + "b" * 64


def _build(digest: str) -> dict[str, Any]:
    return {"digest": digest, "release": "v0.0.0-fixture", "receipt": "receipt-1"}


def _pin() -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "promoted_at": "2026-01-01T00:00:00Z",
        "bootstrap": "complete",
        "verified": True,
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


@pytest.mark.parametrize("field", ["digest", "release", "receipt"])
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


def test_a_pin_without_the_verified_flag_is_refused() -> None:
    data = _pin()
    del data["verified"]
    with pytest.raises(ValidationError, match="verified"):
        ModelLabStablePin.model_validate(data)


def test_a_verified_pin_with_an_unreceipted_build_is_refused() -> None:
    data = _pin()
    data["images"][0]["current"]["receipt"] = UNRECEIPTED
    with pytest.raises(ValidationError, match="unreceipted"):
        ModelLabStablePin.model_validate(data)


def test_a_verified_pin_that_rolls_back_to_itself_is_refused() -> None:
    data = _pin()
    data["images"][0]["rollback_target"] = _build(DIGEST_A)
    with pytest.raises(ValidationError, match="rollback"):
        ModelLabStablePin.model_validate(data)


def test_an_unverified_pin_may_hold_unreceipted_self_rollback() -> None:
    data = _pin()
    data["verified"] = False
    data["images"][0]["current"]["receipt"] = UNRECEIPTED
    data["images"][0]["rollback_target"] = dict(data["images"][0]["current"])
    assert ModelLabStablePin.model_validate(data).verified is False


def test_the_committed_first_pin_records_the_dev_lane_digests_unverified() -> None:
    """AC3: the first pin holds what the dev lane runs and says it is not verified."""
    assert PIN_PATH.exists(), "config/lab/lab-stable-pin.yaml is not committed"
    pin = ModelLabStablePin.model_validate(yaml.safe_load(PIN_PATH.read_text()))
    assert pin.verified is False
    assert "omninode-runtime" in {image.name for image in pin.images}
    # Positive control: the same record flipped to verified is refused, because
    # no image of it holds a passing receipt or a distinct rollback target.
    flipped = yaml.safe_load(PIN_PATH.read_text())
    flipped["verified"] = True
    with pytest.raises(ValidationError):
        ModelLabStablePin.model_validate(flipped)
