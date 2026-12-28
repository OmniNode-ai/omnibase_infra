# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28647: the input record of the attach verdict refuses inconsistent sources."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from tests.helpers.consumer_attach_verdict_records import (
    EnumAttachReading,
    EnumReadingSource,
    ModelAttachGradingRequest,
    ModelAttachReadFailure,
    ModelBrokerGroup,
    ModelExpectedGroup,
    ModelMalformedEntry,
)

pytestmark = pytest.mark.unit

FAILURE = ModelAttachReadFailure(error_type="TimeoutError", error_text="timed out")
GROUP = ModelExpectedGroup(
    contract_name="a",
    topic="t",
    base_group_id="base",
    effective_group_id="base.__t.t",
)


def _request(**fields: Any) -> ModelAttachGradingRequest:
    return ModelAttachGradingRequest.model_validate(fields)


@pytest.mark.parametrize("source", ["sync", "deadline", "broker", "live"])
def test_old_code_input_record_failed_reading_needs_its_failure(source: str) -> None:
    """A failed reading carries the failure, and only a failed reading does."""
    failed: dict[str, Any] = {f"{source}_reading": EnumAttachReading.FAILED}
    with pytest.raises(ValidationError, match="failure"):
        _request(**failed)
    built = _request(**failed, **{f"{source}_failure": FAILURE})
    assert getattr(built, f"{source}_failure") == FAILURE
    for reading in (EnumAttachReading.ANSWERED, EnumAttachReading.NOT_AVAILABLE):
        with pytest.raises(ValidationError, match="failure"):
            _request(
                **{f"{source}_reading": reading, f"{source}_failure": FAILURE},
            )


def test_old_code_input_record_unanswered_source_carries_no_data() -> None:
    """A source that did not answer has nothing to read."""
    with pytest.raises(ValidationError, match="carries data"):
        _request(live_reading=EnumAttachReading.NOT_AVAILABLE, live_groups=(GROUP,))
    with pytest.raises(ValidationError, match="carries data"):
        _request(
            broker_reading=EnumAttachReading.FAILED,
            broker_failure=FAILURE,
            broker_groups=(ModelBrokerGroup(group_id="g", state="STABLE"),),
        )


def test_old_code_input_record_client_missing_only_when_unavailable() -> None:
    """A missing broker client is a way of not being available."""
    with pytest.raises(ValidationError, match="client"):
        _request(broker_client_missing=True)
    _request(broker_reading=EnumAttachReading.NOT_AVAILABLE, broker_client_missing=True)


def test_old_code_input_record_malformed_entry_needs_an_answered_source() -> None:
    """A malformed entry is part of an answer, so its source has answered."""
    entry = ModelMalformedEntry(
        source=EnumReadingSource.LIVE, index=0, identity=None, detail="not a pair"
    )
    _request(malformed=(entry,))
    with pytest.raises(ValidationError, match="malformed"):
        _request(live_reading=EnumAttachReading.NOT_AVAILABLE, malformed=(entry,))
    with pytest.raises(ValidationError, match="doubled"):
        _request(malformed=(entry, entry))


def test_old_code_input_record_answered_deadline_needs_a_status() -> None:
    """No healthy deadline reading is made up for a source that answered nothing."""
    with pytest.raises(ValidationError, match="deadline status"):
        _request(deadline_reading=EnumAttachReading.ANSWERED)
    _request(
        deadline_reading=EnumAttachReading.ANSWERED,
        malformed=(
            ModelMalformedEntry(
                source=EnumReadingSource.DEADLINE,
                index=0,
                identity=None,
                detail="not a status",
            ),
        ),
    )


@pytest.mark.parametrize("field", ["expected_groups", "live_groups"])
def test_old_code_input_record_doubled_groups_are_refused(field: str) -> None:
    """Expected and live groups are each keyed by topic and base group id."""
    with pytest.raises(ValidationError, match="doubled"):
        _request(**{field: (GROUP, GROUP)})
