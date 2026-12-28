# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28647: the input record of the attach verdict refuses inconsistent sources."""

from __future__ import annotations

from typing import Any
from uuid import UUID

import pytest
from pydantic import ValidationError

from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from omnibase_infra.utils import apply_instance_discriminator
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


@pytest.mark.parametrize(
    ("groups", "words"),
    [
        (
            (GROUP.model_copy(update={"effective_group_id": "base"}),),
            "base id in the place of the effective id",
        ),
        (
            (GROUP, GROUP.model_copy(update={"base_group_id": "other"})),
            "one effective id used by two expected groups",
        ),
    ],
)
def test_old_code_input_record_refuses_an_expected_group_nothing_derives(
    groups: tuple[ModelExpectedGroup, ...], words: str
) -> None:
    """The derivation suffixes each expected id with its topic, so neither exists."""
    with pytest.raises(ValidationError, match=words):
        _request(expected_groups=groups)


def test_old_code_input_record_accepts_what_a_live_registry_can_hold() -> None:
    """A live id may be the base id, differ from the expected one or be shared."""
    plain = GROUP.model_copy(update={"effective_group_id": "base"})
    other = GROUP.model_copy(update={"base_group_id": "other"})
    _request(live_groups=(plain,), expected_groups=(GROUP,))
    _request(live_groups=(GROUP, other))
    _request(
        live_groups=(GROUP.model_copy(update={"effective_group_id": "ns.base"}),),
        expected_groups=(GROUP,),
    )
    built = _request(
        sync_reading=EnumAttachReading.FAILED,
        sync_failure=ModelAttachReadFailure(error_type="TimeoutError", error_text=""),
    )
    assert built.sync_failure is not None
    assert built.sync_failure.error_text == ""


async def _ignore(message: object) -> None:
    """A subscriber that does nothing."""


@pytest.mark.asyncio
async def test_old_code_input_record_in_memory_bus_names_a_group_by_its_base_id() -> (
    None
):
    """The in-memory bus lists the base id as the effective one, on every topic."""
    bus = EventBusInmemory(environment="local", group="checks")
    await bus.start()
    try:
        for topic in ("topic-a", "topic-b"):
            await bus.subscribe(topic, group_id="base", on_message=_ignore)
        assert bus.get_consumer_groups() == {
            ("topic-a", "base"): "base",
            ("topic-b", "base"): "base",
        }
    finally:
        await bus.close()


def test_old_code_input_record_kafka_bus_ids_can_be_shared_or_shortened() -> None:
    """Two keys can resolve to one live id, and a long id is not the derived one."""
    bus = EventBusKafka(
        config=ModelKafkaEventBusConfig(
            bootstrap_servers="broker.invalid:9092", instance_id="inst-1"
        )
    )

    def resolve(group_id: str) -> str:
        return bus._resolve_effective_group_id(
            group_id, "topic-a", UUID(int=0), ("topic-a", group_id)
        )

    assert resolve("base") == resolve("base.__t.topic-a")
    long_id = "b" * 260
    derived = f"{apply_instance_discriminator(long_id[:200], 'inst-1')}.__t.topic-a"
    assert resolve(long_id[:200]) == derived
    assert len(resolve(long_id)) <= 255
    assert not resolve(long_id).startswith(long_id)


def test_old_code_input_record_a_real_exception_can_carry_no_text() -> None:
    """The failure detail is built from ``str`` of the exception."""
    assert str(TimeoutError()) == ""
