# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-22392: reconcile the recorded census and pin boot-stable instance IDs.

The dominant CI-broker producer is the per-call lab work client in omnimarket.
The census records zero consumers, independently of partition assignments.
The one producer of a listed group that lives in this repository is the gateway
canary probe, which is run here against an in-memory broker.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import TypedDict, cast

import pytest
import yaml
from aiokafka.structs import ConsumerRecord, RecordMetadata, TopicPartition

from omnibase_infra.event_bus import kafka_transport
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from omnibase_infra.models import ModelNodeIdentity
from omnibase_infra.nodes.node_bus_forwarder_effect.models import (
    ModelGatewayCanaryConfig,
)
from omnibase_infra.runtime import gateway_canary_probe
from omnibase_infra.utils import apply_instance_discriminator, compute_consumer_group_id

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CENSUS_PATH = (
    _REPO_ROOT / "tests/fixtures/omn22392/consumer_group_census_2026-11-03.json"
)


class _BusCensus(TypedDict):
    groups_total: int
    zero_consumer_total: int
    zero_consumer_by_template: dict[str, int]
    instance_ids_in_names: dict[str, int]


class _Census(TypedDict):
    buses: dict[str, _BusCensus]


@pytest.fixture(scope="module")
def census() -> dict[str, _BusCensus]:
    """Load the scrubbed, offline census relative to this test file."""
    document = cast("_Census", json.loads(_CENSUS_PATH.read_text(encoding="utf-8")))
    return document["buses"]


def _per_call(template: str) -> bool:
    """Detect ephemeral IDs in the group name, excluding the topic scope."""
    group_name = template.partition(".__t.")[0]
    return any(
        placeholder in group_name
        for placeholder in ("{hex8}", "{hex12}", "{hex32}", "{uuid}")
    )


def _environment_instance_ids(environment: object) -> Iterator[str]:
    """Read instance declarations from either compose environment syntax."""
    if isinstance(environment, Mapping):
        if "KAFKA_INSTANCE_ID" in environment:
            value = environment["KAFKA_INSTANCE_ID"]
            assert isinstance(value, str), f"Non-string KAFKA_INSTANCE_ID: {value!r}"
            yield value
    elif isinstance(environment, list):
        for entry in environment:
            if isinstance(entry, str):
                key, _, value = entry.partition("=")
                if key == "KAFKA_INSTANCE_ID":
                    yield value


def _declared_instance_ids(path: Path) -> Iterator[str]:
    """Read compose service environments and catalog environment mappings."""
    source = path.read_text(encoding="utf-8")
    # Compose merge tags are irrelevant when inspecting declarations in one file.
    # Strip those tags so PyYAML's safe loader can read the underlying values.
    source = re.sub(r"(?m)^(\s*[\w-]+:[ \t]*)!(?:override|reset)\b", r"\1", source)
    document: object = yaml.safe_load(source)
    if not isinstance(document, Mapping):
        return
    services = document.get("services")
    if isinstance(services, Mapping):
        for service in services.values():
            if isinstance(service, Mapping):
                yield from _environment_instance_ids(service.get("environment"))
    for key in ("hardcoded_env", "operational_defaults"):
        yield from _environment_instance_ids(document.get(key))


def test_census_counts_reconcile(census: dict[str, _BusCensus]) -> None:
    for bus, counts in census.items():
        assert (
            sum(counts["zero_consumer_by_template"].values())
            == counts["zero_consumer_total"]
        ), bus
        assert counts["zero_consumer_total"] <= counts["groups_total"], bus


def test_ci_zero_consumer_groups_are_per_call_client_groups(
    census: dict[str, _BusCensus],
) -> None:
    counts = census["ci"]
    per_call = {
        template: count
        for template, count in counts["zero_consumer_by_template"].items()
        if _per_call(template)
    }
    assert sum(per_call.values()) > 0.99 * counts["zero_consumer_total"]
    for template in per_call:
        assert template.startswith("local.omnimarket.lab_work_client.consume.v1."), (
            template
        )


def test_no_zero_consumer_group_carries_an_instance_discriminator(
    census: dict[str, _BusCensus],
) -> None:
    for bus, counts in census.items():
        for template in counts["zero_consumer_by_template"]:
            assert ".__i." not in template, (bus, template)
    assert sum(census["dev"]["instance_ids_in_names"].values()) > 100


def test_dev_instance_ids_are_declared_literals(census: dict[str, _BusCensus]) -> None:
    declared = set(
        _declared_instance_ids(_REPO_ROOT / "docker/docker-compose.infra.yml")
    )
    assert declared
    assert set(census["dev"]["instance_ids_in_names"]) <= declared


def test_every_declared_instance_id_is_a_boot_stable_literal() -> None:
    paths = sorted(_REPO_ROOT.glob("docker/docker-compose*.yml")) + sorted(
        _REPO_ROOT.glob("docker/catalog/services/*.yaml")
    )
    checked = 0
    for path in paths:
        for instance_id in _declared_instance_ids(path):
            assert re.fullmatch(r"[a-z][a-z0-9-]*", instance_id), (path, instance_id)
            checked += 1
    assert checked >= 10


def test_instance_discriminator_is_deterministic_across_boots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identity = ModelNodeIdentity(
        env="local", service="runtime_config", node_name="node_x", version="v1"
    )
    monkeypatch.setenv("HOSTNAME", "container-first-boot")
    first = apply_instance_discriminator(
        compute_consumer_group_id(identity), "runtime-main"
    )
    monkeypatch.setenv("HOSTNAME", "container-second-boot")
    second = apply_instance_discriminator(
        compute_consumer_group_id(identity), "runtime-main"
    )
    assert first == second
    assert first.endswith(".__i.runtime-main")


def test_per_call_detector_flags_the_producer_and_passes_infra_names() -> None:
    assert _per_call(
        "local.omnimarket.lab_work_client.consume.v1.{hex12}.t.__t.{topic}"
    )
    assert not _per_call(
        "local.runtime_config.node_x.consume.v1.__i.runtime-main.__t.{topic}"
    )


_CANARY_PREFIX = "gateway-canary-probe-"


class _FakeBroker:
    """One-partition topics plus the group names consumers have joined.

    A joined group stays listed after its member leaves, as on a real broker.
    """

    def __init__(self) -> None:
        self.logs: dict[str, list[tuple[bytes, list[tuple[str, bytes]]]]] = {}
        self.groups: list[str] = []

    def producer(self, **_: object) -> _FakeProducer:
        return _FakeProducer(self)

    def consumer(
        self, *topics: str, group_id: str | None, **_: object
    ) -> _FakeConsumer:
        if group_id is not None:
            self.groups.append(group_id)
        return _FakeConsumer(self, topics)


class _FakeProducer:
    def __init__(self, broker: _FakeBroker) -> None:
        self._broker = broker

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    async def send_and_wait(
        self,
        topic: str,
        *,
        value: bytes,
        key: bytes | None = None,
        headers: list[tuple[str, bytes]] | None = None,
    ) -> RecordMetadata:
        log = self._broker.logs.setdefault(topic, [])
        log.append((value, headers or []))
        tp = TopicPartition(topic, 0)
        return RecordMetadata(topic, 0, tp, len(log) - 1, None, 0, 0)


class _FakeConsumer:
    """Reads from the log end it saw at start (``auto_offset_reset="latest"``)."""

    def __init__(self, broker: _FakeBroker, topics: tuple[str, ...]) -> None:
        self._broker = broker
        self._positions = {TopicPartition(topic, 0): 0 for topic in topics}

    async def start(self) -> None:
        for tp in self._positions:
            self._positions[tp] = len(self._broker.logs.get(tp.topic, []))

    async def stop(self) -> None:
        return None

    def assignment(self) -> set[TopicPartition]:
        return set(self._positions)

    async def position(self, tp: TopicPartition) -> int:
        return self._positions[tp]

    async def getmany(
        self, *, timeout_ms: int, max_records: int
    ) -> dict[TopicPartition, list[ConsumerRecord[bytes, bytes]]]:
        batches: dict[TopicPartition, list[ConsumerRecord[bytes, bytes]]] = {}
        for tp, start in self._positions.items():
            log = self._broker.logs.get(tp.topic, [])
            records = [
                ConsumerRecord(
                    topic=tp.topic,
                    partition=0,
                    offset=offset,
                    timestamp=0,
                    timestamp_type=0,
                    key=None,
                    value=value,
                    checksum=None,
                    serialized_key_size=-1,
                    serialized_value_size=len(value),
                    headers=headers,
                )
                for offset, (value, headers) in enumerate(log[start:], start)
            ]
            if records:
                batches[tp] = records[:max_records]
                self._positions[tp] = start + len(batches[tp])
        return batches


@pytest.mark.asyncio
async def test_gateway_canary_probe_adds_no_listed_zero_consumer_group(
    census: dict[str, _BusCensus], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Probe runs leave no group of the shape the dev listing recorded."""
    listed = {
        template
        for template in census["dev"]["zero_consumer_by_template"]
        if template.startswith(_CANARY_PREFIX)
    }
    assert listed, "the recorded listing carries the canary probe's groups"

    broker = _FakeBroker()
    monkeypatch.setattr(kafka_transport, "AIOKafkaProducer", broker.producer)
    monkeypatch.setattr(kafka_transport, "AIOKafkaConsumer", broker.consumer)

    async def _topic_is_provisioned(*_: object, **__: object) -> None:
        return None

    monkeypatch.setattr(
        gateway_canary_probe, "_ensure_topic_exists", _topic_is_provisioned
    )
    canary = ModelGatewayCanaryConfig(
        topic="onex.evt.omnibase-infra.gateway-canary.v1",  # onex-topic-allow: OMN-22392
        cadence_seconds=60,
        produce_deadline_seconds=2,
        readback_deadline_seconds=2,
    )

    for _run in range(2):
        result = await gateway_canary_probe.check_canary_leg(
            leg="local",
            bus_config=ModelKafkaEventBusConfig.default(),
            topic=canary.topic,
            canary=canary,
        )
        assert result.passed, result.detail

    added = [re.sub(r"[0-9a-f]{32}", "{hex32}", group) for group in broker.groups]
    assert not listed.intersection(added), added
    assert broker.groups == []
