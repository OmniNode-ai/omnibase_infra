# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-17427 L16: a deployment overlay selects the ledger command set end to end.

The shipped forwarder contract names ``ledger_command`` and ``ledger_receipt``
topic sets and marks the command set as tenant-published. This drives the real
loader (shipped contract plus a deployment overlay) into a real
``NodeLaneMirror`` and reads where it would write: the command under the runtime
tenant's physical topic, the receipts byte for byte.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast
from uuid import UUID

import pytest
import yaml

from omnibase_infra.idempotency import StoreIdempotencyInmemory
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_delivery import (
    ProtocolGatewayConsumer,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_forwarder import (
    ProtocolGatewayPublisher,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_topic_transform import (
    resolve_physical_topic,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_lane_mirror import (
    NodeLaneMirror,
)
from omnibase_infra.runtime import gateway_forwarder

pytestmark = pytest.mark.integration

_COMMAND = (
    "onex.cmd.omnimarket.work-ledger-append-requested.v1"  # onex-topic-allow: OMN-17427
)
_RECEIPT = (
    "onex.evt.omnimarket.work-ledger-append-completed.v1"  # onex-topic-allow: OMN-17427
)
_TENANT_SLUG = "ledger-writer-runtime"
_SOURCE_LANE = "lane-src"
_MIRROR_LANE = "lane-a"


def _bus(address: str, *, environment: str) -> dict[str, Any]:
    return {
        "bootstrap_servers": address,
        "environment": environment,
        "enable_auto_commit": False,
        "auto_offset_reset": "earliest",
    }


def _overlay(tmp_path: Path, topic_sets: list[str]) -> Path:
    overlay = {
        "forwarder": {
            "tenant_identity": {
                "tenant_id": str(UUID("79afa726-3852-464f-b7a4-d4b8b9c75ee7")),
                "tenant_slug": _TENANT_SLUG,
                "principal_id": "t-79afa7263852464fb7a4d4b8b9c75ee7",
            },
            "local_transport_flavor": "containerized",
            "dedupe_store_path": str(tmp_path / "mirror.sqlite3"),
            "lane_mirror_set": "node_bus_forwarder_effect",
            "lane_mirror_binding": {
                "source_lane": _SOURCE_LANE,
                "mirror_lanes": [_MIRROR_LANE],
                "declared_lanes": [_SOURCE_LANE, _MIRROR_LANE],
                "topic_sets": topic_sets,
            },
        },
        "lane_mirror_source_bus": _bus("source.invalid:9092", environment="src"),
        "lane_mirror_buses": {
            _MIRROR_LANE: _bus("dest.invalid:9092", environment="dst"),
        },
    }
    path = tmp_path / "ledger-overlay.yaml"
    path.write_text(yaml.safe_dump(overlay), encoding="utf-8")
    return path


def _mirror(tmp_path: Path, topic_sets: list[str]) -> NodeLaneMirror:
    config = gateway_forwarder.load_gateway_forwarder_runtime_config(
        _overlay(tmp_path, topic_sets), broker_ref_map_path=None
    )
    lane_mirror = config.forwarder.lane_mirror
    assert lane_mirror is not None
    return NodeLaneMirror(
        config=lane_mirror,
        source_consumer=cast("ProtocolGatewayConsumer", object()),
        mirror_producers={_MIRROR_LANE: cast("ProtocolGatewayPublisher", object())},
        idempotency_store=StoreIdempotencyInmemory(),
        tenant_slug=_TENANT_SLUG,
    )


def test_overlay_selecting_the_command_set_publishes_it_under_the_tenant_topic(
    tmp_path: Path,
) -> None:
    mirror = _mirror(tmp_path, ["ledger_command"])

    destination = mirror.destination_topic(_COMMAND)

    assert destination == resolve_physical_topic(_COMMAND, tenant_slug=_TENANT_SLUG)
    assert destination != _COMMAND


def test_overlay_selecting_the_receipt_set_keeps_the_canonical_topics(
    tmp_path: Path,
) -> None:
    mirror = _mirror(tmp_path, ["ledger_receipt"])

    assert mirror.destination_topic(_RECEIPT) == resolve_physical_topic(
        _RECEIPT, tenant_slug=None
    )
