# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-25856 AC17 on the boot attach path, with a store found by entry point.

A ``store_*`` backend is installed as a distribution on ``sys.path`` and discovered
through ``onex.backends`` as a deployed one is. The kernel's two steps run unpatched
for the store: wire the manifest, then attach its consumers.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.event_bus.model_contract_attach_result import (
    ModelContractAttachResult,
)
from omnibase_infra.runtime.auto_wiring.handler_wiring import (
    subscribe_wired_contract_topics,
    wire_from_manifest,
)
from omnibase_infra.runtime.auto_wiring.models.model_auto_wiring_manifest import (
    ModelAutoWiringManifest,
)
from omnibase_infra.runtime.auto_wiring.models.model_contract_version import (
    ModelContractVersion,
)
from omnibase_infra.runtime.auto_wiring.models.model_discovered_contract import (
    ModelDiscoveredContract,
)
from omnibase_infra.runtime.auto_wiring.models.model_event_bus_wiring import (
    ModelEventBusWiring,
)
from omnibase_infra.runtime.auto_wiring.models.model_handler_ref import ModelHandlerRef
from omnibase_infra.runtime.auto_wiring.models.model_handler_routing import (
    ModelHandlerRouting,
)
from omnibase_infra.runtime.auto_wiring.models.model_handler_routing_entry import (
    ModelHandlerRoutingEntry,
)
from omnibase_infra.runtime.message_dispatch_engine import MessageDispatchEngine

pytestmark = pytest.mark.integration

NODE = "node_omn25856_attach_effect"
SUBSCRIBE_TOPIC = "onex.cmd.omnibase-infra.delegation-inference-request.v1"
PUBLISH_TOPIC = "onex.evt.omnibase-infra.inference-response.v1"
PLUGIN = "omn25856_store_plugin"
PLUGIN_SOURCE = """
import json
from pathlib import Path
from types import SimpleNamespace


class Store:
    def __init__(self, path):
        self.path = Path(path)

    async def read_current(self, overlay_id):
        records = json.loads(self.path.read_text(encoding="utf-8"))
        return records.get(overlay_id)


class Backend:
    spec = SimpleNamespace(
        kind="store_omn25856", inputs=("ONEX_SETTINGS_STORE_ADDRESS",), secrets=()
    )

    def build(self, inputs, secrets):
        return Store(inputs["ONEX_SETTINGS_STORE_ADDRESS"])
"""


class _Handler:
    async def handle(self, request: object) -> object:
        return request


@pytest.fixture
def records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Install the backend distribution and name its store in the environment."""
    site = tmp_path / "site"
    dist_info = site / f"{PLUGIN}-1.0.dist-info"
    dist_info.mkdir(parents=True)
    (site / f"{PLUGIN}.py").write_text(PLUGIN_SOURCE, encoding="utf-8")
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {PLUGIN}\nVersion: 1.0\n", encoding="utf-8"
    )
    (dist_info / "entry_points.txt").write_text(
        f"[onex.backends]\nstore_omn25856 = {PLUGIN}:Backend\n", encoding="utf-8"
    )
    path = tmp_path / "records.json"
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.delitem(sys.modules, PLUGIN, raising=False)
    importlib.invalidate_caches()
    monkeypatch.setenv("ONEX_SETTINGS_STORE_KIND", "store_omn25856")
    monkeypatch.setenv("ONEX_SETTINGS_STORE_ADDRESS", str(path))
    return path


async def _boot(tmp_path: Path, bus: EventBusInmemory) -> ModelContractAttachResult:
    contract_path = tmp_path / "contract.yaml"
    contract_path.write_text(
        f"""
name: {NODE}
node_type: EFFECT_GENERIC
contract_version: 1.0.0
description: fixture
event_bus:
  subscribe_topics:
    - {SUBSCRIBE_TOPIC}
  publish_topics:
    - {PUBLISH_TOPIC}
""",
        encoding="utf-8",
    )
    manifest = ModelAutoWiringManifest(
        contracts=(
            ModelDiscoveredContract(
                name=NODE,
                node_type="EFFECT_GENERIC",
                contract_version=ModelContractVersion(major=1, minor=0, patch=0),
                contract_path=contract_path,
                entry_point_name=NODE,
                package_name="omnibase_infra",
                event_bus=ModelEventBusWiring(
                    subscribe_topics=(SUBSCRIBE_TOPIC,),
                    publish_topics=(PUBLISH_TOPIC,),
                ),
                handler_routing=ModelHandlerRouting(
                    routing_strategy="payload_type_match",
                    handlers=(
                        ModelHandlerRoutingEntry(
                            handler=ModelHandlerRef(name="_Handler", module=__name__),
                            event_model=None,
                        ),
                    ),
                ),
            ),
        )
    )
    engine = MessageDispatchEngine()
    with patch(
        "omnibase_infra.runtime.auto_wiring.handler_wiring._import_handler_class",
        return_value=_Handler,
    ):
        report = await wire_from_manifest(
            manifest,
            engine,
            event_bus=bus,
            environment="local",
            subscribe_immediately=False,
        )
    engine.freeze()
    attached: list[ModelContractAttachResult] = []
    await subscribe_wired_contract_topics(
        manifest,
        report,
        engine,
        bus,
        environment="local",
        attach_results_out=attached,
    )
    assert len(attached) == 1
    return attached[0]


@pytest.mark.asyncio
async def test_the_attached_consumer_runs_under_the_stored_bound(
    tmp_path: Path, records: Path
) -> None:
    records.write_text(
        json.dumps(
            {
                "runtime_consume_concurrency": {
                    "document": {NODE: {"max_in_flight_records": 4}}
                }
            }
        ),
        encoding="utf-8",
    )
    bus = EventBusInmemory(environment="test", group="omn25856-attach")
    await bus.start()

    result = await _boot(tmp_path, bus)

    assert result.status.value == "attached"
    assert [
        (topic, bound) for (topic, _), bound in bus.consume_concurrency.items()
    ] == [(SUBSCRIBE_TOPIC, 4)]
    await bus.close()


@pytest.mark.asyncio
async def test_an_unreadable_store_still_attaches_the_consumer(
    tmp_path: Path, records: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # No records file: the store is declared and cannot be read (AC18).
    bus = EventBusInmemory(environment="test", group="omn25856-attach-unread")
    await bus.start()

    result = await _boot(tmp_path, bus)

    assert result.status.value == "attached"
    assert "ConsumeConcurrencyStoreError" in caplog.text
    assert bus.consume_concurrency == {}
    await bus.close()
