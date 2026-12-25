# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The forwarder mirror set equals the cloud provisioned topic set (OMN-17201).

The contract determines mirror membership; the cloud creates the tenant topics
from ``FORWARDER_MIRROR_TOPIC_UNION`` in the cloud provisioner's
``docker/onex-api/topic_constants.py``.

``ONEX_CLOUD_TOPIC_CONSTANTS_PATH`` names that real file; the ``Lab Probe
Windows`` CI job sets it, at the cloud repository sha in
``.github/sibling-pins.yaml``. Without it (a unit split or a local run, which
have no cloud checkout) the contract is compared with the copy below.
Neither source skips. The copy does not show that the cloud provisions a topic;
only the run that reads the real file does (OMN-27599).

The second test compares the resolved transport configuration with the pure
grant derivation. Topic additions there are exercised by the two-version
derivation fixture in node_broker_grant_derive_compute.
"""

import ast
import json
import os
from pathlib import Path

import pytest
import yaml

from omnibase_infra.handlers.handler_broker_grant_derive.handler import (
    HandlerBrokerGrantDerive,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_topic_transform import (
    prefix_topic,
)
from omnibase_infra.runtime.gateway_forwarder import (
    build_gateway_transports,
    load_gateway_forwarder_runtime_config,
)

_PROVISIONER_PATH_ENV = "ONEX_CLOUD_TOPIC_CONSTANTS_PATH"
_UNION_NAME = "FORWARDER_MIRROR_TOPIC_UNION"
_CONTRACT_PATH = (
    Path(__file__).parents[4]
    / "src/omnibase_infra/nodes/node_bus_forwarder_effect/contract.yaml"
)
# Copy of the cloud provisioner union, read only when the real file is not named.
_PROVISIONER_COPY: frozenset[str] = frozenset(
    {
        "onex.cmd.github.webhook-delivery.v1",
        "onex.cmd.omnibase-infra.delegation-inference-request.v1",
        "onex.cmd.omnibase-infra.delegation-request.v1",
        "onex.evt.omnibase-infra.delegation-completed.v1",
        "onex.evt.omnibase-infra.delegation-failed.v1",
        "onex.evt.omnibase-infra.gateway-heartbeat.v1",
        "onex.evt.omnibase-infra.inference-response-failed.v1",
        "onex.evt.omnibase-infra.inference-response.v1",
        "onex.evt.omnibase-infra.llm-call-completed.v1",
        "onex.evt.omniclaude.prompt-submitted.v1",
        "onex.evt.omniclaude.session-ended.v1",
        "onex.evt.omniclaude.session-started.v1",
        "onex.evt.omniclaude.skill-completed.v1",
        "onex.evt.omniclaude.skill-started.v1",
        "onex.evt.omniclaude.tool-executed.v1",
        "onex.evt.omniintelligence.llm-call-completed.v1",
        "onex.evt.omnimarket.delegate-skill-completed.v1",
        "onex.evt.omnimarket.delegate-skill-failed.v1",
        "onex.evt.omnimarket.tool-output-captured.v1",
    }
)


def _union_from_source(path: Path) -> frozenset[str]:
    """Read the literal ``frozenset({...})`` union without importing the module."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == _UNION_NAME
            and isinstance(node.value, ast.Call)
        ):
            return frozenset(ast.literal_eval(node.value.args[0]))
    raise AssertionError(f"{path} declares no literal {_UNION_NAME}")


@pytest.mark.unit
def test_mirror_topics_equal_the_cloud_provisioned_set() -> None:
    """A topic on one side only fails here, in either direction."""
    contract = yaml.safe_load(_CONTRACT_PATH.read_text(encoding="utf-8"))
    mirror = contract["config"]["gateway_forwarder"]["mirror_topics"]
    mirrored = frozenset(mirror["inbound"]) | frozenset(mirror["outbound"])
    real = os.environ.get(_PROVISIONER_PATH_ENV)
    provisioned = _union_from_source(Path(real)) if real else _PROVISIONER_COPY
    source = real or "the copy in this test"
    unprovisioned = sorted(mirrored - provisioned)
    unmirrored = sorted(provisioned - mirrored)
    assert not unprovisioned and not unmirrored, (
        f"forwarder mirror_topics differ from {source}. "
        f"Mirrored, not provisioned: {unprovisioned}. "
        f"Provisioned, not mirrored: {unmirrored}. "
        f"The other half is {_UNION_NAME} and DEFAULT_TENANT_CANONICAL_TOPICS in "
        "the cloud provisioner, docker/onex-api/topic_constants.py."
    )


_RECORDING = (
    "tests/unit/nodes/node_bus_forwarder_effect/"
    "recorded_provisioner_union_omn27599.json"
)


@pytest.fixture
def recorded_response() -> dict[str, str]:
    recording: dict[str, str] = json.loads(
        (Path(__file__).parents[4] / _RECORDING).read_text(encoding="utf-8")
    )
    return recording


@pytest.mark.unit
@pytest.mark.live_contact(
    "tests/unit/nodes/node_bus_forwarder_effect/recorded_provisioner_union_omn27599.json"
)
def test_parser_reads_the_recorded_provisioner_file(
    recorded_response: dict[str, str], tmp_path: Path
) -> None:
    """The recording predates the provisioning half: no failed-inference topic."""
    real = tmp_path / "topic_constants.py"
    real.write_text(recorded_response["source_text"], encoding="utf-8")
    union = _union_from_source(real)
    assert len(union) == 18
    assert "onex.evt.omnibase-infra.inference-response.v1" in union
    assert "onex.evt.omnibase-infra.inference-response-failed.v1" not in union


@pytest.mark.unit
def test_ci_compares_with_the_real_provisioner_file() -> None:
    """Without this step every run reads the copy, and nothing reads the cloud."""
    workflow = yaml.safe_load(
        (Path(__file__).parents[4] / ".github/workflows/ci.yml").read_text(
            encoding="utf-8"
        )
    )
    steps = workflow["jobs"]["lab-probe-windows"]["steps"]
    step = next(s for s in steps if _PROVISIONER_PATH_ENV in s.get("run", ""))
    assert Path(__file__).name in step["run"]
    provisioner = "docker/onex-api/topic_constants.py"
    assert provisioner in step["run"]
    assert any(
        provisioner in s.get("with", {}).get("sparse-checkout", "") for s in steps
    )


@pytest.mark.unit
def test_cloud_provisioning_is_exactly_the_resolved_contract(
    tmp_path, monkeypatch
) -> None:
    """Every mirrored physical topic has exactly the configured operations."""
    monkeypatch.delenv("KAFKA_TOPIC_NAMESPACE", raising=False)
    root = Path(__file__).parents[4]
    credentials = tmp_path / "credentials.yaml"
    credentials.write_text(
        "lane.dev.kafka.scram:\n  username: fixture\n  password: fixture-not-a-secret\n"
    )
    config = load_gateway_forwarder_runtime_config(
        root / "docker/gateway/beta-gateway-canary.yaml",
        broker_ref_map_path=root
        / "tests/fixtures/gateway/beta-gateway-canary-broker-ref-map.yaml",
        lane_credential_map_path=credentials,
    )
    resolved, transports = build_gateway_transports(config)
    derived = HandlerBrokerGrantDerive().handle(resolved)
    cloud = config.forwarder.cloud_bus.cloud_broker_ref
    slug = config.forwarder.tenant_identity.tenant_slug
    inbound = {prefix_topic(slug, t) for t in config.forwarder.declared_inbound_topics}
    outbound = {
        prefix_topic(slug, t) for t in config.forwarder.declared_outbound_topics
    }
    grants = {
        (g.resource, g.operation)
        for g in derived.grants
        if g.broker == cloud and g.resource_type == "TOPIC"
    }
    assert grants == (
        {(topic, "READ") for topic in inbound}
        | {(topic, "WRITE") for topic in outbound}
        | {(topic, "DESCRIBE") for topic in inbound | outbound}
    )
    assert set(transports["cloud"]._physical_topics) == inbound
    group_grants = {
        (g.resource, g.operation)
        for g in derived.grants
        if g.broker == cloud and g.resource_type == "GROUP"
    }
    assert group_grants == {(transports["cloud"]._group, "READ")}
