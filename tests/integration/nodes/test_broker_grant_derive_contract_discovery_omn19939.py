# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Entry-point discovery derives grants for the shipped gateway (AC1 and AC4)."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
import yaml

from omnibase_core.models.event_bus.model_bus_group_describe import (
    ModelBusGroupDescribe,
)
from omnibase_infra.runtime import gateway_forwarder
from omnibase_infra.runtime.auto_wiring.discovery import discover_contracts
from scripts import lab_principal_issuer
from tests.unit.nodes.node_broker_grant_derive_compute.test_broker_grant_derivation import (
    grant_keys,
    shipped_config,
)

pytestmark = [pytest.mark.integration]


def test_discovered_contract_derives_gateway_grants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Discover and execute the real handler, granting inspection only on request."""
    monkeypatch.delenv("KAFKA_TOPIC_NAMESPACE", raising=False)
    monkeypatch.setenv("ONEX_ACTIVE_RUNTIME_PACKAGES", "omnibase-infra")
    node_name = "node_broker_grant_derive_compute"
    manifest = discover_contracts()
    assert not [e for e in manifest.errors if e.entry_point_name == node_name]
    discovered = [c for c in manifest.contracts if c.entry_point_name == node_name]
    assert len(discovered) == 1
    contract = discovered[0]
    assert contract.name == node_name
    assert contract.package_name == "omnibase_infra"
    assert contract.contract_path.resolve() == (
        Path(__file__).resolve().parents[3]
        / "src/omnibase_infra/nodes"
        / node_name
        / "contract.yaml"
    )
    assert contract.handler_routing is not None
    route = contract.handler_routing.handlers[0]
    assert route.operation == "broker.grant.derive"
    handler_class = getattr(
        importlib.import_module(route.handler.module), route.handler.name
    )
    raw_contract = yaml.safe_load(contract.contract_path.read_text())
    input_ref = raw_contract["input_model"]
    input_class = getattr(
        importlib.import_module(input_ref["module"]), input_ref["name"]
    )

    config = shipped_config(tmp_path)
    resolved, _ = gateway_forwarder.build_gateway_transports(config)
    request = input_class.model_validate_json(resolved.model_dump_json())
    handler = handler_class()
    result = handler.handle(request)
    grants = {
        (g.broker, g.resource_type, g.resource, g.operation) for g in result.grants
    }
    assert grants == grant_keys(resolved)
    assert result.principal == config.forwarder.tenant_identity.principal_id
    assert config.forwarder.cloud_bus is not None
    cloud = config.forwarder.cloud_bus.cloud_broker_ref
    slug = config.forwarder.tenant_identity.tenant_slug
    webhook = f"tenant-{slug}.onex.cmd.github.webhook-delivery.v1"
    inbound = f"tenant-{slug}-gateway-forwarder-inbound"
    outbound = f"tenant-{slug}-gateway-forwarder-outbound"
    assert (cloud, "TOPIC", webhook, "READ") in grants
    assert (cloud, "TOPIC", webhook, "DESCRIBE") in grants
    assert (cloud, "GROUP", inbound, "READ") in grants
    assert not any(g[1] == "GROUP" and g[3] == "DESCRIBE" for g in grants)

    inspected = resolved.model_copy(
        update={
            "described_groups": (
                ModelBusGroupDescribe(broker=cloud, group=inbound),
                ModelBusGroupDescribe(broker="local", group=outbound),
            )
        }
    )
    inspected_result = handler.handle(
        input_class.model_validate_json(inspected.model_dump_json())
    )
    inspected_grants = {
        (g.broker, g.resource_type, g.resource, g.operation)
        for g in inspected_result.grants
    }
    expected_inspection = {
        (cloud, "GROUP", inbound, "DESCRIBE"),
        ("local", "GROUP", outbound, "DESCRIBE"),
    }
    assert inspected_grants == grants | expected_inspection
    assert {
        g for g in inspected_grants if g[1] == "GROUP" and g[3] == "DESCRIBE"
    } == expected_inspection


def test_discovered_derivation_feeds_the_developer_principal_issuer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pass discovered node output through the issuer's shipped file interface."""
    monkeypatch.setenv("ONEX_ACTIVE_RUNTIME_PACKAGES", "omnibase-infra")
    root = Path(__file__).resolve().parents[3]
    manifest = discover_contracts()
    discovered = [
        c
        for c in manifest.contracts
        if c.entry_point_name == "node_broker_grant_derive_compute"
    ]
    assert len(discovered) == 1
    contract = discovered[0]
    assert contract.handler_routing is not None
    route = contract.handler_routing.handlers[0]
    handler_class = getattr(
        importlib.import_module(route.handler.module), route.handler.name
    )
    input_ref = yaml.safe_load(contract.contract_path.read_text())["input_model"]
    input_class = getattr(
        importlib.import_module(input_ref["module"]), input_ref["name"]
    )
    bindings = yaml.safe_load(
        (root / "deploy/lab/developer-principal-bindings.yaml").read_text()
    )
    result = handler_class().handle(input_class.model_validate(bindings))
    policy_path = root / "deploy/lab/developer-principal-grants.yaml"
    policy = yaml.safe_load(policy_path.read_text())
    assert "grants" not in policy
    (tmp_path / policy["grants_from"]).write_text(result.model_dump_json())
    scoped_bindings = yaml.safe_load(
        (root / "deploy/lab/h105-scm-pr-create-bindings.yaml").read_text()
    )
    scoped_result = handler_class().handle(input_class.model_validate(scoped_bindings))
    scoped_source = policy["principal_grants_from"][scoped_result.principal]
    (tmp_path / scoped_source).write_text(scoped_result.model_dump_json())
    machine_source = policy["machine_grants_from"]
    (tmp_path / machine_source).write_bytes(
        (root / "deploy/lab" / machine_source).read_bytes()
    )
    local_policy = tmp_path / policy_path.name
    local_policy.write_text(policy_path.read_text())

    declaration = lab_principal_issuer.load_declaration(local_policy)
    principal = "dev-integration-laptop"
    rows = lab_principal_issuer.expected_acl_rows(declaration, principal)
    expected = {
        lab_principal_issuer.AclRow(
            resource=g.resource_type.lower(),
            name=g.resource.replace("{principal}", principal),
            pattern=g.pattern.lower(),
            operation=g.operation.lower(),
        )
        for g in result.grants
    }
    assert rows == expected
    # OMN-17427: 73 before the hook edge, plus WRITE and DESCRIBE on its 29 topics.
    # OMN-19983: plus the laptop lane mirror's 4 rows.
    # OMN-21099: plus the compaction replies' 8 rows and the request topic's 2.
    # OMN-21339: plus the work-ledger query path's 6 rows.
    # OMN-22103: plus READ and DESCRIBE on the three per-principal reply topics.
    # OMN-23395: plus READ, WRITE and DESCRIBE on the two landing decision topics
    # and READ and DESCRIBE on the two chain group prefixes.
    # OMN-23410: plus WRITE and DESCRIBE on the ticket node's request, READ and DESCRIBE on its two terminals.
    # OMN-23402: plus READ, WRITE and DESCRIBE on the two floor snapshot topics
    # and READ and DESCRIBE on the projection read group prefix.
    # OMN-23459: plus READ, WRITE and DESCRIBE on the landing decision failure terminal.
    # OMN-23471: plus WRITE and DESCRIBE on the floor task ticket command topic, READ and
    # DESCRIBE on its completed terminal, and READ and DESCRIBE on the run-node group prefix.
    # OMN-23458: plus READ, WRITE and DESCRIBE on the landing snapshot record topic, WRITE and
    # DESCRIBE on its failure topic, and READ and DESCRIBE on the two snapshot group prefixes.
    # OMN-23418: plus READ on the work-ledger query command topic.
    # OMN-23458: plus WRITE and DESCRIBE on the tick orchestrator's compared and compare-failed topics.
    # OMN-26302: plus WRITE and DESCRIBE on the host job claim run topic.
    # OMN-26609: plus WRITE and DESCRIBE on the work-ledger point query request topic.
    # OMN-27556: plus WRITE and DESCRIBE on the lane work ingress topic, READ and DESCRIBE on its three result topics.
    assert len(rows) == 230
    assert any(row.resource == "group" and row.pattern == "prefixed" for row in rows)
    assert {row.operation for row in rows if row.name == "*"} == {"describe"}
    scoped_expected = {
        lab_principal_issuer.AclRow(
            resource=g.resource_type.lower(),
            name=g.resource.replace("{principal}", scoped_result.principal),
            pattern=g.pattern.lower(),
            operation=g.operation.lower(),
        )
        for g in (*result.grants, *scoped_result.grants)
    }
    assert (
        lab_principal_issuer.expected_acl_rows(declaration, scoped_result.principal)
        == scoped_expected
    )
    assert len(scoped_expected) == len(rows) + 6
