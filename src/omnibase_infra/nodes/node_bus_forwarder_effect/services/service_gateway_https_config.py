# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Resolve both HTTPS legs of a deployment from the node contract.

The contract owns the route refs and the bounds; the deployment opts in by naming
the contract; the addresses come from the operator's mounted ref map. Nothing
here opens a connection or reads a credential.
"""

from __future__ import annotations

from pathlib import Path

import yaml

GATEWAY_CONTRACT_NAME = "node_bus_forwarder_effect"


def load_gateway_forwarder_config_block(
    contract_path: Path, selector: object
) -> dict[str, object]:
    """Read and validate ``config.gateway_forwarder`` from the node contract."""
    contract_object: object = yaml.safe_load(contract_path.read_text(encoding="utf-8"))
    if not isinstance(contract_object, dict):
        raise ValueError("gateway node contract must be a YAML mapping")
    contract: dict[str, object] = {
        str(key): value for key, value in contract_object.items()
    }
    if contract.get("contract_name") != selector:
        raise ValueError("gateway node contract does not match mirror_topic_set")
    contract_config = contract.get("config")
    if not isinstance(contract_config, dict):
        raise ValueError("gateway node contract is missing config")
    gateway_config = contract_config.get("gateway_forwarder")
    if not isinstance(gateway_config, dict):
        raise ValueError("gateway node contract is missing gateway_forwarder")
    return {str(key): value for key, value in gateway_config.items()}


def materialize_contract_https_ingest(
    raw: dict[str, object],
    contract_path: Path,
    broker_ref_map_path: Path,
) -> None:
    """Resolve the OUTBOUND HTTPS ingest leg from the node contract (OMN-16459).

    Same authority split ``_materialize_contract_mirror_topics`` uses: the node
    contract owns the refs, the batch bound and the idempotency key; the
    resolved deployment YAML only NAMES the contract via ``https_ingest_set``.
    The one value this boundary resolves -- the ingest route address -- comes
    from the SAME operator-supplied ref map that already resolves
    ``cloud_broker_ref``, so the leg adds no new mount and no new env var.

    Opt-in: a resolved deployment with no ``https_ingest_set`` keeps the
    direct-MSK Kafka outbound leg unchanged.
    """
    forwarder_object = raw.get("forwarder")
    if not isinstance(forwarder_object, dict):
        raise ValueError("gateway forwarder config requires a forwarder mapping")
    forwarder: dict[str, object] = {
        str(key): value for key, value in forwarder_object.items()
    }
    raw["forwarder"] = forwarder

    # ``https_ingest`` is optional on the frozen model, so any config round-tripped
    # through ``model_dump()`` emits an explicit ``https_ingest: null``. Refusing
    # on key PRESENCE would break every such round trip; only a POPULATED inline
    # block is a redeclaration of contract-owned values.
    inline = forwarder.get("https_ingest")
    if inline:
        raise ValueError(
            "resolved gateway config must name https_ingest_set instead of "
            "redeclaring the contract's ingest refs, batch bound or idempotency key"
        )
    forwarder.pop("https_ingest", None)

    selector = forwarder.pop("https_ingest_set", None)
    if selector is None:
        return
    if selector != GATEWAY_CONTRACT_NAME:
        raise ValueError(
            f"https_ingest_set must be {GATEWAY_CONTRACT_NAME!r}, got {selector!r}"
        )

    gateway_config = load_gateway_forwarder_config_block(contract_path, selector)
    declared = gateway_config.get("https_ingest")
    if not isinstance(declared, dict):
        raise ValueError(
            "gateway node contract is missing config.gateway_forwarder.https_ingest "
            "but the resolved deployment opted in via https_ingest_set"
        )
    ingest: dict[str, object] = {str(key): value for key, value in declared.items()}
    url_ref = ingest.get("ingest_url_ref")
    if not isinstance(url_ref, str) or not url_ref.strip():
        raise ValueError(
            "gateway node contract https_ingest.ingest_url_ref must be a non-empty "
            "string"
        )
    ingest["ingest_url"] = _resolve_ref_from_map(
        broker_ref_map_path, url_ref.strip(), "https ingest url"
    )
    forwarder["https_ingest"] = ingest


def materialize_contract_https_inbound(
    raw: dict[str, object],
    contract_path: Path,
    broker_ref_map_path: Path,
) -> bool:
    """Resolve the INBOUND HTTPS pull leg from the node contract (OMN-27600).

    Same authority split as ``materialize_contract_https_ingest``: the contract
    owns the route ref and the bounds, the deployment opts in by naming the
    contract in ``https_inbound_set``. The deployment adds only ``runtime_id``,
    which of the tenant's machines it is. Returns whether the deployment opted
    in, because an edge that pulls over HTTPS has no cloud broker to resolve.
    """
    forwarder = raw.get("forwarder")
    if not isinstance(forwarder, dict):
        raise ValueError("gateway forwarder config requires a forwarder mapping")
    if forwarder.get("https_inbound"):
        raise ValueError(
            "resolved gateway config must name https_inbound_set instead of "
            "redeclaring the contract's pull ref and bounds"
        )
    forwarder.pop("https_inbound", None)
    selector = forwarder.pop("https_inbound_set", None)
    if selector is None:
        return False
    if selector != GATEWAY_CONTRACT_NAME:
        raise ValueError(
            f"https_inbound_set must be {GATEWAY_CONTRACT_NAME!r}, got {selector!r}"
        )
    gateway_config = load_gateway_forwarder_config_block(contract_path, selector)
    declared = gateway_config.get("https_inbound")
    if not isinstance(declared, dict):
        raise ValueError(
            "gateway node contract is missing config.gateway_forwarder.https_inbound "
            "but the resolved deployment opted in via https_inbound_set"
        )
    inbound: dict[str, object] = {str(key): value for key, value in declared.items()}
    url_ref = inbound.get("pull_url_ref")
    if not isinstance(url_ref, str) or not url_ref.strip():
        raise ValueError(
            "gateway node contract https_inbound.pull_url_ref must be a non-empty string"
        )
    inbound["pull_url"] = _resolve_ref_from_map(
        broker_ref_map_path, url_ref.strip(), "https pull url"
    )
    inbound["runtime_id"] = forwarder.pop("runtime_id", None)
    forwarder["https_inbound"] = inbound
    return True


def _resolve_ref_from_map(
    broker_ref_map_path: Path, reference: str, description: str
) -> str:
    """Resolve one reference from the operator-supplied ref map, fail-closed."""
    if not broker_ref_map_path.is_file():
        raise ValueError(
            f"no ref map was found at {broker_ref_map_path!s}; the gateway process "
            f"refuses to start without a resolvable {description} (fail-closed -- "
            "there is no hardcoded fallback endpoint)"
        )
    map_object: object = yaml.safe_load(broker_ref_map_path.read_text(encoding="utf-8"))
    if not isinstance(map_object, dict):
        raise ValueError(f"ref map at {broker_ref_map_path!s} must be a YAML mapping")
    resolved = map_object.get(reference)
    if not isinstance(resolved, str) or not resolved.strip():
        raise ValueError(
            f"ref map at {broker_ref_map_path!s} has no resolvable entry for "
            f"{reference} ({description})"
        )
    return resolved.strip()


__all__ = [
    "GATEWAY_CONTRACT_NAME",
    "load_gateway_forwarder_config_block",
    "materialize_contract_https_inbound",
    "materialize_contract_https_ingest",
]
