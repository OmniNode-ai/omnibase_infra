# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Read the gateway a canary check grades from one store setting (OMN-26963).

The setting ``CHAIN_CANARY_GATEWAY_URL`` is declared in each canary node's
contract (``descriptor.gateway_url`` plus an environment dependency) and filled
from the configuration store, so the same check runs on a hosted runner and on a
lab host and no address is written in code or in a workflow.
"""

from __future__ import annotations

from importlib.resources import files

import yaml

from omnibase_infra.runtime.overlay.contract_env_ref import expand_contract_env_refs

GATEWAY_SETTING = "CHAIN_CANARY_GATEWAY_URL"


def declared_gateway_url(node_package: str) -> str:
    """Return the gateway setting a node's contract resolves to, or ``""`` when unset.

    The contract is read as package data, so a relocated install resolves it too.

    Raises:
        ValueError: If the contract declares no string ``descriptor.gateway_url``.
    """
    contract = f"nodes/{node_package}/contract.yaml"
    raw = yaml.safe_load(
        files("omnibase_infra").joinpath(contract).read_text(encoding="utf-8")
    )
    descriptor = raw.get("descriptor") if isinstance(raw, dict) else None
    declared = descriptor.get("gateway_url") if isinstance(descriptor, dict) else None
    if not isinstance(declared, str):
        raise ValueError(f"contract {contract} must declare descriptor.gateway_url")
    return expand_contract_env_refs(declared).strip()


def unset_message(label: str) -> str:
    """Return the could-not-run reason when a live check has no gateway."""
    return f"{label} has no gateway to grade: configure {GATEWAY_SETTING} in the store"


__all__: list[str] = ["GATEWAY_SETTING", "declared_gateway_url", "unset_message"]
