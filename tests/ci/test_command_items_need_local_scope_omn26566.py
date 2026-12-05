# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""A command item that names docker, ssh or rpk runs in the local Done gate only.

The hosted verifier's runtime image carries none of those binaries, so such a
check fails there with ``FileNotFoundError`` and times out the closer. Every
contract's ``command`` item that names one must declare
``execution_scope: local_done_gate``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

CONTRACTS = Path(__file__).resolve().parents[2] / "contracts"
LOCAL_ONLY_TOOLS = re.compile(r"(?<![\w./-])(docker|ssh|rpk)(?=\s+[-\w])")
LOCAL_SCOPE = "local_done_gate"


def unscoped_local_tool_items(contract: object) -> list[str]:
    if not isinstance(contract, dict):
        return []
    offenders: list[str] = []
    for item in contract.get("dod_evidence") or []:
        if not isinstance(item, dict) or item.get("execution_scope") == LOCAL_SCOPE:
            continue
        for check in item.get("checks") or []:
            if (
                isinstance(check, dict)
                and check.get("check_type") == "command"
                and LOCAL_ONLY_TOOLS.search(str(check.get("check_value", "")))
            ):
                offenders.append(str(item.get("id")))
                break
    return offenders


@pytest.mark.unit
def test_every_contract_scopes_its_docker_ssh_rpk_command_items() -> None:
    offenders: list[str] = []
    for path in sorted(CONTRACTS.glob("*.yaml")):
        offenders += [
            f"{path.name}: {i}"
            for i in unscoped_local_tool_items(yaml.safe_load(path.read_text()))
        ]
    assert offenders == [], "\n".join(offenders)


@pytest.mark.unit
@pytest.mark.parametrize("tool", ["docker", "ssh", "rpk"])
def test_an_unscoped_command_item_is_refused(tool: str) -> None:
    planted = {
        "dod_evidence": [
            {
                "id": "dod-x",
                "checks": [
                    {"check_type": "command", "check_value": f"bash -c '{tool} ps'"}
                ],
            }
        ]
    }
    assert unscoped_local_tool_items(planted) == ["dod-x"]


@pytest.mark.unit
def test_a_scoped_or_unrelated_item_passes() -> None:
    scoped = {
        "dod_evidence": [
            {
                "id": "a",
                "execution_scope": LOCAL_SCOPE,
                "checks": [{"check_type": "command", "check_value": "docker ps"}],
            },
            {
                "id": "b",
                "checks": [
                    {"check_type": "command", "check_value": "grep -q dockerfile x"}
                ],
            },
        ]
    }
    assert unscoped_local_tool_items(scoped) == []
