# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-20413: the tenant projection writer is declared to read and write
``public.agent_messages`` in every topology instance that declares the writer.

omnimarket's event chain gate test for the projection write collects only when the
topology declares SELECT, INSERT and UPDATE for the writer on that table.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

_INSTANCES = (
    Path(__file__).resolve().parents[3] / "src/omnibase_infra/topology/instances"
)
_TABLE = "agent_messages"
_REQUIRED = {"SELECT", "INSERT", "UPDATE"}


def _writer_table_privileges(instance: str) -> set[str]:
    doc = yaml.safe_load((_INSTANCES / f"{instance}.yaml").read_text(encoding="utf-8"))
    granted: set[str] = set()
    found_writer = False

    def walk(node: object) -> None:
        nonlocal found_writer
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "tenant_projection_writer" and isinstance(value, dict):
                    found_writer = True
                    for grant in value.get("grants", []):
                        if (
                            grant.get("object_type") == "TABLE"
                            and grant.get("schema") == "public"
                            and _TABLE in grant.get("objects", [])
                        ):
                            granted.update(grant.get("privileges", []))
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(doc)
    assert found_writer, (
        f"{instance}.yaml declares no tenant_projection_writer principal"
    )
    return granted


_WRITER_INSTANCES = sorted(
    path.stem
    for path in _INSTANCES.glob("*.yaml")
    if "tenant_projection_writer:" in path.read_text(encoding="utf-8")
)


@pytest.mark.parametrize("instance", _WRITER_INSTANCES)
def test_writer_declares_read_write_on_agent_messages(instance: str) -> None:
    missing = _REQUIRED - _writer_table_privileges(instance)
    assert not missing, (
        f"{instance}.yaml: tenant_projection_writer lacks {sorted(missing)} "
        f"on public.{_TABLE}"
    )
