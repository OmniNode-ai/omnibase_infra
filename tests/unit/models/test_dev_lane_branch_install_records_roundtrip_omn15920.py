# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Records written by the branch load under dev's model and the reverse (OMN-15920).

The dev model has ``extra="forbid"`` and no ``entry_points`` field, so a records
file the branch writes with ``"entry_points": []`` on every install made the dev
agent refuse the whole file. An install with no entry points must serialize
without the key; one with entry points keeps it.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import BaseModel, ConfigDict, create_model

from omnibase_infra.models.model_dev_lane_branch_install import (
    ModelDevLaneBranchInstall,
)
from omnibase_infra.models.model_dev_lane_branch_install_entry_point import (
    ModelDevLaneBranchInstallEntryPoint,
)
from omnibase_infra.models.model_dev_lane_branch_install_file import (
    ModelDevLaneBranchInstallFile,
)
from omnibase_infra.models.model_dev_lane_branch_install_records import (
    ModelDevLaneBranchInstallRecords,
)

PKG = "/app/.venv/lib/python3.12/site-packages/omnimarket"
NOW = datetime(2026, 11, 28, 4, 30, tzinfo=UTC)
FILE = ModelDevLaneBranchInstallFile(
    path=f"{PKG}/nodes/node_mcp_server_effect/__init__.py", sha256="a" * 64
)
EP = ModelDevLaneBranchInstallEntryPoint(
    dist="omnimarket",
    group="onex.nodes",
    name="node_mcp_server_effect",
    value="omnimarket.nodes.node_mcp_server_effect",
)


def _install(
    entry_points: tuple[ModelDevLaneBranchInstallEntryPoint, ...] = (),
) -> ModelDevLaneBranchInstall:
    return ModelDevLaneBranchInstall(
        id="mcp-node-omn15920",
        repo="omnimarket",
        pr=6933,
        branch="omn-15920-x",
        head="1a449d5fda4f138ccf713e75d5b61612c794a39f",
        ticket="OMN-15920",
        registered_by="q-records-0757c",
        registered_at=NOW,
        expires_at=NOW + timedelta(hours=24),
        services=("omninode-runtime",),
        files=(FILE,),
        entry_points=entry_points,
    )


def _dev_model() -> type[BaseModel]:
    """Dev's install model: the branch's fields without ``entry_points``, forbid extras."""
    fields: dict[str, Any] = {
        n: (f.annotation, f)
        for n, f in ModelDevLaneBranchInstall.model_fields.items()
        if n != "entry_points"
    }
    return create_model(
        "DevInstall",
        __config__=ConfigDict(extra="forbid"),
        **fields,
    )


def test_install_without_entry_points_serializes_without_the_key() -> None:
    dumped = json.loads(_install().model_dump_json())
    assert "entry_points" not in dumped
    assert "entry_points" not in _install().model_dump()


def test_record_written_by_the_branch_loads_under_the_dev_model() -> None:
    text = ModelDevLaneBranchInstallRecords(installs=(_install(),)).model_dump_json()
    for raw in json.loads(text)["installs"]:
        _dev_model().model_validate(raw)


def test_record_written_by_dev_loads_under_the_branch_model() -> None:
    dev_raw = json.loads(_install().model_dump_json())
    assert "entry_points" not in dev_raw
    loaded = ModelDevLaneBranchInstall.model_validate(dev_raw)
    assert loaded.entry_points == ()


def test_install_with_entry_points_keeps_the_key_and_round_trips() -> None:
    install = _install((EP,))
    dumped = json.loads(install.model_dump_json())
    assert len(dumped["entry_points"]) == 1
    assert ModelDevLaneBranchInstall.model_validate(dumped) == install
