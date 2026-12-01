# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The runtime's /mcp mount boots with its host and origin lists set (OMN-15920).

The market MCP server node declares ``ONEX_MCP_ALLOWED_HOSTS`` and
``ONEX_MCP_ALLOWED_ORIGINS`` as the environment variables its HTTP mount reads. With
either unset the mount factory raises and the runtime exits at boot (the prepr slot
run on 2026-11-30). Both are non-secret lists, so the runtime catalog entry carries
them; the bearer credentials (``ONEX_MCP_CREDENTIALS``) are a secret and never appear
in a catalog file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
CATALOG = ROOT / "docker" / "catalog"
RUNTIME = CATALOG / "services" / "omninode-runtime.yaml"


def _runtime_env() -> dict[str, Any]:
    document = yaml.safe_load(RUNTIME.read_text(encoding="utf-8"))
    return dict(document["hardcoded_env"])


def _entries(raw: Any) -> list[str]:
    return [part.strip() for part in str(raw or "").split(",") if part.strip()]


def test_the_scan_splits_a_list_the_way_the_mount_does() -> None:
    assert _entries(" a:*, ,b ") == ["a:*", "b"]
    assert _entries(None) == []


@pytest.mark.parametrize("key", ["ONEX_MCP_ALLOWED_HOSTS", "ONEX_MCP_ALLOWED_ORIGINS"])
def test_the_runtime_entry_sets_each_mount_list(key: str) -> None:
    assert _entries(_runtime_env().get(key)), (
        f"{key} is unset or empty in {RUNTIME.name}"
    )


def test_no_mount_list_admits_every_host_or_origin() -> None:
    env = _runtime_env()
    entries = _entries(env.get("ONEX_MCP_ALLOWED_HOSTS")) + _entries(
        env.get("ONEX_MCP_ALLOWED_ORIGINS")
    )
    assert entries
    assert "*" not in entries


def test_no_catalog_entry_carries_the_bearer_credentials() -> None:
    offenders = [
        str(path.relative_to(ROOT))
        for path in sorted(CATALOG.rglob("*.yaml"))
        if "ONEX_MCP_CREDENTIALS" in path.read_text(encoding="utf-8")
    ]
    assert not offenders, offenders
