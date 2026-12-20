# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19998: a pool that mounts the settings store reader gets the reader and identity paths exported.

A secondary CI pool compose mounts ``RUNNER_STORE_READER`` and ``RUNNER_STORE_BOOTSTRAP`` (OMN-19311) but names no lab host
table, so the deploy effect's TMPDIR discovery ran ``docker compose config`` on the pool host without either name and compose
refused them as unset (``RUNNER-TMP-DISCOVERY``). ``deploy-runners.sh`` exports both unconditionally; the effect now
exports each one a compose names, table or no table.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from omnibase_infra.models.model_runner_lab_host_table_policy import (
    ModelRunnerLabHostTablePolicy,
)

pytestmark = pytest.mark.unit

POLICY = ModelRunnerLabHostTablePolicy()
ROOT = Path(__file__).resolve().parents[3]
READER_NO_TABLE = (
    "x-store-reader:\n  source: ${RUNNER_STORE_READER:?unset}\n"
    "x-store-bootstrap:\n  source: ${RUNNER_STORE_BOOTSTRAP:?unset}\n"
)


def _exports(prefix: str) -> set[str]:
    return {
        word.split("=", 1)[0].removeprefix("export ")
        for word in prefix.split("; ")
        if word.startswith("export ")
    }


def test_a_compose_naming_the_store_reader_without_the_table_gets_both_paths() -> None:
    prefix = POLICY.pool_env_prefix(READER_NO_TABLE)
    assert {POLICY.reader_env_key, POLICY.bootstrap_env_key} <= _exports(prefix)
    assert POLICY.env_key not in _exports(prefix)


def test_a_compose_naming_neither_exports_neither() -> None:
    assert POLICY.pool_env_prefix("services: {}\n") == ""


def test_every_compose_that_names_a_store_name_gets_an_export_for_it() -> None:
    checked = 0
    for path in sorted((ROOT / "docker").glob("docker-compose.runners-*.yml")):
        text = path.read_text(encoding="utf-8")
        exported = _exports(POLICY.pool_env_prefix(text))
        for name in (
            POLICY.reader_env_key,
            POLICY.bootstrap_env_key,
            POLICY.env_key,
        ):
            if name in text:
                assert name in exported, f"{path.name} names {name}, no export"
                checked += 1
    assert checked > 10


def test_a_compose_without_the_table_reads_the_shared_settings_it_names_from_the_store() -> (
    None
):
    text = (
        READER_NO_TABLE + "environment:\n"
        "  LLM_ENDPOINT_CIDR_ALLOWLIST: ${LLM_ENDPOINT_CIDR_ALLOWLIST:?must be set}\n"
    )
    prefix = POLICY.pool_env_prefix(text)
    assert POLICY.store_read_fragment(("LLM_ENDPOINT_CIDR_ALLOWLIST",)) in prefix
    assert "UV_HTTP_TIMEOUT" not in prefix
