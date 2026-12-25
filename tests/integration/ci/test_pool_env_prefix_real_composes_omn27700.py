# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27700: every shipped runner compose that names a store key gets the store exports.

Reads the real compose files under ``docker/`` and asks the typed lab host table
policy for each pool's env prefix, so a compose that names only the store reader
or bootstrap key and gets no export fails here instead of at the first runner create.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from omnibase_infra.models.model_runner_lab_host_table_policy import (
    ModelRunnerLabHostTablePolicy,
)

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[3]
POLICY = ModelRunnerLabHostTablePolicy()
KEYS = (POLICY.env_key, POLICY.reader_env_key, POLICY.bootstrap_env_key)
COMPOSES = sorted((REPO_ROOT / "docker").glob("docker-compose.runners-*.yml"))


def test_the_runner_composes_exist() -> None:
    assert COMPOSES


@pytest.mark.parametrize("path", COMPOSES, ids=lambda p: p.name)
def test_a_compose_naming_a_store_key_gets_the_exports(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    prefix = POLICY.pool_env_prefix(text)
    if any(key in text for key in KEYS):
        assert POLICY.compose_env_prefix() in prefix
    else:
        assert POLICY.compose_env_prefix() not in prefix


@pytest.mark.parametrize("path", COMPOSES, ids=lambda p: p.name)
def test_a_compose_naming_the_signing_key_reads_it_from_the_store(path: Path) -> None:
    """The converge removes the key's line from the host's ``docker/.env`` (OMN-24239), so no pool may rely on it."""
    text = path.read_text(encoding="utf-8")
    key_read = POLICY.store_read_fragment((POLICY.signing_key_setting,))
    assert (key_read in POLICY.pool_env_prefix(text)) is (
        POLICY.signing_key_setting in text
    )
