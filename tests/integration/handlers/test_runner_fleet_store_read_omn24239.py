# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-24239: the seam between the main runner fleet file and the settings the installer reads for it.

The policy names what the file interpolates, and the installer's prefix for that file has to hand each of those names to
the ``docker`` process. The prefix runs in a real bash with the real store reader against a local stand-in store.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.unit.handlers.test_runner_fleet_settings_from_store_omn24239 import (
    MAIN_COMMAND,
    MAIN_COMPOSE,
    NAMES,
    POLICY,
    Host,
    Store,
    _full,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def store() -> Iterator[Store]:
    running = Store(_full())
    yield running
    running.server.shutdown()
    running.server.server_close()


def test_the_main_fleet_file_interpolates_the_names_the_policy_declares() -> None:
    compose = MAIN_COMPOSE.read_text(encoding="utf-8")

    absent = [
        name
        for name, _ in POLICY.fleet.setting_keys
        if f"${{{name}:" not in compose and f"${{{name}}}" not in compose
    ]

    # The package index is interpolated by no tracked Compose file; the runner jobs read it from their environment.
    assert absent == ["OMNI_PYPI_CACHE_INDEX"]


def test_the_main_fleet_files_pool_prefix_hands_every_name_to_docker(
    tmp_path: Path, store: Store
) -> None:
    host = Host(tmp_path, store.server.server_port)
    prefix = POLICY.pool_env_prefix(MAIN_COMPOSE.read_text(encoding="utf-8"))

    done = host.run(f"{prefix}{MAIN_COMMAND}")

    assert done.returncode == 0, done.stderr
    seen = host.seen()
    for name in NAMES:
        assert seen.get(name) == f"value-of-{name}", done.stderr
