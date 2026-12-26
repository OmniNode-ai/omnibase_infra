# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A runner host declared by address reads its own store keys (OMN-24239).

Runs the real remote shell fragment and the real store reader as separate
processes against a local stand-in store, with the repository's fleet config.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.unit.handlers.test_runner_fleet_settings_from_store_omn24239 import (
    Store,
)
from tests.unit.handlers.test_runner_verify_store_identity_omn24239 import (
    COMMAND,
    OTHER_ADDRESS,
    SECOND_HOST_ADDRESS,
    _keys,
    _prefix,
    _undeclared_host,
)
from tests.unit.handlers.test_runner_verify_store_identity_omn24239 import (
    store as _store_fixture,
)

pytestmark = pytest.mark.integration

store = _store_fixture


def test_a_host_declared_by_address_reads_its_keys_from_the_store(
    tmp_path: Path, store: Store
) -> None:
    store.keys.clear()
    store.keys.update(_keys())
    host = _undeclared_host(tmp_path, store, SECOND_HOST_ADDRESS)

    done = host.run(f"set -euo pipefail; {_prefix()}{COMMAND}")

    assert done.returncode == 0, done.stderr
    assert sorted(store.asked) == sorted(_keys())


def test_a_host_holding_no_declared_address_is_refused(
    tmp_path: Path, store: Store
) -> None:
    store.keys.clear()
    store.keys.update(_keys())
    host = _undeclared_host(tmp_path, store, OTHER_ADDRESS)

    done = host.run(f"set -euo pipefail; {_prefix()}{COMMAND}")

    assert done.returncode != 0
    assert "NO_ONEX_LEDGER_HOST_NAME_DECLARED" in done.stderr
    assert not host.record.exists()
