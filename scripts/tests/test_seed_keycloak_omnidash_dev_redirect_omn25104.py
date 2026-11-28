# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""The dev omnidash client accepts the dev dashboard's return address (OMN-25104).

The dev OmniDash (port 3003 on the dev host) signs in through the ``omnidash``
client. The roster declared no redirect URI for it, so Keycloak refused the
return address ``http://localhost:3003/?auth_callback=1``. The address is added through the
roster's own ``dev`` override, so staging and prod keep the shape they have.

Exemplar: test_seed_keycloak_omnidash_client_omn23491.py (same roster, same
``apply_environment_overrides`` seam).
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

_SCRIPT_PATH = Path(__file__).parent.parent / "seed-keycloak-clients.py"
_ROSTER_PATH = (
    Path(__file__).resolve().parents[2] / "docker" / "keycloak" / "desired-clients.json"
)
CLIENT_ID = "omnidash"
DEV_RETURN = "http://localhost:3003/*"
DEV_CALLBACK = "http://localhost:3003/?auth_callback=1"


def _mod() -> types.ModuleType:
    if "seed_keycloak_clients" in sys.modules:
        return sys.modules["seed_keycloak_clients"]
    spec = importlib.util.spec_from_file_location("seed_keycloak_clients", _SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["seed_keycloak_clients"] = module
    spec.loader.exec_module(module)
    return module


def _resolved(environment: str) -> dict[str, Any]:
    clients = json.loads(_ROSTER_PATH.read_text(encoding="utf-8"))["clients"]
    resolved = _mod().apply_environment_overrides(clients, environment)
    return next(c for c in resolved if c["clientId"] == CLIENT_ID)


@pytest.mark.unit
class TestOnexApiDevReturnAddress:
    def test_dev_accepts_the_dev_dashboard_return_address(self) -> None:
        assert DEV_RETURN in _resolved("dev").get("redirectUris", [])

    def test_the_dashboards_real_callback_matches_the_entry(self) -> None:
        # keycloak-connect returns to the request URL with ?auth_callback=1;
        # Keycloak matches a trailing * as a prefix, so the callback must start
        # with the entry minus its star.
        entries = _resolved("dev").get("redirectUris", [])
        assert any(e.endswith("*") and DEV_CALLBACK.startswith(e[:-1]) for e in entries)

    def test_staging_and_prod_do_not_accept_it(self) -> None:
        for environment in ("staging", "prod"):
            assert DEV_RETURN not in _resolved(environment).get("redirectUris", [])

    def test_known_bad_a_roster_without_the_dev_override_fails_the_check(self) -> None:
        clients = json.loads(_ROSTER_PATH.read_text(encoding="utf-8"))["clients"]
        for client in clients:
            if client["clientId"] == CLIENT_ID:
                client.get("environmentOverrides", {}).pop("dev", None)
        resolved = _mod().apply_environment_overrides(clients, "dev")
        entry = next(c for c in resolved if c["clientId"] == CLIENT_ID)
        assert DEV_RETURN not in entry.get("redirectUris", [])
