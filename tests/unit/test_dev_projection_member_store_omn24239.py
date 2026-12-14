# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-24239: a dev projection member reads its credentials from the settings store at start.

Operator rulings 2026-12-08T13:10:12Z and 13:15:15Z: no host env file. The member on h202
ran from a hand-made ``member.env`` (OMN-26316); its credentials were seeded into the store
under the host's own keys. Each host row in ``config/dev_member_hosts.yaml`` that names
``store_keys`` maps every credential the compose file takes from the store to the key that
holds it, and the bring-up starts compose through the host store reader, which adds the
values to compose's environment; no file holds them.

Measured on h202 2026-12-08: the member's database URL is the store key
H202_OMNINODE_INTERNAL_DB_URL whole, and no host password composes into it, so the compose
file takes the URL whole.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "config" / "dev_member_hosts.yaml"
COMPOSE = ROOT / "docker" / "docker-compose.dev-projection-member.yml"
SERVICE = "omninode-runtime"
_STORE_VAR = re.compile(r"\$\{([A-Z0-9_]+):\?[^}]*settings store[^}]*\}")
_KEY = re.compile(r"[A-Z][A-Z0-9_]*")


def _members() -> list[dict[str, Any]]:
    loaded = yaml.safe_load(SPEC.read_text("utf-8"))
    assert isinstance(loaded, dict)
    members = loaded["members"]
    assert isinstance(members, list)
    return members


def _store_names() -> set[str]:
    """Every interpolation the compose service's settings say comes from the store."""
    service = yaml.safe_load(COMPOSE.read_text("utf-8"))["services"][SERVICE]
    text = yaml.safe_dump(service["environment"])
    return set(_STORE_VAR.findall(text))


def test_the_compose_file_takes_the_database_url_whole_from_the_store() -> None:
    environment = yaml.safe_load(COMPOSE.read_text("utf-8"))["services"][SERVICE][
        "environment"
    ]
    assert re.fullmatch(
        r"\$\{OMNINODE_INTERNAL_DB_URL:\?[^}]*settings store[^}]*\}",
        environment["OMNINODE_INTERNAL_DB_URL"],
    )
    assert _store_names() == {
        "DEV_KAFKA_SASL_USERNAME",
        "DEV_KAFKA_SASL_PASSWORD",
        "OMNINODE_INTERNAL_DB_URL",
        "OTEL_EXPORTER_OTLP_ENDPOINT",
    }


def test_h202_names_a_store_key_for_every_store_credential() -> None:
    h202 = next(m for m in _members() if m["host"] == "h202")
    assert h202["store_keys"] == {
        "DEV_KAFKA_SASL_USERNAME": "H202_DEV_KAFKA_SASL_USERNAME",
        "DEV_KAFKA_SASL_PASSWORD": "H202_DEV_KAFKA_SASL_PASSWORD",
        "OMNINODE_INTERNAL_DB_URL": "H202_OMNINODE_INTERNAL_DB_URL",
        "OTEL_EXPORTER_OTLP_ENDPOINT": "H202_OTEL_EXPORTER_OTLP_ENDPOINT",
    }


def test_a_row_naming_store_keys_covers_every_store_credential_by_name_only() -> None:
    wanted = _store_names()
    declared = [m for m in _members() if "store_keys" in m]
    assert declared, "no host row reads its credentials from the store"
    for member in declared:
        keys = member["store_keys"]
        assert set(keys) == wanted, member["host"]
        for name, key in keys.items():
            # A key is a store key name, never a value: upper-case, the host's prefix.
            assert _KEY.fullmatch(key), (member["host"], name)
            assert key.startswith(str(member["host"]).upper() + "_"), key
