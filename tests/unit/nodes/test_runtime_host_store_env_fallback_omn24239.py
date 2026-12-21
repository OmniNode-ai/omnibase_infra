# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The host store reader tries an ordered list of store addresses (OMN-24239, AC14).

``INFISICAL_ADDR`` stays first; ``INFISICAL_ADDR_FALLBACKS`` (comma separated) names
the rest. Every address and value here is synthetic (``example.invalid``).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from omnibase_infra.nodes.node_setup_local_provision_effect import (
    runtime_host_store_env as host_store,
)

pytestmark = pytest.mark.unit

FIRST = "store-a.example.invalid:8880"
SECOND = "store-b.example.invalid:8881"
IDENTITY = (
    f"INFISICAL_ADDR=http://{FIRST}\n"
    "INFISICAL_PROJECT_ID=00000000-0000-4000-8000-000000000000\n"
    "INFISICAL_ENVIRONMENT_SLUG=dev\n"
    "INFISICAL_CLIENT_ID=synthetic-id\n"
    "INFISICAL_CLIENT_SECRET=synthetic-client-secret\n"
)
FALLBACKS = f"INFISICAL_ADDR_FALLBACKS=http://{SECOND}\n"
ARGS = ("--folder", "/shared/env", "--timeout-seconds", "8")


class _Store:
    """Answers per address; an address in ``down`` times out."""

    def __init__(self, down: set[str]) -> None:
        self.down = down
        self.seen: list[tuple[str, float]] = []

    def __call__(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout: float,
    ) -> dict[str, Any]:
        host = url.split("//", 1)[1].split("/", 1)[0]
        self.seen.append((host, timeout))
        if host in self.down:
            raise TimeoutError("timed out")
        if url.endswith("/auth/universal-auth/login"):
            return {"accessToken": "synthetic-access"}
        return {"secret": {"secretValue": f"value-from-{host}"}}


def _identity(tmp_path: Path, extra: str) -> Path:
    path = tmp_path / "bootstrap.env"
    path.write_text(IDENTITY + extra, encoding="utf-8")
    return path


def test_the_first_address_times_out_and_the_second_answers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    store = _Store({FIRST})
    monkeypatch.setattr(host_store, "_call", store)
    rc = host_store.main(
        [str(_identity(tmp_path, FALLBACKS)), *ARGS, "TOKEN"], environ={}
    )
    out, _ = capsys.readouterr()
    assert rc == 0
    assert out == f"export TOKEN=value-from-{SECOND}\n"
    assert [h for h, _ in store.seen][:2] == [FIRST, SECOND]
    # the one total timeout is split across the addresses
    assert store.seen[0][1] == 4.0


def test_both_time_out_and_the_refusal_names_both(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(host_store, "_call", _Store({FIRST, SECOND}))
    rc = host_store.main(
        [str(_identity(tmp_path, FALLBACKS)), *ARGS, "TOKEN"], environ={}
    )
    out, err = capsys.readouterr()
    assert rc == 1
    assert out == ""
    assert "sign-in failed" in err
    assert FIRST in err
    assert SECOND in err
    assert "synthetic-client-secret" not in err
    assert "value-from" not in err


def test_an_absent_list_keeps_the_single_address_behaviour(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    store = _Store({FIRST})
    monkeypatch.setattr(host_store, "_call", store)
    rc = host_store.main([str(_identity(tmp_path, "")), *ARGS, "TOKEN"], environ={})
    out, err = capsys.readouterr()
    assert (rc, out) == (1, "")
    assert err == "HOST_STORE_ENV_FAILED store sign-in failed: TimeoutError\n"
    assert store.seen == [(FIRST, 8.0)]


def test_the_list_is_read_in_order_and_repeats_are_dropped() -> None:
    identity = host_store.parse_identity(
        IDENTITY
        + f"INFISICAL_ADDR_FALLBACKS=http://{SECOND}/, http://{FIRST} ,http://{SECOND}\n"
    )
    assert host_store._addresses(identity) == [
        f"http://{FIRST}",
        f"http://{SECOND}",
    ]
