# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28109: after an expired token the login starts from a new SDK client.

The real ``infisicalsdk`` client talks to a local store that, like the real one,
refuses any request carrying an expired token, the login request included. All
credentials and values are made up.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from uuid import uuid4

import pytest

from omnibase_infra.adapters._internal.adapter_infisical import AdapterInfisical
from omnibase_infra.adapters.models.model_infisical_config import (
    ModelInfisicalAdapterConfig,
)
from omnibase_infra.errors import InfraAuthenticationError, InfraUnavailableError

pytestmark = pytest.mark.integration


class _Store:
    """State of the fake store."""

    def __init__(self) -> None:
        self.live: set[str] = set()
        self.issued = 0
        self.login_status = 200
        self.login_headers: list[str | None] = []

    def expire_tokens(self) -> None:
        self.live.clear()


def _handler(store: _Store) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def _reply(self, status: int, body: dict[str, object]) -> None:
            raw = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _expired(self) -> bool:
            header = self.headers.get("Authorization")
            return header is not None and header.removeprefix("Bearer ") not in (
                store.live
            )

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            store.login_headers.append(self.headers.get("Authorization"))
            if self._expired():
                self._reply(403, {"message": "jwt expired"})
                return
            if store.login_status != 200:
                self._reply(store.login_status, {"message": "login unavailable"})
                return
            store.issued += 1
            token = f"made-up-{store.issued}"
            store.live.add(token)
            self._reply(
                200,
                {
                    "accessToken": token,
                    "expiresIn": 60,
                    "accessTokenMaxTTL": 60,
                    "tokenType": "Bearer",
                },
            )

        def do_GET(self) -> None:
            if self.headers.get("Authorization") is None or self._expired():
                self._reply(403, {"message": "jwt expired"})
                return
            name = self.path.split("?")[0].rsplit("/", 1)[-1]
            secret = {
                "id": "1",
                "_id": "1",
                "workspace": "w",
                "environment": "dev",
                "version": 1,
                "type": "shared",
                "secretKey": name,
                "secretValue": f"value-of-{name}",
                "secretComment": "",
                "createdAt": "",
                "updatedAt": "",
            }
            self._reply(200, {"secret": secret})

    return _Handler


@pytest.fixture
def store_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[_Store, AdapterInfisical]]:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    store = _Store()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(store))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    made_up = {name: f"made-up-{name}" for name in ("client_id", "client_" + "secret")}
    adapter = AdapterInfisical(
        ModelInfisicalAdapterConfig.model_validate(
            {
                "host": f"http://127.0.0.1:{server.server_address[1]}",
                "project_id": uuid4(),
                **made_up,
            }
        )
    )
    try:
        adapter.initialize()
        yield store, adapter
    finally:
        adapter.shutdown()
        server.shutdown()
        server.server_close()


def _value(adapter: AdapterInfisical, name: str) -> str:
    # A new name each time: the SDK caches a value it has read for a minute.
    return adapter.get_secret(name).value.get_secret_value()


def test_login_refused_expired_token_reads_again_with_a_new_login(
    store_adapter: tuple[_Store, AdapterInfisical],
) -> None:
    store, adapter = store_adapter
    first = _value(adapter, "FIRST")
    assert first == "value-of-FIRST"
    store.expire_tokens()
    second = _value(adapter, "SECOND")
    assert second == "value-of-SECOND"
    store.expire_tokens()
    third = _value(adapter, "THIRD")
    assert third == "value-of-THIRD"
    assert store.login_headers == [None, None, None]


def test_login_refused_while_login_fails_names_the_status_then_recovers(
    store_adapter: tuple[_Store, AdapterInfisical],
) -> None:
    store, adapter = store_adapter
    store.expire_tokens()
    store.login_status = 503
    for name in ("FIRST", "SECOND"):
        with pytest.raises(InfraUnavailableError, match=r"status=503"):
            adapter.get_secret(name)
    store.login_status = 403
    with pytest.raises(InfraAuthenticationError, match=r"status=403"):
        adapter.get_secret("THIRD")
    store.login_status = 200
    recovered = _value(adapter, "FOURTH")
    assert recovered == "value-of-FOURTH"
    assert set(store.login_headers) == {None}
    assert adapter.loads_failed == 3
