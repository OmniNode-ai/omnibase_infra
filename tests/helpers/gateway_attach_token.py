# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A machine credential, a fake token endpoint and a movable clock (OMN-27802).

The fake token endpoint and exchange are ``tests.unit.gateway.conftest``'s; this
module only supplies what the forwarder's token source needs around them: the
credential document the secret store would hold, and one clock the source and
the fake cloud both read, so expiry is driven by the test and never by waiting.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

from tests.unit.gateway.conftest import (
    CLIENT_ID,
    CLIENT_SECRET,
    GATEWAY_BASE_URL,
    TOKEN_ENDPOINT,
    FakeGatewayTransport,
)

ATTACH_TOKEN_TTL_SECONDS = 900
START = datetime(2026, 12, 17, 12, 0, 0, tzinfo=UTC)


class Clock:
    """The one instant the token source, the fake realm and the fake cloud agree on."""

    def __init__(self, fake: FakeGatewayTransport | None = None) -> None:
        self._now = START
        self._fake = fake

    def __call__(self) -> datetime:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += timedelta(seconds=seconds)
        if self._fake is not None:
            self._fake.now = self._now


def credential_document() -> str:
    """What the secret store resolves ``credential_ref`` to."""
    return json.dumps(
        {
            "tenant_slug": "acme",
            "base_url": GATEWAY_BASE_URL,
            "client_id": CLIENT_ID,
            "client_secret": CLIENT_SECRET,
            "token_endpoint": TOKEN_ENDPOINT,
            "edge_instance_id": "runtime-a",
        }
    )


def fake_realm() -> tuple[FakeGatewayTransport, Clock]:
    fake = FakeGatewayTransport(
        token_endpoint=TOKEN_ENDPOINT,
        gateway_base_url=GATEWAY_BASE_URL,
        client_id=CLIENT_ID,
        client_secret=CLIENT_SECRET,
        token_ttl_seconds=ATTACH_TOKEN_TTL_SECONDS,
    )
    fake.now = START
    return fake, Clock(fake)


async def resolve_document() -> str | None:
    return credential_document()


async def resolve_nothing() -> str | None:
    return None
