# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26566: a burst of workflow requests is answered while the dev loop is slow.

The h201 dev runtime logged 337 "health acceptor has 32 connections in flight;
closing one" lines while slow gateway reads held the loop. A closed connection
reads as a gateway timeout to the delegation checks (C15 C16 C28 C29 C30), so
they read NOT_MEASURED. The acceptor shares its port with ``/v1/workflows``, so
its in-flight cap must exceed the burst a probe and its retries produce; each
connection past the loop's budget is answered (503 names the stall), never
closed unanswered.
"""

from __future__ import annotations

import asyncio
import http.client
import socket
import threading

import pytest

from omnibase_infra.handlers.http_mount.health_probe_acceptor import (
    HealthProbeAcceptor,
)

pytestmark = pytest.mark.unit

_BURST = 96
_WAIT_BUDGET_SECONDS = 0.3


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _NeverServedProtocol(asyncio.Protocol):
    """A connection the loop would claim; the held loop never gets to."""


def _post_workflow(port: int, statuses: list[int | None], index: int) -> None:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    try:
        conn.request("POST", "/v1/workflows", body=b"{}")
        statuses[index] = conn.getresponse().status
    except (OSError, http.client.HTTPException):
        statuses[index] = None
    finally:
        conn.close()


async def test_burst_of_workflow_posts_is_answered_not_closed() -> None:
    port = _free_port()
    acceptor = HealthProbeAcceptor(
        host="127.0.0.1",
        port=port,
        version="t",
        protocol_factory=_NeverServedProtocol,
        wait_budget_seconds=_WAIT_BUDGET_SECONDS,
    )
    await acceptor.start()
    statuses: list[int | None] = [-1] * _BURST
    clients = [
        threading.Thread(target=_post_workflow, args=(port, statuses, i), daemon=True)
        for i in range(_BURST)
    ]
    try:
        await asyncio.sleep(0.3)
        for client in clients:
            client.start()
        # Synchronous work holding the loop until every client has its answer. A
        # connection routed after a fixed hold ended was claimed by the freed
        # loop, which _NeverServedProtocol never answers, so it read as closed.
        for client in clients:
            client.join(10.0)
    finally:
        await acceptor.stop()

    assert statuses.count(None) == 0, f"{statuses.count(None)} of {_BURST} closed"
    assert set(statuses) == {503}
