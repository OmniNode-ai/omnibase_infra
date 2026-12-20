# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The C16 probe's HTTP calls to the lane's gateway, and the resend of a submit that got no answer (OMN-27952).

Run 50500583146 graded R-DELEG-11 and R-DELEG-12 SKIP on ``TimeoutError`` although the
gateway had admitted the healthy run (its ``gateway_workflows`` row was submitted at
14:49:21Z and completed at 14:50:09Z). The 202 left the runtime at 14:49:34Z, after the
probe's 20 s read timeout (``ClientConnectionResetError`` at the response write). The
handler takes 0.03 s in a fresh process; the delay is the shared runtime's event loop
(loop gaps of 1.2 to 4 s per sample, host load average 31).

The gateway recovers a repeat of one (tenant, correlation_id) to the workflow it already
admitted, so a submit whose answer never arrived is sent once more with the same body.
Only a transport failure (no HTTP status) is resent; a gateway refusal is an answer and
is graded as one.
"""

from __future__ import annotations

import http.client
import json
from collections.abc import Callable, Mapping
from typing import Final
from urllib.parse import urlsplit

from omnibase_infra.handlers.c16_credential_store import ProbeInputError

HEADER_NAME: Final[str] = "x-api-key"

HttpAnswer = tuple[int | None, object, str | None]


def _maybe_json(raw: str) -> object:
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def http_request(
    method: str,
    url: str,
    *,
    api_key: str,
    timeout: float,
    body: Mapping[str, object] | None = None,
) -> HttpAnswer:
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ProbeInputError("refusing a non-HTTP base URL")
    headers = {"accept": "application/json", HEADER_NAME: api_key}
    data: bytes | None = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["content-type"] = "application/json"
    connect = (
        http.client.HTTPSConnection
        if parsed.scheme == "https"
        else http.client.HTTPConnection
    )
    connection = connect(parsed.hostname, parsed.port, timeout=timeout)
    target = f"{parsed.path or '/'}{'?' + parsed.query if parsed.query else ''}"
    try:
        connection.request(method, target, body=data, headers=headers)
        response = connection.getresponse()
        raw = response.read().decode("utf-8", errors="replace")
        return response.status, _maybe_json(raw), None
    except (OSError, http.client.HTTPException, ValueError) as exc:
        # The exception TYPE, never its message: it can echo the request, and
        # every request here carries a credential.
        return None, None, type(exc).__name__
    finally:
        connection.close()


def send_once_more_if_unanswered(
    send: Callable[[], HttpAnswer],
) -> tuple[HttpAnswer, bool]:
    """Call ``send``; when no HTTP status came back, call it one more time.

    Returns the last answer and whether the second call was made.
    """
    answer = send()
    if answer[0] is not None:
        return answer, False
    return send(), True
