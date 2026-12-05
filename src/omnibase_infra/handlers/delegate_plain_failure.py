# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""A failed delegation said in plain words: what failed and the fix (OMN-26620).

Only the line a person reads by default is translated. ``--verbose``, ``--json``,
the receipt and the diagnostics log keep the typed cause and reason as written.
A message that carries none of delegation's own words is shown as it is.
"""

from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlsplit

__all__ = ["plain_delegate_failure"]

#: Words only delegation's internals use. A message carrying one is translated.
_INTERNAL = re.compile(
    r"returned_to_caller|do the task in this session|backend|tenant|\brung"
    r"|\b[a-z]+(?:_[a-z]+)+:|\bONEX_[A-Z0-9_]+|\bOMN-\d+",
    re.IGNORECASE,
)
_NO_MODEL = re.compile(r"no local model is declared|no_provider_key|no model is")
_KEY = re.compile(r"credential_rejected|auth_failed|http 40[13]|\b401\b")
_WRONG_MODEL = re.compile(r"model_attribution_mismatch|served ids|model_not_found")
_SILENT = re.compile(
    r"health probe|no_rung_reachable|connection refused|connecterror|connect error"
)
_ENDPOINT = re.compile(r"https?://[^\s'\")]+")
# The timeout advice delegation itself wrote, kept in plain words.
_OVER_CEILING = re.compile(
    r"`--timeout` (\d+) \(`requested_timeout_seconds`\) exceeds the (\d+)s ceiling "
    r"for task type `([^`]+)`"
)
_REFUSED_TIMEOUT = re.compile(
    r"`requested_timeout_seconds` \w+: ([^;]+); supplied by `--timeout`"
)
_HARD_TIMEOUT = re.compile(r"exceeded hard timeout of (\d+)s")
_NO_ANSWER = "The model returned no answer. Run it again, or run onex models test."


def _said_before_any_model(text: str) -> str | None:
    """A failure whose own text already says what to do, or that is no model's."""
    if found := _OVER_CEILING.search(text):
        asked, ceiling, task = found.groups()
        return (
            f"onex delegate did not run: --timeout {asked} is over the {ceiling}s "
            f"limit for {task} tasks. Pass --timeout {ceiling} or less, or leave it "
            "out."
        )
    if found := _REFUSED_TIMEOUT.search(text):
        return (
            f"onex delegate did not run: --timeout was refused ({found.group(1)}). "
            "Pass a --timeout inside that limit, or leave it out."
        )
    if found := _HARD_TIMEOUT.search(text):
        return (
            f"No model answered in time ({found.group(1)}s). Try a shorter prompt or "
            "a faster model, or pass a longer --timeout."
        )
    if text.startswith("unhandled_error"):
        return (
            "onex delegate failed: something went wrong inside onex, not with a "
            "model. Run it again with --verbose to see why."
        )
    if text.startswith("empty_response"):
        return _NO_ANSWER
    return None


def _local_url(raw: str) -> str | None:
    """The base URL of a model server on this machine or its network, if named."""
    found = _ENDPOINT.search(raw)
    if found is None:
        return None
    url = found.group(0).rstrip(".,;:").removesuffix("/v1/chat/completions")
    host = urlsplit(url).hostname or ""
    try:
        local = not ipaddress.ip_address(host).is_global
    except ValueError:
        local = host == "localhost" or host.endswith(".local")
    return url if local else None


def plain_delegate_failure(raw: str) -> str:
    """The one line for a person, from the failure text ``--verbose`` shows."""
    text = " ".join(raw.split())
    low = text.lower()
    if said := _said_before_any_model(text):
        return said
    if _NO_MODEL.search(low):
        return (
            "No model answered: no model is set up. Add one with: onex models add "
            "<provider>."
        )
    if not _INTERNAL.search(text):
        return f"onex delegate failed: {text}"
    if _KEY.search(low):
        return (
            "No model answered: every model refused the request. Check your keys, "
            "then run onex models test."
        )
    if _WRONG_MODEL.search(low):
        return (
            "No model answered: the server does not offer the model asked for. Add "
            "it by a name it serves with onex models add."
        )
    if _SILENT.search(low):
        url = _local_url(text)
        if url is None:
            return (
                "No model answered: no model could be reached. Check your "
                "connection, then run onex models test."
            )
        return (
            f"No model answered: the local model at {url} did not respond. Check it "
            "is running, then run onex models test."
        )
    if "quality" in low:
        return (
            "No model answered well enough: the answer did not pass its quality "
            "check. Try again, or add a stronger model with onex models add."
        )
    if "timeout" in low or "timed out" in low or "execution budget" in low:
        return (
            "No model answered in time. Try a shorter prompt or a faster model, or "
            "pass a longer --timeout."
        )
    if "tenant" in low:
        return "This machine is not set up to delegate yet. Run onex setup."
    if "every_rung_failed" in low:
        return (
            "No model answered: every model failed. Run onex models test to see "
            "which one to fix."
        )
    return "No model answered. Run onex delegate again with --verbose to see why."
