# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""A failed delegation said in plain words: what failed and the fix (OMN-26620).

Only the line a person reads by default is translated. ``--verbose``, ``--json``,
the receipt and the diagnostics log keep the typed cause and reason as written.
A message that carries none of delegation's own words is shown as it is.
"""

from __future__ import annotations

import ipaddress
import os
import re
import tempfile
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit

__all__ = [
    "plain_delegate_failure",
    "redact_secret_spans",
    "scrub_capture_file",
    "scrub_capture_text",
]

#: Words only delegation's internals use. A message carrying one is translated.
_INTERNAL = re.compile(
    r"returned_to_caller|do the task in this session|backend|tenant|\brung"
    r"|\b[a-z]+(?:_[a-z]+)+:|\bONEX_[A-Z0-9_]+|\bOMN-\d+"
    r"|\b(?:every_rung_failed|no_rung_reachable|provider_key_rejected"
    r"|credential_rejected|every_rung_rate_limited|rate_limited|provider_error"
    r"|no_provider_key|model_attribution_mismatch|returned_to_caller"
    r"|empty_response|unhandled_error|tenant_unknown)\b",
    re.IGNORECASE,
)
_NO_MODEL = re.compile(r"no local model is declared|no_provider_key|no model is")
_KEY = re.compile(r"credential_rejected|auth_failed|http 40[13]|\b401\b")
_WRONG_MODEL = re.compile(r"model_attribution_mismatch|served ids|model_not_found")
# Amended 2026-12-06 (OMN-26620 Amendment 23, item 2): the provider answered, and
# what it said decides the advice. A refused key, a rate limit and a server error
# each name their own fix, never "not set up" and never "is it running".
#
# Amended 2026-12-06 (OMN-26620 Amendment 23, review fix 2): the class is the
# verdict. A 429 never yields provider_key_rejected (the provider-response
# classifier maps a 429 to rate_limited and only a refused key to an auth
# failure), so a provider_key_rejected text that also carries a 429 is a
# refused key, and the 429 belongs to another attempt.
_KEY_REFUSED = re.compile(r"provider_key_rejected")
#: A run that ran out of time (A23 fixer f14, item 4).
_TIMED_OUT = re.compile(r"\btimeout\b|timed out|execution budget")
# Amended 2026-12-06 (OMN-26620 Amendment 23, fixer f1, items 1 and 2): a provider's
# own words are classified before anything else, and never echoed.
# Amended 2026-12-06 (OMN-26620 Amendment 23, review fix 2): the bare words
# "api key" are no refusal ("insufficient credits for your api key" is a credit
# answer); only a 401/403 or a provider's invalid-key sentence is, and it is
# read after a credit, rate-limit or server-error status.
_KEY_TEXT = re.compile(
    r"(?<![:\d.])\b40[13]\b|unauthori[sz]ed|invalid[ _-](?:api[ _-]?)?key"
    r"|api[ _-]?key[^.\n]{0,40}(?:not valid|invalid|expired|revoked|incorrect)"
    r"|incorrect api[ _-]?key|api_key_invalid|pass a valid api[ _-]?key"
)
_NO_CREDIT = re.compile(
    r"(?<![:\d.])\b402\b|insufficient[ _]credits?|insufficient_quota|no credits?"
    r"|out of credits?|payment required"
)
_RATE_LIMITED = re.compile(
    r"\bhttp 429\b|'429 |rate_limited|too many requests"
    r"|rate[ _-]limit(?:ed|\s+exceeded|\s+reached)"
)
_PROVIDER_ERROR = re.compile(
    r"\bhttp 5\d\d\b|'5\d\d [a-z ]+'|\bstatus(?:_code)?[ =:]+5\d\d\b"
    r"|error code: 5\d\d\b"
)
# The providers onex adds by name, as a person writes them; the name onex
# models add takes is the same word in lower case.
_PROVIDER_LABELS = {
    label.lower(): label
    for label in (
        "OpenRouter",
        "OpenAI",
        "Anthropic",
        "Gemini",
        "GLM",
        "Reflection",
        "Hopscotch",
    )
}
_PROVIDER_WORD = re.compile(r"\b(" + "|".join(_PROVIDER_LABELS) + r")\b")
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
# Amended 2026-12-06 (OMN-26620 Amendment 23, review fix 7): "not set up" only
# for an install that never minted its identity; an identity the service could
# not look up is a computer that is set up, and gets its own line.
_NOT_SET_UP = re.compile(r"never minted a tenant identity|no tenant to stamp")
_TENANT_LOOKUP = re.compile(
    r"\btenant_unknown\b|tenant not found|unknown tenant|tenant lookup"
)
_ACCOUNT_UNCONFIRMED = (
    "onex could not confirm your account just now. Try again; if it keeps "
    "failing, sign in again with onex login."
)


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
    """The base URL of a model server on this computer or its network, if named.

    Amended 2026-12-06 (OMN-26620 Amendment 23, review fix 6): the URL is shown
    as scheme, host, port and path only; userinfo and a query can carry a key.
    """
    found = _ENDPOINT.search(raw)
    if found is None:
        return None
    parts = urlsplit(found.group(0))
    netloc = parts.netloc.rpartition("@")[2]
    url = f"{parts.scheme}://{netloc}{parts.path}".rstrip(".,;:")
    url = url.removesuffix("/v1/chat/completions")
    host = parts.hostname or ""
    try:
        local = not ipaddress.ip_address(host).is_global
    except ValueError:
        local = host == "localhost" or host.endswith(".local")
    return url if local else None


def _refused_key(low: str) -> str:
    """The refused-key line; it names the provider only when the text names one."""
    named = set(_PROVIDER_WORD.findall(low))
    if len(named) == 1:
        slug = named.pop()
        return (
            f"No model answered: your {_PROVIDER_LABELS[slug]} key was refused. "
            f"Replace it with onex models add {slug}, then run onex models test."
        )
    return (
        "No model answered: your provider key was refused. Replace it with onex "
        "models add <provider>, then run onex models test."
    )


def _no_credit(low: str) -> str:
    """The no-credit line; it names the provider only when the text names one."""
    named = set(_PROVIDER_WORD.findall(low))
    if len(named) == 1:
        label = _PROVIDER_LABELS[named.pop()]
        return (
            f"No model answered: your {label} account has no credit. Add credit "
            f"with {label}, then try again."
        )
    return (
        "No model answered: your provider account has no credit. Add credit with "
        "your provider, then try again."
    )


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
    if _KEY_REFUSED.search(low):
        return _refused_key(low)
    if _NO_CREDIT.search(low):
        return _no_credit(low)
    if _RATE_LIMITED.search(low):
        return (
            "No model answered: the provider is limiting requests right now. Wait "
            "a minute and try again, or add another model."
        )
    if _PROVIDER_ERROR.search(low):
        return "No model answered: the provider had an error. Try again later."
    if _KEY_TEXT.search(low):
        return _refused_key(low)
    if _TIMED_OUT.search(low):
        # A23 fixer f14, item 4: a run that timed out says so, in plain words, even
        # when its message carries none of delegation's own words.
        return (
            "No model answered in time. Try a shorter prompt or a faster model, or "
            "pass a longer --timeout."
        )
    if not _INTERNAL.search(text):
        return "No model answered. Run onex delegate again with --verbose to see why."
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
    if _NOT_SET_UP.search(low):
        return "This computer is not set up to delegate yet. Run onex setup."
    if _TENANT_LOOKUP.search(low):
        return _ACCOUNT_UNCONFIRMED
    if "every_rung_failed" in low:
        return (
            "No model answered: every model failed. Run onex models test to see "
            "which one to fix."
        )
    return "No model answered. Run onex delegate again with --verbose to see why."


def scrub_capture_file(
    path: Path, *, redact: Callable[[str], str] | None = None
) -> str:
    """The run's capture log, scrubbed, with the file on disk rewritten to match.

    Amended 2026-12-06 (OMN-26620 Amendment 23, item 10: scrubbing
    the file on disk too): a missing file reads as empty; a file that held a secret
    is rewritten, so it keeps its 0600 mode and never holds the credential.
    Amended 2026-12-06 (OMN-26620 Amendment 23, review fix 3): bytes that are not
    UTF-8 are read as replacement characters, a file that vanishes between the
    run and this read is empty, and the rewrite replaces the file whole (a 0600
    temp file in the same folder, then ``os.replace``), never half-written.
    ``redact`` replaces the capture scrub, for the diagnostics log, which keeps
    every line and loses only the key itself.
    """
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return ""
    raw = data.decode("utf-8", errors="replace")
    scrubbed = (redact or scrub_capture_text)(raw)
    if scrubbed != raw:
        _replace_private(path, scrubbed)
    return scrubbed


def _replace_private(path: Path, text: str) -> None:
    """Write ``text`` over ``path`` in one step, the new file readable by its owner only."""
    fd, temp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(text)
        Path(temp).replace(path)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


# Amended 2026-12-06 (OMN-26620 Amendment 23, review fix 1): every key shape a
# provider issues is cut out where it sits, so the line keeps its other words.
# The shapes follow the provider-response scrubber's: sk-/sk-or-/sk-proj-, AIza,
# Google's AQ. keys (inner dots allowed, a 12-character floor so "FAQ.html"
# stays), ub_live_, the 32-hex id.secret form, fw_, hf_, nvapi-, onxk_, JWTs,
# Bearer values and a provider's own masked copy of a key.
_MASK_JOIN = r"(?:\.{2,}|\u2026|\*+)"
_SECRET_SPANS: tuple[tuple[re.Pattern[str], str], ...] = (
    # URL userinfo: scheme://user:password@host keeps only the host.
    (re.compile(r"(?i)(\b[a-z][a-z0-9+.\-]*://)[^/\s@'\"<>]+@"), r"\1[redacted]@"),
    # A key-bearing query value: ?key=, &api_key=, &token= and the like.
    (
        re.compile(
            r"(?i)([?&;](?:key|api[_-]?key|apikey|access[_-]?token|token|secret"
            r"|client[_-]?secret|password|sig|signature|auth)=)[^&#\s'\"<>]+"
        ),
        r"\1[redacted]",
    ),
    # A key header or a key-named field, written as name: value or name=value.
    (
        re.compile(
            r"(?i)\b((?:proxy-)?authorization)(\s*[:=]\s*)"
            r"(?:(?:bearer|basic|token)\s+)?[^\s'\",;]+"
        ),
        r"\1\2[redacted]",
    ),
    (
        re.compile(
            r"(?i)\b(x-api-key|x-goog-api-key|api-key|api_key|apikey|access_token"
            r"|refresh_token|client_secret|password|passwd)"
            r"(['\"]?\s*[:=]\s*['\"]?)[^\s'\",;&]+"
        ),
        r"\1\2[redacted]",
    ),
    (
        re.compile(
            r"(?<![A-Za-z0-9])(?:sk-|fw_|hf_|AQ\.|AIza|nvapi-|ub_live_)"
            r"[A-Za-z0-9_\-]{0,48}" + _MASK_JOIN + r"[A-Za-z0-9_\-]{0,12}"
        ),
        "[redacted]",
    ),
    (
        re.compile(
            r"(?i:bearer)\s+[A-Za-z0-9._~+/\-]{8,}=*"
            r"|eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"
            r"|onxk_[A-Za-z0-9_-]{16,}|AIza[0-9A-Za-z_\-]{20,}|sk-[A-Za-z0-9_\-]{16,}"
            r"|(?<![A-Za-z0-9])AQ\.(?=[A-Za-z0-9_.\-]{12,})[A-Za-z0-9_\-]+"
            r"(?:\.[A-Za-z0-9_\-]+)*|ub_live_[A-Za-z0-9_\-]{8,}"
            r"|(?<![A-Za-z0-9])[0-9A-Fa-f]{32}\.[A-Za-z0-9_\-]{8,}"
            r"|fw_[A-Za-z0-9]{12,}|hf_[A-Za-z0-9]{16,}|nvapi-[A-Za-z0-9_\-]{16,}"
        ),
        "[redacted]",
    ),
)


def redact_secret_spans(text: str) -> str:
    """``text`` with every key shape, URL userinfo and key query value cut out.

    Everything else is kept as written, so the diagnostics log a person replays
    with ``--verbose`` still reads (OMN-26620 Amendment 23, review fix 5).
    """
    for pattern, replacement in _SECRET_SPANS:
        text = pattern.sub(replacement, text)
    return text


def scrub_capture_text(text: str) -> str:
    """A run's capture log with every secret cut out or its line withheld.

    Amended 2026-12-06 (OMN-26620 Amendment 23, fixer f16, item 6): a failed run's
    --json receipt inlines this log as ``result.capture_log`` and the artifact store
    keeps a copy, and both held the credential a refusal echoed. Each line goes
    through the redaction stderr and ``result.error`` use (``sanitize_error_string``);
    a line with no secret is kept whole, so the log still reads.
    Amended 2026-12-06 (OMN-26620 Amendment 23, review fix 1): that redaction
    knows only some key shapes, so each line first has every known key shape, URL
    userinfo and key query value cut out (:func:`redact_secret_spans`); a line
    that still names a credential word is then withheld whole, as before.
    """
    from omnibase_infra.utils.util_error_sanitization import sanitize_error_string

    scrubbed: list[str] = []
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        if body:
            safe = redact_secret_spans(body)
            line = sanitize_error_string(safe, max_length=len(safe)) + line[len(body) :]
        scrubbed.append(line)
    return "".join(scrubbed)
