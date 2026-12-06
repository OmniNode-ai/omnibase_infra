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
from pathlib import Path
from urllib.parse import urlsplit

__all__ = ["plain_delegate_failure", "scrub_capture_text"]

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
_KEY_REFUSED = re.compile(r"provider_key_rejected")
#: A run that ran out of time (A23 fixer f14, item 4).
_TIMED_OUT = re.compile(r"\btimeout\b|timed out|execution budget")
# Amended 2026-12-06 (OMN-26620 Amendment 23, fixer f1, items 1 and 2): a provider's
# own words are classified before anything else, and never echoed.
_KEY_TEXT = re.compile(
    r"(?<![:\d.])\b40[13]\b|api[ _-]?key|invalid[ _-]key|unauthori[sz]ed"
)
_NO_CREDIT = re.compile(
    r"(?<![:\d.])\b402\b|insufficient[ _]credits?|insufficient_quota|no credits?"
    r"|out of credits?|payment required"
)
_RATE_LIMITED = re.compile(r"\bhttp 429\b|'429 |rate_limited|too many requests")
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
    if _KEY_REFUSED.search(low) or _KEY_TEXT.search(low):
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
    if "tenant" in low:
        return "This machine is not set up to delegate yet. Run onex setup."
    if "every_rung_failed" in low:
        return (
            "No model answered: every model failed. Run onex models test to see "
            "which one to fix."
        )
    return "No model answered. Run onex delegate again with --verbose to see why."


def scrub_capture_file(path: Path) -> str:
    """The run's capture log, scrubbed, with the file on disk rewritten to match.

    Amended 2026-12-06 (OMN-26620 Amendment 23, item 10: scrubbing
    the file on disk too): a missing file reads as empty; a file that held a secret
    is rewritten in place, so it keeps its 0600 mode and never holds the credential.
    """
    if not path.exists():
        return ""
    raw = path.read_text(encoding="utf-8")
    scrubbed = scrub_capture_text(raw)
    if scrubbed != raw:
        path.write_text(scrubbed, encoding="utf-8")
    return scrubbed


def scrub_capture_text(text: str) -> str:
    """A run's capture log with every line that carries a secret withheld.

    Amended 2026-12-06 (OMN-26620 Amendment 23, fixer f16, item 6): a failed run's
    --json receipt inlines this log as ``result.capture_log`` and the artifact store
    keeps a copy, and both held the credential a refusal echoed. Each line goes
    through the redaction stderr and ``result.error`` use (``sanitize_error_string``);
    a line with no secret is kept whole, so the log still reads.
    """
    from omnibase_infra.utils.util_error_sanitization import sanitize_error_string

    scrubbed: list[str] = []
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        if body:
            line = sanitize_error_string(body, max_length=len(body)) + line[len(body) :]
        scrubbed.append(line)
    return "".join(scrubbed)
