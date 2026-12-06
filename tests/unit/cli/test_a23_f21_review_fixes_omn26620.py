# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-26620 Amendment 23, review fixes (fixer f21).

R1  every known key shape, URL userinfo and key-bearing query values are cut out
    of a run's capture log, and a line keeps its other words where that is safe.
R2  an explicit status or class (402/credit, 429/rate, 5xx) wins over the bare
    words "api key"; a refused key is said only for a refusal.
R3  a capture file with bytes that are not UTF-8, or one that vanishes, never
    breaks the receipt; a rewrite replaces the file whole, private.
R4  the diagnostics log is read with bad bytes replaced.
R5  the diagnostics log never holds or replays a key.
R6  a shown local URL carries no userinfo and no query.
R7  "not set up" is said only for a computer that is not set up; a tenant lookup
    failure has its own line.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from omnibase_infra.handlers.delegate_plain_failure import (
    plain_delegate_failure,
    scrub_capture_file,
    scrub_capture_text,
)
from omnibase_infra.handlers.handler_delegate_human_output import (
    capture_diagnostics,
    last_diagnostic_failure,
    replay_diagnostics,
)

pytestmark = pytest.mark.unit

_AQ = "AQ.Ab8RN6Jxyzabcdefghijklmnop1234567"
_AIZA = "AIzaSyA1234567890abcdefghijklmnopqrstuv"

# (capture line, secret it carries, words the scrubbed line keeps)
_LEAKS = [
    ("got sk-or-v1-abcdef0123456789abcdef0123456789 back", "abcdef0123456789", "back"),
    (_AQ, "Ab8RN6Jxyz", ""),
    ("model said AQ.Ab8RN6J.xyzabcdefghijk1234 twice", "Ab8RN6J", "twice"),
    ("Authorization: Bearer eyJhbGciOi.abc.def", "eyJhbGciOi", ""),
    ("GET https://x.y/v1?foo=1&api_key=SECRET123 failed", "SECRET123", ""),
    ("url https://u:pw@host/x", "u:pw", "host/x"),
    (f"https://h/p?key={_AIZA}", "SyA1234567890", "https://h/p"),
    (f"x-goog-api-key: {_AIZA}", "SyA1234567890", ""),
    ("sk-proj-abcdefghijklmnopqrstuvwx1234", "abcdefghijklmnop", ""),
    ("GET https://h/p?token=tok_abcdef123 refused", "tok_abcdef123", ""),
    ("hopscotch ub_live_abcdefgh12345 refused", "ub_live_abcdefgh12345", "refused"),
    ("fireworks fw_abcdefghijkl1234 refused", "fw_abcdefghijkl1234", "refused"),
    ("hf hf_abcdefghijklmnop1234 refused", "hf_abcdefghijklmnop1234", "refused"),
    ("nvidia nvapi-abcdefghijklmnop1234 refused", "nvapi-abcdefghijklmnop", "refused"),
    (
        "glm 0123456789abcdef0123456789abcdef.SecretPart99 refused",
        "SecretPart99",
        "refused",
    ),
    ("masked sk-proj-...WxYz shown", "WxYz", "shown"),
    ("masked fw_Q7a****9Zk2 shown", "9Zk2", "shown"),
]


@pytest.mark.parametrize(("line", "secret", "kept"), _LEAKS)
def test_no_key_shape_survives_the_capture_scrub(
    line: str, secret: str, kept: str
) -> None:
    """R1."""
    out = scrub_capture_text(line + "\n")
    assert secret not in out
    assert kept in out
    assert out.endswith("\n")


@pytest.mark.parametrize("line", ["ok line", "see FAQ.html for more", "AQ.short"])
def test_a_line_with_no_secret_is_kept_whole(line: str) -> None:
    """R1: the scrub does not eat ordinary words."""
    assert scrub_capture_text(line) == line


@pytest.mark.parametrize(
    ("raw", "said"),
    [
        (
            "every_rung_failed: http 402 insufficient credits for your api key",
            "No model answered: your provider account has no credit. Add credit "
            "with your provider, then try again.",
        ),
        (
            "rate_limited: Rate limit exceeded for api key sk-x",
            "No model answered: the provider is limiting requests right now. Wait "
            "a minute and try again, or add another model.",
        ),
        (
            "http 503 service unavailable error code: 503 api key",
            "No model answered: the provider had an error. Try again later.",
        ),
        (
            # The class is the verdict: a 429 never yields provider_key_rejected.
            "provider_key_rejected OpenRouter http 429",
            "No model answered: your OpenRouter key was refused. Replace it with "
            "onex models add openrouter, then run onex models test.",
        ),
        (
            "timeout after 30s; HTTP 401 unauthorized from OpenRouter",
            "No model answered: your OpenRouter key was refused. Replace it with "
            "onex models add openrouter, then run onex models test.",
        ),
        (
            "provider_error timed out after 401s",
            "No model answered in time. Try a shorter prompt or a faster model, or "
            "pass a longer --timeout.",
        ),
        (
            "Error 429 Too Many Requests",
            "No model answered: the provider is limiting requests right now. Wait "
            "a minute and try again, or add another model.",
        ),
    ],
)
def test_status_and_class_win_over_key_words(raw: str, said: str) -> None:
    """R2."""
    assert plain_delegate_failure(raw) == said


def test_a_bad_byte_capture_file_reads_and_never_raises(tmp_path: Path) -> None:
    """R3."""
    capture = tmp_path / "c.log"
    capture.write_bytes(b"ok \xff\xfe bad\n")
    out = scrub_capture_file(capture)
    assert out.startswith("ok ") and out.endswith(" bad\n")


def test_a_vanished_capture_file_reads_as_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3: the file is there when looked for and gone when read."""
    capture = tmp_path / "c.log"
    capture.write_text("x\n")

    def gone(*_a: object, **_k: object) -> object:
        raise FileNotFoundError(str(capture))

    monkeypatch.setattr(Path, "read_text", gone)
    monkeypatch.setattr(Path, "read_bytes", gone)
    assert scrub_capture_file(capture) == ""
    assert scrub_capture_file(tmp_path / "none") == ""


def test_a_rewrite_replaces_the_file_whole_and_private(tmp_path: Path) -> None:
    """R3: never a half-written file, never a temp file left behind."""
    capture = tmp_path / "c.log"
    capture.write_bytes(f"line {_AQ}\n\xff\n".encode("latin-1"))
    capture.chmod(0o600)
    before = capture.stat().st_ino
    out = scrub_capture_file(capture)
    assert "Ab8RN6Jxyz" not in out
    assert capture.stat().st_ino != before
    assert capture.stat().st_mode & 0o777 == 0o600
    assert "Ab8RN6Jxyz" not in capture.read_text(encoding="utf-8", errors="replace")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["c.log"]


def test_a_bad_byte_diagnostics_log_still_gives_its_failure(tmp_path: Path) -> None:
    """R4."""
    log = tmp_path / "diagnostics.log"
    log.write_bytes(b"noise \xff\nonex delegate failed: boom \xfe here\n")
    assert last_diagnostic_failure(log).startswith("boom ")


def test_the_diagnostics_log_never_replays_a_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R5: --verbose shows the log with the key cut out and the rest kept."""
    log = tmp_path / "diagnostics.log"
    log.write_text(
        f"credential_rejected for the provider credential\nsent key {_AQ} out\n"
        "onex delegate failed: https://u:pw@host/x?key=abc123 refused\n",
        encoding="utf-8",
    )
    replay_diagnostics(log)
    err = capsys.readouterr().err
    assert "Ab8RN6Jxyz" not in err and "u:pw" not in err and "abc123" not in err
    assert "credential_rejected for the provider credential" in err
    assert "sent key" in err and " out" in err
    assert "pw" not in last_diagnostic_failure(log)
    assert "abc123" not in last_diagnostic_failure(log)


def test_the_diagnostics_log_on_disk_holds_no_key(tmp_path: Path) -> None:
    """R5: the file a run leaves behind is scrubbed once its capture closes."""
    log = tmp_path / "diagnostics.log"
    with capture_diagnostics(log, descriptors=(2,)):
        sys.stderr.write(f"provider echoed {_AQ}\n")
    held = log.read_text(encoding="utf-8")
    assert "Ab8RN6Jxyz" not in held and "provider echoed" in held


def test_a_shown_local_url_has_no_userinfo_or_query() -> None:
    """R6."""
    out = plain_delegate_failure(
        "no_rung_reachable: health probe failed "
        "http://u:pw@127.0.0.1:8000/v1/chat/completions?key=abc123"
    )
    assert "http://127.0.0.1:8000" in out
    assert "pw" not in out and "abc123" not in out and "?" not in out


_ACCOUNT = (
    "onex could not confirm your account just now. Try again; if it keeps "
    "failing, sign in again with onex login."
)


@pytest.mark.parametrize(
    ("raw", "said"),
    [
        ("tenant_unknown: tenant not found", _ACCOUNT),
        ("every_rung_failed tenant_unknown", _ACCOUNT),
        (
            "delegate refused: this install has never minted a tenant identity, so "
            "there is no tenant to stamp on the request. Run `onex local init` once "
            "on this machine.",
            "This computer is not set up to delegate yet. Run onex setup.",
        ),
        (
            "every_rung_failed: the tenant registry answered slowly",
            "No model answered: every model failed. Run onex models test to see "
            "which one to fix.",
        ),
    ],
)
def test_not_set_up_is_said_only_when_it_is_so(raw: str, said: str) -> None:
    """R7."""
    out = plain_delegate_failure(raw)
    assert out == said
    assert "machine" not in out
