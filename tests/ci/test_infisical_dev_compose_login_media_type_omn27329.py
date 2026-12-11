# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Every universal-auth login this repo sends is a JSON body (OMN-27329).

Cause read from the dev Infisical on the lab dev host (port 8880, image v0.146.0-postgres):
a login POST sent as ``multipart/form-data`` (``curl -F``) is rejected inside the
server with ``FST_ERR_CTP_INVALID_MEDIA_TYPE`` (415) and answered as HTTP 500
"Something went wrong". The same identity sent as ``application/json`` answers
200. The server and its compose are healthy; the 500 is the caller's media type.
This guard fails any repository caller that sends the login in another shape.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[2]
_LOGIN = "auth/universal-auth/login"
_SCAN_DIRS = ("src", "scripts", ".github")
_SUFFIXES = {".py", ".sh", ".yml", ".yaml"}
_JSON_TYPE = re.compile(r"application/json", re.IGNORECASE)
_FORM_FLAG = re.compile(
    r"(^|\s)(-F|--form|--form-string)\b|\bfiles\s*=|\bMultipartEncoder\b"
)


def _login_callers() -> list[Path]:
    found: list[Path] = []
    for top in _SCAN_DIRS:
        for path in sorted((_ROOT / top).rglob("*")):
            if path.suffix not in _SUFFIXES or not path.is_file():
                continue
            if _LOGIN in path.read_text(encoding="utf-8", errors="replace"):
                found.append(path)
    return found


def login_media_type_problems(text: str) -> list[str]:
    """Return the reasons a caller's text sends the login in a shape the server answers 500 to."""
    problems: list[str] = []
    if _LOGIN not in text:
        return problems
    if not _JSON_TYPE.search(text):
        problems.append("no application/json content type")
    if _FORM_FLAG.search(text):
        problems.append("sends a multipart form")
    return problems


def test_infisical_dev_compose_login_guard_flags_a_multipart_caller() -> None:
    bad = "curl -X POST http://h:8880/api/v1/auth/universal-auth/login -F clientId=a -F clientSecret=b"
    good = (
        "curl -X POST http://h:8880/api/v1/auth/universal-auth/login "
        '-H "Content-Type: application/json" -d \'{"clientId":"a","clientSecret":"b"}\''
    )
    assert login_media_type_problems(bad) == [
        "no application/json content type",
        "sends a multipart form",
    ]
    assert login_media_type_problems(good) == []


def test_infisical_dev_compose_login_callers_are_found() -> None:
    names = {p.name for p in _login_callers()}
    assert {
        "system_health_check.sh",
        "action.yml",
        "runtime_host_store_env.py",
    } <= names


def test_infisical_dev_compose_every_login_caller_sends_json() -> None:
    offenders = {
        str(p.relative_to(_ROOT)): problems
        for p in _login_callers()
        if (
            problems := login_media_type_problems(
                p.read_text(encoding="utf-8", errors="replace")
            )
        )
    }
    assert offenders == {}
