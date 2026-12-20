# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Canary producer declarations for OMN-26867.

The four systemd canary timers must declare a unit whose service runs the
expected node, the five chain-canary workflows must declare a scheduled
cron trigger, and the two dead candidates must still have no caller.
"""

from __future__ import annotations

import configparser
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

_REPO = Path(__file__).resolve().parents[3]

# (directory under deploy/, OnCalendar fragment, node named by ExecStart)
_TIMER_CASES = [
    (
        "c11-negative-paths",
        "*-*-* *:10:00",
        "node_c11_negative_paths_effect",
    ),
    (
        "c12-provider-catalogue",
        "*-*-* *:27:00",
        "node_c12_provider_catalogue_effect",
    ),
    (
        "c16-receipt-identity",
        "*-*-* 03,09,15,21:29:00",
        "node_c16_receipt_identity_effect",
    ),
    (
        "c28-consumer-flow",
        "*-*-* *:03:00",
        "node_c28_consumer_flow_effect",
    ),
]

_WORKFLOW_NAMES = [
    "chain-canary.yml",
    "chain-canary-c11-negative-paths.yml",
    "chain-canary-c12-provider-catalogue.yml",
    "chain-canary-c16-receipt-identity.yml",
    "chain-canary-c28-consumer-flow.yml",
]

_CREDENTIAL_STORE_KEY = "--credential-store-key"
_CREDENTIAL_STORE_KEY_DEFINERS = (
    _REPO / "src" / "omnibase_infra" / "handlers" / "c16_credential_store.py",
)
_C13_PROBE = _REPO / "scripts" / "ci" / "c13_customer_local_probe.py"
_SEARCH_ROOTS = (
    _REPO / ".github",
    _REPO / "deploy",
    _REPO / "src",
    _REPO / "scripts" / "ci",
)
_SEARCH_SUFFIXES = frozenset({".yml", ".yaml", ".service", ".timer", ".sh", ".py"})


def _read_unit(path: Path) -> configparser.ConfigParser:
    """Read case-sensitive systemd keys without interpreting shell variables."""
    parser = configparser.ConfigParser(
        strict=False, interpolation=None, delimiters=("=",)
    )
    parser.optionxform = str
    parser.read_string(path.read_text(encoding="utf-8"))
    return parser


def _find_needle_outside(needle: str, *, excluded: set[Path]) -> list[Path]:
    """Return files under the search roots containing ``needle``.

    Files in ``excluded`` (the defining files themselves) are skipped.
    """
    excluded_resolved = {path.resolve() for path in excluded}
    offenders: list[Path] = []
    for root in _SEARCH_ROOTS:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix not in _SEARCH_SUFFIXES:
                continue
            if path.resolve() in excluded_resolved:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if needle in text:
                offenders.append(path)
    return offenders


@pytest.mark.parametrize(
    ("dir_name", "on_calendar_fragment", "expected_node"),
    _TIMER_CASES,
    ids=[case[0] for case in _TIMER_CASES],
)
def test_canary_timer_declares_unit_and_service_runs_node(
    dir_name: str, on_calendar_fragment: str, expected_node: str
) -> None:
    timer_path = _REPO / "deploy" / dir_name / f"onex-{dir_name}.timer"
    assert timer_path.is_file(), f"missing timer: {timer_path}"

    timer = _read_unit(timer_path)
    assert timer.has_section("Timer"), f"{timer_path} has no [Timer] section"

    on_calendar = timer.get("Timer", "OnCalendar", fallback="").strip()
    assert on_calendar, f"{timer_path} has an empty OnCalendar"
    assert on_calendar_fragment in on_calendar, (
        f"{timer_path} OnCalendar {on_calendar!r} "
        f"does not contain {on_calendar_fragment!r}"
    )

    unit_name = timer.get("Timer", "Unit", fallback="").strip()
    assert unit_name, f"{timer_path} has an empty Unit="
    assert unit_name == f"onex-{dir_name}.service", (
        f"{timer_path} Unit= is {unit_name!r}, expected 'onex-{dir_name}.service'"
    )

    service_path = timer_path.parent / unit_name
    assert service_path.is_file(), f"missing service for {timer_path}: {service_path}"

    service = _read_unit(service_path)
    assert service.has_section("Service"), f"{service_path} has no [Service] section"
    exec_start = service.get("Service", "ExecStart", fallback="")
    assert exec_start.strip(), f"{service_path} has an empty ExecStart"
    assert expected_node in exec_start, (
        f"{service_path} ExecStart {exec_start!r} does not name {expected_node!r}"
    )


@pytest.mark.parametrize("workflow_name", _WORKFLOW_NAMES, ids=_WORKFLOW_NAMES)
def test_canary_workflow_declares_schedule_cron(workflow_name: str) -> None:
    workflow_path = _REPO / ".github" / "workflows" / workflow_name
    assert workflow_path.is_file(), f"missing workflow: {workflow_path}"

    parsed = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    assert isinstance(parsed, dict), f"{workflow_path} did not parse to a mapping"

    # PyYAML parses the bare key ``on`` as boolean True.
    if True in parsed:
        triggers = parsed[True]
    elif "on" in parsed:
        triggers = parsed["on"]
    else:
        triggers = None
    assert isinstance(triggers, dict), (
        f"{workflow_path} has no mapping of triggers under 'on'"
    )

    schedule = triggers.get("schedule")
    assert isinstance(schedule, list) and schedule, (
        f"{workflow_path} has no non-empty schedule trigger"
    )

    crons = [
        entry["cron"]
        for entry in schedule
        if isinstance(entry, dict)
        and isinstance(entry.get("cron"), str)
        and entry["cron"].strip()
    ]
    assert crons, f"{workflow_path} schedule has no non-empty cron entry"


def test_dead_canary_candidates_have_no_caller() -> None:
    """Dead candidates must still have no caller.

    This test must be deleted when a caller lands for either dead
    candidate: a workflow, unit, script, or other file under .github,
    deploy, src, or scripts/ci that passes --credential-store-key, or
    that names scripts/ci/c13_customer_local_probe.py. Until then, the
    only occurrences of --credential-store-key are its definition in
    handlers/c16_credential_store.py, and c13_customer_local_probe.py is named by
    no workflow or unit (only .pre-commit-config.yaml, which is outside
    the searched roots, names it).
    """
    for definer in _CREDENTIAL_STORE_KEY_DEFINERS:
        assert definer.is_file(), f"missing defining file: {definer}"
        assert _CREDENTIAL_STORE_KEY in definer.read_text(encoding="utf-8"), (
            f"{definer} no longer defines {_CREDENTIAL_STORE_KEY}"
        )
    assert _C13_PROBE.is_file(), f"missing probe: {_C13_PROBE}"

    option_offenders = _find_needle_outside(
        _CREDENTIAL_STORE_KEY, excluded=set(_CREDENTIAL_STORE_KEY_DEFINERS)
    )
    assert option_offenders == [], (
        f"{_CREDENTIAL_STORE_KEY} appears outside its defining files: "
        f"{option_offenders}"
    )

    c13_offenders = _find_needle_outside(_C13_PROBE.name, excluded={_C13_PROBE})
    assert c13_offenders == [], (
        f"{_C13_PROBE.name} is named outside itself: {c13_offenders}"
    )
