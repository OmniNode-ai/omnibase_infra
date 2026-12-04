# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26890: ``uv.lock`` may not resolve a package below omnimarket's ``>=`` floor.

Incident: ``uv.lock`` held boto3 1.42.50 and cryptography 50.0.0 while omnimarket
declares ``boto3>=1.43.0`` and ``cryptography>=50.0.1``. Every host's dispatch
venv is built from this lock, so ``onex-host-reconcile`` reported
``venv:omnimarket-floor UNHEALTHY`` and exited 2 every hour on h051 and h202.

The floors are spelled here, so the check runs on a runner with no omnimarket
clone. ``declared_floors`` reads the same floors from a pyproject's dependency
strings, so a floor that moves in omnimarket is a one-line edit here.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

UV_LOCK = Path(__file__).resolve().parents[2] / "uv.lock"

OMNIMARKET_FLOORS: dict[str, str] = {
    "boto3": "1.43.0",
    "cryptography": "50.0.1",
}

# core 0.47.85 blocks the internal onex commands (lab-work, scm, ticket, ledger)
# by name, so the own-key check exits 2 "No such command lab-work"; 0.47.86
# (OMN-26518) resolves them.
CORE_FLOOR: dict[str, str] = {"omnibase-core": "0.47.86"}

_FLOOR_PATTERN = re.compile(
    r"^([A-Za-z0-9_.-]+)\s*(?:\[[^\]]*\])?\s*>=\s*([0-9][0-9.]*)"
)


def _version_tuple(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def below_floor(version: str, floor: str) -> bool:
    return _version_tuple(version) < _version_tuple(floor)


def lock_violations(lock: dict[str, object], floors: dict[str, str]) -> list[str]:
    """Each lock entry resolved below its floor, or a floored package the lock lacks."""
    packages = lock["package"]
    assert isinstance(packages, list)
    problems: list[str] = []
    for name, floor in floors.items():
        versions = [p["version"] for p in packages if p["name"] == name]
        if not versions:
            problems.append(f"{name}: no entry in the lock")
        problems.extend(
            f"{name} {version} is below the floor {floor}"
            for version in versions
            if below_floor(version, floor)
        )
    return problems


def declared_floors(pyproject: dict[str, object], names: set[str]) -> dict[str, str]:
    """The ``>=`` floors a pyproject's dependency strings declare for ``names``."""
    project = pyproject["project"]
    assert isinstance(project, dict)
    requirements: list[str] = list(project.get("dependencies", []))
    for extra in project.get("optional-dependencies", {}).values():
        requirements.extend(extra)
    floors: dict[str, str] = {}
    for requirement in requirements:
        match = _FLOOR_PATTERN.match(requirement.strip())
        if match and match.group(1).lower() in names:
            floors[match.group(1).lower()] = match.group(2)
    return floors


def _lock_with(versions: dict[str, str]) -> dict[str, object]:
    return {"package": [{"name": n, "version": v} for n, v in versions.items()]}


def test_lock_at_the_recorded_bad_versions_is_refused() -> None:
    bad = _lock_with({"boto3": "1.42.50", "cryptography": "50.0.0"})
    assert lock_violations(bad, OMNIMARKET_FLOORS) == [
        "boto3 1.42.50 is below the floor 1.43.0",
        "cryptography 50.0.0 is below the floor 50.0.1",
    ]


def test_lock_at_the_refreshed_versions_is_accepted() -> None:
    good = _lock_with({"boto3": "1.44.18", "cryptography": "50.0.2"})
    assert lock_violations(good, OMNIMARKET_FLOORS) == []


def test_lock_at_the_floor_exactly_is_accepted() -> None:
    edge = _lock_with({"boto3": "1.43.0", "cryptography": "50.0.1"})
    assert lock_violations(edge, OMNIMARKET_FLOORS) == []


def test_floored_package_missing_from_the_lock_is_refused() -> None:
    assert lock_violations(_lock_with({"boto3": "1.44.18"}), OMNIMARKET_FLOORS) == [
        "cryptography: no entry in the lock"
    ]


def test_floor_reader_reads_dependency_strings() -> None:
    pyproject = {
        "project": {
            "dependencies": ["cryptography>=50.0.1,<51.0.0", "other>=1.0"],
            "optional-dependencies": {"aws": ["boto3>=1.43.0,<2.0.0"]},
        }
    }
    assert declared_floors(pyproject, set(OMNIMARKET_FLOORS)) == OMNIMARKET_FLOORS


def test_uv_lock_meets_omnimarket_floors() -> None:
    with UV_LOCK.open("rb") as handle:
        lock = tomllib.load(handle)
    assert lock_violations(lock, OMNIMARKET_FLOORS) == []


def test_core_at_0_47_85_is_refused() -> None:
    bad = _lock_with({"omnibase-core": "0.47.85"})
    assert lock_violations(bad, CORE_FLOOR) == [
        "omnibase-core 0.47.85 is below the floor 0.47.86"
    ]


def test_uv_lock_core_resolves_internal_onex_commands() -> None:
    with UV_LOCK.open("rb") as handle:
        lock = tomllib.load(handle)
    assert lock_violations(lock, CORE_FLOOR) == []
