# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27559: a container memory limit below the service's declared need is refused, 8g included.

An 8 GB limit on a service that needs more stalled a blocker (operator RULING 2026-12-07T00:11:46Z). The need of
each service lives in ``config/service_memory_needs.yaml``; this file holds the refusal and runs it over every
compose service that declares a memory limit. A service with no declared need fails by name, never skips.
"""

from __future__ import annotations

from fnmatch import fnmatchcase
from pathlib import Path

import pytest

from tests.ci._service_memory_need import (
    MemoryNeedError,
    check_memory_limit,
    compose_memory_limits,
    family,
    load_needs,
    to_bytes,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
GIB = 1 << 30


def test_memory_limit_8gb_refused() -> None:
    needs = {"big-service": 16 * GIB}
    with pytest.raises(MemoryNeedError, match="big-service") as refused:
        check_memory_limit("big-service", "8g", needs)
    assert "8g" in str(refused.value)


def test_memory_limit_sufficient_passes() -> None:
    needs = {"big-service": 16 * GIB}
    check_memory_limit("big-service", "16g", needs)
    check_memory_limit("big-service", "24576M", needs)
    check_memory_limit(
        "big-service-3", "16g", needs
    )  # replica suffix resolves to the family


def test_memory_limit_without_declared_need_fails_closed_naming_the_service() -> None:
    with pytest.raises(MemoryNeedError, match=r"mystery-service.*no declared need"):
        check_memory_limit("mystery-service", "64g", {"big-service": GIB})


@pytest.mark.parametrize(
    ("value", "expected"),
    [("8g", 8 * GIB), ("512M", 512 << 20), ("0.5g", GIB // 2), (1024, 1024)],
)
def test_size_parser_positive_controls(value: str | int, expected: int) -> None:
    assert to_bytes(value) == expected


def test_every_compose_memory_limit_covers_its_declared_need() -> None:
    needs = load_needs(REPO_ROOT / "config" / "service_memory_needs.yaml")
    limits = compose_memory_limits(REPO_ROOT / "docker")
    assert limits, "no compose memory limits found; the scan is blind"
    failures: list[str] = []
    for source, service, limit in limits:
        try:
            check_memory_limit(service, limit, needs)
        except MemoryNeedError as error:
            failures.append(f"{source}: {error}")
    assert not failures, "\n".join(failures)


def test_every_declared_need_belongs_to_a_service_with_a_limit() -> None:
    needs = load_needs(REPO_ROOT / "config" / "service_memory_needs.yaml")
    services = [s for _, s, _ in compose_memory_limits(REPO_ROOT / "docker")]
    unused = [
        name
        for name in needs
        if not any(
            fnmatchcase(s, name) or fnmatchcase(family(s), name) for s in services
        )
    ]
    assert not unused, unused
