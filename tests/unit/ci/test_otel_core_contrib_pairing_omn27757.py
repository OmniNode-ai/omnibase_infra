# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-27757: the OpenTelemetry core caps move with the instrumentation caps.

OpenTelemetry releases its core packages (api, sdk, exporters) as 1.N and its
contrib instrumentation as 0.(N+21)bK, and each instrumentation release pins
the matching core. When pyproject.toml admitted core ``<2.0.0`` while holding
instrumentation ``<0.67``, pip first took core 1.46 (which pairs with 0.67),
found no admitted instrumentation for it, and backtracked. Unpinned, pip
backtracks the root instead: ``pipx install omninode-onex`` installed the
release BEFORE the newest one (0.0.4, with the sign-in gate on, when 0.0.5 was
newest), and the C13 and C14 customer-local probes read "Sign in first".

These tests read the real pyproject.toml and uv.lock and fail while a core cap
and the instrumentation cap stop pairing, or the lock leaves the declared range.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.version import Version

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
#: contrib 0.(N + offset) pairs with core 1.N (0.66b3 with 1.45.3, 0.67b2 with 1.46.2).
CONTRIB_MINOR_OFFSET = 21
CORE = (
    "opentelemetry-api",
    "opentelemetry-sdk",
    "opentelemetry-exporter-otlp-proto-http",
)


def _requirements() -> dict[str, Requirement]:
    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    parsed = [Requirement(entry) for entry in pyproject["project"]["dependencies"]]
    return {r.name: r for r in parsed if r.name.startswith("opentelemetry-")}


def _upper_bound(requirement: Requirement) -> Version:
    caps = [Version(s.version) for s in requirement.specifier if s.operator == "<"]
    assert len(caps) == 1, f"{requirement} must carry exactly one '<' cap"
    return caps[0]


def _instrumentation_cap() -> Version:
    caps = {
        name: _upper_bound(req)
        for name, req in _requirements().items()
        if name.startswith("opentelemetry-instrumentation")
    }
    assert caps, "no opentelemetry-instrumentation dependency found"
    assert len(set(caps.values())) == 1, f"instrumentation caps differ: {caps}"
    return next(iter(caps.values()))


def test_core_caps_pair_with_the_instrumentation_cap() -> None:
    contrib_cap = _instrumentation_cap()
    expected = Version(f"1.{contrib_cap.minor - CONTRIB_MINOR_OFFSET}")
    requirements = _requirements()
    for name in CORE:
        assert name in requirements, f"{name} missing from pyproject.toml"
        cap = _upper_bound(requirements[name])
        assert cap == expected, (
            f"{name} is capped below {cap}, but instrumentation <{contrib_cap} "
            f"only pairs with core below {expected}; an unpaired cap makes pip "
            "backtrack the customer's omninode-onex to an older release"
        )


def test_lock_sits_inside_the_declared_core_range() -> None:
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = {p["name"]: Version(str(p["version"])) for p in lock["package"]}
    requirements = _requirements()
    for name in CORE:
        assert locked[name] in requirements[name].specifier, (
            f"uv.lock holds {name} {locked[name]}, outside {requirements[name].specifier}"
        )
