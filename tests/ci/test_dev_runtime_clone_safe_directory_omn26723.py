# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The dev runtime's git trusts the product clones it reads (OMN-26723).

THE RECORDED REFUSAL
--------------------
In ``omninode-runtime`` on dev, ``git -C /app/omnimarket log -1`` fails with
``fatal: detected dubious ownership in repository at '/app/omnimarket'``. The clone is a
bind mount (OMN-26725) of a host directory owned by the host's operator account, and the
container's user is another uid, so git refuses to read it. The Done guard's freshness
measure then cannot read the clone and the write is refused ``PRODUCT_CLONE_NOT_FRESH``.

THE DECLARED SETTING
--------------------
Each Done-guard service declares ``safe.directory`` for every mounted clone through git's
own environment configuration (``GIT_CONFIG_COUNT`` with ``GIT_CONFIG_KEY_<n>`` and
``GIT_CONFIG_VALUE_<n>``), so no host file and no image layer carries it. The mounts are
read-only, so trusting them lets git read and never write.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.ci.test_dev_runtime_scope_clones_omn25709 import (
    HOSTS,
    _clone_mounts,
)
from tests.helpers.lane_overlay_fixtures import load_compose

pytestmark = [pytest.mark.unit]


def _environment(path: Path, service: str) -> dict[str, str]:
    raw = load_compose(path)["services"][service].get("environment", {})
    if isinstance(raw, list):
        pairs = (str(item).partition("=") for item in raw)
        return {k: v for k, _, v in pairs}
    assert isinstance(raw, dict)
    return {str(k): "" if v is None else str(v) for k, v in raw.items()}


def _safe_directories(env: dict[str, str]) -> list[str]:
    count = int(env.get("GIT_CONFIG_COUNT", "0"))
    found: list[str] = []
    for index in range(count):
        if env.get(f"GIT_CONFIG_KEY_{index}") == "safe.directory":
            found.append(env[f"GIT_CONFIG_VALUE_{index}"])
    return found


@pytest.mark.parametrize(("path", "service"), HOSTS, ids=[h[1] for h in HOSTS])
def test_every_mounted_clone_is_a_declared_safe_directory(
    path: Path, service: str
) -> None:
    targets = sorted(_clone_mounts(path, service))
    assert targets
    assert sorted(_safe_directories(_environment(path, service))) == targets


@pytest.mark.parametrize(("path", "service"), HOSTS, ids=[h[1] for h in HOSTS])
def test_safe_directory_count_matches_the_entries_declared(
    path: Path, service: str
) -> None:
    env = _environment(path, service)
    declared = {
        k for k in env if k.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"))
    }
    assert len(declared) == 2 * int(env.get("GIT_CONFIG_COUNT", "0"))


def test_no_wildcard_safe_directory_is_declared() -> None:
    for path, service in HOSTS:
        assert "*" not in _safe_directories(_environment(path, service))
