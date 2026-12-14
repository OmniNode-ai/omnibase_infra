# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27121: the CI and stability brokers carry a container memory limit and no swap.

On the dev host at 2026-12-13T20:26Z the brokers held 27 GB of its swap and only the dev broker had a limit: the CI broker held
3.3 GB and the stability broker 2.8 GB of cold seastar arena in swap. The dev broker and the HA member already pin the limit at
the arena plus 2G for the process outside it, with ``memswap_limit == mem_limit`` so the arena cannot be paged out. These tests
hold the two brokers to the same shape.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.unit.docker.test_ci_bus_redpanda_memory_budget import _gib

pytestmark = [pytest.mark.unit]

ROOT = Path(__file__).resolve().parents[3]
(CI_BUS,) = (ROOT / "docker").glob("docker-compose.ci-b*.yml")
(STABILITY,) = (ROOT / "docker").glob("docker-compose.stability-t*.yml")

#: GiB the broker process needs outside the seastar arena.
PROCESS_HEADROOM_GIB = 2.0
_DEFAULT = re.compile(r"\$\{[A-Z0-9_]+:-([0-9.]+[BKMGTbkmgt]?)\}")


def _broker(path: Path) -> dict[str, Any]:
    """The ``redpanda`` service, with Compose's ``!override`` and ``!reset`` tags read as plain values."""
    text = re.sub(r"!(?:override|reset)[ \t]*", "", path.read_text())
    broker = yaml.safe_load(text)["services"]["redpanda"]
    assert isinstance(broker, dict)
    return broker


def _size_gib(value: object) -> float:
    """GiB of a Compose size, or of the default of a ``${VAR:-size}`` reference; docker's ``6g`` and seastar's ``4G`` read alike."""
    text = str(value)
    match = _DEFAULT.fullmatch(text)
    return _gib((match.group(1) if match else text).upper().removesuffix("B") or "0")


def _arena_gib(broker: dict[str, Any]) -> float:
    tokens = " ".join(str(token) for token in broker["command"]).split()
    return _size_gib(tokens[tokens.index("--memory") + 1])


@pytest.mark.parametrize("path", [CI_BUS, STABILITY], ids=["ci", "stability"])
def test_the_broker_declares_a_limit_over_its_arena_and_refuses_swap(
    path: Path,
) -> None:
    broker = _broker(path)
    assert "mem_limit" in broker, "the broker must carry a container memory limit"
    assert broker["mem_limit"] == broker["memswap_limit"], "swap is refused"
    assert _size_gib(broker["mem_limit"]) >= _arena_gib(broker) + PROCESS_HEADROOM_GIB


def test_the_limits_are_the_arena_plus_two_gib() -> None:
    assert _size_gib(_broker(CI_BUS)["mem_limit"]) == 6.0
    assert _size_gib(_broker(STABILITY)["mem_limit"]) == 14.0
