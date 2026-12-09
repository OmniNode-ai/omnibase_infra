# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26316: the boot contract-registration pass hands the loop back per contract.

Measured on the dev runtime of 2026-12-09 (omnibase_infra b5c84ce97, log line
``health probe answered off-loop: event loop ran no task for 10.4s``): the loop
thread stack read ``read_text <- build_registered_events
(handler_package_announcer.py:538) <- bootstrap (service_kernel.py:5116)``. The
kernel built every contract's registration event in one synchronous call.
"""

from __future__ import annotations

import ast
import asyncio
from collections.abc import Iterable
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from uuid import uuid4

import pytest

from omnibase_infra.handlers import handler_package_announcer as announcer

pytestmark = pytest.mark.unit

_KERNEL = (
    Path(announcer.__file__).resolve().parents[1] / "runtime" / "service_kernel.py"
)


def test_kernel_does_not_call_the_synchronous_pass() -> None:
    """The kernel never calls build_registered_events (one sync pass over every contract)."""
    tree = ast.parse(_KERNEL.read_text(encoding="utf-8"))
    sync_calls = [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "build_registered_events"
    ]
    assert sync_calls == []
    awaited = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "register_contracts_per_turn"
    ]
    assert awaited, "the kernel does not register contracts through the per-turn pass"


@pytest.mark.asyncio
async def test_per_turn_pass_keeps_the_loop_ticking(tmp_path: Path) -> None:
    """A loop-side ticker advances at least once per contract during the pass."""
    ticks_at_register: list[int] = []
    ticks = 0
    done = False

    async def ticker() -> None:
        nonlocal ticks
        while not done:
            ticks += 1
            await asyncio.sleep(0)

    contracts = []
    for i in range(20):
        path = tmp_path / f"c{i}.yaml"
        path.write_text("name: x\n", encoding="utf-8")
        contracts.append(
            SimpleNamespace(
                contract_path=path,
                name=path.stem,
                contract_content_hash="h",
                contract_version=SimpleNamespace(major=1, minor=0, patch=0),
            )
        )

    class _Router:
        async def register_announced(
            self, event: object, correlation_id: object, *, topic: str
        ) -> None:
            ticks_at_register.append(ticks)

    task = asyncio.create_task(ticker())
    await announcer.register_contracts_per_turn(
        cast("Iterable[announcer.ModelDiscoveredContract]", contracts),
        uuid4(),
        _Router(),
        "topic",
    )
    done = True
    await task
    assert len(ticks_at_register) == 20
    assert all(b > a for a, b in pairwise(ticks_at_register))
