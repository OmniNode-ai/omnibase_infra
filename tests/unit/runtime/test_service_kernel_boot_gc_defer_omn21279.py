# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""No full garbage collection runs on the boot event loop while the kernel wires (OMN-21279).

OMN-26336 froze the wired graph so no collection AFTER the engine freeze walks it. The
heap grows through discovery and wiring before that freeze, and CPython runs a full
(generation 2) collection each time the long-lived set has grown by a quarter. On the
dev runtime's one core a collection near the end of wiring walks over a million objects
and holds the loop for about a second. The sampler cannot name it: the collecting
thread holds the interpreter lock, so the sampler gets no turn before the hold ends and
reports the call ``unsampled`` (composed-runtime-boot, 1.06 s over the 1 s bound).

``bootstrap`` raises the generation 2 threshold for the boot (``ModelBootClock.defer_full_gc``)
and the engine freeze that moves the heap to the permanent generation puts it back. Young generations still collect, so cyclic boot garbage does
not pile up. This reads the real helpers through ``gc.callbacks`` and the bootstrap
coroutine's own source.
"""

from __future__ import annotations

import ast
import gc
from collections.abc import Iterator
from pathlib import Path

import pytest

from omnibase_infra.models.node_announce.model_boot_clock import (
    DEFERRED_FULL_GC_THRESHOLD,
    ModelBootClock,
)
from omnibase_infra.runtime import service_kernel
from omnibase_infra.runtime.message_dispatch_engine import MessageDispatchEngine

_RETAINED_OBJECTS = 400_000
_DEFAULT_THRESHOLD = (700, 10, 10)


@pytest.fixture
def empty_long_lived_set() -> Iterator[None]:
    """Make the next full collection fire as soon as the heap has grown at all."""
    previous = gc.get_threshold()
    gc.collect()
    gc.freeze()
    gc.collect()
    gc.set_threshold(*_DEFAULT_THRESHOLD)
    try:
        yield
    finally:
        gc.set_threshold(*previous)
        gc.unfreeze()


def _generations_collected_while_retaining() -> set[int]:
    seen: set[int] = set()

    def watch(phase: str, info: dict[str, int]) -> None:
        if phase == "start":
            seen.add(info["generation"])

    gc.callbacks.append(watch)
    try:
        retained = [[] for _ in range(_RETAINED_OBJECTS)]
    finally:
        gc.callbacks.remove(watch)
    assert len(retained) == _RETAINED_OBJECTS
    return seen


@pytest.mark.unit
def test_default_thresholds_run_a_full_collection_while_the_heap_grows(
    empty_long_lived_set: None,
) -> None:
    """Positive control: the collection the boot has to avoid does happen by default."""
    assert 2 in _generations_collected_while_retaining()


@pytest.mark.unit
def test_deferring_runs_no_full_collection_while_the_heap_grows(
    empty_long_lived_set: None,
) -> None:
    ModelBootClock.defer_full_gc()
    try:
        collected = _generations_collected_while_retaining()
    finally:
        ModelBootClock.restore_gc()

    assert 2 not in collected
    assert 0 in collected


@pytest.mark.unit
def test_freezing_the_engine_heap_puts_the_thresholds_back() -> None:
    before = gc.get_threshold()
    ModelBootClock.defer_full_gc()
    ModelBootClock.defer_full_gc()
    try:
        assert gc.get_threshold()[:2] == before[:2]
        assert gc.get_threshold()[2] == DEFERRED_FULL_GC_THRESHOLD
        MessageDispatchEngine().freeze(freeze_gc_heap=True)
        restored = gc.get_threshold()
    finally:
        gc.unfreeze()
        ModelBootClock.restore_gc()

    assert restored == before
    assert gc.get_threshold() == before


@pytest.mark.unit
def test_freezing_without_the_heap_flag_leaves_the_deferral_in_place() -> None:
    before = gc.get_threshold()
    ModelBootClock.defer_full_gc()
    try:
        MessageDispatchEngine().freeze()
        assert gc.get_threshold()[2] == DEFERRED_FULL_GC_THRESHOLD
    finally:
        ModelBootClock.restore_gc()

    assert gc.get_threshold() == before


@pytest.mark.unit
def test_reset_puts_the_thresholds_back() -> None:
    before = gc.get_threshold()
    ModelBootClock.defer_full_gc()
    ModelBootClock.reset()

    assert gc.get_threshold() == before


def _bootstrap() -> ast.AsyncFunctionDef:
    source = Path(service_kernel.__file__).read_text(encoding="utf-8")
    return next(
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "bootstrap"
    )


def _call_lines(function: ast.AsyncFunctionDef, name: str) -> list[int]:
    lines: list[int] = []
    for node in ast.walk(function):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if (isinstance(func, ast.Name) and func.id == name) or (
            isinstance(func, ast.Attribute) and func.attr == name
        ):
            lines.append(node.lineno)
    return sorted(lines)


def _name_lines(function: ast.AsyncFunctionDef, name: str) -> list[int]:
    return sorted(
        node.lineno
        for node in ast.walk(function)
        if isinstance(node, ast.Name) and node.id == name
    )


@pytest.mark.unit
def test_bootstrap_defers_before_step0_and_discovery_and_the_engine_freezes_the_heap() -> (
    None
):
    bootstrap = _bootstrap()
    defers = _call_lines(bootstrap, "defer_full_gc")
    freezes = _call_lines(bootstrap, "freeze")
    discoveries = _call_lines(bootstrap, "discover_contracts")
    step0 = _name_lines(bootstrap, "run_boot_step0")

    assert len(defers) == 1
    assert step0
    assert len(freezes) == 1
    assert defers[0] < min(discoveries)
    assert defers[0] < min(step0)
    assert defers[0] < freezes[0]
