# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The dev boot guard reads and restores the images a lane last ran (OMN-27318).

Docker is answered by a fake host execution seam. A lane whose containers hold
full ``sha256:`` image ids reads back those ids; a container docker cannot answer
for, or answers for with a tag, is left out, so a lane with nothing readable
restores nothing. The restore recreates the services with no build and no pull,
and refuses an image that is not an id or not present before it tags anything.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import BaseModel

from omnibase_infra.handlers import handler_dev_boot_guard as guard_mod

MAIN = "omninode-runtime"
EFFECTS = "omninode-runtime-effects"


class _Lane(BaseModel):
    runtime_health_targets: tuple[tuple[str, int], ...]
    disabled_services: frozenset[str]


class _Command(BaseModel):
    pinned_images: dict[str, str]
    runtime_lane: str


LANE = _Lane(
    runtime_health_targets=((MAIN, 8085), (EFFECTS, 8086)),
    disabled_services=frozenset(),
)
IMAGE_A = "sha256:" + "a" * 64
IMAGE_B = "sha256:" + "b" * 64


def _done(code: int, out: str = "") -> Any:
    return subprocess.CompletedProcess([], code, stdout=out, stderr="")


def _docker(answers: dict[str, str]) -> Callable[..., Any]:
    def run(cmd: list[str], timeout: int, **_kw: object) -> Any:
        return _done(0, answers[cmd[-1]] + "\n") if cmd[-1] in answers else _done(1)

    return run


@pytest.mark.integration
def test_last_ran_images_names_each_container_image_id() -> None:
    images = guard_mod.read_last_ran_images(
        LANE, run=_docker({MAIN: IMAGE_A, EFFECTS: IMAGE_B})
    )

    assert images == {MAIN: IMAGE_A, EFFECTS: IMAGE_B}


@pytest.mark.integration
def test_last_ran_images_leaves_out_a_tag_and_an_unanswered_container() -> None:
    images = guard_mod.read_last_ran_images(
        LANE, run=_docker({MAIN: IMAGE_A, EFFECTS: "omninode-runtime:latest"})
    )

    assert images == {MAIN: IMAGE_A}
    assert guard_mod.read_last_ran_images(LANE, run=_docker({})) == {}


@pytest.mark.integration
def test_restore_tags_the_pinned_images_and_starts_without_build() -> None:
    calls: list[list[str]] = []

    def run(cmd: list[str], timeout: int, **_kw: object) -> Any:
        calls.append(cmd)
        if cmd[1] == "inspect":
            return _done(0, "registry/runtime:dev\n")
        return _done(0)

    started: list[tuple[Any, ...]] = []
    kwargs: dict[str, Any] = {}

    def compose_up(*args: Any, **kw: Any) -> None:
        started.append(args)
        kwargs.update(kw)

    cmd = _Command(pinned_images={MAIN: IMAGE_A}, runtime_lane="dev")
    restored = guard_mod.restore_pinned_images(
        cmd, compose_up, ("runtime", "runtime"), lambda *a, **k: None, run=run
    )

    assert restored == [MAIN]
    assert any(
        c[1] == "tag" and c[2:] == [IMAGE_A, "registry/runtime:dev"] for c in calls
    )
    assert kwargs["build"] is False
    assert kwargs["compose_may_build"] is False


@pytest.mark.integration
def test_restore_refuses_a_missing_image_before_tagging_anything() -> None:
    calls: list[list[str]] = []

    def run(cmd: list[str], timeout: int, **_kw: object) -> Any:
        calls.append(cmd)
        return _done(1)

    cmd = _Command(pinned_images={MAIN: IMAGE_A}, runtime_lane="dev")
    with pytest.raises(RuntimeError, match="is not present"):
        guard_mod.restore_pinned_images(
            cmd, lambda *a, **k: None, ("runtime", "runtime"), lambda: None, run=run
        )

    assert not any(c[1] == "tag" for c in calls)
