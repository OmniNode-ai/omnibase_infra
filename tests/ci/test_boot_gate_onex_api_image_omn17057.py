# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-17057 -- the boot gate starts an onex-api built from the manifests' tree.

The gate pinned only the runtime image, so ``onex-api`` started whatever digest
its base manifest last committed. The manifests at that revision ask the pod's
``GET /ready`` for readiness, and that image answered 404 (run 52127706781), so
no candidate could be announced.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
DELIVER = REPO_ROOT / ".github" / "workflows" / "deliver-dev-candidate-to-staging.yml"
RECORDING = REPO_ROOT / "tests/ci/fixtures/boot_gate_onex_api_patch_omn17057.json"


def _gate_steps() -> list[dict[str, Any]]:
    loaded = yaml.safe_load(DELIVER.read_text(encoding="utf-8"))
    return list(loaded["jobs"]["candidate-boot-gate"]["steps"])


def _index_of(steps: list[dict[str, Any]], needle: str) -> int:
    found = [i for i, step in enumerate(steps) if needle in step.get("run", "")]
    assert found, f"no step of the boot gate runs {needle!r}"
    return found[0]


@pytest.fixture
def recorded_response() -> dict[str, Any]:
    recording: dict[str, Any] = json.loads(RECORDING.read_text(encoding="utf-8"))
    return recording


def test_gate_builds_onex_api_from_the_checked_out_manifest_tree() -> None:
    steps = _gate_steps()
    step = steps[_index_of(steps, "docker/onex-api")]
    run = step["run"]
    assert "docker build" in run
    assert '--build-arg "RUNTIME_IMAGE=${IMAGE_REF}"' in run
    assert "kind load docker-image" in run
    assert step["env"]["IMAGE_REF"] == (
        "${{ needs.build-runtime-candidate.outputs.image-ref }}"
    )
    assert "continue-on-error" not in step
    assert "if" not in step


def test_gate_retargets_onex_api_after_apply_and_before_the_wait() -> None:
    steps = _gate_steps()
    build = _index_of(steps, "docker/onex-api")
    apply = _index_of(steps, "kubectl apply -f /tmp/")
    point = _index_of(steps, "kubectl patch deployment/onex-api")
    wait = _index_of(steps, "boot_gate.py wait")
    assert build < apply < point < wait
    assert "continue-on-error" not in steps[point]
    assert "if" not in steps[point]


@pytest.mark.live_contact("tests/ci/fixtures/boot_gate_onex_api_patch_omn17057.json")
def test_the_step_sends_the_patch_that_retargets_onex_api(
    tmp_path: Path, recorded_response: dict[str, Any]
) -> None:
    steps = _gate_steps()
    script = steps[_index_of(steps, "kubectl patch deployment/onex-api")]["run"]
    argv = tmp_path / "argv"
    kubectl = tmp_path / "kubectl"
    kubectl.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > "{argv}"\n')
    kubectl.chmod(0o755)

    subprocess.run(
        ["bash", "-c", script],
        env={
            **os.environ,
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "LAB_NAMESPACE": "lane",
            "ONEX_API_BOOT_TAG": "onex-api:boot-gate-1",
        },
        check=True,
        capture_output=True,
        text=True,
    )

    sent = argv.read_text().splitlines()
    assert sent[:4] == ["patch", "deployment/onex-api", "-n", "lane"]
    assert json.loads(sent[sent.index("-p") + 1]) == recorded_response["patch"]
    (container,) = recorded_response["containers_after"]
    assert container["image"] == "onex-api:boot-gate-1"
    assert container["imagePullPolicy"] == "Never"
