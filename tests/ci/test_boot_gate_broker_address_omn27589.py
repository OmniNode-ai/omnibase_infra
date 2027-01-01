# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27589: the boot gate fills the manifests' broker address placeholder in its render.

The lab overlay's pods carry a ``hostAliases`` entry whose address is a placeholder. An API server
refuses a Deployment whose address is not an IP, so the step that renders must fill it from the
``node-ip`` the overlay's ``k3s-server-config.yaml`` names. These tests run the workflow step's own
script against a small repository with stand-ins.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/deliver-dev-candidate-to-staging.yml"
PLACEHOLDER = "__DEV_LANE_BROKER_IP__"
# A documentation address (RFC 5737), standing in for the server node's own.
NODE_IP = "192.0.2.10"
DIGEST = "sha256:" + "a" * 64
IMAGE = "registry.example/omninode-runtime"
RECORDING = ROOT / "tests/ci/fixtures/boot_gate_broker_address_omn27589.json"

ALIASED = f"""apiVersion: apps/v1
kind: Deployment
metadata:
  name: omninode-runtime
spec:
  template:
    spec:
      hostAliases:
        - ip: {PLACEHOLDER}
          hostnames: [broker.example.invalid]
"""

# `kubectl kustomize <dir>`: print the overlay's one manifest.
KUBECTL = """#!/bin/sh
[ "$1" = kustomize ] || exit 64
cat "$2/component/deployment.yaml"
"""


def _render_step() -> tuple[str, str, str]:
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    ((script, overlay),) = [
        (str(step["run"]), str(job["env"]["LAB_OVERLAY"]))
        for job in jobs.values()
        for step in job.get("steps", [])
        if step.get("id") == "render"
    ]
    start = re.search(r"^cd (\S+)$", script, re.MULTILINE)
    assert start is not None
    return script, start.group(1), overlay


def _run_step(
    tmp_path: Path, server_config: str | None
) -> tuple[subprocess.CompletedProcess[str], Path]:
    script, checkout, overlay_name = _render_step()
    workspace = tmp_path / "workspace"
    repo = workspace / checkout
    overlay = repo / overlay_name
    overlay.mkdir(parents=True)
    (overlay / "render_ci_secrets.py").write_text("")
    (overlay / "kustomization.yaml").write_text("resources: []\n")
    (overlay / "component").mkdir()
    (overlay / "component/deployment.yaml").write_text(ALIASED)
    if server_config is not None:
        (overlay / "k3s-server-config.yaml").write_text(server_config)
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    for args in (
        ["init", "-q"],
        ["add", "."],
        ["commit", "-q", "--no-gpg-sign", "-m", "stand-ins"],
    ):
        subprocess.run(
            ["git", "-C", str(repo), *identity, *args],
            check=True,
            capture_output=True,
            env=scrub_git_location_env(os.environ),
        )
    (workspace / "omnibase_infra").symlink_to(ROOT)
    (tmp_path / "temp").mkdir()
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/kubectl").write_text(KUBECTL)
    (tmp_path / "bin/kubectl").chmod(0o755)
    render = tmp_path / "render.yaml"
    target = re.search(r"> (/\S+\.yaml)$", script, re.MULTILINE)
    assert target is not None
    result = subprocess.run(
        ["bash", "-c", script.replace(target.group(1), str(render))],
        cwd=workspace,
        env={
            **scrub_git_location_env(os.environ),
            "PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}",
            "GITHUB_WORKSPACE": str(workspace),
            "RUNNER_TEMP": str(tmp_path / "temp"),
            "LAB_OVERLAY": overlay_name,
            "IMAGE_REF": f"{IMAGE}@{DIGEST}",
            "IMAGE_DIGEST": DIGEST,
        },
        capture_output=True,
        text=True,
        check=False,
    )
    return result, render


@pytest.mark.unit
def test_the_render_carries_the_server_nodes_address(tmp_path: Path) -> None:
    result, render = _run_step(tmp_path, f"# server\nnode-ip: {NODE_IP}\n")
    assert result.returncode == 0, result.stderr
    (document,) = list(yaml.safe_load_all(render.read_text()))
    (alias,) = document["spec"]["template"]["spec"]["hostAliases"]
    assert alias["ip"] == NODE_IP
    assert PLACEHOLDER not in render.read_text()


@pytest.mark.unit
@pytest.mark.parametrize(
    "server_config",
    [None, "disable: [traefik]\n", "node-ip: not-an-address\n"],
    ids=["no-file", "no-node-ip", "not-an-address"],
)
def test_an_unknown_address_fails_the_step(
    tmp_path: Path, server_config: str | None
) -> None:
    result, _ = _run_step(tmp_path, server_config)
    assert result.returncode != 0
    assert "k3s-server-config.yaml" in result.stderr


@pytest.fixture
def recorded_response() -> dict[str, Any]:
    recording: dict[str, Any] = json.loads(RECORDING.read_text())
    return recording


@pytest.mark.unit
@pytest.mark.live_contact("tests/ci/fixtures/boot_gate_broker_address_omn27589.json")
def test_the_step_matches_what_it_did_on_the_real_manifests(
    tmp_path: Path, recorded_response: dict[str, Any]
) -> None:
    recorded = recorded_response["render_step"]
    result, render = _run_step(tmp_path, f"node-ip: {NODE_IP}\n")
    assert result.returncode == recorded["exit_code"], result.stderr
    assert render.read_text().count(PLACEHOLDER) == recorded["placeholders_left"]
