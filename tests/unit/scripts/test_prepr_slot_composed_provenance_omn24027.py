# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A slot that runs an omnimarket head names that head in its build provenance (OMN-24027).

A branch deploy of an omnimarket pull request's head runs on a pre-PR slot, never on the
shared dev lane (operator ruling 2026-11-24: the dev lane takes merged refs only), through
``prepr_verify_lane.sh --composed-omnimarket``. Before this change the slot descriptor, the
slot's record of what it built, named omnimarket only in its ``siblings`` block, at the
dev-merge tag the infra image staged, while every slot service ran the composed head: the
provenance named a commit the slot did not run. Now:

* the descriptor's ``composed`` block names the repository, the commit the composed layer
  archived and built, and the composed image's id, which equals ``image_digest`` when the
  runtime kernel runs it;
* a slot that composed nothing records an empty ``composed`` object.

The pool's content identity readback (``identity_readback``, OMN-19896) stays the check of
what runs; the descriptor is the record a branch deploy's provenance reads.

The shell runs against a fake ``docker``; git runs for real.
"""

from __future__ import annotations

import json
import stat
import subprocess
from pathlib import Path

import pytest

from omnibase_core.validators.no_unguarded_git_subprocess import (
    scrub_git_location_env,
)

ROOT = Path(__file__).resolve().parents[3]
VERIFY_SH = ROOT / "scripts/runtime_build/prepr_verify_lane.sh"

pytestmark = [pytest.mark.unit]

SLOT = 2
PROJECT = f"omnibase-infra-prepr-{SLOT}"
SERVICES = ("omninode-runtime", "runtime-effects", "runtime-worker")
IMAGE_ID = "sha256:" + "c" * 64


def _composed_block() -> str:
    text = VERIFY_SH.read_text(encoding="utf-8")
    start = text.index('if [[ -n "${COMPOSED_OMNIMARKET}" ]]; then')
    return text[start : text.index("\nfi\n", start) + 4]


def _descriptor_block() -> str:
    text = VERIFY_SH.read_text(encoding="utf-8")
    start = text.index('mkdir -p "$(dirname "${DESCRIPTOR_OUT}")"')
    end = text.index('} > "${DESCRIPTOR_OUT}"', start) + len('} > "${DESCRIPTOR_OUT}"')
    return text[start:end]


def _fake_docker(tmp: Path, body: str = "") -> Path:
    bin_dir = tmp / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "docker"
    exe.write_text(
        f'#!/bin/bash\necho "docker $*" >> "{tmp}/calls.txt"\n'
        'if [ "$1" = build ]; then cat > /dev/null; fi\n'
        f"{body}\nexit 0\n"
    )
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    (tmp / "calls.txt").write_text("")
    return bin_dir


def _bash(script: str, bin_dir: Path, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-c", script],
        env={"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(bin_dir), **env},
        capture_output=True,
        text=True,
        check=False,
    )


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        [
            "git",
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t.invalid",
            "-C",
            str(repo),
            *args,
        ],
        capture_output=True,
        text=True,
        check=True,
        env=scrub_git_location_env(),
    )
    return done.stdout.strip()


def _market_tree(tmp: Path) -> Path:
    tree = tmp / "omnimarket"
    tree.mkdir()
    _git(tree, "init", "-q", "-b", "dev")
    (tree / "Dockerfile.runtime").write_text("ARG INFRA_RUNTIME_IMAGE\n")
    _git(tree, "add", "-A")
    _git(tree, "commit", "-qm", "market")
    return tree


_INSPECT_ID = (
    'if [ "$1 $2" = "image inspect" ] && [ "$3" = "--format" ] && [ "$4" = "{{.Id}}" ]; '
    f'then echo "{IMAGE_ID}"; fi'
)


def _descriptor(tmp: Path, bin_dir: Path, composed: str) -> dict[str, object]:
    """Run the composed layer (when ``composed`` names a tree) then the descriptor block."""
    out = tmp / "descriptor.json"
    script = (
        "set -euo pipefail\n"
        'fail() { echo "FAIL $*" >&2; exit "$1"; }\n'
        "EXIT_BUILD_FAILED=10\n"
        f"COMPOSE_PROJECT={PROJECT}\nCOMPOSED_OMNIMARKET={composed}\n"
        f"SLOT_BUILD_SERVICES=({' '.join(SERVICES)})\n"
        f"SLOT={SLOT}\nDESCRIPTOR_OUT={out}\nTARGET_REPO=omnibase_infra\n"
        "TARGET_BRANCH=b\nTARGET_COMMIT=" + "a" * 40 + "\nTARGET_SNAPSHOT_DIGEST=d\n"
        # The script's sibling maps are associative (bash 4 on the slot host); a macOS
        # bash 3.2 has none, so one sibling named by a variable holding index 0 reads the
        # same plain array on both.
        "omnimarket=0\nSIBLING_REPOS=(omnimarket)\nSIBLING_COMMIT=(" + "b" * 40 + ")\n"
        "SIBLING_ORIGIN=(dev-tag)\nSIBLING_SNAPSHOT_DIGEST=(e)\n"
        f"RUNNING_IMAGE_DIGEST={IMAGE_ID}\nTOPIC_NAMESPACE=t\nDB_SLOT=s\nKAFKA_ENV_TOKEN=k\n"
        "VALKEY_INDEX=3\nMAIN_PORT=1\nEFFECTS_PORT=2\nGATEWAY_PORT=3\nPROJECTION_API_PORT=4\n"
        "STAGING_ROOT=/x\nREASON=r\nPY=python3\n"
        + _composed_block()
        + "\n"
        + _descriptor_block()
        + "\n"
    )
    done = _bash(script, bin_dir)
    assert done.returncode == 0, done.stderr
    return json.loads(out.read_text())


def test_the_descriptor_names_the_composed_omnimarket_head_and_its_image(
    tmp_path: Path,
) -> None:
    market = _market_tree(tmp_path)
    commit = _git(market, "rev-parse", "HEAD")
    bin_dir = _fake_docker(tmp_path, _INSPECT_ID)
    descriptor = _descriptor(tmp_path, bin_dir, str(market))
    assert descriptor["composed"] == {
        "omnimarket": {"commit": commit, "image_id": IMAGE_ID}
    }
    # the image is built from the very commit the descriptor names
    build = next(
        c
        for c in (tmp_path / "calls.txt").read_text().splitlines()
        if c.startswith("docker build")
    )
    assert f"OMNIMARKET_VCS_REF={commit}" in build


def test_a_slot_that_composed_nothing_records_an_empty_composed_block(
    tmp_path: Path,
) -> None:
    bin_dir = _fake_docker(tmp_path)
    descriptor = _descriptor(tmp_path, bin_dir, "")
    assert descriptor["composed"] == {}
    assert "docker build" not in (tmp_path / "calls.txt").read_text()


def test_the_composed_image_id_is_the_image_the_runtime_kernel_runs(
    tmp_path: Path,
) -> None:
    """The record binds the head to the running kernel: the two image ids read equal."""
    market = _market_tree(tmp_path)
    descriptor = _descriptor(tmp_path, _fake_docker(tmp_path, _INSPECT_ID), str(market))
    composed = descriptor["composed"]
    assert isinstance(composed, dict)
    assert composed["omnimarket"]["image_id"] == descriptor["image_digest"]


def test_the_composed_block_sits_in_the_descriptor_and_nowhere_else() -> None:
    """One record: the composed block is written by the descriptor, after the slot is up."""
    text = VERIFY_SH.read_text(encoding="utf-8")
    block = _descriptor_block()
    assert '"composed": %s' in block
    assert text.index('"composed": %s') > text.index("RUNNING_IMAGE_DIGEST=")
