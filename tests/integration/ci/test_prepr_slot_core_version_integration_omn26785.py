# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A pre-PR slot installs the omnibase-core version its target pins (OMN-26785).

Integration of the real pin CLI, the real slot script text and real git clones: a core
clone holds the tag the target's pyproject pins plus a newer tag. The two CLI calls the
slot script makes, in its order, stage the pinned tag's commit and write the version
read at that commit into the comparison file ``Dockerfile.runtime`` reads, so the
version the slot installs is the pinned one and not the newest tag's.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env

pytestmark = [pytest.mark.integration]

REPO = Path(__file__).resolve().parents[3]
CLI = (
    REPO
    / "src/omnibase_infra/nodes/node_sibling_clone_pin_effect/runtime_sibling_clone_pin.py"
)
SLOT_SCRIPT = REPO / "scripts/runtime_build/prepr_verify_lane.sh"
PINNED_TAG = "dev-20261129034636-6b3bad5d9476"

_CORE_PYPROJECT = (
    "[project]\n"
    'name = "omnibase_core"\n'
    'dynamic = ["version"]\n\n'
    "[tool.hatch.version.raw-options]\n"
    'git_describe_command = ["git", "describe", "--dirty", "--tags", "--long", "--match", "v[0-9]*"]\n'
)
_TARGET_PYPROJECT = (
    '[project]\nname = "omnibase_infra"\n\n'
    "[tool.uv.sources]\n"
    'omnibase-core = { git = "https://github.com/OmniNode-ai/omnibase_core.git", '
    f'tag = "{PINNED_TAG}" }}\n'
)


def _git(clone: Path, *args: str) -> str:
    return subprocess.run(
        [
            "git",
            "-C",
            str(clone),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.invalid",
            *args,
        ],
        capture_output=True,
        text=True,
        check=True,
        env=scrub_git_location_env(os.environ),
    ).stdout.strip()


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CLI), "--package", "omnibase-core", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_slot_stages_and_reads_the_version_of_the_pinned_tag(tmp_path: Path) -> None:
    core = tmp_path / "omnibase_core"
    core.mkdir()
    _git(core, "init", "-q")
    (core / "pyproject.toml").write_text(_CORE_PYPROJECT, encoding="utf-8")
    _git(core, "add", "-A")
    _git(core, "commit", "-q", "-m", "pinned")
    _git(core, "tag", "v1.2.3")
    _git(core, "tag", PINNED_TAG)
    pinned_commit = _git(core, "rev-parse", "HEAD")
    (core / "later.txt").write_text("later", encoding="utf-8")
    _git(core, "add", "-A")
    _git(core, "commit", "-q", "-m", "newer")
    _git(core, "tag", "v1.2.4")
    _git(core, "tag", "dev-20261129230034-e10fb5af2179")
    target = tmp_path / "pyproject.toml"
    target.write_text(_TARGET_PYPROJECT, encoding="utf-8")

    # Step 1 of the slot script: the tag and commit the target pins.
    pinned = _cli("--repo-root", str(core), "--pinned-tag-of", str(target))
    assert pinned.returncode == 0, pinned.stderr
    tag, commit = pinned.stdout.split()
    assert (tag, commit) == (PINNED_TAG, pinned_commit)
    assert commit != _git(core, "rev-parse", "HEAD")

    # Step 2: the comparison the image build reads, written at the staged commit.
    out = tmp_path / "sibling-pin-comparison.json"
    written = _cli(
        "--repo-root",
        str(core),
        "--rev",
        commit,
        "--write-slot-comparison",
        str(out),
    )
    assert written.returncode == 0, written.stderr
    doc = json.loads(out.read_text(encoding="utf-8"))
    versions = [
        c["actual_version"]
        for c in doc["comparisons"]
        if c["package"] == "omnibase-core" and c.get("version_derived")
    ]
    assert versions == ["1.2.3"], "the newer v1.2.4 tag must not be installed"


def test_slot_script_runs_the_pin_before_the_comparison_write() -> None:
    text = SLOT_SCRIPT.read_text(encoding="utf-8")
    pin = text.index("--pinned-tag-of")
    write = text.index("--write-slot-comparison")
    assert pin < write
    assert '--rev "${SIBLING_COMMIT[omnibase_core]}"' in text
