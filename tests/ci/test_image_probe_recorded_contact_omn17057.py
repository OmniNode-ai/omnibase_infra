# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The in-image probe's answer, as recorded from real images (OMN-17057).

The service-backed suites job runs the candidate workflow's steps on real
images. This replays what the probe printed there against git's own blob names
for the same files: equal for the tree the image holds, one path apart for
another tree. No docker.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env

_CHECKER = (
    Path(__file__).resolve().parents[2]
    / "src/omnibase_infra/validation/checker_image_sibling_commits.py"
)


@pytest.mark.live_contact("tests/ci/fixtures/image_probe_omn17057.json")
def test_the_recorded_probe_matches_git_only_for_the_tree_it_holds(
    recorded_response: dict[str, Any], tmp_path: Path
) -> None:
    spec = importlib.util.spec_from_file_location("checker", _CHECKER)
    assert spec is not None and spec.loader is not None
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)

    package = tmp_path / "src" / "omnimarket"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "handler.py").write_text("VALUE = 'pinned'\n")
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    for args in (["init", "-q"], ["add", "."], ["commit", "-qm", "pinned"]):
        subprocess.run(
            ["git", "-C", str(tmp_path), *identity, *args],
            check=True,
            env={
                **scrub_git_location_env(os.environ),
                "GIT_CONFIG_GLOBAL": os.devnull,
                "GIT_CONFIG_SYSTEM": os.devnull,
            },
        )

    tree = checker._tree(tmp_path, "HEAD", "omnimarket")
    held = recorded_response["pinned"]["files"]["omnimarket"]
    other = recorded_response["another"]["files"]["omnimarket"]
    assert checker._differences(tree, held) == []
    assert checker._differences(tree, other) == ["omnimarket/handler.py"]
