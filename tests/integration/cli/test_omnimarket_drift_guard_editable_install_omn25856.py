# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-25856: the drift guard resolves an editable install's source work tree HEAD.

A fresh interpreter, started the way a lane's per-check venv runs the guard,
reads a ``direct_url.json`` of the editable shape (``file://`` URL, ``dir_info``,
no ``vcs_info``) against a real git work tree on disk, with ``GIT_DIR`` exported
for a different repository. The commit must be the named work tree's HEAD.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

_SRC = Path(__file__).resolve().parents[3] / "src"
_PATH = "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"
_GIT_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.invalid",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.invalid",
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_CONFIG_SYSTEM": "/dev/null",
}

_PROBE = """
import json, sys
from omnibase_infra.models.model_direct_url import ModelDirectUrl

print(json.dumps(ModelDirectUrl.commit_of(json.loads(sys.argv[1]), 30.0)))
"""


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": _PATH, "HOME": str(cwd), **_GIT_ENV},
        timeout=30,
    ).stdout.strip()


def _repo(path: Path) -> str:
    path.mkdir()
    _git(path, "init", "-q", "-b", "dev")
    (path / "f.txt").write_text(f"{path.name}\n", encoding="utf-8")
    _git(path, "add", "f.txt")
    _git(path, "commit", "-q", "-m", f"commit in {path.name}")
    return _git(path, "rev-parse", "HEAD")


def _commit_in_child(direct_url: dict[str, object], git_dir: Path) -> object:
    result = subprocess.run(
        [sys.executable, "-c", _PROBE, json.dumps(direct_url)],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
        env={
            "PATH": _PATH,
            "PYTHONPATH": str(_SRC),
            "HOME": str(git_dir),
            "GIT_DIR": str(git_dir / ".git"),
            "GIT_WORK_TREE": str(git_dir),
            **_GIT_ENV,
        },
    )
    return json.loads(result.stdout)


def test_editable_install_resolves_named_work_tree_head_not_the_exported_repo(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    other = tmp_path / "other"
    source_sha = _repo(source)
    other_sha = _repo(other)
    assert source_sha != other_sha
    direct_url = {"url": source.as_uri(), "dir_info": {"editable": True}}
    assert _commit_in_child(direct_url, other) == source_sha


def test_file_url_outside_a_git_tree_resolves_none(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    other = tmp_path / "other"
    _repo(other)
    direct_url = {"url": plain.as_uri(), "dir_info": {"editable": True}}
    assert _commit_in_child(direct_url, other) is None
