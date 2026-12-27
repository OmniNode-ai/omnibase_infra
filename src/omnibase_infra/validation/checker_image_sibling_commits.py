# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Refuse a built runtime image that does not hold the commit it names (OMN-17057).

A pin that is only checked on the staged tree and on ``build-provenance.json``
proves nothing about the files in the image: run 52064783742 baked provenance
naming the pinned omnimarket commit while every installed file came from dev.
This reads the FINISHED image. For omnimarket (the composed layer) and for the
pinned sibling, the installed package must be byte-identical to
``src/<package>`` of the expected commit, and the image's provenance must name
that commit. The expected commit is ``--pinned-revision`` for the pinned
sibling and the staged ``vcs_ref`` otherwise.

Fail-closed: a probe that does not run, a package that is not installed, a
commit the clone cannot list and a missing record are all refusals.

Stdlib only: the candidate build loads this file by path on the runner and
calls :func:`check_image`, as ``stage_workspace.sh`` does for
``checker_first_party_sources``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

_IMAGE_PROVENANCE = "/app/build-provenance.json"
_COMPOSED_REPO = "omnimarket"

# Runs inside the image: argv is the provenance path then the package names.
_PROBE = """
import hashlib, importlib.util, json, pathlib, sys

files = {}
for name in sys.argv[2:]:
    spec = importlib.util.find_spec(name)
    if spec is None or not spec.submodule_search_locations:
        continue
    root = pathlib.Path(list(spec.submodule_search_locations)[0])
    found = {}
    for path in root.rglob("*"):
        if "__pycache__" in path.parts or path.suffix == ".pyc" or not path.is_file():
            continue
        data = path.read_bytes()
        found[name + "/" + path.relative_to(root).as_posix()] = hashlib.sha1(
            b"blob %d\\0" % len(data) + data, usedforsecurity=False
        ).hexdigest()
    files[name] = found
record = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
print(json.dumps({"files": files, "provenance": record}))
"""


def _git(clone: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", f"safe.directory={clone}", "-C", str(clone), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _tree(clone: Path, commit: str, package: str) -> dict[str, str]:
    """``{package/relative/path: blob sha}`` of ``src/<package>`` at ``commit``."""
    listing = _git(clone, "ls-tree", "-r", "-z", commit, "--", f"src/{package}")
    files: dict[str, str] = {}
    for entry in filter(None, listing.split("\0")):
        meta, path = entry.split("\t", 1)
        files[path.removeprefix("src/")] = meta.split()[2]
    return files


def _differences(
    expected: Mapping[str, str], installed: Mapping[str, str]
) -> list[str]:
    changed = [p for p, sha in expected.items() if installed.get(p) != sha]
    # A build may add non-source files (force-include, version stamp); source
    # the commit does not carry comes from another commit.
    added = [
        p
        for p in installed
        if p not in expected and p.endswith(".py") and not p.endswith("/_version.py")
    ]
    return sorted(changed + added)


def _holds(clone: Path, package: str, installed: Mapping[str, str]) -> str:
    """Name the commit the image holds when it is the clone's HEAD."""
    head = _git(clone, "rev-parse", "HEAD").strip()
    if not _differences(_tree(clone, head, package), installed):
        return f"the image holds {head}"
    return "the image holds neither that commit nor the clone's HEAD"


def find_refusals(
    *,
    probe: Mapping[str, object],
    expected: Mapping[str, str],
    clones_root: Path,
) -> list[str]:
    """One message per sibling whose image content or record is not ``expected``."""
    provenance = probe["provenance"]
    installed_by_package = probe["files"]
    assert isinstance(provenance, dict)
    assert isinstance(installed_by_package, dict)
    siblings = provenance.get("per_repo_vcs_provenance", {}).get("siblings", {})
    refusals: list[str] = []
    for repo, commit in expected.items():
        recorded = siblings.get(repo, {}).get("vcs_ref")
        if recorded != commit:
            refusals.append(
                f"{repo}: expected {commit} but the image's build provenance "
                f"records {recorded!r}"
            )
        installed = installed_by_package.get(repo)
        if not installed:
            refusals.append(f"{repo}: no installed package {repo!r} in the image")
            continue
        clone = clones_root / repo
        tree = _tree(clone, commit, repo)
        if not tree:
            refusals.append(f"{repo}: {commit} carries no src/{repo}")
            continue
        different = _differences(tree, installed)
        if different:
            refusals.append(
                f"{repo}: expected {commit} but {len(different)} installed files "
                f"differ from it; {_holds(clone, repo, installed)}. "
                f"First: {', '.join(different[:5])}"
            )
    return refusals


def _expected_commits(
    provenance_path: Path, pinned_repo: str, pinned_revision: str
) -> dict[str, str]:
    staged = json.loads(provenance_path.read_text(encoding="utf-8"))["siblings"]
    expected = {_COMPOSED_REPO: staged[_COMPOSED_REPO]["vcs_ref"]}
    if pinned_repo:
        expected[pinned_repo] = pinned_revision
    return expected


def check_image(
    image: str,
    provenance: str,
    clones_root: str,
    pinned_repo: str = "",
    pinned_revision: str = "",
    docker_bin: str = "docker",
) -> int:
    """Return 0 when ``image`` holds the expected commits, else name why and 1."""
    try:
        if bool(pinned_repo) != bool(pinned_revision):
            raise ValueError("pinned_repo and pinned_revision are set together")
        expected = _expected_commits(Path(provenance), pinned_repo, pinned_revision)
        completed = subprocess.run(
            [
                docker_bin,
                "run",
                "--rm",
                "--entrypoint",
                "/app/.venv/bin/python",
                image,
                "-c",
                _PROBE,
                _IMAGE_PROVENANCE,
                *expected,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        refusals = find_refusals(
            probe=json.loads(completed.stdout),
            expected=expected,
            clones_root=Path(clones_root),
        )
    except subprocess.CalledProcessError as error:
        refusals = [f"probe failed (exit {error.returncode}): {error.stderr[-2000:]}"]
    except (OSError, KeyError, ValueError) as error:
        refusals = [f"probe failed: {type(error).__name__}: {error}"]

    if refusals:
        for refusal in refusals:
            sys.stderr.write(f"::error::REFUSED {image}: {refusal}\n")
        return 1
    for repo, commit in expected.items():
        sys.stdout.write(f"verified in the finished image: {repo} at {commit}\n")
    return 0
