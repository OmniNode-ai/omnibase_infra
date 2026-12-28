# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-21351: no registry clone declares a Dependabot version-update schedule."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]

_PLANTED = (
    'version: 2\nupdates: [{package-ecosystem: pip, directory: "/", '
    "schedule: {interval: weekly}}]\n"
)
_REGISTRY_REPOS: list[str] = yaml.safe_load(
    (REPO_ROOT / "config" / "lab_proof_profiles.yaml").read_text(encoding="utf-8")
)["registry_repos"]


def declared_version_update_schedules(text: str) -> list[str]:
    document = yaml.safe_load(text)
    if not isinstance(document, dict):
        raise ValueError("Dependabot configuration must be a mapping")
    return [
        entry["package-ecosystem"]
        for entry in document.get("updates", []) or []
        if "schedule" in entry
    ]


@pytest.fixture
def registry_repos() -> list[str]:
    repos: list[str] = yaml.safe_load(
        (REPO_ROOT / "config" / "lab_proof_profiles.yaml").read_text(encoding="utf-8")
    )["registry_repos"]
    return repos


def scan_clones(root: Path, repos: Sequence[str]) -> dict[str, list[str]]:
    offenders = {}
    for repo in repos:
        name = repo.rsplit("/", 1)[-1]
        clone = root / name
        path = clone / ".github" / "dependabot.yml"
        if not clone.is_dir() or not path.exists():
            continue
        ecosystems = declared_version_update_schedules(path.read_text(encoding="utf-8"))
        if ecosystems:
            offenders[name] = ecosystems
    return offenders


def assert_no_clone_schedules(root: Path, registry_repos: Sequence[str]) -> None:
    # This repo's own checkout is judged strictly by
    # test_no_dependabot_version_updates_in_this_repo; its canonical clone lags a
    # merge, so it is not read here.
    others = [repo for repo in registry_repos if not repo.endswith("/omnibase_infra")]
    offenders = scan_clones(root, others)
    # The registry root is itself a registry clone, with no directory under root.
    own = root / ".github" / "dependabot.yml"
    if own.exists():
        ecosystems = declared_version_update_schedules(own.read_text(encoding="utf-8"))
        if ecosystems:
            offenders["registry root"] = ecosystems
    assert not offenders, f"Dependabot version-update schedules declared: {offenders}"


def test_no_dependabot_version_updates_in_this_repo() -> None:
    path = REPO_ROOT / ".github" / "dependabot.yml"
    if path.exists():
        assert declared_version_update_schedules(path.read_text(encoding="utf-8")) == []


def test_no_dependabot_version_updates_in_registry_clones(
    registry_repos: list[str],
) -> None:
    # Registry clones sit under OMNI_HOME, or beside this checkout when it is
    # unset. A hosted runner has neither, so there the scan reads no clone and
    # only the baseline arithmetic is judged; it never skips.
    root = Path(os.environ.get("OMNI_HOME") or REPO_ROOT.parent)
    # This repo's own checkout is judged strictly by the first test; its
    # canonical clone lags a merge, so it is not read here.
    assert_no_clone_schedules(root, registry_repos)


@pytest.mark.parametrize(
    "repo", [r for r in _REGISTRY_REPOS if not r.endswith("/omnibase_infra")]
)
def test_no_dependabot_version_updates_refuses_a_plant_in_every_repo(
    tmp_path: Path, repo: str
) -> None:
    path = tmp_path / repo.rsplit("/", 1)[-1] / ".github" / "dependabot.yml"
    path.parent.mkdir(parents=True)
    path.write_text(_PLANTED, encoding="utf-8")
    with pytest.raises(AssertionError, match="version-update schedules"):
        assert_no_clone_schedules(tmp_path, _REGISTRY_REPOS)


def test_no_dependabot_version_updates_refuses_a_plant_at_the_registry_root(
    tmp_path: Path,
) -> None:
    path = tmp_path / ".github" / "dependabot.yml"
    path.parent.mkdir(parents=True)
    path.write_text(_PLANTED, encoding="utf-8")
    with pytest.raises(AssertionError, match="version-update schedules"):
        assert_no_clone_schedules(tmp_path, _REGISTRY_REPOS)


def test_no_dependabot_version_updates_detects_planted_schedule(tmp_path: Path) -> None:
    path = tmp_path / "scheduled" / ".github" / "dependabot.yml"
    path.parent.mkdir(parents=True)
    path.write_text(_PLANTED, encoding="utf-8")
    assert scan_clones(tmp_path, ["OmniNode-ai/scheduled"]) == {"scheduled": ["pip"]}


def test_no_dependabot_version_updates_ignores_missing_and_empty_configs(
    tmp_path: Path,
) -> None:
    (tmp_path / "no_file").mkdir()
    path = tmp_path / "empty" / ".github" / "dependabot.yml"
    path.parent.mkdir(parents=True)
    path.write_text("version: 2\n", encoding="utf-8")
    repos = [f"OmniNode-ai/{name}" for name in ("missing", "no_file", "empty")]
    assert scan_clones(tmp_path, repos) == {}


def test_no_dependabot_version_updates_reports_both_ecosystems(tmp_path: Path) -> None:
    path = tmp_path / "scheduled" / ".github" / "dependabot.yml"
    path.parent.mkdir(parents=True)
    path.write_text(
        "version: 2\nupdates:\n"
        '  - {package-ecosystem: pip, directory: "/", schedule: {interval: weekly}}\n'
        '  - {package-ecosystem: github-actions, directory: "/", '
        "schedule: {interval: weekly}}\n",
        encoding="utf-8",
    )
    assert scan_clones(tmp_path, ["OmniNode-ai/scheduled"]) == {
        "scheduled": ["pip", "github-actions"]
    }


def test_no_dependabot_version_updates_malformed_yaml_raises(tmp_path: Path) -> None:
    path = tmp_path / "malformed" / ".github" / "dependabot.yml"
    path.parent.mkdir(parents=True)
    path.write_text("updates: [\n", encoding="utf-8")
    with pytest.raises(yaml.YAMLError):
        scan_clones(tmp_path, ["OmniNode-ai/malformed"])


@pytest.mark.parametrize("text", ["", "null", "[]", "version"])
def test_no_dependabot_version_updates_non_mapping_raises(text: str) -> None:
    with pytest.raises(ValueError, match="must be a mapping"):
        declared_version_update_schedules(text)


@pytest.mark.parametrize(
    "text",
    [
        "version: 2\nupdates: []\n",
        "version: 2\nupdates: null\n",
        "version: 2\nupdates: [{package-ecosystem: pip}]\n",
    ],
)
def test_no_dependabot_version_updates_without_schedule(text: str) -> None:
    assert declared_version_update_schedules(text) == []


def test_no_dependabot_version_updates_registry_is_nonempty(
    registry_repos: list[str],
) -> None:
    assert registry_repos
    assert "OmniNode-ai/omnibase_infra" in registry_repos
