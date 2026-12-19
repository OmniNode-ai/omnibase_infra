# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Unit tests for scripts/runtime_build/check_sibling_lock_pins.py [OMN-12977].

Recurrence guard for the 2026-06-11 stability bootstrap crash: the workspace-mode
image build vendored omnibase_infra 0.37.0-dev (pre-OMN-12501 guard) while
omnimarket dev's uv.lock pinned omnibase-infra 0.38.1 @ e2dbdc95. The build
ignored the lock and shipped a 13-day-stale sibling.

These tests pin the lock-parsing + pin-comparison contract so the preflight can
fail-fast on any future expected-vs-actual mismatch.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env

SCRIPT_PATH = (
    Path(__file__).resolve().parents[3]
    / "scripts"
    / "runtime_build"
    / "check_sibling_lock_pins.py"
)

sys.path.insert(0, str(SCRIPT_PATH.parent))

from check_sibling_lock_pins import (
    ModelActualPin,
    ModelLockPin,
    ModelPinComparison,
    check_pins,
    compare_pins,
    parse_lock_pins,
)

# A minimal but faithful slice of omnimarket dev's uv.lock as it stood on
# 2026-06-11: omnibase-infra/omnibase-core are git-pinned with rev; omnibase-spi
# is a registry (PyPI) pin with no git rev.
LOCK_FIXTURE = """\
[[package]]
name = "omnibase-core"
version = "0.44.0"
source = { git = "https://github.com/OmniNode-ai/omnibase_core.git?rev=c97c2c9a45c5fb0def5fb7dacfd5f01278bb9f55#c97c2c9a45c5fb0def5fb7dacfd5f01278bb9f55" }
dependencies = [
    { name = "pydantic" },
]

[[package]]
name = "omnibase-infra"
version = "0.38.1"
source = { git = "https://github.com/OmniNode-ai/omnibase_infra.git?rev=e2dbdc950540df8bc59ca4370b2d4a0f5b8d6c59#e2dbdc950540df8bc59ca4370b2d4a0f5b8d6c59" }
dependencies = [
    { name = "a2a-sdk" },
]

[[package]]
name = "omnibase-spi"
version = "0.20.6"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "omnimarket"
version = "0.4.3"
source = { editable = "." }
dependencies = [
    { name = "omnibase-infra", git = "https://github.com/OmniNode-ai/omnibase_infra.git?rev=e2dbdc950540df8bc59ca4370b2d4a0f5b8d6c59" },
    { name = "example-package", git = "https://example.invalid/example-package.git?rev=4d887307aae34d9d40d389ba91070cb411ce3df5" },
]

[[package]]
name = "unrelated-package"
version = "9.9.9"
source = { registry = "https://pypi.org/simple" }
"""


@pytest.mark.unit
class TestParseLockPins:
    def test_extracts_git_pinned_infra_version_and_rev(self) -> None:
        pins = parse_lock_pins(LOCK_FIXTURE, packages=["omnibase-infra"])
        assert "omnibase-infra" in pins
        pin = pins["omnibase-infra"]
        assert pin.version == "0.38.1"
        assert pin.git_rev == "e2dbdc950540df8bc59ca4370b2d4a0f5b8d6c59"

    def test_extracts_git_pinned_core_version_and_rev(self) -> None:
        pins = parse_lock_pins(LOCK_FIXTURE, packages=["omnibase-core"])
        pin = pins["omnibase-core"]
        assert pin.version == "0.44.0"
        assert pin.git_rev == "c97c2c9a45c5fb0def5fb7dacfd5f01278bb9f55"

    def test_registry_pin_has_no_git_rev(self) -> None:
        pins = parse_lock_pins(LOCK_FIXTURE, packages=["omnibase-spi"])
        pin = pins["omnibase-spi"]
        assert pin.version == "0.20.6"
        assert pin.git_rev is None

    def test_only_requested_packages_returned(self) -> None:
        pins = parse_lock_pins(
            LOCK_FIXTURE, packages=["omnibase-infra", "omnibase-core"]
        )
        assert set(pins) == {"omnibase-infra", "omnibase-core"}

    def test_editable_package_with_git_deps_has_no_own_rev(self) -> None:
        # Regression: omnimarket is source = { editable = "." } but its
        # dependencies carry ?rev= for git deps. A block-wide rev search would
        # wrongly attribute a dependency's rev to omnimarket. Its own rev is None.
        pins = parse_lock_pins(LOCK_FIXTURE, packages=["omnimarket"])
        assert pins["omnimarket"].version == "0.4.3"
        assert pins["omnimarket"].git_rev is None

    def test_missing_package_raises(self) -> None:
        # Fail-fast: a requested foundation package absent from the lock is a
        # build-composition error, not something to silently skip.
        with pytest.raises(KeyError):
            parse_lock_pins(LOCK_FIXTURE, packages=["omnibase-infra", "does-not-exist"])


@pytest.mark.unit
class TestComparePins:
    def test_version_and_rev_match_is_ok(self) -> None:
        expected = ModelLockPin(
            package="omnibase-infra",
            version="0.38.1",
            git_rev="e2dbdc950540df8bc59ca4370b2d4a0f5b8d6c59",
        )
        actual = ModelActualPin(
            package="omnibase-infra",
            version="0.38.1",
            git_sha="e2dbdc950540df8bc59ca4370b2d4a0f5b8d6c59",
        )
        result = compare_pins(expected, actual)
        assert isinstance(result, ModelPinComparison)
        assert result.matches is True
        assert result.mismatch_reason == ""

    def test_stale_version_is_mismatch(self) -> None:
        # The exact 2026-06-11 failure: vendored 0.37.0 vs locked 0.38.1.
        expected = ModelLockPin(
            package="omnibase-infra",
            version="0.38.1",
            git_rev="e2dbdc950540df8bc59ca4370b2d4a0f5b8d6c59",
        )
        actual = ModelActualPin(
            package="omnibase-infra",
            version="0.37.0",
            git_sha="2c1d672f00000000000000000000000000000000",
        )
        result = compare_pins(expected, actual)
        assert result.matches is False
        assert "0.38.1" in result.mismatch_reason
        assert "0.37.0" in result.mismatch_reason

    def test_version_match_but_sha_drift_is_mismatch(self) -> None:
        expected = ModelLockPin(
            package="omnibase-infra",
            version="0.38.1",
            git_rev="e2dbdc950540df8bc59ca4370b2d4a0f5b8d6c59",
        )
        actual = ModelActualPin(
            package="omnibase-infra",
            version="0.38.1",
            git_sha="ffffffffffffffffffffffffffffffffffffffff",
        )
        result = compare_pins(expected, actual)
        assert result.matches is False
        assert "ffffffff" in result.mismatch_reason

    def test_registry_pin_only_checks_version(self) -> None:
        # spi is a registry pin: no git rev to compare, version equality decides.
        expected = ModelLockPin(package="omnibase-spi", version="0.20.6", git_rev=None)
        actual = ModelActualPin(
            package="omnibase-spi",
            version="0.20.6",
            git_sha="anything-here-is-ignored",
        )
        result = compare_pins(expected, actual)
        assert result.matches is True

    def test_comparison_serializes_for_provenance(self) -> None:
        expected = ModelLockPin(
            package="omnibase-infra",
            version="0.38.1",
            git_rev="e2dbdc950540df8bc59ca4370b2d4a0f5b8d6c59",
        )
        actual = ModelActualPin(
            package="omnibase-infra", version="0.37.0", git_sha="2c1d672f"
        )
        result = compare_pins(expected, actual)
        payload = json.loads(result.model_dump_json())
        assert payload["package"] == "omnibase-infra"
        assert payload["expected_version"] == "0.38.1"
        assert payload["actual_version"] == "0.37.0"
        assert payload["matches"] is False
        assert payload["drift_direction"] == "backward"


def _git(args: list[str], cwd: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        env=scrub_git_location_env(),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _make_repo_with_history(
    tmp_path: Path,
    name: str,
    version: str,
    *,
    extra_commits: int = 0,
) -> tuple[Path, str, str]:
    """Build a git repo with ``1 + extra_commits`` commits.

    Returns (repo_root, first_commit_sha, head_sha). With ``extra_commits=0`` the
    two SHAs are identical (exact match). With ``extra_commits>=1`` HEAD strictly
    descends from the first commit (clone-ahead).
    """
    root = tmp_path / name
    root.mkdir()
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "{name}"\nversion = "{version}"\n',
        encoding="utf-8",
    )
    _git(["init", "-q"], root)
    _git(["config", "user.email", "t@t"], root)
    _git(["config", "user.name", "t"], root)
    _git(["add", "-A"], root)
    _git(["commit", "-qm", "init"], root)
    first_sha = _git(["rev-parse", "HEAD"], root)
    for i in range(extra_commits):
        (root / f"receipt_{i}.txt").write_text(f"receipt {i}\n", encoding="utf-8")
        _git(["add", "-A"], root)
        _git(["commit", "-qm", f"receipt {i}"], root)
    head_sha = _git(["rev-parse", "HEAD"], root)
    return root, first_sha, head_sha


@pytest.mark.unit
class TestComparePinsCloneAhead:
    """OMN-13403: same-version clone-ahead (descendant) is a non-fatal note."""

    def test_exact_match_is_ok_no_note(self, tmp_path: Path) -> None:
        repo, first_sha, head_sha = _make_repo_with_history(
            tmp_path, "onex-change-control", "0.5.1", extra_commits=0
        )
        assert first_sha == head_sha
        expected = ModelLockPin(
            package="onex-change-control", version="0.5.1", git_rev=first_sha
        )
        actual = ModelActualPin(
            package="onex-change-control", version="0.5.1", git_sha=head_sha
        )
        result = compare_pins(expected, actual, repo_root=repo)
        assert result.matches is True
        assert result.clone_ahead is False
        assert result.note == ""

    def test_same_version_clone_ahead_passes_with_note(self, tmp_path: Path) -> None:
        # The exact OCC steady state: clone HEAD descends from the locked SHA by
        # one receipt commit, version identical. Non-fatal note, build proceeds.
        repo, locked_sha, head_sha = _make_repo_with_history(
            tmp_path, "onex-change-control", "0.5.1", extra_commits=1
        )
        assert locked_sha != head_sha
        expected = ModelLockPin(
            package="onex-change-control", version="0.5.1", git_rev=locked_sha
        )
        actual = ModelActualPin(
            package="onex-change-control", version="0.5.1", git_sha=head_sha
        )
        result = compare_pins(expected, actual, repo_root=repo)
        assert result.matches is True
        assert result.clone_ahead is True
        assert "clone-ahead" in result.note
        assert result.mismatch_reason == ""

    def test_clone_ahead_requires_repo_root_else_fatal(self, tmp_path: Path) -> None:
        # Without repo_root the guard cannot prove ancestry; SHA drift stays fatal.
        _repo, locked_sha, head_sha = _make_repo_with_history(
            tmp_path, "onex-change-control", "0.5.1", extra_commits=1
        )
        expected = ModelLockPin(
            package="onex-change-control", version="0.5.1", git_rev=locked_sha
        )
        actual = ModelActualPin(
            package="onex-change-control", version="0.5.1", git_sha=head_sha
        )
        result = compare_pins(expected, actual, repo_root=None)
        assert result.matches is False
        assert result.clone_ahead is False
        assert "git SHA drift" in result.mismatch_reason

    def test_clone_behind_lock_is_fatal_not_ahead(self, tmp_path: Path) -> None:
        # Stale clone (the 2026-06-11 crash shape): clone HEAD is the OLD commit,
        # lock pins a DESCENDANT. Ancestry is the wrong direction -> fatal.
        repo, old_sha, new_sha = _make_repo_with_history(
            tmp_path, "onex-change-control", "0.5.1", extra_commits=1
        )
        expected = ModelLockPin(
            package="onex-change-control", version="0.5.1", git_rev=new_sha
        )
        actual = ModelActualPin(
            package="onex-change-control", version="0.5.1", git_sha=old_sha
        )
        result = compare_pins(expected, actual, repo_root=repo)
        assert result.matches is False
        assert result.clone_ahead is False
        assert "git SHA drift" in result.mismatch_reason

    def test_version_mismatch_blocks_clone_ahead_exception(
        self, tmp_path: Path
    ) -> None:
        # Even if the clone HEAD descends from the locked SHA, a version mismatch
        # is fatal in any direction -- the clone-ahead exception is version-gated.
        repo, locked_sha, head_sha = _make_repo_with_history(
            tmp_path, "onex-change-control", "0.6.0", extra_commits=1
        )
        expected = ModelLockPin(
            package="onex-change-control", version="0.5.1", git_rev=locked_sha
        )
        actual = ModelActualPin(
            package="onex-change-control", version="0.6.0", git_sha=head_sha
        )
        result = compare_pins(expected, actual, repo_root=repo)
        assert result.matches is False
        assert result.clone_ahead is False
        assert "version drift" in result.mismatch_reason

    def test_unrelated_sha_not_present_in_clone_is_fatal(self, tmp_path: Path) -> None:
        # Locked SHA is not an object in this clone (unrelated history / unfetched
        # rev): ancestry is unprovable -> fatal, never clone-ahead.
        repo, _first_sha, head_sha = _make_repo_with_history(
            tmp_path, "onex-change-control", "0.5.1", extra_commits=0
        )
        bogus = "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef"
        expected = ModelLockPin(
            package="onex-change-control", version="0.5.1", git_rev=bogus
        )
        actual = ModelActualPin(
            package="onex-change-control", version="0.5.1", git_sha=head_sha
        )
        result = compare_pins(expected, actual, repo_root=repo)
        assert result.matches is False
        assert result.clone_ahead is False
        assert "git SHA drift" in result.mismatch_reason


@pytest.mark.unit
class TestDriftDirection:
    def test_stale_clone_is_backward(self) -> None:
        # The exact 2026-06-11 crash: clone 0.37.0 older than locked 0.38.1.
        expected = ModelLockPin(package="omnibase-infra", version="0.38.1")
        actual = ModelActualPin(
            package="omnibase-infra", version="0.37.0", git_sha="2c1d672f"
        )
        assert compare_pins(expected, actual).drift_direction == "backward"

    def test_newer_clone_is_forward(self) -> None:
        # Routine state: clones lead the lock until the bot bumps it.
        expected = ModelLockPin(package="omnibase-infra", version="0.38.1")
        actual = ModelActualPin(
            package="omnibase-infra", version="0.38.3", git_sha="b7c93a8e"
        )
        assert compare_pins(expected, actual).drift_direction == "forward"

    def test_match_is_none(self) -> None:
        expected = ModelLockPin(package="omnibase-spi", version="0.20.6")
        actual = ModelActualPin(package="omnibase-spi", version="0.20.6", git_sha="x")
        assert compare_pins(expected, actual).drift_direction == "none"

    def test_non_numeric_version_is_unknown(self) -> None:
        expected = ModelLockPin(package="omnimarket", version="0.4.3")
        actual = ModelActualPin(package="omnimarket", version="0.4.3-dev", git_sha="x")
        assert compare_pins(expected, actual).drift_direction == "unknown"


@pytest.mark.unit
class TestForwardDriftWorkspaceMode:
    """OMN-13902/OMN-14138: registry-sourced forward drift is non-fatal in a
    workspace build (the OMN-13929 disarm-bump steady state), but backward drift,
    non-comparable versions, git-sourced drift, and every mismatch in release mode
    stay fatal.
    """

    def test_registry_forward_drift_passes_in_workspace_mode(self) -> None:
        # The live blocker shape: core lock=0.46.5 (registry) clone=0.46.6.
        expected = ModelLockPin(package="omnibase-core", version="0.46.5", git_rev=None)
        actual = ModelActualPin(
            package="omnibase-core", version="0.46.6", git_sha="deadbeef"
        )
        result = compare_pins(expected, actual, workspace_mode=True)
        assert result.matches is True
        assert result.forward_drift_allowed is True
        assert result.clone_ahead is False
        assert result.drift_direction == "forward"
        assert result.mismatch_reason == ""
        assert "forward-drift allowed" in result.note

    def test_registry_forward_drift_is_fatal_in_release_mode(self) -> None:
        # Release build installs the published wheel -- forward is a real skew.
        expected = ModelLockPin(package="omnibase-core", version="0.46.5", git_rev=None)
        actual = ModelActualPin(
            package="omnibase-core", version="0.46.6", git_sha="deadbeef"
        )
        result = compare_pins(expected, actual, workspace_mode=False)
        assert result.matches is False
        assert result.forward_drift_allowed is False
        assert result.drift_direction == "forward"
        assert "version drift" in result.mismatch_reason

    def test_registry_forward_drift_default_mode_is_fatal(self) -> None:
        # workspace_mode defaults to False (fail-closed): forward stays fatal.
        expected = ModelLockPin(package="omnibase-core", version="0.46.5")
        actual = ModelActualPin(
            package="omnibase-core", version="0.46.6", git_sha="deadbeef"
        )
        result = compare_pins(expected, actual)
        assert result.matches is False
        assert result.forward_drift_allowed is False

    def test_registry_backward_drift_is_fatal_even_in_workspace_mode(self) -> None:
        # The live real bug: spi lock=0.23.1 (registry) clone=0.23.0 -- stale clone,
        # the 2026-06-11 crash direction. Fatal regardless of build mode.
        expected = ModelLockPin(package="omnibase-spi", version="0.23.1", git_rev=None)
        actual = ModelActualPin(
            package="omnibase-spi", version="0.23.0", git_sha="cafef00d"
        )
        result = compare_pins(expected, actual, workspace_mode=True)
        assert result.matches is False
        assert result.forward_drift_allowed is False
        assert result.drift_direction == "backward"
        assert "version drift" in result.mismatch_reason

    def test_registry_exact_match_passes_without_forward_note(self) -> None:
        expected = ModelLockPin(package="omnibase-spi", version="0.23.0", git_rev=None)
        actual = ModelActualPin(
            package="omnibase-spi", version="0.23.0", git_sha="anything"
        )
        result = compare_pins(expected, actual, workspace_mode=True)
        assert result.matches is True
        assert result.forward_drift_allowed is False
        assert result.drift_direction == "none"

    def test_non_comparable_version_is_fatal_in_workspace_mode(self) -> None:
        # Garbage / non-numeric mismatch classifies as "unknown", never "forward" --
        # it must fail even in workspace mode (we cannot prove the clone is ahead).
        expected = ModelLockPin(package="omnimarket", version="0.4.3", git_rev=None)
        actual = ModelActualPin(
            package="omnimarket", version="0.4.6-dev", git_sha="abc123"
        )
        result = compare_pins(expected, actual, workspace_mode=True)
        assert result.matches is False
        assert result.forward_drift_allowed is False
        assert result.drift_direction == "unknown"

    def test_git_sourced_forward_drift_stays_fatal_in_workspace_mode(self) -> None:
        # Git-sourced pins keep the stronger SHA-ancestry proof: a forward VERSION
        # bump on a git pin means the immutable rev pin is stale (re-bump it), not
        # steady-state noise. The registry forward-allow never applies here.
        expected = ModelLockPin(
            package="omnibase-infra",
            version="0.38.4",
            git_rev="7e52d5b0046c394b38454b97157e7a7191e6f008",
        )
        actual = ModelActualPin(
            package="omnibase-infra",
            version="0.38.5",
            git_sha="ffffffffffffffffffffffffffffffffffffffff",
        )
        result = compare_pins(expected, actual, workspace_mode=True)
        assert result.matches is False
        assert result.forward_drift_allowed is False
        assert result.drift_direction == "forward"
        assert "version drift" in result.mismatch_reason


@pytest.mark.unit
class TestCheckPins:
    def _write_lock(self, tmp_path: Path) -> Path:
        lock = tmp_path / "uv.lock"
        lock.write_text(LOCK_FIXTURE, encoding="utf-8")
        return lock

    def _make_clone(self, tmp_path: Path, name: str, version: str) -> Path:
        root = tmp_path / name
        root.mkdir()
        (root / "pyproject.toml").write_text(
            f'[project]\nname = "{name}"\nversion = "{version}"\n',
            encoding="utf-8",
        )
        _git(["init", "-q"], root)
        _git(["add", "-A"], root)
        _git(
            ["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "init"], root
        )
        return root

    def test_missing_lock_returns_2(self, tmp_path: Path) -> None:
        rc = check_pins(
            tmp_path / "nope.lock",
            {"omnibase-infra": tmp_path},
            output_path=None,
        )
        assert rc == 2

    def test_version_match_passes(self, tmp_path: Path) -> None:
        lock = self._write_lock(tmp_path)
        # spi is the registry pin (version-only): a matching clone passes.
        clone = self._make_clone(tmp_path, "omnibase-spi", "0.20.6")
        out = tmp_path / "out.json"
        rc = check_pins(lock, {"omnibase-spi": clone}, output_path=out)
        assert rc == 0
        payload = json.loads(out.read_text())
        assert payload["drift_count"] == 0
        assert payload["allow_drift"] is False

    def test_backward_drift_aborts(self, tmp_path: Path) -> None:
        lock = self._write_lock(tmp_path)
        clone = self._make_clone(tmp_path, "omnibase-spi", "0.19.0")
        out = tmp_path / "out.json"
        rc = check_pins(lock, {"omnibase-spi": clone}, output_path=out)
        assert rc == 1
        payload = json.loads(out.read_text())
        assert payload["drift_count"] == 1
        assert payload["comparisons"][0]["drift_direction"] == "backward"

    def test_allow_drift_records_and_proceeds(self, tmp_path: Path) -> None:
        lock = self._write_lock(tmp_path)
        clone = self._make_clone(tmp_path, "omnibase-spi", "0.19.0")
        out = tmp_path / "out.json"
        rc = check_pins(
            lock, {"omnibase-spi": clone}, output_path=out, allow_drift=True
        )
        assert rc == 0
        payload = json.loads(out.read_text())
        assert payload["allow_drift"] is True
        assert payload["drift_count"] == 1

    def _write_git_lock(
        self, tmp_path: Path, package: str, version: str, rev: str
    ) -> Path:
        # A lock that git-pins ``package`` at ``rev`` so check_pins exercises the
        # ancestry path (the registry-pin LOCK_FIXTURE has no rev to compare).
        lock = tmp_path / "uv.lock"
        lock.write_text(
            "[[package]]\n"
            f'name = "{package}"\n'
            f'version = "{version}"\n'
            f'source = {{ git = "https://github.com/OmniNode-ai/{package}.git'
            f'?rev={rev}#{rev}" }}\n',
            encoding="utf-8",
        )
        return lock

    def test_same_version_clone_ahead_passes_with_note(self, tmp_path: Path) -> None:
        # OMN-13403: lock git-pins the OLD commit; clone HEAD descends from it,
        # same version. Build proceeds (rc 0), recorded as clone-ahead not drift.
        repo, locked_sha, head_sha = _make_repo_with_history(
            tmp_path, "onex-change-control", "0.5.1", extra_commits=1
        )
        lock = self._write_git_lock(
            tmp_path, "onex-change-control", "0.5.1", locked_sha
        )
        out = tmp_path / "out.json"
        rc = check_pins(lock, {"onex-change-control": repo}, output_path=out)
        assert rc == 0
        payload = json.loads(out.read_text())
        assert payload["drift_count"] == 0
        assert payload["clone_ahead_count"] == 1
        comp = payload["comparisons"][0]
        assert comp["matches"] is True
        assert comp["clone_ahead"] is True
        assert comp["actual_git_sha"] == head_sha

    def test_clone_behind_lock_aborts(self, tmp_path: Path) -> None:
        # Stale clone shape: lock git-pins the NEW commit, clone HEAD is the OLD
        # ancestor. Wrong-direction ancestry -> fatal drift (rc 1).
        repo, old_sha, new_sha = _make_repo_with_history(
            tmp_path, "onex-change-control", "0.5.1", extra_commits=1
        )
        # Re-point the clone HEAD back to the old commit so it is BEHIND the lock.
        _git(["reset", "-q", "--hard", old_sha], repo)
        lock = self._write_git_lock(tmp_path, "onex-change-control", "0.5.1", new_sha)
        out = tmp_path / "out.json"
        rc = check_pins(lock, {"onex-change-control": repo}, output_path=out)
        assert rc == 1
        payload = json.loads(out.read_text())
        assert payload["drift_count"] == 1
        assert payload["clone_ahead_count"] == 0

    def _write_registry_lock(self, tmp_path: Path, package: str, version: str) -> Path:
        # A registry-sourced (no git rev) lock so check_pins exercises the
        # OMN-13902 forward-drift path (version is the only ordering signal).
        lock = tmp_path / "uv.lock"
        lock.write_text(
            "[[package]]\n"
            f'name = "{package}"\n'
            f'version = "{version}"\n'
            'source = { registry = "https://pypi.org/simple" }\n',
            encoding="utf-8",
        )
        return lock

    def test_registry_forward_drift_passes_in_workspace_mode(
        self, tmp_path: Path
    ) -> None:
        # OMN-13902 real case: core lock=0.46.5 clone=0.46.6, registry-sourced.
        # A workspace build vendors the newer clone -> rc 0, recorded forward-OK.
        lock = self._write_registry_lock(tmp_path, "omnibase-core", "0.46.5")
        clone = self._make_clone(tmp_path, "omnibase-core", "0.46.6")
        out = tmp_path / "out.json"
        rc = check_pins(
            lock, {"omnibase-core": clone}, output_path=out, workspace_mode=True
        )
        assert rc == 0
        payload = json.loads(out.read_text())
        assert payload["workspace_mode"] is True
        assert payload["drift_count"] == 0
        assert payload["forward_drift_allowed_count"] == 1
        comp = payload["comparisons"][0]
        assert comp["matches"] is True
        assert comp["forward_drift_allowed"] is True
        assert comp["drift_direction"] == "forward"

    def test_registry_forward_drift_aborts_in_release_mode(
        self, tmp_path: Path
    ) -> None:
        # Same core lock=0.46.5 clone=0.46.6, but a release build (default) installs
        # the published wheel -- forward is a real skew -> rc 1.
        lock = self._write_registry_lock(tmp_path, "omnibase-core", "0.46.5")
        clone = self._make_clone(tmp_path, "omnibase-core", "0.46.6")
        out = tmp_path / "out.json"
        rc = check_pins(lock, {"omnibase-core": clone}, output_path=out)
        assert rc == 1
        payload = json.loads(out.read_text())
        assert payload["workspace_mode"] is False
        assert payload["drift_count"] == 1
        assert payload["forward_drift_allowed_count"] == 0
        assert payload["comparisons"][0]["drift_direction"] == "forward"

    def test_registry_backward_drift_aborts_in_workspace_mode(
        self, tmp_path: Path
    ) -> None:
        # OMN-13902 real case (the genuine bug): spi lock=0.23.1 clone=0.23.0 --
        # stale clone, fatal even in workspace mode (rc 1). This is spi#258's case.
        lock = self._write_registry_lock(tmp_path, "omnibase-spi", "0.23.1")
        clone = self._make_clone(tmp_path, "omnibase-spi", "0.23.0")
        out = tmp_path / "out.json"
        rc = check_pins(
            lock, {"omnibase-spi": clone}, output_path=out, workspace_mode=True
        )
        assert rc == 1
        payload = json.loads(out.read_text())
        assert payload["drift_count"] == 1
        assert payload["forward_drift_allowed_count"] == 0
        assert payload["comparisons"][0]["drift_direction"] == "backward"


_DYNAMIC_PYPROJECT = (
    '[project]\nname = "omnibase_core"\ndynamic = ["version"]\n\n'
    "[tool.hatch.version.raw-options]\n"
    'git_describe_command = ["git", "describe", "--dirty", "--tags", "--long",'
    ' "--match", "v[0-9]*"]\n'
)


def _make_release_tag_clone(tmp_path: Path, tag: str) -> Path:
    """A git-derived clone staged at release tag ``tag`` (HEAD is the tagged commit)."""
    root = tmp_path / "omnibase_core"
    root.mkdir()
    (root / "pyproject.toml").write_text(_DYNAMIC_PYPROJECT, encoding="utf-8")
    _git(["init", "-q"], root)
    _git(["add", "-A"], root)
    _git(["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "r"], root)
    _git(["tag", tag], root)
    return root


def _registry_core_lock(tmp_path: Path, version: str) -> Path:
    lock = tmp_path / "uv.lock"
    lock.write_text(
        f'[[package]]\nname = "omnibase-core"\nversion = "{version}"\n'
        'source = { registry = "https://pypi.org/simple" }\n',
        encoding="utf-8",
    )
    return lock


@pytest.mark.unit
class TestReleaseTagClone:
    """A sibling staged at a release tag is compared with a commit-less lock by version."""

    def test_release_tag_clone_matches_lock_version(self, tmp_path: Path) -> None:
        root = _make_release_tag_clone(tmp_path, "v1.2.3")
        lock = _registry_core_lock(tmp_path, "1.2.3")
        out = tmp_path / "pins.json"

        rc = check_pins(lock, {"omnibase-core": root}, output_path=out)

        assert rc == 0
        entry = json.loads(out.read_text(encoding="utf-8"))["comparisons"][0]
        assert entry["matches"] is True
        assert entry["actual_version"] == "1.2.3"

    def test_release_tag_clone_version_mismatch_is_refused(
        self, tmp_path: Path
    ) -> None:
        root = _make_release_tag_clone(tmp_path, "v1.2.3")
        lock = _registry_core_lock(tmp_path, "1.2.2")
        out = tmp_path / "pins.json"

        rc = check_pins(lock, {"omnibase-core": root}, output_path=out)

        assert rc == 1
        entry = json.loads(out.read_text(encoding="utf-8"))["comparisons"][0]
        assert entry["matches"] is False
        assert "names no commit" in entry["mismatch_reason"]
