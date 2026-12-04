# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Tests for scripts/preflight_hotpatch_ledger.py (OMN-13014, retro B-1)."""

from __future__ import annotations

import importlib.util
import json
import os
import shlex
import stat
import subprocess
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env

SCRIPT_PATH = (
    Path(__file__).resolve().parents[3] / "scripts" / "preflight_hotpatch_ledger.py"
)


def _load_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "preflight_hotpatch_ledger", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODULE = _load_module()


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
        env={
            **scrub_git_location_env(os.environ),
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@t",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@t",
        },
    )
    return result.stdout.strip()


def _make_repo(root: Path, name: str) -> Path:
    repo = root / name
    repo.mkdir(parents=True)
    _git(repo, "init", "-b", "dev")
    (repo / "f.txt").write_text("one\n")
    _git(repo, "add", "f.txt")
    _git(repo, "commit", "-m", "c1")
    return repo


def _commit(repo: Path, content: str) -> str:
    (repo / "f.txt").write_text(content)
    _git(repo, "add", "f.txt")
    _git(repo, "commit", "-m", content)
    return _git(repo, "rev-parse", "HEAD")


def _write_ledger(
    path: Path,
    rows: list[dict[str, object]],
    schema: int = 1,
) -> Path:
    path.write_text(yaml.safe_dump({"schema": schema, "rows": rows}))
    return path


def _row(
    container: str,
    repo: str,
    commit: str,
    *,
    lane: str = "stability-test",
    file: str = "/app/x.py",
    prepatch: str = "/app/x.py.prepatch",
) -> dict[str, object]:
    return {
        "container": container,
        "lane": lane,
        "file": file,
        "prepatch_path": prepatch,
        "source_repo": repo,
        "source_pr": f"OmniNode-ai/{repo}#1",
        "merge_commit": commit,
        "merged": True,
    }


def _fake_docker(bin_dir: Path, prepatch_lines: list[str], rc: int = 0) -> str:
    """Create a stub docker executable whose `exec` prints the given paths."""
    script = bin_dir / "docker"
    body = "\n".join(prepatch_lines)
    script.write_text(
        f'#!/bin/sh\nif [ "$1" = "exec" ]; then\n'
        f'cat <<"EOF"\n{body}\nEOF\nexit {rc}\nfi\nexit 0\n'
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script)


def _fake_docker_exec_fails(bin_dir: Path, stderr_text: str, rc: int = 1) -> str:
    """Create a stub docker executable whose `exec` fails, writing stderr_text
    to stderr -- for exercising tripwire_prepatch_files' failure branches
    (OMN-16111: container-absent vs. every other exec failure)."""
    script = bin_dir / "docker"
    script.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "exec" ]; then\n'
        f'  cat >&2 <<"EOF"\n{stderr_text}\nEOF\n'
        f"  exit {rc}\n"
        "fi\n"
        "exit 0\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script)


@pytest.mark.unit
class TestAncestorGate:
    def test_pass_when_merge_commit_in_build_ref(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path, "omnimarket")
        sha = _commit(repo, "two")
        ledger = _write_ledger(
            tmp_path / "ledger.yaml", [_row("c1", "omnimarket", sha)]
        )
        rc = MODULE.main(
            [
                "--container",
                "c1",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(ledger),
                "--build-ref",
                f"omnimarket={_git(repo, 'rev-parse', 'HEAD')}",
                "--skip-tripwire",
            ]
        )
        assert rc == 0

    def test_fail_when_merge_commit_not_in_build_ref(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path, "omnimarket")
        base = _git(repo, "rev-parse", "HEAD")
        unmerged = _commit(repo, "two")  # build ref = base, patch commit after it
        ledger = _write_ledger(
            tmp_path / "ledger.yaml", [_row("c1", "omnimarket", unmerged)]
        )
        rc = MODULE.main(
            [
                "--container",
                "c1",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(ledger),
                "--build-ref",
                f"omnimarket={base}",
                "--skip-tripwire",
            ]
        )
        assert rc == 1

    def test_unknown_commit_is_config_error(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path, "omnimarket")
        ledger = _write_ledger(
            tmp_path / "ledger.yaml",
            [_row("c1", "omnimarket", "0" * 40)],
        )
        rc = MODULE.main(
            [
                "--container",
                "c1",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(ledger),
                "--build-ref",
                f"omnimarket={_git(repo, 'rev-parse', 'HEAD')}",
                "--skip-tripwire",
            ]
        )
        assert rc == 2

    def test_build_ref_defaults_to_clone_head(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path, "omnimarket")
        sha = _commit(repo, "two")
        ledger = _write_ledger(
            tmp_path / "ledger.yaml", [_row("c1", "omnimarket", sha)]
        )
        rc = MODULE.main(
            [
                "--container",
                "c1",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(ledger),
                "--skip-tripwire",
            ]
        )
        assert rc == 0

    def test_lane_scope_selects_rows(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path, "omnimarket")
        base = _git(repo, "rev-parse", "HEAD")
        unmerged = _commit(repo, "two")
        ledger = _write_ledger(
            tmp_path / "ledger.yaml",
            [
                _row("c1", "omnimarket", unmerged, lane="stability-test"),
                _row("c2", "omnimarket", base, lane="prod"),
            ],
        )
        # prod lane only sees the merged row -> pass
        rc = MODULE.main(
            [
                "--lane",
                "prod",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(ledger),
                "--build-ref",
                f"omnimarket={base}",
                "--skip-tripwire",
            ]
        )
        assert rc == 0
        # stability lane sees the unmerged row -> fail
        rc = MODULE.main(
            [
                "--lane",
                "stability-test",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(ledger),
                "--build-ref",
                f"omnimarket={base}",
                "--skip-tripwire",
            ]
        )
        assert rc == 1


def _diverge(repo: Path) -> tuple[str, str, str]:
    """Build two non-linear lineages from a shared base.

    Returns ``(base, dev_tip, main_tip)`` where ``dev_tip`` and ``main_tip`` are
    siblings — neither is an ancestor of the other. This models dev->main squash
    promotion, where the same patch content lands as two unrelated commits.
    """
    base = _git(repo, "rev-parse", "HEAD")
    dev_tip = _commit(repo, "dev-lineage")
    _git(repo, "checkout", "-b", "main", base)
    main_tip = _commit(repo, "main-lineage")
    _git(repo, "checkout", "dev")
    return base, dev_tip, main_tip


@pytest.mark.unit
class TestDualLineageMergeCommitList:
    def _list_row(
        self, container: str, repo: str, commits: list[str]
    ) -> dict[str, object]:
        row = _row(container, repo, "placeholder")
        row["merge_commit"] = commits
        return row

    def _run(self, tmp_path: Path, ledger: Path, build_ref: str) -> int:
        return MODULE.main(
            [
                "--container",
                "c1",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(ledger),
                "--build-ref",
                build_ref,
                "--skip-tripwire",
            ]
        )

    def test_list_passes_when_dev_candidate_is_ancestor(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path, "omnimarket")
        _base, dev_tip, main_tip = _diverge(repo)
        ledger = _write_ledger(
            tmp_path / "ledger.yaml",
            [self._list_row("c1", "omnimarket", [dev_tip, main_tip])],
        )
        # Building the dev ref: dev candidate is an ancestor, main candidate is
        # a sibling that is NOT an ancestor -> row still passes.
        assert self._run(tmp_path, ledger, f"omnimarket={dev_tip}") == 0

    def test_list_passes_when_main_candidate_is_ancestor(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path, "omnimarket")
        _base, dev_tip, main_tip = _diverge(repo)
        ledger = _write_ledger(
            tmp_path / "ledger.yaml",
            [self._list_row("c1", "omnimarket", [dev_tip, main_tip])],
        )
        # Symmetric case: building the main ref, only the main candidate matches.
        assert self._run(tmp_path, ledger, f"omnimarket={main_tip}") == 0

    def test_list_passes_regardless_of_candidate_order(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path, "omnimarket")
        _base, dev_tip, main_tip = _diverge(repo)
        ledger = _write_ledger(
            tmp_path / "ledger.yaml",
            [self._list_row("c1", "omnimarket", [main_tip, dev_tip])],
        )
        assert self._run(tmp_path, ledger, f"omnimarket={dev_tip}") == 0

    def test_list_fails_when_no_candidate_is_ancestor(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        repo = _make_repo(tmp_path, "omnimarket")
        base, dev_tip, main_tip = _diverge(repo)
        ledger = _write_ledger(
            tmp_path / "ledger.yaml",
            [self._list_row("c1", "omnimarket", [dev_tip, main_tip])],
        )
        # Building the shared base: neither sibling candidate is an ancestor.
        assert self._run(tmp_path, ledger, f"omnimarket={base}") == 1
        err = capsys.readouterr().err
        # Failure message lists every candidate.
        assert dev_tip in err
        assert main_tip in err

    def test_list_all_unknown_is_config_error(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path, "omnimarket")
        ledger = _write_ledger(
            tmp_path / "ledger.yaml",
            [self._list_row("c1", "omnimarket", ["0" * 40, "1" * 40])],
        )
        assert (
            self._run(tmp_path, ledger, f"omnimarket={_git(repo, 'rev-parse', 'HEAD')}")
            == 2
        )

    def test_list_with_one_unknown_candidate_still_passes(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path, "omnimarket")
        _base, dev_tip, _main_tip = _diverge(repo)
        ledger = _write_ledger(
            tmp_path / "ledger.yaml",
            [self._list_row("c1", "omnimarket", ["0" * 40, dev_tip])],
        )
        # An unknown candidate is tolerated as long as a known one is an
        # ancestor of the build ref.
        assert self._run(tmp_path, ledger, f"omnimarket={dev_tip}") == 0

    def test_scalar_row_unchanged_pass(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path, "omnimarket")
        sha = _commit(repo, "two")
        ledger = _write_ledger(
            tmp_path / "ledger.yaml", [_row("c1", "omnimarket", sha)]
        )
        assert self._run(tmp_path, ledger, f"omnimarket={sha}") == 0

    def test_empty_list_is_config_error(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path, "omnimarket")
        ledger = _write_ledger(
            tmp_path / "ledger.yaml",
            [self._list_row("c1", "omnimarket", [])],
        )
        assert (
            self._run(tmp_path, ledger, f"omnimarket={_git(repo, 'rev-parse', 'HEAD')}")
            == 2
        )


@pytest.mark.unit
class TestLedgerLoading:
    def test_missing_ledger_is_config_error(self, tmp_path: Path) -> None:
        _make_repo(tmp_path, "omnimarket")
        rc = MODULE.main(
            [
                "--container",
                "c1",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(tmp_path / "nope.yaml"),
                "--skip-tripwire",
            ]
        )
        assert rc == 2

    def test_unsupported_schema_is_config_error(self, tmp_path: Path) -> None:
        _make_repo(tmp_path, "omnimarket")
        ledger = _write_ledger(tmp_path / "ledger.yaml", [], schema=99)
        rc = MODULE.main(
            [
                "--container",
                "c1",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(ledger),
                "--skip-tripwire",
            ]
        )
        assert rc == 2

    def test_empty_rows_pass(self, tmp_path: Path) -> None:
        _make_repo(tmp_path, "omnimarket")
        ledger = _write_ledger(tmp_path / "ledger.yaml", [])
        rc = MODULE.main(
            [
                "--container",
                "c1",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(ledger),
                "--skip-tripwire",
            ]
        )
        assert rc == 0


@pytest.mark.unit
class TestTripwire:
    def _ledger_with_merged_row(
        self, tmp_path: Path, prepatch: str
    ) -> tuple[Path, str]:
        repo = _make_repo(tmp_path, "omnimarket")
        sha = _commit(repo, "two")
        ledger = _write_ledger(
            tmp_path / "ledger.yaml",
            [_row("c1", "omnimarket", sha, prepatch=prepatch)],
        )
        return ledger, sha

    def test_ledgered_prepatch_passes_pre_rebuild(self, tmp_path: Path) -> None:
        ledger, _ = self._ledger_with_merged_row(tmp_path, "/app/x.py.prepatch")
        docker = _fake_docker(tmp_path, ["/app/x.py.prepatch"])
        rc = MODULE.main(
            [
                "--container",
                "c1",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(ledger),
                "--docker-cmd",
                docker,
            ]
        )
        assert rc == 0

    def test_unledgered_prepatch_fails(self, tmp_path: Path) -> None:
        ledger, _ = self._ledger_with_merged_row(tmp_path, "/app/x.py.prepatch")
        docker = _fake_docker(
            tmp_path, ["/app/x.py.prepatch", "/app/rogue.py.prepatch"]
        )
        rc = MODULE.main(
            [
                "--container",
                "c1",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(ledger),
                "--docker-cmd",
                docker,
            ]
        )
        assert rc == 1

    def test_post_rebuild_fails_on_any_prepatch(self, tmp_path: Path) -> None:
        ledger, _ = self._ledger_with_merged_row(tmp_path, "/app/x.py.prepatch")
        docker = _fake_docker(tmp_path, ["/app/x.py.prepatch"])
        rc = MODULE.main(
            [
                "--container",
                "c1",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(ledger),
                "--docker-cmd",
                docker,
                "--post-rebuild",
            ]
        )
        assert rc == 1

    def test_post_rebuild_passes_when_clean(self, tmp_path: Path) -> None:
        ledger, _ = self._ledger_with_merged_row(tmp_path, "/app/x.py.prepatch")
        docker = _fake_docker(tmp_path, [])
        rc = MODULE.main(
            [
                "--container",
                "c1",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(ledger),
                "--docker-cmd",
                docker,
                "--post-rebuild",
            ]
        )
        assert rc == 0

    def test_exec_failure_fails_gate(self, tmp_path: Path) -> None:
        ledger, _ = self._ledger_with_merged_row(tmp_path, "/app/x.py.prepatch")
        docker = _fake_docker(tmp_path, [], rc=1)
        rc = MODULE.main(
            [
                "--container",
                "c1",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(ledger),
                "--docker-cmd",
                docker,
            ]
        )
        assert rc == 1

    # -- OMN-16111: cold-bring-up-aware container-absence handling ----------

    def test_warm_absent_container_fails_unchanged(self, tmp_path: Path) -> None:
        """Without --cold-start (every existing warm-refresh call site), a
        container that does not exist stays a hard failure -- byte-for-byte
        the pre-OMN-16111 behavior."""
        ledger, _ = self._ledger_with_merged_row(tmp_path, "/app/x.py.prepatch")
        docker = _fake_docker_exec_fails(
            tmp_path, "Error response from daemon: No such container: c1"
        )
        rc = MODULE.main(
            [
                "--container",
                "c1",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(ledger),
                "--docker-cmd",
                docker,
            ]
        )
        assert rc == 1

    def test_cold_start_absent_container_is_skipped_not_failed(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """With --cold-start, a ledgered container that does not exist yet
        (this run is what creates it) is 0 .prepatch files, not a failure."""
        ledger, _ = self._ledger_with_merged_row(tmp_path, "/app/x.py.prepatch")
        docker = _fake_docker_exec_fails(
            tmp_path, "Error response from daemon: No such container: c1"
        )
        rc = MODULE.main(
            [
                "--container",
                "c1",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(ledger),
                "--docker-cmd",
                docker,
                "--cold-start",
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "does not exist yet" in out

    def test_cold_start_other_exec_error_still_fails(self, tmp_path: Path) -> None:
        """--cold-start narrowly carves out container-absence only -- every
        other exec failure (permission error, daemon hiccup, ...) stays a
        hard failure even under --cold-start."""
        ledger, _ = self._ledger_with_merged_row(tmp_path, "/app/x.py.prepatch")
        docker = _fake_docker_exec_fails(tmp_path, "permission denied")
        rc = MODULE.main(
            [
                "--container",
                "c1",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(ledger),
                "--docker-cmd",
                docker,
                "--cold-start",
            ]
        )
        assert rc == 1


@pytest.mark.unit
class TestBypass:
    def test_valid_receipt_bypasses(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(
            "HOTPATCH_PREFLIGHT_BYPASS", "# skip-token-allowed: receipt-abc-123"
        )
        rc = MODULE.main(
            [
                "--container",
                "c1",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(tmp_path / "absent.yaml"),
            ]
        )
        assert rc == 0

    def test_malformed_bypass_is_hard_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HOTPATCH_PREFLIGHT_BYPASS", "because I said so")
        rc = MODULE.main(
            [
                "--container",
                "c1",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(tmp_path / "absent.yaml"),
            ]
        )
        assert rc == 2

    def test_no_bypass_var_runs_gate(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Without bypass, missing ledger is a config error (proves gate ran).
        monkeypatch.delenv("HOTPATCH_PREFLIGHT_BYPASS", raising=False)
        rc = MODULE.main(
            [
                "--container",
                "c1",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(tmp_path / "absent.yaml"),
            ]
        )
        assert rc == 2


@pytest.mark.unit
class TestBuildRefParsing:
    def test_malformed_build_ref_is_config_error(self, tmp_path: Path) -> None:
        _make_repo(tmp_path, "omnimarket")
        ledger = _write_ledger(tmp_path / "ledger.yaml", [])
        rc = MODULE.main(
            [
                "--container",
                "c1",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(ledger),
                "--build-ref",
                "missing-equals",
                "--skip-tripwire",
            ]
        )
        assert rc == 2


@pytest.mark.unit
class TestReconciledRowStatus:
    """OMN-16803 AC5: a superseded row is retired by ``status: reconciled``,
    not by deletion — the ledger keeps the forensic record and the preflight
    skips the row with a printed notice."""

    def _reconciled(self, row: dict[str, object]) -> dict[str, object]:
        row["status"] = "reconciled"
        row["reconciled_utc"] = "2026-08-29T12:00:00Z"
        row["reconciliation_note"] = (
            "rebuild-from-merged-source discharged; .prepatch gone"
        )
        return row

    def test_reconciled_row_is_skipped_with_notice(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A reconciled row is not gated even when its merge commit is NOT an
        ancestor of the build ref — and the skip is announced, never silent."""
        repo = _make_repo(tmp_path, "omnimarket")
        base = _git(repo, "rev-parse", "HEAD")
        unmerged = _commit(repo, "two")
        ledger = _write_ledger(
            tmp_path / "ledger.yaml",
            [self._reconciled(_row("c1", "omnimarket", unmerged))],
        )
        rc = MODULE.main(
            [
                "--container",
                "c1",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(ledger),
                "--build-ref",
                f"omnimarket={base}",
                "--skip-tripwire",
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "SKIP (reconciled" in out
        assert "2026-08-29T12:00:00Z" in out
        assert "1 reconciled" in out

    def test_active_row_alongside_reconciled_still_gated(self, tmp_path: Path) -> None:
        """Retiring one row must not disarm the gate for the rest."""
        repo = _make_repo(tmp_path, "omnimarket")
        base = _git(repo, "rev-parse", "HEAD")
        unmerged = _commit(repo, "two")
        ledger = _write_ledger(
            tmp_path / "ledger.yaml",
            [
                self._reconciled(
                    _row(
                        "c1",
                        "omnimarket",
                        unmerged,
                        file="/app/retired.py",
                        prepatch="/app/retired.py.prepatch",
                    )
                ),
                _row("c1", "omnimarket", unmerged),
            ],
        )
        rc = MODULE.main(
            [
                "--container",
                "c1",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(ledger),
                "--build-ref",
                f"omnimarket={base}",
                "--skip-tripwire",
            ]
        )
        assert rc == 1

    def test_explicit_active_status_is_gated(self, tmp_path: Path) -> None:
        """``status: active`` is the explicit spelling of the default and must
        behave identically to an absent status field."""
        repo = _make_repo(tmp_path, "omnimarket")
        base = _git(repo, "rev-parse", "HEAD")
        unmerged = _commit(repo, "two")
        row = _row("c1", "omnimarket", unmerged)
        row["status"] = "active"
        ledger = _write_ledger(tmp_path / "ledger.yaml", [row])
        rc = MODULE.main(
            [
                "--container",
                "c1",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(ledger),
                "--build-ref",
                f"omnimarket={base}",
                "--skip-tripwire",
            ]
        )
        assert rc == 1

    def test_unknown_status_is_config_error(self, tmp_path: Path) -> None:
        """A typo'd status must fail loudly, never silently drop a live row
        out of the gate's scope."""
        repo = _make_repo(tmp_path, "omnimarket")
        sha = _commit(repo, "two")
        row = _row("c1", "omnimarket", sha)
        row["status"] = "retired"
        ledger = _write_ledger(tmp_path / "ledger.yaml", [row])
        rc = MODULE.main(
            [
                "--container",
                "c1",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(ledger),
                "--build-ref",
                f"omnimarket={sha}",
                "--skip-tripwire",
            ]
        )
        assert rc == 2

    @pytest.mark.parametrize("missing_field", ["reconciled_utc", "reconciliation_note"])
    def test_reconciled_row_requires_audit_fields(
        self, tmp_path: Path, missing_field: str
    ) -> None:
        """Retirement is a recorded decision: a reconciled row without a
        timestamp and a note is a config error, not an accepted retirement."""
        repo = _make_repo(tmp_path, "omnimarket")
        sha = _commit(repo, "two")
        row = self._reconciled(_row("c1", "omnimarket", sha))
        del row[missing_field]
        ledger = _write_ledger(tmp_path / "ledger.yaml", [row])
        rc = MODULE.main(
            [
                "--container",
                "c1",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(ledger),
                "--build-ref",
                f"omnimarket={sha}",
                "--skip-tripwire",
            ]
        )
        assert rc == 2

    def test_reconciled_row_absent_prepatch_emits_no_warn(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The whole point of retiring these rows: their ``.prepatch`` files
        are gone, so they must stop emitting the 'ledgered .prepatch missing'
        WARN on every future preflight."""
        repo = _make_repo(tmp_path, "omnimarket")
        sha = _commit(repo, "two")
        ledger = _write_ledger(
            tmp_path / "ledger.yaml",
            [self._reconciled(_row("c1", "omnimarket", sha))],
        )
        docker = _fake_docker(tmp_path, [])
        rc = MODULE.main(
            [
                "--container",
                "c1",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(ledger),
                "--docker-cmd",
                docker,
            ]
        )
        assert rc == 0
        assert "ledgered .prepatch missing" not in capsys.readouterr().out

    def test_reconciled_row_prepatch_back_on_disk_is_unledgered(
        self, tmp_path: Path
    ) -> None:
        """A retired row is no longer a live patch record. If its ``.prepatch``
        reappears, that is a NEW unledgered patch and must fail — retirement
        must not become a permanent allowlist entry."""
        repo = _make_repo(tmp_path, "omnimarket")
        sha = _commit(repo, "two")
        ledger = _write_ledger(
            tmp_path / "ledger.yaml",
            [self._reconciled(_row("c1", "omnimarket", sha))],
        )
        docker = _fake_docker(tmp_path, ["/app/x.py.prepatch"])
        rc = MODULE.main(
            [
                "--container",
                "c1",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(ledger),
                "--docker-cmd",
                docker,
            ]
        )
        assert rc == 1

    def test_partition_by_status_splits_rows(self, tmp_path: Path) -> None:
        """Unit-level contract of the split used by run_preflight."""
        active = _row("c1", "omnimarket", "0" * 40)
        reconciled = self._reconciled(_row("c2", "omnimarket", "0" * 40))
        got_active, got_reconciled = MODULE.partition_by_status([active, reconciled])
        assert got_active == [active]
        assert got_reconciled == [reconciled]


RECONCILE_NODE = "node_hotpatch_ledger_reconcile_effect"


def _null_row(container: str, repo: str, pr: int, file: str) -> dict[str, object]:
    row = _row(container, repo, "unused", file=file, prepatch=f"{file}.prepatch")
    row["source_pr"] = f"OmniNode-ai/{repo}#{pr}"
    row["merge_commit"] = None
    row["merged"] = False
    return row


def _reconcile_commands(stderr: str) -> list[list[str]]:
    """Every reconcile command the preflight printed, shell-split."""
    prefix = "HOTPATCH-PREFLIGHT RECONCILE: "
    return [
        shlex.split(line.removeprefix(prefix))
        for line in stderr.splitlines()
        if line.startswith(prefix)
    ]


def _payload(command: list[str]) -> dict[str, str]:
    """The JSON the command writes to its ``--input`` file."""
    payload = json.loads(command[command.index("printf") + 2])
    assert isinstance(payload, dict)
    return payload


class TestRefusalNamesTheReconcileCommand:
    """A refusal that a reconcile can clear prints the exact command (OMN-17427).

    Two ``merge_commit: null`` rows once blocked every dev redeploy for hours
    while the refusal said only that the field had the wrong type."""

    def _run(self, tmp_path: Path, rows: list[dict[str, object]], repo: Path) -> int:
        ledger = _write_ledger(tmp_path / "ledger.yaml", rows)
        return int(
            MODULE.main(
                [
                    "--container",
                    "c1",
                    "--clones-root",
                    str(tmp_path),
                    "--ledger",
                    str(ledger),
                    "--build-ref",
                    f"omnimarket={_git(repo, 'rev-parse', 'HEAD')}",
                    "--skip-tripwire",
                ]
            )
        )

    def test_null_merge_commit_prints_runnable_command(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        repo = _make_repo(tmp_path, "omnimarket")
        head = _git(repo, "rev-parse", "HEAD")
        rc = self._run(tmp_path, [_null_row("c1", "omnimarket", 7, "/app/x.py")], repo)

        assert rc == 2
        (command,) = _reconcile_commands(capsys.readouterr().err)
        assert command[command.index("uv") :][:4] == [
            "uv",
            "run",
            "--frozen",
            "--project",
        ]
        assert command[command.index("--project") + 1] == str(
            Path(MODULE.__file__).resolve().parents[1]
        )
        tail = command[command.index("python") :]
        assert tail[:5] == [
            "python",
            "-m",
            "omnibase_core.cli.cli_commands",
            "node",
            RECONCILE_NODE,
        ]
        assert tail[tail.index("--backend") + 1] == "event_bus=inmemory"
        input_file = tail[tail.index("--input") + 1]
        assert command[command.index(">") + 1] == input_file
        assert _payload(command) == {
            "ledger_path": str(tmp_path / "ledger.yaml"),
            "clones_root": str(tmp_path),
            "container": "c1",
            "file": "/app/x.py",
            "merge_commit": "<FIX_MERGE_SHA>",
            "deployed_ref": head,
        }

    def test_every_invalid_row_gets_its_own_command(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        repo = _make_repo(tmp_path, "omnimarket")
        rc = self._run(
            tmp_path,
            [
                _null_row("c1", "omnimarket", 7, "/app/x.py"),
                _null_row("c1", "omnimarket", 8, "/app/y.py"),
            ],
            repo,
        )

        assert rc == 2
        commands = _reconcile_commands(capsys.readouterr().err)
        assert [_payload(c)["file"] for c in commands] == ["/app/x.py", "/app/y.py"]

    def test_merge_commit_is_suggested_from_the_source_pr(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        repo = _make_repo(tmp_path, "omnimarket")
        (repo / "f.txt").write_text("fix\n")
        _git(repo, "add", "f.txt")
        _git(repo, "commit", "-m", "fix the thing (#7)")
        fix = _git(repo, "rev-parse", "HEAD")
        self._run(tmp_path, [_null_row("c1", "omnimarket", 7, "/app/x.py")], repo)

        (command,) = _reconcile_commands(capsys.readouterr().err)
        assert _payload(command)["merge_commit"] == fix

    def test_printed_command_input_reconciles_the_row_end_to_end(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        import asyncio

        from omnibase_infra.handlers.handler_hotpatch_ledger_reconcile import (
            HandlerHotpatchLedgerReconcile,
        )
        from omnibase_infra.models.model_hotpatch_ledger_reconcile_request import (
            ModelHotpatchLedgerReconcileRequest,
        )

        repo = _make_repo(tmp_path, "omnimarket")
        (repo / "f.txt").write_text("fix\n")
        _git(repo, "add", "f.txt")
        _git(repo, "commit", "-m", "fix the thing (#7)")
        assert (
            self._run(tmp_path, [_null_row("c1", "omnimarket", 7, "/app/x.py")], repo)
            == 2
        )
        (command,) = _reconcile_commands(capsys.readouterr().err)
        docker = _fake_docker(tmp_path, [])

        result = asyncio.run(
            HandlerHotpatchLedgerReconcile().handle(
                ModelHotpatchLedgerReconcileRequest(
                    **_payload(command), docker_cmd=docker
                )
            )
        )

        assert result.success, result
        assert (
            self._run(
                tmp_path,
                [yaml.safe_load((tmp_path / "ledger.yaml").read_text())["rows"][0]],
                repo,
            )
            == 0
        )

    def test_unmerged_patch_refusal_names_no_reconcile_command(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Reconcile refuses an unmerged fix, so the preflight must not offer it."""
        repo = _make_repo(tmp_path, "omnimarket")
        base = _git(repo, "rev-parse", "HEAD")
        unmerged = _commit(repo, "two")
        ledger = _write_ledger(
            tmp_path / "ledger.yaml", [_row("c1", "omnimarket", unmerged)]
        )
        rc = MODULE.main(
            [
                "--container",
                "c1",
                "--clones-root",
                str(tmp_path),
                "--ledger",
                str(ledger),
                "--build-ref",
                f"omnimarket={base}",
                "--skip-tripwire",
            ]
        )

        assert rc == 1
        assert "RECONCILE" not in capsys.readouterr().err
