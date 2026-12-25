# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Outside-work ratchet over the whole of ``src``: the listed breaks only shrink (OMN-27106).

The changed-files hook ``check-no-io-outside-effects`` judges only the files a
change touches, so a break in an untouched file is never seen. This module judges
every module of the tree with the same omnibase_core checker, adds the lines that
only ``ValidatorNodePurity`` sees on compute and reducer nodes, and compares the
result with a committed list through core's ``run_baselined_hook``.

Writing the list (it is created once and afterwards only shrinks)::

    uv run python -m tests.ci.test_node_purity_ratchet_omn27106 --dir src \\
        --baseline .onex_ratchets/no_io_outside_effects_ratchet.yaml --write-baseline
"""

from __future__ import annotations

import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Final

import pytest
import yaml

from omnibase_core.models.finding_baseline.model_finding_detect_result import (
    ModelFindingDetectResult,
)
from omnibase_core.models.finding_baseline.model_source_finding import (
    ModelSourceFinding,
)
from omnibase_core.models.nodes.no_utcnow_check.model_source_file import (
    ModelSourceFile,
)
from omnibase_core.nodes.node_finding_baseline_check_effect.runtime_finding_baseline_check import (
    run_baselined_hook,
)
from omnibase_core.validation.checker_no_io_outside_effects import (
    resolve_declared_archetype,
)
from omnibase_core.validation.validator_no_io_outside_effects import (
    ValidatorNoIoOutsideEffects,
)
from omnibase_core.validation.validator_node_purity import ValidatorNodePurity
from omnibase_core.validators.no_unguarded_git_subprocess import (
    scrub_git_location_env,
)

pytestmark = pytest.mark.unit

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
SELF: Final[str] = "tests/ci/test_node_purity_ratchet_omn27106.py"
HOOK_ID: Final[str] = "check-no-io-outside-effects"
BASELINE: Final[str] = ".onex_ratchets/no_io_outside_effects_ratchet.yaml"
_ISSUE_MARK: Final[str] = " in a non-EFFECT node package"
_KINDS: Final[frozenset[str]] = frozenset(
    {"compute", "effect", "reducer", "orchestrator"}
)
_PURE_KINDS: Final[frozenset[str]] = frozenset({"compute", "reducer"})


@cache
def _declared_kind(contract: Path) -> str | None:
    """The one node kind the contract declares, else None."""
    data = yaml.safe_load(contract.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return None
    descriptor = data.get("descriptor")
    archetype = (
        descriptor.get("node_archetype") if isinstance(descriptor, dict) else None
    )
    return resolve_declared_archetype([data.get("node_type"), archetype], set(_KINDS))


def _nearest_kind(path: Path) -> str | None:
    for parent in path.resolve().parents:
        contract = parent / "contract.yaml"
        if contract.is_file():
            return _declared_kind(contract)
    return None


def _detect(files: tuple[ModelSourceFile, ...]) -> ModelFindingDetectResult:
    """The outside-work findings of ``files``, one per reported line."""
    no_io = ValidatorNoIoOutsideEffects(root=Path.cwd())
    purity = ValidatorNodePurity()
    findings: list[ModelSourceFinding] = []
    for file in files:
        path = Path(file.path)
        seen_lines: set[int] = set()
        for issue in no_io.validate_file(path).issues:
            line = issue.line_number or 0
            seen_lines.add(line)
            prefix = f"{issue.file_path}:{issue.line_number}: "
            readable = issue.message.startswith(prefix) and _ISSUE_MARK in issue.message
            text = issue.message.removeprefix(prefix).split(_ISSUE_MARK, 1)[0]
            findings.append(
                ModelSourceFinding(
                    path=file.path,
                    line=line,
                    rule=str(issue.rule_name),
                    text=text,
                    message=issue.message,
                    baselinable=readable,
                )
            )
        if _nearest_kind(path) not in _PURE_KINDS:
            continue
        for violation in purity.check_source(path, file.source):
            if violation.line in seen_lines:
                continue
            rule = f"node_purity_{violation.rule.value}"
            findings.append(
                ModelSourceFinding(
                    path=file.path,
                    line=violation.line,
                    rule=rule,
                    text=violation.message,
                    message=f"{file.path}:{violation.line}: {rule}: {violation.message}",
                )
            )
    return ModelFindingDetectResult(findings=tuple(findings), files_checked=len(files))


def main(argv: Sequence[str] | None = None) -> int:
    """Return 0 within the list, 1 on any other finding."""
    return run_baselined_hook(
        argv,
        hook_id=HOOK_ID,
        description="Refuse outside work outside EFFECT nodes; shrink-only list.",
        detect=_detect,
        remediation=(
            "Move the outside work into an EFFECT node, or hand the value in. "
            "The list only shrinks: remove an entry once its line is mended."
        ),
    )


# --- tests -----------------------------------------------------------------

_NODE: Final[str] = "src/pkg/nodes/node_a"
_HANDLER: Final[str] = f"{_NODE}/handlers/handler_x.py"
_PURE: Final[str] = "def handle() -> int:\n    return 42\n"
_IMPURE: Final[str] = (
    "import subprocess\n"
    "from datetime import datetime\n"
    "\n"
    "\n"
    "def handle():\n"
    '    subprocess.run(["ls"])\n'
    "    return datetime.now()\n"
)
_PURITY_ONLY: Final[str] = "from aiokafka import AIOKafkaProducer\n"
_ARGS: Final[tuple[str, ...]] = ("--dir", "src", "--baseline", BASELINE)


def _contract(node_type: str) -> str:
    return f"name: node_a\nnode_type: {node_type}\n"


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.invalid",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=repo,
        env=scrub_git_location_env(),
        capture_output=True,
        check=True,
    )


def _write(repo: Path, name: str, text: str) -> None:
    target = repo / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def _commit(repo: Path, *, merged: bool = True) -> None:
    """Commit everything; ``merged`` moves ``origin/dev`` to the new commit."""
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "plant")
    if merged:
        _git(repo, "update-ref", "refs/remotes/origin/dev", "HEAD")


def _entries(repo: Path) -> int:
    text = (repo / BASELINE).read_text(encoding="utf-8")
    return len(yaml.safe_load(text)["entries"])


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repository with one pure compute node, merged into ``origin/dev``."""
    _git(tmp_path, "init")
    _write(tmp_path, f"{_NODE}/contract.yaml", _contract("COMPUTE_GENERIC"))
    _write(tmp_path, _HANDLER, _PURE)
    _commit(tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_unchanged_unlisted_impure_compute_handler_is_refused(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The break is merged and untouched; the tree scan still refuses it."""
    assert main([*_ARGS, "--write-baseline"]) == 0
    _commit(repo)
    _write(repo, _HANDLER, _IMPURE)
    _commit(repo)
    assert main(_ARGS) == 1
    assert _HANDLER in capsys.readouterr().out


def test_new_compute_node_with_subprocess_and_clock_is_refused(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([*_ARGS, "--write-baseline"]) == 0
    _commit(repo)
    node = "src/pkg/nodes/node_new"
    _write(repo, f"{node}/contract.yaml", _contract("COMPUTE_GENERIC"))
    _write(repo, f"{node}/handlers/handler_new.py", _IMPURE)
    _commit(repo, merged=False)
    assert main(_ARGS) == 1
    out = capsys.readouterr().out
    assert "subprocess.run" in out
    assert "datetime.now" in out


def test_entry_origin_dev_lacks_is_refused(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A list that grew on the branch is refused although it matches the tree."""
    assert main([*_ARGS, "--write-baseline"]) == 0
    _commit(repo)
    _write(repo, _HANDLER, _IMPURE)
    grown = "grown.yaml"
    assert main(["--dir", "src", "--baseline", grown, "--write-baseline"]) == 0
    (repo / grown).replace(repo / BASELINE)
    _commit(repo, merged=False)
    assert main(_ARGS) == 1
    assert "only shrinks" in capsys.readouterr().out


def test_mended_handler_is_refused_as_stale_until_its_entry_goes(
    repo: Path,
) -> None:
    _write(repo, _HANDLER, _IMPURE)
    assert main([*_ARGS, "--write-baseline"]) == 0
    _commit(repo)
    listed = _entries(repo)
    assert listed > 0
    assert main(_ARGS) == 0
    _write(repo, _HANDLER, _PURE)
    assert main(_ARGS) == 1
    assert main([*_ARGS, "--write-baseline"]) == 0
    assert _entries(repo) < listed
    assert main(_ARGS) == 0


def test_line_only_the_purity_validator_sees_is_refused(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(repo, _HANDLER, _PURITY_ONLY)
    _commit(repo)
    assert main(_ARGS) == 1
    assert "node_purity_" in capsys.readouterr().out


def test_same_code_in_an_effect_node_is_not_refused(repo: Path) -> None:
    _write(repo, f"{_NODE}/contract.yaml", _contract("EFFECT_GENERIC"))
    _write(repo, _HANDLER, _PURITY_ONLY + _IMPURE)
    _commit(repo)
    assert main(_ARGS) == 0


# The scan reads every module under src, beyond the 60 s default of a unit shard.
@pytest.mark.timeout(300)
def test_real_tree_is_within_the_list(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)
    assert (REPO_ROOT / BASELINE).is_file()
    assert main(_ARGS) == 0


@pytest.mark.live_contact(
    "tests/ci/fixtures/no_io_outside_effects_first_scan_omn27106.json"
)
def test_list_holds_nothing_beyond_the_recorded_first_scan(
    recorded_response: dict[str, object],
) -> None:
    """Holds the list down where ``origin/dev`` is absent and core compares nothing."""
    findings = recorded_response["findings"]
    assert isinstance(findings, list)
    recorded = Counter((path, rule, text) for path, rule, text in findings)
    listed = Counter(
        (entry["path"], entry["rule"], entry["text"])
        for entry in yaml.safe_load((REPO_ROOT / BASELINE).read_text(encoding="utf-8"))[
            "entries"
        ]
    )
    assert listed - recorded == Counter()


def test_ci_job_verifies_origin_dev_and_runs_this_file() -> None:
    """Without ``origin/dev`` core skips the growth comparison, so the job proves it."""
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    )
    steps = workflow["jobs"]["core-validators"]["steps"]
    lines = [
        line.strip()
        for line in steps[-1]["run"].splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert lines[0] == "set -euo pipefail"
    assert "git rev-parse --verify -q origin/dev" in lines
    assert any(f"pytest {SELF}" in line for line in lines)
    assert "|| true" not in " ".join(lines)
    (setup,) = (s for s in steps if "setup-python-uv" in s.get("uses", ""))
    assert setup["with"]["cache-enabled"] == "false"


if __name__ == "__main__":
    sys.exit(main())
