# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Guard tests for the receipt-gate install path.

The current receipt-gate.yml installs the pinned verifier: it fetches the
omnimarket tag, verifies the fetched commit, and does a frozen, non-editable
``uv sync`` into a cleared workspace venv, then imports what it installed.
Historically (OMN-9271) the install built a wheel from source and used
``--no-index --no-deps`` to avoid a stale PyPI wheel.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

# Resolve omni_home via env var (preferred) or walk up from worktree path.
# Worktree layout: $OMNI_HOME/omni_worktrees/<ticket>/<repo>/tests/ci/<file>
#   parents[2] = repo root, parents[3] = ticket dir,
#   parents[4] = omni_worktrees, parents[5] = omni_home
_OMNI_HOME_ENV = os.environ.get("OMNI_HOME")
_OMNI_HOME = (
    Path(_OMNI_HOME_ENV) if _OMNI_HOME_ENV else Path(__file__).resolve().parents[5]
)
_RECEIPT_GATE_YML = (
    _OMNI_HOME / "omnibase_core" / ".github" / "workflows" / "receipt-gate.yml"
)


def _load_yaml(path: Path) -> dict[str, Any]:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


class TestReceiptGateInstallSafeguards:
    """The reusable receipt-gate.yml from omnibase_core must have install safeguards.

    These tests check the LOCAL copy of receipt-gate.yml in the omnibase_core
    canonical clone under $OMNI_HOME, confirming the reusable workflow is sound.
    The ``verifier`` step ("Install the pinned verifier") fetches the pinned
    omnimarket tag, checks the fetched commit, and does a frozen non-editable
    sync into a cleared workspace venv.
    """

    RECEIPT_GATE_YML = _RECEIPT_GATE_YML

    @pytest.fixture(autouse=True)
    def _skip_if_no_canonical_clone(self) -> None:
        if not self.RECEIPT_GATE_YML.exists():
            pytest.skip(
                "omnibase_core canonical clone not present; skipping local-clone guard"
            )

    def _load_receipt_gate(self) -> dict[str, Any]:
        return _load_yaml(self.RECEIPT_GATE_YML)

    def _verifier_run_script(self) -> str:
        workflow = self._load_receipt_gate()
        steps = workflow["jobs"]["dod-verify"]["steps"]
        step = next((s for s in steps if s.get("id") == "verifier"), None)
        assert step is not None, "receipt-gate.yml must have a step with id 'verifier'"
        assert step.get("name") == "Install the pinned verifier", (
            f"verifier step must be named 'Install the pinned verifier', got {step.get('name')!r}"
        )
        run_script: str = step.get("run", "")
        assert run_script, "verifier step must have a run script"
        return run_script

    def test_verify_importable_step_present(self) -> None:
        """A verifier that did not install fails here, not at the first verdict."""
        run_script = self._verifier_run_script()
        assert (
            '"$DOD_VERIFY_PY" -c "import omnimarket.nodes.node_dod_verify"'
            in run_script
        )

    def test_install_resolves_only_what_is_pinned(self) -> None:
        """The tag path takes the tag's own lock; the version path an exact version."""
        run_script = self._verifier_run_script()
        assert 'uv sync --project "$src" --frozen' in run_script
        assert "--no-config" in run_script
        assert '"omnimarket==${VERIFIER_VERSION}"' in run_script

    def test_install_uses_clean_workspace_venv(self) -> None:
        """Each install goes into a venv cleared on the line before it (OMN-12565)."""
        lines = [
            line.strip()
            for line in self._verifier_run_script().splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        venv = '"$GITHUB_WORKSPACE/.dod-verify/venv'
        installs = [
            i
            for i, line in enumerate(lines)
            if "uv sync " in line or "uv pip install " in line
        ]
        assert installs, "verifier step must install with 'uv sync' or 'uv pip install'"
        for i in installs:
            assert lines[i - 1].startswith("uv venv --clear "), lines[i]
            assert venv in lines[i - 1], lines[i - 1]
            assert venv in lines[i], lines[i]

    def test_install_is_from_the_fetched_commit_not_editable(self) -> None:
        """The source installed is the commit the tag resolved to (OMN-9283)."""
        run_script = self._verifier_run_script()
        assert 'if [ "$fetched" != "$tag_sha" ]' in run_script
        assert 'checkout --quiet --detach "$fetched"' in run_script
        assert "--no-editable" in run_script
        assert "pip install -e" not in run_script

    def test_install_records_which_commit_was_installed(self) -> None:
        """An engineer can tell from the run which verifier was installed."""
        run_script = self._verifier_run_script()
        assert '> "$RUNNER_TEMP/dod/verifier-commit.txt"' in run_script
        assert (
            "verifier installed from omnimarket tag $VERIFIER_TAG, commit $tag_sha"
            in run_script
        )
