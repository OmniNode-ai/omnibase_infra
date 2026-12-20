# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26867: the deploy, roll, host check and rebuild changes with no declared trigger stay unreferenced.

A change listed here as a dead candidate has no caller, schedule or timer in the repository; a new
caller makes its entry fail, and the entry then moves to CALLERS with the run line it needs.
"""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

CALLERS = [
    ("scripts/deploy-agent/deploy_agent/consumer.py", "agent_entry.py"),
    ("scripts/deploy-agent/deploy_agent/agent.py", "node_dev_member_redeploy_effect"),
]

DEAD = [
    (
        "lab_stable_host_check",
        ["src", "scripts", ".github", "docker", "config"],
        {
            "src/omnibase_infra/nodes/node_lab_stable_host_check_compute",
            "src/omnibase_infra/handlers/handler_lab_stable_host_check",
            "src/omnibase_infra/models/lab_stable",
            "pyproject.toml",
        },
    ),
    (
        "docker-compose.dev-member.yml",
        ["src", "scripts", ".github", "docker", "config"],
        {"docker/docker-compose.dev-member.yml"},
    ),
    (
        "deploy-runners.sh",
        [".github"],
        {
            ".github/live-contact-exception.md",
            ".github/live-contact-exception",
            ".github/workflows/ci.yml",
            ".github/workflows/runner-pool-spread.yml",
        },
    ),
    ("prepr_runtime_pool", [".github"], {".github/workflows/lab-proof-receipt.yml"}),
]

SKIP_DIRS = {".git", "__pycache__", ".mypy_cache", ".tox", "node_modules"}


@pytest.mark.parametrize(("rel_path", "expected_text"), CALLERS)
def test_caller_file_exists_and_contains_text(
    rel_path: str, expected_text: str
) -> None:
    """Each caller file must exist and contain the expected text."""
    target = ROOT / rel_path
    assert target.is_file(), f"{rel_path} must exist"
    assert expected_text in target.read_text(encoding="utf-8"), (
        f"{rel_path} must contain {expected_text!r}"
    )


def _walk_files(roots: list[str]) -> list[Path]:
    """Yield text files under *roots*, skipping noise directories."""
    results: list[Path] = []
    for root_name in roots:
        root_dir = ROOT / root_name
        if not root_dir.is_dir():
            continue
        for p in root_dir.rglob("*"):
            if not p.is_file():
                continue
            if any(part in SKIP_DIRS for part in p.relative_to(ROOT).parts):
                continue
            results.append(p)
    return results


def _is_allowed(rel: str, allowed: set[str]) -> bool:
    """Return True if *rel* is in *allowed* or starts with an allowed prefix."""
    for a in allowed:
        if rel == a or rel.startswith(a + "/"):
            return True
    return False


@pytest.mark.parametrize(("name", "roots", "allowed"), DEAD)
def test_dead_name_absent_from_unexpected_files(
    name: str, roots: list[str], allowed: set[str]
) -> None:
    """The dead name must not appear outside the explicitly allowed files."""
    offenders: list[str] = []
    for fpath in _walk_files(roots):
        rel = str(fpath.relative_to(ROOT))
        if _is_allowed(rel, allowed):
            continue
        try:
            text = fpath.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if name in text:
            offenders.append(rel)
    assert offenders == [], (
        f"Dead name {name!r} found outside allowed files in: {offenders}"
    )
