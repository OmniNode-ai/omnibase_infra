#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Refuse a change that lets a merge rebuild a stable lab runtime.

Ticket: OMN-27237. Enforces the operator ruling of 2026-12-10T18:24:08Z: stable
lab runtimes run only promoted releases, and the one integration runtime takes
every merge and PR proof. Three facts must hold on every change:

1. the lab stable pin record loads through ``ModelLabStablePin`` (digest-only);
2. the merge trigger maps no base branch to the ``dev`` lane;
3. the deploy agent unit and code carry no stability-follow-dev setting;
4. when image digest readings are given (``--readings``), the stability, lab dev
   and cloud dev runtimes all run one sha256 digest (RULING 2026-12-15T16:37:38Z);
5. no plan or contract carries a fixed N-day soak as a cutover rule (RULING
   2026-12-15T17:05:11Z): a cutover is judged on measured state, not elapsed days.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

import yaml
from pydantic import ValidationError

from omnibase_infra.models.lab_stable import ModelLabStablePin

PIN = Path("config/lab/lab-stable-pin.yaml")
TRIGGER = Path("scripts/trigger_rebuild_on_merge.py")
AGENT_DIRS = (
    Path("scripts/deploy-agent/deploy_agent"),
    Path("scripts/deploy-agent/deploy"),
)
FORBIDDEN = ("DEPLOY_AGENT_FOLLOW_STABILITY", "stability-follow-tag")
SUFFIXES = {".py", ".service", ".env", ".template"}
DEV_LANE = "dev"
LANES_NAME = "_BASE_BRANCH_LANES"
TIERS = ("stability", "lab-dev", "cloud-dev")
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
SOAK_SCOPES = (Path("contracts"), Path("docs/plans"))
SOAK_SUFFIXES = {".md", ".yaml", ".yml"}
_COUNT = r"(?:\d+|one|two|three|four|five|six|seven|ten|fourteen)"
SOAK_RULE = re.compile(
    rf"\b{_COUNT}[- ]days?\b[^.\n]{{0,40}}\bsoak\b"
    rf"|\bsoak\b[^.\n]{{0,40}}\b{_COUNT}[- ]days?\b"
    rf"|\b(?:retire|cut ?over|promote|remove|delete)\w*\b[^.\n]{{0,80}}"
    rf"\bafter\b[^.\n]{{0,40}}\b{_COUNT}[- ]days?\b"
    rf"|\b(?:retire|cut ?over|promote|remove|delete)\w*\b[^.\n]{{0,80}}"
    rf"\bran\s+{_COUNT}\s+days?\b",
    re.IGNORECASE,
)


def _pin_violations(root: Path) -> list[str]:
    path = root / PIN
    if not path.is_file():
        return [f"{PIN}: the lab stable pin record is missing"]
    try:
        ModelLabStablePin.model_validate(yaml.safe_load(path.read_text("utf-8")))
    except ValidationError as exc:
        return [
            f"{PIN}: the pin record does not validate: {exc.error_count()} error(s)"
        ]
    return []


def _is_dev(node: ast.expr | None) -> bool:
    return isinstance(node, ast.Constant) and node.value == DEV_LANE


def _trigger_violations(root: Path) -> list[str]:
    path = root / TRIGGER
    if not path.is_file():
        return [f"{TRIGGER}: the merge trigger is missing"]
    found = False
    out: list[str] = []
    for node in ast.parse(path.read_text("utf-8")).body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == LANES_NAME
            and isinstance(node.value, ast.Dict)
        ):
            found = True
            out.extend(
                f"{TRIGGER}: a base branch maps to the {DEV_LANE} lane"
                for value in node.value.values
                if _is_dev(value)
            )
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Subscript)
            and isinstance(t.value, ast.Name)
            and t.value.id == LANES_NAME
            for t in node.targets
        ):
            if _is_dev(node.value):
                out.append(f"{TRIGGER}: a base branch maps to the {DEV_LANE} lane")
    if not found:
        out.append(f"{TRIGGER}: {LANES_NAME} is not a dict literal")
    return out


def _agent_violations(root: Path) -> list[str]:
    files = sorted(
        p
        for d in AGENT_DIRS
        for p in (root / d).rglob("*")
        if p.is_file() and p.suffix in SUFFIXES
    )
    return [
        f"{p.relative_to(root)}: names {token}"
        for p in files
        for token in FORBIDDEN
        if token in p.read_text("utf-8")
    ]


def digest_violations(readings: dict[str, str]) -> list[str]:
    """Refuse readings where the three runtimes do not run one sha256 digest."""
    out = [
        f"readings: no digest for the {t} runtime" for t in TIERS if t not in readings
    ]
    out.extend(
        f"readings: the {tier} runtime digest is not a sha256 digest"
        for tier, digest in readings.items()
        if not DIGEST.fullmatch(digest)
    )
    if not out and len(set(readings.values())) != 1:
        out.append(
            "readings: the stability, lab dev and cloud dev runtimes run different "
            "image digests: " + ", ".join(f"{t}={readings[t]}" for t in TIERS)
        )
    return out


def soak_violations(root: Path) -> list[str]:
    """Refuse a plan or contract that gates a cutover on a fixed count of days."""
    out: list[str] = []
    for scope in SOAK_SCOPES:
        base = root / scope
        if not base.is_dir():
            continue
        for path in sorted(p for p in base.rglob("*") if p.is_file()):
            if path.suffix not in SOAK_SUFFIXES:
                continue
            for number, line in enumerate(path.read_text("utf-8").splitlines(), 1):
                if SOAK_RULE.search(line):
                    out.append(
                        f"{path.relative_to(root)}:{number}: a fixed N-day soak is "
                        "a cutover rule"
                    )
    return out


def violations(root: Path, readings: dict[str, str] | None = None) -> list[str]:
    return [
        *_pin_violations(root),
        *_trigger_violations(root),
        *_agent_violations(root),
        *soak_violations(root),
        *(digest_violations(readings) if readings is not None else []),
    ]


def main(argv: list[str]) -> int:
    args = list(argv)
    readings: dict[str, str] | None = None
    if "--readings" in args:
        at = args.index("--readings")
        readings = json.loads(Path(args[at + 1]).read_text("utf-8"))
        del args[at : at + 2]
    root = Path(args[0]) if args else Path(__file__).resolve().parents[3]
    found = violations(root, readings)
    for line in found:
        sys.stderr.write(f"{line}\n")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
