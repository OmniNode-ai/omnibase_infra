#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Refuse a change that lets a merge rebuild a stable lab runtime.

Ticket: OMN-27237. Enforces the operator ruling of 2026-12-10T18:24:08Z: stable
lab runtimes run only promoted releases, and the one integration runtime takes
every merge and PR proof. Three facts must hold on every change:

1. the lab stable pin record loads through ``ModelLabStablePin`` (digest-only);
2. the merge trigger maps no base branch to the ``dev`` lane;
3. the deploy agent unit and code carry no stability-follow-dev setting.
"""

from __future__ import annotations

import ast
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


def violations(root: Path) -> list[str]:
    return [
        *_pin_violations(root),
        *_trigger_violations(root),
        *_agent_violations(root),
    ]


def main(argv: list[str]) -> int:
    root = Path(argv[0]) if argv else Path(__file__).resolve().parents[3]
    found = violations(root)
    for line in found:
        sys.stderr.write(f"{line}\n")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
