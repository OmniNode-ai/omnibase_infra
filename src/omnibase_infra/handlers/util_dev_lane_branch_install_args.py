# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Command-line arguments of the dev-lane branch install, and the store a register may name.

A register writes only to the store the deploy agent reads: its ``DEPLOY_AGENT_STATE_DIR``,
read from the agent's environment or its installed unit (OMN-19998). A lane that named
``jobs-dev/branch-installs`` put a record where the agent never looked, twice on 2026-11-29.
"""

from __future__ import annotations

import argparse
import os
import re
from collections.abc import Mapping
from pathlib import Path

from omnibase_infra.handlers.store_dev_lane_install import (
    STORE_DIRNAME,
    DevLaneBranchInstallRefusedError,
)

#: The deploy agent's own declaration of the directory it reads its store from (OMN-19998).
ENV_AGENT_STATE_DIR = "DEPLOY_AGENT_STATE_DIR"
_UNIT_STATE_DIR = re.compile(
    rf"^Environment=\"?{ENV_AGENT_STATE_DIR}=(\S+?)\"?\s*$", re.MULTILINE
)


def _declared_agent_state_dir(env: Mapping[str, str], unit_file: Path | None) -> Path:
    """The state directory the deploy agent declares: its environment, else its unit.

    The unit file is the one the caller names with ``--agent-unit-file``.
    No default (rule 8): when neither names a directory the register is refused.
    """
    named = env.get(ENV_AGENT_STATE_DIR, "").strip()
    if not named and unit_file is not None:
        try:
            found = _UNIT_STATE_DIR.search(unit_file.read_text(encoding="utf-8"))
        except OSError:
            found = None
        named = found.group(1) if found else ""
    if not named:
        raise DevLaneBranchInstallRefusedError(
            f"the deploy agent's declared state dir is unknown: {ENV_AGENT_STATE_DIR} "
            "is unset and "
            + (
                "no --agent-unit-file names its installed unit"
                if unit_file is None
                else f"{unit_file} does not declare it"
            )
        )
    return Path(named)


def _resolve_register_state_dir(given: Path | None, declared: Path) -> Path:
    """The state dir a register writes to: the agent's own, or a refusal naming it."""
    if given is None:
        return declared
    if given.resolve() != declared.resolve():
        raise DevLaneBranchInstallRefusedError(
            f"state dir {given} is not the one the deploy agent reads: it reads "
            f"{declared / STORE_DIRNAME}; register with --state-dir {declared}"
        )
    return declared


def register_state_dir(args: argparse.Namespace, env: Mapping[str, str] | None) -> Path:
    """The state dir a command works in; a register is held to the agent's own."""
    if args.command != "register":
        return Path(args.state_dir)
    return _resolve_register_state_dir(
        args.state_dir,
        _declared_agent_state_dir(
            os.environ if env is None else env, args.agent_unit_file
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m omnibase_infra.handlers.handler_dev_lane_branch_install",
        description="Declare, check, apply and release dev-lane branch installs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in (
        "register",
        "register-service",
        "release",
        "list",
        "check",
        "apply",
        "release-due",
    ):
        p = sub.add_parser(name)
        # A register may omit it: the agent's declared state dir is then used.
        p.add_argument("--state-dir", required=name != "register", type=Path)
        if name in ("check", "apply", "release-due"):
            p.add_argument("--compose-project", required=True)
            p.add_argument(
                "-f",
                "--compose-file",
                action="append",
                default=[],
                help="a compose file of the lane, in the order the lane passes them",
            )
        if name in ("apply", "release-due"):
            p.add_argument(
                "--clone", action="append", default=[], help="REPO=PATH of a clone"
            )
            p.add_argument(
                "--running-ref",
                action="append",
                default=[],
                help="REPO=SHA the running image was built from",
            )
    reg = sub.choices["register"]
    reg.add_argument("--lane", required=True)
    reg.add_argument(
        "--agent-unit-file",
        type=Path,
        help=(
            "the deploy agent's installed unit; read for its state dir when "
            f"{ENV_AGENT_STATE_DIR} is unset"
        ),
    )
    reg.add_argument("--id", dest="install_id")
    reg.add_argument("--repo", required=True)
    reg.add_argument("--pr", type=int)
    reg.add_argument("--branch", required=True)
    reg.add_argument("--head", required=True)
    reg.add_argument("--ticket", required=True)
    reg.add_argument("--registered-by", required=True)
    reg.add_argument("--service", required=True, action="append", dest="services")
    reg.add_argument("--file", required=True, action="append", dest="files")
    reg.add_argument(
        "--entry-point",
        action="append",
        default=[],
        dest="entry_points",
        help="DIST:GROUP:NAME=MODULE[:ATTR] to write into the installed dist-info",
    )
    reg.add_argument("--expect-sha256", action="append", default=[], dest="expect")
    reg.add_argument("--expires-in-hours", required=True, type=float)
    reg.add_argument("--no-restart", action="store_true")
    reg.add_argument("--replace", action="store_true")
    reg.add_argument("--compose-project", help="apply at once to this project")
    svc = sub.choices["register-service"]
    svc.add_argument("--lane", required=True)
    svc.add_argument("--id", dest="install_id")
    svc.add_argument("--repo", required=True)
    svc.add_argument("--pr", type=int)
    svc.add_argument("--branch", required=True)
    svc.add_argument("--head", required=True)
    svc.add_argument("--ticket", required=True)
    svc.add_argument("--registered-by", required=True)
    svc.add_argument("--service", required=True)
    svc.add_argument(
        "--compose-path",
        required=True,
        help="the compose file's path in the repository",
    )
    svc.add_argument(
        "--compose-source", required=True, type=Path, help="local copy of that file"
    )
    svc.add_argument("--expect-sha256")
    svc.add_argument("--expires-in-hours", required=True, type=float)
    svc.add_argument("--replace", action="store_true")
    rel = sub.choices["release"]
    rel.add_argument("--id", required=True, dest="install_id")
    rel.add_argument("--reason", required=True)
    return parser


__all__ = [
    "ENV_AGENT_STATE_DIR",
    "build_parser",
    "register_state_dir",
]
