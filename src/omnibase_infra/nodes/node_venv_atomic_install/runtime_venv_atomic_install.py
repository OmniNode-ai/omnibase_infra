# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Command line of the atomic in-place venv install (OMN-22712).

The host reconcile and ``install-node-skill-package.sh`` run this under the
interpreter of the venv they repair, before it is known to be healthy, so it
imports nothing from the package: the engine modules are loaded by path. The
typed form of the same operation is ``HandlerVenvAtomicInstall``.

    exchange A B | supported | installed-commit | verify
    stage --python P --stage-dir D [--no-deps] [--label L] -- REQUIREMENT ...
    commit --python P --stage-dir D | rollback --stage-dir D | finalize --stage-dir D
    sweep --stage-dir D [--lock-held PATH] [--lock-timeout SECONDS]
    (finalize and sweep take the venv reconcile lock unless --lock-held names the one the caller holds)
    staging-lock-acquire --path P --pid N | staging-lock-release --path P --pid N
    staging-lock-held --path P
    promote-floor --venv V --uv-lock L --workspace-root H --floor F [--changed]
    branch-install-declare --workspace-root H --branch B --hours N --ticket T
    branch-install-target --workspace-root H [--retire]
    market-pin --workspace-root H
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path
from types import ModuleType

_ENGINE_DIR = Path(__file__).resolve().parents[2] / "handlers" / "venv_atomic_install"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, _ENGINE_DIR / f"{name}.py")
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


def _seconds(value: str) -> float:
    """Read a duration given as seconds, with an optional trailing ``s``."""
    return float(value.removesuffix("s"))


def _branch_install(args: argparse.Namespace) -> int:
    """Declare a branch install, read its pin, or say what the declaration is.

    ``market-pin`` prints the commit the dispatch venv is pinned to and nothing
    else. ``branch-install-target`` prints one ``[reconcile]`` line naming a live
    declaration, or why a present one is not live (nothing when there is none);
    with ``--retire`` a declaration that is not live is removed in the same call.
    """
    if args.workspace_root is None:
        sys.stderr.write("FAILED: --workspace-root is required\n")
        return 1
    module = _load("dispatch_branch_install")
    now = int(time.time())
    if args.command == "market-pin":
        sys.stdout.write(module.pin(args.workspace_root, now, args.git_timeout) + "\n")
        return 0
    if args.command == "branch-install-declare":
        if not (args.branch and args.hours is not None and args.ticket):
            sys.stderr.write("FAILED: --branch, --hours and --ticket are required\n")
            return 1
        try:
            declared = module.declare(
                args.workspace_root,
                args.branch,
                args.hours,
                args.ticket,
                now,
                args.git_timeout,
            )
        except module.BranchInstallError as exc:
            sys.stderr.write(f"FAILED: {exc}\n")
            return 1
        sys.stdout.write(
            f"declared {declared.branch} at {declared.commit} until {declared.until}\n"
        )
        return 0
    declaration, reason = module.read_live(args.workspace_root, now, args.git_timeout)
    if declaration is not None:
        sys.stdout.write(
            f"[reconcile] declared branch install {declaration.branch} "
            f"({declaration.ticket}) at {declaration.commit[:12]} until {declaration.until}\n"
        )
    elif reason != "absent":
        if args.retire:
            module.retire(args.workspace_root)
        sys.stdout.write(
            f"[reconcile] branch install declaration is not live ({reason}); "
            "pinned to the clone head\n"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse one command and run it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=[
            "supported",
            "exchange",
            "stage",
            "commit",
            "rollback",
            "finalize",
            "sweep",
            "verify",
            "installed-commit",
            "staging-lock-acquire",
            "staging-lock-release",
            "staging-lock-held",
            "promote-floor",
            "branch-install-declare",
            "branch-install-target",
            "market-pin",
        ],
    )
    parser.add_argument("--path", type=Path)
    parser.add_argument("--pid", type=int)
    parser.add_argument("--venv", type=Path)
    parser.add_argument("--uv-lock", type=Path)
    parser.add_argument("--workspace-root", type=Path)
    parser.add_argument("--floor", type=Path)
    parser.add_argument("--changed", action="store_true")
    parser.add_argument("--branch")
    parser.add_argument("--hours", type=float)
    parser.add_argument("--ticket")
    parser.add_argument("--retire", action="store_true")
    parser.add_argument("--git-timeout", type=_seconds)
    parser.add_argument("--python")
    parser.add_argument("--stage-dir", type=Path)
    parser.add_argument("--no-deps", action="store_true")
    parser.add_argument("--lock-held")
    parser.add_argument("--lock-timeout", type=_seconds, default=0.0)
    parser.add_argument("--label", default="install")
    parser.add_argument("rest", nargs="*")
    args = parser.parse_intermixed_args(argv)
    if args.command in (
        "staging-lock-acquire",
        "staging-lock-release",
        "staging-lock-held",
        "promote-floor",
    ):
        return int(
            _load("dispatch_venv_promotion").run_promotion_command(
                args.command.replace("-", "_"),
                path=args.path,
                pid=args.pid,
                venv=args.venv,
                uv_lock=args.uv_lock,
                workspace_root=args.workspace_root,
                floor=args.floor,
                changed=args.changed,
            )
        )
    if args.command in (
        "branch-install-declare",
        "branch-install-target",
        "market-pin",
    ):
        return _branch_install(args)
    if args.command in ("verify", "installed-commit"):
        verify = _load("skill_install_verify")
        if args.command == "installed-commit":
            return int(verify.installed_market_commit())
        return int(verify.verify_nodes() or verify.verify_cli())
    engine = _load("atomic_venv_install")
    return int(
        engine.run_command(
            args.command,
            python_bin=args.python,
            stage_dir=args.stage_dir,
            requirements=args.rest,
            no_deps=args.no_deps,
            label=args.label,
            paths=args.rest,
            lock_held=args.lock_held,
            lock_timeout_s=args.lock_timeout,
        )
    )


if __name__ == "__main__":
    sys.exit(main())
