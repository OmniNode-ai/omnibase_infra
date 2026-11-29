# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""CLI boundary of node_sibling_clone_pin_effect (OMN-23947).

    python runtime_sibling_clone_pin.py --package omnibase-core --repo-root <clone>

Prints the node's result as one JSON object and exits 0, or prints the refusal to
stderr and exits 2. It runs from its file path as well as with ``-m``: the
workspace-build interpreter holds pydantic and nothing else, so when the
``omnibase_infra`` package cannot import, only the packages on the way to the
handler and its models are mounted.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import types
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from omnibase_infra.models.sibling_pin import ModelSiblingClonePinResult


def _mount_bare_packages() -> None:
    """Mount the packages on the way to the handler, without their inits.

    A bare interpreter cannot import the omnibase_infra package inits (they import
    omnibase_core).
    """
    base = Path(__file__).resolve().parents[2]
    for parts in (("enums",), ("handlers",), ("models",), ()):
        name = ".".join(("omnibase_infra", *parts))
        mod = types.ModuleType(name)
        mod.__path__ = [str(base.joinpath(*parts))]
        sys.modules[name] = mod


def _write_slot_comparison(path: Path, result: ModelSiblingClonePinResult) -> None:
    """Record the staged commit's own pin where the image build reads it.

    A pre-PR slot snapshot is a ``git archive`` tree with no ``.git`` and no lock
    to compare against, so the committed placeholder stays in it and the image
    build hands setuptools-scm no version for a git-versioned core: the core
    install fails and the slot build ends rc=10 (OMN-25856). There is nothing to
    drift from, so the entry matches.
    """
    entry = {
        "package": result.package,
        "expected_version": result.version,
        "actual_version": result.version,
        "expected_git_rev": None,
        "actual_git_sha": result.git_sha,
        "matches": True,
        "drift_direction": "none",
        "clone_ahead": False,
        "forward_drift_allowed": False,
        "note": "pre-PR slot snapshot: the staged commit's own pin, no lock compared",
        "mismatch_reason": "",
        "version_derived": result.version_derived,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "lock_source": "pre-pr-slot-snapshot",
                "workspace_mode": True,
                "allow_drift": False,
                "drift_count": 0,
                "comparisons": [entry],
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True)
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--revision", default=None)
    parser.add_argument(
        "--write-slot-comparison",
        type=Path,
        default=None,
        help=(
            "Write the pin as the one-entry sibling-pin comparison a pre-PR slot "
            "snapshot carries (the image build reads the core version from it)."
        ),
    )
    args = parser.parse_args(argv)
    try:
        from omnibase_infra.handlers.handler_sibling_clone_pin import (
            resolve_clone_pin,
        )
        from omnibase_infra.models.sibling_pin import ModelSiblingClonePinRequest
    except ModuleNotFoundError:
        _mount_bare_packages()
        from omnibase_infra.handlers.handler_sibling_clone_pin import (
            resolve_clone_pin,
        )
        from omnibase_infra.models.sibling_pin import ModelSiblingClonePinRequest
    try:
        result = resolve_clone_pin(
            ModelSiblingClonePinRequest(
                package=args.package,
                repo_root=args.repo_root,
                revision=args.revision,
            )
        )
    except (FileNotFoundError, ValueError, subprocess.CalledProcessError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 2
    if args.write_slot_comparison is not None:
        _write_slot_comparison(args.write_slot_comparison, result)
    sys.stdout.write(result.model_dump_json() + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
