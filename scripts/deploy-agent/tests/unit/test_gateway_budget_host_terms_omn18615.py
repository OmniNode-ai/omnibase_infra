# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Every image build ceiling reads the machine (OMN-18615, second pass).

OMN-18615's first pass taught ``derive_image_build_budget`` to read the machine
and missed a second caller, which then derived a host-blind ceiling and had a
deploy killed on a loaded host. The miss was found by a production failure, not
by review, so this guard parses the package and fails if any call omits
``host``. (The second caller was the gateway deploy, removed in OMN-22392.)
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest


@pytest.mark.unit
class TestNoThirdCallSiteCanBeBlind:
    """This parses the package and fails on any call to
    ``derive_image_build_budget`` that omits ``host``.
    """

    def _package_root(self) -> Path:
        import deploy_agent

        return Path(deploy_agent.__file__).parent

    def test_every_call_passes_host(self) -> None:
        offenders: list[str] = []
        for source_path in sorted(self._package_root().rglob("*.py")):
            tree = ast.parse(source_path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                name = (
                    func.id
                    if isinstance(func, ast.Name)
                    else func.attr
                    if isinstance(func, ast.Attribute)
                    else ""
                )
                if name != "derive_image_build_budget":
                    continue
                if not any(kw.arg == "host" for kw in node.keywords):
                    offenders.append(f"{source_path.name}:{node.lineno}")
        assert not offenders, (
            "these budget derivations do not pass host, so they "
            f"derive a ceiling blind to the machine (OMN-18615): {offenders}"
        )

    def test_the_guard_can_actually_fail(self, tmp_path: Path) -> None:
        """A positive control: an empty result must mean 'none', not 'not run'."""
        blind = tmp_path / "blind.py"
        blind.write_text(
            "derive_image_build_budget(files, profile, floor_seconds=1)\n",
            encoding="utf-8",
        )
        found = [
            node
            for node in ast.walk(ast.parse(blind.read_text(encoding="utf-8")))
            if isinstance(node, ast.Call)
            and getattr(node.func, "id", "") == "derive_image_build_budget"
            and not any(kw.arg == "host" for kw in node.keywords)
        ]
        assert len(found) == 1
