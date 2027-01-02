# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Write the evidence of the version bump that follows a release (OMN-28607).

The repository evidence gate refuses a change that carries every contract item
from its merge base, or that changes no test file. The release job's bump did
both, so this writes a test of the release it disarms and the item of
``contracts/OMN-13912.yaml`` that runs it. Both are rewritten in place: they
differ at every release and neither grows.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.models.model_post_release_dev_bump_request import (
    ModelPostReleaseDevBumpRequest,
)
from omnibase_infra.models.model_post_release_dev_bump_result import (
    ModelPostReleaseDevBumpResult,
)

_CONTRACT = Path("contracts/OMN-13912.yaml")
_TEST = Path("tests/ci/test_dev_ahead_of_published_omn13912.py")
_ITEM_ID = "dod-omn13912-bump-release-identity"

_ITEM = """\
  - id: "@ITEM_ID@"
    description: "AC2: dev is strictly ahead of the published v@RELEASED@."
    source: "manual"
    binds_ac: ["AC2"]
    checks:
      - check_type: "test_passes"
        check_value: "uv run pytest @TEST_PATH@ -q -p no:randomly"
        cwd: "${OMNI_HOME}/omnibase_infra"
"""

_TEST_SOURCE = '''\
# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Dev is ahead of the published v@RELEASED@ (OMN-13912).

Written by the post-release dev bump; each release rewrites it.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from omnibase_infra.nodes.node_release_identity_compute import (
    HandlerReleaseIdentity,
    ModelReleaseIdentityRequest,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
RELEASED_TAG = "v@RELEASED@"


def _toml(name: str) -> dict[str, object]:
    with (REPO_ROOT / name).open("rb") as stream:
        return tomllib.load(stream)


def test_release_identity_accepts_source_changes() -> None:
    decision = HandlerReleaseIdentity().handle(
        ModelReleaseIdentityRequest(
            pyproject_version_raw=_toml("pyproject.toml")["project"]["version"],
            pyproject_path=str(REPO_ROOT / "pyproject.toml"),
            published_tags=(RELEASED_TAG,),
            changed_files=("src/omnibase_infra/__init__.py",),
        )
    )
    assert decision.reason_code == "version_ahead", decision.message


def test_editable_lock_carries_the_project_version() -> None:
    editable = next(
        package
        for package in _toml("uv.lock")["package"]
        if package["name"] == "omnibase-infra"
        and package["source"] == {"editable": "."}
    )
    assert editable["version"] == _toml("pyproject.toml")["project"]["version"]
'''


def _upsert_item(contract_text: str, item: str) -> str:
    """Return the contract with ``item`` as the one bump item, else unchanged.

    Line-based so that every other line, comments included, stays byte-identical.
    """
    lines = contract_text.splitlines(keepends=True)
    start = next(
        (i for i, line in enumerate(lines) if line.rstrip() == "dod_evidence:"), None
    )
    if start is None:
        raise ValueError(f"{_CONTRACT} has no dod_evidence list")
    end = next(
        (i for i in range(start + 1, len(lines)) if re.match(r"[^\s#-]", lines[i])),
        len(lines),
    )
    kept: list[str] = []
    skipping = False
    for line in lines[start + 1 : end]:
        if line.startswith("  - "):
            skipping = line.rstrip() == f'  - id: "{_ITEM_ID}"'
        if not skipping:
            kept.append(line)
    if kept and not kept[-1].endswith("\n"):
        kept[-1] += "\n"
    return "".join([*lines[: start + 1], *kept, item, *lines[end:]])


def _render(template: str, released: str) -> str:
    for marker, value in (
        ("@RELEASED@", released),
        ("@ITEM_ID@", _ITEM_ID),
        ("@TEST_PATH@", _TEST.as_posix()),
    ):
        template = template.replace(marker, value)
    return template


def _release(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def _write_evidence(root: Path, released: str) -> None:
    with (root / "pyproject.toml").open("rb") as stream:
        version = str(tomllib.load(stream).get("project", {}).get("version", ""))
    # Written before the bump, the evidence would fail at the head.
    if _release(version) <= _release(released):
        raise ValueError(f"version {version} is not ahead of published {released}")
    contract = root / _CONTRACT
    updated = _upsert_item(
        contract.read_text(encoding="utf-8"), _render(_ITEM, released)
    )
    (root / _TEST).parent.mkdir(parents=True, exist_ok=True)
    (root / _TEST).write_text(_render(_TEST_SOURCE, released), encoding="utf-8")
    contract.write_text(updated, encoding="utf-8")


class HandlerPostReleaseDevBump:
    """Write the bump's test and contract item into the release job's checkout."""

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.EFFECT

    async def handle(
        self, request: ModelPostReleaseDevBumpRequest
    ) -> ModelPostReleaseDevBumpResult:
        try:
            _write_evidence(
                Path(request.repo_root), request.released_version.removeprefix("v")
            )
        except (OSError, ValueError) as error:
            return ModelPostReleaseDevBumpResult(
                success=False, error_message=str(error)
            )
        return ModelPostReleaseDevBumpResult(
            success=True, written_paths=(_CONTRACT.as_posix(), _TEST.as_posix())
        )
