# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The dev boot report names a product clone that is not a pinned, readable git clone (OMN-26725).

The OMN-26724 layout change left the runtime's /app/<repo> mounts empty for a day and
nothing in the boot report said so. Control: a real clone with a pin reads green.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest

from omnibase_infra.handlers import handler_dev_boot_guard as guard_mod

pytestmark = pytest.mark.unit

PIN_FILE = "/etc/onex/product-clone-pin/pins.json"
DECLARED_ROOTS = frozenset(
    f"/app/{n}"
    for n in (
        "omnibase_core",
        "omnibase_infra",
        "omnibase_spi",
        "omniclaude",
        "omnidash",
        "omniintelligence",
        "omnimarket",
        "omnimemory",
    )
)


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=True,
        capture_output=True,
        text=True,
        env={
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.invalid",
            "PATH": "/usr/bin:/bin:/usr/local/bin",
        },
    ).stdout.strip()


def _clone(path: Path) -> str:
    path.mkdir()
    _git(path, "init", "-q")
    _git(path, "commit", "-q", "--allow-empty", "-m", "root")
    return _git(path, "rev-parse", "HEAD")


def _container(names: list[str]) -> Any:
    return {
        "Id": "runtime-id",
        "Image": "img",
        "Config": {"Labels": {}},
        "Mounts": [
            {"Type": "bind", "Destination": f"/app/{n}", "RW": False} for n in names
        ]
        + [{"Type": "bind", "Destination": "/etc/onex/x", "RW": False}],
    }


def _execution(root: Path, pins: dict[str, str] | None) -> ModuleType:
    """``docker exec`` answered by real git over ``root``, which stands for /app."""

    def run(argv: list[str], timeout: int, **_kw: object) -> Any:
        assert argv[:3] == ["docker", "exec", "runtime-id"], argv
        inner = argv[3:]
        if inner[0] == "cat":
            assert inner[1] == PIN_FILE
            if pins is None:
                return subprocess.CompletedProcess(argv, 1, "", "no such file")
            body = {
                "version": 1,
                "pins": [
                    {"repo_root": f"/app/{n}", "pinned_sha": s} for n, s in pins.items()
                ],
            }
            return subprocess.CompletedProcess(argv, 0, json.dumps(body), "")
        assert inner[:2] == ["git", "-C"]
        target = root / inner[2].removeprefix("/app/")
        found = subprocess.run(
            ["git", "-C", str(target), *inner[3:]],
            check=False,
            capture_output=True,
            text=True,
            env={"GIT_CEILING_DIRECTORIES": str(root), "PATH": "/usr/bin:/bin"},
        )
        out = found.stdout.replace(str(root), "/app")
        return subprocess.CompletedProcess(argv, found.returncode, out, found.stderr)

    module = ModuleType("fake_exec")
    module.__dict__.update(
        _run=run,
        load_dev_boot_guard=lambda _effect: SimpleNamespace(
            product_clone_roots=lambda _execution: DECLARED_ROOTS
        ),
    )
    return module


def test_a_pinned_readable_clone_reads_green(tmp_path: Path) -> None:
    sha = _clone(tmp_path / "omnimarket")
    failures = guard_mod.product_clone_failures(
        _container(["omnimarket"]),
        execution=_execution(tmp_path, {"omnimarket": sha}),
    )
    assert failures == []


def test_an_empty_directory_and_a_worktree_of_an_unmounted_gitdir_are_named(
    tmp_path: Path,
) -> None:
    good = _clone(tmp_path / "omnimarket")
    (tmp_path / "omnidash").mkdir()  # the empty mount
    wt = tmp_path / "omniclaude"
    wt.mkdir()
    (wt / ".git").write_text(
        "gitdir: /host/omniclaude/.git/worktrees/gone\n", encoding="utf-8"
    )
    failures = guard_mod.product_clone_failures(
        _container(["omnimarket", "omnidash", "omniclaude"]),
        execution=_execution(
            tmp_path, {"omnimarket": good, "omnidash": "a" * 40, "omniclaude": "b" * 40}
        ),
    )
    assert len(failures) == 2
    assert any("/app/omnidash" in f for f in failures)
    assert any("/app/omniclaude" in f for f in failures)
    assert not any("omnimarket" in f for f in failures)


def test_a_readable_clone_with_no_pin_is_named(tmp_path: Path) -> None:
    sha = _clone(tmp_path / "omnimarket")
    _clone(tmp_path / "omnibase_core")
    failures = guard_mod.product_clone_failures(
        _container(["omnimarket", "omnibase_core"]),
        execution=_execution(tmp_path, {"omnimarket": sha}),
    )
    assert len(failures) == 1
    assert "/app/omnibase_core" in failures[0]
    assert "pin" in failures[0]


def test_a_missing_pin_file_names_every_clone(tmp_path: Path) -> None:
    _clone(tmp_path / "omnimarket")
    failures = guard_mod.product_clone_failures(
        _container(["omnimarket"]),
        execution=_execution(tmp_path, None),
    )
    assert len(failures) == 1
    assert "/app/omnimarket" in failures[0]


def test_a_read_only_mount_that_is_not_a_declared_product_clone_is_not_judged(
    tmp_path: Path,
) -> None:
    """OMN-26122: /app/contracts, /app/skills and the log volumes are read-only mounts
    under /app but hold no clone; the node contract's ``product_clone_pin`` block names
    the clones, so only those are judged. Live job 95dfd4be failed on six such mounts."""
    sha = _clone(tmp_path / "omnimarket")
    for name in ("contracts", "skills", "effects-logs", "worker-logs"):
        (tmp_path / name).mkdir()
    failures = guard_mod.product_clone_failures(
        _container(
            ["omnimarket", "contracts", "skills", "effects-logs", "worker-logs"]
        ),
        execution=_execution(tmp_path, {"omnimarket": sha}),
    )
    assert failures == []


def test_the_declared_roots_are_the_node_contracts_pin_repositories() -> None:
    """The roots the guard judges come from the node contract, read by the overlay module."""
    from omnibase_infra.nodes.node_setup_local_provision_effect import (
        runtime_overlay_revision as overlay,
    )

    execution = ModuleType("fake_exec")
    execution.__dict__.update(
        __file__=str(
            Path(overlay.__file__).parents[4]
            / "scripts/deploy-agent/deploy_agent/executor.py"
        )
    )
    assert overlay.product_clone_roots(execution) == DECLARED_ROOTS


# The dev runtime's /app mounts as the 2026-12-02 job 95dfd4be recorded them: seven
# repository clones, /app/omnidash an empty directory, five read-only mounts that
# hold no clone.
RECORDED_DEV_MOUNTS = (
    "omnibase_core",
    "omnibase_infra",
    "omnibase_spi",
    "omniclaude",
    "omnidash",
    "omniintelligence",
    "omnimarket",
    "omnimemory",
    "contracts",
    "skills",
    "effects-logs",
    "worker-logs",
    "tenant-projection-logs",
)


def test_the_guard_verdict_on_the_recorded_dev_mounts_equals_the_pin_writers(
    tmp_path: Path,
) -> None:
    """OMN-26122: the clones the guard names are exactly the declared clones the pin
    writer left without a pin; the five non-clone mounts are in neither."""
    from omnibase_infra.nodes.node_setup_local_provision_effect import (
        runtime_overlay_revision as overlay,
    )

    executor = str(
        Path(overlay.__file__).parents[4]
        / "scripts/deploy-agent/deploy_agent/executor.py"
    )
    for name in RECORDED_DEV_MOUNTS:
        if name.startswith("omni") and name != "omnidash":
            _clone(tmp_path / name)
        else:
            (tmp_path / name).mkdir()
    registry = ModuleType("registry_exec")
    registry.__dict__.update(__file__=executor)
    written = overlay.render_product_clone_pins(
        tmp_path, overlay.product_clone_pin_declaration(registry)
    )
    pins = {
        str(p["repo_root"]).removeprefix("/app/"): str(p["pinned_sha"])
        for p in cast("list[dict[str, str]]", written["pins"])
    }
    unpinned = set(overlay.product_clone_roots(registry)) - {f"/app/{n}" for n in pins}
    assert unpinned == {"/app/omnidash"}

    execution = _execution(tmp_path, pins)
    execution.__dict__.update(__file__=executor, load_dev_boot_guard=lambda _e: overlay)
    failures = guard_mod.product_clone_failures(
        _container(list(RECORDED_DEV_MOUNTS)), execution=execution
    )

    assert {f.split(" ", 1)[0] for f in failures} == unpinned
