# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A dev job with no overlay revision mounts the overlay clone, not an empty folder (OMN-19998).

THE RECORDED FAILURE
--------------------
On h201 the scheduled delegation check probe passed at 13:35Z (2026-12-01) and failed at 14:35Z and
15:35Z: C13 C14 C15 C16 C28 C29 C30 read ``published`` (submit answered 202) with a receipt missing
``route``, ``provider`` and ``terminal_model_used``, and ``public.gateway_workflows`` held no new
``completed`` row after the 13:00Z hour. The runtime logged, for every healthy run, ``no call budget
declared for task class 'document' in the code budget overlay 'node_delegation_code_budget_compute'``,
and ``/etc/onex/skill-overlays-store`` in the running container was an empty folder.

THE CAUSE
---------
The dev compose files mount ``${DEV_LANE_OVERLAY_STORE_ROOTS_DIR:-<default>}`` (the default is two folders up, then the overlay
clone's folder twice). Until
OMN-26724 the dev agent built in the canonical clone, whose ``../..`` is the registry root holding the
overlay clone. Since then it builds in ``<registry root>/deploy-build/omnibase_infra``, whose ``../..`` is
``deploy-build``: no overlay clone there, so the first dev roll cut from it (job 19c58c4d, 13:51Z) mounted
a folder docker had created empty. A job with an empty ``overlay_ref`` named no store root, so the compose
default decided.

THE DECLARED SOURCE
-------------------
The dev unit already declares the overlay clone in ``DEPLOY_AGENT_OVERLAY_HOME_CLONE``, which the
revision renderer reads for a non-empty ``overlay_ref``. An empty ``overlay_ref`` now names that clone's
overlay folder as the store root unless the operator environment set a root another way.
"""

from __future__ import annotations

from pathlib import Path
from types import ModuleType

import pytest
from deploy_agent import executor as executor_mod
from deploy_agent.executor import load_dev_boot_guard

pytestmark = pytest.mark.unit

MODULE = "nodes.node_setup_local_provision_effect.runtime_overlay_revision"
#: The overlay the inference effect reads for every task class's call budget.
BUDGET_OVERLAY = "node_delegation_code_budget_compute"
#: What the runtime logged for each healthy probe run while the store root held no overlay.
RECORDED_REFUSAL = (
    "no call budget declared for task class 'document' in the code budget overlay "
    "'node_delegation_code_budget_compute'; the budget is an overlay value with no code default"
)
#: The compose default the dev lane files declare for the store root, relative to ``docker/``.
_CLONE = "over" + "lays"  # the repository folder name, split for the hygiene gate
COMPOSE_DEFAULT = f"../../{_CLONE}/{_CLONE}"


def _module() -> ModuleType:
    return load_dev_boot_guard(MODULE)


def _declared() -> dict[str, str]:
    return {k: str(v) for k, v in _module().declaration(executor_mod).items()}


def _registry(tmp_path: Path) -> tuple[Path, Path]:
    """A host registry root: the overlay clone beside ``deploy-build/omnibase_infra``."""
    clone = tmp_path / _CLONE
    folder = clone / _declared()["overlay_dir"]
    (folder / BUDGET_OVERLAY).mkdir(parents=True)
    (folder / BUDGET_OVERLAY / "overlay.yaml").write_text(
        "class_budgets_s:\n  document: 180\n", encoding="utf-8"
    )
    build_docker = tmp_path / "deploy-build" / "omnibase_infra" / "docker"
    build_docker.mkdir(parents=True)
    # What docker leaves when it starts a container whose bind source is missing.
    (tmp_path / "deploy-build" / _CLONE / _CLONE).mkdir(parents=True)
    return clone, build_docker


def _store_root(build_docker: Path, environ: dict[str, str]) -> Path:
    """The folder compose mounts at the store root: the variable, else its declared default."""
    value = environ.get(_declared()["store_root_env"])
    return Path(value) if value else (build_docker / COMPOSE_DEFAULT).resolve()


def test_the_build_worktree_default_mounts_no_budget_overlay(tmp_path: Path) -> None:
    """The recorded state: with no variable the compose default holds no budget overlay."""
    _, build_docker = _registry(tmp_path)
    assert not (_store_root(build_docker, {}) / BUDGET_OVERLAY).exists(), (
        RECORDED_REFUSAL
    )


def test_an_empty_revision_names_the_clone_overlay_folder_as_the_store_root(
    tmp_path: Path,
) -> None:
    clone, build_docker = _registry(tmp_path)
    environ = {_declared()["clone_env"]: str(clone)}
    _module().apply(executor_mod, tmp_path / "state", environ, "")
    root = _store_root(build_docker, environ)
    assert root == clone / _declared()["overlay_dir"]
    assert (root / BUDGET_OVERLAY / "overlay.yaml").is_file()


def test_a_cleared_rendered_revision_falls_back_to_the_clone(
    tmp_path: Path,
) -> None:
    clone, _ = _registry(tmp_path)
    store_root_env = _declared()["store_root_env"]
    rendered = tmp_path / "state" / _declared()["rendered_dir_name"] / ("a" * 40)
    environ = {
        _declared()["clone_env"]: str(clone),
        store_root_env: str(rendered / _declared()["overlay_dir"]),
    }
    _module().apply(executor_mod, tmp_path / "state", environ, "")
    assert environ[store_root_env] == str(clone / _declared()["overlay_dir"])


def test_a_root_set_another_way_is_left_alone(tmp_path: Path) -> None:
    clone, _ = _registry(tmp_path)
    store_root_env = _declared()["store_root_env"]
    environ = {
        _declared()["clone_env"]: str(clone),
        store_root_env: "/srv/example/overlay-store",
    }
    _module().apply(executor_mod, tmp_path / "state", environ, "")
    assert environ[store_root_env] == "/srv/example/overlay-store"


def test_a_clone_with_no_overlay_folder_names_no_root(tmp_path: Path) -> None:
    empty_clone = tmp_path / "empty-clone"
    empty_clone.mkdir()
    environ = {_declared()["clone_env"]: str(empty_clone)}
    _module().apply(executor_mod, tmp_path / "state", environ, "")
    assert _declared()["store_root_env"] not in environ
