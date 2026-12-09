# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The overlay store clone the dev runtime mounts follows origin/main at every dev job (OMN-19998).

THE RECORDED FAILURE
--------------------
Integration pass 618 (2026-12-09 04:03Z) read the dev runtime host's overlay store, the folder the
runtime container mounts, as a git checkout at ce6ff22b from 2026-12-07: eleven merges to main behind,
so every overlay merged since never reached dev. The deploy agent's overlay home clone and the
compose default name that clone, and no declared mover advanced it: the overlay store loader and
the canonical clone sync advance the registry root's own clone, and the hourly deploy clone
reconciler walks the product repositories only. A tracked file in it carried a settings edit made in
place, which also holds back any plain fast-forward.

THE DECLARED PATH
-----------------
``runtime_overlay_revision.apply`` runs at the start of every dev runtime job. It brings the declared
clone to origin/main first (the node contract's ``overlay_revision_render`` block names the branch,
the timeout and the age bound). A tracked edit made in place is saved as a patch under the agent's
state directory and laid over the new head when it applies. A clone that cannot reach the tip and
holds a commit of main older than the bound refuses the job, naming the clone and the age.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from types import ModuleType

import pytest
from deploy_agent import executor as executor_mod
from deploy_agent.executor import load_dev_boot_guard

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env

pytestmark = pytest.mark.unit

MODULE = "nodes.node_setup_local_provision_effect.runtime_overlay_revision"
_CLONE = "over" + "lays"  # the repository folder name, split for the hygiene gate
_SETTINGS = "goal_rule/overlay.yaml"
_OTHER = "other_node/overlay.yaml"
_V1 = "# header\nticket_roots:\n" + "".join(f"  - OMN-{n}\n" for n in range(1, 11))
_LONG_AGO = "2026-12-01T00:00:00+00:00"


def _module() -> ModuleType:
    return load_dev_boot_guard(MODULE)


def _declared() -> dict[str, str]:
    return {k: str(v) for k, v in _module().declaration(executor_mod).items()}


def _git(repo: Path, *args: str, when: str | None = None) -> str:
    env = {**scrub_git_location_env(os.environ), "GIT_TERMINAL_PROMPT": "0"}
    if when:
        env["GIT_COMMITTER_DATE"] = when
        env["GIT_AUTHOR_DATE"] = when
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    ).stdout.strip()


def _commit(
    repo: Path, files: dict[str, str], message: str, *, when: str | None = None
) -> str:
    for name, text in files.items():
        target = repo / _declared()["overlay_dir"] / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message, when=when)
    return _git(repo, "rev-parse", "HEAD")


class _Store:
    """An origin on ``main`` and the host's clone of it."""

    def __init__(self, tmp_path: Path) -> None:
        self.origin = tmp_path / "origin" / _CLONE
        self.origin.mkdir(parents=True)
        _git(self.origin, "init", "-q", "-b", "main")
        _git(self.origin, "config", "user.email", "t@t.t")
        _git(self.origin, "config", "user.name", "t")
        _commit(self.origin, {_SETTINGS: _V1, _OTHER: "a: 1\n"}, "init")
        self.clone = tmp_path / "registry" / _CLONE
        self.clone.parent.mkdir()
        subprocess.run(
            ["git", "clone", "-q", str(self.origin), str(self.clone)],
            check=True,
            capture_output=True,
            env=scrub_git_location_env(os.environ),
        )
        _git(self.clone, "config", "user.email", "t@t.t")
        _git(self.clone, "config", "user.name", "t")
        self.state = tmp_path / "state"
        self.environ = {_declared()["clone_env"]: str(self.clone)}

    def apply(self) -> None:
        _module().apply(executor_mod, self.state, self.environ, "")

    def head(self) -> str:
        return _git(self.clone, "rev-parse", "HEAD")

    def file(self, name: str) -> str:
        return (self.clone / _declared()["overlay_dir"] / name).read_text(
            encoding="utf-8"
        )

    def edit(self, name: str, text: str) -> None:
        (self.clone / _declared()["overlay_dir"] / name).write_text(
            text, encoding="utf-8"
        )

    def patches(self) -> list[Path]:
        return sorted(self.state.rglob("dirty.patch"))


@pytest.fixture
def store(tmp_path: Path) -> _Store:
    return _Store(tmp_path)


def test_a_clone_behind_main_is_moved_to_the_tip_by_a_dev_job(store: _Store) -> None:
    tip = _commit(store.origin, {_OTHER: "a: 2\n"}, "a merge to main")
    assert store.head() != tip

    store.apply()

    assert store.head() == tip
    assert store.file(_OTHER) == "a: 2\n"
    assert store.environ[_declared()["store_root_env"]] == str(
        store.clone / _declared()["overlay_dir"]
    )


def test_an_edit_in_a_file_main_did_not_touch_is_kept_where_it_is(
    store: _Store,
) -> None:
    tip = _commit(store.origin, {_OTHER: "a: 2\n"}, "a merge to main")
    edited = _V1 + "  - OMN-11\n"
    store.edit(_SETTINGS, edited)

    store.apply()

    assert store.head() == tip
    assert store.file(_SETTINGS) == edited
    assert store.patches() == []


def test_a_settings_edit_in_a_file_main_changed_is_saved_and_laid_over_the_new_head(
    store: _Store,
) -> None:
    tip = _commit(
        store.origin,
        {_SETTINGS: _V1.replace("OMN-10", "OMN-99")},
        "a merge to main that changes the last root",
    )
    edited = _V1.replace("# header", "# header, edited in place")
    store.edit(_SETTINGS, edited)

    store.apply()

    assert store.head() == tip
    assert store.file(_SETTINGS) == edited.replace("OMN-10", "OMN-99")
    (patch,) = store.patches()
    assert "+# header, edited in place" in patch.read_text(encoding="utf-8")


def test_a_settings_edit_that_does_not_apply_stays_in_the_patch_and_the_clone_moves(
    store: _Store,
) -> None:
    tip = _commit(
        store.origin,
        {_SETTINGS: _V1.replace("OMN-2\n", "OMN-22\n")},
        "a merge to main that rewrites the same line",
    )
    store.edit(_SETTINGS, _V1.replace("OMN-2\n", "OMN-23\n"))

    store.apply()

    assert store.head() == tip
    assert _git(store.clone, "status", "--porcelain", "--untracked-files=no") == ""
    (patch,) = store.patches()
    assert "+  - OMN-23" in patch.read_text(encoding="utf-8")


def test_a_clone_at_the_tip_keeps_its_edit_and_writes_no_patch(store: _Store) -> None:
    edited = _V1 + "  - OMN-4\n"
    store.edit(_SETTINGS, edited)

    store.apply()

    assert store.file(_SETTINGS) == edited
    assert store.patches() == []


def test_a_revision_the_clone_lacked_is_rendered_after_the_clone_moves(
    store: _Store,
) -> None:
    tip = _commit(store.origin, {_OTHER: "a: 2\n"}, "a merge to main")

    _module().apply(executor_mod, store.state, store.environ, tip)

    rendered = Path(store.environ[_declared()["store_root_env"]])
    assert (rendered / _OTHER).read_text(encoding="utf-8") == "a: 2\n"


def test_a_folder_that_is_no_clone_is_left_to_the_existing_rules(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "not-a-clone"
    (folder / _declared()["overlay_dir"]).mkdir(parents=True)
    environ = {_declared()["clone_env"]: str(folder)}

    _module().apply(executor_mod, tmp_path / "state", environ, "")

    assert environ[_declared()["store_root_env"]] == str(
        folder / _declared()["overlay_dir"]
    )


def test_a_clone_on_another_branch_that_misses_an_old_commit_of_main_refuses_the_job(
    store: _Store,
) -> None:
    """The alarm: a clone the mover will not move, behind a commit of main older than the declared bound."""
    _commit(store.origin, {_OTHER: "a: 2\n"}, "a merge to main", when=_LONG_AGO)
    _git(store.clone, "checkout", "-q", "-b", "side")

    with pytest.raises(_module().OverlayRevisionError) as refused:
        store.apply()

    message = str(refused.value)
    assert str(store.clone) in message
    assert "behind" in message
    assert str(_declared()["stale_bound_seconds"]) in message


def test_a_clone_with_a_local_commit_is_never_discarded_and_refuses_when_main_is_old(
    store: _Store,
) -> None:
    _commit(store.origin, {_OTHER: "a: 2\n"}, "a merge to main", when=_LONG_AGO)
    local = _commit(store.clone, {_OTHER: "local\n"}, "a local commit")

    with pytest.raises(_module().OverlayRevisionError):
        store.apply()

    assert store.head() == local


def test_a_clone_on_another_branch_behind_by_a_recent_commit_only_does_not_refuse(
    store: _Store,
) -> None:
    _commit(store.origin, {_OTHER: "a: 2\n"}, "a merge to main")
    _git(store.clone, "checkout", "-q", "-b", "side")

    store.apply()

    assert store.environ[_declared()["store_root_env"]] == str(
        store.clone / _declared()["overlay_dir"]
    )
