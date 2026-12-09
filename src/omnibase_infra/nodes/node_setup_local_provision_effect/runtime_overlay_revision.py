# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Render one revision of the overlays repository into the dev agent's state dir (OMN-24216).

The dev deploy agent renders one revision of the overlays repository into its own state
directory so compose can mount it. A deploy never runs on a revision that is not
rendered; nothing is written until the revision is verified against the clone.

It also writes the dev runtime's product clone pin file (OMN-25901) when a dev runtime job
starts, from the node contract's ``product_clone_pin`` block, because this is the module
the agent already runs at that point.

Loaded by path by the standalone agent (``executor.load_dev_boot_guard``), so it imports
the standard library, pyyaml and omnibase_core only.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from collections.abc import Mapping, MutableMapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import cast

import yaml

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env

_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
logger = logging.getLogger(__name__)


class OverlayRevisionError(RuntimeError):
    """The overlays revision cannot be rendered as written."""


def _repo_root(execution: ModuleType) -> Path:
    module_file = execution.__file__
    if not module_file:
        raise OverlayRevisionError(
            "the overlay revision source needs the deploy agent source location"
        )
    return Path(module_file).resolve().parents[3]


def declaration(execution: ModuleType) -> Mapping[str, object]:
    """The node contract's ``config.overlay_revision_render`` block.

    ``execution`` is a module of the deploy agent, which locates the agent's checkout,
    as for the llm endpoint env.
    """
    contract = (
        _repo_root(execution)
        / "src/omnibase_infra/nodes/node_setup_local_provision_effect/contract.yaml"
    )
    config = yaml.safe_load(contract.read_text(encoding="utf-8"))["config"]
    declared: Mapping[str, object] = config["overlay_revision_render"]
    return declared


def _git(clone: Path, *args: str, timeout: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(clone), *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
        env=scrub_git_location_env(),
    )


def product_clone_pin_declaration(execution: ModuleType) -> Mapping[str, object]:
    """The node contract's ``config.product_clone_pin`` block (OMN-25901)."""
    contract = (
        _repo_root(execution)
        / "src/omnibase_infra/nodes/node_setup_local_provision_effect/contract.yaml"
    )
    config = yaml.safe_load(contract.read_text(encoding="utf-8"))["config"]
    declared: Mapping[str, object] = config["product_clone_pin"]
    return declared


def product_clone_roots(execution: ModuleType) -> frozenset[str]:
    """The container paths of the clones the contract's ``product_clone_pin`` block names (OMN-26122)."""
    declared = product_clone_pin_declaration(execution)
    root = str(declared["container_root"])
    return frozenset(
        f"{root}/{name}" for name in cast("Sequence[object]", declared["repositories"])
    )


def product_clone_pin_path(registry_root: Path, declared: Mapping[str, object]) -> Path:
    """Host path of the pin file: the directory both dev compose files mount."""
    parts = [str(part) for part in cast("Sequence[object]", declared["pin_dir_parts"])]
    return registry_root.joinpath(*parts, str(declared["pin_file_name"]))


def render_product_clone_pins(
    registry_root: Path, declared: Mapping[str, object], *, recorded_at: str = ""
) -> dict[str, object]:
    """Build the pin file omnimarket's ``ModelProductClonePinSet`` reads (OMN-25901).

    One pin per declared clone, its ``pinned_sha`` the clone's own ``git rev-parse
    HEAD``. A clone whose revision cannot be read gets no pin and stays refused
    ``PRODUCT_CLONE_NOT_FRESH``; a revision is never guessed. The verifier measures
    ``HEAD..<pin>``, so a clone the canonical-clone sync fast-forwarded afterwards
    still contains its pin, while a clone reset to an unrelated commit does not.
    """
    stamp = recorded_at or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    timeout = int(str(declared["read_timeout_seconds"]))
    root = str(declared["container_root"])
    pins: list[dict[str, str]] = []
    for name in cast("Sequence[object]", declared["repositories"]):
        try:
            head = _git(registry_root / str(name), "rev-parse", "HEAD", timeout=timeout)
        except (OSError, subprocess.SubprocessError):
            logger.exception("OMN-25901: no product clone pin for %s", name)
            continue
        sha = head.stdout.strip()
        if head.returncode != 0 or not _REVISION_RE.match(sha):
            logger.error(
                "OMN-25901: no product clone pin for %s: git rev-parse HEAD exited %d",
                name,
                head.returncode,
            )
            continue
        pins.append(
            {
                "repo_root": f"{root}/{name}",
                "pinned_sha": sha,
                "upstream_ref": "HEAD at deploy job start",
                "recorded_at": stamp,
            }
        )
    return {"version": int(str(declared["schema_version"])), "pins": pins}


def _ensure_pin_dir_writable(folder: Path) -> None:
    """Make the pin folder world-readable, or accept it when it is already writable.

    A docker bind mount can create the folder root-owned before the agent first writes
    it; ``chmod`` then raises ``PermissionError`` for the agent user although the folder
    may still take the file. Only a folder the agent can neither chmod nor write is
    refused, naming the path and its owner (OMN-26122).
    """
    try:
        folder.chmod(0o755)
    except PermissionError as error:
        if os.access(folder, os.W_OK) and os.access(folder, os.X_OK):
            logger.warning(
                "OMN-26122: cannot chmod the pin folder %s (uid %d owns it); "
                "it is writable, so the pin file is written",
                folder,
                folder.stat().st_uid,
            )
            return
        raise PermissionError(
            error.errno,
            f"OMN-26122: the product clone pin folder {folder} is owned by uid "
            f"{folder.stat().st_uid} and agent uid {os.getuid()} can neither chmod "
            "nor write it; chown it to the agent user",
            str(folder),
        ) from error


def write_product_clone_pins(execution: ModuleType) -> Path:
    """Write the dev runtime's pin file from the clones as they are now (OMN-25901).

    The registry root is ``execution.WORKSPACE_ROOT``, the folder the compose files mount
    the clones from as ``ONEX_PRODUCT_CLONE_ROOT`` (OMN-26725). ``REPO_DIR`` is a build
    worktree, whose parent holds no clones. The file is
    written beside its target and renamed into place, readable by the runtime user.
    """
    declared = product_clone_pin_declaration(execution)
    registry_root = Path(str(vars(execution)["WORKSPACE_ROOT"]))
    path = product_clone_pin_path(registry_root, declared)
    payload = render_product_clone_pins(registry_root, declared)
    path.parent.mkdir(parents=True, exist_ok=True)
    _ensure_pin_dir_writable(path.parent)
    staging = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    staging.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    staging.chmod(0o644)
    staging.replace(path)
    logger.info("OMN-25901: wrote the product clone pin file %s", path)
    return path


def _clone_text(clone: Path, *args: str, timeout: int) -> str:
    """A git read in ``clone``: its stdout, or an empty string when git refuses or cannot run."""
    try:
        done = _git(clone, *args, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def _set_edits_aside(clone: Path, edits_dir: Path, *, timeout: int) -> Path:
    """Save the clone's uncommitted tracked edits as a patch in a folder of their own (OMN-19998)."""
    folder = (
        edits_dir / f"{clone.name}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')}"
    )
    folder.mkdir(parents=True, exist_ok=True)
    patch = folder / "dirty.patch"
    patch.write_text(
        _clone_text(clone, "diff", "--binary", "HEAD", timeout=timeout) + "\n",
        encoding="utf-8",
    )
    return patch


def _move_clone_to(clone: Path, branch: str, edits_dir: Path, *, timeout: int) -> None:
    """Fast-forward the clone onto ``origin/<branch>``; a tracked edit made in place is set aside and laid over.

    A settings-set edits a tracked file of the store in place, which holds back a plain
    fast-forward. The edit is saved as a patch first, the clone moves, and the edit is applied
    again on the new head when it does; one that does not apply stays in the patch and the clone
    is left clean at the tip (the rule OMN-26966 gave the registry root's clone).
    """
    target = f"refs/remotes/origin/{branch}"
    if (
        _git(clone, "merge", "--quiet", "--ff-only", target, timeout=timeout).returncode
        == 0
    ):
        return
    if not _clone_text(
        clone, "status", "--porcelain", "--untracked-files=no", timeout=timeout
    ):
        logger.error("OMN-19998: %s could not fast-forward onto %s", clone, target)
        return
    patch = _set_edits_aside(clone, edits_dir, timeout=timeout)
    _git(clone, "reset", "--quiet", "--hard", "HEAD", timeout=timeout)
    if (
        _git(clone, "merge", "--quiet", "--ff-only", target, timeout=timeout).returncode
        != 0
    ):
        _git(clone, "apply", "--3way", str(patch), timeout=timeout)
        logger.error("OMN-19998: %s could not fast-forward onto %s", clone, target)
        return
    if _git(clone, "apply", "--3way", str(patch), timeout=timeout).returncode == 0:
        _git(clone, "reset", "--quiet", timeout=timeout)
        logger.warning(
            "OMN-19998: %s moved onto %s; its tracked edit, saved in %s, was applied again",
            clone,
            target,
            patch,
        )
        return
    _git(clone, "reset", "--quiet", "--hard", "HEAD", timeout=timeout)
    logger.warning(
        "OMN-19998: %s moved onto %s; its tracked edit did not apply and is kept in %s",
        clone,
        target,
        patch,
    )


def refresh_clone(
    declared: Mapping[str, object],
    state_dir: Path,
    environ: Mapping[str, str],
    *,
    now: datetime | None = None,
) -> None:
    """Bring the declared overlay home clone onto origin/<branch>, so the store follows main (OMN-19998).

    Runs at the start of every dev runtime job. A folder that is no git clone is left to the
    rules below it. A fetch that fails is a reading, not a failed job: the clone is judged as it
    stands. A clone that is still behind after the attempt and lacks a commit of the branch older
    than ``stale_bound_seconds`` refuses the job, naming the clone and the age, because a store that
    trails main by more than the bound is the failure this refresh exists to end. A clone holding a
    commit of its own is never reset.
    """
    clone_raw = environ.get(str(declared["clone_env"]), "").strip()
    if not clone_raw:
        return
    clone = Path(clone_raw)
    timeout = int(str(declared["refresh_timeout_seconds"]))
    if not clone.is_dir() or not _clone_text(
        clone, "rev-parse", "--git-dir", timeout=timeout
    ):
        return
    branch = str(declared["clone_branch"])
    target_ref = f"refs/remotes/origin/{branch}"
    fetched = _git(
        clone,
        "fetch",
        "--quiet",
        "origin",
        f"+refs/heads/{branch}:{target_ref}",
        timeout=timeout,
    )
    if fetched.returncode != 0:
        logger.error(
            "OMN-19998: %s did not fetch origin %s: %s",
            clone,
            branch,
            fetched.stderr.strip()[:240],
        )
    head = _clone_text(clone, "rev-parse", "HEAD", timeout=timeout)
    target = _clone_text(clone, "rev-parse", target_ref, timeout=timeout)
    if not head or not target or head == target:
        return
    edits_dir = state_dir / str(declared["edit_dir_name"])
    on_branch = _clone_text(
        clone, "symbolic-ref", "--short", "-q", "HEAD", timeout=timeout
    )
    holds_only_main = (
        _git(
            clone, "merge-base", "--is-ancestor", head, target, timeout=timeout
        ).returncode
        == 0
    )
    if on_branch == branch and holds_only_main:
        _move_clone_to(clone, branch, edits_dir, timeout=timeout)
        head = _clone_text(clone, "rev-parse", "HEAD", timeout=timeout)
        if head == target:
            return
    else:
        logger.error(
            "OMN-19998: %s is on %r with a commit origin/%s lacks; it is not moved",
            clone,
            on_branch,
            branch,
        )
    stamps = _clone_text(
        clone, "log", "--format=%ct", f"{head}..{target}", timeout=timeout
    ).split()
    if not stamps:
        return
    moment = now or datetime.now(UTC)
    age = int(moment.timestamp()) - min(int(stamp) for stamp in stamps)
    bound = int(str(declared["stale_bound_seconds"]))
    if age > bound:
        raise OverlayRevisionError(
            f"the overlay store clone {clone} is at {head[:12]}, behind origin/{branch} "
            f"{target[:12]}: the oldest commit it lacks is {age} s old, past the "
            f"{bound} s bound; bring the clone onto origin/{branch}"
        )


def apply(
    execution: ModuleType,
    state_dir: Path,
    environ: MutableMapping[str, str],
    revision: str,
) -> None:
    """Render ``revision`` into the state dir, or name the clone's folder when empty.

    ``execution`` is a module of the deploy agent, which locates the node contract.

    An empty revision clears the store root only when it points at a folder this
    module rendered under the state dir; a value set any other way is left alone.
    With no store root left, the declared clone's overlay folder becomes the root,
    because compose's relative default resolves inside the build worktree (OMN-19998).
    A non-empty revision must name a commit the clone holds; nothing is written
    until the revision is verified and rendered.
    """
    if "WORKSPACE_ROOT" not in vars(execution):
        raise OverlayRevisionError(
            "OMN-26725: the execution module names no WORKSPACE_ROOT; "
            "no product clone pin can be written"
        )
    try:
        write_product_clone_pins(execution)
    except OSError:
        # The clones stay refused PRODUCT_CLONE_NOT_FRESH; the deploy is not stopped.
        logger.exception("OMN-25901: the product clone pin file was not written")

    declared = declaration(execution)
    store_root_env = str(declared["store_root_env"])
    rendered_dir_name = str(declared["rendered_dir_name"])
    overlay_dir = str(declared["overlay_dir"])
    clone_env = str(declared["clone_env"])
    timeout = int(str(declared["read_timeout_seconds"]))

    # OMN-19998: the store follows main at every dev runtime job, before a root is named.
    refresh_clone(declared, state_dir, environ)

    if revision == "":
        value = environ.get(store_root_env, "")
        rendered_root = state_dir / rendered_dir_name
        if value and Path(value).is_relative_to(rendered_root):
            del environ[store_root_env]
        # Compose's relative default resolves from the build tree, which is not the registry
        # root, so name the declared clone's folder (OMN-19998).
        clone_default = Path(environ.get(clone_env, "").strip()) / overlay_dir
        if (
            environ.get(clone_env, "").strip()
            and not environ.get(store_root_env)
            and clone_default.is_dir()
        ):
            environ[store_root_env] = str(clone_default)
        return

    if not _REVISION_RE.match(revision):
        raise OverlayRevisionError(
            f"revision {revision!r} is not a 40-character lowercase hex SHA"
        )

    clone_raw = environ.get(clone_env, "").strip()
    if not clone_raw:
        raise OverlayRevisionError(f"{clone_env} must name the overlays clone")
    clone = Path(clone_raw)
    if not clone.is_dir():
        raise OverlayRevisionError(
            f"{clone_env} names {clone}, which is not a directory"
        )

    check = _git(clone, "cat-file", "-e", f"{revision}^{{commit}}", timeout=timeout)
    if check.returncode != 0:
        raise OverlayRevisionError(
            f"{clone} holds no {revision}; refresh the overlays clone so it holds "
            "the revision"
        )

    final_dir = state_dir / rendered_dir_name / revision
    if not final_dir.is_dir():
        state_dir.mkdir(parents=True, exist_ok=True)
        (state_dir / rendered_dir_name).mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(
            tempfile.mkdtemp(
                prefix=f".{rendered_dir_name}-{revision[:8]}.", dir=state_dir
            )
        )
        try:
            archive = subprocess.run(
                [
                    "git",
                    "-C",
                    str(clone),
                    "archive",
                    "--format=tar",
                    revision,
                    overlay_dir,
                ],
                capture_output=True,
                check=False,
                timeout=timeout,
                env=scrub_git_location_env(),
            )
            if archive.returncode != 0:
                raise OverlayRevisionError(
                    f"git archive {revision} {overlay_dir} in {clone} exited "
                    f"{archive.returncode}: {archive.stderr.decode('utf-8', 'replace').strip()[:240]}"
                )
            with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tf:
                tf.extractall(path=tmp_dir, filter="data")
            tmp_dir.chmod(0o755)  # the runtime container reads it as another user
            tmp_dir.replace(final_dir)
        except BaseException:
            if tmp_dir.is_dir():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

    environ[store_root_env] = str(final_dir / overlay_dir)
