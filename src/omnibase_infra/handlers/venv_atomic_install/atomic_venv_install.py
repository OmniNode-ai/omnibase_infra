# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Atomic in-place install of the packages a venv pass moves (OMN-22712).

The reconcile's additive pass used to clone the whole live dispatch venv (about
57,000 files), install into the clone, swap it in and delete the old tree: about
57,000 creates and 57,000 removes a pass, about 45 passes a day on a lab Mac,
which is what grows fseventsd without bound. This effect installs ONLY the
packages the plan moves into a side directory, exposes the venv plus those
packages to the caller's checks through a self-locating interpreter wrapper, and
puts each package directory in place with one exchange syscall and a journal that
restores every path on a failure after that.

It is stdlib-only because it runs under the interpreter of the venv it repairs,
before that venv is known to be healthy. The refusal of a downgrade or a removal
is the plan tool's (``scripts/venv_install_plan.py``), loaded by path so the two
cannot disagree.

Commands (exit codes: 0 ok, 1 not supported / failed, 2 usage, 3 refused, 4 uv
failed, 5 commit failed): ``supported``, ``exchange``, ``stage``, ``commit``,
``rollback``, ``finalize``. The command line is the node runtime's
(``nodes/node_venv_atomic_install/runtime_venv_atomic_install.py``); the typed
operation is ``HandlerVenvAtomicInstall``.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import fcntl
import importlib.util
import json
import operator
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import NamedTuple, TextIO

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_REFUSED = 3
EXIT_UV_ERROR = 4
EXIT_COMMIT_FAILED = 5

STAGE_DIR_PREFIX = ".atomic-stage."

# Any failure of the commit must restore the venv: the file system, the probe
# of the live footprint, a malformed journal or plan file.
_RESTORE_ERRORS = (
    OSError,
    RuntimeError,
    ValueError,
    KeyError,
    subprocess.SubprocessError,
)

_PLAN_FILE = "plan.json"
_JOURNAL_FILE = "journal.json"
_COMMIT_STATE_FILE = "commit-state"
_COMMIT_BEGUN = "begun"
_COMMIT_FINISHED = "finished"
_GIT_REVISIONS_FILE = "git-revisions.txt"
_GIT_REVISION_REQUIREMENT = re.compile(r"git\+\S+?@([0-9a-fA-F]{7,40})(?=$|[\s#])")
_MIN_REVISION_FOLDER = 7
_STAGE_SITE = "site"
_STAGE_BIN = "bin"
_STAGE_BACKUP = "removed"
_WRAPPER = "python"
_SKIP_TOP = frozenset({".lock", "bin", "__pycache__"})
_PLAN_TOOL = Path(__file__).resolve().parents[4] / "scripts" / "venv_install_plan.py"
_EXEC_LINE = re.compile(
    r"""(\"\$\(dirname -- \"\$\(realpath -- \"\$0\"\)\"\)\")/'[^']*/([^'/]+)'"""
)
_OLD_FILES_PROBE = r"""
import json, sys
from importlib.metadata import PackageNotFoundError, distribution
out = {}
for name in sys.argv[1:]:
    try:
        dist = distribution(name)
    except PackageNotFoundError:
        continue
    tops, scripts = set(), set()
    for f in dist.files or []:
        parts = f.parts
        if parts and parts[0] == "..":
            if len(parts) > 1 and parts[-2] == "bin":
                scripts.add(parts[-1])
        elif parts:
            tops.add(parts[0])
    out[name] = {"tops": sorted(tops), "scripts": sorted(scripts)}
print(json.dumps(out))
"""


def _say(text: str = "", *, file: TextIO | None = None) -> None:
    """One line to stdout, or to ``file``; the tool's output is its interface."""
    (file or sys.stdout).write(text + "\n")


class VenvLockBusyError(RuntimeError):
    """The venv reconcile lock was held by another process past the timeout."""


class SweepResult(NamedTuple):
    """What a sweep of the venv root's ``.atomic-stage.*`` folders did."""

    removed: tuple[Path, ...]
    kept: tuple[Path, ...]
    failed: tuple[Path, ...]


@contextmanager
def _hold_venv_lock(
    venv_root: Path, lock_held: str | None, lock_timeout_s: float
) -> Iterator[None]:
    """Hold the venv's reconcile lock; a caller that already holds it is not made to take it twice.

    ``lock_held`` is the lock path the caller reports holding (the installer script
    passes the one it took); only a byte-identical path skips the acquisition.
    ``lock_timeout_s`` of 0 tries once and reports busy. Flag masks are combined
    with ``operator.or_`` because the union validator counts a ``|`` expression
    as a type union.
    """
    lock_path = str(venv_root.resolve() / ".onex-venv-reconcile.lock")
    if lock_held == lock_path:
        yield
        return
    deadline = time.monotonic() + lock_timeout_s
    fd = os.open(lock_path, operator.or_(os.O_CREAT, os.O_RDWR), 0o666)
    try:
        while True:
            try:
                fcntl.flock(fd, operator.or_(fcntl.LOCK_EX, fcntl.LOCK_NB))
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise VenvLockBusyError(
                        f"the venv reconcile lock {lock_path} is held by another process"
                    ) from None
                time.sleep(0.2)
        yield
    finally:
        os.close(fd)


def _load_plan_tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location("venv_install_plan", _PLAN_TOOL)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {_PLAN_TOOL}")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("venv_install_plan", module)
    spec.loader.exec_module(module)
    return module


def _clean_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}


def exchange(a: Path, b: Path) -> bool:
    """Swap two paths in ONE syscall; False when the platform cannot."""
    libc = ctypes.CDLL(ctypes.util.find_library("c") or None, use_errno=True)
    fa, fb = os.fsencode(str(a)), os.fsencode(str(b))
    if sys.platform == "darwin":
        rc = libc.renamex_np(fa, fb, 2)  # RENAME_SWAP
    elif hasattr(libc, "renameat2"):
        rc = libc.renameat2(-100, fa, -100, fb, 2)  # AT_FDCWD, RENAME_EXCHANGE
    else:
        return False
    return rc == 0


def exchange_supported() -> bool:
    libc = ctypes.CDLL(ctypes.util.find_library("c") or None, use_errno=True)
    return sys.platform == "darwin" or hasattr(libc, "renameat2")


def _venv_paths(python_bin: str) -> tuple[Path, Path]:
    """Return (site-packages, bin dir) of the venv ``python_bin`` belongs to."""
    out = subprocess.run(
        [python_bin, "-c", "import sysconfig;print(sysconfig.get_paths()['purelib'])"],
        capture_output=True,
        text=True,
        check=False,
        env=_clean_env(),
    )
    if out.returncode != 0 or not out.stdout.strip():
        raise RuntimeError(f"cannot read site-packages from {python_bin}: {out.stderr}")
    return Path(out.stdout.strip()), Path(python_bin).parent


def _relocate_script(path: Path) -> None:
    """Make a staged console script self-locating, as the live ones are.

    ``uv pip install --target`` writes ``dirname/'<abs python>'``, which joins
    into a path that does not exist. Only the relocatable form is rewritten; an
    absolute ``#!`` line already names the live interpreter and is left alone.
    """
    text = path.read_text(encoding="utf-8")
    fixed = _EXEC_LINE.sub(r"\1/'\2'", text)
    if fixed != text:
        path.write_text(fixed, encoding="utf-8")


def _requirement_name(plan: ModuleType, requirement: str) -> str:
    match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement)
    return plan.normalize_name(match.group(1)) if match else ""


def _plan_requirements(
    plan: ModuleType, changes: list, originals: list[str]
) -> list[str]:
    """One requirement per planned change.

    A requirement the caller named is used verbatim (it carries the VCS source
    or the specifier uv resolved from); a package only the resolver pulled in is
    pinned to the version the plan printed.
    """
    named = {_requirement_name(plan, r): r for r in originals}
    reqs: list[str] = []
    for change in changes:
        if change.after is None:
            continue
        if change.name in named:
            reqs.append(named[change.name])
        elif change.verdict is plan.PlanVerdict.SOURCE:
            reqs.append(f"{change.name} @ {change.after}")
        else:
            reqs.append(f"{change.name}=={change.after}")
    return reqs


def write_wrapper(python_bin: str, stage_dir: Path) -> Path:
    """An interpreter that sees the venv PLUS the staged packages.

    The checks that run before the exchange take this path as their interpreter:
    the venv is the live one, the staged packages are first on its path, and the
    answer describes the venv as it will be after the exchange. The interpreter
    writes no bytecode: a .pyc written into the stage costs a create and a rename
    per source file and records the stage path, which is gone after the exchange.
    """
    site = stage_dir / _STAGE_SITE
    site.mkdir(parents=True, exist_ok=True)
    wrapper = stage_dir / _WRAPPER
    wrapper.write_text(
        f"#!/bin/sh\nexec env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH='{site}' '{python_bin}' \"$@\"\n",
        encoding="utf-8",
    )
    wrapper.chmod(0o755)
    return wrapper


def record_git_revisions(stage_dir: Path, requirements: list[str]) -> list[str]:
    """Record the git shas the requirements name, for the finalize prune."""
    shas: list[str] = []
    for requirement in requirements:
        match = _GIT_REVISION_REQUIREMENT.search(requirement)
        if match is None:
            continue
        sha = match.group(1).lower()
        if sha not in shas:
            shas.append(sha)
    if shas:
        stage_dir.mkdir(parents=True, exist_ok=True)
        (stage_dir / _GIT_REVISIONS_FILE).write_text(
            "\n".join(shas) + "\n", encoding="utf-8"
        )
    return shas


def prune_git_checkouts(stage_dir: Path) -> list[Path]:
    """Remove the uv git checkouts the recorded revisions resolved to, and only those."""
    revisions_file = stage_dir / _GIT_REVISIONS_FILE
    if not revisions_file.is_file():
        return []
    try:
        shas = [
            line.strip().lower()
            for line in revisions_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except OSError as exc:
        _say(f"  cannot read the recorded git revisions: {exc}", file=sys.stderr)
        return []
    if not shas:
        return []
    try:
        out = subprocess.run(
            ["uv", "cache", "dir"],
            capture_output=True,
            text=True,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        _say(f"  cannot ask uv for its cache dir: {exc}", file=sys.stderr)
        return []
    if out.returncode != 0 or not out.stdout.strip():
        _say(f"  uv cache dir failed: {out.stderr.strip()}", file=sys.stderr)
        return []
    cache = Path(out.stdout.strip())
    removed: list[Path] = []
    for path in sorted(cache.glob("git-v*/checkouts/*/*")):
        if path.is_symlink() or not path.is_dir():
            continue
        if len(path.name) < _MIN_REVISION_FOLDER:
            continue
        if not any(sha.startswith(path.name) for sha in shas):
            continue
        try:
            shutil.rmtree(path)
            path.with_name(path.name + ".ok").unlink(missing_ok=True)
            removed.append(path)
            _say(f"  pruned uv git checkout {path}")
        except OSError as exc:
            _say(f"  cannot prune {path}: {exc}", file=sys.stderr)
    return removed


def _commit_finished(stage_dir: Path) -> bool:
    """Whether the journal in ``stage_dir`` is that of a commit that finished.

    The commit records its own state. A stage without that record was written by an
    earlier engine: its commit finished when every staged item still there is the
    previous package of a journalled exchange. Anything unreadable is not finished.
    """
    try:
        state = stage_dir / _COMMIT_STATE_FILE
        if state.exists():
            return state.read_text(encoding="utf-8") == _COMMIT_FINISHED
        journal = json.loads((stage_dir / _JOURNAL_FILE).read_text(encoding="utf-8"))
        exchanged = {
            (Path(entry["stage"]).parent.name, Path(entry["stage"]).name)
            for entry in journal
            if entry["op"] == "exchanged"
        }
        left = {
            (folder.name, item.name)
            for folder in (stage_dir / _STAGE_SITE, stage_dir / _STAGE_BIN)
            if folder.is_dir()
            for item in folder.iterdir()
            if item.name not in _SKIP_TOP
        }
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return bool(journal) and left <= exchanged


def sweep_stale_stages(
    venv_root: Path,
    *,
    lock_held: str | None = None,
    lock_timeout_s: float = 0.0,
    remove_finished: bool = False,
) -> SweepResult:
    """Remove the earlier installs' `.atomic-stage.*` side folders (OMN-24508).

    Runs under the venv reconcile lock on every path: the sweep assumes no other
    install of this venv is using a stage. A symlink or a non-directory is
    skipped, never followed. A stage that holds a journal is KEPT and listed in
    ``kept``: it may hold the only copy of the previous packages. With
    ``remove_finished``, which only the finalize of a verified install passes, a
    journalled stage whose commit finished is removed too. Every other stage is
    removed; a removal that fails is listed in ``failed``.
    """
    if not venv_root.is_absolute():
        raise ValueError("refusing a relative venv root")
    if not (venv_root / "pyvenv.cfg").is_file():
        raise ValueError("not a venv root: no pyvenv.cfg")
    removed: list[Path] = []
    kept: list[Path] = []
    failed: list[Path] = []
    with _hold_venv_lock(venv_root, lock_held, lock_timeout_s):
        for child in sorted(venv_root.iterdir()):
            if not child.name.startswith(STAGE_DIR_PREFIX):
                continue
            if child.is_symlink() or not child.is_dir():
                continue
            journal = child / _JOURNAL_FILE
            if journal.is_file() and not (remove_finished and _commit_finished(child)):
                kept.append(child)
                days = max(0.0, time.time() - journal.stat().st_mtime) / 86400
                _say(
                    f"  kept stage {child} (holds a journal: previous packages; "
                    f"{days:.1f} days old)"
                )
                continue
            try:
                shutil.rmtree(child)
            except OSError as exc:
                failed.append(child)
                _say(f"  cannot remove stage {child}: {exc}", file=sys.stderr)
                continue
            removed.append(child)
            _say(f"  swept stale stage {child}")
    return SweepResult(removed=tuple(removed), kept=tuple(kept), failed=tuple(failed))


def _sweep_and_report(
    venv_root: Path,
    lock_held: str | None,
    lock_timeout_s: float,
    *,
    remove_finished: bool = False,
) -> int:
    """Sweep, print what happened, and never let a skipped sweep fail a finished install."""
    try:
        result = sweep_stale_stages(
            venv_root,
            lock_held=lock_held,
            lock_timeout_s=lock_timeout_s,
            remove_finished=remove_finished,
        )
    except (VenvLockBusyError, ValueError, OSError) as exc:
        _say(f"ERROR: stale-stage sweep skipped: {exc}", file=sys.stderr)
        return EXIT_OK
    _say(
        f"  swept {len(result.removed)} stale stage dir(s), "
        f"kept {len(result.kept)}, failed {len(result.failed)}"
    )
    return EXIT_OK


def stage(
    python_bin: str,
    stage_dir: Path,
    requirements: list[str],
    *,
    no_deps: bool,
    label: str,
) -> int:
    """Plan (refusing a downgrade or removal), then install only the moved packages."""
    plan = _load_plan_tool()
    write_wrapper(python_bin, stage_dir)
    record_git_revisions(stage_dir, requirements)
    _say(f"== {label}: staging only the moved packages (atomic in-place) ==")
    dry = plan._run_uv(python_bin, requirements, no_deps=no_deps, dry_run=True)
    combined = f"{dry.stdout}\n{dry.stderr}"
    if dry.returncode != 0:
        _say(combined.strip(), file=sys.stderr)
        _say(f"ERROR: uv could not resolve the plan for {label}.", file=sys.stderr)
        return EXIT_UV_ERROR
    changes = plan.parse_plan(combined)
    if not changes:
        _say(f"  no change — every requirement is already satisfied ({label}).")
        return EXIT_OK
    for change in changes:
        _say(change.render())
    refused = [c for c in changes if c.verdict in plan.REFUSING_VERDICTS]
    if refused:
        _say(
            f"REFUSED: {label} would move installed package(s) backwards.",
            file=sys.stderr,
        )
        for change in refused:
            _say(
                f"  {change.name}: {change.before} -> {change.after} ({change.verdict.value})",
                file=sys.stderr,
            )
        _say("  Nothing was changed (OMN-18675).", file=sys.stderr)
        return EXIT_REFUSED
    site = stage_dir / _STAGE_SITE
    argv = ["uv", "pip", "install", "--python", python_bin, "--no-deps", "--target"]
    real = subprocess.run(
        [*argv, str(site), *_plan_requirements(plan, changes, requirements)],
        capture_output=True,
        text=True,
        check=False,
    )
    if real.returncode != 0:
        _say(f"{real.stdout}\n{real.stderr}".strip(), file=sys.stderr)
        _say(
            f"ERROR: staging the install failed (exit {real.returncode}).",
            file=sys.stderr,
        )
        return EXIT_UV_ERROR
    stage_bin = stage_dir / _STAGE_BIN
    stage_bin.mkdir(exist_ok=True)
    if (site / "bin").is_dir():
        for script in sorted((site / "bin").iterdir()):
            _relocate_script(script)
            script.replace(stage_bin / script.name)
        (site / "bin").rmdir()
    names = {c.name for c in changes if c.after is not None}
    plan_file = stage_dir / _PLAN_FILE
    if plan_file.exists():
        names |= set(json.loads(plan_file.read_text(encoding="utf-8")))
    plan_file.write_text(json.dumps(sorted(names)), encoding="utf-8")
    _say(f"  staged {len(names)} package(s) in {stage_dir} (live venv untouched)")
    return EXIT_OK


def _live_footprint(
    python_bin: str, names: list[str]
) -> dict[str, dict[str, list[str]]]:
    out = subprocess.run(
        [python_bin, "-c", _OLD_FILES_PROBE, *names],
        capture_output=True,
        text=True,
        check=False,
        env=_clean_env(),
    )
    if out.returncode != 0:
        raise RuntimeError(f"cannot read the live footprint: {out.stderr}")
    return json.loads(out.stdout)


def _journal_write(stage_dir: Path, journal: list[dict[str, str]]) -> None:
    (stage_dir / _JOURNAL_FILE).write_text(json.dumps(journal), encoding="utf-8")


def _commit_state_write(stage_dir: Path, state: str) -> None:
    (stage_dir / _COMMIT_STATE_FILE).write_text(state, encoding="utf-8")


def _remove_aside(
    stage_dir: Path, journal: list[dict[str, str]], live: Path, key: str
) -> None:
    backup = stage_dir / _STAGE_BACKUP / key
    backup.parent.mkdir(parents=True, exist_ok=True)
    live.rename(backup)
    journal.append({"op": "removed", "live": str(live), "stage": str(backup)})
    _journal_write(stage_dir, journal)


def _put(
    stage_dir: Path, journal: list[dict[str, str]], src: Path, dst: Path, key: str
) -> None:
    """Move ``src`` (staged) to ``dst`` (live); the old ``dst`` lands in ``src``."""
    if dst.exists() or dst.is_symlink():
        if exchange(src, dst):
            journal.append({"op": "exchanged", "live": str(dst), "stage": str(src)})
        else:
            _remove_aside(stage_dir, journal, dst, key)
            src.rename(dst)
            journal.append({"op": "added", "live": str(dst), "stage": str(src)})
    else:
        src.rename(dst)
        journal.append({"op": "added", "live": str(dst), "stage": str(src)})
    _journal_write(stage_dir, journal)


def _undo(journal: list[dict[str, str]]) -> None:
    for entry in reversed(journal):
        live, stage_path = Path(entry["live"]), Path(entry["stage"])
        if entry["op"] == "exchanged":
            if not exchange(stage_path, live):
                raise RuntimeError(f"cannot exchange {live} back")
        elif entry["op"] == "added":
            live.rename(stage_path)
        elif entry["op"] == "removed":
            stage_path.rename(live)


def commit_stage(python_bin: str, stage_dir: Path) -> int:
    """Put every staged package directory in place, journalled and reversible."""
    plan_file = stage_dir / _PLAN_FILE
    if not plan_file.exists():
        _say("  nothing staged; nothing to commit.")
        return EXIT_OK
    names = json.loads(plan_file.read_text(encoding="utf-8"))
    site, bin_dir = _venv_paths(python_bin)
    stage_site, stage_bin = stage_dir / _STAGE_SITE, stage_dir / _STAGE_BIN
    journal: list[dict[str, str]] = []
    try:
        _commit_state_write(stage_dir, _COMMIT_BEGUN)
        old = _live_footprint(python_bin, names)
        new_tops = sorted(
            e.name for e in stage_site.iterdir() if e.name not in _SKIP_TOP
        )
        new_scripts = (
            sorted(e.name for e in stage_bin.iterdir()) if stage_bin.is_dir() else []
        )
        # Package directories first, dist-info last: the import and the metadata
        # each change in one syscall; the pair is consistent again once the last
        # exchange returns, and a failure anywhere restores every one of them.
        for top in sorted(new_tops, key=lambda t: t.endswith(".dist-info")):
            _put(stage_dir, journal, stage_site / top, site / top, f"site/{top}")
        for script in new_scripts:
            _put(
                stage_dir,
                journal,
                stage_bin / script,
                bin_dir / script,
                f"bin/{script}",
            )
        for foot in old.values():
            for top in foot["tops"]:
                if top not in new_tops and (site / top).exists():
                    _remove_aside(stage_dir, journal, site / top, f"site/{top}")
            for script in foot["scripts"]:
                if script not in new_scripts and (bin_dir / script).exists():
                    _remove_aside(stage_dir, journal, bin_dir / script, f"bin/{script}")
        _commit_state_write(stage_dir, _COMMIT_FINISHED)
    except _RESTORE_ERRORS as exc:
        _say(
            f"ERROR: commit failed ({type(exc).__name__}: {exc}); restoring.",
            file=sys.stderr,
        )
        try:
            _undo(journal)
            (stage_dir / _JOURNAL_FILE).unlink(missing_ok=True)
        except _RESTORE_ERRORS as undo_exc:
            _say(f"ERROR: restore failed too: {undo_exc}", file=sys.stderr)
        return EXIT_COMMIT_FAILED
    _say(
        f"  committed {len(names)} package(s); {len(journal)} path(s) exchanged in place"
    )
    return EXIT_OK


def rollback_stage(stage_dir: Path) -> int:
    """Undo a committed stage from its journal."""
    journal_file = stage_dir / _JOURNAL_FILE
    if not journal_file.exists():
        _say("  no journal; nothing to roll back.")
        return EXIT_OK
    try:
        # A restore that stops part-way leaves a stage the sweep must keep.
        _commit_state_write(stage_dir, _COMMIT_BEGUN)
        _undo(json.loads(journal_file.read_text(encoding="utf-8")))
    except _RESTORE_ERRORS as exc:
        _say(f"ERROR: rollback failed: {exc}", file=sys.stderr)
        return EXIT_COMMIT_FAILED
    journal_file.unlink()
    _say("  rolled back: the previous packages are back in the live venv")
    return EXIT_OK


def run_command(
    command: str,
    *,
    python_bin: str | None = None,
    stage_dir: Path | None = None,
    requirements: list[str] | None = None,
    no_deps: bool = False,
    label: str = "install",
    paths: list[str] | None = None,
    lock_held: str | None = None,
    lock_timeout_s: float = 0.0,
) -> int:
    """Run one subcommand; the runtime CLI and the typed handler both end here."""
    if command == "supported":
        return EXIT_OK if exchange_supported() else 1
    if command == "exchange":
        if not paths or len(paths) != 2:
            return EXIT_USAGE
        return EXIT_OK if exchange(Path(paths[0]), Path(paths[1])) else 1
    if stage_dir is None:
        _say(f"ERROR: {command} needs a stage dir.", file=sys.stderr)
        return EXIT_USAGE
    if command == "finalize":
        if not stage_dir.is_absolute():
            _say("ERROR: finalize needs an absolute stage dir.", file=sys.stderr)
            return EXIT_USAGE
        prune_git_checkouts(stage_dir)
        try:
            shutil.rmtree(stage_dir)
        except FileNotFoundError:
            pass
        except OSError as exc:
            _say(f"cannot remove {stage_dir}: {exc}", file=sys.stderr)
        # finalize follows the readback of a verified install, so the previous
        # packages of an earlier finished commit have nothing left to restore.
        return _sweep_and_report(
            stage_dir.parent, lock_held, lock_timeout_s, remove_finished=True
        )
    if command == "sweep":
        if not stage_dir.is_absolute():
            _say("ERROR: sweep needs an absolute stage dir.", file=sys.stderr)
            return EXIT_USAGE
        return _sweep_and_report(stage_dir.parent, lock_held, lock_timeout_s)
    if command == "rollback":
        return rollback_stage(stage_dir)
    if python_bin is None:
        _say(f"ERROR: {command} needs a python.", file=sys.stderr)
        return EXIT_USAGE
    if command == "commit":
        return commit_stage(python_bin, stage_dir)
    if command == "stage":
        return stage(
            python_bin,
            stage_dir,
            requirements or [],
            no_deps=no_deps,
            label=label,
        )
    return EXIT_USAGE
