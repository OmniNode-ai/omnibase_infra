# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One immutable runner hook payload for initial deployment and pool image rolls."""

from pydantic import BaseModel, ConfigDict


class ModelRunnerTerraformCacheHook(BaseModel):
    """The job hooks source this file from their read-only hooks mount."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    setting: str = "RUNNER_TERRAFORM_PLUGIN_CACHE_KEEP_LOCKED"
    relative_path: str = "docker/runners/terraform-cache.bash"
    content: str = r"""runner_terraform_cache() {
    local phase="${1:-start}"
    local setting="${RUNNER_TERRAFORM_PLUGIN_CACHE_KEEP_LOCKED:-}"
    local shared="${RUNNER_TERRAFORM_PLUGIN_CACHE_DIR:-${HOME:-/home/runner}/.cache/terraform-plugins}"
    local home="${RUNNER_HOME:-${HOME:-}/actions-runner}"
    local tools="${RUNNER_TOOL_CACHE:-${AGENT_TOOLSDIRECTORY:-${home}/${RUNNER_WORK_DIR:-_work}/_tool}}"
    [[ -n "${setting}" && -d "${shared}" && -w "${shared}" ]] || return 0
    python3 -I - "${phase}" "${shared}" "${tools}" "${setting}" "${RUNNER_NAME:-}" "${RUNNER_TERRAFORM_PLUGIN_CACHE_MAX_MB:-}" "${GITHUB_WORKSPACE:-}" "${GITHUB_REPOSITORY:-}" "${GITHUB_REF:-}" <<'PY'
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

phase, root, tools, _, runner, max_mb, named, repo, ref = sys.argv[1:]
shared = Path(root)
if not re.fullmatch(r"[A-Za-z0-9_.-]+", runner):
    sys.exit("Invalid Terraform cache runner")
active = shared / (".active-" + runner)

def directories(parent):
    with os.scandir(parent) as entries:
        return [Path(e.path) for e in entries if e.is_dir(follow_symlinks=False)]

version = re.compile(
    r"([0-9]+\.[0-9]+\.[0-9]+)"
    r"(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
)

def valid_record(data):
    if not isinstance(data, dict):
        return False
    if not isinstance(data.get("repo"), str) or not isinstance(data.get("complete"), bool):
        return False
    files = data.get("files")
    if not isinstance(files, dict):
        return False
    for key, value in files.items():
        if not isinstance(key, str) or not isinstance(value, list):
            return False
        for pair in value:
            if not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(x, str) for x in pair):
                return False
    return True

with (shared / ".lock").open("a") as lock:
    if phase == "start":
        link = Path(tools) / "terraform-plugin-cache"
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            if link.is_symlink():
                link.unlink()
            sys.exit("[runner-job-started] Terraform cache trim in progress")
        if not (link.exists() and link.samefile(shared)):
            link.parent.mkdir(parents=True, exist_ok=True)
            if link.is_symlink():
                link.unlink()
            elif link.is_dir():
                shutil.rmtree(link)
            link.symlink_to(shared, target_is_directory=True)
        active.mkdir(exist_ok=True)
        sys.exit(0)

    # Our marker goes first: no later exit may leave it behind, and the
    # next completion retries a skipped trim.
    try:
        active.rmdir()
    except FileNotFoundError:
        pass

    pins_dir = shared / ".pins"
    first = not pins_dir.is_dir()
    pins_dir.mkdir(exist_ok=True)

    workspace = Path(named) if named else None
    found = {}
    if workspace is not None and workspace.is_dir():
        for dirpath, dirnames, filenames in os.walk(workspace, topdown=True, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if d not in {".terraform", ".git", "node_modules", ".venv"} and not Path(dirpath, d).is_symlink())
            for name in sorted(filenames):
                if name != ".terraform.lock.hcl":
                    continue
                path = Path(dirpath, name)
                if path.is_symlink():
                    continue
                try:
                    text = path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                entries = []
                current = None
                bad = False
                for line in text.splitlines():
                    m = re.match(r'\s*provider\s+"([^"]+)"\s*\{', line)
                    if m:
                        if current is not None and current[1] is None:
                            bad = True
                        current = [m.group(1), None]
                        entries.append(current)
                        continue
                    if current is not None:
                        vm = re.search(r'\bversion\s*=\s*"([^"]+)"', line)
                        if vm:
                            current[1] = vm.group(1)
                        if line.strip() == "}":
                            current = None
                if current is not None and current[1] is None:
                    bad = True
                if bad:
                    print(f"[runner-job-completed] terraform lock file {path} has a provider block without a version; not trimming", file=sys.stderr)
                    sys.exit(0)
                rel = path.relative_to(workspace).as_posix()
                found[rel] = [[p, v] for p, v in entries]
    if found:
        refclass = ref if ref.startswith("refs/heads/") else "pr"
        complete = False
        try:
            result = subprocess.run(["git", "-C", str(workspace), "ls-files", "-z"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
            if result.returncode == 0:
                tracked = [p for p in result.stdout.decode("utf-8", "replace").split("\0") if p]
                lock_paths = [p for p in tracked if Path(p).name == ".terraform.lock.hcl"]
                if lock_paths and all((workspace / p).is_file() and not (workspace / p).is_symlink() for p in lock_paths):
                    complete = True
        except Exception:
            complete = False
        key = hashlib.sha256(f"{repo}\n{refclass}".encode()).hexdigest()
        target = pins_dir / (key + ".json")
        previous = None
        try:
            loaded = json.loads(target.read_text(encoding="utf-8"))
            if valid_record(loaded):
                previous = loaded
        except Exception:
            previous = None
        if complete:
            record = {"repo": repo, "complete": True, "files": found}
        elif previous is not None:
            merged = dict(previous.get("files", {}))
            merged.update(found)
            record = {"repo": repo, "complete": previous.get("complete", False), "files": merged}
        else:
            record = {"repo": repo, "complete": False, "files": found}
        tmp = pins_dir / f".tmp-{os.getpid()}-{key}"
        tmp.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")
        os.replace(tmp, target)

    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("[runner-job-completed] terraform plugin cache is locked by another runner; not trimmed")
    if any(shared.glob(".active-*")):
        sys.exit(0)
    if first:
        print("[runner-job-completed] first terraform plugin cache pass only records lock files; not trimmed")
        sys.exit(0)
    records = []
    for record_path in sorted(pins_dir.glob("*.json")):
        try:
            data = json.loads(record_path.read_text(encoding="utf-8"))
        except Exception:
            print(f"[runner-job-completed] terraform plugin cache pin record {record_path} is invalid; not trimmed", file=sys.stderr)
            sys.exit(0)
        if not valid_record(data):
            print(f"[runner-job-completed] terraform plugin cache pin record {record_path} is invalid; not trimmed", file=sys.stderr)
            sys.exit(0)
        records.append(data)
    pins = set()
    for record in records:
        for pairs in record["files"].values():
            for provider, ver in pairs:
                pins.add((provider, ver))
    # A partial checkout cannot stand for the lock files of its repository.
    if not pins or not any(r["complete"] for r in records):
        print("[runner-job-completed] terraform plugin cache has no full checkout of lock files recorded; not trimmed")
        sys.exit(0)
    providers = [shared]
    for _ in range(3):
        providers = [child for parent in providers for child in directories(parent)]
    for provider in providers:
        for child in directories(provider):
            if version.fullmatch(child.name) and (f"{provider.relative_to(shared).as_posix()}", child.name) not in pins:
                shutil.rmtree(child)
    if re.fullmatch(r"[0-9]+", max_mb or ""):
        total = 0
        for dirpath, dirnames, filenames in os.walk(shared, topdown=True, followlinks=False):
            dirnames[:] = [d for d in dirnames if not Path(dirpath, d).is_symlink()]
            for name in filenames:
                p = Path(dirpath, name)
                if not p.is_symlink():
                    try:
                        total += p.stat(follow_symlinks=False).st_size
                    except OSError:
                        pass
        if total > int(max_mb) * 1024 * 1024:
            kept = []
            providers = [shared]
            for _ in range(3):
                providers = [child for parent in providers for child in directories(parent)]
            for provider in providers:
                for child in directories(provider):
                    if version.fullmatch(child.name):
                        kept.append(f"{provider.relative_to(shared).as_posix()} {child.name}")
            print(f"[runner-job-completed] terraform plugin cache is over its {max_mb} MB cap with only locked versions; kept: {', '.join(sorted(kept))}")
PY
}
runner_terraform_cache "${1:-start}"
"""
