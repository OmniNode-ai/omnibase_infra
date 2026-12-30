# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One immutable runner hook payload for initial deployment and pool image rolls."""

from pydantic import BaseModel, ConfigDict


class ModelRunnerTerraformCacheHook(BaseModel):
    """The job hooks source this file from their read-only hooks mount."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    setting: str = "RUNNER_TERRAFORM_PLUGIN_CACHE_KEEP_VERSIONS"
    relative_path: str = "docker/runners/terraform-cache.bash"
    content: str = r"""runner_terraform_cache() {
    local keep="${RUNNER_TERRAFORM_PLUGIN_CACHE_KEEP_VERSIONS:-}"
    local shared="${RUNNER_TERRAFORM_PLUGIN_CACHE_DIR:-${HOME:-/home/runner}/.cache/terraform-plugins}"
    local home="${RUNNER_HOME:-${HOME:-}/actions-runner}"
    local tools="${RUNNER_TOOL_CACHE:-${AGENT_TOOLSDIRECTORY:-${home}/${RUNNER_WORK_DIR:-_work}/_tool}}"
    [[ -n "${keep}" && -d "${shared}" && -w "${shared}" ]] || return 0
    python3 -I - "$1" "${shared}" "${tools}" "${keep}" "${RUNNER_NAME:-}" <<'PY'
import fcntl
import os
import re
import shutil
import sys
from pathlib import Path

phase, root, tools, limit, runner = sys.argv[1:]
shared = Path(root)
if not re.fullmatch(r"[A-Za-z0-9_.-]+", runner) or not re.fullmatch(r"[1-9][0-9]*", limit):
    sys.exit("Invalid Terraform cache runner or version limit")
active = shared / (".active-" + runner)

def directories(parent):
    with os.scandir(parent) as entries:
        return [Path(e.path) for e in entries if e.is_dir(follow_symlinks=False)]

version = re.compile(
    r"([0-9]+\.[0-9]+\.[0-9]+)"
    r"(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
)

def precedence(match):
    # Compare numeric components as numbers. Within one release a final
    # build outranks prereleases, whose numeric identifiers sort first.
    release, pre = match.groups()
    parts = tuple((0, int(p)) if p.isdigit() else (1, p) for p in (pre or "").split("."))
    return tuple(map(int, release.split("."))), pre is None, parts

with (shared / ".lock").open("a") as lock:
    if phase == "start":
        link = Path(tools) / "terraform-plugin-cache"
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            # A previous job may already have linked this runner. Keep
            # this job off the shared cache until it can register a user.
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

    # Remove our marker even if another user holds the lock. The next
    # completion retries the trim, including after an interrupted job.
    try:
        active.rmdir()
    except FileNotFoundError:
        pass
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("[runner-job-completed] terraform plugin cache is locked by another runner; not trimmed")
    if any(shared.glob(".active-*")):
        sys.exit(0)

    # registry/namespace/provider/version/platform. Count each release
    # once, keep all its platforms, and leave other entries alone.
    providers = [shared]
    for _ in range(3):
        providers = [child for parent in providers for child in directories(parent)]
    for provider in providers:
        versions = [(precedence(m), p) for p in directories(provider) if (m := version.fullmatch(p.name))]
        versions.sort(reverse=True)
        for _, old in versions[int(limit):]:
            shutil.rmtree(old)
PY
}
runner_terraform_cache "$1"
"""
