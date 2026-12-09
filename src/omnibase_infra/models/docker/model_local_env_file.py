# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The laptop profile's env file and model overlay, written without ``make`` (OMN-19998).

``make local-env`` writes them from ``docker/local.env.example`` and
``docker/lane-overlays/local.bifrost.example.yaml``, generating each password.
The pre-merge pool's on-host script ran that target, so a lab host without
``make`` (the two largest lab hosts have none) ended every proof at
``make: command not found`` with no env file, an INCONCLUSIVE that said nothing
about the pull request. This model writes the same two files with the same
rules, so the script needs only the Python the tree under test already runs:
nothing existing is overwritten, an existing env file only gains the
passwords it lacks, and every generated password is 32 random bytes in hex.
"""

from __future__ import annotations

import os
import secrets
import shutil
from pathlib import Path

from pydantic import BaseModel, ConfigDict

ENV_TEMPLATE = Path("docker") / "local.env.example"
OVERLAY_TEMPLATE = Path("docker") / "lane-overlays" / "local.bifrost.example.yaml"
#: generated when the env file is written from the template
GENERATED = (
    "POSTGRES_PASSWORD",
    "VALKEY_PASSWORD",
    "OMNINODE_RUNTIME_PASSWORD",
    "TENANT_PROJECTION_WRITER_PASSWORD",
    "REDPANDA_SUPERUSER_PASSWORD",
)
#: added to an existing env file that lacks them, as ``make local-env`` does
BACKFILLED = GENERATED[2:]
OVERLAY_KEY = "ONEX_LOCAL_BIFROST_OVERLAY"


class ModelLocalEnvFile(BaseModel):
    """Writes the laptop env file and overlay the way ``make local-env`` does."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    @staticmethod
    def write(repo: Path, env_file: Path, overlay_file: Path) -> list[str]:
        """Write both files under ``repo``'s templates; return what was done, one line each."""
        done: list[str] = []
        env_file.parent.mkdir(parents=True, exist_ok=True)
        overlay_file.parent.mkdir(parents=True, exist_ok=True)
        if overlay_file.exists():
            done.append(f"==> Keeping existing model overlay {overlay_file}")
        else:
            shutil.copyfile(repo / OVERLAY_TEMPLATE, overlay_file)
            done.append(f"==> Wrote model overlay {overlay_file}")
        if env_file.exists():
            text = env_file.read_text(encoding="utf-8")
            have = {ln.split("=", 1)[0] for ln in text.splitlines() if "=" in ln}
            missing = [k for k in BACKFILLED if k not in have]
            if missing:
                env_file.chmod(0o600)
                sep = "" if not text or text.endswith("\n") else "\n"
                added = "".join(f"{k}={secrets.token_hex(32)}\n" for k in missing)
                env_file.write_text(text + sep + added, encoding="utf-8")
                done += [f"==> Added {k} to {env_file} (generated)" for k in missing]
            else:
                done.append(f"==> Keeping existing env file {env_file}")
            return done
        lines = []
        for line in (repo / ENV_TEMPLATE).read_text(encoding="utf-8").splitlines():
            key = line.split("=", 1)[0] if "=" in line else ""
            if key in GENERATED:
                line = f"{key}={secrets.token_hex(32)}"
            elif key == OVERLAY_KEY:
                line = f"{key}={overlay_file}"
            lines.append(line)
        fd = os.open(env_file, os.O_WRONLY + os.O_CREAT + os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        done.append(f"==> Wrote env file {env_file} (passwords generated)")
        return done
