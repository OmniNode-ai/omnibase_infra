# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""A parsed ``direct_url.json`` of an installed distribution (OMN-25856).

A ``git+URL`` install records ``vcs_info.commit_id``. An editable or directory
install (``uv sync`` of a project that depends on a local checkout) records
``{"url": "file:///...", "dir_info": {...}}`` with no ``vcs_info``; the code that
runs is the work tree at that path, so its ``git rev-parse HEAD`` is the
installed commit.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

from pydantic import BaseModel, ConfigDict, ValidationError

_SHA_LENGTH = 40
# git exports these into hook environments; they override ``git -C``.
_REPO_SELECTING_ENV = frozenset(
    {
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_COMMON_DIR",
        "GIT_DIR",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_SHALLOW_FILE",
        "GIT_WORK_TREE",
    }
)


class ModelDirectUrl(BaseModel):
    """The fields of ``direct_url.json`` that name an installed commit."""

    model_config = ConfigDict(frozen=True, extra="ignore", from_attributes=True)

    url: str = ""
    vcs_commit_id: str = ""
    is_directory_install: bool = False

    @classmethod
    def commit_of(cls, raw: dict[str, object], git_timeout: float) -> str | None:
        """Return the 40-hex commit ``raw`` resolves to, or None."""
        vcs_info = raw.get("vcs_info")
        url = raw.get("url")
        try:
            parsed = cls(
                url=url if isinstance(url, str) else "",
                vcs_commit_id=(
                    str(vcs_info.get("commit_id", ""))
                    if isinstance(vcs_info, dict)
                    else ""
                ),
                is_directory_install="dir_info" in raw,
            )
        except ValidationError:
            return None
        return parsed.resolved_commit(git_timeout)

    def resolved_commit(self, git_timeout: float) -> str | None:
        if len(self.vcs_commit_id) == _SHA_LENGTH:
            return self.vcs_commit_id
        return self._source_tree_head_commit(git_timeout)

    def _source_tree_head_commit(self, git_timeout: float) -> str | None:
        if not self.is_directory_install:
            return None
        parsed = urlparse(self.url)
        if parsed.scheme != "file":
            return None
        source_dir = Path(url2pathname(unquote(parsed.path)))
        if not source_dir.is_dir():
            return None
        env = {k: v for k, v in os.environ.items() if k not in _REPO_SELECTING_ENV}
        try:
            result = subprocess.run(
                ["git", "-C", str(source_dir), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=git_timeout,
                env=env,
                check=True,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
            return None
        sha = result.stdout.strip()
        return sha if len(sha) == _SHA_LENGTH else None


__all__ = ["ModelDirectUrl"]
