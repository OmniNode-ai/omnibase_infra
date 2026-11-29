# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The reading of a declared dev-lane install that its expiry and merge checks need (OMN-19998)."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol


class ProtocolDevLaneInstallRecord(Protocol):
    """A file record or a compose record: the fields every install shares."""

    @property
    def id(self) -> str: ...

    @property
    def repo(self) -> str: ...

    @property
    def head(self) -> str: ...

    @property
    def pr(self) -> int | None: ...

    @property
    def pr_text(self) -> str: ...

    @property
    def label(self) -> str: ...

    @property
    def expires_at(self) -> datetime: ...

    def model_dump_json(self) -> str: ...


__all__ = ["ProtocolDevLaneInstallRecord"]
