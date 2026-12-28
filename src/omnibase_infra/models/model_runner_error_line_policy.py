# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26105: the one line of a command's error text that a runner refusal may carry.

The roll and the pool retire refused a registry read with ``gh``'s exit code alone, so no pass could say why it installed
nothing. ``sanitize_error_string`` is not used here: it replaces a whole message that only mentions a token or a
credential, which hides the reason. This keeps the words and removes the values.
"""

from __future__ import annotations

import re
from typing import ClassVar

from pydantic import BaseModel, ConfigDict

from omnibase_infra.utils.util_dlq_credential_redaction import (
    redact_credential_value_patterns,
)


class ModelRunnerErrorLinePolicy(BaseModel):
    """How the error text of a failed command becomes part of a refusal."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    REDACTED: ClassVar[str] = "<redacted>"

    REDACTIONS: ClassVar[tuple[tuple[re.Pattern[str], str], ...]] = (
        # GitHub token shapes: classic, OAuth, app, refresh and fine-grained.
        (re.compile(r"(?:gh[pousr]_|github_pat_)[A-Za-z0-9_]+"), REDACTED),
        # URL userinfo.
        (re.compile(r"(?<=://)[^/\s]+@"), f"{REDACTED}@"),
        # A value assigned to a credential name, with its auth scheme if it has one.
        (
            re.compile(
                r"(?i)((?:token|secret|password|passwd|api[_-]?key|authorization)\w*"
                r"[\"']?\s*[:=]\s*)(?:(?:bearer|token|basic)\s+)?[^\s,;]+"
            ),
            rf"\1{REDACTED}",
        ),
        # Any long run mixing letters and digits, such as a registration token.
        (
            re.compile(
                r"(?<![A-Za-z0-9_+=-])(?=[A-Za-z0-9_+=-]*[0-9])(?=[A-Za-z0-9_+=-]*[A-Za-z])"
                r"[A-Za-z0-9_+=-]{24,}"
            ),
            REDACTED,
        ),
    )

    def first_line(self, error_text: str) -> str:
        """The first non-blank line, credential values stripped."""
        line = next((row.strip() for row in error_text.splitlines() if row.strip()), "")
        if not line:
            return "no error text"
        line = redact_credential_value_patterns(line, self.REDACTED)
        for pattern, replacement in self.REDACTIONS:
            line = pattern.sub(replacement, line)
        return line


__all__ = ["ModelRunnerErrorLinePolicy"]
