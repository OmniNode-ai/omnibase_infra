# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""How the error sanitizer reads a typed delegation failure (OMN-27892).

A delegation terminal that ends ``credential_absent``, ``credentials_exhausted`` or
``provider_credential_missing`` leads its message with that code and names each key
slot by its store reference (``llm.anthropic.api_key_5``), never by a value. The
sanitizer's sensitive-word check reads "credential", "secret" and "api_key" as a leak,
so it dropped the whole message and the caller could not tell a missing key slot from a
refused one.

This model gives the sanitizer the text to run that check over. A message that leads
with one of the three codes is read with the code, the words its fixed sentences use and
its ``llm.`` store references taken out. Any other message is read whole. The value
patterns run over the whole text before this is consulted, so a value in a typed
message is still redacted, and every other word in it still faces every pattern.
"""

from __future__ import annotations

import re
from typing import ClassVar

from pydantic import BaseModel, ConfigDict


class ModelTypedDelegationFailureReading(BaseModel):
    """The typed delegation failure codes and the words they let the check skip."""

    model_config = ConfigDict(frozen=True)

    # Longer codes first, so a shorter one never shadows the longer.
    CODES: ClassVar[tuple[str, ...]] = (
        "provider_credential_missing",
        "credentials_exhausted",
        "credential_absent",
    )
    _LEAD: ClassVar[re.Pattern[str]] = re.compile(
        r"^\s*(?:" + "|".join(CODES) + r")(?=[:\s]|$)"
    )
    # A key slot NAME: a lowercase dotted store reference under the ``llm`` namespace.
    _SLOT_NAME: ClassVar[re.Pattern[str]] = re.compile(r"\bllm(?:\.[a-z0-9_]+)+\b")
    _PROSE: ClassVar[re.Pattern[str]] = re.compile(
        "|".join(CODES) + r"|\bsecret store\b|\bcredentials?\b", re.IGNORECASE
    )

    @classmethod
    def subject(cls, text: str) -> str:
        """The text the sensitive-word check reads for ``text``."""
        if not cls._LEAD.match(text):
            return text
        return cls._PROSE.sub(" ", cls._SLOT_NAME.sub(" ", text))
