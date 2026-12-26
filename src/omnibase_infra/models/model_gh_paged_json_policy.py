# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26105: the pages of ``gh api --paginate``, read without ``--slurp``.

``--slurp`` is missing from the ``gh`` on the runner host (2.45.0), so every read that passed it failed there. Without
it ``gh`` prints one JSON document per page with no separator. A saved ``--slurp`` array of pages is still accepted.
"""

from __future__ import annotations

import json

from pydantic import BaseModel, ConfigDict


class ModelGhPagedJsonPolicy(BaseModel):
    """How the output of a paginated ``gh`` read becomes its pages."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    def documents(self, text: str) -> list[object]:
        """Every JSON document in ``text``. Raises ValueError on none, a cut-off one or other text."""
        decoder = json.JSONDecoder()
        documents: list[object] = []
        rest = text.strip()
        while rest:
            document, end = decoder.raw_decode(rest)
            documents.append(document)
            rest = rest[end:].lstrip()
        if not documents:
            raise ValueError("no pages")
        return documents

    def pages(self, text: str, rows_key: str) -> list[dict[str, object]]:
        """Object pages listing ``rows_key``. Raises ValueError when a page is unreadable or rows are missing."""
        documents = self.documents(text)
        if len(documents) == 1 and isinstance(documents[0], list):
            documents = documents[0]
        pages: list[dict[str, object]] = []
        count = 0
        for page in documents:
            if not isinstance(page, dict) or not isinstance(page.get(rows_key), list):
                raise ValueError(f"page has no {rows_key} list")
            pages.append(page)
            count += len(page[rows_key])
        if not pages:
            raise ValueError("no pages")
        total = pages[0].get("total_count")
        if isinstance(total, int) and count < total:
            raise ValueError(f"short read: {count} of {total} rows")
        return pages


__all__ = ["ModelGhPagedJsonPolicy"]
