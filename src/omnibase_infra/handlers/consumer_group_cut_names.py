# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Recognise a consumer whose group base was cut per topic (OMN-20646).

A base too long for its topic is cut by the event bus to ``<front>_<8 hex>``.
Both the front's length and the hash differ per topic, so no two topics share
a base and a whole-base match finds nothing.
"""

from __future__ import annotations

import re

from omnibase_core.event_bus.util_consumer_group import (
    KAFKA_CONSUMER_GROUP_MAX_LENGTH,
    TOPIC_SCOPE_INFIX,
)

_CUT_BASE_TAIL = re.compile(r"_[0-9a-f]{8}$")


def cut_name_candidates(
    listing: list[str], required: set[str], command_topic: str
) -> list[str]:
    """Return command groups of consumers whose base was cut per topic.

    Groups belong to one consumer when each front is the start of one longer
    front and together they hold every required topic. Only names at exactly
    the length limit count, so a short name ending in hex is left alone. Names
    carry no more than the front, so two bases that differ only past the
    shortest front cannot be told apart.

    Args:
        listing: Group ids the broker listed.
        required: Every topic the consumer's contract subscribes to.
        command_topic: The topic whose group the caller will describe.

    Returns:
        Sorted group ids on ``command_topic``, empty when no family is whole.
    """
    cut: list[tuple[str, str, str]] = []
    for group_id in listing:
        base, _, topic = group_id.partition(TOPIC_SCOPE_INFIX)
        tail = _CUT_BASE_TAIL.search(base)
        if tail and len(group_id) == KAFKA_CONSUMER_GROUP_MAX_LENGTH:
            cut.append((base[: tail.start()], topic, group_id))
    found: set[str] = set()
    for longest in {front for front, _, _ in cut}:
        family = [entry for entry in cut if longest.startswith(entry[0])]
        if required <= {topic for _, topic, _ in family}:
            found.update(gid for _, topic, gid in family if topic == command_topic)
    return sorted(found)
