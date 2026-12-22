# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""When a slot release that does not finish becomes one alarm (OMN-18896).

The reaper retries an abandoned slot every minute. From 2026-12-19 to
2026-12-22 every one of those retries failed for a reason no retry could fix,
and the only trace was an exit code in a journal nobody reads: one slot was
gone for three days and half the pool for twelve hours.

Pure, and standard library only: the installed reaper loads this file by path.
"""

from __future__ import annotations

import uuid
from typing import Final, NamedTuple

#: How long one release may stay unfinished before the reaper says so. The two
#: full releases measured took 8 min 21 s (3158 topics) and 11 min 9 s (3601
#: topics, two ticks) on 2026-12-22. One tick gives a teardown 10 minutes and
#: the next carries on, so three ticks' worth without a clean slot is a release
#: that is not progressing.
ALARM_AFTER_S: Final = 1800.0
LANE: Final = "prepr-slot-reaper"
_NAMESPACE: Final = uuid.UUID("5d6c1a0e-2f0b-5a52-9d7e-18896a18896a")
_ENDED: Final = frozenset({"REAPED", "ABSENT", "HELD"})


class Episode(NamedTuple):
    """One slot's unfinished release: whose it is, since when, and its alarm."""

    holder: str
    since: float
    raised: bool


def follow(
    episode: Episode | None, *, verdict: str, holder: str | None, now: float
) -> Episode | None:
    """The episode after one reaper tick, or None when nothing is stuck.

    A teardown still at work (BUSY) keeps a running clock and never starts one.
    A lease that cannot be read names no holder and belongs to the episode
    already open.
    """
    if verdict in _ENDED:
        return None
    if episode is not None and holder in (None, episode.holder):
        return episode
    if verdict == "BUSY":
        return None
    return Episode(holder or "unreadable-lease", now, False)


def due(episode: Episode, *, now: float) -> bool:
    return not episode.raised and now - episode.since >= ALARM_AFTER_S


def alarm(
    episode: Episode, *, slot: int, verdict: str, host: str, report: str, at: str
) -> tuple[uuid.UUID, str]:
    """The request id and the row of an episode's one alarm.

    The id depends on the episode alone, so an alarm sent again after an answer
    was lost is the same request and the ledger keeps one row. The row carries
    no teardown error: those quote command output, which may hold a credential.
    """
    request = uuid.uuid5(_NAMESPACE, f"{host}:{slot}:{episode.holder}:{episode.since}")
    minutes = int(ALARM_AFTER_S // 60)
    row = " | ".join(
        (
            at,
            "FRICTION",
            f"lane={LANE}",
            "ticket=OMN-18896",
            f"actor=systemd:onex-{LANE}",
            "class=slot-release-stuck",
            f"hosts={host}",
            f"slot={slot}",
            f"cost=~{minutes} lane-minutes of one pre-PR slot, and rising",
            f"slot {slot}, last held by {episode.holder}, is not released after "
            f"{minutes} minutes of retries (last verdict {verdict}); the reaper keeps "
            f"retrying every minute; read {report}",
            f"req={request}",
        )
    )
    return request, row


__all__: list[str] = ["ALARM_AFTER_S", "LANE", "Episode", "alarm", "due", "follow"]
