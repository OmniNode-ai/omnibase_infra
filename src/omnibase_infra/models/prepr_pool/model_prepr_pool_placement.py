# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Where a pre-merge pool proof may run: the host probe and the placement rules (OMN-19998).

The landing controller's prover returned INCONCLUSIVE or no_host for a day
because the pool was three fixed members and the isolated slot's host ports
were fixed: a neighbour stack listening on the slot's broker port read
``BUSY 1 listeners on the slot ports`` on the only isolated host for 29 hours.
Three rules end that, and they live here so the driver
(``scripts/runtime_build/prepr_runtime_pool.py``) only applies them:

* a lab host the caller read off the bus (``--bus-host NAME=TARGET``) is an
  isolated member, unless the pool table lists that machine, whose entry wins;
* an isolated member whose slot ports a neighbour holds moves its whole stack
  to the first port block the table's ``slot.port_offsets`` leaves free, which
  the probe reads from the host's own listening ports;
* a bus member's teardown control is the busiest compose project running
  there that is not the slot's own.

The probe (the one remote command a survey runs per host) and its parse moved
here with them, so a reader sees what a host reports and how it is judged in
one place.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence

from pydantic import BaseModel, ConfigDict

#: a bus member's teardown control is read from its probe (``auto_control``)
AUTO_POSITIVE_CONTROL = "auto"
_BUS_HOST = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)=([A-Za-z0-9@._:-]+)$")
_MAX_PORT = 65535


class ModelPreprPoolPlacement(BaseModel):
    """The placement rules the driver applies to a surveyed host."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    @staticmethod
    def bus_hosts(specs: Iterable[str], known: Iterable[str]) -> list[tuple[str, str]]:
        """(name, ssh target) for each ``NAME=TARGET`` the pool table does not list.

        ``known`` holds every table member's name and ssh target: a machine the
        table lists keeps its entry, an exclusion included. A malformed spec raises.
        """
        seen = set(known)
        out: list[tuple[str, str]] = []
        for spec in specs:
            m = _BUS_HOST.match(spec)
            if m is None:
                raise ValueError(f"--bus-host {spec!r} is not NAME=TARGET")
            if m.group(1) in seen or m.group(2) in seen:
                continue
            seen |= {m.group(1), m.group(2)}
            out.append((m.group(1), m.group(2)))
        return out

    @staticmethod
    def port_offsets(raw: object) -> tuple[int, ...]:
        """The table's ``slot.port_offsets`` (default ``[0]``: never move)."""
        offsets = tuple(int(o) for o in (raw if isinstance(raw, list) else [0]))
        if (
            not offsets
            or any(o < 0 for o in offsets)
            or len(set(offsets)) != len(offsets)
        ):
            raise ValueError("slot.port_offsets must be distinct non-negative integers")
        return offsets

    @staticmethod
    def free_block(
        ports: Sequence[int], listening: frozenset[int] | None, offsets: Sequence[int]
    ) -> int | None:
        """The first offset whose moved ports no listener holds; None when none is free
        or the probe printed no listening ports (a count alone cannot show a free block)."""
        if listening is None:
            return None
        for offset in offsets:
            if offset + max(ports, default=0) > _MAX_PORT:
                continue
            if not {p + offset for p in ports} & listening:
                return offset
        return None

    @staticmethod
    def auto_control(projects: Mapping[str, int], own: str) -> str:
        """The busiest running compose project that is not ``own``, or ''."""
        others = {n: c for n, c in projects.items() if n not in ("(none)", "", own)}
        return max(sorted(others), key=lambda n: others[n]) if others else ""
