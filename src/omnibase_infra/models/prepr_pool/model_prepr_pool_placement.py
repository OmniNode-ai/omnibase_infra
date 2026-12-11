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

from omnibase_infra.enums.enum_prepr_pool_refusal_reason import (
    EnumPreprPoolRefusalReason,
)

#: a bus member's teardown control is read from its probe (``auto_control``)
AUTO_POSITIVE_CONTROL = "auto"
_BUS_HOST = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)=([A-Za-z0-9@._:-]+)$")
_MAX_PORT = 65535

#: A proof target is a compose project the proof may build (OMN-27241): the
#: isolated slot, a numbered pre-PR slot or the integration lane. Any other
#: ``omnibase-infra`` project is a lab stable lane, which runs only promoted
#: releases and never takes a pull request proof. The rule names the allowed
#: set, so a new stable lane is refused without an edit here.
_FLEET_PREFIX = "omnibase-infra"
_PROOF_TARGET = re.compile(r"^omnibase-infra-(local|integration|prepr-[0-9]+)$")


class PreprPoolTargetRefusedError(ValueError):
    """A proof target was refused; ``reason`` is the typed cause."""

    def __init__(self, reason: EnumPreprPoolRefusalReason, target: str) -> None:
        super().__init__(f"proof target {target!r} refused: {reason.value}")
        self.reason = reason
        self.target = target


class ModelPreprPoolPlacement(BaseModel):
    """The placement rules the driver applies to a surveyed host."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    @staticmethod
    def refuse_stable_target(target: str) -> None:
        """Raise when ``target`` names a lab stable lane."""
        is_fleet = target == _FLEET_PREFIX or target.startswith(_FLEET_PREFIX + "-")
        if is_fleet and not _PROOF_TARGET.match(target):
            raise PreprPoolTargetRefusedError(
                EnumPreprPoolRefusalReason.STABLE_TARGET, target
            )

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
            ModelPreprPoolPlacement.refuse_stable_target(m.group(1))
            ModelPreprPoolPlacement.refuse_stable_target(m.group(2))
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
