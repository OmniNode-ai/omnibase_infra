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

import datetime as dt
import json
import re
from collections.abc import Iterable, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

#: a bus member's teardown control is read from its probe (``auto_control``)
AUTO_POSITIVE_CONTROL = "auto"
_BUS_HOST = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)=([A-Za-z0-9@._:-]+)$")
_MAX_PORT = 65535


class ModelPreprPoolMember(BaseModel):
    """The parts of a pool member the judgement reads (from the driver's ``PoolHost``)."""

    model_config = ConfigDict(frozen=True, extra="ignore", from_attributes=True)

    kind: str
    ports: tuple[int, ...]
    compose_project: str
    positive_control: str


class ModelPreprPoolProbe(BaseModel):
    """What one host's probe reported. ``error`` is set when it could not be read."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    error: str = ""
    cores: int = 0
    load1: float = 0.0
    slot_containers: int = 0
    slot_listeners: int = 0
    other_projects: dict[str, int] = Field(default_factory=dict)
    lease: dict[str, str] | None = None
    # every port listening on the host; None when the probe printed no list
    listening: frozenset[int] | None = None
    # the free port blocks a slot may move to (OMN-19998); set by the caller
    offsets: tuple[int, ...] = ()

    @property
    def load_ratio(self) -> float:
        return self.load1 / self.cores if self.cores else float("inf")

    def judge(
        self,
        member: ModelPreprPoolMember,
        hold: tuple[str, str, str] | None,
        now: dt.datetime,
        me: str | None,
    ) -> ModelPreprPoolJudgement:
        """Judge one pool member against this probe.

        A live lease or ledger HOLD of someone else, or
        the slot's own containers, make it busy; a listener on its ports moves an
        isolated slot to the first free block in ``offsets`` (OMN-19998) and
        makes anything else busy; an ``auto`` control is read from what runs there.
        """
        reasons: list[str] = []
        lease = self.lease or {}
        until = _parse_ts(lease.get("until", ""))
        if lease and until is not None and until > now and lease.get("holder") != me:
            reasons.append(
                f"lease held by {lease.get('holder')} until {lease.get('until')}"
            )
        if hold and hold[1] != me:
            reasons.append(f"ledger HOLD {hold[0]} by {hold[1]} until {hold[2]}")
        project = member.compose_project
        if self.slot_containers:
            reasons.append(f"{self.slot_containers} {project} containers present")
        offset = 0
        if self.slot_listeners:
            free = ModelPreprPoolPlacement.free_block(
                member.ports, self.listening, self.offsets
            )
            if free is None or member.kind != "isolated":
                reasons.append(f"{self.slot_listeners} listeners on the slot ports")
            else:
                offset = free
        control = member.positive_control
        if control == AUTO_POSITIVE_CONTROL:
            control = ModelPreprPoolPlacement.auto_control(self.other_projects, project)
            if not control:
                reasons.append("no running project for the teardown's positive control")
        return ModelPreprPoolJudgement(
            reasons=tuple(reasons),
            port_offset=offset,
            positive_control=control or AUTO_POSITIVE_CONTROL,
        )

    @staticmethod
    def command(ports: Sequence[int], compose_project: str, lease_dir: str) -> str:
        """The read-only shell command that reports one host."""
        alternation = "|".join(str(p) for p in ports)
        listen = "(ss -ltn 2>/dev/null || lsof -nP -iTCP -sTCP:LISTEN)"
        return (
            "echo CORES=$(getconf _NPROCESSORS_ONLN); "
            "echo LOAD=$( (cut -d' ' -f1 /proc/loadavg 2>/dev/null) || "
            "(sysctl -n vm.loadavg | tr -d '{}' | awk '{print $1}') ); "
            f"echo SLOT=$(docker ps -a --filter label=com.docker.compose.project={compose_project} -q | wc -l); "
            f"echo LISTEN=$( {listen} | grep -cE ':({alternation})\\b'); "
            f"echo LISTENING=$( {listen} | grep -oE ':[0-9]+[[:space:]]' "
            "| tr -dc '0-9\\n' | sort -un | tr '\\n' ,); "
            "echo PROJECTS=$(docker ps --format '{{.Label \"com.docker.compose.project\"}}' "
            "| sort | uniq -c | awk '{printf \"%s:%s,\", $2, $1}'); "
            f"echo LEASE=$(cat $HOME/{lease_dir}/lease.json 2>/dev/null | tr -d '\\n')"
        )

    @classmethod
    def parse(cls, rc: int, out: str) -> ModelPreprPoolProbe:
        if rc != 0 or "CORES=" not in out:
            lines = out.strip().splitlines()
            return cls(error=lines[-1] if lines else f"rc={rc}")
        kv: dict[str, str] = {}
        for line in out.splitlines():
            if "=" in line:
                k, _, v = line.partition("=")
                kv[k.strip()] = v.strip()
        try:
            counts = {
                "cores": int(kv.get("CORES", "0")),
                "load1": float(kv.get("LOAD", "inf") or "inf"),
                "slot_containers": int(kv.get("SLOT", "0").split()[0] or 0),
                "slot_listeners": int(kv.get("LISTEN", "0").split()[0] or 0),
            }
        except ValueError:
            return cls(error=f"unparseable probe: {out[:200]!r}")
        projects = {}
        for item in kv.get("PROJECTS", "").split(","):
            if ":" in item:
                name, _, count = item.partition(":")
                projects[name or "(none)"] = int(count)
        lease: dict[str, str] | None = None
        if kv.get("LEASE"):
            try:
                lease = json.loads(kv["LEASE"])
            except json.JSONDecodeError:
                lease = {"holder": "?", "until": "unparseable"}
        listening = (
            frozenset(int(p) for p in kv["LISTENING"].split(",") if p.strip().isdigit())
            if "LISTENING" in kv
            else None
        )
        return cls(other_projects=projects, lease=lease, listening=listening, **counts)


class ModelPreprPoolJudgement(BaseModel):
    """Why a host is busy (no reasons: it may take the run), and where its slot goes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reasons: tuple[str, ...] = ()
    port_offset: int = 0
    positive_control: str = ""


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


def _parse_ts(value: str) -> dt.datetime | None:
    try:
        return dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
