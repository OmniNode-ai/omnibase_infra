# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""What one pool host's probe reported and how it is judged (OMN-19998)."""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.models.prepr_pool.model_prepr_pool_judgement import (
    ModelPreprPoolJudgement,
)
from omnibase_infra.models.prepr_pool.model_prepr_pool_member import (
    ModelPreprPoolMember,
)
from omnibase_infra.models.prepr_pool.model_prepr_pool_placement import (
    AUTO_POSITIVE_CONTROL,
    ModelPreprPoolPlacement,
)
from omnibase_infra.models.prepr_pool.model_prepr_pool_pressure_bars import (
    ModelPreprPoolPressureBars,
)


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
    # Linux pressure stall, "some" avg60 percent; None where the host has no such file
    cpu_pressure: float | None = None
    io_pressure: float | None = None
    # the free port blocks a slot may move to (OMN-19998); set by the caller
    offsets: tuple[int, ...] = ()

    @property
    def load_ratio(self) -> float:
        return self.load1 / self.cores if self.cores else float("inf")

    def overload(self, max_load_ratio: float, bars: ModelPreprPoolPressureBars) -> str:
        """Why the host is too loaded to start a proof on, or '' (OMN-18893).

        With both pressure bars given and both pressures read, they decide and the
        load average refuses nothing: it counts runnable tasks and tasks blocked on
        a disk alike, so a load bar of one per core refused hosts whose other work
        is admitted by pressure, and took one whose disk was stalled. Otherwise the
        pool table's load bar decides.
        """
        if (
            bars.cpu is None
            or bars.io is None
            or self.cpu_pressure is None
            or self.io_pressure is None
        ):
            if self.load_ratio > max_load_ratio:
                return f"ratio {self.load_ratio:.2f} > {max_load_ratio}"
            return ""
        reads = (
            ("CPU", self.cpu_pressure, bars.cpu),
            ("IO", self.io_pressure, bars.io),
        )
        return ", ".join(
            f"{name} pressure {have:.1f}% > {bar:g}%"
            for name, have, bar in reads
            if have > bar
        )

    def load_verdict(
        self, max_load_ratio: float, bars: ModelPreprPoolPressureBars
    ) -> tuple[str, str]:
        """FREE or OVERLOADED, and the reading that says so."""
        load = f"load {self.load1:.1f} on {self.cores} cores"
        why = self.overload(max_load_ratio, bars)
        return ("OVERLOADED", f"{load} ({why})") if why else ("FREE", load)

    def reading(self) -> dict[str, object]:
        """What the probe measured, for ``status --json``."""
        return {
            "cores": self.cores,
            "load1": self.load1,
            "cpu_pressure": self.cpu_pressure,
            "io_pressure": self.io_pressure,
            "running_projects": self.other_projects,
        }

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
        some_avg60 = "sed -n 's/^some .*avg60=\\([0-9.]*\\).*/\\1/p' /proc/pressure"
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
            f"echo CPUPSI=$({some_avg60}/cpu 2>/dev/null); "
            f"echo IOPSI=$({some_avg60}/io 2>/dev/null); "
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
            pressures = {
                field: float(kv[key]) if kv.get(key) else None
                for field, key in (("cpu_pressure", "CPUPSI"), ("io_pressure", "IOPSI"))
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
        return cls(
            other_projects=projects,
            lease=lease,
            listening=listening,
            **counts,
            **pressures,
        )


def _parse_ts(value: str) -> dt.datetime | None:
    try:
        return dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
