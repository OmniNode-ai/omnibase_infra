# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27559: refuse a compose memory limit below the service's declared need.

A key of the needs file is a service name or an ``fnmatch`` pattern over it (the public-repo hygiene gate refuses two host names).
"""

from __future__ import annotations

import fnmatch
import re
from pathlib import Path

import yaml

from omnibase_infra.models.model_runner_memory_policy import ModelRunnerMemoryPolicy

_SIZE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kmgtp]?)i?b?\s*$", re.IGNORECASE)
_UNIT = {"": 1, "k": 1 << 10, "m": 1 << 20, "g": 1 << 30, "t": 1 << 40, "p": 1 << 50}
_INTERPOLATED = re.compile(r"^\$\{(\w+)(?::[-?][^}]*)?\}(.*)$")
_DEFAULT = re.compile(r"^\$\{\w+:-([^}]*)\}(.*)$")


class MemoryNeedError(AssertionError):
    """A memory limit that is below, or cannot be judged against, a declared need."""


def to_bytes(value: object) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    match = _SIZE.match(str(value))
    if match is None:
        raise MemoryNeedError(f"unparseable memory value: {value!r}")
    return int(float(match[1]) * _UNIT[match[2].lower()])


def family(service: str) -> str:
    head, _, tail = service.rpartition("-")
    return head if head and tail.isdigit() else service


def load_needs(path: Path) -> dict[str, int]:
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {
        name: int(entry["need_mib"]) << 20
        for name, entry in document["services"].items()
    }


def check_memory_limit(service: str, limit: object, needs: dict[str, int]) -> None:
    key = next(
        (
            name
            for candidate in (service, family(service))
            for name in needs
            if name == candidate or fnmatch.fnmatchcase(candidate, name)
        ),
        None,
    )
    if key is None:
        raise MemoryNeedError(
            f"{service}: memory limit {limit!r} but no declared need; add it to "
            "config/service_memory_needs.yaml"
        )
    if to_bytes(limit) < needs[key]:
        raise MemoryNeedError(
            f"{service}: memory limit {limit!r} ({to_bytes(limit)} bytes) is below the declared "
            f"need of {needs[key]} bytes"
        )


_COMPOSE_TAG = re.compile(r"(?<!!)!(?:override|reset)\b[ \t]*")


def _policy(docker_dir: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in (docker_dir / "runtime-policy.env").read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            name, _, value = line.partition("=")
            values[name.strip()] = value.strip()
    # OMN-28045: the runner pools' limits are contract defaults, rendered into the compose environment.
    return {**values, **ModelRunnerMemoryPolicy.from_contract().defaults()}


def _resolve(raw: str, policy: dict[str, str]) -> str:
    match = _INTERPOLATED.match(raw)
    if match is None:
        return raw
    name, suffix = match[1], match[2]
    if policy.get(name):
        return policy[name] + suffix
    default = _DEFAULT.match(raw)
    if default is None:
        raise MemoryNeedError(
            f"memory limit {raw!r} names {name}, which no policy sets"
        )
    return default[1] + default[2]


def compose_memory_limits(docker_dir: Path) -> list[tuple[str, str, str]]:
    """Every ``(file, service, limit)`` a compose file declares, interpolations resolved."""
    policy = _policy(docker_dir)
    found: list[tuple[str, str, str]] = []
    for path in sorted(docker_dir.glob("docker-compose*.yml")):
        document = yaml.safe_load(_COMPOSE_TAG.sub("", path.read_text())) or {}
        services = document.get("services") or {}
        for name, service in services.items():
            if not isinstance(service, dict):
                continue
            limit = (
                ((service.get("deploy") or {}).get("resources") or {})
                .get("limits", {})
                .get("memory")
            ) or service.get("mem_limit")
            if limit:
                found.append((path.name, name, _resolve(str(limit), policy)))
    return found
