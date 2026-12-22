# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""How a slot teardown reaches the shared servers its slot was given (OMN-18896).

A slot borrows the dev lane's broker, Valkey and database, and reaches each by
its service name on one external network. The teardown used to look for a
container carrying the compose service label instead. On 2026-12-19 the broker
and the database left the host; what stayed is a bridge container per server
that answers the same name and carries no such label, so the teardown read
nothing and refused two abandoned slots once a minute for three days.

Standard library only: the installed reaper loads this file by path from its
snapshot, under the host's own interpreter.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from typing import Final, NamedTuple

BROKER_SERVICE: Final = "redpanda"
VALKEY_SERVICE: Final = "valkey"
POSTGRES_SERVICE: Final = "postgres"
#: The dev lane's compose project.
DEV_PROJECT: Final = "omnibase-infra"
#: The external network every slot joins (docker-compose.prepr.yml).
SLOT_NETWORK: Final = "omnibase-infra-network"

#: What each server's own client needs from the environment, by name only.
CLIENT_ENV: Final[dict[str, tuple[str, ...]]] = {
    BROKER_SERVICE: ("RPK_USER", "RPK_PASS", "RPK_SASL_MECHANISM"),
    VALKEY_SERVICE: ("REDISCLI_AUTH",),
    POSTGRES_SERVICE: ("PGPASSWORD",),
}
#: The client of a server that has no container of its own here: a one-off
#: container on SLOT_NETWORK, at the image docker-compose.infra.yml runs.
CLIENT_IMAGES: Final[dict[str, str]] = {
    BROKER_SERVICE: "redpandadata/redpanda:v25.3.18",
    VALKEY_SERVICE: "valkey/valkey:8.0-alpine",
    POSTGRES_SERVICE: "postgres:16-alpine",
}
CLIENT_TARGET: Final[dict[str, tuple[str, ...]]] = {
    BROKER_SERVICE: (
        "-X",
        f"brokers={BROKER_SERVICE}:9092",
        "-X",
        f"admin.hosts={BROKER_SERVICE}:9644",
    ),
    VALKEY_SERVICE: ("-h", VALKEY_SERVICE),
    POSTGRES_SERVICE: ("-h", POSTGRES_SERVICE),
}


def parse_rpk_column(listing: str, column: str) -> list[str]:
    """Read one named column of an rpk table.

    Refuses output with no header row, because an rpk error printed in place
    of a table must not parse as "the slot owns nothing".
    """
    lines = [line for line in listing.splitlines() if line.strip()]
    if not lines or column not in lines[0].split():
        raise ValueError(f"rpk output has no '{column}' header: {listing[:200]!r}")
    index = lines[0].split().index(column)
    names: list[str] = []
    for line in lines[1:]:
        fields = line.split()
        if len(fields) > index:
            names.append(fields[index])
    return names


def select_slot_names(names: Iterable[str], prefixes: Iterable[str]) -> list[str]:
    wanted = tuple(prefixes)
    if not wanted or any(not p or not p.endswith(".") for p in wanted):
        raise ValueError(f"refusing unanchored prefixes {wanted!r}")
    return sorted({n for n in names if n.startswith(wanted)})


def chunks(items: list[str], size: int) -> Iterable[list[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


class SlotRoute(NamedTuple):
    """One shared server: run its client inside it, or reach it by name."""

    container: str
    by_name: bool


class SlotRoutes:
    """Resolve each shared server once per run, and build its client commands.

    ``checked`` runs one command and returns its output, or appends to
    ``errors`` and returns an empty string.
    """

    def __init__(
        self, checked: Callable[[list[str], str], str], errors: list[str]
    ) -> None:
        self._checked = checked
        self._errors = errors
        self._servers: dict[str, SlotRoute | None] = {}
        #: Servers nothing answers for and no container ever ran. A slot could
        #: not have written to one, so its axis is zero by absence; the report
        #: names it rather than print a number nobody read.
        self.absent: set[str] = set()

    def resolve(self, service: str) -> SlotRoute | None:
        if service not in self._servers:
            self._servers[service] = self._find(service)
        return self._servers[service]

    def client(self, service: str, *cmd: str) -> list[str] | None:
        """The argv that runs ``cmd`` against ``service``, or None if unreachable."""
        server = self.resolve(service)
        if server is None:
            return None
        env = [part for name in CLIENT_ENV[service] for part in ("-e", name)]
        if not server.by_name:
            return ["docker", "exec", *env, server.container, *cmd]
        return [
            "docker",
            "run",
            "--rm",
            "--network",
            SLOT_NETWORK,
            *env,
            "--entrypoint",
            cmd[0],
            CLIENT_IMAGES[service],
            *CLIENT_TARGET[service],
            *cmd[1:],
        ]

    def _names(self, argv: list[str], what: str) -> list[str]:
        out = self._checked([*argv, "--format", "{{.Names}}"], what)
        return sorted({line.strip() for line in out.splitlines() if line.strip()})

    def _find(self, service: str) -> SlotRoute | None:
        before = len(self._errors)
        labels = [
            "--filter",
            f"label=com.docker.compose.project={DEV_PROJECT}",
            "--filter",
            f"label=com.docker.compose.service={service}",
        ]
        where = f"in compose project {DEV_PROJECT}"
        names = self._names(
            ["docker", "ps", *labels, "--filter", "status=running"],
            f"resolve {service} {where}",
        )
        by_name = not names
        if by_name:
            names = self._answering(service)
            where = f"answering that name on {SLOT_NETWORK}"
        if len(self._errors) != before:
            return None
        if len(names) == 1:
            return SlotRoute(names[0], by_name)
        if names:
            self._errors.append(
                f"ambiguous running {service} containers {where}: "
                f"{', '.join(names)}; refusing to guess"
            )
            return None
        # Valkey alone may be absent. Every slot writes to the broker and the
        # database, so for those a missing server is always an unread axis, and
        # a Valkey container that exists and does not run is an outage.
        if service == VALKEY_SERVICE:
            known = self._names(
                ["docker", "ps", "-a", *labels], f"list every {service} container"
            )
            if len(self._errors) == before and not known:
                self.absent.add(service)
                return None
        self._errors.append(
            f"no running {service} container in compose project {DEV_PROJECT}, "
            f"and nothing answers '{service}' on {SLOT_NETWORK}"
        )
        return None

    def _answering(self, service: str) -> list[str]:
        """The running containers that answer ``service`` on SLOT_NETWORK."""
        members = self._names(
            [
                "docker",
                "ps",
                "--filter",
                f"network={SLOT_NETWORK}",
                "--filter",
                "status=running",
            ],
            f"list containers on {SLOT_NETWORK}",
        )
        if not members:
            return []
        out = self._checked(
            [
                "docker",
                "inspect",
                "--format",
                '{{.Name}} {{json (index .NetworkSettings.Networks "'
                + SLOT_NETWORK
                + '").Aliases}}',
                *members,
            ],
            f"read the names on {SLOT_NETWORK}",
        )
        found: list[str] = []
        for line in out.splitlines():
            name, _, aliases = line.strip().partition(" ")
            if service in (json.loads(aliases or "null") or []):
                found.append(name.lstrip("/"))
        return sorted(found)


__all__: list[str] = [
    "BROKER_SERVICE",
    "CLIENT_ENV",
    "CLIENT_IMAGES",
    "CLIENT_TARGET",
    "DEV_PROJECT",
    "POSTGRES_SERVICE",
    "SLOT_NETWORK",
    "VALKEY_SERVICE",
    "SlotRoute",
    "SlotRoutes",
    "chunks",
    "parse_rpk_column",
    "select_slot_names",
]
