# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Installer effects for retiring one declared host user unit and dropping it from the manifest (OMN-24239)."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shlex
import tempfile
from pathlib import Path
from typing import cast

import yaml
from pydantic import TypeAdapter, ValidationError

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.models.model_host_unit_retire_request import (
    ModelHostUnitRetireRequest,
)
from omnibase_infra.models.model_host_unit_retire_result import (
    ModelHostUnitRetireResult,
)
from omnibase_infra.models.model_host_unit_retired import ModelHostUnitRetired

_LOG = logging.getLogger(__name__)
_COMMAND_LIMIT_SECONDS = 30
_REMOVE_LIMIT_SECONDS = 180
_RETIRED_ROWS = TypeAdapter(list[ModelHostUnitRetired])
_BLOCK_START = re.compile(r"^  - name: (\S+)\s*$")
_HOST_ITEM = re.compile(r"^      - (\S+)\s*$")
_USER_MANAGER = (
    'export XDG_RUNTIME_DIR="/run/user/$(id -u)"; dir="$HOME/.config/systemd/user"; '
)


class HostUnitRetireError(Exception):
    """An installer refusal safe to show without subprocess output."""


def _host_key(hostname: str) -> str:
    return hostname.strip().lower().removesuffix(".local")


def _stem(unit_name: str) -> str:
    return unit_name.rsplit(".", 1)[0]


class HandlerHostUnitRetire:
    """Retire the declared service and timer of one unit stem on one host, then drop them from the manifest."""

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.EFFECT

    async def handle(
        self, request: ModelHostUnitRetireRequest
    ) -> ModelHostUnitRetireResult:
        host_name = ""
        planned: tuple[str, ...] = ()
        try:
            declared = self._declared(request)
            host_name = _host_key(await self._hostname(request))
            planned = self._planned(request, declared, host_name)
            present = await self._present(request, planned)
            if request.dry_run:
                _LOG.info(
                    "[DRY RUN] %s on %s: would retire %s; installed now: %s",
                    request.unit,
                    host_name,
                    ", ".join(planned),
                    ", ".join(present) or "none",
                )
                return ModelHostUnitRetireResult(
                    success=True,
                    host_name=host_name,
                    planned=planned,
                    present=present,
                )
            await self._remove(request, planned)
            still = await self._present(request, planned)
            removed = tuple(name for name in planned if name not in still)
            if still:
                return ModelHostUnitRetireResult(
                    success=False,
                    host_name=host_name,
                    planned=planned,
                    present=still,
                    removed=removed,
                    error_message=f"Read back still present on {host_name}: {', '.join(still)}; the manifest is unchanged.",
                )
            dropped = self._drop_from_manifest(request.manifest, planned, host_name)
            return ModelHostUnitRetireResult(
                success=True,
                host_name=host_name,
                planned=planned,
                removed=removed,
                manifest_dropped=dropped,
            )
        except HostUnitRetireError as exc:
            return ModelHostUnitRetireResult(
                success=False,
                host_name=host_name,
                planned=planned,
                error_message=str(exc),
            )
        except TimeoutError:
            return ModelHostUnitRetireResult(
                success=False,
                host_name=host_name,
                planned=planned,
                error_message=f"Installer command timed out on {request.host}.",
            )

    @staticmethod
    def _declared(request: ModelHostUnitRetireRequest) -> list[ModelHostUnitRetired]:
        """The retired rows of the stem for the named host, refusing before any host read when there are none."""
        try:
            rows = _RETIRED_ROWS.validate_python(
                yaml.safe_load(request.retired.read_text(encoding="utf-8"))["retired"]
            )
        except (OSError, yaml.YAMLError, KeyError, TypeError, ValidationError) as exc:
            raise HostUnitRetireError(
                "Could not read the retired unit declaration."
            ) from exc
        mine = [
            row
            for row in rows
            if _stem(row.name) == request.unit and request.host in row.hosts
        ]
        if not mine:
            raise HostUnitRetireError(
                f"{request.unit} is not declared retired for {request.host} in the retired unit declaration."
            )
        return mine

    def _planned(
        self,
        request: ModelHostUnitRetireRequest,
        declared: list[ModelHostUnitRetired],
        host_name: str,
    ) -> tuple[str, ...]:
        """The declared names, timer first, once the manifest declares no other unit of the stem live on the host."""
        names = {row.name for row in declared}
        try:
            units = yaml.safe_load(request.manifest.read_text(encoding="utf-8"))[
                "units"
            ]
            live = {
                str(unit["name"])
                for unit in units
                if _stem(str(unit["name"])) == request.unit
                and host_name in map(_host_key, unit["hosts"])
            }
        except (OSError, yaml.YAMLError, KeyError, TypeError) as exc:
            raise HostUnitRetireError("Could not read the unit manifest.") from exc
        undeclared = sorted(live - names)
        if undeclared:
            raise HostUnitRetireError(
                f"{', '.join(undeclared)} is declared live for {host_name} and not declared retired; nothing is removed."
            )
        return tuple(
            sorted(names, key=lambda name: (not name.endswith(".timer"), name))
        )

    @staticmethod
    async def _command(
        *argv: str, timeout: int = _COMMAND_LIMIT_SECONDS
    ) -> tuple[int, str]:
        process = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, _ = await asyncio.wait_for(process.communicate(), timeout=timeout)
        except (TimeoutError, asyncio.CancelledError):
            if process.returncode is None:
                process.kill()
            await process.wait()
            raise
        return cast("int", process.returncode), stdout.decode(errors="replace").strip()

    async def _remote(
        self, host: str, script: str, *, timeout: int = _COMMAND_LIMIT_SECONDS
    ) -> tuple[int, str]:
        return await self._command(
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "--",
            host,
            "exec bash -c " + shlex.quote(script),
            timeout=timeout,
        )

    async def _hostname(self, request: ModelHostUnitRetireRequest) -> str:
        try:
            rc, name = await self._remote(request.host, "hostname")
        except OSError as exc:
            raise HostUnitRetireError(
                f"Could not reach {request.host}: {type(exc).__name__}."
            ) from exc
        if rc or not name:
            raise HostUnitRetireError(
                f"Could not read the host name of {request.host} (exit {rc})."
            )
        return name

    async def _present(
        self, request: ModelHostUnitRetireRequest, names: tuple[str, ...]
    ) -> tuple[str, ...]:
        """The names whose file exists or whose unit the user manager still has loaded. Unreadable is present."""
        quoted = " ".join(shlex.quote(name) for name in names)
        script = (
            _USER_MANAGER
            + f"for name in {quoted}; do "
            + 'state=$(systemctl --user show -p LoadState --value "$name" 2>/dev/null || true); '
            + 'if [ ! -e "$dir/$name" ] && [ "$state" = not-found ]; then echo "$name gone"; '
            + 'else echo "$name present"; fi; done'
        )
        try:
            rc, output = await self._remote(request.host, script)
        except OSError as exc:
            raise HostUnitRetireError(
                f"Could not read the units on {request.host}: {type(exc).__name__}."
            ) from exc
        if rc:
            raise HostUnitRetireError(
                f"Could not read the units on {request.host} (exit {rc})."
            )
        gone = {
            fields[0]
            for fields in (line.split() for line in output.splitlines())
            if len(fields) == 2 and fields[1] == "gone"
        }
        return tuple(name for name in names if name not in gone)

    async def _remove(
        self, request: ModelHostUnitRetireRequest, names: tuple[str, ...]
    ) -> None:
        """Stop and disable each unit (timer first), delete its file and wants links, reload, clear the failed state."""
        lines = [_USER_MANAGER]
        for name in names:
            quoted = shlex.quote(name)
            lines.append(f"systemctl --user stop {quoted} || true")
            lines.append(f"systemctl --user disable {quoted} || true")
        for name in names:
            quoted = shlex.quote(name)
            lines.append(f'rm -f "$dir"/{quoted} "$dir"/*.wants/{quoted}')
        lines.append("systemctl --user daemon-reload")
        for name in names:
            lines.append(f"systemctl --user reset-failed {shlex.quote(name)} || true")
        try:
            rc, _ = await self._remote(
                request.host, "\n".join(lines), timeout=_REMOVE_LIMIT_SECONDS
            )
        except OSError as exc:
            raise HostUnitRetireError(
                f"HALT: lost the remove readback on {request.host}: {type(exc).__name__}."
            ) from exc
        if rc:
            raise HostUnitRetireError(
                f"HALT: removing {request.unit} failed on {request.host} (exit {rc}); the manifest is unchanged."
            )

    @staticmethod
    def _drop_from_manifest(
        manifest: Path, names: tuple[str, ...], host_name: str
    ) -> tuple[str, ...]:
        """Remove the host from each named unit entry, and the entry itself when no host is left; text edit keeps comments."""
        try:
            lines = manifest.read_text(encoding="utf-8").splitlines(keepends=True)
        except OSError as exc:
            raise HostUnitRetireError("Could not read the unit manifest.") from exc
        out: list[str] = []
        dropped: list[str] = []
        index = 0
        while index < len(lines):
            start = _BLOCK_START.match(lines[index])
            if start is None or start.group(1) not in names:
                out.append(lines[index])
                index += 1
                continue
            end = index + 1
            while end < len(lines) and (
                lines[end].startswith("    ") or not lines[end].strip()
            ):
                end += 1
            # Blank lines after the last field belong to the gap before the next entry.
            while end > index + 1 and not lines[end - 1].strip():
                end -= 1
            block = lines[index:end]
            hosts = [
                (position, match.group(1))
                for position, line in enumerate(block)
                if (match := _HOST_ITEM.match(line))
            ]
            mine = [
                position for position, name in hosts if _host_key(name) == host_name
            ]
            if not mine:
                out.extend(block)
            else:
                dropped.append(start.group(1))
                if len(hosts) > len(mine):
                    out.extend(
                        line
                        for position, line in enumerate(block)
                        if position not in mine
                    )
            index = end
        if dropped:
            handle, temporary = tempfile.mkstemp(
                dir=manifest.parent, prefix=f".{manifest.name}."
            )
            try:
                with os.fdopen(handle, "w", encoding="utf-8") as stream:
                    stream.write("".join(out))
                Path(temporary).chmod(manifest.stat().st_mode & 0o777)
                Path(temporary).replace(manifest)
            except OSError as exc:
                Path(temporary).unlink(missing_ok=True)
                raise HostUnitRetireError("Could not write the unit manifest.") from exc
        return tuple(dropped)
