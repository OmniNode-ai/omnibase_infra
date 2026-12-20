# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Detect installed units that no longer match their tracked source (OMN-20037).

A tracked unit's PATH was fixed while its installed copy stayed stale, leaving
the agent failing every job for roughly two days. Report that gap explicitly;
self-update may repair only the agent's own plain-file unit at a job boundary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

INDETERMINATE_REASON = "no unit-drift provider is configured"


class EnumUnitStatus(StrEnum):
    """Observed relationship between a declared unit and its installed copy."""

    OK = "OK"
    DRIFT = "DRIFT"
    # Installed bytes equal the digest recorded for a unit only the prod gate may change.
    PINNED_PROD = "PINNED_PROD"
    MISSING = "MISSING"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class ModelUnitEntry(BaseModel):
    """One host-scoped unit and its source of expected bytes."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    name: str
    tracked: str
    installed: str
    hosts: list[str]
    # Committed repair entry point, relative to the repository root.
    installer: str | None = None
    installer_args: list[str] = Field(default_factory=list)
    render_script: str | None = None
    render_args: list[str] = Field(default_factory=list)
    # An installer that writes the registry root over this Environment= default.
    render_registry_root_env: str | None = None
    # A deliberate pin: only the prod gate may change the installed copy, whose
    # full sha256 is recorded here. Bytes equal to it are not drift.
    pinned: str | None = Field(default=None, pattern=r"^prod$")
    pinned_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @field_validator("tracked", "render_script", "installer")
    @classmethod
    def repo_relative(cls, value: str | None) -> str | None:
        """Keep declared sources relative to the repository root."""
        if value is not None and (
            not value or Path(value).is_absolute() or ".." in Path(value).parts
        ):
            raise ValueError("source paths must be repo-root-relative")
        return value

    @model_validator(mode="after")
    def one_renderer(self) -> ModelUnitEntry:
        """One renderer at most; a pin and its sha256 are declared together."""
        if (self.pinned is None) != (self.pinned_sha256 is None):
            raise ValueError("pinned and pinned_sha256 are declared together")
        if self.render_script is not None and self.render_registry_root_env is not None:
            raise ValueError("render_script and render_registry_root_env are exclusive")
        return self


class ModelUnitResult(BaseModel):
    """A read-only observation; absent hashes mean no bytes were read."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    status: EnumUnitStatus
    installed_path: Path
    tracked_sha256: str | None = None
    installed_sha256: str | None = None
    repair: str | None = None


class _ModelManifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    units: list[ModelUnitEntry]


def load_manifest(path: Path) -> list[ModelUnitEntry]:
    """Validate the whole manifest, including its top-level keys."""
    return _ModelManifest.model_validate(yaml.safe_load(path.read_text())).units


def _hostname(hostname: str) -> str:
    return hostname.lower().removesuffix(".local")


def _registry_root() -> str:
    registry_root = os.environ.get("UNIT_DRIFT_REGISTRY_ROOT", "")
    if not registry_root or not Path(registry_root).is_absolute():
        raise ValueError(
            "registry-bound installed paths require absolute UNIT_DRIFT_REGISTRY_ROOT"
        )
    return registry_root


def _render_registry_root(tracked: bytes, variable: str) -> bytes:
    """Write the registry root over the variable's default, escaped as its installer does."""
    default = re.search(
        rb'^Environment="' + re.escape(variable.encode()) + rb'=([^"]+)"$',
        tracked,
        re.MULTILINE,
    )
    if default is None:
        raise ValueError(f"tracked unit declares no {variable} default to render")
    escaped = (
        _registry_root().replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%")
    )
    return tracked.replace(default.group(1), escaped.encode())


def _installed_path(
    entry: ModelUnitEntry, home: Path, *, resolve_registry: bool = True
) -> Path:
    installed = Path(entry.installed)
    if installed.parts[:1] == ("~",):
        return home.joinpath(*installed.parts[1:])
    if entry.installed.startswith("{registry_root}/") and resolve_registry:
        return Path(_registry_root()) / entry.installed.removeprefix("{registry_root}/")
    return Path(entry.installed)


def _tracked_bytes(entry: ModelUnitEntry, repo_root: Path, home: Path) -> bytes:
    if entry.render_script is None:
        tracked = (repo_root / entry.tracked).read_bytes()
        if entry.render_registry_root_env is None:
            return tracked
        return _render_registry_root(tracked, entry.render_registry_root_env)
    return subprocess.run(
        [
            "bash",
            str(repo_root / entry.render_script),
            *(arg.replace("{home}", str(home)) for arg in entry.render_args),
        ],
        env={**os.environ, "HOME": str(home)},
        capture_output=True,
        check=True,
        timeout=30,
    ).stdout


def check_units(
    entries: Sequence[ModelUnitEntry],
    *,
    repo_root: Path,
    hostname: str,
    home: Path,
    overrides: Mapping[str, Path] | None = None,
) -> list[ModelUnitResult]:
    """Compare raw bytes on this host without modifying either copy."""
    results: list[ModelUnitResult] = []
    for entry in entries:
        repair = entry.installer and shlex.join(
            ["bash", entry.installer, *entry.installer_args]
        )
        applicable = _hostname(hostname) in {_hostname(host) for host in entry.hosts}
        installed = (overrides or {}).get(entry.name)
        if installed is None:
            installed = _installed_path(entry, home, resolve_registry=applicable)
        if not applicable:
            results.append(
                ModelUnitResult(
                    name=entry.name,
                    status=EnumUnitStatus.NOT_APPLICABLE,
                    installed_path=installed,
                    repair=repair,
                )
            )
            continue
        tracked = _tracked_bytes(entry, repo_root, home)
        try:
            actual = installed.read_bytes()
        except FileNotFoundError:
            actual = None
        digest = None if actual is None else hashlib.sha256(actual).hexdigest()
        status = (
            EnumUnitStatus.MISSING
            if actual is None
            else EnumUnitStatus.OK
            if actual == tracked
            else EnumUnitStatus.PINNED_PROD
            if digest == entry.pinned_sha256
            else EnumUnitStatus.DRIFT
        )
        results.append(
            ModelUnitResult(
                name=entry.name,
                status=status,
                installed_path=installed,
                repair=repair,
                tracked_sha256=hashlib.sha256(tracked).hexdigest()[:12],
                installed_sha256=digest and digest[:12],
            )
        )
    return results


def has_drift(results: Sequence[ModelUnitResult]) -> bool:
    """Missing declared units are drift too; a unit at its prod pin is not."""
    return any(
        result.status in (EnumUnitStatus.DRIFT, EnumUnitStatus.MISSING)
        for result in results
    )


def own_unit_name_from_cgroup(text: str) -> str | None:
    """Read the innermost service from the unified cgroup membership."""
    for line in text.splitlines():
        if line.startswith("0::"):
            return next(
                (
                    part
                    for part in reversed(line[3:].split("/"))
                    if part.endswith(".service")
                ),
                None,
            )
    return None


def sync_own_unit(
    entries: Sequence[ModelUnitEntry],
    *,
    unit_name: str | None,
    repo_root: Path,
    hostname: str,
    home: Path,
    runner: Callable[[list[str]], int],
    stamp: str,
    store_check: Callable[[str, Path], None],
) -> bool:
    """Back up and replace our drifting unit, then reload; ``store_check`` refuses absent store names first (OMN-27842)."""
    entry = next((entry for entry in entries if entry.name == unit_name), None)
    if entry is None:
        return False
    result = check_units([entry], repo_root=repo_root, hostname=hostname, home=home)[0]
    if result.status is not EnumUnitStatus.DRIFT:
        return False
    if entry.render_script is not None:
        raise ValueError("render entries cannot be installed by sync_own_unit")
    tracked = _tracked_bytes(entry, repo_root, home)
    store_check(tracked.decode(), home)
    installed = result.installed_path
    shutil.copy2(installed, f"{installed}.bak-unit-drift-{stamp}")
    with tempfile.NamedTemporaryFile(
        dir=installed.parent, prefix=f".{installed.name}.", delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(tracked)
            handle.flush()
            shutil.copymode(installed, temporary)
            os.replace(temporary, installed)  # noqa: PTH105 -- explicit atomic replacement
        finally:
            temporary.unlink(missing_ok=True)
    if runner(["systemctl", "--user", "daemon-reload"]) != 0:
        raise RuntimeError("systemctl --user daemon-reload failed")
    return True


def report(results: Sequence[ModelUnitResult], hostname: str) -> dict[str, object]:
    """Return a JSON-serializable observation, including non-applicable entries."""
    return {
        "hostname": hostname,
        "drift": has_drift(results),
        "units": [result.model_dump(mode="json") for result in results],
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Report drift for the manifest; a missing installed file also exits one."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--hostname", default=socket.gethostname())
    parser.add_argument("--home", type=Path, default=Path.home())
    parser.add_argument("--installed-override", action="append", default=[])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    overrides: dict[str, Path] = {}
    for override in args.installed_override:
        name, separator, path = override.partition("=")
        if not separator or not name or not path:
            parser.error("--installed-override must be NAME=PATH")
        overrides[name] = Path(path)
    results = check_units(
        load_manifest(args.manifest),
        repo_root=args.repo_root,
        hostname=args.hostname,
        home=args.home,
        overrides=overrides,
    )
    if args.json:
        print(json.dumps(report(results, args.hostname)))
    else:
        for result in results:
            repair = (
                f" repair={result.repair}"
                if result.status in (EnumUnitStatus.DRIFT, EnumUnitStatus.MISSING)
                and result.repair
                else ""
            )
            print(
                f"UNIT-DRIFT {result.status.value} {result.name} "
                f"installed={result.installed_path}{repair}"
            )
        counts = {
            status: sum(r.status == status for r in results)
            for status in EnumUnitStatus
        }
        print(
            f"UNIT-DRIFT-SUMMARY drift={counts[EnumUnitStatus.DRIFT]} "
            f"missing={counts[EnumUnitStatus.MISSING]} ok={counts[EnumUnitStatus.OK]} "
            f"pinned_prod={counts[EnumUnitStatus.PINNED_PROD]}"
        )
    return int(has_drift(results))


if __name__ == "__main__":
    raise SystemExit(main())
