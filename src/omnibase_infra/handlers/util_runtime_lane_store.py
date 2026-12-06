# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Read the lane environment overlay and bootstrap the stability lane store."""

from __future__ import annotations

import json
import shlex
import subprocess
from collections.abc import Callable, Mapping
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import cast
from uuid import UUID

import yaml

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env
from omnibase_spi.protocols.services import ProtocolSecretStore

FragmentParser = Callable[..., dict[str, str]]

_STORE_ENV = (
    "STABILITY_TEST_SASL_STORE_HOST",
    "STABILITY_TEST_SASL_STORE_PROJECT_ID",
    "STABILITY_TEST_SASL_STORE_ENVIRONMENT",
    "STABILITY_TEST_SASL_STORE_PATH",
)
#: The lane id is the prefix every store-location name carries, spelled as a lane id
#: (``<LANE>_SASL_STORE_HOST`` names the ``<lane>`` lane), so no second copy of it lives here.
STORE_LANE_ID = _STORE_ENV[0].removesuffix("_SASL_STORE_HOST").lower().replace("_", "-")
_IDENTITY_ENV = ("INFISICAL_CLIENT_ID", "INFISICAL_CLIENT_SECRET")


class OverlayHomeLaneEnvError(RuntimeError):
    """The overlay home's runtime_lane_env overlay cannot be applied as written."""


def overlay_home_lane_env_declaration(contract: Traversable) -> Mapping[str, object]:
    """Read the clone variable, ref, overlay path and timeout from the node contract."""
    config = yaml.safe_load(contract.read_text(encoding="utf-8"))["config"]
    declared: Mapping[str, object] = config["overlay_home_lane_env"]
    return declared


def overlay_home_clone(
    environ: Mapping[str, str], declared: Mapping[str, object]
) -> Path | None:
    """The overlay home's clone the unit names, or ``None`` when it names none."""
    clone_env = str(declared["clone_env"])
    raw = environ.get(clone_env, "").strip()
    if not raw:
        return None
    clone = Path(raw)
    if not clone.is_absolute():
        raise OverlayHomeLaneEnvError(
            f"{clone_env} must name an absolute path, got a relative one"
        )
    return clone


def _document_problems(raw: object) -> list[str]:
    """Why ``raw`` is not a runtime_lane_env document, as field-named reasons."""
    if not isinstance(raw, dict):
        return ["<document>: must be a mapping"]
    problems = [
        f"{key}: not a field"
        for key in sorted(set(raw) - {"schema_version", "lanes"}, key=str)
    ]
    if not isinstance(raw.get("schema_version"), str):
        problems.append("schema_version: must be a string")
    lanes = raw.get("lanes")
    if not isinstance(lanes, dict) or not lanes:
        return [*problems, "lanes: must be a non-empty mapping"]
    for lane, entry in lanes.items():
        if not isinstance(lane, str) or not isinstance(entry, dict):
            problems.append(f"lanes.{lane}: must be a mapping under a string lane id")
            continue
        problems += [
            f"lanes.{lane}.{key}: not a field"
            for key in sorted(set(entry) - {"description", "env"}, key=str)
        ]
        env = entry.get("env")
        if not isinstance(env, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in env.items()
        ):
            problems.append(
                f"lanes.{lane}.env: must be a mapping of strings to strings"
            )
        if not isinstance(entry.get("description", ""), str):
            problems.append(f"lanes.{lane}.description: must be a string")
    return problems


def parse_overlay_home_lane_env(
    text: str, *, lane_id: str, source: str, parse_fragment: FragmentParser
) -> dict[str, str]:
    """``lane_id``'s env from the overlay's text, or nothing for a lane it omits.

    The document is validated whole, so a stray key anywhere refuses; the lane's own env
    then goes through ``parse_fragment``.
    """
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise OverlayHomeLaneEnvError(f"{source}: not YAML: {exc}") from exc
    problems = _document_problems(raw)
    if problems:
        raise OverlayHomeLaneEnvError(
            f"{source}: invalid overlay ({'; '.join(problems)})"
        )
    lane = raw["lanes"].get(lane_id)
    # The version is checked for a lane the overlay omits too: an unreadable document is not an empty one.
    fragment = {
        "schema_version": raw["schema_version"],
        "lane_id": lane_id,
        "description": (lane or {}).get("description", ""),
        "env": (lane or {}).get("env", {}),
    }
    env = parse_fragment(json.dumps(fragment), lane_id=lane_id, source=source)
    return env if lane is not None else {}


def read_overlay_home_lane_env(
    clone: Path,
    lane_id: str,
    *,
    declared: Mapping[str, object],
    parse_fragment: FragmentParser,
) -> dict[str, str]:
    """``lane_id``'s env from the overlay home ``clone`` at the declared ref; empty when it holds none.

    An absent overlay file at the ref, or a lane the overlay omits, changes nothing. A clone
    that is missing, is not a git clone, or holds no ``ref`` refuses, because the unit named it.
    """
    ref = str(declared["ref"])
    relpath = str(declared["overlay_path"])
    if not clone.is_dir():
        raise OverlayHomeLaneEnvError(
            f"{declared['clone_env']} names {clone}, which is not a directory"
        )

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(clone), *args],
            capture_output=True,
            text=True,
            check=False,
            timeout=int(str(declared["read_timeout_seconds"])),
            env=scrub_git_location_env(),
        )

    if git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}").returncode != 0:
        raise OverlayHomeLaneEnvError(
            f"{clone} holds no {ref}; the overlay home's runtime_lane_env overlay cannot be "
            "read, and a clone that cannot be read is not the same as an overlay that holds nothing"
        )
    if git("cat-file", "-e", f"{ref}:{relpath}").returncode != 0:
        return {}
    shown = git("show", f"{ref}:{relpath}")
    if shown.returncode != 0:
        raise OverlayHomeLaneEnvError(
            f"git show {ref}:{relpath} in {clone} exited "
            f"{shown.returncode}: {shown.stderr.strip()[:240]}"
        )
    return parse_overlay_home_lane_env(
        shown.stdout,
        lane_id=lane_id,
        source=f"{clone}@{ref}:{relpath}",
        parse_fragment=parse_fragment,
    )


def parse_dotenv(text: str) -> dict[str, str]:
    """``NAME=VALUE`` lines of an operator env file (``export`` and quotes tolerated)."""
    parsed: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip().removeprefix("export ").strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        parts = shlex.split(value, comments=True)
        parsed[name.strip()] = parts[0] if parts else ""
    return parsed


def build_store(operator_env: dict[str, str]) -> ProtocolSecretStore:
    """The Infisical-backed store, addressed and authenticated from the operator env file.

    Refuses by name when an address or identity value is missing; never echoes a value.
    """
    from pydantic import SecretStr

    from omnibase_infra.adapters._internal.adapter_infisical import AdapterInfisical
    from omnibase_infra.adapters.models.model_infisical_config import (
        ModelInfisicalAdapterConfig,
    )
    from omnibase_infra.secret_stores.infisical_secret_store import (
        InfisicalSecretStore,
    )

    needed = (*_STORE_ENV, *_IDENTITY_ENV)
    missing = [name for name in needed if not operator_env.get(name, "").strip()]
    if missing:
        raise RuntimeError(f"operator env lacks: {', '.join(missing)}")
    config = ModelInfisicalAdapterConfig(
        host=operator_env["STABILITY_TEST_SASL_STORE_HOST"],
        client_id=SecretStr(operator_env["INFISICAL_CLIENT_ID"]),
        client_secret=SecretStr(operator_env["INFISICAL_CLIENT_SECRET"]),
        project_id=UUID(operator_env["STABILITY_TEST_SASL_STORE_PROJECT_ID"]),
        environment_slug=operator_env["STABILITY_TEST_SASL_STORE_ENVIRONMENT"],
        secret_path=operator_env["STABILITY_TEST_SASL_STORE_PATH"],
    )
    adapter = AdapterInfisical(config)
    adapter.initialize()
    store = InfisicalSecretStore(
        adapter,
        project_id=str(config.project_id),
        environment_slug=config.environment_slug,
        secret_path=config.secret_path,
    )
    # InfisicalSecretStore.close narrows timeout_seconds to float; resolve never calls close.
    return cast("ProtocolSecretStore", store)


def parse_store_location(text: str, *, lane_id: str, source: str) -> dict[str, str]:
    """The store location a lane env document sets; any other key refuses, naming it."""
    env: dict[str, str] = json.loads(text)["env"]
    stray = sorted(set(env) - set(_STORE_ENV))
    if stray:
        raise RuntimeError(
            f"{source}: the {lane_id} lane env may set only {', '.join(_STORE_ENV)}; "
            f"it sets {', '.join(stray)}"
        )
    return env


def stability_store_location(
    environ: Mapping[str, str], *, declared: Mapping[str, object]
) -> dict[str, str]:
    """Read the stability store address from the declared overlay-home revision."""
    clone = overlay_home_clone(environ, declared)
    if clone is None:
        return {}
    return read_overlay_home_lane_env(
        clone,
        STORE_LANE_ID,
        declared=declared,
        parse_fragment=parse_store_location,
    )
