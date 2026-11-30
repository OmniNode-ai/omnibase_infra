# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Render the stability lane's broker SASL passwords from the store (OMN-26789).

The lane overlay compose file reads one fail-closed
``STABILITY_TEST_KAFKA_SASL_PASSWORD_<SERVICE>`` reference per broker client, and the
``redpanda-scram-user`` one-shot creates each SCRAM principal from it. This module is the
declared path that supplies those values at deploy: for each reference in the overlay it
reads the password from the store, generates one when the store lacks it, writes the
generated value to the store, and renders every value into a 0600 env file the refresh
script sources before ``onex-runtime-deploy``. A value is never printed: stdout carries
names only.

Run by ``scripts/runtime_build/refresh_stability_lane.sh`` in the same captured statement
as the LLM endpoint env render: ``runtime_stability_sasl_env.py <compose-file>
<operator-env-file> <plan|execute>``. It prints ``export NAME=value`` lines for the refresh
to source and names only on stderr. In ``plan`` mode it reads and writes nothing: a dry run
creates no credential. The store is addressed by
``STABILITY_TEST_SASL_STORE_HOST``, ``_PROJECT_ID``, ``_ENVIRONMENT`` and ``_PATH``, which the
declared ``runtime_lane_env`` overlay holds under the lane the compose file names (read from the
overlay roots in ``ONEX_SKILL_OVERLAY_ROOTS``, then from the overlay home clone named in
the node contract's ``overlay_home_lane_env`` clone variable); the raw operator
env file is never a source of them.
The store's write identity, a bootstrap secret, is read from ``INFISICAL_CLIENT_ID`` and
``INFISICAL_CLIENT_SECRET`` in the operator env file. Every one is required; none has a
default.
"""

from __future__ import annotations

import asyncio
import os
import re
import secrets
import shlex
import sys
from collections.abc import Sequence
from importlib import resources
from pathlib import Path
from typing import NamedTuple, TextIO, cast
from uuid import UUID

import yaml

from omnibase_spi.protocols.services import ProtocolSecretStore

PASSWORD_VAR_PREFIX = "STABILITY_TEST_KAFKA_SASL_PASSWORD_"
_REFERENCE = re.compile(r"\$\{(" + PASSWORD_VAR_PREFIX + r"[A-Z0-9_]+):\?")
_STORE_ENV = (
    "STABILITY_TEST_SASL_STORE_HOST",
    "STABILITY_TEST_SASL_STORE_PROJECT_ID",
    "STABILITY_TEST_SASL_STORE_ENVIRONMENT",
    "STABILITY_TEST_SASL_STORE_PATH",
)
#: Named, not ``__package__``: the refresh runs this file as a script, where ``__package__`` is empty.
CONTRACT_PACKAGE = "omnibase_infra.nodes.node_setup_local_provision_effect"
COMPOSE_NAME_PREFIX = "docker-compose."
COMPOSE_NAME_SUFFIX = ".yml"
OVERLAY_ID = "runtime_lane_env"
OVERLAY_ROOTS_ENV = "ONEX_SKILL_OVERLAY_ROOTS"
_IDENTITY_ENV = ("INFISICAL_CLIENT_ID", "INFISICAL_CLIENT_SECRET")
_PASSWORD_BYTES = 36


class RenderResult(NamedTuple):
    """Names only: which references were generated and which the store already held."""

    generated: tuple[str, ...]
    reused: tuple[str, ...]


def declared_password_vars(compose_text: str) -> tuple[str, ...]:
    """The distinct password references the overlay declares, sorted."""
    return tuple(sorted(set(_REFERENCE.findall(compose_text))))


def generate_password() -> str:
    return secrets.token_urlsafe(_PASSWORD_BYTES)


async def resolve(
    names: Sequence[str], store: ProtocolSecretStore
) -> tuple[RenderResult, dict[str, str]]:
    """Resolve every name from the store, generating and storing the absent ones.

    A generated value is stored before it is returned. The values are the second element and
    are never part of the :class:`RenderResult`.
    """
    values: dict[str, str] = {}
    generated: list[str] = []
    reused: list[str] = []
    for name in names:
        held = await store.get_secret(name)
        if held:
            values[name] = held
            reused.append(name)
            continue
        fresh = generate_password()
        if not await store.set_secret(name, fresh):
            raise RuntimeError(f"the store refused to write {name}")
        values[name] = fresh
        generated.append(name)
    return RenderResult(tuple(generated), tuple(reused)), values


def shell_exports(values: dict[str, str]) -> str:
    """``export NAME=value`` lines, one per name, shell-quoted."""
    return "".join(f"export {k}={shlex.quote(v)}\n" for k, v in sorted(values.items()))


def summary(result: RenderResult) -> str:
    return (
        f"STABILITY_SASL_RENDERED generated={','.join(result.generated) or '-'} "
        f"reused={','.join(result.reused) or '-'}"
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


def lane_id_of(compose: Path) -> str:
    """The runtime lane id a ``docker-compose.<lane>.yml`` lane overlay file names."""
    name = compose.name
    if not (
        name.startswith(COMPOSE_NAME_PREFIX) and name.endswith(COMPOSE_NAME_SUFFIX)
    ):
        raise RuntimeError(f"{name} is not a lane overlay file name")
    return name[len(COMPOSE_NAME_PREFIX) : -len(COMPOSE_NAME_SUFFIX)]


def _lane_env(text: str, source: str, lane_id: str) -> dict[str, str] | None:
    """The stability lane's env from one ``runtime_lane_env`` overlay text, ``None`` when it has no such lane."""
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise RuntimeError(f"{source}: not YAML ({type(exc).__name__})") from exc
    lanes = raw.get("lanes") if isinstance(raw, dict) else None
    if not isinstance(lanes, dict):
        raise RuntimeError(f"{source}: not a runtime_lane_env overlay")
    lane = lanes.get(lane_id)
    if lane is None:
        return None
    env = lane.get("env") if isinstance(lane, dict) else None
    if not isinstance(env, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in env.items()
    ):
        raise RuntimeError(f"{source}: lane {lane_id} env is not strings")
    return dict(env)


def _declared_overlay_home() -> dict[str, str]:
    """The node contract's ``config.overlay_home_lane_env``: clone variable, ref and overlay path."""
    contract = resources.files(CONTRACT_PACKAGE) / "contract.yaml"
    config = yaml.safe_load(contract.read_text(encoding="utf-8"))["config"]
    declared = config["overlay_home_lane_env"]
    return {
        key: str(declared[key])
        for key in ("clone_env", "ref", "overlay_path", "read_timeout_seconds")
    }


def read_store_location(
    environ: dict[str, str] | os._Environ[str], lane_id: str
) -> dict[str, str]:
    """The four store-location values from the declared ``runtime_lane_env`` overlay.

    The lane is ``lane_id``, taken from the compose file's name by ``lane_id_of``. The overlay roots named in ``ONEX_SKILL_OVERLAY_ROOTS`` are read first; the overlay home
    clone the node contract's ``overlay_home_lane_env`` names is read at its declared ref after
    them.
    The first source holding the stability lane wins. Refuses by name when a value is absent;
    a value is never in the message. The operator env file is not consulted.
    """
    import subprocess

    home = _declared_overlay_home()
    overlay_path = home["overlay_path"]
    root_relative = Path(*Path(overlay_path).parts[1:])
    found: dict[str, str] | None = None
    for entry in environ.get(OVERLAY_ROOTS_ENV, "").split(os.pathsep):
        path = Path(entry) / root_relative if entry else None
        if path is not None and path.is_file():
            found = _lane_env(path.read_text(encoding="utf-8"), str(path), lane_id)
            if found is not None:
                break
    clone = environ.get(home["clone_env"], "").strip()
    if found is None and clone:
        shown = subprocess.run(
            [
                "git",
                "-C",
                clone,
                "show",
                f"{home['ref']}:{overlay_path}",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=int(home["read_timeout_seconds"]),
        )
        if shown.returncode != 0:
            raise RuntimeError(f"{clone} cannot show {home['ref']}:{overlay_path}")
        found = _lane_env(shown.stdout, f"{clone}@{home['ref']}", lane_id)
    if found is None:
        raise RuntimeError(
            f"no {OVERLAY_ID} overlay in {OVERLAY_ROOTS_ENV} or {home['clone_env']} "
            f"holds lane {lane_id}; it must declare {', '.join(_STORE_ENV)}"
        )
    missing = [name for name in _STORE_ENV if not found.get(name, "").strip()]
    if missing:
        raise RuntimeError(
            f"lane {lane_id} of the {OVERLAY_ID} overlay lacks: {', '.join(missing)}"
        )
    return {name: found[name] for name in _STORE_ENV}


def build_store(
    location: dict[str, str], operator_env: dict[str, str]
) -> ProtocolSecretStore:
    """The Infisical-backed store: addressed by ``location``, authenticated from the operator env file.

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

    missing = [name for name in _STORE_ENV if not location.get(name, "").strip()]
    missing += [
        name for name in _IDENTITY_ENV if not operator_env.get(name, "").strip()
    ]
    if missing:
        raise RuntimeError(
            f"store location or operator env lacks: {', '.join(missing)}"
        )
    config = ModelInfisicalAdapterConfig(
        host=location["STABILITY_TEST_SASL_STORE_HOST"],
        client_id=SecretStr(operator_env["INFISICAL_CLIENT_ID"]),
        client_secret=SecretStr(operator_env["INFISICAL_CLIENT_SECRET"]),
        project_id=UUID(location["STABILITY_TEST_SASL_STORE_PROJECT_ID"]),
        environment_slug=location["STABILITY_TEST_SASL_STORE_ENVIRONMENT"],
        secret_path=location["STABILITY_TEST_SASL_STORE_PATH"],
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


def _say(stream: TextIO, text: str) -> None:
    stream.write(text + "\n")


def main(argv: Sequence[str]) -> int:
    if len(argv) != 3 or argv[2] not in ("plan", "execute"):
        _say(
            sys.stderr,
            "usage: runtime_stability_sasl_env.py <compose-file> <operator-env-file> <plan|execute>",
        )
        return 64
    compose, operator_env_file, mode = Path(argv[0]), Path(argv[1]), argv[2]
    names = declared_password_vars(compose.read_text(encoding="utf-8"))
    if not names:
        _say(sys.stderr, f"no broker SASL reference in {compose}")
        return 64
    if mode == "plan":
        _say(
            sys.stderr, f"STABILITY_SASL_PLAN would resolve {len(names)} password names"
        )
        return 0
    try:
        operator_env = parse_dotenv(operator_env_file.read_text(encoding="utf-8"))
        result, values = asyncio.run(
            resolve(
                names,
                build_store(
                    read_store_location(os.environ, lane_id_of(compose)), operator_env
                ),
            )
        )
    except (OSError, RuntimeError, ValueError, ConnectionError) as exc:
        _say(sys.stderr, f"STABILITY_SASL_RENDER_FAILED {type(exc).__name__}: {exc}")
        return 1
    sys.stdout.write(shell_exports(values))
    _say(sys.stderr, summary(result))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
