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
creates no credential. The store is addressed, from the operator env file, by
``STABILITY_TEST_SASL_STORE_HOST``, ``_PROJECT_ID``, ``_ENVIRONMENT`` and ``_PATH``, with the
store's write identity in ``INFISICAL_CLIENT_ID`` and ``INFISICAL_CLIENT_SECRET``. Every one
is required; none has a default.
"""

from __future__ import annotations

import asyncio
import json
import re
import secrets
import shlex
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import NamedTuple, TextIO, cast
from uuid import UUID

from omnibase_spi.protocols.services import ProtocolSecretStore

PASSWORD_VAR_PREFIX = "STABILITY_TEST_KAFKA_SASL_PASSWORD_"
_REFERENCE = re.compile(r"\$\{(" + PASSWORD_VAR_PREFIX + r"[A-Z0-9_]+):\?")
_STORE_ENV = (
    "STABILITY_TEST_SASL_STORE_HOST",
    "STABILITY_TEST_SASL_STORE_PROJECT_ID",
    "STABILITY_TEST_SASL_STORE_ENVIRONMENT",
    "STABILITY_TEST_SASL_STORE_PATH",
)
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


def _overlay_store_location(
    execution: ModuleType, environ: Mapping[str, str]
) -> dict[str, str]:
    """The stability lane's store location from the overlay home's ``runtime_lane_env`` overlay.

    The store location is declared there (OMN-26789); the operator env keeps only the write
    identity, and a host env file is never where the location is set by hand. A unit that names
    no overlay home clone reads none. A name the overlay sets wins over the operator env's.
    """
    lane_env = execution.load_dev_boot_guard(execution._LANE_ENV)
    clone = lane_env.overlay_home_clone(environ, lane_env.declaration(execution))
    if clone is None:
        return {}
    declared = lane_env.read_overlay_home_lane_env(
        clone,
        execution.EnumRuntimeLane.STABILITY_TEST.value,
        declared=lane_env.declaration(execution),
        parse_fragment=parse_store_location,
    )
    return declared


def render_missing(execution: ModuleType, environ: Mapping[str, str]) -> dict[str, str]:
    """The overlay's password names a stability job's environment lacks, from the store (OMN-24562).

    ``refresh_stability_lane.sh`` runs this render before it deploys; the deploy agent's own
    stability job read only the operator store, so a name the overlay gained after the store
    was filled failed ``REQUIRED_COMPOSE_ENV_MISSING`` (job 4dddb312, 2026-11-30T08:00Z). A name
    the environment holds is left alone. With no operator env file declared there is nothing to
    render from and the required-env preflight names every unset variable. A failed render
    raises with the renderer's own names-only message.
    """
    operator_env_file = environ.get(execution.ENV_OPERATOR_ENV_STORE, "").strip()
    if execution._ActiveDeployLane.lane != execution.EnumRuntimeLane.STABILITY_TEST:
        return {}
    if not operator_env_file:
        return {}
    overlay = Path(execution._STABILITY_OVERLAY).read_text(encoding="utf-8")
    missing = [n for n in declared_password_vars(overlay) if not environ.get(n)]
    if not missing:
        return {}
    try:
        operator_env = parse_dotenv(Path(operator_env_file).read_text(encoding="utf-8"))
        operator_env.update(_overlay_store_location(execution, environ))
        _, values = asyncio.run(resolve(missing, build_store(operator_env)))
    except (OSError, RuntimeError, ValueError, ConnectionError) as exc:
        raise RuntimeError(
            f"STABILITY_SASL_RENDER_FAILED {type(exc).__name__}: {exc}"
        ) from exc
    return values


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
        result, values = asyncio.run(resolve(names, build_store(operator_env)))
    except (OSError, RuntimeError, ValueError, ConnectionError) as exc:
        _say(sys.stderr, f"STABILITY_SASL_RENDER_FAILED {type(exc).__name__}: {exc}")
        return 1
    sys.stdout.write(shell_exports(values))
    _say(sys.stderr, summary(result))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
