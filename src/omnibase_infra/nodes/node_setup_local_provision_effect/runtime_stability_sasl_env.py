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
creates no credential. The store is addressed by ``STABILITY_TEST_SASL_STORE_HOST``,
``_PROJECT_ID``, ``_ENVIRONMENT`` and ``_PATH``. The overlay home's ``runtime_lane_env`` overlay
declares them for the stability lane, in the clone ``DEPLOY_AGENT_OVERLAY_HOME_CLONE`` names (read at
its ``origin/main``), the source the deploy agent's stability job reads (OMN-24562). The operator
env file carries only the store's write identity, ``INFISICAL_CLIENT_ID`` and
``INFISICAL_CLIENT_SECRET``, and no store address (OMN-26044). Every one is required; none has a default.
"""

from __future__ import annotations

import asyncio
import os
import re
import secrets
import shlex
import sys
from collections.abc import Mapping, Sequence
from importlib import resources
from pathlib import Path
from types import ModuleType
from typing import NamedTuple, TextIO

from omnibase_infra.handlers.util_runtime_lane_store import (
    build_store,
    overlay_home_lane_env_declaration,
    parse_dotenv,
    parse_store_location,
    stability_store_location,
)
from omnibase_spi.protocols.services import ProtocolSecretStore

__all__ = [
    "PASSWORD_VAR_PREFIX",
    "RenderResult",
    "build_store",
    "declared_password_vars",
    "generate_password",
    "main",
    "parse_dotenv",
    "parse_store_location",
    "render_missing",
    "resolve",
    "shell_exports",
    "summary",
]

PASSWORD_VAR_PREFIX = "STABILITY_TEST_KAFKA_SASL_PASSWORD_"
_PROVISION_CONTRACT = (
    resources.files("omnibase_infra.nodes")
    / "node_setup_local_provision_effect"
    / "contract.yaml"
)
_REFERENCE = re.compile(r"\$\{(" + PASSWORD_VAR_PREFIX + r"[A-Z0-9_]+):\?")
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
        lane_env = execution.load_dev_boot_guard(execution._LANE_ENV)
        operator_env.update(
            stability_store_location(environ, declared=lane_env.declaration(execution))
        )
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
        operator_env.update(
            stability_store_location(
                os.environ,
                declared=overlay_home_lane_env_declaration(_PROVISION_CONTRACT),
            )
        )
        result, values = asyncio.run(resolve(names, build_store(operator_env)))
    except (OSError, RuntimeError, ValueError, ConnectionError) as exc:
        _say(sys.stderr, f"STABILITY_SASL_RENDER_FAILED {type(exc).__name__}: {exc}")
        return 1
    sys.stdout.write(shell_exports(values))
    _say(sys.stderr, summary(result))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
