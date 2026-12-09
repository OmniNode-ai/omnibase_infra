# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Run the gateway forwarder's compose commands on settings read from the store (OMN-27052).

``runtime_gateway_store_compose.py check|up|reload|stop [--wait-timeout N]``, run by the
onex-gateway-forwarder unit in place of an EnvironmentFile. It reads the thirteen
gateway names (store keys ``H201_<NAME>``) from the store folder through
:mod:`runtime_host_store_env` (its sibling file on the host), checks that
``GATEWAY_IMAGE`` is a sha256 digest, then runs docker compose with the values in
its process environment, so no file on the host holds them. Names only are ever
printed. Standard library only.

Required environment, set by the unit with no default:
``GATEWAY_STORE_IDENTITY_FILE`` (the host's store sign-in file) and
``GATEWAY_STORE_FOLDER`` (the store folder holding the ``H201_GATEWAY_*`` names).
"""

from __future__ import annotations

import importlib
import os
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType

# Installed package: the sibling is a package module. Run as a script from the flat
# gateway host directory (the unit's ExecStart): it is a top-level module on sys.path.
store: ModuleType = importlib.import_module(
    f"{__package__}.runtime_host_store_env" if __package__ else "runtime_host_store_env"
)

GATEWAY_NAMES = (
    "GATEWAY_IMAGE",
    "GATEWAY_AWS_PROFILE",
    "GATEWAY_AWS_CONFIG_FILE",
    "GATEWAY_AWS_CERTIFICATE_FILE",
    "GATEWAY_AWS_PRIVATE_KEY_FILE",
    "GATEWAY_AWS_SIGNING_HELPER_FILE",
    "GATEWAY_TPM_DEVICE",
    "GATEWAY_TPM_GROUP_ID",
    "GATEWAY_CONTAINER_UID",
    "GATEWAY_CONTAINER_GID",
    "GATEWAY_BROKER_REF_MAP_FILE",
    "GATEWAY_BASTION_IP",
    "GATEWAY_LANE_CREDENTIAL_MAP_FILE",
)
STORE_PREFIX = "H201_"
IMAGE_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
_DOCKER = "/usr/bin/docker"


def compose_command(
    action: str, compose_file: Path, image: str, wait_timeout: int
) -> list[str]:
    """The docker argv for one unit action; ``check`` inspects the pinned image."""
    if action == "check":
        return [_DOCKER, "image", "inspect", "--format", "{{.Id}}", image]
    base = [
        _DOCKER,
        "compose",
        "--project-name",
        "omninode-gateway",
        "-f",
        str(compose_file),
    ]
    wait = [
        "--no-build",
        "--wait",
        "--wait-timeout",
        str(wait_timeout),
        "gateway-forwarder",
    ]
    if action == "up":
        return [*base, "up", "-d", *wait]
    if action == "reload":
        return [*base, "up", "-d", "--force-recreate", *wait]
    if action == "stop":
        return [*base, "stop", "--timeout", "30", "gateway-forwarder"]
    raise ValueError(action)


def main(
    argv: Sequence[str] | None = None, environ: Mapping[str, str] | None = None
) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    env = dict(os.environ if environ is None else environ)
    wait_timeout = -1
    if len(args) == 3 and args[1] == "--wait-timeout" and args[2].isdigit():
        wait_timeout = int(args[2])
        args = args[:1]
    needs_wait = len(args) == 1 and args[0] in {"up", "reload"}
    if (
        len(args) != 1
        or args[0] not in {"check", "up", "reload", "stop"}
        or (needs_wait and wait_timeout < 0)
    ):
        sys.stderr.write(
            "usage: runtime_gateway_store_compose.py check|up|reload|stop "
            "[--wait-timeout SECONDS]\n"
        )
        return 64
    missing = [
        n
        for n in ("GATEWAY_STORE_IDENTITY_FILE", "GATEWAY_STORE_FOLDER")
        if not env.get(n)
    ]
    if missing:
        sys.stderr.write(f"GATEWAY_STORE_ENV_USAGE required: {', '.join(missing)}\n")
        return 64
    requests = {name: f"{STORE_PREFIX}{name}" for name in GATEWAY_NAMES}
    try:
        identity = store.parse_identity(
            Path(env["GATEWAY_STORE_IDENTITY_FILE"]).read_text(encoding="utf-8")
        )
        values = store.read_host_store(
            identity, requests, env["GATEWAY_STORE_FOLDER"], 30.0
        )
    except (OSError, store.HostStoreError) as exc:
        detail = exc if isinstance(exc, store.HostStoreError) else type(exc).__name__
        sys.stderr.write(f"GATEWAY_STORE_ENV_FAILED {detail}\n")
        return 1
    if not IMAGE_DIGEST.match(values["GATEWAY_IMAGE"]):
        sys.stderr.write(
            "GATEWAY_STORE_ENV_FAILED GATEWAY_IMAGE is not a sha256 digest\n"
        )
        return 1
    sys.stderr.write(f"GATEWAY_STORE_ENV resolved={','.join(sorted(values))}\n")
    compose_file = Path(__file__).resolve().parent / "docker-compose.gateway.yml"
    argv_out = compose_command(
        args[0], compose_file, values["GATEWAY_IMAGE"], wait_timeout
    )
    return subprocess.run(argv_out, env={**env, **values}, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
