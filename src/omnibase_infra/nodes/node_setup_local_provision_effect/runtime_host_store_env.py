# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Read a host process's settings from the settings store at start (OMN-24239).

Operator rulings 2026-12-08T13:10:12Z and 13:15:15Z: every env file on a lab or
runtime host moves into the settings store and is removed; a host keeps only the
store address and its machine identity. A process that used to read a value from a
host env file asks this module for it instead, at start.

``runtime_host_store_env.py <identity-file> --folder F --timeout-seconds S [--only-unset] NAME[=KEY] ...``
reads the store folder ``F`` and prints one ``export NAME=<value>`` line per name, shell-quoted, for the caller to
``eval`` or source before it runs (a compose file then interpolates the value from
the process environment, so no file holds it). ``NAME=KEY`` reads the store key
``KEY`` into ``NAME``; a bare ``NAME`` reads the key of the same name. With
``--only-unset`` a name the environment already sets is left alone.

``... NAME[=KEY] ... -- COMMAND [ARG ...]`` prints nothing and instead replaces the reader
with ``COMMAND``, its environment the reader's own plus the values read, so a
systemd unit or a bring-up line starts its process from the store with no shell
``eval`` and no file. The command never starts when any name cannot be read.

With ``--k3s-agent-dir DIR`` a cluster agent that has joined before starts even when the
store does not answer, because the store may run in the cluster the agent belongs to
(OMN-28167). ``DIR`` is k3s's own ``<data-dir>/agent``. When it holds the node's kubelet
certificate, its key and the cluster's CA certificate, every requested name is set to a
placeholder in the shape of a k3s join token: the public CA hash and no secret. k3s refuses an
empty token but signs a joined node in by its certificate. A node that never joined has no
certificate, and its command does not start.

With ``--k3s-reserved-memory KEY`` the cluster agent's kubelet keeps back the memory the
machine needs for work outside the cluster (OMN-28287). ``KEY`` is the host's own record in
the folder, a quantity with a unit such as ``<n>Gi``, and no amount is written anywhere
else. When it is read, ``--kubelet-arg=system-reserved=memory=<value>`` is appended to the
command. Without a record, or when the record cannot be read or used, the command starts
unchanged. Either way one ``HOST_STORE_ENV_RESERVATION`` line says which.

The identity file is the host's bootstrap file. Exactly five names are read from it,
by reading and never by sourcing: ``INFISICAL_ADDR``, ``INFISICAL_PROJECT_ID``,
``INFISICAL_ENVIRONMENT_SLUG``, ``INFISICAL_CLIENT_ID`` and ``INFISICAL_CLIENT_SECRET``.
Every one is required; none has a default. One more name is optional,
``INFISICAL_ADDR_FALLBACKS``: a comma-separated ordered list of further store
addresses. The reader tries ``INFISICAL_ADDR`` first, then each fallback in order,
answers from the first that signs in, and splits the one ``--timeout-seconds`` budget
evenly across the addresses. When none signs in the refusal names every address tried,
host and port only, never a credential.

All or nothing: when any name cannot be read, nothing is printed and the exit is 1,
so ``eval`` of the output never half-applies. A value is never logged: stderr
carries names only. Standard library only, so the runner and standby hosts, which
hold no installed package, run it with their system ``python3``.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import shlex
import signal
import sys
import urllib.parse
from collections.abc import Mapping, Sequence
from pathlib import Path

__all__ = [
    "FALLBACKS_NAME",
    "IDENTITY_NAMES",
    "HostStoreError",
    "StoreStatusError",
    "reservation_argument",
    "split_command",
    "main",
    "parse_identity",
    "parse_requests",
    "read_host_store",
    "shell_exports",
]

IDENTITY_NAMES = (
    "INFISICAL_ADDR",
    "INFISICAL_PROJECT_ID",
    "INFISICAL_ENVIRONMENT_SLUG",
    "INFISICAL_CLIENT_ID",
    "INFISICAL_CLIENT_SECRET",
)
FALLBACKS_NAME = "INFISICAL_ADDR_FALLBACKS"
_K3S_NODE_FILES = ("client-kubelet.crt", "client-kubelet.key")
_K3S_CA_FILE = "server-ca.crt"
_EXIT_FAILED = 1
_EXIT_USAGE = 64
_RESERVATION = "HOST_STORE_ENV_RESERVATION"
#: A memory quantity as the kubelet reads it. The unit is required: a bare number is bytes.
_QUANTITY = re.compile(r"([1-9][0-9]*)(Ki|Mi|Gi|Ti|K|M|G|T)")
_UNIT_BYTES = {
    **{f"{unit}i": 1024**power for power, unit in enumerate("KMGT", start=1)},
    **{unit: 1000**power for power, unit in enumerate("KMGT", start=1)},
}


class HostStoreError(RuntimeError):
    """The store could not answer for a name. The message carries names only."""


class StoreStatusError(OSError):
    """The store answered with a non-2xx HTTP ``status``."""

    def __init__(self, status: int) -> None:
        super().__init__(f"store answered HTTP {status}")
        self.status = status


def parse_identity(text: str) -> dict[str, str]:
    """The five identity names, and ``INFISICAL_ADDR_FALLBACKS`` when set, from a ``NAME=value`` file.

    Any other line is ignored.
    """
    found: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip().removeprefix("export ").strip()
        name, sep, value = line.partition("=")
        if not sep or name.strip() not in (*IDENTITY_NAMES, FALLBACKS_NAME):
            continue
        parts = shlex.split(value, comments=True)
        found[name.strip()] = parts[0] if parts else ""
    missing = [n for n in IDENTITY_NAMES if not found.get(n)]
    if missing:
        raise HostStoreError(f"identity file lacks: {', '.join(missing)}")
    if not found.get(FALLBACKS_NAME):
        found.pop(FALLBACKS_NAME, None)
    return found


def parse_requests(items: Sequence[str]) -> dict[str, str]:
    """``NAME[=KEY]`` arguments as ``{NAME: KEY}``; a malformed one refuses by its text."""
    requests: dict[str, str] = {}
    for item in items:
        name, _, key = item.partition("=")
        key = key or name
        if not (name.isidentifier() and key.replace("-", "_").isidentifier()):
            raise HostStoreError(f"not NAME or NAME=KEY: {item}")
        requests[name] = key
    if not requests:
        raise HostStoreError("no name requested")
    return requests


def _call(
    method: str,
    url: str,
    headers: Mapping[str, str],
    body: bytes | None,
    timeout: float,
) -> dict[str, object]:
    """One JSON request to the store over plain HTTP or HTTPS; raises on a non-2xx answer."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme == "https":
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(
            parts.netloc, timeout=timeout
        )
    elif parts.scheme == "http":
        conn = http.client.HTTPConnection(parts.netloc, timeout=timeout)
    else:
        raise ValueError("the store address must be an http or https URL")
    target = parts.path + (f"?{parts.query}" if parts.query else "")
    try:
        conn.request(method, target, body=body, headers=dict(headers))
        response = conn.getresponse()
        payload = response.read()
    finally:
        conn.close()
    if not 200 <= response.status < 300:
        raise StoreStatusError(response.status)
    answer: dict[str, object] = json.loads(payload)
    return answer


def _host_port(addr: str) -> str:
    """``host:port`` of a store address, with no scheme, path or userinfo."""
    parts = urllib.parse.urlsplit(addr)
    try:
        port = parts.port
    except ValueError:
        port = None
    host = parts.hostname or "invalid-address"
    return f"{host}:{port}" if port else host


def _addresses(identity: Mapping[str, str]) -> list[str]:
    """``INFISICAL_ADDR`` first, then each fallback in order, without repeats."""
    listed = [identity["INFISICAL_ADDR"]]
    listed += identity.get(FALLBACKS_NAME, "").split(",")
    addrs: list[str] = []
    for item in listed:
        addr = item.strip().rstrip("/")
        if addr and addr not in addrs:
            addrs.append(addr)
    return addrs


def _sign_in(identity: Mapping[str, str], timeout: float) -> tuple[str, str]:
    """``(address, access token)`` from the first store address that signs in."""
    addrs = _addresses(identity)
    login = json.dumps(
        {
            "clientId": identity["INFISICAL_CLIENT_ID"],
            "clientSecret": identity["INFISICAL_CLIENT_SECRET"],
        }
    ).encode()
    json_body = {"Content-Type": "application/json"}
    budget = timeout / len(addrs)
    failures: list[str] = []
    addr = ""
    token = ""
    for candidate in addrs:
        signin = f"{candidate}/api/v1/auth/universal-auth/login"
        try:
            token = str(
                _call("POST", signin, json_body, login, budget).get("accessToken") or ""
            )
            reason = "no access token"
        except (OSError, ValueError) as exc:
            token = ""
            reason = type(exc).__name__
        if token:
            addr = candidate
            break
        failures.append(f"{_host_port(candidate)} ({reason})")
    if not token:
        if len(addrs) == 1:
            if failures[0].endswith("(no access token)"):
                raise HostStoreError("store sign-in returned no access token")
            raise HostStoreError(
                f"store sign-in failed: {failures[0].rsplit('(', 1)[1].rstrip(')')}"
            ) from None
        raise HostStoreError(f"store sign-in failed at {', '.join(failures)}")
    return addr, token


def read_host_store(
    identity: Mapping[str, str],
    requests: Mapping[str, str],
    folder: str,
    timeout: float,
) -> dict[str, str]:
    """``{NAME: value}`` for every request, read from ``folder``; raises naming what failed."""
    addr, token = _sign_in(identity, timeout)
    query = urllib.parse.urlencode(
        {
            "workspaceId": identity["INFISICAL_PROJECT_ID"],
            "environment": identity["INFISICAL_ENVIRONMENT_SLUG"],
            "secretPath": folder,
        }
    )
    values: dict[str, str] = {}
    missing: list[str] = []
    for name, key in requests.items():
        read = f"{addr}/api/v3/secrets/raw/{urllib.parse.quote(key)}?{query}"
        bearer = {"Authorization": f"Bearer {token}"}
        try:
            secret = _call("GET", read, bearer, None, timeout).get("secret")
        except (OSError, ValueError):
            secret = None
        value = secret.get("secretValue") if isinstance(secret, dict) else None
        if isinstance(value, str) and value:
            values[name] = value
        else:
            missing.append(key if key == name else f"{name}={key}")
    if missing:
        raise HostStoreError(f"{folder} does not answer for: {', '.join(missing)}")
    return values


def k3s_node_placeholder(agent_dir: Path) -> str | None:
    """A well-formed k3s token that holds no secret, or ``None`` when this node never joined."""
    try:
        if not all((agent_dir / name).stat().st_size for name in _K3S_NODE_FILES):
            return None
        public_ca = (agent_dir / _K3S_CA_FILE).read_bytes()
    except OSError:
        return None
    if not public_ca:
        return None
    return f"K10{hashlib.sha256(public_ca).hexdigest()}::node:node-certificate"


def _host_memory_bytes() -> int:
    """The memory of this machine, as the kernel reports it."""
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def reservation_argument(
    identity_file: Path, key: str, folder: str, timeout: float
) -> tuple[str | None, str]:
    """The kubelet argument for the record ``key`` of ``folder``, and the one line about it.

    The argument is ``None`` when there is no record or it cannot be read or used. Never
    raises: a reservation is no reason for an agent to stay down.
    """
    named = f"{_RESERVATION} key={key}"
    try:
        identity = parse_identity(identity_file.read_text(encoding="utf-8"))
        addr, token = _sign_in(identity, timeout)
        query = urllib.parse.urlencode(
            {
                "workspaceId": identity["INFISICAL_PROJECT_ID"],
                "environment": identity["INFISICAL_ENVIRONMENT_SLUG"],
                "secretPath": folder,
            }
        )
        read = f"{addr}/api/v3/secrets/raw/{urllib.parse.quote(key)}?{query}"
        bearer = {"Authorization": f"Bearer {token}"}
        try:
            answer = _call("GET", read, bearer, None, timeout)
        except StoreStatusError as exc:
            if exc.status != 404:
                raise
            return None, f"{_RESERVATION} no record key={key}: nothing is reserved"
        secret = answer.get("secret")
        value = secret.get("secretValue") if isinstance(secret, dict) else None
        quantity = _QUANTITY.fullmatch(value) if isinstance(value, str) else None
        if quantity is None:
            return None, f"{named} not applied: not a memory quantity such as <n>Gi"
        if int(quantity[1]) * _UNIT_BYTES[quantity[2]] >= _host_memory_bytes():
            return None, f"{named} not applied: not below the memory of this host"
    except (StoreStatusError, HostStoreError) as exc:
        return None, f"{named} not applied: {exc}"
    except (OSError, ValueError, AttributeError, http.client.HTTPException) as exc:
        # Unreachable, timed out, cut off or malformed: the agent starts as it did.
        return None, f"{named} not applied: {type(exc).__name__}"
    return (
        f"--kubelet-arg=system-reserved=memory={quantity[0]}",
        f"{named} applied to the kubelet",
    )


def split_command(argv: Sequence[str]) -> tuple[list[str], list[str] | None]:
    """The reader's own arguments and, after the first ``--``, the command to start."""
    items = list(argv)
    if "--" not in items:
        return items, None
    at = items.index("--")
    return items[:at], items[at + 1 :]


#: The call that hands this process to the command: the PATH search of ``environ``, no
#: shell, so the command's words reach it as the caller wrote them (OMN-28299).
_replace_process = os.execvpe


def _exec(command: Sequence[str], environ: Mapping[str, str]) -> int:
    """Replace this process with ``command`` (the caller's own argv after ``--``, no shell).

    The command keeps the reader's process id, so the unit's or the container's main
    process is the command itself: a signal reaches it with nothing in between, and a
    unit that signals its main process alone stops it and leaves its children
    (OMN-28299). The interpreter ignores two signals that the command must not inherit.
    Returns only by raising ``OSError``, when the command cannot start.
    """
    sys.stdout.flush()
    for ignored in (signal.SIGPIPE, signal.SIGXFSZ):
        signal.signal(ignored, signal.SIG_DFL)
    _replace_process(command[0], list(command), dict(environ))


def shell_exports(values: Mapping[str, str]) -> str:
    """``export NAME=value`` lines, one per name, shell-quoted."""
    return "".join(f"export {k}={shlex.quote(v)}\n" for k, v in sorted(values.items()))


def main(
    argv: Sequence[str] | None = None, environ: Mapping[str, str] | None = None
) -> int:
    parser = argparse.ArgumentParser(prog="runtime_host_store_env.py")
    parser.add_argument("identity_file", type=Path)
    parser.add_argument("names", nargs="+", metavar="NAME[=KEY]")
    parser.add_argument("--folder", required=True)
    parser.add_argument("--timeout-seconds", type=float, required=True)
    parser.add_argument("--only-unset", action="store_true")
    parser.add_argument("--k3s-agent-dir", type=Path)
    parser.add_argument("--k3s-reserved-memory", metavar="KEY")
    own, command = split_command(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(own)
    env = os.environ if environ is None else environ
    if command is not None and not command:
        sys.stderr.write("HOST_STORE_ENV_USAGE -- names no command to start\n")
        return _EXIT_USAGE
    try:
        requests = parse_requests(args.names)
    except HostStoreError as exc:
        sys.stderr.write(f"HOST_STORE_ENV_USAGE {exc}\n")
        return _EXIT_USAGE
    kept = sorted(n for n in requests if args.only_unset and env.get(n))
    wanted = {n: k for n, k in requests.items() if n not in kept}
    values: dict[str, str] = {}
    answered = True
    try:
        if wanted:
            identity = parse_identity(args.identity_file.read_text(encoding="utf-8"))
            values = read_host_store(
                identity, wanted, args.folder, args.timeout_seconds
            )
    except (OSError, HostStoreError) as exc:
        detail = exc if isinstance(exc, HostStoreError) else type(exc).__name__
        sys.stderr.write(f"HOST_STORE_ENV_FAILED {detail}\n")
        placeholder = (
            k3s_node_placeholder(args.k3s_agent_dir)
            if args.k3s_agent_dir is not None and command is not None
            else None
        )
        if placeholder is None:
            return _EXIT_FAILED
        values = dict.fromkeys(wanted, placeholder)
        answered = False
        sys.stderr.write("HOST_STORE_ENV_NODE_CERTIFICATE starting a joined node\n")
    else:
        sys.stderr.write(
            f"HOST_STORE_ENV folder={args.folder} resolved={','.join(sorted(values)) or '-'} "
            f"kept={','.join(kept) or '-'}\n"
        )
    if command is not None:
        # Taken before the stored amount is appended: a failure names the program only.
        program = command[0]
        key = args.k3s_reserved_memory
        if key:
            if answered:
                argument, line = reservation_argument(
                    args.identity_file, key, args.folder, args.timeout_seconds
                )
            else:
                argument = None
                line = f"{_RESERVATION} key={key} not applied: store not read"
            sys.stderr.write(f"{line}\n")
            if argument:
                command = [*command, argument]
        sys.stderr.flush()
        try:
            return _exec(command, {**env, **values})
        except OSError as exc:
            sys.stderr.write(
                f"HOST_STORE_ENV_FAILED {program} did not start: {type(exc).__name__}\n"
            )
            return _EXIT_FAILED
    sys.stdout.write(shell_exports(values))
    return 0


if __name__ == "__main__":
    sys.exit(main())
