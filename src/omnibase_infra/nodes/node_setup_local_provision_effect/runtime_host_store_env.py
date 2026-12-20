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

``... NAME[=KEY] ... -- COMMAND [ARG ...]`` prints nothing and instead runs
``COMMAND`` and exits with its exit, its environment the reader's own plus the values read, so a
systemd unit or a bring-up line starts its process from the store with no shell
``eval`` and no file. The command never starts when any name cannot be read.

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
import http.client
import json
import os
import shlex
import subprocess
import sys
import urllib.parse
from collections.abc import Mapping, Sequence
from pathlib import Path

__all__ = [
    "FALLBACKS_NAME",
    "IDENTITY_NAMES",
    "HostStoreError",
    "UnitStoreNamesAbsentError",
    "declared_store_reads",
    "refuse_absent_store_names",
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
_EXIT_FAILED = 1
_SELF = "runtime_host_store_env.py"
_EXIT_USAGE = 64


class HostStoreError(RuntimeError):
    """The store could not answer for a name. The message carries names only."""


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
        raise OSError(f"store answered HTTP {response.status}")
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


def read_host_store(
    identity: Mapping[str, str],
    requests: Mapping[str, str],
    folder: str,
    timeout: float,
) -> dict[str, str]:
    """``{NAME: value}`` for every request, read from ``folder``; raises naming what failed."""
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


class UnitStoreNamesAbsentError(HostStoreError):
    """A unit names store keys the store does not hold. The message carries names only."""


def declared_store_reads(
    unit_text: str, home: Path
) -> tuple[Path, str, float, list[str]] | None:
    """The identity file, folder, timeout and ``NAME[=KEY]`` items a unit's ExecStart= hands this reader.

    ``None`` when no ExecStart= starts through the reader. Names only, never values.
    """
    for line in unit_text.replace("\\\n", " ").splitlines():
        if not line.startswith("ExecStart="):
            continue
        words = shlex.split(line.removeprefix("ExecStart="))
        at = next((i for i, w in enumerate(words) if Path(w).name == _SELF), None)
        if at is None:
            continue
        own = words[at + 1 :]
        own = own[: own.index("--")] if "--" in own else own
        folder, timeout, positional = "", 10.0, []
        index = 0
        while index < len(own):
            if own[index] == "--folder":
                folder, index = own[index + 1], index + 2
            elif own[index] == "--timeout-seconds":
                timeout, index = float(own[index + 1]), index + 2
            elif own[index] == "--only-unset":
                index += 1
            else:
                positional.append(own[index])
                index += 1
        identity = Path(positional[0].replace("%h", str(home)))
        return identity, folder, timeout, positional[1:]
    return None


def refuse_absent_store_names(unit_text: str, home: Path) -> None:
    """Ask the store, as the unit's own start would, for every name the unit text declares.

    Raises ``UnitStoreNamesAbsentError`` naming the store folder and each key the store
    does not answer for, never a value. A unit that starts through no reader passes.
    """
    reads = declared_store_reads(unit_text, home)
    if reads is None:
        return
    identity_file, folder, timeout, items = reads
    try:
        identity = parse_identity(identity_file.read_text(encoding="utf-8"))
        read_host_store(identity, parse_requests(items), folder, timeout)
    except (OSError, HostStoreError) as exc:
        detail = exc if isinstance(exc, HostStoreError) else type(exc).__name__
        raise UnitStoreNamesAbsentError(
            f"refusing to replace the running unit: store folder {folder}: {detail}"
        ) from None


def split_command(argv: Sequence[str]) -> tuple[list[str], list[str] | None]:
    """The reader's own arguments and, after the first ``--``, the command to start."""
    items = list(argv)
    if "--" not in items:
        return items, None
    at = items.index("--")
    return items[:at], items[at + 1 :]


def _exec(command: Sequence[str], environ: Mapping[str, str]) -> int:
    """Run ``command`` (the caller's own argv after ``--``, no shell) and return its exit.

    A stop signal reaches the command too: systemd and docker signal the whole process
    group, and the reader holds no state to clean up.
    """
    return subprocess.run(list(command), env=dict(environ), check=False).returncode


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
    try:
        if wanted:
            identity = parse_identity(args.identity_file.read_text(encoding="utf-8"))
            values = read_host_store(
                identity, wanted, args.folder, args.timeout_seconds
            )
    except (OSError, HostStoreError) as exc:
        detail = exc if isinstance(exc, HostStoreError) else type(exc).__name__
        sys.stderr.write(f"HOST_STORE_ENV_FAILED {detail}\n")
        return _EXIT_FAILED
    sys.stderr.write(
        f"HOST_STORE_ENV folder={args.folder} resolved={','.join(sorted(values)) or '-'} "
        f"kept={','.join(kept) or '-'}\n"
    )
    if command is not None:
        sys.stderr.flush()
        try:
            return _exec(command, {**env, **values})
        except OSError as exc:
            sys.stderr.write(
                f"HOST_STORE_ENV_FAILED {command[0]} did not start: {type(exc).__name__}\n"
            )
            return _EXIT_FAILED
    sys.stdout.write(shell_exports(values))
    return 0


if __name__ == "__main__":
    sys.exit(main())
