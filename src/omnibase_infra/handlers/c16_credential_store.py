# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Resolve a probe credential by NAME, or by reference into the dev settings store (OMN-27508).

The C11 and C16 probes read their API key from an environment variable. On a
runner the workflow fetch step fills it; on a lab host nothing does, so a lane
that found it unset could not tell a missing identity from a missing key. The
by-reference form closes that: ``--credential-store-key KEY`` reads ``KEY`` from
the dev store folder through ``read_host_store`` and the host identity file the
caller names with ``--credential-identity-file``, the same reader the host-start
path uses. The value is returned to the caller and never printed or logged;
messages carry names only.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

_READER_PATH = (
    Path(__file__).resolve().parent.parent
    / "nodes"
    / "node_setup_local_provision_effect"
    / "runtime_host_store_env.py"
)
_READER_MODULE = "omnibase_infra_c16_host_store_reader"


def _load_reader() -> ModuleType:
    """Load the standalone host store reader by file path.

    The reader is a node-owned script that also runs on hosts without this
    package, so it is loaded as a file rather than imported across the node
    boundary.
    """
    cached = sys.modules.get(_READER_MODULE)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(_READER_MODULE, _READER_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load the host store reader at {_READER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_READER_MODULE] = module
    spec.loader.exec_module(module)
    return module


_reader = _load_reader()
HostStoreError = _reader.HostStoreError
parse_identity = _reader.parse_identity
read_host_store = _reader.read_host_store

__all__ = [
    "DEV_STORE_FOLDER",
    "STORE_KEY_OPTION",
    "ProbeInputError",
    "add_store_arguments",
    "store_ref_from_args",
    "CredentialStoreRef",
    "HostStoreError",
    "read_host_store",
    "resolve_credential",
]

DEV_STORE_FOLDER = "/shared/env"
STORE_KEY_OPTION = "--credential-store-key"


@dataclass(frozen=True)
class CredentialStoreRef:
    """Where to read the credential from when its variable is unset."""

    key: str
    timeout_seconds: float
    identity_file: str


class ProbeInputError(RuntimeError):
    """The probe could not run (exit 2, never a verdict). The message carries names only."""


def resolve_credential(
    env_name: str,
    environ: Mapping[str, str],
    store: CredentialStoreRef | None = None,
    *,
    what: str = "credential",
    folder: str = DEV_STORE_FOLDER,
) -> str:
    """The credential named by ``env_name``: from the environment, else from the store."""
    if not env_name:
        raise ProbeInputError(
            f"no environment variable NAME was given for the {what}; this probe "
            "never takes a secret VALUE on its command line"
        )
    value = environ.get(env_name, "")
    if value:
        return value
    if store is None or not store.key:
        raise ProbeInputError(
            f"the {what} environment variable {env_name!r} is empty or unset. "
            f"Give {STORE_KEY_OPTION} KEY to read it by reference from the dev "
            f"store folder {folder} through the host identity file "
            "(--credential-identity-file); a runner's workflow fetch step fills the "
            "variable instead. This is a configuration failure and is reported as one"
        )
    identity_path = Path(store.identity_file).expanduser()
    where = (
        f"the {what} environment variable {env_name!r} (store key {store.key!r}, "
        f"folder {folder})"
    )
    try:
        identity = parse_identity(identity_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ProbeInputError(
            f"{where} cannot be read: the host identity file {identity_path} is "
            f"unreadable ({type(exc).__name__})"
        ) from None
    except HostStoreError as exc:
        raise ProbeInputError(f"{where} cannot be read: {exc}") from None
    try:
        values = read_host_store(
            identity, {env_name: store.key}, folder, store.timeout_seconds
        )
    except HostStoreError as exc:
        raise ProbeInputError(f"{where} cannot be read: {exc}") from None
    return values[env_name]


def add_store_arguments(parser: argparse.ArgumentParser) -> None:
    """The by-reference options, shared by every probe that reads its key by NAME."""
    parser.add_argument(
        "--credential-store-key",
        default="",
        help=(
            "Store KEY to read into the credential variable from the dev store "
            "folder when the variable is unset (by reference; never printed)."
        ),
    )
    parser.add_argument(
        "--credential-identity-file",
        default="",
        help=(
            "Host identity file the by-reference read signs in with; required "
            "with --credential-store-key."
        ),
    )
    parser.add_argument("--credential-store-timeout", type=float, default=20.0)


def store_ref_from_args(args: argparse.Namespace) -> CredentialStoreRef | None:
    """The reference the options name, or None when no key was given."""
    if not args.credential_store_key:
        return None
    if not args.credential_identity_file:
        raise ProbeInputError(
            f"{STORE_KEY_OPTION} needs --credential-identity-file, the host identity "
            "file the by-reference read signs in with; this probe holds no path"
        )
    return CredentialStoreRef(
        args.credential_store_key,
        args.credential_store_timeout,
        args.credential_identity_file,
    )
