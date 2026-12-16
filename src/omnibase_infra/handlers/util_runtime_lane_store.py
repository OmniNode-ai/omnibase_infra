# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Read the lane environment overlay and bootstrap the stability lane store."""

from __future__ import annotations

import asyncio
import json
import logging
import shlex
import subprocess
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib.resources.abc import Traversable
from pathlib import Path
from types import ModuleType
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
#: The host's store address in its bootstrap file, beside the identity (OMN-24239).
_HOST_STORE_ENV = (
    "INFISICAL_ADDR",
    "INFISICAL_PROJECT_ID",
    "INFISICAL_ENVIRONMENT_SLUG",
)
#: The node contract that declares the deploy's store settings, relative to the agent checkout.
_PROVISION_CONTRACT = (
    "src/omnibase_infra/nodes/node_setup_local_provision_effect/contract.yaml"
)

logger = logging.getLogger(__name__)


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
    needed = (*_STORE_ENV, *_IDENTITY_ENV)
    missing = [name for name in needed if not operator_env.get(name, "").strip()]
    if missing:
        raise RuntimeError(f"operator env lacks: {', '.join(missing)}")
    return _infisical_store(
        operator_env,
        host=operator_env["STABILITY_TEST_SASL_STORE_HOST"],
        project_id=operator_env["STABILITY_TEST_SASL_STORE_PROJECT_ID"],
        environment_slug=operator_env["STABILITY_TEST_SASL_STORE_ENVIRONMENT"],
        secret_path=operator_env["STABILITY_TEST_SASL_STORE_PATH"],
    )


def _infisical_store(
    identity: Mapping[str, str],
    *,
    host: str,
    project_id: str,
    environment_slug: str,
    secret_path: str,
) -> ProtocolSecretStore:
    """The Infisical-backed store at one location, signed in with ``identity``'s client."""
    from pydantic import SecretStr

    from omnibase_infra.adapters._internal.adapter_infisical import AdapterInfisical
    from omnibase_infra.adapters.models.model_infisical_config import (
        ModelInfisicalAdapterConfig,
    )
    from omnibase_infra.secret_stores.infisical_secret_store import (
        InfisicalSecretStore,
    )

    config = ModelInfisicalAdapterConfig(
        host=host,
        client_id=SecretStr(identity["INFISICAL_CLIENT_ID"]),
        client_secret=SecretStr(identity["INFISICAL_CLIENT_SECRET"]),
        project_id=UUID(project_id),
        environment_slug=environment_slug,
        secret_path=secret_path,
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


async def _read_all(
    store: ProtocolSecretStore, names: tuple[str, ...]
) -> dict[str, str]:
    return {name: value for name in names if (value := await store.get_secret(name))}


def _run_read(store: ProtocolSecretStore, names: tuple[str, ...]) -> dict[str, str]:
    """Run :func:`_read_all` to completion from sync code, inside a running loop or not.

    ``asyncio.run`` refuses on a thread that already runs an event loop (the deploy
    agent's own), so there the read gets a one-shot worker thread with a loop of its own.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_read_all(store, names))
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, _read_all(store, names)).result()


def deploy_store_env(
    execution: ModuleType, environ: Mapping[str, str]
) -> dict[str, str]:
    """Everything a deploy's compose command reads from the settings store.

    The lab lanes' :func:`deploy_store_settings`, then, for a stability job, the broker
    SASL passwords its overlay declares and the environment lacks (OMN-24562), whose
    render raises with its own names-only message.
    """
    values = deploy_store_settings(execution, environ)
    lane = execution._ActiveDeployLane.lane
    if lane == execution.EnumRuntimeLane.STABILITY_TEST:
        sasl = execution.load_dev_boot_guard(execution._SASL_ENV_MODULE)
        values.update(sasl.render_missing(execution, {**environ, **values}))
    return values


def deploy_store_declaration(execution: ModuleType) -> tuple[str, tuple[str, ...]]:
    """The contract's ``config.deploy_store_settings``: the store folder and the names."""
    contract = Path(str(execution.__file__)).resolve().parents[3] / _PROVISION_CONTRACT
    declared = yaml.safe_load(contract.read_text(encoding="utf-8"))["config"][
        "deploy_store_settings"
    ]
    return str(declared["folder"]), tuple(str(n) for n in declared["names"])


def deploy_store_settings(
    execution: ModuleType, environ: Mapping[str, str]
) -> dict[str, str]:
    """The lab lanes' declared settings, read from the settings store (OMN-24239).

    ``_compose_env`` applies the result over the operator env file for every compose
    command of the lab dev agent (the dev lane and the stability lane it follows), so a
    value changed in the store reaches the next command and the operator env file needs
    no line for it. The folder and names are the provision node contract's
    ``config.deploy_store_settings``. The store is addressed and signed in from the
    host's bootstrap names in ``environ`` (:data:`_HOST_STORE_ENV` and the identity).
    Any other agent reads nothing here: a prod or cloud agent never takes a lab setting.

    A store that does not answer leaves the names to the environment and logs which,
    names only; compose then refuses a required name that nothing set, naming it.
    """
    raw = environ.get(execution.ENV_ALLOWED_LANES, "").strip()
    if not (raw and execution.is_lab_dev_fence(execution.parse_allowed_lanes(raw))):
        return {}
    folder, names = deploy_store_declaration(execution)
    missing = [n for n in (*_HOST_STORE_ENV, *_IDENTITY_ENV) if not environ.get(n)]
    values: dict[str, str] = {}
    try:
        if missing:
            raise RuntimeError(f"the deploy environment lacks: {', '.join(missing)}")
        store = _infisical_store(
            environ,
            host=environ["INFISICAL_ADDR"],
            project_id=environ["INFISICAL_PROJECT_ID"],
            environment_slug=environ["INFISICAL_ENVIRONMENT_SLUG"],
            secret_path=folder,
        )
        values = _run_read(store, names)
    except (OSError, RuntimeError, ValueError, ConnectionError) as exc:
        logger.warning(
            "HOST_STORE_READ_FAILED %s: %s", type(exc).__name__, str(exc)[:200]
        )
    unread = [name for name in names if name not in values]
    if unread:
        logger.warning(
            "HOST_STORE_READ settings store %s did not answer for %s; the "
            "environment's values, if any, stand (OMN-24239)",
            folder,
            ", ".join(unread),
        )
    return values


OVERLAY_SOURCE_NAME = "DEPLOY_AGENT_LAB_OVERLAY_SOURCE"
_OVERLAY_UNSET_DIRNAME = "lab-overlay-source"


@dataclass(frozen=True)
class OverlaySource:
    """The lab overlay's canonical clone location and the build directory's sibling clone."""

    origin: str | None
    directory: Path
    clone_timeout_seconds: float

    def ensure(self) -> None:
        """Clone the overlay source from ``origin`` when the build directory has no sibling clone.

        The agent's clone-maintenance step for the overlay source (OMN-26724): without it
        the overlay archive failed with FileNotFoundError once the build directory moved.
        An absent clone with no declared origin raises ``FileNotFoundError`` naming the
        setting; a failed clone raises ``CalledProcessError``. Both are what the overlay
        phases already catch (``OSError``, ``SubprocessError``).
        """
        if (self.directory / ".git").exists():
            return
        if not self.origin:
            raise FileNotFoundError(
                f"overlay source clone {self.directory.name} is absent and "
                f"{OVERLAY_SOURCE_NAME} is unset in the settings store"
            )
        self.directory.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--quiet", self.origin, str(self.directory)],
            capture_output=True,
            text=True,
            timeout=self.clone_timeout_seconds,
            check=True,
        )

    def provision(self) -> None:
        """:meth:`ensure`, with a failure logged instead of raised.

        The applier's own ``overlay_source_resolved`` check then records the missing
        source in the job's record, as it did before the clone was provisioned here.
        """
        try:
            self.ensure()
        except (OSError, subprocess.SubprocessError):
            logging.getLogger(__name__).exception(
                "provisioning the lab overlay source %s failed", self.directory
            )


def overlay_source(
    execution: ModuleType, environ: Mapping[str, str], repo_dir: str | Path
) -> OverlaySource:
    """The canonical clone the lab overlay is archived from, as the settings store declares it.

    OMN-26724. Read through :func:`deploy_store_settings`, so only the lab dev agent
    reads it; the store answers over the environment. The sibling clone is named after
    the canonical one; with nothing declared it has a fixed name and :meth:`ensure` refuses.
    """
    value = deploy_store_settings(execution, environ).get(OVERLAY_SOURCE_NAME)
    origin = (value or environ.get(OVERLAY_SOURCE_NAME) or "").strip() or None
    name = Path(origin).name if origin else _OVERLAY_UNSET_DIRNAME
    contract = Path(str(execution.__file__)).resolve().parents[3] / _PROVISION_CONTRACT
    declared = yaml.safe_load(contract.read_text(encoding="utf-8"))["config"][
        "deploy_store_settings"
    ]
    return OverlaySource(
        origin,
        Path(repo_dir).parent / name,
        float(declared["overlay_clone_timeout_seconds"]),
    )
