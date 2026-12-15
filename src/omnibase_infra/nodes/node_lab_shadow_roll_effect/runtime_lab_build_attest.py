# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The deploy agent's seam to the lab build attest (OMN-27641).

Loaded by file path through ``load_dev_boot_guard`` like the node's other host entries.
The agent calls ``attest`` once a merge build's images exist, before the lane's health
check, so the push and its one attestation never depend on the health verdict.

The push identity is read from the unit's environment, which the settings store fills.
This module never creates one: when a name is unset it raises
``LabBuildAttestIdentityAbsentError`` before running any command.

* ``DEPLOY_AGENT_LAB_BUILD_PUSH_REGISTRY`` the registry the Docker daemon pushes to,
* ``DEPLOY_AGENT_LAB_BUILD_REPOSITORY_PREFIX`` the namespace the push identity may write,
* ``DEPLOY_AGENT_LAB_BUILD_PUSH_DOCKER_CONFIG`` the Docker config directory holding the
  push identity's login.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from operator import attrgetter
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from omnibase_infra.models.model_lab_build_attest_result import (
        ModelLabBuildAttestResult,
    )

logger = logging.getLogger(__name__)

REGISTRY_ENV = "DEPLOY_AGENT_LAB_BUILD_PUSH_REGISTRY"
PREFIX_ENV = "DEPLOY_AGENT_LAB_BUILD_REPOSITORY_PREFIX"
DOCKER_CONFIG_ENV = "DEPLOY_AGENT_LAB_BUILD_PUSH_DOCKER_CONFIG"
_REQUIRED = (REGISTRY_ENV, PREFIX_ENV, DOCKER_CONFIG_ENV)

_SIBLINGS = (
    "models/model_lab_build_attest_request.py",
    "models/model_lab_build_attest_result.py",
    "handlers/handler_lab_build_attest.py",
)

RunCommand = Callable[..., "subprocess.CompletedProcess[str]"]


class LabBuildAttestIdentityAbsentError(RuntimeError):
    """The lab push identity is not configured; nothing was run."""

    def __init__(self, names: Sequence[str]) -> None:
        self.names = tuple(names)
        super().__init__(
            "lab build attest refused: push identity not configured: "
            + ", ".join(self.names)
        )


def load_siblings() -> None:
    """Load this seam's models and handler from the checkout beside this file."""
    root = Path(__file__).resolve().parents[2]
    for relative in _SIBLINGS:
        name = "omnibase_infra." + relative.removesuffix(".py").replace("/", ".")
        if name in sys.modules:
            continue
        spec = importlib.util.spec_from_file_location(name, root / relative)
        if spec is None or spec.loader is None:
            msg = f"cannot load lab build attest module: {relative}"
            raise RuntimeError(msg)
        module = sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)


class LabBuildAttestRuntime:
    """One agent's build attest: its runner, its state directory, its settings."""

    def __init__(
        self,
        run: RunCommand,
        *,
        state_dir: Path,
        settings: Mapping[str, object],
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._run = run
        self._state_dir = Path(state_dir)
        self._env = os.environ if env is None else env
        self._settings = settings
        load_siblings()
        from omnibase_infra.handlers.handler_lab_build_attest import (
            HandlerLabBuildAttest,
        )

        self._handler = HandlerLabBuildAttest(run=self._run_with_identity)

    def _run_with_identity(
        self, argv: Sequence[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        docker_env = {
            **os.environ,
            "DOCKER_CONFIG": self._env.get(DOCKER_CONFIG_ENV, "").strip(),
        }
        return self._run(argv, env=docker_env, **kwargs)

    def missing_identity(self) -> tuple[str, ...]:
        """The names of the push identity settings that are unset."""
        return tuple(n for n in _REQUIRED if not (self._env.get(n) or "").strip())

    def attest(
        self,
        *,
        tag: str,
        images: dict[str, str],
        provenance: dict[str, object],
        lane_health_ok: bool,
    ) -> ModelLabBuildAttestResult:
        """Push the images and write the one attestation; ``lane_health_ok`` is recorded only."""
        missing = self.missing_identity()
        if missing:
            raise LabBuildAttestIdentityAbsentError(missing)
        from omnibase_infra.models.model_lab_build_attest_request import (
            ModelLabBuildAttestRequest,
        )

        request = ModelLabBuildAttestRequest(
            tag=tag,
            images=images,
            provenance=provenance,
            push_registry=self._env[REGISTRY_ENV].strip(),
            repository_prefix=self._env[PREFIX_ENV].strip(),
            attestation_dir=self._state_dir / "lab-build-attest",
            lane_health_ok=lane_health_ok,
        )
        return self._handler.handle(request)

    def attest_merge_build(
        self,
        cmd: object,
        lane_config_for: Callable[..., object],
    ) -> None:
        """Attest the merge build the lane's containers run. Never raises.

        Called by the agent right after the build step succeeded and before the
        health check, so the health verdict is not read and cannot stop it. An absent
        push identity is logged as a typed refusal; any other failure as a recorded
        one. Neither changes the job's verdict.
        """
        lane = getattr(cmd, "runtime_lane", None)
        if getattr(lane, "value", lane) == "prod":
            return
        try:
            missing = self.missing_identity()
            if missing:
                logger.error(
                    "lab build attest refused: push identity not configured: %s "
                    "friction_type=lab_build_attest_identity_absent",
                    ", ".join(missing),
                )
                return
            lane_config = lane_config_for(lane)
            targets: Sequence[tuple[str, int]] = attrgetter("runtime_health_targets")(
                lane_config
            )
            containers = [name for name, _port in targets]
            timeout = int(str(self._settings["command_timeout_seconds"]))
            images = {
                name: self._run(
                    ["docker", "inspect", "--format", "{{.Image}}", name],
                    timeout=timeout,
                ).stdout.strip()
                for name in containers
            }
            provenance = json.loads(
                self._run(
                    [
                        "docker",
                        "exec",
                        containers[0],
                        "cat",
                        self._settings["build_provenance_path"],
                    ],
                    timeout=timeout,
                ).stdout
            )
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            sha = str(provenance["infra_vcs_ref"])
            result = self.attest(
                tag=f"{stamp}-{sha[:8]}",
                images=images,
                provenance=provenance,
                lane_health_ok=True,
            )
            if not result.ok:
                logger.error(
                    "lab build attest for %s refused: %s "
                    "friction_type=lab_build_attest_failed",
                    sha,
                    result.evidence,
                )
        except Exception as exc:
            logger.exception(
                "lab build attest did not run (%s) "
                "friction_type=lab_build_attest_failed",
                type(exc).__name__,
            )
