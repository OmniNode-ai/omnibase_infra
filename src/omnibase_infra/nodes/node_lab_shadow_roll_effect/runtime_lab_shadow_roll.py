# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The deploy agent's seam to the lab shadow roll (OMN-27565).

Loaded by file path through ``load_dev_boot_guard`` like the node's other host entries:
the agent runs from a venv whose released ``omnibase_infra`` predates this node, so the
sibling models and handlers are loaded from the agent's own checkout here, once.

The agent calls three things, all of which swallow:

* ``submit(cmd, sha, capture)`` after the settle's terminal publish. It builds the
  request from the environment and the Docker roll's capture and hands it to the
  queue, so a roll that takes most of an hour is never waited on.
* ``run_one(request)`` on the queue's own thread: the handler's checks become the
  lab lane record for the sha, the file ``/lab-overlay/<sha>`` serves.
* ``shutdown()`` at agent stop.

Settings are read from the environment at call time, never at import:

* ``DEPLOY_AGENT_LAB_SHADOW_ROLL`` (``on`` default, ``off`` records nothing and says so),
* ``DEPLOY_AGENT_LAB_KUBECONFIG`` (the ``lab-deploy`` identity; unset is a recorded
  failure, not a skip),
* ``DEPLOY_AGENT_LAB_SHADOW_NAMESPACE``, ``DEPLOY_AGENT_LAB_SHADOW_APPLY_SCRIPT``,
  ``DEPLOY_AGENT_LAB_SHADOW_API_REPOSITORY`` and
  ``DEPLOY_AGENT_LAB_SHADOW_CLOUD_MIGRATE_REPOSITORY`` (the lab names, which live in
  the host's environment and never in this repository; an unset one is a recorded
  failure naming the variable),
* ``DEPLOY_AGENT_LAB_REGISTRY_PUSH`` / ``DEPLOY_AGENT_LAB_REGISTRY_PULL`` /
  ``DEPLOY_AGENT_LAB_SHADOW_BUDGET`` (overriding the contract's settings).
"""

from __future__ import annotations

import importlib.util
import logging
import os
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    from omnibase_infra.models.model_lab_shadow_roll_request import (
        ModelLabShadowRollRequest,
    )
    from omnibase_infra.nodes.node_lab_shadow_roll_effect.runtime_lab_build_attest import (
        LaneConfig,
    )
    from omnibase_infra.protocols.protocol_lab_shadow_roll_applier import (
        ProtocolLabShadowRollApplier,
    )
    from omnibase_infra.protocols.protocol_lab_shadow_roll_capture import (
        ProtocolLabShadowRollCapture,
    )
    from omnibase_infra.protocols.protocol_lab_shadow_roll_sink import (
        ProtocolLabShadowRollSink,
    )

logger = logging.getLogger(__name__)

NODE_CONTRACT = "src/omnibase_infra/nodes/node_lab_shadow_roll_effect/contract.yaml"

_SIBLINGS = (
    "models/model_lab_shadow_roll_check.py",
    "models/model_lab_shadow_roll_request.py",
    "models/model_lab_shadow_roll_result.py",
    "handlers/handler_lab_shadow_roll.py",
    "handlers/handler_lab_shadow_roll_queue.py",
    "nodes/node_lab_shadow_roll_effect/runtime_lab_build_attest.py",
)


def load_siblings() -> None:
    """Load this node's models and handlers from the checkout beside this file."""
    root = Path(__file__).resolve().parents[2]
    for relative in _SIBLINGS:
        name = "omnibase_infra." + relative.removesuffix(".py").replace("/", ".")
        if name in sys.modules:
            continue
        spec = importlib.util.spec_from_file_location(name, root / relative)
        if spec is None or spec.loader is None:
            msg = f"cannot load lab shadow roll module: {relative}"
            raise RuntimeError(msg)
        module = sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)


class LabShadowRollRuntime:
    """One agent's shadow roll: its queue, its settings, its record writes."""

    def __init__(
        self,
        applier_factory: Callable[[], ProtocolLabShadowRollApplier],
        *,
        state_dir: Path,
        repo_root: Path,
        env: Mapping[str, str] | None = None,
        queue: ProtocolLabShadowRollSink | None = None,
    ) -> None:
        self._applier_factory = applier_factory
        self._state_dir = Path(state_dir)
        self._env = os.environ if env is None else env
        self._settings = yaml.safe_load(
            (Path(repo_root) / NODE_CONTRACT).read_text(encoding="utf-8")
        )["settings"]
        if queue is None:
            load_siblings()
            from omnibase_infra.handlers.handler_lab_shadow_roll_queue import (
                HandlerLabShadowRollQueue,
            )

            queue = HandlerLabShadowRollQueue(self.run_one)
        self._queue = queue

    def _text(self, name: str) -> str:
        return (self._env.get(name) or "").strip()

    def enabled(self) -> bool:
        return self._env.get("DEPLOY_AGENT_LAB_SHADOW_ROLL", "on").lower() != "off"

    def request_for(
        self, correlation_id: str, sha: str, capture: ProtocolLabShadowRollCapture
    ) -> ModelLabShadowRollRequest:
        kubeconfig = (self._env.get("DEPLOY_AGENT_LAB_KUBECONFIG") or "").strip()
        load_siblings()
        from omnibase_infra.models.model_lab_shadow_roll_request import (
            ModelLabShadowRollRequest,
        )

        return ModelLabShadowRollRequest(
            sha=sha,
            correlation_id=correlation_id,
            capture_sha=capture.sha,
            runtime_image=capture.runtime_image,
            infra_migrate_image=capture.infra_migrate_image,
            capture_error=capture.pin_error,
            kubeconfig=Path(kubeconfig) if kubeconfig else None,
            namespace=self._text("DEPLOY_AGENT_LAB_SHADOW_NAMESPACE"),
            apply_script=self._text("DEPLOY_AGENT_LAB_SHADOW_APPLY_SCRIPT"),
            api_repository=self._text("DEPLOY_AGENT_LAB_SHADOW_API_REPOSITORY"),
            cloud_migrate_repository=self._text(
                "DEPLOY_AGENT_LAB_SHADOW_CLOUD_MIGRATE_REPOSITORY"
            ),
            push_registry=self._env.get("DEPLOY_AGENT_LAB_REGISTRY_PUSH")
            or self._settings["push_registry"],
            pull_registry=self._env.get("DEPLOY_AGENT_LAB_REGISTRY_PULL")
            or self._settings["pull_registry"],
            budget_seconds=int(
                self._env.get("DEPLOY_AGENT_LAB_SHADOW_BUDGET")
                or self._settings["budget_seconds"]
            ),
            command_timeout_seconds=int(self._settings["command_timeout_seconds"]),
            push_timeout_seconds=int(self._settings["push_timeout_seconds"]),
            work_dir=self._state_dir / "lab-overlay" / "work",
        )

    def submit(
        self,
        correlation_id: str,
        sha: str,
        capture: ProtocolLabShadowRollCapture,
    ) -> None:
        """Queue this merge's shadow roll. Never raises."""
        if not self.enabled():
            logger.info(
                "lab shadow roll disabled (DEPLOY_AGENT_LAB_SHADOW_ROLL=off); "
                "the lab lane record for %s will read missing",
                sha,
            )
            return
        try:
            self._queue.handle(self.request_for(correlation_id, sha, capture))
        except Exception:
            logger.exception(
                "could not queue the lab shadow roll for %s "
                "friction_type=lab_shadow_roll_failed",
                sha,
            )

    def run_one(self, request: ModelLabShadowRollRequest) -> None:
        """One roll on the queue's thread. Never raises.

        The handler returns checks and raises nothing; this writes them as the
        record the deleted cluster apply used to write, or logs that it could not.
        """
        try:
            applier = self._applier_factory()

            load_siblings()
            from omnibase_infra.handlers.handler_lab_shadow_roll import (
                roll_lab_shadow,
            )

            def run_command(
                argv: Sequence[str], **kwargs: object
            ) -> subprocess.CompletedProcess[str]:
                return applier._run(argv, check=False, **kwargs)

            result = roll_lab_shadow(
                run=run_command,
                archive_overlay=applier.archive_overlay,
                request=request,
            )
            applier._write_at(
                self._state_dir / "lab-overlay" / f"{result.sha}.json",
                sha=result.sha,
                started_at=result.started_at,
                correlation_id=request.correlation_id,
                checks=result.checks,
            )
        except Exception:
            logger.exception(
                "lab shadow roll for %s could not write its lab lane record; "
                "the receipt for this sha will read missing "
                "friction_type=lab_shadow_roll_failed",
                request.sha,
            )

    def attest_build(
        self,
        cmd: object,
        lane_config_for: Callable[..., LaneConfig],
    ) -> None:
        """Push this merge build's images and write its one attestation (OMN-27641).

        Runs on the job thread between the build step and the health check. Never raises.
        A pinned restore builds nothing and is not attested.
        """
        if getattr(cmd, "pinned_images", None):
            return
        load_siblings()
        from omnibase_infra.nodes.node_lab_shadow_roll_effect.runtime_lab_build_attest import (
            LabBuildAttestRuntime,
        )

        def run_command(
            argv: Sequence[str],
            *,
            timeout: float | None = None,
            env: Mapping[str, str] | None = None,
        ) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                list(argv),
                capture_output=True,
                text=True,
                check=False,
                timeout=timeout,
                env=env,
            )

        LabBuildAttestRuntime(
            run_command,
            state_dir=self._state_dir,
            settings=self._settings,
            env=self._env,
        ).attest_merge_build(cmd, lane_config_for)

    def shutdown(self) -> None:
        """Stop taking work. A roll in flight is not waited on (the apply is idempotent)."""
        self._queue.shutdown()
