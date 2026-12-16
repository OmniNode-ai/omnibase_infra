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
* ``DEPLOY_AGENT_LAB_MERGE_BUILD_PREFIX`` (the registry namespace a merge build is pushed
  under; unset is a recorded failure), ``DEPLOY_AGENT_LAB_MERGE_BUILD_SOURCES`` (per lane,
  the runtime image that lane's build leaves; a lane it does not name pushes nothing) and
  ``DEPLOY_AGENT_LAB_ATTESTATION_DIR``,
* ``DEPLOY_AGENT_LAB_REGISTRY_PUSH`` / ``DEPLOY_AGENT_LAB_REGISTRY_PULL`` /
  ``DEPLOY_AGENT_LAB_SHADOW_BUDGET`` (overriding the contract's settings).
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import sys
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from operator import attrgetter
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    import subprocess
    from collections.abc import Sequence

    from omnibase_infra.handlers.handler_lab_build_attest import HandlerLabBuildAttest
    from omnibase_infra.models.model_lab_build_attest_request import (
        ModelLabBuildAttestRequest,
    )
    from omnibase_infra.models.model_lab_shadow_roll_request import (
        ModelLabShadowRollRequest,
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

#: OMN-27641. The recipes of the two companion images a merge build pushes beside the
#: runtime, the same ones ``deploy_agent.lab_overlay`` builds them from (that module cannot
#: be imported here): infra-migrate from the merged tree, onex-api FROM the runtime image
#: just built.
MIGRATE_DOCKERFILE = "docker/Dockerfile.migrate"
MIGRATE_CONTEXT = "."
API_DOCKERFILE = "docker/onex-api/Dockerfile"
API_CONTEXT = "docker/onex-api"
API_RUNTIME_IMAGE_BUILD_ARG = "RUNTIME_IMAGE"
API_REVISION_LABEL = "org.opencontainers.image.revision"
API_SOURCE_LABEL = "ai.omninode.image.source-repo"

NODE_CONTRACT = "src/omnibase_infra/nodes/node_lab_shadow_roll_effect/contract.yaml"

_SIBLINGS = (
    "models/model_lab_build_attest_request.py",
    "models/model_lab_build_attest_result.py",
    "handlers/handler_lab_build_attest.py",
    "models/model_onex_api_image_build_request.py",
    "models/model_onex_api_image_build_result.py",
    "handlers/handler_onex_api_image_build.py",
    "models/model_lab_shadow_roll_check.py",
    "models/model_lab_shadow_roll_request.py",
    "models/model_lab_shadow_roll_result.py",
    "handlers/handler_lab_shadow_roll.py",
    "handlers/handler_lab_shadow_roll_queue.py",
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


def merge_build_source(
    env: Mapping[str, str], lane: str, sha: str
) -> tuple[str, str] | None:
    """The sha and the runtime image a lane's merge build pushes, or ``None``.

    OMN-27641. ``DEPLOY_AGENT_LAB_MERGE_BUILD_SOURCES`` names, per lane, the image
    that lane's build step leaves (``lane=image,lane=image``); the lane and image
    names are the host's and never this repository's. Every lane it names pushes,
    not the dev lane alone: under OMN-27238 a merge to dev rebuilds the integration
    lane and the dev lane runs only a promoted build, so a dev-only fence pushed
    nothing. A lane it does not name, ``DEPLOY_AGENT_LAB_OVERLAY=off`` and a sha
    that is not an exact 40-character commit push nothing.
    """
    sources = dict(
        item.strip().split("=", 1)
        for item in (env.get("DEPLOY_AGENT_LAB_MERGE_BUILD_SOURCES") or "").split(",")
        if "=" in item
    )
    source = sources.get(lane, "").strip()
    if not source:
        logger.info(
            "merge-build push skipped: lane %s has no image in "
            "DEPLOY_AGENT_LAB_MERGE_BUILD_SOURCES",
            lane,
        )
        return None
    if env.get("DEPLOY_AGENT_LAB_OVERLAY", "on").lower() == "off":
        logger.info("merge-build push DISABLED by DEPLOY_AGENT_LAB_OVERLAY=off")
        return None
    if len(sha) != 40:
        logger.warning("merge-build push skipped: build sha %r is not 40 chars", sha)
        return None
    return sha, source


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
        # OMN-27641. The merge-build push has a thread of its own: it is not a roll, and
        # a push that waits behind a roll that takes most of an hour is the staleness
        # this exists to end.
        self._attest_pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="deploy-agent-attest"
        )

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

    def build_pushed(self, agent: object, cmd: object) -> None:
        """The agent's one call after the build step: push and attest this build.

        ``agent`` is the deploy agent and ``cmd`` its rebuild request; both live in
        ``scripts/deploy-agent``, which this package cannot import, so the few members
        read here are fetched by name. A lab lane's build only (``merge_build_source``
        names the image that lane built), and never for a pinned-image restore, which
        builds nothing. Never raises.
        """
        try:
            if attrgetter("pinned_images")(cmd):
                return
            pushed = merge_build_source(
                self._env,
                str(attrgetter("runtime_lane")(cmd)),
                str(attrgetter("_current_git_sha")(agent)),
            )
            if pushed is None:
                return
            sha, source = pushed
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            self.push_attest(
                sha, stamp, attrgetter("_lab_overlay_applier")(agent)(), source=source
            )
        except Exception:
            logger.exception(
                "the merge-build push for %s could not start "
                "friction_type=lab_build_attest_failed",
                getattr(cmd, "correlation_id", None),
            )

    def push_attest(
        self,
        sha: str,
        stamp: str,
        applier: ProtocolLabShadowRollApplier | None = None,
        *,
        source: str = "omnibase-infra-omninode-runtime:latest",
    ) -> None:
        """Push this merge build's runtime image and attest it, from the build step.

        OMN-27641. Called once the build step has produced the image, before and
        independent of the lane's health verdict. The two quick reads (the unique tag and
        the image's ``build-provenance.json``) run here, on the caller's thread, because
        the next job overwrites ``:latest``; the push runs on its own thread. Never raises.
        """
        if not self.enabled():
            logger.info("lab merge-build push disabled; no attestation for %s", sha)
            return
        try:
            applier = applier or self._applier_factory()
            load_siblings()

            def run_command(
                argv: Sequence[str], **kwargs: object
            ) -> subprocess.CompletedProcess[str]:
                return applier._run(argv, check=False, **kwargs)

            short = int(self._settings["command_timeout_seconds"])
            tag = f"{stamp}-{sha[:8]}"
            local = f"omnibase-infra-omninode-runtime:{tag}"
            tagged = run_command(["docker", "tag", source, local], timeout=short)
            if tagged.returncode != 0:
                raise RuntimeError(f"docker tag {source} failed: {tagged.stderr}")
            read = run_command(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--entrypoint",
                    "cat",
                    local,
                    "/app/build-provenance.json",
                ],
                timeout=short,
            )
            if read.returncode != 0:
                raise RuntimeError(f"build-provenance.json unreadable: {read.stderr}")
            provenance = json.loads(read.stdout)
            # The merged tree is only at this sha now, so the migrate bundle is built on
            # this thread; a failed build raises and nothing is pushed.
            migrate = f"omnibase-infra-migrate:{tag}"
            applier.build_and_import(
                tree=applier.repo_dir,
                dockerfile=MIGRATE_DOCKERFILE,
                context=MIGRATE_CONTEXT,
                target=migrate,
                timeout=int(self._settings["migrate_build_timeout_seconds"]),
            )
            prefix = self._text("DEPLOY_AGENT_LAB_MERGE_BUILD_PREFIX")
            if not prefix:
                raise RuntimeError(
                    "DEPLOY_AGENT_LAB_MERGE_BUILD_PREFIX is not set; "
                    "the registry namespace lives in the host's environment"
                )
            from omnibase_infra.models.model_lab_build_attest_request import (
                ModelLabBuildAttestRequest,
            )

            request = ModelLabBuildAttestRequest(
                tag=tag,
                images={"omninode-runtime": local, "infra-migrate": migrate},
                provenance=provenance,
                push_registry=self._env.get("DEPLOY_AGENT_LAB_REGISTRY_PUSH")
                or self._settings["push_registry"],
                repository_prefix=prefix,
                attestation_dir=Path(
                    self._env.get("DEPLOY_AGENT_LAB_ATTESTATION_DIR")
                    or self._state_dir / "lab-attestations"
                ),
                command_timeout_seconds=int(self._settings["command_timeout_seconds"]),
                push_timeout_seconds=int(self._settings["push_timeout_seconds"]),
            )
            from omnibase_infra.handlers.handler_lab_build_attest import (
                HandlerLabBuildAttest,
            )

            handler = HandlerLabBuildAttest(run=run_command)

            def build_api_then_push() -> None:
                """Build onex-api FROM the runtime just built, then push all three or none."""
                try:
                    from omnibase_infra.handlers.handler_onex_api_image_build import (
                        build_onex_api_image,
                    )
                    from omnibase_infra.models.model_onex_api_image_build_request import (
                        ModelOnexApiImageBuildRequest,
                    )

                    tree = (
                        self._state_dir
                        / "lab-overlay"
                        / "work"
                        / f"merge-build-{request.tag}"
                    )
                    revision = applier.archive_overlay(tree)
                    built = build_onex_api_image(
                        applier._run,
                        ModelOnexApiImageBuildRequest(
                            sha=sha,
                            stamp=stamp,
                            capture_sha=sha,
                            runtime_image=local,
                            source_tree=tree,
                            source_revision=revision,
                            image_repository="omnibase-infra-onex-api",
                            dockerfile=API_DOCKERFILE,
                            context=API_CONTEXT,
                            runtime_image_build_arg=API_RUNTIME_IMAGE_BUILD_ARG,
                            revision_label=API_REVISION_LABEL,
                            source_label=API_SOURCE_LABEL,
                            source_repo=tree.name,
                            timeout_seconds=int(
                                self._settings["api_build_timeout_seconds"]
                            ),
                        ),
                    )
                    if not built.built:
                        logger.error(
                            "merge-build onex-api image for %s not built, nothing pushed: %s "
                            "friction_type=lab_build_attest_failed",
                            request.tag,
                            built.reason,
                        )
                        return
                    self._attest_one(
                        handler,
                        request.model_copy(
                            update={
                                "images": {**request.images, "onex-api": built.image}
                            }
                        ),
                    )
                except Exception:
                    logger.exception(
                        "merge-build onex-api image for %s raised, nothing pushed "
                        "friction_type=lab_build_attest_failed",
                        request.tag,
                    )

            self._attest_pool.submit(build_api_then_push)
        except Exception:
            logger.exception(
                "could not queue the merge-build push for %s "
                "friction_type=lab_build_attest_failed",
                sha,
            )

    @staticmethod
    def _attest_one(
        handler: HandlerLabBuildAttest, request: ModelLabBuildAttestRequest
    ) -> None:
        result = handler.handle(request)
        if result.ok:
            logger.info("lab build attest %s: %s", request.tag, result.evidence)
        else:
            logger.error(
                "lab build attest %s refused: %s friction_type=lab_build_attest_failed",
                request.tag,
                result.evidence,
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

    def shutdown(self) -> None:
        """Stop taking work. A roll in flight is not waited on (the apply is idempotent)."""
        self._queue.shutdown()
        self._attest_pool.shutdown(wait=False)
