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
import time
import uuid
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

    from pydantic import BaseModel, JsonValue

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
#: OMN-27930. The registry repository (under the merge-build prefix) and the local image name of
#: the cloud-migrate bundle, built from the overlay tree under the merge tag.
CLOUD_MIGRATE_IMAGE_NAME = "omninode-cloud-migrate"
MIGRATE_CONTEXT = "."
API_DOCKERFILE = "docker/onex-api/Dockerfile"
API_CONTEXT = "docker/onex-api"
API_RUNTIME_IMAGE_BUILD_ARG = "RUNTIME_IMAGE"
API_REVISION_LABEL = "org.opencontainers.image.revision"
API_SOURCE_LABEL = "ai.omninode.image.source-repo"

NODE_CONTRACT = "src/omnibase_infra/nodes/node_lab_shadow_roll_effect/contract.yaml"
READING_CONTRACT = (
    "src/omnibase_infra/nodes/node_deploy_job_reading_effect/contract.yaml"
)
#: OMN-27641. Where a merge build's push leaves its state for its job's reading, per job.
PUSH_RECORD_DIR = "merge-build-push"

_STORE_READER = "nodes/node_setup_local_provision_effect/runtime_host_store_env.py"

_SIBLINGS = (
    "models/model_lab_build_attest_request.py",
    "models/model_lab_build_attest_result.py",
    _STORE_READER,
    "handlers/handler_lab_build_attest.py",
    "models/model_deploy_job_reading_request.py",
    "models/model_deploy_job_reading_result.py",
    "handlers/handler_deploy_job_reading.py",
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


def merge_build_skip_reason(env: Mapping[str, str], lane: str, sha: str) -> str:
    """Why a merge build pushes nothing, or ``""`` when it pushes (OMN-27641)."""
    sources = dict(
        item.strip().split("=", 1)
        for item in (env.get("DEPLOY_AGENT_LAB_MERGE_BUILD_SOURCES") or "").split(",")
        if "=" in item
    )
    if not sources.get(lane, "").strip():
        return "no-source-image"
    if env.get("DEPLOY_AGENT_LAB_OVERLAY", "on").lower() == "off":
        return "overlay-off"
    if len(sha) != 40:
        return "sha-not-40-chars"
    return ""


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


def _env_text(env: Mapping[str, str], name: str) -> str:
    return (env.get(name) or "").strip()


def _append_row(
    reading_settings: Mapping[str, JsonValue], env: Mapping[str, str], row: str
) -> str:
    """The default row sink: the ledger append the job reading uses; ``""`` or why not."""
    load_siblings()
    from omnibase_infra.handlers.handler_deploy_job_reading import (
        append_ledger_row,
    )

    request_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"onex:merge-build-push:{row}"))
    return append_ledger_row(reading_settings, env, row, request_id)


def _write_push_state(
    state_dir: Path,
    job: str,
    result: str,
    tag: str,
    *,
    registry: str = "",
    repository: str = "",
) -> None:
    """The job's push state, which its reading reads (``pending`` until a final result).

    It also names the registry and repository the tag was pushed to, so the reading can
    ask that registry for the tag without holding the host's settings.
    """
    if not job:
        return
    directory = state_dir / PUSH_RECORD_DIR
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{job}.json"
    record: dict[str, object] = {"started_at": time.time()}
    if path.exists():
        record = json.loads(path.read_text(encoding="utf-8"))
    record["result"] = result
    record["tag"] = tag or record.get("tag", "")
    record["registry"] = registry or record.get("registry", "")
    record["repository"] = repository or record.get("repository", "")
    path.write_text(json.dumps(record), encoding="utf-8")


def _read_push_secret(
    env: Mapping[str, str], settings: Mapping[str, JsonValue], key: str
) -> str:
    """The registry push secret, read by reference from the dev store.

    The unit environment holds the secret itself or names the store KEY; the value is read through the host
    identity file and is never logged or placed on a command line.
    """
    held = env.get("DEPLOY_AGENT_LAB_REGISTRY_PUSH_SECRET")
    if held:
        return held
    reader = sys.modules[
        "omnibase_infra." + _STORE_READER.removesuffix(".py").replace("/", ".")
    ]
    identity_file = Path(
        env.get("DEPLOY_AGENT_HOST_IDENTITY_FILE", "~/.omnibase/.env")
    ).expanduser()
    values = reader.read_host_store(
        reader.parse_identity(identity_file.read_text()),
        {"secret": key},
        "/shared/env",
        float(str(settings["secret_read_timeout_seconds"])),
    )
    return str(values["secret"])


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
        row_sink: Callable[[str], str] | None = None,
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
        self._reading_settings = yaml.safe_load(
            (Path(repo_root) / READING_CONTRACT).read_text(encoding="utf-8")
        )["settings"]
        self._row_sink = row_sink or (
            lambda row: _append_row(self._reading_settings, self._env, row)
        )
        # OMN-27641. The merge-build push has a thread of its own: it is not a roll, and
        # a push that waits behind a roll that takes most of an hour is the staleness
        # this exists to end.
        self._attest_pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="deploy-agent-attest"
        )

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
            namespace=_env_text(self._env, "DEPLOY_AGENT_LAB_SHADOW_NAMESPACE"),
            apply_script=_env_text(self._env, "DEPLOY_AGENT_LAB_SHADOW_APPLY_SCRIPT"),
            api_repository=_env_text(
                self._env, "DEPLOY_AGENT_LAB_SHADOW_API_REPOSITORY"
            ),
            cloud_migrate_repository=_env_text(
                self._env, "DEPLOY_AGENT_LAB_SHADOW_CLOUD_MIGRATE_REPOSITORY"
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

    def _publish_push(
        self,
        job: str,
        sha: str,
        result: str,
        *,
        tag: str = "",
        digests: Mapping[str, str] | None = None,
        step: str = "",
        error: str = "",
        reason: str = "",
        track: bool = True,
    ) -> None:
        """Publish the merge build's one ``merge-build-push`` row and leave its state. Never raises.

        OMN-27641. Every outcome of a runtime merge build's push, the pushed, the failed (with
        the step that failed) and the skipped (with why), is a ledger row: the push used to
        swallow each failure into the agent's journal, which a lane cannot read.
        """
        try:
            load_siblings()
            from omnibase_infra.handlers.handler_deploy_job_reading import (
                merge_build_push_row,
            )

            row = merge_build_push_row(
                self._reading_settings,
                moment=datetime.now(UTC),
                job=job,
                sha=sha,
                result=result,
                tag=tag,
                digests=digests,
                step=step,
                error=error,
                reason=reason,
            )
            if track:
                _write_push_state(self._state_dir, job, result, tag)
            problem = self._row_sink(row)
            if problem:
                logger.error(
                    "merge-build push row for %s not appended: %s "
                    "friction_type=lab_build_attest_failed",
                    job,
                    problem,
                )
        except Exception:
            logger.exception(
                "merge-build push row for %s could not be built "
                "friction_type=lab_build_attest_failed",
                job,
            )

    def build_pushed(self, agent: object, cmd: object) -> None:
        """The agent's one call after the build step: push and attest this build.

        ``agent`` is the deploy agent and ``cmd`` its rebuild request; both live in
        ``scripts/deploy-agent``, which this package cannot import, so the few members
        read here are fetched by name. A lab lane's build only (``merge_build_source``
        names the image that lane built), and never for a pinned-image restore, which
        builds nothing; each of those is a ``skipped`` row naming why. Never raises.
        """
        job = str(getattr(cmd, "correlation_id", ""))
        sha = ""
        try:
            sha = str(attrgetter("_current_git_sha")(agent))
            if attrgetter("pinned_images")(cmd):
                self._publish_push(
                    job, sha, "skipped", reason="pinned-restore", track=False
                )
                return
            lane = str(attrgetter("runtime_lane")(cmd))
            pushed = merge_build_source(self._env, lane, sha)
            if pushed is None:
                self._publish_push(
                    job,
                    sha,
                    "skipped",
                    reason=merge_build_skip_reason(self._env, lane, sha),
                    track=merge_build_skip_reason(self._env, lane, sha)
                    != "no-source-image",
                )
                return
            sha, source = pushed
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            self.push_attest(
                sha,
                stamp,
                attrgetter("_lab_overlay_applier")(agent)(),
                source=source,
                job=job,
            )
        except Exception as exc:
            logger.exception(
                "the merge-build push for %s could not start "
                "friction_type=lab_build_attest_failed",
                job,
            )
            self._publish_push(job, sha, "failed", step="start", error=str(exc))

    def push_attest(
        self,
        sha: str,
        stamp: str,
        applier: ProtocolLabShadowRollApplier | None = None,
        *,
        source: str = "omnibase-infra-omninode-runtime:latest",
        job: str = "",
    ) -> None:
        """Push this merge build's runtime image and attest it, from the build step.

        OMN-27641. Called once the build step has produced the image, before and
        independent of the lane's health verdict. The two quick reads (the unique tag and
        the image's ``build-provenance.json``) run here, on the caller's thread, because
        the next job overwrites ``:latest``; the push runs on its own thread. Never raises.
        Every outcome is one ``merge-build-push`` row: ``failed`` names the step that failed.
        """
        if not self.enabled():
            logger.info("lab merge-build push disabled; no attestation for %s", sha)
            self._publish_push(
                job, sha, "skipped", reason="shadow-roll-off", track=False
            )
            return
        tag = f"{stamp}-{sha[:8]}"
        step = "tag"
        try:
            registry = str(
                self._env.get("DEPLOY_AGENT_LAB_REGISTRY_PUSH")
                or self._settings["push_registry"]
            )
            _write_push_state(
                self._state_dir,
                job,
                "pending",
                tag,
                registry=registry,
                repository=f"{_env_text(self._env, 'DEPLOY_AGENT_LAB_MERGE_BUILD_PREFIX')}/omninode-runtime",
            )
            applier = applier or self._applier_factory()
            load_siblings()

            def run_command(
                argv: Sequence[str], **kwargs: object
            ) -> subprocess.CompletedProcess[str]:
                if "input" in kwargs:
                    # A command that takes the push secret on stdin runs on the
                    # applier's own runner, which carries stdin and its environment.
                    return attrgetter("_runner")(applier)(
                        list(argv),
                        capture_output=True,
                        text=True,
                        env=dict(attrgetter("env")(applier)),
                        check=False,
                        **kwargs,
                    )
                return applier._run(argv, check=False, **kwargs)

            prefix = _env_text(self._env, "DEPLOY_AGENT_LAB_MERGE_BUILD_PREFIX")
            if not prefix:
                step = "settings"
                raise RuntimeError(
                    "DEPLOY_AGENT_LAB_MERGE_BUILD_PREFIX is not set; "
                    "the registry namespace lives in the host's environment"
                )
            short = int(self._settings["command_timeout_seconds"])
            local = f"omnibase-infra-omninode-runtime:{tag}"
            tagged = run_command(["docker", "tag", source, local], timeout=short)
            if tagged.returncode != 0:
                raise RuntimeError(f"docker tag {source} failed: {tagged.stderr}")
            step = "provenance"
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
            step = "migrate-build"
            migrate = f"omnibase-infra-migrate:{tag}"
            applier.build_and_import(
                tree=applier.repo_dir,
                dockerfile=MIGRATE_DOCKERFILE,
                context=MIGRATE_CONTEXT,
                target=migrate,
                timeout=int(self._settings["migrate_build_timeout_seconds"]),
            )
            step = "attest"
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
                push_username=_env_text(
                    self._env, "DEPLOY_AGENT_LAB_REGISTRY_PUSH_USER"
                ),
                push_secret_key=_env_text(
                    self._env, "DEPLOY_AGENT_LAB_REGISTRY_PUSH_SECRET_KEY"
                ),
            )
            from omnibase_infra.handlers.handler_lab_build_attest import (
                HandlerLabBuildAttest,
            )

            handler = HandlerLabBuildAttest(
                run=run_command,
                read_secret=lambda key: _read_push_secret(
                    self._env, self._settings, key
                ),
            )

            def build_api_then_push() -> None:
                """Build onex-api FROM the runtime just built, then push all three or none."""
                api_step = "overlay-archive"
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
                    api_step = "api-build"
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
                        self._publish_push(
                            job,
                            sha,
                            "failed",
                            tag=request.tag,
                            step="api-build",
                            error=built.reason,
                        )
                        return
                    # OMN-27930. The lab roll resolves cloud-migrate to the roll's own
                    # tag, and a merge build that never pushed it left the roll to take
                    # the newest older bundle (the missing column of 2026-12-19). It is
                    # built from the overlay tree just archived, the same recipe the
                    # repair build uses, and pushed with the rest or not at all.
                    api_step = "cloud-migrate-build"
                    cloud_migrate = f"{CLOUD_MIGRATE_IMAGE_NAME}:{request.tag}"
                    applier.build_and_import(
                        tree=tree,
                        dockerfile=MIGRATE_DOCKERFILE,
                        context=MIGRATE_CONTEXT,
                        target=cloud_migrate,
                        timeout=int(self._settings["migrate_build_timeout_seconds"]),
                    )
                    api_step = "attest"
                    self._attest_one(
                        handler,
                        request.model_copy(
                            update={
                                "images": {
                                    **request.images,
                                    "onex-api": built.image,
                                    CLOUD_MIGRATE_IMAGE_NAME: cloud_migrate,
                                }
                            }
                        ),
                        job=job,
                        sha=sha,
                    )
                except Exception as exc:
                    logger.exception(
                        "merge-build onex-api image for %s raised, nothing pushed "
                        "friction_type=lab_build_attest_failed",
                        request.tag,
                    )
                    self._publish_push(
                        job,
                        sha,
                        "failed",
                        tag=request.tag,
                        step=api_step,
                        error=str(exc),
                    )

            self._attest_pool.submit(build_api_then_push)
        except Exception as exc:
            logger.exception(
                "could not queue the merge-build push for %s "
                "friction_type=lab_build_attest_failed",
                sha,
            )
            self._publish_push(job, sha, "failed", tag=tag, step=step, error=str(exc))

    def _attest_one(
        self,
        handler: HandlerLabBuildAttest,
        request: ModelLabBuildAttestRequest,
        *,
        job: str,
        sha: str,
    ) -> None:
        result = handler.handle(request)
        if result.ok:
            logger.info("lab build attest %s: %s", request.tag, result.evidence)
            digests: dict[str, str] = {}
            if result.attestation_path is not None:
                recorded = json.loads(result.attestation_path.read_text("utf-8"))
                digests = {str(k): str(v) for k, v in recorded["digests"].items()}
            self._publish_push(job, sha, "pushed", tag=request.tag, digests=digests)
        else:
            logger.error(
                "lab build attest %s refused: %s friction_type=lab_build_attest_failed",
                request.tag,
                result.evidence,
            )
            self._publish_push(
                job,
                sha,
                "failed",
                tag=request.tag,
                step="attest",
                error=result.evidence,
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
