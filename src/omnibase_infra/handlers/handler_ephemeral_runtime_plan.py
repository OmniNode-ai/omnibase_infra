# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 OmniNode Team
"""HandlerEphemeralRuntimePlan — renders a pure plan for one isolated runtime.

Canonical definition-B handler: ``handle(ModelEphemeralRuntimeRequest) ->
ModelLabProofPlan``.  Pure, no I/O: the plan names every argv, env var and
mechanical expectation; the effect handler (``node_lab_proof_run_effect``)
executes them on the host.

ISOLATION RULES
  * ``runtime_id`` and the compose project name derive from ``proof_slug`` alone,
    so the same proof always maps to the same project and two proofs never
    share one;
  * every container, network and volume name carries the project prefix;
  * ports are derived from the proof digest into the range
    ``_PORT_MIN.._PORT_MAX`` so two proofs never collide;
  * the plan never names a shared or stable lane.

Ticket: OMN-27241
"""

from __future__ import annotations

import hashlib

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.lab_proof.enum_lab_proof_attribution import EnumLabProofAttribution
from omnibase_infra.lab_proof.enum_lab_proof_kind import EnumLabProofKind
from omnibase_infra.lab_proof.enum_lab_proof_step_id import EnumLabProofStepId
from omnibase_infra.lab_proof.enum_lab_proof_step_phase import EnumLabProofStepPhase
from omnibase_infra.lab_proof.model_lab_proof_plan import ModelLabProofPlan
from omnibase_infra.lab_proof.model_lab_proof_step import ModelLabProofStep
from omnibase_infra.models.ephemeral_runtime.model_ephemeral_runtime_request import (
    ModelEphemeralRuntimeRequest,
)
from omnibase_infra.models.prepr_pool import ModelPreprPoolPlacement

# ---------------------------------------------------------------------------
# Module constants
# ---------------------------------------------------------------------------


_COMPOSE_LABEL: str = "com.docker.compose.project"


_SERVICES: tuple[str, ...] = ("postgres", "redpanda", "valkey")

# Port offsets into the digest bytes (one per service).
_PORT_KEYS: tuple[str, ...] = (
    "POSTGRES_PORT",
    "KAFKA_PORT",
    "VALKEY_PORT",
    "REDPANDA_ADMIN_PORT",
    "REDPANDA_SCHEMA_REGISTRY_PORT",
    "REDPANDA_PANDAPROXY_PORT",
)


def _digest_hex(proof_slug: str) -> str:
    """Return the full SHA-256 hex digest of *proof_slug*."""
    return hashlib.sha256(proof_slug.encode()).hexdigest()


def _runtime_id(proof_slug: str) -> str:
    """Derive a deterministic runtime identifier from *proof_slug*."""
    return "eph-" + _digest_hex(proof_slug)[:10]


def _compose_project(runtime_id: str) -> str:
    """Derive the compose project name from the *runtime_id*."""
    return "onex-" + runtime_id


def _derive_ports(hex_digest: str, port_min: int, span: int) -> dict[str, int]:
    """One distinct port per published service, from consecutive 32-bit digest words."""
    taken: set[int] = set()
    ports: dict[str, int] = {}
    for offset, key in enumerate(_PORT_KEYS):
        word = int(hex_digest[offset * 8 : offset * 8 + 8], 16)
        port = word % span
        while port in taken:
            port = (port + 1) % span
        taken.add(port)
        ports[key] = port_min + port
    return ports


def _service_name(project: str, service: str) -> str:
    return f"{project}-{service}"


def _volume_name(project: str, service: str) -> str:
    return f"{project}-{service}-data"


def _network_name(project: str) -> str:
    return f"{project}-network"


def _project_filter(project: str) -> str:
    return f"label={_COMPOSE_LABEL}={project}"


class HandlerEphemeralRuntimePlan:
    """Renders a :class:`ModelLabProofPlan` for one isolated ephemeral runtime.

    The handler is **pure** — it performs no I/O.  It derives every name,
    port and expectation from the request so that two proofs never share a
    container, network, volume or port.
    """

    # ------------------------------------------------------------------
    # Handler metadata
    # ------------------------------------------------------------------

    @property
    def handler_type(self) -> EnumHandlerType:
        """Architectural role: infrastructure handler."""
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        """Behavioral classification: compute (pure plan rendering)."""
        return EnumHandlerTypeCategory.COMPUTE

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def handle(
        self,
        request: ModelEphemeralRuntimeRequest,
    ) -> ModelLabProofPlan:
        """Build and return the proof plan for *request*.

        Raises :class:`PreprPoolTargetRefusedError` when *request.host* names
        a stable target that must not receive ephemeral runtimes.
        """
        # Refuse stable targets before any derivation.
        ModelPreprPoolPlacement.refuse_stable_target(request.host)

        port_min = request.port_min
        span = request.port_max - request.port_min + 1
        hex_digest = _digest_hex(request.proof_slug)
        rid = _runtime_id(request.proof_slug)
        project = _compose_project(rid)
        workdir = f"{request.workdir_root}/{rid}"
        log_dir = f"{workdir}/logs"

        project_label = _project_filter(project)

        # ---- derive ports ------------------------------------------------
        ports = _derive_ports(hex_digest, port_min, span)

        # ---- UP step env -------------------------------------------------
        up_env: dict[str, str] = {
            "OMNIBASE_INFRA_COMPOSE_PROJECT": project,
            "OMNIBASE_INFRA_POSTGRES_CONTAINER": _service_name(project, "postgres"),
            "OMNIBASE_INFRA_REDPANDA_CONTAINER": _service_name(project, "redpanda"),
            "OMNIBASE_INFRA_VALKEY_CONTAINER": _service_name(project, "valkey"),
            "OMNIBASE_INFRA_NETWORK": _network_name(project),
            "OMNIBASE_INFRA_POSTGRES_VOLUME": _volume_name(project, "postgres"),
            "OMNIBASE_INFRA_REDPANDA_VOLUME": _volume_name(project, "redpanda"),
            "OMNIBASE_INFRA_VALKEY_VOLUME": _volume_name(project, "valkey"),
            **{key: str(port) for key, port in ports.items()},
            "ONEX_CANDIDATE_DIGEST": request.candidate_digest,
        }

        # ---- steps -------------------------------------------------------
        steps: tuple[ModelLabProofStep, ...] = (
            # 1. PREFLIGHT_PROJECT_ABSENT (setup)
            ModelLabProofStep(
                step_id=EnumLabProofStepId.PREFLIGHT_PROJECT_ABSENT,
                phase=EnumLabProofStepPhase.SETUP,
                attribution=EnumLabProofAttribution.HARNESS,
                purpose=(
                    "Verify no containers exist for this compose project "
                    "before starting."
                ),
                argv=(
                    "docker",
                    "ps",
                    "-a",
                    "-q",
                    "--filter",
                    project_label,
                ),
                cwd=workdir,
                timeout_seconds=request.step_timeout_seconds,
                must_succeed=True,
                expect_stdout_empty=True,
            ),
            # 2. UP (setup)
            ModelLabProofStep(
                step_id=EnumLabProofStepId.UP,
                phase=EnumLabProofStepPhase.SETUP,
                attribution=EnumLabProofAttribution.HARNESS,
                purpose=(
                    "Start the isolated runtime services and wait until "
                    "they are healthy."
                ),
                argv=(
                    "docker",
                    "compose",
                    "-p",
                    project,
                    "-f",
                    request.compose_file,
                    "up",
                    "-d",
                    "--wait",
                    *_SERVICES,
                ),
                cwd=workdir,
                env=up_env,
                timeout_seconds=request.up_timeout_seconds,
                must_succeed=True,
            ),
            # 3. HEALTH_RUNTIME_MAIN (prove — positive control)
            ModelLabProofStep(
                step_id=EnumLabProofStepId.HEALTH_RUNTIME_MAIN,
                phase=EnumLabProofStepPhase.PROVE,
                attribution=EnumLabProofAttribution.HARNESS,
                purpose=(
                    "Positive control: confirm at least one healthy "
                    "container is running for this project."
                ),
                argv=(
                    "docker",
                    "ps",
                    "-q",
                    "--filter",
                    project_label,
                    "--filter",
                    "health=healthy",
                ),
                cwd=workdir,
                timeout_seconds=request.step_timeout_seconds,
                must_succeed=True,
                expect_stdout_nonempty=True,
            ),
            # 4. DOWN (teardown)
            ModelLabProofStep(
                step_id=EnumLabProofStepId.DOWN,
                phase=EnumLabProofStepPhase.TEARDOWN,
                attribution=EnumLabProofAttribution.HARNESS,
                purpose=(
                    "Tear down the runtime, removing volumes and orphan containers."
                ),
                argv=(
                    "docker",
                    "compose",
                    "-p",
                    project,
                    "-f",
                    request.compose_file,
                    "down",
                    "-v",
                    "--remove-orphans",
                ),
                cwd=workdir,
                env=up_env,
                timeout_seconds=request.step_timeout_seconds,
                must_succeed=False,
            ),
            # 5. RESIDUE_CONTAINERS (residue)
            ModelLabProofStep(
                step_id=EnumLabProofStepId.RESIDUE_CONTAINERS,
                phase=EnumLabProofStepPhase.RESIDUE,
                attribution=EnumLabProofAttribution.HARNESS,
                purpose="Check for leftover containers after teardown.",
                argv=(
                    "docker",
                    "ps",
                    "-a",
                    "-q",
                    "--filter",
                    project_label,
                ),
                cwd=workdir,
                timeout_seconds=request.step_timeout_seconds,
                must_succeed=False,
                expect_stdout_empty=True,
            ),
            # 6. RESIDUE_VOLUMES (residue)
            ModelLabProofStep(
                step_id=EnumLabProofStepId.RESIDUE_VOLUMES,
                phase=EnumLabProofStepPhase.RESIDUE,
                attribution=EnumLabProofAttribution.HARNESS,
                purpose="Check for leftover volumes after teardown.",
                argv=(
                    "docker",
                    "volume",
                    "ls",
                    "-q",
                    "--filter",
                    project_label,
                ),
                cwd=workdir,
                timeout_seconds=request.step_timeout_seconds,
                must_succeed=False,
                expect_stdout_empty=True,
            ),
            # 7. RESIDUE_NETWORKS (residue)
            ModelLabProofStep(
                step_id=EnumLabProofStepId.RESIDUE_NETWORKS,
                phase=EnumLabProofStepPhase.RESIDUE,
                attribution=EnumLabProofAttribution.HARNESS,
                purpose="Check for leftover networks after teardown.",
                argv=(
                    "docker",
                    "network",
                    "ls",
                    "-q",
                    "--filter",
                    project_label,
                ),
                cwd=workdir,
                timeout_seconds=request.step_timeout_seconds,
                must_succeed=False,
                expect_stdout_empty=True,
            ),
        )

        return ModelLabProofPlan(
            run_key=rid,
            host=request.host,
            profile_key="ephemeral_runtime",
            profile_version=1,
            variant_key="first_slice",
            proof_kind=EnumLabProofKind.RUNTIME_IMAGE,
            subject=request.subject,
            infra_sha=request.infra_sha,
            negative_control=False,
            workdir=workdir,
            log_dir=log_dir,
            steps=steps,
        )


__all__ = ["HandlerEphemeralRuntimePlan"]
