# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
# Main orchestrator. Single-job concurrency. Runs consumer + health + publisher concurrently.

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

from aiohttp import web

from deploy_agent.accept_backlog import (
    DEFAULT_SAMPLE_INTERVAL_SECONDS,
    DEFAULT_UNDRAINED_BOUND_SECONDS,
    AcceptBacklogWatchdog,
    read_accept_queue,
)
from deploy_agent.coalesce import GitAncestryResolver, ModelSupersession
from deploy_agent.consumer import DeployConsumer
from deploy_agent.events import (
    TOPIC_REBUILD_REJECTED,
    TOPIC_REBUILD_REQUESTED,
    DeployInProgressError,
    EnumJobNotStarted,
    EnumOnexApiDeliveryResult,
    EnumRejectionReason,
    EnumRuntimeLane,
    EnumSelfUpdateBoundary,
    ModelDevLaneDrift,
    ModelDevTagHeartbeat,
    ModelLaneMirrorReceipt,
    ModelOnexApiDelivery,
    ModelRebuildRejected,
    ModelRebuildRequested,
    ModelRejectionNotice,
    Phase,
    PhaseStatus,
    Scope,
)
from deploy_agent.executor import (
    ADOPTION_MODULE,
    DEPLOY_AGENT_DIR,
    REPO_DIR,
    SCOPE_BUNDLES,
    DeployExecutor,
    DeployRolledBackError,
    DevBootGuard,
    DevLaneMigrationPreflightError,
    EnumInstancePhase,
    VerificationFailedError,
    _compose_file_args,
    active_deploy_lane,
    active_dev_instance,
    assert_prod_request_has_stability_digest,
    capture_rollback_point,
    lane_config_for,
    lane_runs_phase,
    load_dev_boot_guard,
    read_applied_migration_fingerprint,
    read_checkout_migration_fingerprint,
    resolve_prod_target_service,
    restore_rollback_point,
    select_dev_instance,
    set_lane_overlay_clone,
)
from deploy_agent.executor import _run as run_command
from deploy_agent.executor import deliver_dev_boot_reports as deliver_reports
from deploy_agent.health import create_health_app
from deploy_agent.host_slot import (
    HostSlotHeldError,
    host_slot_from_env,
    job_lease,
    verify_window_from_env,
)
from deploy_agent.idle_converge import (
    CHECK_INTERVAL_SECONDS as IDLE_CONVERGE_CHECK_INTERVAL_SECONDS,
)
from deploy_agent.idle_converge import (
    DEV_TAG_HEARTBEAT_INTERVAL,
    EnumIdleConvergeVerdict,
    EnumIdleRestoreVerdict,
    EnumRuntimePresence,
    EnumStabilityFollowVerdict,
    ModelDevTag,
    ModelIdleConvergeDecision,
    ModelIdleConvergeInputs,
    ModelIdleRestoreInputs,
    ModelStabilityFollowDecision,
    ModelStabilityFollowInputs,
    contains_commit,
    converge_command,
    decide_restore,
    decide_stability_follow,
    dev_lane_drift,
    dev_tag_behind_since,
    dev_tag_heartbeat,
    load_probe_windows,
    next_behind_since,
    probe_blocking,
    read_dev_head,
    read_dev_tags,
    read_lane_presence,
    read_running_image,
    read_running_ref,
    restore_command,
    select_dev_ran_tag,
    stability_follow_command,
)
from deploy_agent.idle_converge import (
    FOLLOWED_REPOSITORIES as IDLE_CONVERGE_REPOSITORIES,
)
from deploy_agent.idle_converge import decide as decide_idle_converge
from deploy_agent.job_state import EnumJobSettlingStage, JobState, JobStore
from deploy_agent.kafka_config import load_deploy_agent_kafka_config_from_env
from deploy_agent.lab_overlay import (
    API_BUILD_TIMEOUT_SECONDS,
    API_CONTEXT,
    API_DOCKERFILE,
    API_IMAGE_NAME,
    API_REVISION_LABEL,
    API_RUNTIME_IMAGE_BUILD_ARG,
    API_SOURCE_LABEL,
    LabOverlayApplier,
    ModelLabOverlayCapture,
)
from deploy_agent.lag_refresher import (
    DEFAULT_REFRESH_INTERVAL_SECONDS,
    LagRefresher,
)
from deploy_agent.lane_lock_client import (
    DEFAULT_LANE_LOCK_TIMEOUT_SECONDS,
    LaneLockContendedError,
    lane_lock,
)
from deploy_agent.lane_policy import (
    MERGED_REF_LANES,
    SUPERSEDING_LANES,
    follows_stability,
    is_lab_dev_fence,
    load_allowed_lanes_from_env,
)
from deploy_agent.lineage_fence import DockerProvenanceReader, GitRefResolver
from deploy_agent.load_gate import (
    EnumLoadGateVerdict,
    LoadGate,
    load_gate_for_instance,
)
from deploy_agent.loaded_code import record_loaded_code_sha
from deploy_agent.lock import single_flight_lock
from deploy_agent.publisher import (
    PublishCircuitBreaker,
    build_completion_payload,
    publish_dev_lane_drift,
    publish_dev_tag_heartbeat,
    publish_result,
)
from deploy_agent.queue_depth import LagSampler
from deploy_agent.routing import (
    AGENT_CLONE_ROOT,
    ROUTED_LANES,
    ModelLaneFlags,
    build_router_from_env,
    lane_flags_for_instance,
)
from deploy_agent.tracking_ref import (
    DEV_TAG_FOLLOWED_REPOSITORIES,
    load_tracking_remote_ref_from_env,
)
from deploy_agent.unit_drift import check_units, load_manifest, report
from omnibase_infra.topics.topic_namespace import apply_topic_namespace

logger = logging.getLogger(__name__)


def _unit_drift_report() -> dict[str, object]:
    """Expose stale installed units, or the reason observation failed (OMN-20037)."""
    try:
        agent_dir = Path(os.environ.get("DEPLOY_AGENT_DIR", DEPLOY_AGENT_DIR))
        repo_root = agent_dir.resolve().parents[1]
        hostname = socket.gethostname()
        results = check_units(
            load_manifest(repo_root / "deploy" / "unit-drift-manifest.yaml"),
            repo_root=repo_root,
            hostname=hostname,
            home=Path.home(),
        )
        return report(results, hostname)
    except Exception as exc:  # noqa: BLE001
        return {"drift": None, "reason": str(exc)}


def _runtime_container_for_lane(lane: EnumRuntimeLane) -> str:
    """The lane's main runtime container, whose image records its build (OMN-19270)."""
    return lane_config_for(lane).main_runtime_container


def _sibling_clone(repository: str) -> Path | None:
    """The clone a workspace build stages ``repository`` from, under ``OMNI_HOME``.

    ``OMNI_HOME`` has no default here, as in the executor's workspace build:
    unset, there is no clone and every read of it is unread.
    """
    if not (registry_root := os.environ.get("OMNI_HOME", "").strip()):
        return None
    return Path(registry_root) / repository


def _registered_installs() -> Any:
    """The registered branch-install rules (OMN-26300): one store, a reason for every hold."""
    module = load_dev_boot_guard(DEV_ROLL_EVENTS).registered_installs()
    legacy = os.environ.get("DEPLOY_AGENT_LEGACY_BRANCH_INSTALL_STORE", "").strip()
    return module.RegisteredInstalls(STATE_DIR, Path(legacy) if legacy else None)


def _declared_branch_install_repos() -> list[str]:
    """The repositories of the dev lane's declared branch installs; none when unreadable (OMN-17427)."""
    return list(_registered_installs().declared_repos())


def _read_dev_tags(repository: str) -> list[ModelDevTag] | None:
    """Every dev tag on ``repository``'s origin, oldest first (OMN-19998)."""
    if (clone := _sibling_clone(repository)) is None:
        return None
    return read_dev_tags(clone, AGENT_CLONE_ROOT)


def _running_contains(repository: str, ancestor: str, running_ref: str) -> bool:
    """Whether the lane's running ``repository`` commit contains ``ancestor``."""
    if (clone := _sibling_clone(repository)) is None:
        return False
    return contains_commit(clone, ancestor, running_ref)


def _web_source() -> Any:
    # OMN-22808: the web repository the estimator build declares, or None. It is
    # followed like the runtime's siblings; no repository name is written here.
    executor = sys.modules["deploy_agent.executor"]
    return executor.load_dev_boot_guard(
        "nodes.node_setup_local_provision_effect.runtime_cost_estimator_build"
    ).dev_lane_web_follow(executor, EnumRuntimeLane.DEV)


def _read_running_ref(repository: str) -> str | None:
    web = _web_source()
    if web is not None and repository == web.repository:
        ref: str | None = web.running_ref()
        return ref
    container = _runtime_container_for_lane(EnumRuntimeLane.DEV)
    return read_running_ref(container, repository)


def _read_dev_head(repository: str) -> str | None:
    # A followed repository's dev head, read in the clone its build uses.
    # OMN-19509: omnimarket's is the clone a workspace build stages from, under
    # OMNI_HOME. OMN-20867: omnibase_infra's is the deploy-source clone the git
    # phase pulls. OMN-19998: a tag-followed repository's head is its newest
    # dev-* tag on origin, and its dev branch head only while origin carries no
    # such tag. OMN-22808: the declared web source's is its branch on its url.
    web = _web_source()
    if web is not None and repository == web.repository:
        ref: str | None = web.head_ref()
        return ref
    if repository == "omnibase_infra":
        return read_dev_head(Path(REPO_DIR))
    if (clone := _sibling_clone(repository)) is None:
        return None
    if repository in DEV_TAG_FOLLOWED_REPOSITORIES:
        tags = read_dev_tags(clone, AGENT_CLONE_ROOT)
        if tags is None:
            return None
        if tags:
            return tags[-1].sha
    return read_dev_head(clone)


#: OMN-19998: the lag and idle clocks. Not ``*.json``: the job store globs that suffix.
CLOCKS_FILENAME = "agent-clocks.state"


def _read_clocks() -> tuple[dict[str, datetime], datetime | None]:
    # A missing or malformed record is an empty one: the clocks start as they did before.
    try:
        raw = json.loads((STATE_DIR / CLOCKS_FILENAME).read_text())
        idle = raw["idle_since"]
        behind = {k: datetime.fromisoformat(v) for k, v in raw["behind_since"].items()}
        return behind, datetime.fromisoformat(idle) if idle else None
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return {}, None


STATE_DIR = Path(
    os.environ.get("DEPLOY_AGENT_STATE_DIR", "/data/omninode/deploy-agent/state/jobs")
)
HEALTH_PORT = int(os.environ.get("DEPLOY_AGENT_PORT", "8099"))
#: OMN-19543: the address the health endpoint binds. Every interface by default,
#: which is what the .201 and .202 units have always had. The launchd instances
#: on the macOS lab hosts set 127.0.0.1, so the endpoint does not face the LAN
#: (finding (a) of the dev-202 bring-up, omni_home ledger TERMINAL
#: 2026-09-25T09:22:26Z).
HEALTH_BIND_HOST = os.environ.get("DEPLOY_AGENT_BIND_HOST", "0.0.0.0")  # noqa: S104
PUBLISH_RETRY_INTERVAL = 30

#: OMN-18636 AC4. The accept-backlog watchdog's declared bound and cadence.
#:
#: Named here, at module scope, rather than passed from a call site, because the
#: bound is the criterion: "the queue has been non-empty and undrained for
#: longer than a declared bound". See ``accept_backlog`` for what the numbers
#: mean and why thirty seconds is the bound on the DEFECT rather than on a
#: deploy.
ACCEPT_BACKLOG_BOUND_SECONDS = DEFAULT_UNDRAINED_BOUND_SECONDS
ACCEPT_BACKLOG_INTERVAL_SECONDS = DEFAULT_SAMPLE_INTERVAL_SECONDS

#: OMN-18200. How often an IDLE agent re-checks whether the code it loaded is
#: still the code in its clone.
#:
#: The two OMN-16442 boundaries are both job-driven, so an agent that nobody
#: sends a job to cannot pick up a fix to itself -- and on 2026-09-14 the fix
#: that needed picking up WAS the fix to this agent, whose merge published no
#: rebuild command at all. Five minutes is a git fetch against one branch, far
#: below the cadence of the external reconciler that moves this clone, and well
#: inside the window in which a merged agent fix should start running.
#:
#: A cadence is a tuning knob, not a deployment identity, so unlike the tracking
#: ref and the lane fence it carries a declared default rather than refusing to
#: start without one.
SELF_UPDATE_IDLE_INTERVAL_SECONDS = int(
    os.environ.get("DEPLOY_AGENT_SELF_UPDATE_IDLE_INTERVAL", "300")
)

#: OMN-17427. How often an idle agent reads the declared dev-lane branch installs
#: back from their containers, and how long it waits for the lane lock to put a
#: missing one back. Two minutes bounds how long a recreate that the job path did
#: not see leaves a fix out of the running container.
BRANCH_INSTALL_CHECK_INTERVAL_SECONDS = 120
BRANCH_INSTALL_LOCK_TIMEOUT_SECONDS = 120.0
BRANCH_INSTALL_CHECK_TIMEOUT_SECONDS = 180
BRANCH_INSTALL_APPLY_TIMEOUT_SECONDS = 900
#: The entry the declared installs are read, checked and applied through, run by file
#: path like the agent's other host effects: it runs the branch install handler
#: unchanged and publishes the dev runtime start event when the apply restarted a
#: container (OMN-24013). It is run from the deploy-source clone's ``src`` (the same
#: tree the job just built), so a change to it needs no release of the omnibase_infra
#: package the agent venv holds.
BRANCH_INSTALL_ENTRY = f"{REPO_DIR}/src/omnibase_infra/nodes/node_dev_roll_events_effect/runtime_dev_branch_install_reapply.py"
JOB_READING = "nodes.node_deploy_job_reading_effect.runtime_deploy_job_reading"
DEV_ROLL_EVENTS = "nodes.node_dev_roll_events_effect.runtime_dev_roll_events"
BRANCH_INSTALL_EXIT_NOT_WHOLE = 4

#: OMN-18200 AC5. The k3s ``onex-lab`` overlay re-apply, ON by default.
#:
#: Default ON deliberately, per rule 5 ("enforcement, not detection"): an opt-in
#: lab re-apply is one nobody turns on, which is exactly how the lane reached
#: three days of staleness under a green trigger. ``off`` is an incident kill
#: switch for the case where a wedged apply is holding this agent's settle worker
#: (OMN-19501; before it, the single-flight lock and the dev lane), and a
#: disabled run says so in the journal rather than being silent.
LAB_OVERLAY_ENABLED = os.environ.get("DEPLOY_AGENT_LAB_OVERLAY", "on").lower() != "off"
#: The ``omninode_infra`` clone the overlay is archived from. Derived from
#: ``REPO_DIR``'s parent rather than written out, because the two are siblings in
#: the same ``omni_home`` clone by construction and a second literal path is a
#: second thing to keep in step (rule 6).
LAB_OVERLAY_SOURCE_DIR = Path(
    os.environ.get(
        "DEPLOY_AGENT_LAB_OVERLAY_SOURCE", str(Path(REPO_DIR).parent / "omninode_infra")
    )
)

# NOTE (OMN-13760): no systemd watchdog. _run_deploy runs minutes-long
# synchronous subprocess.run() rebuilds — and a background pinger would only
# mask real hangs. The unit therefore declares no WatchdogSec; Restart=on-failure
# recovers genuine crashes. See deploy/deploy-agent.service for the rationale.
#
# OMN-18636 amends the PREMISE of that note without changing its conclusion. The
# rebuilds are still minutes-long synchronous subprocesses, but they no longer
# run on the event loop thread, so "a periodic ping task cannot fire during a
# rebuild" is no longer true. The unit still declares no WatchdogSec, now for the
# remaining reason only: a liveness ping that CAN fire throughout a rebuild
# proves the loop is turning, which is not the same fact as the deploy making
# progress, and Restart=on-failure already recovers a crash. Re-deciding that is
# a separate change with its own evidence.

#: OMN-18636. How many deploy jobs this agent runs at once. ONE, and the number
#: is the contract rather than a tuning knob.
#:
#: Every phase of a deploy is a synchronous ``subprocess.run`` against a shared
#: host: one compose project, one git clone, one image cache, one lane lock. The
#: agent has always run exactly one job at a time — ``single_flight_lock`` and
#: the consumer's ``busy`` rejection both say so — and moving the work off the
#: event loop thread must not quietly buy concurrency the rest of the design
#: refuses. A pool of one preserves the existing ordering exactly: the poll, the
#: job, the self-update boundaries and the publish retries all run on the same
#: single worker, in the order they were submitted, which is the order they ran
#: in when they all ran on the loop thread.
#:
#: Raising this is not a performance knob, it is a change to the concurrency
#: contract, and ``tests/unit/test_agent_offloads_phases_omn18636.py`` fails if
#: it moves.
JOB_POOL_MAX_WORKERS = 1

#: Workers on the lag-refresh pool (OMN-19018). One is enough: the refresher
#: serialises itself under its own lock and a second thread would only let two
#: ListOffsets round trips overlap. It is separate from the job pool rather
#: than larger than it, so nothing here can make two deploys possible.
LAG_POOL_MAX_WORKERS = 1

#: OMN-19501. Workers on the settle pool: the k3s lab-overlay apply, the onex-api
#: pin delivery and the terminal publish that follow a PASSING dev compose job.
#:
#: Until OMN-19501 that tail ran on the job pool above, inside the job's dev lane
#: lock, and held the lane for a median 6.0 min of every slot (29 settle stages
#: on 2026-09-24, 5.3 to 13.0 min) although the overlay mutates a different
#: surface. It now runs HERE, after the compose job has released the lane lock
#: and the job thread, so the next command's compose job can start.
#:
#: ONE worker, for the same reason the job pool has one: settles run in the
#: order their jobs passed, two overlay applies never overlap in this process,
#: and each pin delivery lands in merge order. This does NOT make two compose
#: deploys possible -- the job pool is still one worker and still the only
#: thing that runs a compose job. The design, and the three conditions it rests
#: on (per-thread lane-lock re-entrancy, overlay inputs captured under the lane
#: lock, a pin that re-acquires the lane lock), was model-checked before it was
#: built: OMN-19421's ``LabReconcile.tla`` extended on OMN-19501.
SETTLE_POOL_MAX_WORKERS = 1

#: OMN-19501. How long the onex-api pin delivery waits for the dev lane lock.
#:
#: The pin recreate is a mutation of the dev compose project, so it re-acquires
#: that lane's lock -- and the holder it usually waits behind is the NEXT compose
#: job, which holds the lock for its whole run (median 15.7 min, longest 25.6 on
#: 2026-09-24). The helper's 900 s default would expire behind an ordinary job
#: and turn most deliveries into refusals, so the wait is the longest measured
#: job with margin. It is still bounded: a wait that expires is recorded as a
#: named non-delivery, never a hang.
PIN_LANE_LOCK_TIMEOUT_SECONDS = 2700.0


def _new_settle_pool() -> Executor:
    """The settle worker (OMN-19501). A function so tests can run it inline."""
    return ThreadPoolExecutor(
        max_workers=SETTLE_POOL_MAX_WORKERS,
        thread_name_prefix="deploy-agent-settle",
    )


@dataclass(frozen=True)
class _TerminalFacts:
    """What the terminal event reports about the compose job, frozen at its end.

    OMN-19501. The event is now published by the settle worker, possibly while
    the NEXT job is running on the job thread -- and the executor's per-job
    observations and ``_current_git_sha`` are reset by that next job. Reading
    them at publish time would attach the next job's facts to this job's
    event, so they are copied here, on the job thread, before it is released.
    """

    git_sha: str
    health_checks: list[Any]
    services_restarted: list[str]
    container_residue: list[Any]
    recreate_supervision: list[Any]
    deps_convergence: list[Any]
    compose_invocations: list[Any]
    verify_recreate: list[Any]
    oneshot_reruns: list[Any]
    sibling_refs: dict[str, str]
    lane_mirror: ModelLaneMirrorReceipt | None = None


#: Milliseconds a rejection publish may spend resolving broker metadata
#: (OMN-18143). See the call site in ``_publish_rejection_event`` for the
#: measurement this replaces and for why the cause is recorded rather than
#: worked around here.
REJECTION_PUBLISH_MAX_BLOCK_MS = 10_000

#: OMN-20133: kafka-python's default ``max_poll_interval_ms`` (the consumer
#: does not override it). A pre-accept settle wait at least this long has let
#: the coordinator drop the member, which is reported rather than discovered.
SETTLE_WAIT_EVICTION_WARN_SECONDS = 300.0
MIGRATION_CONVERGE_CHECK_INTERVAL_SECONDS = 60
#: OMN-21146: how often an overdue lane's drift event is published again while
#: it stays overdue. Each check (once a minute) refreshes ``GET /dev-lane-drift``.
DEV_LANE_DRIFT_REPUBLISH_AFTER = timedelta(minutes=15)


class DeployAgent:
    def __init__(self, *, skip_self_update: bool = False):
        self.executor = DeployExecutor(migration_record_dir=STATE_DIR)
        self.job_store = JobStore(STATE_DIR, lambda: self.executor.sibling_source_refs)
        self._state = "idle"
        self._shutdown = False
        self._current_git_sha = ""
        self._skip_self_update = skip_self_update
        self._publish_cb = PublishCircuitBreaker()
        # Stamped at the top of the poll loop so the first idle check happens
        # one interval AFTER startup -- a process that has just recorded its own
        # identity has nothing to compare yet.
        #
        # ``None`` means "never checked, due now", and it is None rather than
        # 0.0 because ``time.monotonic()``'s zero is an arbitrary reference
        # point, not a time. On Linux it is the boot instant, so on a runner
        # that has been up for less than the interval a 0.0 sentinel reads as
        # "checked recently" and the check never fires -- which is exactly what
        # happened to this file's own tests in CI while they passed on a
        # long-running workstation. A sentinel that means "never" must not be
        # a value the clock can produce.
        self._last_idle_self_update: float | None = None
        self._kafka_config = load_deploy_agent_kafka_config_from_env()
        # OMN-16939: fail closed at process construction, before the health
        # port binds and long before a command is polled. An agent that has
        # not declared which lanes it may deploy must not start at all.
        self._allowed_lanes = load_allowed_lanes_from_env()
        # OMN-19506. A dev-lane agent is one of the dev instances in
        # config/deploy_lane_routing.yaml, and it refuses to start when the
        # table has no default, names an unknown instance, or cannot say which
        # instance this host is (AC2). An agent fenced to other lanes routes
        # nothing.
        self._router = (
            build_router_from_env(REPO_DIR)
            if self._allowed_lanes & ROUTED_LANES
            else None
        )
        if self._router is not None:
            # OMN-19522: the instance picks the dev lane's composition too.
            # Selected here, once, before anything reads a lane config; an
            # instance with no composition refuses start (ValueError).
            select_dev_instance(self._router.instance.name)
            # OMN-20867: the instance's lane env fragment is read from the
            # clone the lab-overlay apply archives from, so there is one answer
            # to which deployment overlay this host deploys.
            set_lane_overlay_clone(LAB_OVERLAY_SOURCE_DIR)
        # OMN-19509. The idle converge's state and its reads, each a seam a test
        # replaces. See _maybe_idle_converge.
        # OMN-19998: a re-exec keeps the idle and lag clocks it had.
        _behind, _idle = _read_clocks()
        self._idle_converge_started_at = _idle or datetime.now(UTC)
        self._idle_converge_last_check: float | None = None
        self._idle_converge_attempted: set[str] = set()
        reading = load_dev_boot_guard(JOB_READING)
        self._post_failure = reading.post_failure_converge(self, converge_command)
        self._idle_build_gate = reading.idle_build_gate(self)
        # OMN-26316: the revisions a lag is judged on, net of not-runtime paths.
        self._idle_lag_refs = reading.lag_refs_reader(self)
        self._idle_converge_last_verdict: EnumIdleConvergeVerdict | None = None
        self._idle_converge_last_verdicts: dict[str, EnumIdleConvergeVerdict] = {}
        self._migration_converge_last_check: float | None = None
        self._migration_converge_attempted: set[str] = set()
        self._migration_converge_last_verdict: str | None = None
        self._idle_converge_now: Callable[[], datetime] = lambda: datetime.now(UTC)
        # OMN-17427: the idle tick of the dev-lane branch installs.
        self._branch_installs_last_check: float | None = None
        self._branch_install_exec: Callable[
            [list[str], int, dict[str, str]], subprocess.CompletedProcess[str]
        ] = lambda argv, timeout, env: run_command(argv, timeout, env=env)
        self._idle_read_running_ref: Callable[[str], str | None] = _read_running_ref
        self._idle_read_head_ref: Callable[[str], str | None] = _read_dev_head
        # OMN-19998: the stability lane follows the omnimarket tag dev runs, on
        # a lab dev agent whose fence admits it; its seams and its last verdict.
        self._stability_follow_attempted: set[str] = set()
        self._stability_follow_last_verdict: EnumStabilityFollowVerdict | None = None
        self._stability_read_running_ref = load_dev_boot_guard().healthy_ref_reader(
            lambda: _runtime_container_for_lane(EnumRuntimeLane.STABILITY_TEST),
            read_running_ref,
        )
        # OMN-20864: the restore of a lane with no running runtime, and its seams.
        self._idle_restore_last_attempt: datetime | None = None
        self._idle_restore_last_verdict: EnumIdleRestoreVerdict | None = None
        self._idle_read_runtime_presence: Callable[
            [], tuple[EnumRuntimePresence, str]
        ] = lambda: read_lane_presence(lane_config_for(EnumRuntimeLane.DEV))
        self._idle_probe_blocker: Callable[[datetime], str | None] = lambda now: (
            probe_blocking(now, load_probe_windows(AGENT_CLONE_ROOT))
        )
        # OMN-21146: how long the lane has run behind each followed repository's
        # dev head, its latest drift, and when that was last published.
        self._dev_lag_behind_since: dict[str, datetime] = _behind
        self._dev_lane_drift: dict[str, ModelDevLaneDrift] = {}
        self._dev_lane_drift_published_at: dict[str, datetime] = {}
        # OMN-19998: the heartbeat against each tag-followed repository's
        # newest dev tag, and its seams.
        self._idle_read_dev_tags: Callable[[str], list[ModelDevTag] | None] = (
            _read_dev_tags
        )
        self._idle_running_contains: Callable[[str, str, str], bool] = _running_contains
        self._dev_tag_behind_since: dict[str, datetime | None] = {}
        self._dev_tag_heartbeat_send: threading.Thread | None = None
        self._dev_tag_heartbeat: dict[str, ModelDevTagHeartbeat] = {}
        self._dev_tag_heartbeat_published_at: dict[str, datetime] = {}
        self._idle_read_running_image: Callable[[], str] = lambda: read_running_image(
            _runtime_container_for_lane(EnumRuntimeLane.DEV)
        )
        # OMN-19544 AC1. On a lab host this instance shares with a prover (the
        # .105 laptop's VM holds the lane or a proof stack, not both), both
        # tenants take one lease file on the host. Off unless the instance's
        # env file names the directory, so the .201 and .202 agents are
        # unchanged. The lease carries this instance's name.
        self._host_slot = host_slot_from_env()
        self._host_slot_owner = (
            f"deploy-agent-{self._router.instance.name}"
            if self._router is not None
            else "deploy-agent"
        )
        self._host_slot_verify_window = verify_window_from_env()
        # OMN-19507. An instance whose table row declares a load_gate: defers
        # a command, and an idle converge, while its host's model servers need
        # the machine. Read from the table shipped with this code, like the
        # instance's identity; an instance without a block has no gate, so the
        # .201 and .202 agents are unchanged. A malformed block refuses start.
        thresholds = (
            load_gate_for_instance(AGENT_CLONE_ROOT, self._router.instance.name)
            if self._router is not None
            else None
        )
        self._load_gate = LoadGate(thresholds) if thresholds is not None else None
        self._load_gate_last_verdict: EnumLoadGateVerdict | None = None
        # Lane flags (deploy_agent.routing lane flags). Read from the table shipped with
        # this code, like the load gate, so a flag lands by a dev PR and takes
        # effect at the next self-update. A malformed block refuses start.
        self._lane_flags = (
            lane_flags_for_instance(AGENT_CLONE_ROOT, self._router.instance.name)
            if self._router is not None
            else ModelLaneFlags()
        )
        if self._host_slot is not None:
            logger.info(
                "Deploy agent host slot: %s as %s, verify window %ds",
                self._host_slot.directory,
                self._host_slot_owner,
                int(self._host_slot_verify_window.total_seconds()),
            )
        # OMN-18636. The one thread every blocking call in this process runs on.
        # See JOB_POOL_MAX_WORKERS and _offload for why it is one, and why the
        # event loop thread must be left with nothing to do but serve HTTP.
        self._job_pool = ThreadPoolExecutor(
            max_workers=JOB_POOL_MAX_WORKERS,
            thread_name_prefix="deploy-agent-job",
        )
        # OMN-19018. The lag refresh gets a thread of its OWN, and borrowing
        # the pool above is the defect this repairs. That pool is deliberately
        # single-worker so deploys serialise, so a refresh submitted to it
        # queues behind the rebuild it exists to measure and runs only once
        # that rebuild is over -- inert in exactly the window OMN-18990 built
        # it for. Measured live on the dev lane 2026-09-21: the sample's
        # observation time did not move across 130s of a running rebuild
        # against a 60s interval.
        #
        # Widening the job pool instead is refused. Its single worker is what
        # makes two overlapping deploys impossible, and a stale count is a far
        # smaller failure than a second rebuild on the same lane.
        self._lag_pool = ThreadPoolExecutor(
            max_workers=LAG_POOL_MAX_WORKERS,
            thread_name_prefix="deploy-agent-lag",
        )
        # OMN-26316. The dev boot incident report pass gets a thread of its OWN,
        # for the reason the lag pool above has one: on the job thread it queues
        # the consumer's poll behind it.
        self._report_pass = load_dev_boot_guard().BackgroundPass("deploy-agent-reports")
        # OMN-19501. See SETTLE_POOL_MAX_WORKERS. ``_settle_future`` is the most
        # recently submitted settle; the pool is FIFO with one worker, so that
        # one finishing means every earlier one has.
        self._settle_pool = _new_settle_pool()
        self._settle_future: Future[None] | None = None
        self._settle_guard = threading.Lock()
        # OMN-18636 AC4. Started once the socket is bound (see ``run``), stopped
        # in the same ``finally`` that tears the site down. It holds no handle on
        # the pool above and cannot curtail anything: it samples the listen
        # socket from its own thread and writes a verdict where a reader can
        # find it even when this loop is not running.
        self._accept_backlog = AcceptBacklogWatchdog(
            port=HEALTH_PORT,
            state_dir=STATE_DIR,
            bound_seconds=ACCEPT_BACKLOG_BOUND_SECONDS,
            interval_seconds=ACCEPT_BACKLOG_INTERVAL_SECONDS,
            probe=lambda: read_accept_queue(HEALTH_PORT),
        )

    def _get_state(self) -> str:
        # OMN-19501: with no compose job running, a settle in flight is still
        # this agent's work on the host, and "idle" would say otherwise.
        if self._state == "idle" and self._settle_in_flight():
            return "settling"
        return self._state

    # -- the settle worker (OMN-19501) -----------------------------------------
    def _settle_in_flight(self) -> bool:
        with self._settle_guard:
            future = self._settle_future
        return future is not None and not future.done()

    def drain_settle(self, timeout: float | None = None) -> bool:
        """Wait for every settle submitted so far. True when none is in flight.

        One FIFO worker, so the newest submission finishing means all have. A
        settle's own exceptions are swallowed inside it, so a ``Future`` that
        raised is a defect, logged here rather than re-raised into a boundary
        that is about to re-exec.
        """
        with self._settle_guard:
            future = self._settle_future
        if future is None:
            return True
        try:
            future.result(timeout=timeout)
        except TimeoutError:
            return False
        except Exception:
            logger.exception("a settle raised past its own handler")
        return True

    def _await_settle_before_reexec(self) -> None:
        """``on_before_reexec`` for every self-update boundary (OMN-19501).

        ``self_update`` calls this immediately before it replaces the process
        image, and only then. A re-exec kills every thread, so without the wait
        an update would land in the middle of ``k3s ctr images import`` or of
        the pin recreate, and the sha's onex-lab-k3s record would never be
        written. The wait is paid only when a re-exec is actually about to
        happen, which is what keeps it from re-serializing every slot.
        """
        if self._settle_in_flight():
            logger.info(
                "self_update: waiting for the settle in flight before re-execing"
            )
        self.drain_settle(timeout=None)

    async def _offload(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Run one blocking call on the job thread, not on the event loop.

        OMN-18636. THE WHOLE POINT OF THIS METHOD IS WHAT IT LEAVES BEHIND: an
        event loop thread with nothing on it but the aiohttp application, so the
        listening socket is polled and ``accept()`` is called while a deploy
        runs.

        The defect it removes, measured 2026-09-17 (lane
        ``deploy-agent-http-hang-diag-2105``, 121 samples): the health app and
        the job executor shared one loop, and every executor phase was a plain
        synchronous ``subprocess.run``. For the length of every phase the loop
        thread sat inside ``_communicate``'s selector poll, nothing called
        ``accept()``, and ``/health`` returned curl code ``000`` — 107 of those
        121 samples. The listen backlog climbed to its 128 limit, after which
        the kernel silently drops SYNs, so the unreachability OUTLIVED the call
        that caused it. Downstream, ``check_dev_lane_staleness.py`` could not
        read ``deployed_revision`` off ``/job/{correlation_id}`` and the
        compose-dev lab-pass receipt read ``indeterminate`` for a lane that had
        in fact converged — which closes rule 24(b) delivery for a good sha.

        Two properties this deliberately does NOT change:

        * **Serialization.** One worker, so submissions run one at a time in
          submission order. A job still excludes the next poll, the self-update
          boundaries still fall between jobs, and a publish retry still waits
          for an in-flight deploy. Nothing here makes two deploys possible.
        * **Job duration.** Nothing cancels, times out or interrupts the call.
          The caller ``await``s it for as long as it takes. A health surface
          that stayed responsive by curtailing a rebuild would manufacture the
          false FAIL receipt this work exists to remove (OMN-18636 AC6).

        One consequence worth naming rather than discovering: the self-update
        boundaries re-exec with ``os.execv``, which now runs on this worker
        thread. That is defined: POSIX ``execve`` terminates every other thread
        in the process and the calling thread becomes the new image's initial
        thread, so a re-exec from here replaces the process exactly as it did
        from the loop thread. ``test_agent_offloads_phases_omn18636.py`` pins
        that a boundary reached through an offload still re-execs.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._job_pool, functools.partial(fn, *args, **kwargs)
        )

    async def run(self) -> None:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        logger.info(
            "Deploy agent starting (state_dir=%s, kafka=%s, allowed_lanes=%s)",
            STATE_DIR,
            self._kafka_config.bootstrap_servers,
            ",".join(sorted(lane.value for lane in self._allowed_lanes)),
        )
        # OMN-19507. Stated here, after logging is configured, rather than in
        # __init__, where both lines were emitted before basicConfig ran and
        # reached no handler: the dev-200 agent's log had no instance line
        # (dev-200-lane TERMINAL, omni_home ledger 2026-09-25T11:23:31Z).
        if self._router is not None:
            logger.info(
                "Deploy agent routing instance: %s, consumer group %s, %d route(s), "
                "default %s",
                self._router.instance.name,
                self._router.consumer_group,
                len(self._router.table.routes),
                self._router.table.default_instance,
            )
        gate = getattr(self, "_load_gate", None)
        logger.info(
            "Deploy agent load gate: %s",
            gate.thresholds.model_dump() if gate is not None else "none declared",
        )
        flags = getattr(self, "_lane_flags", ModelLaneFlags())
        logger.info(
            "Deploy agent lane flags: %s",
            flags.frozen_reason(datetime.now(UTC)) or "not frozen",
        )

        # Step 0: record the code this process loaded (OMN-18200), then count this start: five
        # restarts of an adopted ref in ten minutes return the clone to the previous ref (OMN-26494).
        loaded_sha = record_loaded_code_sha(
            os.environ.get("DEPLOY_AGENT_DIR", DEPLOY_AGENT_DIR)
        )
        load_dev_boot_guard(ADOPTION_MODULE).guard_boot(
            sys.modules[__name__],
            loaded_sha,
            load_dev_boot_guard(JOB_READING).record_adoption_revert,
            os.execv,
        )

        # Step 1: Recover crashed jobs
        if recovered := self.job_store.recover_crashed_jobs():
            logger.info("Recovered %d crashed job(s)", len(recovered))

        # Step 2: Prune old completed jobs
        if pruned := self.job_store.prune_completed():
            logger.info("Pruned %d old job(s)", pruned)

        # Step 3: Retry pending publishes. Called directly rather than through
        # _offload: nothing is listening yet (the site starts at step 4), so
        # there is no HTTP surface for a blocking call to deny here. The dev boot
        # incident reports it starts run on their own thread (OMN-26316): 394
        # refused incidents held this step, and with it /health and the
        # consumer, for about twenty minutes after every re-exec.
        self._retry_pending_publishes()

        # Step 4: Start health endpoint
        # OMN-18144. Created BEFORE the health app and handed to both sides:
        # the consumer (below) writes into it from the worker thread, this
        # surface reads it from the loop thread. Built here rather than beside
        # the consumer because the health app must be able to answer /queue
        # from the moment it binds -- before the first poll it answers
        # "never sampled", which is true, rather than an empty queue.
        self._lag_sampler = LagSampler()
        health_app = create_health_app(
            job_store=self.job_store,
            get_agent_state=self._get_state,
            get_accept_backlog=self._accept_backlog.latest,
            get_control_topic_lag=self._lag_sampler.latest,
            get_unit_drift=_unit_drift_report,
            get_dev_lane_drift=self._latest_dev_lane_drift,
            get_dev_tag_heartbeat=self._latest_dev_tag_heartbeat,
            get_branch_installs=self._latest_branch_installs,
        )
        runner = web.AppRunner(health_app)
        await runner.setup()
        site = web.TCPSite(
            runner,
            HEALTH_BIND_HOST,
            HEALTH_PORT,
            reuse_address=True,
            reuse_port=True,
        )
        await site.start()
        logger.info(
            "Health endpoint listening on %s port %d", HEALTH_BIND_HOST, HEALTH_PORT
        )

        # AFTER the bind, because before it there is no listening socket to
        # sample and the probe would read "no such socket" as indeterminate for
        # as long as startup took.
        self._accept_backlog.start()
        logger.info(
            "Accept-backlog watchdog sampling port %d every %.1fs, bound %.1fs",
            HEALTH_PORT,
            ACCEPT_BACKLOG_INTERVAL_SECONDS,
            ACCEPT_BACKLOG_BOUND_SECONDS,
        )

        # Step 4b: converge the lane's deps BEFORE the consumer exists
        # (OMN-18692). This agent's control bus IS the dev lane's redpanda, so
        # a half-recreated lane is not merely a lane this process cannot
        # deploy to -- it is a broker this process cannot CONNECT to. On
        # 2026-09-18 the CORE phase removed that container, the agent
        # crash-looped on NoBrokersAvailable against the broker it had just
        # destroyed, and systemd gave up after seven restarts; the lane then sat
        # broken for 22 minutes until an operator ran the deps-only `up -d` by
        # hand. Nothing in this startup path read the lane first.
        self._converge_deps_before_consuming()

        # Step 5+6: Main loop
        consumer = DeployConsumer(
            kafka_config=self._kafka_config,
            job_store=self.job_store,
            allowed_lanes=self._allowed_lanes,
            self_update_hook=self._self_update_pre_accept,
            lag_sampler=self._lag_sampler,
            # OMN-18143. Both halves of coalescing are injected rather than
            # constructed inside the consumer: the ancestry fact comes from
            # the deploy-source clone, which is the executor's concern, and
            # the terminal event needs a producer, which is this class's. A
            # consumer built without either -- every test that does not ask
            # for coalescing -- folds nothing.
            ancestry_resolver=GitAncestryResolver(REPO_DIR),
            on_superseded=self._publish_superseded,
            on_rejected=self._publish_rejection_notice,
            on_queued_behind=functools.partial(
                self._job_reading, "record_queued_behind"
            ),
            # OMN-19270. The lineage fence compares each command with the
            # provenance the lane's runtime image was built from, and with the
            # job that built it. Infra ancestry asks the resolver above, so it
            # and coalescing share one fetch cooldown.
            running_build=DockerProvenanceReader(_runtime_container_for_lane),
            ref_resolver=GitRefResolver(REPO_DIR),
            tracking_ref=load_tracking_remote_ref_from_env(),
            # OMN-26637. Operator ruling 2026-11-24: a newer build request
            # cancels every older queued one, and the dev lane builds only
            # merged refs. Both lane sets are declared in lane_policy.
            supersede_lanes=SUPERSEDING_LANES,
            merged_ref_lanes=MERGED_REF_LANES,
            router=self._router,
            # OMN-19544 AC1: refuse, as busy, while a prover holds the host.
            host_slot=self._host_slot,
            host_slot_owner=self._host_slot_owner,
            # OMN-19507: defer, without refusing, while the host is loaded.
            load_gate=load_dev_boot_guard(DEV_ROLL_EVENTS).lane_build_gate(self),
            # Lane flags: refuse, as frozen, all but a promotion.
            lane_flags=self._lane_flags,
        )

        # Step 6b: keep the lag sample current DURING a rebuild (OMN-18990).
        # The loop below is serial -- poll, then execute -- so the consumer's
        # own sampler, which only writes from inside `poll_and_accept`, goes
        # untouched for the whole 20-40 minutes of a command. That is exactly
        # when later merges queue, so `/queue` reported a pre-rebuild zero as
        # this moment's count. This refresher owns a separate, group-less
        # client and never touches the one above.
        lag_refresher = LagRefresher(
            self._kafka_config,
            self._lag_sampler,
            apply_topic_namespace(TOPIC_REBUILD_REQUESTED),
        )
        lag_refresh_task = asyncio.create_task(self._refresh_lag_forever(lag_refresher))

        # Handle signals
        loop = asyncio.get_event_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, self._handle_shutdown)

        publish_retry_task = asyncio.create_task(self._publish_retry_loop())
        self._last_idle_self_update = time.monotonic()

        try:
            while not self._shutdown:
                # OMN-18636. EVERY branch of this loop is offloaded, not just
                # the deploy. `poll_and_accept` blocks for up to its 1000 ms
                # kafka poll and can re-exec inside its self-update hook;
                # `_maybe_self_update_idle` shells out to git. Both are short
                # next to a rebuild and both are long next to the 2 s bound the
                # receipt reader needs, and the diagnosis measured `000`s with
                # no child process at all — the short phases deny the surface
                # exactly as effectively as `docker build` does. A loop that
                # offloaded only the obvious minutes-long call would still fail
                # the bound it is here to hold.
                cmd, reason = await self._offload(consumer.poll_and_accept)
                if cmd is not None:
                    await self._offload(self._execute_command, cmd)
                elif reason:
                    logger.info("Rejected command: %s", reason)
                else:
                    await self._offload(self._maybe_self_update_idle)
                    # OMN-19509: only here, where the poll returned no command,
                    # so a converge never runs beside a routed job and never
                    # ahead of one already waiting (the model's SingleWriter201
                    # and QueuedFirst). OMN-19507: a command the load gate
                    # deferred IS one already waiting, so no converge while a
                    # deferral holds its partition paused.
                    await self._offload(self._maybe_reapply_branch_installs)
                    if EnumRuntimeLane.DEV in self._allowed_lanes:
                        await self._offload(self._job_reading, "check_pin")
                    if getattr(consumer, "load_gate_paused", None) is None:
                        await self._offload(self._maybe_idle_converge)
                        await self._offload(self._post_failure.check)
                        await self._offload(self._maybe_converge_forward_migration)
                    await asyncio.sleep(1)
        finally:
            publish_retry_task.cancel()
            lag_refresh_task.cancel()
            lag_refresher.close()
            consumer.close()
            # Stopped before the site goes away: once the socket is closed the
            # probe reads nothing and the last verdict would be overwritten with
            # an indeterminate one, erasing the evidence a reader came for.
            self._accept_backlog.stop()
            await runner.cleanup()
            # OMN-19501: a settle in flight owes the bus a terminal event and
            # the lab lane a record. Waited on like the job pool below, and
            # first, because nothing on the job pool waits for it.
            self._settle_pool.shutdown(wait=True)
            # Last, and waiting. The loop above only exits once its own awaited
            # offload has returned, so nothing of this agent's own work is in
            # flight here; the wait is for the publish-retry task, whose
            # asyncio-level cancel does not reach a function already running on
            # the worker. Abandoning a publish mid-flight is how a terminal
            # result goes missing.
            self._job_pool.shutdown(wait=True)
            # Not waited on, unlike the job pool above. An observation in
            # flight owes nobody a result, and a ListOffsets round trip to an
            # unreachable broker must not hold up shutdown.
            self._lag_pool.shutdown(wait=False)
            logger.info("Deploy agent stopped")

    async def _refresh_lag_forever(self, refresher: LagRefresher) -> None:
        # Sample the control-topic lag on a timer, off the polling client.
        #
        # Runs on ``_lag_pool``, this class's own thread, and NOT on the job
        # pool: the job pool has one worker by design and it is occupied by the
        # rebuild for the whole window this refresh exists to measure
        # (OMN-19018). It stays off the event loop for the same reason every
        # other blocking call here does -- the listening socket must keep being
        # accepted while a deploy runs.
        #
        # Never lets a failed observation end the task. A refresher that stopped
        # on its first transient error would leave the sampler ageing silently,
        # which is the shape of the defect rather than a repair of it -- and the
        # staleness bound one layer down is what turns that into an unreadable
        # answer instead of a stale number.
        #
        loop = asyncio.get_running_loop()
        while not self._shutdown:
            try:
                # NOT ``_offload`` (OMN-19018). That submits to the
                # single-worker job pool, where this call would sit behind the
                # rebuild it is measuring.
                await loop.run_in_executor(self._lag_pool, refresher.refresh)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - never fatal to the agent
                logger.debug("lag refresh task iteration failed: %s", exc)
            await asyncio.sleep(DEFAULT_REFRESH_INTERVAL_SECONDS)

    def _converge_deps_before_consuming(self) -> bool:
        """Bring a half-recreated lane's deps up before the consumer is built.

        Returns whether convergence was attempted, so a test can assert the
        fence below rather than infer it from the absence of a docker call.

        THE FENCE IS THE POINT, and it is fail-closed. This runs ONLY when the
        agent's declared lane set is exactly ``{dev}`` -- the lane
        ``omni_home/CLAUDE.md``'s lane table calls a "fully mutable test
        platform". An agent that also carries ``stability-test`` or ``prod``
        does nothing here, because bringing containers up on a governed lane
        without an accepted command is an unattributed lane mutation, which is
        precisely what the OMN-15243 raw-bypass signature set and the OMN-15218
        attribution interlock exist to refuse. A recovery that had to violate a
        deploy gate to run would be a worse defect than the one it repairs.

        Deliberately NON-FATAL. A convergence that fails must not stop the agent
        from starting: the process still has a job store to recover, a health
        surface to serve and pending publishes to retry, and an agent that
        refused to start because its lane was broken is an agent that cannot
        report that its lane is broken.
        """
        if not is_lab_dev_fence(self._allowed_lanes):
            logger.info(
                "Skipping the startup deps convergence: this agent's declared "
                "lanes are %s, and convergence runs only for an agent fenced to "
                "the dev lane (alone or with the stability lane) -- an "
                "un-commanded container start on a "
                "governed lane is an unattributed lane mutation",
                ",".join(sorted(lane.value for lane in self._allowed_lanes)),
            )
            return False
        try:
            converged, was_down = self.executor.converge_deps(lane=EnumRuntimeLane.DEV)
        except Exception:
            logger.exception(
                "Startup deps convergence raised; continuing to start. The lane "
                "may still be missing its broker, which this process will "
                "report through /health rather than by crash-looping."
            )
            return True
        if was_down:
            logger.warning(
                "Startup deps convergence found %s not running and %s",
                was_down,
                "converged the lane" if converged else "COULD NOT converge the lane",
            )
        return True

    def _handle_shutdown(self) -> None:
        logger.info("Shutdown signal received")
        self._shutdown = True

    def _self_update_pre_accept(self, rewind_offset: Callable[[], None]) -> None:
        """Self-update boundary before a polled command is marked started.

        Passed to the consumer, which calls it once a command has cleared every
        acceptance check and before ``job_store.accept``. ``rewind_offset``
        re-points the committed offset at that command so the replacement
        process re-reads it (OMN-16442).
        """

        def _before_reexec() -> None:
            # Rewind first, then wait (OMN-20133). The settle wait does not
            # call poll(), and a lab-overlay settle routinely runs past
            # kafka-python's max_poll_interval_ms (300 s): job 7b970ab9 waited
            # 6m43s, the coordinator dropped the member, and a rewind made
            # AFTER the wait raised CommitFailedError, so no re-exec happened
            # and the command was lost. Committed while the member is live, the
            # rewind holds whatever the wait does to the membership, because
            # nothing on this thread commits between here and the re-exec.
            rewind_offset()
            started = time.monotonic()
            self._await_settle_before_reexec()
            waited = time.monotonic() - started
            if waited >= SETTLE_WAIT_EVICTION_WARN_SECONDS:
                logger.warning(
                    "self_update[boundary=pre_accept]: the settle wait took %.0fs, "
                    "past the consumer's poll interval, so the group has likely "
                    "dropped this member; the command's offset was rewound "
                    "before the wait, so the replacement process re-reads it "
                    "friction_type=self_update_settle_outlasted_poll_interval",
                    waited,
                )

        self.executor.self_update(
            boundary=EnumSelfUpdateBoundary.PRE_ACCEPT,
            skip=self._skip_self_update,
            on_before_reexec=_before_reexec,
        )

    def _self_update_guarded(
        self, boundary: EnumSelfUpdateBoundary, where: str
    ) -> None:
        """Self-update at one boundary; a failure is logged and the agent stays put."""
        try:
            self.executor.self_update(
                boundary=boundary,
                skip=self._skip_self_update,
                on_before_reexec=self._await_settle_before_reexec,
            )
        except Exception as e:  # noqa: BLE001
            logger.error(  # noqa: TRY400
                "Self-update at the %s boundary failed, "
                "staying on the current image: %s "
                "friction_type=self_update_boundary_failed",
                where,
                e,
            )

    def _self_update_post_terminal(self) -> None:
        """Self-update boundary after a job reaches a terminal, published state.

        This is the deferral half of OMN-16442: an agent that finds itself
        behind while a deploy is in flight does NOT interrupt that deploy --
        the deploy completes on the version it started on, and the update fires
        here, at the next boundary.
        """
        self._self_update_guarded(EnumSelfUpdateBoundary.POST_TERMINAL, "post-terminal")

    def _maybe_self_update_idle(self) -> None:
        # Self-update boundary on the poll loop's idle branch (OMN-18200).
        #
        # The third boundary, and the only one that is not job-driven. Both
        # OMN-16442 boundaries fire inside the handling of a command, so an agent
        # with no traffic can never pick up a fix -- including, and especially, a
        # fix to itself (2026-09-14: the only merge that would have published a
        # rebuild command was the change to this process).
        #
        # Two guards, both asserted: an accepted or in-progress job means a deploy is running and
        # a re-exec would abort it (OMN-16442); a result awaiting its terminal publish is durable
        # but would be delayed by a restart for no reason. The interval is stamped whether or not
        # a guard lets the check through, so a guarded agent re-checks one interval later.
        #
        now = time.monotonic()
        if (
            self._last_idle_self_update is not None
            and now - self._last_idle_self_update < SELF_UPDATE_IDLE_INTERVAL_SECONDS
        ):
            return
        self._last_idle_self_update = now

        if self.job_store.has_active_job():
            logger.info(
                "self_update[boundary=%s]: a job is in flight, deferring",
                EnumSelfUpdateBoundary.IDLE_HEARTBEAT.value,
            )
            return
        if pending := self.job_store.get_pending_publish():
            logger.info(
                "self_update[boundary=%s]: %d result(s) still awaiting publish, "
                "deferring",
                EnumSelfUpdateBoundary.IDLE_HEARTBEAT.value,
                len(pending),
            )
            return

        self._self_update_guarded(EnumSelfUpdateBoundary.IDLE_HEARTBEAT, "idle")

    def _branch_install_argv(self, command: str, in_job: bool = False) -> list[str]:
        """The handler's argv; a merge probe gets each declared repository's clone and running ref."""
        argv = [
            sys.executable,
            BRANCH_INSTALL_ENTRY,
            command,
            f"--state-dir={STATE_DIR}",
            "--compose-project",
            lane_config_for(EnumRuntimeLane.DEV).compose_project,
            *_compose_file_args(EnumRuntimeLane.DEV),
            *(["--in-job"] if in_job else []),
        ]
        if command in ("apply", "release-due"):
            for repository in _declared_branch_install_repos():
                clone = (
                    Path(REPO_DIR)
                    if repository == "omnibase_infra"
                    else _sibling_clone(repository)
                )
                running = self._idle_read_running_ref(repository)
                if clone is not None and running:
                    argv += [
                        "--clone",
                        f"{repository}={clone}",
                        "--running-ref",
                        f"{repository}={running}",
                    ]
        return argv

    def _run_branch_installs(
        self, command: str, in_job: bool = False
    ) -> subprocess.CompletedProcess[str] | None:
        """Run one handler command and relay its log lines into the agent's log (OMN-17427).

        The handler writes the detector line (``BRANCH-INSTALL-MISSING``) and the
        apply report to stderr; relaying them is what puts them in the job log.
        ``None`` when the handler could not be run at all.
        """
        env = {
            **os.environ,
            "PYTHONPATH": ":".join(
                p for p in (f"{REPO_DIR}/src", os.environ.get("PYTHONPATH", "")) if p
            ),
        }
        timeout = (
            BRANCH_INSTALL_APPLY_TIMEOUT_SECONDS
            if command == "apply"
            else BRANCH_INSTALL_CHECK_TIMEOUT_SECONDS
        )
        try:
            result = self._branch_install_exec(
                self._branch_install_argv(command, in_job), timeout, env
            )
        except (OSError, subprocess.TimeoutExpired):
            logger.exception(
                "branch install %s could not run friction_type=branch_install_failed",
                command,
            )
            return None
        for line in result.stderr.splitlines():
            if "friction_type=" in line:
                logger.error("%s", line)
            elif line.strip():
                logger.info("%s", line)
        if result.returncode not in (0, BRANCH_INSTALL_EXIT_NOT_WHOLE):
            logger.error(
                "branch install %s exited %s: %s friction_type=branch_install_failed",
                command,
                result.returncode,
                (result.stdout.strip() or result.stderr.strip())[-300:],
            )
        return result

    def _apply_branch_installs_in_job(self, lane: EnumRuntimeLane) -> bool:
        """Apply the declared dev-lane branch installs to the build a job just created (OMN-26300).

        Called with the lane lock held, after the rebuild and BEFORE the boot guard and the
        health gate judge the build, so an install that makes the runtime healthy is in what
        the gate reads. The job's own recreate took the recreate window, so the apply is not
        held for another. Never a verdict: the gate judges whatever is running, and a failed
        apply is logged at ERROR. Dev lane only; returns whether every install read back whole.
        """
        if (
            lane is not EnumRuntimeLane.DEV
            or EnumRuntimeLane.DEV not in self._allowed_lanes
            or not _declared_branch_install_repos()
        ):
            return True
        result = self._run_branch_installs("apply", in_job=True)
        return result is not None and result.returncode == 0

    def _job_reading(self, call: str, *args: object) -> None:
        """OMN-24562: run one job-reading entry; a load or call error is logged, never raised."""
        try:
            getattr(load_dev_boot_guard(JOB_READING), call)(*args)
        except Exception:
            logger.exception("deploy job reading %s failed", call)

    def _maybe_reapply_branch_installs(self) -> None:
        """Idle tick: detect a declared install missing from its container and put it back.

        Covers every recreate the job path does not see (a hand refresh, the
        settle worker's pin recreate, a rollback). Throttled. Releasing a merged
        or expired install touches no container and runs unlocked; an apply takes
        the dev lane lock and is skipped for this tick when another writer holds it.
        The apply entry waits for the recreate window before it restarts (OMN-25912).
        """
        if EnumRuntimeLane.DEV not in self._allowed_lanes:
            return
        tick = time.monotonic()
        if (
            self._branch_installs_last_check is not None
            and tick - self._branch_installs_last_check
            < BRANCH_INSTALL_CHECK_INTERVAL_SECONDS
        ):
            return
        self._branch_installs_last_check = tick
        if not _declared_branch_install_repos():
            return
        self._run_branch_installs("release-due")
        checked = self._run_branch_installs("check")
        if checked is None or checked.returncode != BRANCH_INSTALL_EXIT_NOT_WHOLE:
            return
        try:
            with lane_lock(
                lane_config_for(EnumRuntimeLane.DEV).compose_project,
                lane=EnumRuntimeLane.DEV.value,
                ref="branch-installs",
                timeout=BRANCH_INSTALL_LOCK_TIMEOUT_SECONDS,
            ):
                self._run_branch_installs("apply")
        except LaneLockContendedError as exc:
            logger.info("branch install apply waits for the dev lane lock: %s", exc)
            _registered_installs().record_hold(
                "lane_lock_held_by_deploy", f"a deploy holds the dev lane: {exc}"
            )

    def _latest_branch_installs(self) -> dict[str, object]:
        """The declared installs, the last readback and each held install's reason, for ``/branch-installs``."""
        return dict(_registered_installs().listing())

    def _maybe_idle_converge(self) -> None:
        # Converge on a followed repository's dev head when idle (OMN-19509, rule in
        # deploy_agent.idle_converge), one check per interval. Each followed repository
        # (OMN-20867) and the declared web source (OMN-22808) is decided in turn; the
        # first converge runs as an ordinary job (agent/idle-converge), after the recreate window.
        if self._router is None:
            return
        tick = time.monotonic()
        if (
            self._idle_converge_last_check is not None
            and tick - self._idle_converge_last_check
            < IDLE_CONVERGE_CHECK_INTERVAL_SECONDS
        ):
            return
        self._idle_converge_last_check = tick

        now = self._idle_converge_now()
        # OMN-20864: a lane with no running runtime is restored, not followed; first,
        # because the converge below reads that container's revision and can only refuse.
        lane_down = self._maybe_idle_restore(now)
        # OMN-19998: the heartbeat beats whatever the lane does next; a lane
        # that is down runs no revision, so it beats unread.
        for repository in DEV_TAG_FOLLOWED_REPOSITORIES:
            self._record_dev_tag_heartbeat(repository, now, lane_down=lane_down)
        if lane_down:
            return
        decision: ModelIdleConvergeDecision | None = None
        web = _web_source()
        followed = (*IDLE_CONVERGE_REPOSITORIES, *((web.repository,) if web else ()))
        for repository in followed:
            decision = self._decide_idle_converge(repository, now)
            last = self._idle_converge_last_verdicts.get(repository)
            if decision.verdict not in (last, EnumIdleConvergeVerdict.CONVERGE):
                logger.info(
                    "idle converge: %s (%s)", decision.verdict.value, decision.detail
                )
            self._idle_converge_last_verdicts[repository] = decision.verdict
            if decision.verdict is EnumIdleConvergeVerdict.CONVERGE:
                break
        assert decision is not None  # FOLLOWED_REPOSITORIES is never empty
        self._idle_converge_last_verdict = decision.verdict
        if decision.verdict is not EnumIdleConvergeVerdict.CONVERGE:
            # OMN-19998: dev needs nothing, so the stability lane may take dev's tag.
            self._maybe_stability_follow(now)
            return
        assert decision.head_ref is not None  # CONVERGE always names the head
        # OMN-19507: a converge waits for the load gate like any deploy; its head is
        # not marked attempted, so it runs once the gate opens (OMN-26431: row either way).
        cmd = converge_command(released=decision.released)
        if self._idle_build_gate.refuses(cmd):
            return  # OMN-26493: that head's last dev job failed; one ledger row per head
        if not self._idle_converge_gate_open(cmd.requested_by):
            self._job_reading("record_deferred", repository, decision.head_ref, now)
            return
        self._idle_converge_attempted.add(decision.head_ref)
        self._accept_idle_job("idle converge", logging.INFO, cmd, decision.detail)
        self._job_reading("record_queued", repository, decision, cmd, now)
        self._execute_command(cmd)

    def _accept_idle_job(
        self, label: str, level: int, cmd: ModelRebuildRequested, detail: str
    ) -> None:
        # Log the idle build the agent starts, then record its job as accepted.
        id_, by = cmd.correlation_id, cmd.requested_by
        logger.log(level, "%s: running %s as %s: %s", label, id_, by, detail)
        self.job_store.accept(id_, cmd.model_dump(mode="json"))

    def _maybe_stability_follow(
        self, now: datetime
    ) -> ModelStabilityFollowDecision | None:
        # Rebuild the stability lane onto the dev tag the dev lane ran with a
        # passing deploy record (OMN-19998, OMN-21485). Only on a lab dev agent
        # whose fence admits the stability lane (``lane_policy.follows_stability``);
        # see ``idle_converge.decide_stability_follow`` for the rule. The rebuild
        # is an ordinary job through ``_execute_command``, under the same
        # single-flight, lane lock and load gate, with its own job record and
        # terminal event named ``agent/stability-follow-tag``: the stability
        # lane's own receipt.
        if not follows_stability(self._allowed_lanes):
            return None
        decisions: list[ModelStabilityFollowDecision] = []
        for repository in DEV_TAG_FOLLOWED_REPOSITORIES:
            tags = self._idle_read_dev_tags(repository)
            # OMN-21485: dev's own deploy record and the tag dev ran decide; the
            # partial binds the repository so containment reads the same seam
            # the heartbeat uses.
            dev_tag = select_dev_ran_tag(
                tags or [],
                self._idle_read_running_ref(repository),
                functools.partial(self._idle_running_contains, repository),
            )
            stability_ref = self._stability_read_running_ref(repository)
            decision = decide_stability_follow(
                ModelStabilityFollowInputs(
                    tags=tuple(tags) if tags is not None else None,
                    dev_ran_tag_sha=dev_tag.sha if dev_tag else None,
                    dev_receipt=self.job_store.latest_terminal_status(
                        EnumRuntimeLane.DEV.value
                    ),
                    stability_running_ref=stability_ref,
                    stability_contains_tag=self._contains_newest(
                        repository, dev_tag, stability_ref
                    ),
                    job_active=self.job_store.has_active_job(),
                    frozen_reason=getattr(
                        self, "_lane_flags", ModelLaneFlags()
                    ).frozen_reason(now),
                    attempted=frozenset(self._stability_follow_attempted),
                )
            )
            decisions.append(decision)
            if decision.verdict is EnumStabilityFollowVerdict.FOLLOW:
                break
        decision = decisions[-1]
        if decision.verdict is not self._stability_follow_last_verdict:
            if decision.verdict is not EnumStabilityFollowVerdict.FOLLOW:
                logger.info(
                    "stability follow: %s (%s)", decision.verdict.value, decision.detail
                )
            self._stability_follow_last_verdict = decision.verdict
        if decision.verdict is not EnumStabilityFollowVerdict.FOLLOW:
            return decision
        assert decision.followed_tag is not None  # FOLLOW names the tag
        assert decision.followed_tag_sha is not None
        cmd = stability_follow_command(decision.followed_tag, repository, STATE_DIR)
        if not self._idle_converge_gate_open(cmd.requested_by, dev=False):
            return decision
        self._stability_follow_attempted.add(decision.followed_tag_sha)
        logger.info(
            "stability follow: running %s as %s: %s",
            cmd.correlation_id,
            cmd.requested_by,
            decision.detail,
        )
        self.job_store.accept(cmd.correlation_id, cmd.model_dump(mode="json"))
        self._execute_command(cmd)
        return decision

    def _contains_newest(
        self, repository: str, newest: ModelDevTag | None, running_ref: str | None
    ) -> bool:
        """Whether ``running_ref`` is a commit past ``newest`` that contains it."""
        return (
            newest is not None
            and running_ref is not None
            and running_ref != newest.sha
            and self._idle_running_contains(repository, newest.sha, running_ref)
        )

    def _maybe_idle_restore(self, now: datetime) -> bool:
        """Restore the lane when its main runtime is not running (OMN-20864).

        True when the lane is DOWN, whatever the decision; the rule is decide_restore.
        """
        presence, presence_detail = self._idle_read_runtime_presence()
        decision = decide_restore(
            ModelIdleRestoreInputs(
                now=now,
                presence=presence,
                presence_detail=presence_detail,
                job_active=self.job_store.has_active_job(),
                last_activity=max(
                    self.job_store.last_completed_at()
                    or self._idle_converge_started_at,
                    self._idle_converge_started_at,
                ),
                last_attempt=self._idle_restore_last_attempt,
                frozen_reason=getattr(
                    self, "_lane_flags", ModelLaneFlags()
                ).frozen_reason(now),
            )
        )
        last = self._idle_restore_last_verdict
        if decision.verdict not in (last, EnumIdleRestoreVerdict.RESTORE):
            logger.info(
                "idle restore: %s (%s)", decision.verdict.value, decision.detail
            )
        self._idle_restore_last_verdict = decision.verdict
        if not presence.restorable:
            return False
        if decision.verdict is not EnumIdleRestoreVerdict.RESTORE:
            return True
        if waiting := _registered_installs().restore_yield(presence.value):
            logger.info("idle restore: leaves the recreate window to %s", waiting)
            return True
        cmd = restore_command()
        if self._idle_build_gate.refuses(cmd) or not self._idle_converge_gate_open(
            cmd.requested_by
        ):
            return True
        self._idle_restore_last_attempt = now
        self._accept_idle_job("idle restore", logging.WARNING, cmd, decision.detail)
        self._execute_command(cmd)
        return True

    def _decide_idle_converge(
        self, repository: str, now: datetime
    ) -> ModelIdleConvergeDecision:
        """One followed repository's decision, every read taken first."""
        assert self._router is not None
        routed_to = self._router.table.route(
            EnumRuntimeLane.DEV, f"gha/{repository}/idle-converge"
        )
        # OMN-22808: a web merge publishes no rebuild to any instance, so no
        # routing row sends it elsewhere; this instance is its only follower.
        web = getattr(_web_source(), "repository", None) == repository
        routed_elsewhere = web or routed_to != self._router.instance.name
        lane_flags = getattr(self, "_lane_flags", ModelLaneFlags())
        running_ref = head_ref = probe_blocker = windows_error = None
        # OMN-26316: with a declared lag bound the instance's own repository is
        # read too, so the bound covers a merge its trigger never delivered.
        if routed_elsewhere or lane_flags.max_dev_lag() is not None:
            try:
                probe_blocker = self._idle_probe_blocker(now)
            except Exception as exc:  # noqa: BLE001 - an unread schedule refuses
                windows_error = (
                    f"probe schedule unreadable: {type(exc).__name__}: {exc}"
                )
            running_ref, head_ref = self._idle_lag_refs(repository, routed_elsewhere)
        behind_since = next_behind_since(
            self._dev_lag_behind_since.get(repository), running_ref, head_ref, now
        )
        self._dev_lag_behind_since.pop(repository, None)
        if behind_since is not None:
            self._dev_lag_behind_since[repository] = behind_since
        self._save_clocks()
        if not web:  # the drift record names the runtime container and image
            self._record_dev_lane_drift(
                repository, running_ref, head_ref, behind_since, lane_flags, now
            )
        inputs = ModelIdleConvergeInputs(
            now=now,
            repository=repository,
            routed_elsewhere=routed_elsewhere,
            job_active=self.job_store.has_active_job(),
            last_activity=max(
                self.job_store.last_completed_at() or self._idle_converge_started_at,
                self._idle_converge_started_at,
            ),
            running_ref=running_ref,
            head_ref=head_ref,
            probe_blocker=probe_blocker,
            windows_error=windows_error,
            attempted_heads=frozenset(self._idle_converge_attempted),
            frozen_reason=lane_flags.frozen_reason(now),
            behind_since=behind_since,
            max_lag=lane_flags.max_dev_lag(),
            max_probe_deferral=lane_flags.max_probe_deferral(),
        )
        decision = decide_idle_converge(inputs)
        self._job_reading("record_idle", self._idle_read_head_ref, inputs, decision)
        return decision

    def _save_clocks(self) -> None:
        # OMN-19998: the lag and idle clocks outlive a self-update re-exec.
        started = self._idle_converge_started_at
        idle = max(self.job_store.last_completed_at() or started, started)
        record = {
            "behind_since": {
                k: v.isoformat() for k, v in self._dev_lag_behind_since.items()
            },
            "idle_since": idle.isoformat(),
        }
        try:
            (STATE_DIR / CLOCKS_FILENAME).write_text(json.dumps(record))
        except OSError as exc:
            logger.warning("agent clocks not saved: %s", exc)

    def _record_dev_lane_drift(
        self,
        repository: str,
        running_ref: str | None,
        head_ref: str | None,
        behind_since: datetime | None,
        lane_flags: ModelLaneFlags,
        now: datetime,
    ) -> None:
        # Keep the lane's drift behind ``repository``'s head, and say it (OMN-21146).
        #
        # An overdue lane is published, then again every
        # :data:`DEV_LANE_DRIFT_REPUBLISH_AFTER` while it stays overdue, with a
        # WARNING carrying ``friction_type=dev_lane_drift``. A lane that was
        # published overdue and now runs the head is published once more, cleared.
        if (max_lag := lane_flags.max_dev_lag()) is None:
            return
        on_head = running_ref is not None and running_ref == head_ref
        if behind_since is None:
            if not on_head:
                return  # an unread ref proves nothing; keep what was known
            previous = self._dev_lane_drift.pop(repository, None)
            published = self._dev_lane_drift_published_at.pop(repository, None)
            if previous is None or published is None:
                return
            assert running_ref is not None and head_ref is not None
            cleared = previous.model_copy(
                update={
                    "running_image": self._idle_read_running_image(),
                    "running_ref": running_ref,
                    "head_ref": head_ref,
                    "behind_since": None,
                    "observed_at": now,
                    "lag_seconds": 0,
                    "overdue": False,
                }
            )
            logger.info(
                "dev lane drift cleared: %s runs %s %s, the dev head",
                cleared.runtime_container,
                repository,
                head_ref[:12],
            )
            self._dev_lane_drift[repository] = cleared
            publish_dev_lane_drift(cleared.model_dump(mode="json"), self._kafka_config)
            return
        assert self._router is not None
        container = _runtime_container_for_lane(EnumRuntimeLane.DEV)
        drift = dev_lane_drift(
            instance=self._router.instance.name,
            repository=repository,
            runtime_container=container,
            running_image=self._idle_read_running_image(),
            running_ref=running_ref,
            head_ref=head_ref,
            behind_since=behind_since,
            max_lag=max_lag,
            now=now,
        )
        if drift is None:
            return
        self._dev_lane_drift[repository] = drift
        if not drift.overdue:
            return
        last = self._dev_lane_drift_published_at.get(repository)
        if last is not None and now - last < DEV_LANE_DRIFT_REPUBLISH_AFTER:
            return
        logger.warning(
            "dev lane drift: %s on %s runs %s %s (image %s), behind dev head %s "
            "for %ds, past its %ds bound friction_type=dev_lane_drift",
            drift.instance,
            drift.runtime_container,
            repository,
            drift.running_ref[:12],
            drift.running_image or "unread",
            drift.head_ref[:12],
            drift.lag_seconds,
            drift.max_lag_seconds,
        )
        publish_dev_lane_drift(drift.model_dump(mode="json"), self._kafka_config)
        self._dev_lane_drift_published_at[repository] = now

    def _record_dev_tag_heartbeat(
        self, repository: str, now: datetime, *, lane_down: bool = False
    ) -> None:
        """Beat against ``repository``'s newest dev tag, and alarm (OMN-19998).

        Every instance beats, whatever the routing table sends it: a lab lane
        that runs an old omnimarket is the defect whichever instance it is.
        Published every :data:`DEV_TAG_HEARTBEAT_INTERVAL` and at once when
        the alarm changes; a raised alarm logs an ERROR carrying
        ``friction_type=dev_tag_lag``.
        """
        assert self._router is not None
        running_ref = None if lane_down else self._idle_read_running_ref(repository)
        tags = self._idle_read_dev_tags(repository)
        newest = tags[-1] if tags else None
        behind_since = dev_tag_behind_since(
            tags or [],
            running_ref,
            self._dev_tag_behind_since.get(repository),
            now,
            running_contains_newest=(
                newest is not None
                and running_ref is not None
                and running_ref != newest.sha
                and self._idle_running_contains(repository, newest.sha, running_ref)
            ),
        )
        self._dev_tag_behind_since[repository] = behind_since
        beat = dev_tag_heartbeat(
            instance=self._router.instance.name,
            repository=repository,
            runtime_container=_runtime_container_for_lane(EnumRuntimeLane.DEV),
            running_ref=running_ref,
            tags=tags,
            behind_since=behind_since,
            now=now,
        )
        previous = self._dev_tag_heartbeat.get(repository)
        self._dev_tag_heartbeat[repository] = beat
        if beat.alarm:
            logger.error(
                "dev tag lag: %s on %s runs %s %s, behind its newest dev tag %s "
                "for %ds, past the %ds bound friction_type=dev_tag_lag",
                beat.instance,
                beat.runtime_container,
                repository,
                (beat.running_ref or "unread")[:12],
                beat.newest_tag,
                beat.lag_seconds,
                beat.alarm_after_seconds,
            )
        last = self._dev_tag_heartbeat_published_at.get(repository)
        held = last is not None and now - last < DEV_TAG_HEARTBEAT_INTERVAL
        if held and previous is not None and previous.alarm == beat.alarm:
            return
        # OMN-23540: off the tick, and never two at once. The send is a synchronous
        # Kafka send and flush that a broker which accepts and never answers holds
        # for 60 seconds, so it runs on its own daemon thread: a blocked send holds
        # neither the tick nor a stop. While one is still running no second starts,
        # and the published time is cleared so the next tick sends the newest beat
        # at once (an alarm change is not lost behind a hung send). One attempt, no
        # retry: the next heartbeat replaces a lost one.
        if (send := self._dev_tag_heartbeat_send) is not None and send.is_alive():
            self._dev_tag_heartbeat_published_at.pop(repository, None)
            return
        job = (beat.model_dump(mode="json"), self._kafka_config)
        send = threading.Thread(target=publish_dev_tag_heartbeat, args=job, daemon=True)
        send.start()
        self._dev_tag_heartbeat_send = send
        self._dev_tag_heartbeat_published_at[repository] = now

    def _latest_dev_tag_heartbeat(self) -> dict[str, object]:
        """``GET /dev-tag-heartbeat``: the latest beat per tag-followed repository."""
        return {
            repository: beat.model_dump(mode="json")
            for repository, beat in dict(self._dev_tag_heartbeat).items()
        }

    def _latest_dev_lane_drift(self) -> dict[str, object]:
        """``GET /dev-lane-drift``: the latest drift per followed repository."""
        return {
            repository: drift.model_dump(mode="json")
            for repository, drift in dict(self._dev_lane_drift).items()
        }

    def _maybe_converge_forward_migration(self) -> None:
        """Apply changed checkout migrations once per fingerprint on an idle dev lane."""
        if not is_lab_dev_fence(self._allowed_lanes):
            return
        tick = time.monotonic()
        if (
            self._migration_converge_last_check is not None
            and tick - self._migration_converge_last_check
            < MIGRATION_CONVERGE_CHECK_INTERVAL_SECONDS
        ):
            return
        self._migration_converge_last_check = tick
        if self.job_store.has_active_job():
            return
        fingerprint = read_checkout_migration_fingerprint()
        if fingerprint is None:
            if self._migration_converge_last_verdict != "unreadable":
                logger.warning("migration tree fingerprint unreadable")
            self._migration_converge_last_verdict = "unreadable"
            return
        recorded = read_applied_migration_fingerprint(STATE_DIR, EnumRuntimeLane.DEV)
        if fingerprint == recorded:
            if self._migration_converge_last_verdict != "applied":
                logger.info(
                    "forward migration converge: checkout migration tree already applied"
                )
            self._migration_converge_last_verdict = "applied"
            return
        self._migration_converge_last_verdict = "changed"
        if fingerprint in self._migration_converge_attempted:
            return
        # OMN-26106: the migration belongs to the idle converge, so the window sees
        # that converge's requester; it runs no command of its own to name.
        if not self._idle_converge_gate_open(converge_command().requested_by):
            return
        self._migration_converge_attempted.add(fingerprint)
        logger.info(
            "forward migration converge: checkout migration tree %s differs from "
            "the last applied %s; applying the forward migration "
            "(no runtime service is restarted)",
            fingerprint[:12],
            recorded[:12] if recorded else "none",
        )
        try:
            applied = self.executor.converge_forward_migration(lane=EnumRuntimeLane.DEV)
            logger.info("forward migration converge succeeded for %s", applied[:12])
        except Exception as exc:
            logger.exception(
                "forward migration converge FAILED for %s: %s. Writers built "
                "against these migrations will fail readiness until the forward "
                "migration applies",
                fingerprint[:12],
                exc,
            )

    def _idle_converge_gate_open(self, who: str, dev: bool = True) -> bool:
        """Whether the load gate (OMN-19507) and recreate window (OMN-25912) admit it."""
        if (gate := getattr(self, "_load_gate", None)) is not None:
            decision = gate.check()
            deferred = decision.verdict is EnumLoadGateVerdict.DEFER
            if deferred and self._load_gate_last_verdict is not decision.verdict:
                logger.info(
                    "idle converge: deferred by load gate %s", decision.describe()
                )
            self._load_gate_last_verdict = decision.verdict
            if deferred:
                return False
        # OMN-19998: dev=False is a job that never recreates dev (the stability
        # follow); asking the dev window would spend it for the dev merge build.
        return not dev or load_dev_boot_guard(DEV_ROLL_EVENTS).window_admits(self, who)

    def _execute_command(self, cmd: ModelRebuildRequested) -> None:
        """Run one accepted command to its terminal state. BLOCKING, by design.

        OMN-18636: synchronous, because every statement in it and in ``_run_deploy``
        blocks; it runs off the event loop thread through ``DeployAgent._offload``.
        """
        self._job_reading("record_command", cmd)  # OMN-26431: the queued row
        try:
            with single_flight_lock():
                self._run_deploy(cmd)
        except DeployInProgressError:
            logger.warning(
                "Single-flight lock held — rejecting %s (in_progress)",
                cmd.correlation_id,
            )
            self._publish_rejected(cmd, reason=EnumRejectionReason.IN_PROGRESS)
            return

        # OMN-16442 job boundary: the job has a terminal status, and the
        # single-flight lock is released. Its result is published, or -- on a
        # passing dev job since OMN-19501 -- owed by the settle worker, which
        # this boundary waits for before any re-exec. Deliberately
        # outside the `with` block above — a re-exec must not happen while this
        # process holds the deploy lock.
        self._self_update_post_terminal()

    def _run_deploy(self, cmd: ModelRebuildRequested) -> None:
        """Execute every phase of one deploy. BLOCKING — see ``_execute_command``."""
        self._state = "deploying"
        cid = cmd.correlation_id
        health_checks = []
        # OMN-18057: what the deploy ACTUALLY did, for the terminal event.
        # rebuild_scope has always returned the services it brought up and this
        # method has always discarded the return, which is why every terminal
        # event reported services_restarted=[] for a scope-default deploy.
        services_restarted: list[str] = []
        # OMN-20867: the lane-mirror step's receipt; None until it runs.
        lane_mirror: ModelLaneMirrorReceipt | None = None
        # OMN-18545: the resolved sha is a PROPERTY OF THIS JOB, cleared here
        # like the two above. It lives on the agent, which outlives the job, and
        # the lab overlay is now reachable from the failing path too (see the
        # repair build in the `except` below) -- so a job that dies before
        # git_pull would otherwise build images and stamp a record for the
        # PREVIOUS job's commit, which this job never deployed. An unresolved sha
        # must read as unresolved.
        self._current_git_sha = ""
        # OMN-19501: the settle this job hands off, built only on the passing
        # path, inside the lane lock, from facts frozen before the lock drops.
        settle: Callable[[], None] | None = None

        def on_phase_update(phase: Phase, status: PhaseStatus) -> None:
            self.job_store.update_phase(cid, phase, status)

        try:
            # OMN-18572. THE LANE'S OWN LOCK, HELD FOR THE WHOLE JOB.
            #
            # OMN-18124 put this lock around `git_pull` alone, because the
            # deploy-source clone was the shared thing it was reasoning about.
            # Every phase after it -- the build, the compose up, the verify,
            # the lab-overlay apply -- then ran with the lane UNLOCKED, so a
            # concurrent `onex-runtime-deploy` took the same lock
            # uncontended and recreated the project underneath a job that was
            # mid-flight. Measured 2026-09-17: a hand deploy entered at 11:20Z
            # against job 746a118a, accepted 11:07:45Z and still in its runtime
            # phase; the lane answered 000 on all three published ports for
            # about six minutes with containers stranded in `Created`.
            #
            # `single_flight_lock` above does NOT cover this. It serializes this
            # agent against itself and says nothing about any other writer on
            # the host, which is why nothing refused.
            #
            # Re-entrant by construction: `git_pull` takes the same project and
            # the client's ONEX_LANE_LOCK_HELD token makes that a no-op, the
            # same rule `lane_lock.sh` applies to nested shell callers.
            #
            # The lock wraps the phases and NOT the terminal publish below. A
            # publish is a bus write, not a lane mutation, and holding a lane
            # lock across a retrying publish would serialize the next merge
            # behind a broker problem that has nothing to do with the lane.
            #
            # OMN-19501: nor, any more, the k3s lab-overlay apply and the
            # onex-api pin delivery. The lock is released at the compose
            # verdict; see the settle hand-off below.
            #
            # OMN-19544 AC1: THE HOST SLOT, OUTSIDE THE LANE LOCK. On a host
            # this instance shares with a prover, the job takes the host's
            # lease before its first phase, or ends without touching anything,
            # and keeps it for the verify window after its last, so the
            # post-merge verify job reads the lane this job built. A no-op on
            # an instance with no host slot.
            with (
                job_lease(
                    self._host_slot,
                    self._host_slot_owner,
                    verify_window=self._host_slot_verify_window,
                    reason=f"deploy job {cid}",
                ),
                lane_lock(
                    lane_config_for(cmd.runtime_lane).compose_project,
                    lane=cmd.runtime_lane.value,
                    ref=cmd.git_ref,
                    timeout=DEFAULT_LANE_LOCK_TIMEOUT_SECONDS,
                ),
                # OMN-19998: a lab dev agent may also deploy the stability
                # lane; the dev lane's env fragment applies to a dev job only.
                active_deploy_lane(cmd.runtime_lane),
            ):
                # OMN-15181: boundary-level guard — a prod request may only
                # deploy a digest already proven in stability-test. Must run
                # before ANY deploy effect (preflight included), not just before
                # health checks. Previously implemented
                # (assert_prod_request_has_stability_digest) but never called
                # from the live consume/execute path — dead code, unit-tested in
                # isolation only.
                #
                # Round 4 (Finding 11): the guard is resolved PER-SERVICE, not
                # per-lane — a runtime-effects request must be compared against
                # the effects stability container, not the runtime one
                # (resolve_prod_target_service / resolve_stability_ready_digest).
                # Previously every prod request was compared against the RUNTIME
                # stability digest unconditionally, wrongly rejecting a
                # runtime-effects command carrying its own stability-proven
                # digest.
                if cmd.runtime_lane == EnumRuntimeLane.PROD:
                    target_service = resolve_prod_target_service(cmd)
                    stability_digest = self.executor.resolve_stability_ready_digest(
                        target_service
                    )
                    assert_prod_request_has_stability_digest(
                        cmd, stability_ready_digest=stability_digest
                    )

                # Preflight
                load_dev_boot_guard().run_preflight(self.executor, cmd, on_phase_update)

                # OMN-21279: retain the previous generation's compose settings
                # before git_pull replaces them. The guard has no non-dev path.
                dev_guard = None
                if cmd.runtime_lane is EnumRuntimeLane.DEV and cmd.scope in (
                    Scope.RUNTIME,
                    Scope.FULL,
                ):
                    # OMN-24216: mount the command's overlays revision, or clear it; a
                    # refusal ends the job before any build.
                    # OMN-26725: WORKSPACE_ROOT lives in the executor module, not here.
                    exec_mod = sys.modules["deploy_agent.executor"]
                    exec_mod.load_dev_boot_guard(
                        "nodes.node_setup_local_provision_effect.runtime_overlay_revision"
                    ).apply(exec_mod, STATE_DIR, os.environ, cmd.overlay_ref)
                    dev_guard = DevBootGuard(self.executor, STATE_DIR)
                    dev_guard.prepare(cmd.model_dump(mode="json"))

                # Git pull -- OMN-18124: under the lane's host lock, the same
                # per-compose-project lock refresh_dev_lane.sh takes. The
                # deploy-source clone is shared with that script, and this agent
                # took nothing until now.
                self._current_git_sha = self.executor.git_pull(
                    cmd.git_ref, lane=cmd.runtime_lane, on_phase_update=on_phase_update
                )
                # OMN-26678: a replayed completion event reads the sha from the record.
                self.job_store.record_git_sha(cid, self._current_git_sha)

                # Regenerate compose from catalog (non-fatal — logs warning on failure)
                self.executor.compose_gen(
                    SCOPE_BUNDLES.get(cmd.scope, ["core", "runtime"]),
                    on_phase_update=on_phase_update,
                    lane=cmd.runtime_lane,
                )

                # Seed Infisical before containers start (non-fatal). OMN-19522:
                # the executor records it SKIPPED on an instance with none.
                self.executor.seed_infisical(
                    on_phase_update=on_phase_update, lane=cmd.runtime_lane
                )

                # Runtime/full deploys must not start with stale endpoint env values.
                if cmd.scope in (Scope.RUNTIME, Scope.FULL):
                    self.executor.validate_llm_endpoint_env_contract()

                # A compose failure and a probe timeout are as capable of
                # leaving dev down as VerificationFailedError. Recover all
                # failed dev attempts while the lane lock is still held.
                protection = (
                    dev_guard.protect(
                        str(cid),
                        self._current_git_sha,
                        lambda error: self.job_store.complete(
                            cid,
                            status="failed",
                            errors=[error],
                            settling_stage=EnumJobSettlingStage.BOOT_RECOVERY,
                        ),
                    )
                    if dev_guard is not None
                    else contextlib.nullcontext()
                )
                with protection:
                    # Rebuild — pass git_sha so _compose_build can bust the COPY src/ layer
                    # cache. prod pulls the pinned digest instead of rebuilding from a ref.
                    # OMN-24562: a stability lane read down by the guard's own
                    # probe may deploy with no point; see the handler.
                    rollback_point = load_dev_boot_guard(
                        "handler_stability_rollback_waiver"
                    ).admit_rollback_point(
                        lane=cmd.runtime_lane,
                        scope=cmd.scope,
                        correlation_id=cid,
                        record_dir=self.job_store.state_dir / "rollback-waivers",
                        targets=lane_config_for(
                            cmd.runtime_lane
                        ).runtime_health_targets,
                        probe=lambda **kw: self.executor._probe_runtime_health(**kw),
                        capture=lambda: capture_rollback_point(
                            self.executor, cmd.runtime_lane
                        ),
                    )
                    services_restarted = self.executor.rebuild_scope(
                        cmd.scope,
                        cmd.services,
                        on_phase_update=on_phase_update,
                        git_sha=self._current_git_sha,
                        # OMN-16442/OMN-17291: the command's own pin, carried through to
                        # stage_workspace.sh as DEPLOY_REF for workspace-mode builds.
                        git_ref=cmd.git_ref,
                        build_source=cmd.build_source,
                        lane=cmd.runtime_lane,
                        image_digest=cmd.image_digest,
                        declared_pr=cmd.open_pr,
                        sibling_tags=cmd.sibling_tags,
                    )

                    # OMN-26300: a registered install goes into this build BEFORE the
                    # boot guard and the health gate judge it; neither is skipped or relaxed.
                    self._apply_branch_installs_in_job(cmd.runtime_lane)

                    if dev_guard is not None:
                        dev_guard.wait(deployed_generation=True)

                    # prod must serve exactly the pinned digest: verify the running
                    # container image digest equals the requested digest BEFORE any
                    # health check, failing closed on mismatch.
                    if cmd.runtime_lane == EnumRuntimeLane.PROD and cmd.image_digest:
                        health_checks = self.executor.deploy_and_verify(
                            lane=cmd.runtime_lane,
                            expected_digest=cmd.image_digest,
                            on_phase_update=on_phase_update,
                            service=resolve_prod_target_service(cmd),
                        )
                    else:
                        try:
                            health_checks = self.executor.verify(
                                on_phase_update=on_phase_update, lane=cmd.runtime_lane
                            )
                        except (
                            VerificationFailedError,
                            subprocess.TimeoutExpired,
                        ) as exc:
                            if rollback_point is not None:
                                outcome = restore_rollback_point(
                                    self.executor, rollback_point, on_phase_update
                                )
                                raise DeployRolledBackError(
                                    exc, outcome, rollback_point
                                ) from exc
                            raise

                # OMN-20867: the lane's mirror forwarders, on the image the
                # runtime phase just verified, under this lane's lock. The
                # agent is the one process that may join this lane's network.
                # Never part of the verdict: the receipt rides the terminal
                # event and a failure is logged at ERROR.
                lane_mirror = self.executor.run_lane_mirror(
                    lane=cmd.runtime_lane, materialize_root=STATE_DIR / "lane-mirror"
                )

                # OMN-18496: runtime restarted, verified and keeps serving. Fail
                # loudly on the job and terminal event before lab apply/promotion;
                # the unchanged type still triggers the OMN-18545 repair build.
                if self.executor.cloud_migration_failure:
                    raise DevLaneMigrationPreflightError(
                        self.executor.cloud_migration_failure
                    )

                # Complete -- AND SAY WHAT IS STILL RUNNING (OMN-18636 AC5).
                #
                # The verdict below is final and is deliberately not affected by
                # anything that follows it. What follows it is nevertheless this
                # job's work: the lab-overlay apply, the onex-api pin delivery,
                # the terminal publish. On 2026-09-17 that tail ran for 3m38s
                # after a record that read `success`, and nothing the agent
                # served could tell the two apart.
                #
                # The stage travels IN this write. A `complete` followed by a
                # separate `set_settling` would reopen the window by exactly the
                # gap between two file writes.
                #
                # OMN-18200 AC5 -- the k3s onex-lab overlay's half of rule 24(a)
                # -- runs AFTER the compose lane is verified and the job is
                # marked complete, and is deliberately NOT part of its verdict.
                # The compose lane converged on its own merits by this point; a
                # lab-overlay failure must not report a lane that IS running the
                # merged sha as broken. The lab verdict travels in its own
                # sha-keyed record and receipt. Only the dev lane: the fence
                # below refuses every other lane.
                lab_sha = self._resolve_lab_overlay_sha(
                    cmd,
                    action="onex-api build",
                    sha=self._current_git_sha,
                    phase=EnumInstancePhase.ONEX_API_PIN,
                )
                self.job_store.complete(
                    cid,
                    status="success",
                    settling_stage=(
                        EnumJobSettlingStage.LAB_OVERLAY
                        if lab_sha is not None
                        else EnumJobSettlingStage.PUBLISH
                    ),
                    verify_recreate=self.executor.verify_recreate,
                    oneshot_reruns=self.executor.oneshot_reruns,
                )

                if lab_sha is not None:
                    # OMN-19501. THE LANE IS RELEASED HERE, NOT AFTER THE SETTLE.
                    #
                    # Until now the overlay apply and the onex-api pin delivery
                    # ran on this thread inside this lock: a median 6.0 min of
                    # every slot on 2026-09-24, for work that mutates the k3s
                    # lab surface and not this compose project. They now run on
                    # the settle worker once this block exits. Two things must
                    # happen first, while the lock is still held:
                    #
                    # * CAPTURE. The apply reads three things off this lane --
                    #   the runtime image, the deploy-source clone for the infra
                    #   migrate build, and the compose lane's omnimarket version.
                    #   After the release the next job may be rebuilding,
                    #   resetting and recreating all three, so they are taken
                    #   now, by unique tag and by value.
                    # * FREEZE. The terminal event's facts live on the executor
                    #   and on this agent, and the next job resets both.
                    #
                    # The pin recreate DOES mutate this compose project, so the
                    # settle re-acquires this same lock for it.
                    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
                    capture = self._capture_lab_overlay_inputs(sha=lab_sha, stamp=stamp)
                    facts = self._terminal_facts(
                        health_checks, services_restarted, lane_mirror
                    )
                    settle = functools.partial(
                        self._settle_success,
                        cmd,
                        sha=lab_sha,
                        stamp=stamp,
                        capture=capture,
                        facts=facts,
                    )
                    logger.info(
                        "Job %s completed successfully; lane released, settling "
                        "(lab overlay) on the settle worker",
                        cid,
                    )
                else:
                    logger.info("Job %s completed successfully", cid)

        except HostSlotHeldError as e:
            # OMN-19544 AC1. A prover took the host between this command's
            # accept (which read the slot free) and the job's start. Nothing on
            # the host was touched: the lease is taken before the first phase.
            logger.error(  # noqa: TRY400
                "Job %s did not start: %s friction_type=host_slot_held",
                cid,
                e,
            )
            self.job_store.complete(cid, status="failed", errors=[str(e)])
        except LaneLockContendedError as e:
            # Named separately from a build failure because the two lead to
            # different actions: this one is retried later by whoever holds the
            # lane, and NOTHING on this lane was touched -- the contended
            # acquire happens before the first phase runs.
            # OMN-18124 AC4: the job record and the terminal event name it by
            # type (``not_started``), so a reader tells it from a build failure
            # without parsing the holder prose in ``errors``.
            logger.error(  # noqa: TRY400
                "Job %s did not start: %s friction_type=lane_lock_contended",
                cid,
                e,
            )
            self.job_store.complete(
                cid,
                status="failed",
                errors=[str(e)],
                not_started=EnumJobNotStarted.LANE_LOCK_CONTENDED,
            )
        except Exception as e:
            logger.exception("Job %s failed: %s", cid, e)
            # OMN-18636 AC5: the failing path has a tail of its own -- the
            # terminal publish always, and the repair build below on the one
            # failure a fresh image can fix -- so its terminal write names a
            # settling stage for the same reason the success path does.
            self.job_store.complete(
                cid,
                status="failed",
                errors=[str(e)],
                settling_stage=EnumJobSettlingStage.PUBLISH,
                verify_recreate=self.executor.verify_recreate,
                oneshot_reruns=self.executor.oneshot_reruns,
            )
            # OMN-18545 -- THE REPAIR BUILD, AND WHY THE FAILING PATH NEEDED ONE
            # AT ALL.
            #
            # Until now the ONLY call to the lab overlay was the one above, the
            # last statement of the `try`. That closed a loop the agent could
            # not open. The compose dev lane runs whatever
            # ONEX_CLOUD_MIGRATE_IMAGE names; the dev-lane migration preflight
            # (executor._ensure_runtime_migrations_ready, reached from
            # _compose_up for the RUNTIME phase, i.e. from inside rebuild_scope)
            # requires the cloud-migration one-shots to exit 0 USING THAT IMAGE;
            # and lab_overlay is the only thing in this repository that builds a
            # replacement CLOUD-migrate image from the archived omninode_infra
            # overlay tree. (build-and-push-migrate-image.yml builds the same
            # Dockerfile against THIS repo's tree and pushes the INFRA migrate
            # image to ECR -- a different image, which does not satisfy this
            # pin.) So while the
            # pinned image was broken the preflight raised, control jumped HERE,
            # and the build never ran -- the agent could not produce the image
            # that would let the preflight pass. Measured three times on
            # 2026-09-16; job 6d8316f0 reached terminal `failed` at 20:44:18Z
            # with `verification: skipped`, and the newest
            # onex-lab/omninode-cloud-migrate tag on the host stayed the 17:33Z
            # pre-merge one throughout, which is the mechanical proof the
            # applier never ran.
            #
            # This is a REPAIR BUILD, not the apply above. It builds one image
            # and touches nothing else -- no runtime promotion, no lane apply.
            # Running the full apply here would promote
            # omnibase-infra-omninode-runtime:latest on a premise a failed job
            # can falsify, rolling the persistent k3s lane to a tag NAMING the
            # merged sha while it ran the previous commit's binary, and report
            # PASS. build_repair_migrate_image's docstring carries the full
            # reasoning and the cost argument.
            #
            # The honest limit, stated rather than implied: this makes a
            # replacement image EXIST on the host. It does not DELIVER it --
            # ONEX_CLOUD_MIGRATE_IMAGE is operator-held and nothing in this
            # repository writes it. That half is deliberately out of scope.
            #
            # TARGETED, not unconditional. Only a dev-lane migration preflight
            # failure triggers it, because that is the one deploy failure a fresh
            # cloud-migrate image can actually fix. A gateway refusal, an
            # out-of-memory build or an unset compose variable would otherwise
            # each spend up to sixteen minutes rebuilding an unrelated image
            # under this agent's single-flight lock -- which rejects every
            # concurrent rebuild command outright -- on the path that is by
            # construction the busy one while the lane is broken.
            #
            # The isolation from the job's verdict is structural: the verdict is
            # already written on the line above, and this method swallows. Both
            # properties are pinned by tests, not by this comment --
            # tests/unit/test_lab_overlay_build_order_omn18545.py.
            if isinstance(e, DevLaneMigrationPreflightError):
                self.job_store.set_settling(cid, EnumJobSettlingStage.REPAIR_BUILD)
                self._build_lab_repair_image(cmd)

        if settle is not None:
            # OMN-19501. The lane lock is already released; handing off releases
            # the job thread, so the next command's compose job can start while
            # this one's overlay applies. The terminal event is published by the
            # settle, after the pin, exactly as OMN-18572 shaped it.
            with self._settle_guard:
                self._settle_future = self._settle_pool.submit(settle)
            self._state = "idle"
            return

        self._publish_terminal(
            cid,
            facts=self._terminal_facts(health_checks, services_restarted, lane_mirror),
            onex_api_delivery=None,
        )
        self._state = "idle"

    def _terminal_facts(
        self,
        health_checks: list[Any],
        services_restarted: list[str],
        lane_mirror: ModelLaneMirrorReceipt | None = None,
    ) -> _TerminalFacts:
        """Freeze what the terminal event reports, before the next job resets it."""
        return _TerminalFacts(
            git_sha=self._current_git_sha,
            # OMN-18640 AC8: the local is the target of the assignment that
            # raises when verification refuses, so it is empty on precisely the
            # job whose probe readings matter. The executor records them before
            # it raises.
            health_checks=list(health_checks or self.executor.health_checks),
            services_restarted=list(services_restarted),
            container_residue=list(self.executor.container_residue),
            # OMN-18692: what the deps-phase ceiling did -- the deferral it took
            # before touching the lane, or the wait it held rather than
            # cancelling a live recreate.
            recreate_supervision=list(self.executor.recreate_supervision),
            deps_convergence=list(self.executor.deps_convergence),
            compose_invocations=list(self.executor.compose_invocations),
            # OMN-18640 AC7: the runtime containers verification found dead and
            # recreated, and whether that repaired them.
            verify_recreate=list(self.executor.verify_recreate),
            oneshot_reruns=list(self.executor.oneshot_reruns),
            # OMN-17135: which sibling commits this build actually vendored. The
            # command's git_ref pins omnibase_infra alone.
            sibling_refs=dict(self.executor.sibling_source_refs),
            # OMN-20867: what the lane-mirror step did, or None when not reached.
            lane_mirror=lane_mirror,
        )

    def _settle_success(
        self,
        cmd: ModelRebuildRequested,
        *,
        sha: str,
        stamp: str,
        capture: ModelLabOverlayCapture,
        facts: _TerminalFacts,
    ) -> None:
        """The passing dev job's tail, on the settle worker (OMN-19501).

        Overlay apply under its own surface lock, then the onex-api pin under a
        RE-ACQUIRED dev lane lock, then the terminal publish. Every argument is
        this job's own: nothing here reads a field the next job resets.

        Swallows, because the publish at the bottom is the one step that must
        always run: a job whose verdict is durable but never published has no
        ``result_publish_pending`` either, so nothing would ever replay it.
        """
        cid = cmd.correlation_id
        delivery: ModelOnexApiDelivery | None = None
        try:
            manifest_sha = self._build_onex_api_image(
                cmd, sha=sha, stamp=stamp, capture=capture
            )
            self.job_store.set_settling(cid, EnumJobSettlingStage.ONEX_API_PIN)
            delivery = self._deliver_onex_api_pin(
                cmd, sha=sha, manifest_sha=manifest_sha
            )
        except Exception:
            logger.exception(
                "settle for %s raised past its own handlers; publishing the "
                "terminal event regardless",
                cid,
            )
        self._publish_terminal(cid, facts=facts, onex_api_delivery=delivery)

    def _publish_terminal(
        self,
        cid: UUID,
        *,
        facts: _TerminalFacts,
        onex_api_delivery: ModelOnexApiDelivery | None,
    ) -> None:
        """Publish the job's terminal event, and stop reporting it as settling."""

        # Publish result (don't use on_phase_update — job is already completed,
        # and update_phase would revert status to in_progress)
        self.job_store.set_settling(cid, EnumJobSettlingStage.PUBLISH)
        job = self.job_store.load(cid)
        if job:
            job.phase_results[Phase.PUBLISH] = PhaseStatus.IN_PROGRESS
            job.current_phase = Phase.PUBLISH
            self.job_store._save(job)
            payload = build_completion_payload(
                job,
                facts.git_sha,
                facts.health_checks,
                services_restarted=facts.services_restarted,
                container_residue=facts.container_residue,
                recreate_supervision=facts.recreate_supervision,
                deps_convergence=facts.deps_convergence,
                compose_invocations=facts.compose_invocations,
                verify_recreate=facts.verify_recreate,
                oneshot_reruns=facts.oneshot_reruns,
                sibling_refs=facts.sibling_refs,
                # OMN-18572: what the onex-api pin delivery did on this job's
                # tail. It never affects `status` -- the compose verdict is
                # already settled above -- but until it rode this event a
                # reader had no way to tell a lane running the merged image
                # from one running a two-day-old pin.
                onex_api_delivery=onex_api_delivery,
                lane_mirror=facts.lane_mirror,
            )
            if publish_result(payload, self._kafka_config):
                job.phase_results[Phase.PUBLISH] = PhaseStatus.SUCCESS
                self.job_store._save(job)
                self._publish_cb.record_success(str(cid))
            else:
                job.phase_results[Phase.PUBLISH] = PhaseStatus.FAILED
                job.result_publish_pending = True
                self.job_store._save(job)
                logger.warning("Publish failed for %s, marked pending", cid)
            self._job_reading("publish", job, sys.modules[__name__])

        # OMN-18636 AC5. Nothing further runs for this job, so it stops
        # reporting itself as settling. A flag that is only ever set makes every
        # finished job look like a working one, which distinguishes nothing.
        # This is cleared whether the publish succeeded or not: a publish still
        # owed to the bus is durable in `result_publish_pending` and is replayed
        # by the retry loop, which is a different fact from "this job's own work
        # is still executing".
        self.job_store.clear_settling(cid)

    def _capture_lab_overlay_inputs(
        self, *, sha: str, stamp: str
    ) -> ModelLabOverlayCapture:
        """The overlay's compose-lane inputs, taken under the lane lock (OMN-19501).

        The applier's capture never raises by contract. If it does anyway, the
        failure is carried as a capture that pins nothing, so the record fails
        ``images_pinned`` by name rather than the apply reading the lane late.
        """
        try:
            return self._lab_overlay_applier().capture_compose_inputs(
                sha=sha, stamp=stamp
            )
        except Exception as exc:
            logger.exception("capturing the lab overlay's inputs for %s raised", sha)
            reason = f"capture raised {type(exc).__name__}: {exc}"
            return ModelLabOverlayCapture(
                sha=sha,
                stamp=stamp,
                runtime_image="",
                infra_migrate_image="",
                pin_error=reason,
                compose_omnimarket_version=None,
                compose_version_error=reason,
            )

    def _build_onex_api_image(
        self,
        cmd: ModelRebuildRequested,
        *,
        sha: str,
        stamp: str,
        capture: ModelLabOverlayCapture,
    ) -> str | None:
        # Build the onex-api image the pin delivery advances to (OMN-23521).
        #
        # Runs on the settle worker after the dev lane lock is released: the
        # overlay source is archived, then ``node_onex_api_image_build_effect`` runs one
        # host ``docker build`` against the runtime image ``capture`` took under
        # the lock. No cluster apply runs any more: that step is retired.
        #
        # Returns the overlay source commit the image is keyed by, or ``None``
        # when the source could not be archived, which the delivery records as a
        # named non-attempt. A refused or failed build still returns its commit,
        # so the delivery refuses for THAT lineage instead of saying nothing.
        # Swallows, because the terminal publish after the settle must always run.
        #
        try:
            applier = self._lab_overlay_applier()
            tree = applier.state_dir / "lab-overlay" / "work" / "overlay-source"
            revision = applier.archive_overlay(tree)
            request = load_dev_boot_guard(
                "models.model_onex_api_image_build_request"
            ).ModelOnexApiImageBuildRequest(
                sha=sha,
                stamp=stamp,
                capture_sha=capture.sha,
                runtime_image=capture.runtime_image,
                capture_error=capture.pin_error,
                source_tree=tree,
                source_revision=revision,
                image_repository=API_IMAGE_NAME,
                dockerfile=API_DOCKERFILE,
                context=API_CONTEXT,
                runtime_image_build_arg=API_RUNTIME_IMAGE_BUILD_ARG,
                revision_label=API_REVISION_LABEL,
                source_label=API_SOURCE_LABEL,
                source_repo=LAB_OVERLAY_SOURCE_DIR.name,
                timeout_seconds=API_BUILD_TIMEOUT_SECONDS,
            )
            result = load_dev_boot_guard(
                "handler_onex_api_image_build"
            ).build_onex_api_image(applier._run, request)
        except Exception:
            logger.exception(
                "onex-api image build for %s raised; the pin delivery will "
                "record a named non-attempt",
                sha,
            )
            return None
        log = logger.info if result.built else logger.error
        log("onex-api image build for %s: %s", sha, result.reason)
        built_from: str | None = result.source_revision
        return built_from

    def _deliver_onex_api_pin(
        self, cmd: ModelRebuildRequested, *, sha: str, manifest_sha: str | None
    ) -> ModelOnexApiDelivery | None:
        # Advance ``ONEX_API_IMAGE`` to the image the settle just built (OMN-18572).
        #
        # The build makes a correct onex-api image EXIST on this host; this is the
        # step that makes the lane RUN it. ``manifest_sha`` is the overlay SOURCE
        # commit the image was built from (its tags are ``<sha8>-<stamp>``), not
        # the merged omnibase_infra sha the fence answered: passing the fence's
        # sha searched for a lineage no image ever carried, and thirty deliveries
        # refused on that between 2026-09-17 and 2026-09-19.
        #
        # A MISSING LINEAGE IS A NAMED NON-DELIVERY, NEVER A FALLBACK. The repoint
        # script will happily take the newest resident image of any lineage when
        # ``--sha`` is omitted, and reaching for that here would deliver some
        # other merge's image and record it as this one's. ``NOT_ATTEMPTED`` says
        # what happened instead.
        #
        # STILL DOES NOT RAISE, AND NO LONGER STAYS QUIET. The delivery runs after
        # the compose lane's verdict is written; converting its failure into a
        # failed deploy would report a lane that converged as broken, and an
        # escape here would skip the terminal publish that sits after this
        # method's caller. Both of those remain true. What changes is that every
        # outcome is now a typed record on the job and on the terminal event, and
        # a failing one is logged at ``ERROR``: the refusal above was emitted at
        # ``INFO`` thirty times and read exactly like a successful no-op.
        #
        # OMN-19501: runs on the settle worker, and RE-ACQUIRES the dev lane lock
        # for the recreate, because the recreate is a mutation of the compose
        # project and the next compose job may hold it. ``sha`` is the fence's
        # answer from the job thread; it is not re-derived here, because the
        # agent's per-job sha now belongs to whichever job runs next.
        if not lane_runs_phase(cmd.runtime_lane, EnumInstancePhase.ONEX_API_PIN):
            # OMN-19522: no onex-api runs on this instance (its overlay
            # disables the service), so there is no pin to deliver.
            logger.info(
                "onex-api delivery skipped: instance %s runs no onex-api",
                active_dev_instance(),
            )
            return None
        # OMN-19501: the fence already ran on the job thread; ``sha`` is its
        # answer, carried here by the settle.
        fence_sha = sha

        if manifest_sha is None:
            return self._record_onex_api_delivery(
                cmd,
                ModelOnexApiDelivery(
                    result=EnumOnexApiDeliveryResult.NOT_ATTEMPTED,
                    raw_result=EnumOnexApiDeliveryResult.NOT_ATTEMPTED.value,
                    reason=(
                        "the onex-api image build for omnibase_infra "
                        f"{fence_sha} resolved no overlay source "
                        "commit, so no image was built from any lineage this "
                        "job can name. Delivering the newest resident image "
                        "regardless of lineage would pin another merge's "
                        "build; nothing was attempted."
                    ),
                    requested_sha=None,
                ),
            )

        try:
            with lane_lock(
                lane_config_for(cmd.runtime_lane).compose_project,
                lane=cmd.runtime_lane.value,
                ref=fence_sha,
                timeout=PIN_LANE_LOCK_TIMEOUT_SECONDS,
            ):
                record = self.executor.deliver_onex_api_pin(
                    sha=manifest_sha,
                    omninode_clone=LAB_OVERLAY_SOURCE_DIR,
                    lane=cmd.runtime_lane,
                )
        except LaneLockContendedError as exc:
            logger.error(  # noqa: TRY400
                "onex-api delivery for omninode_infra %s not attempted: %s "
                "friction_type=lane_lock_contended",
                manifest_sha,
                exc,
            )
            return self._record_onex_api_delivery(
                cmd,
                ModelOnexApiDelivery(
                    result=EnumOnexApiDeliveryResult.NOT_ATTEMPTED,
                    raw_result=EnumOnexApiDeliveryResult.NOT_ATTEMPTED.value,
                    reason=(
                        "the dev lane lock was not free within "
                        f"{PIN_LANE_LOCK_TIMEOUT_SECONDS:g}s, so the onex-api "
                        f"recreate was not attempted: {exc}"
                    ),
                    requested_sha=manifest_sha,
                ),
            )
        except Exception as exc:
            logger.exception(
                "onex-api delivery raised instead of returning a verdict for "
                "omninode_infra %s; the lane may still be running the previous "
                "pin",
                manifest_sha,
            )
            return self._record_onex_api_delivery(
                cmd,
                ModelOnexApiDelivery(
                    result=EnumOnexApiDeliveryResult.RAISED,
                    raw_result=EnumOnexApiDeliveryResult.RAISED.value,
                    reason=f"{type(exc).__name__}: {exc}",
                    requested_sha=manifest_sha,
                ),
            )

        return self._record_onex_api_delivery(
            cmd,
            ModelOnexApiDelivery.from_record(record, requested_sha=manifest_sha),
        )

    def _record_onex_api_delivery(
        self, cmd: ModelRebuildRequested, delivery: ModelOnexApiDelivery
    ) -> ModelOnexApiDelivery:
        """Log the verdict at a level that matches it, and make it durable.

        Returned to the settle, which puts it on the terminal event, and written
        to the job record, which is what an operator reads on the host
        afterwards. Never held on the agent (OMN-19501): the settle runs while
        the next job may be running, and an agent-wide field would attach one
        job's delivery to another job's event.

        The log level is the point. A delivery that did not deliver is an
        ``ERROR`` even though it does not fail the job, because the whole defect
        this closes was legible only as thirty identical ``INFO`` lines.
        """
        log = logger.error if delivery.is_failure else logger.info
        log(
            "onex-api delivery for omninode_infra %s: result=%s "
            "tag_advanced=%s recreated=%s pin=%s -> %s reason=%s",
            delivery.requested_sha,
            delivery.raw_result,
            delivery.tag_advanced,
            delivery.recreated,
            delivery.pin_before,
            delivery.pin_after,
            delivery.reason,
        )
        self.job_store.record_onex_api_delivery(cmd.correlation_id, delivery)
        return delivery

    def _build_lab_repair_image(self, cmd: ModelRebuildRequested) -> None:
        """Build the cloud-migrate repair image after a FAILED deploy (OMN-18545).

        The narrow half of the overlay path: one image build, no runtime
        promotion, no lane apply. See ``LabOverlayApplier.build_repair_migrate_image``
        for why the failing path must not take the full apply, and the call site
        for the loop this opens.

        Swallows for the same two reasons ``_build_onex_api_image`` does, and the
        second one binds harder here: this runs inside the deploy job's
        ``except`` block, so an escape would skip the terminal publish of a job
        that has ALREADY been recorded as failed.
        """
        sha = self._resolve_lab_overlay_sha(
            cmd, action="repair build", sha=self._current_git_sha
        )
        if sha is None:
            return
        try:
            applier = self._lab_overlay_applier()
            path = applier.build_repair_migrate_image(
                sha=sha,
                stamp=datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
                correlation_id=str(cmd.correlation_id),
            )
            logger.info("lab overlay repair build recorded at %s", path)
        except Exception:
            logger.exception(
                "lab overlay repair build raised instead of recording for %s; no "
                "replacement cloud-migrate image was produced for this sha",
                sha,
            )

    def _resolve_lab_overlay_sha(
        self,
        cmd: ModelRebuildRequested,
        *,
        action: str,
        sha: str,
        phase: EnumInstancePhase = EnumInstancePhase.LAB_OVERLAY,
    ) -> str | None:
        """The fence both lab-overlay paths pass through, or ``None`` to skip.

        Dev lane only. A merge to ``main`` targets stability-test, which is a
        governed lane this agent's fence already refuses, and the lab overlay is
        not a stability surface.

        The sha is per-job -- cleared at the top of ``_run_deploy`` -- and that
        clearing is load-bearing now that the failing path reaches here at all: a
        job that died before ``git_pull`` would otherwise build images for the
        PREVIOUS job's commit and stamp a record naming it. It is passed in
        rather than read here (OMN-19501): only the job thread may read the
        agent's per-job sha, and the settle carries the answer it was given.
        """
        if cmd.runtime_lane != EnumRuntimeLane.DEV:
            return None
        if not lane_runs_phase(cmd.runtime_lane, phase):
            # OMN-19522, OMN-23521: the settle asks for the onex-api pin phase,
            # the repair build for the lab-overlay phase.
            logger.info(
                "lab overlay %s skipped: instance %s disables the %s phase",
                action,
                active_dev_instance(),
                phase.value,
            )
            return None
        if not LAB_OVERLAY_ENABLED:
            logger.info(
                "lab overlay %s DISABLED by DEPLOY_AGENT_LAB_OVERLAY=off; "
                "no onex-lab-k3s record will exist for %s",
                action,
                sha,
            )
            return None
        if not sha or len(sha) != 40:
            logger.warning(
                "lab overlay %s skipped: the resolved deploy sha is %r, and a "
                "record must be keyed by an exact 40-character sha",
                action,
                sha,
            )
            return None
        return sha

    def _lab_overlay_applier(self) -> LabOverlayApplier:
        return LabOverlayApplier(
            state_dir=STATE_DIR,
            repo_dir=Path(REPO_DIR),
            overlay_source_dir=LAB_OVERLAY_SOURCE_DIR,
            env=os.environ,
        )

    def _publish_rejected(
        self, cmd: ModelRebuildRequested, *, reason: EnumRejectionReason
    ) -> None:
        self._publish_rejection_event(
            ModelRebuildRejected(
                correlation_id=cmd.correlation_id,
                reason=reason,
                scope=cmd.scope,
            )
        )

    @staticmethod
    def publish_rejection_notice(
        notice: ModelRejectionNotice,
        *,
        publish: Callable[[ModelRebuildRejected], bool],
    ) -> bool:
        """Route one consumer-resolved refusal to the single publish helper (OMN-17079).

        THE DEFECT THIS CLOSES. ``EnumRejectionReason`` has eight members and exactly
        two of them ever reached the topic: ``IN_PROGRESS`` from this module and
        ``SUPERSEDED`` from OMN-18143 AC7. The other six are decided inside
        ``consumer._process_message``, which committed the offset, logged a line and
        returned a bare reason string that the agent loop only logged again. LD-11,
        filed 2026-08-30, still true twenty days later.

        It matters now because the topic is about to have a reader. A widget wired to a
        topic carrying two of eight refusal reasons looks quiet while six kinds of
        refusal happen, and a quiet errors widget is read as "nothing was refused" --
        the exact invisibility the observability work exists to remove.

        WHY THIS IS A STATICMETHOD TAKING ITS PUBLISHER. The decision it makes -- publish
        or withhold -- is the part worth testing, and it is pure. Threading the publisher
        in keeps that decision exercisable without a broker, a job store or an agent
        instance, and keeps the one publish helper the only thing that talks to Kafka.

        WHY AN UNATTRIBUTABLE NOTICE PUBLISHES NOTHING. Three of the six reasons are
        decided before ``ModelRebuildRequested`` validation, so the correlation id and
        scope may be unresolvable. A rejection published with a fabricated id is worse
        than no rejection: it is a durable record pointing at a command that never
        existed, and a reader cannot tell it from a real one. The quarantine record
        already written on those paths stays the durable evidence.

        Returns whether an event was published. ``SUPERSEDED`` is REFUSED here rather
        than silently mishandled: it carries two further required fields and keeps its
        own builder, and routing it through this path would drop them.
        """
        if notice.reason is EnumRejectionReason.SUPERSEDED:
            msg = (
                "a superseded rejection names the commit and job that replaced it and "
                "must be built by _publish_superseded; routing it through the notice "
                "path would drop superseded_by_sha and superseded_by_correlation_id"
            )
            raise ValueError(msg)

        if notice.correlation_id is None or notice.scope is None:
            logger.warning(
                "Rejection %s is unattributable and will NOT be published "
                "(correlation_id=%s scope=%s); the quarantine record is the durable "
                "evidence for this refusal",
                notice.reason.value,
                notice.correlation_id,
                notice.scope,
            )
            return False

        return publish(
            ModelRebuildRejected(
                correlation_id=notice.correlation_id,
                reason=notice.reason,
                scope=notice.scope,
            )
        )

    def _publish_rejection_notice(self, notice: ModelRejectionNotice) -> None:
        """Instance seam the consumer's ``on_rejected`` hook is wired to.

        A supersession by the running build (OMN-19270) also has a job record
        owing this event, so a publish that landed clears that debt here, and
        the retry loop pays it otherwise.
        """
        published = self.publish_rejection_notice(
            notice, publish=self._publish_rejection_event
        )
        if (
            published
            and notice.reason is EnumRejectionReason.SUPERSEDED_BY_RUNNING_BUILD
            and notice.correlation_id is not None
        ):
            self.job_store.mark_published(notice.correlation_id)

    def _publish_superseded(self, supersession: ModelSupersession) -> None:
        """AC6's terminal event: this command will not run, and here is what did.

        On the SAME topic as every other "will not run" outcome, with its own
        reason token and the two fields that make it actionable. A new topic
        was weighed and refused: it would need a consumer nobody has, while
        the rejection topic already carries the class of outcome this belongs
        to -- and ``ModelRebuildRejected`` is what keeps the three cases AC6
        names apart, since a timeout and a rollback cannot carry
        ``reason=superseded`` and a supersession cannot omit the sha.
        """
        cmd = supersession.superseded.command
        published = self._publish_rejection_event(
            ModelRebuildRejected(
                correlation_id=cmd.correlation_id,
                reason=EnumRejectionReason.SUPERSEDED,
                scope=cmd.scope,
                superseded_by_sha=supersession.superseded_by_sha,
                superseded_by_correlation_id=supersession.superseded_by_correlation_id,
            )
        )
        if published:
            self.job_store.mark_published(cmd.correlation_id)

    def _publish_superseded_for_job(self, job: JobState) -> bool:
        """Re-publish a superseded record's terminal event from the record alone.

        The retry loop must be able to pay this debt without the in-memory
        ``ModelSupersession`` the scan built, because the process that built
        it may be gone -- the job store outlives it, which is the reason the
        record carries both fields rather than only the log line naming them.
        """
        if job.superseded_by_running_build:
            # OMN-19270. The running build replaced it, and a running build is
            # not a command: the event names no replacement.
            return self._publish_rejection_event(
                ModelRebuildRejected(
                    correlation_id=job.correlation_id,
                    reason=EnumRejectionReason.SUPERSEDED_BY_RUNNING_BUILD,
                    scope=Scope(job.command["scope"]),
                )
            )
        if job.superseded_by_sha is None or job.superseded_by_correlation_id is None:
            # Refused by JobState's own validator, so this is unreachable
            # through any write path; it is here because an unreachable branch
            # that silently publishes a malformed event is worse than one that
            # says the record is unusable.
            logger.error(
                "Superseded job %s names no replacement, so no terminal event "
                "can be built for it",
                job.correlation_id,
            )
            return False
        return self._publish_rejection_event(
            ModelRebuildRejected(
                correlation_id=job.correlation_id,
                reason=EnumRejectionReason.SUPERSEDED,
                scope=Scope(job.command["scope"]),
                superseded_by_sha=job.superseded_by_sha,
                superseded_by_correlation_id=job.superseded_by_correlation_id,
            )
        )

    def _publish_rejection_event(self, event: ModelRebuildRejected) -> bool:
        """Publish one rejection. Returns whether the broker took it.

        The return value is new and the swallow is not: every existing caller
        ignores it and behaves exactly as before, while the supersession path
        needs to know, because a superseded record's publish debt is only
        cleared when the event actually landed.
        """
        from kafka import KafkaProducer

        payload = json.dumps(event.to_wire()).encode()
        try:
            producer = KafkaProducer(
                **self._kafka_config.producer_kwargs(),
                value_serializer=lambda v: v,
                # OMN-18143. Bound the metadata wait. `send()` blocks up to
                # kafka-python's `max_block_ms` (default 60_000) resolving the
                # topic, so a publish to a topic the broker does not have
                # occupies this process's SINGLE job thread for a full minute
                # before raising -- and the retry loop then does it again every
                # 30 s until the circuit breaker trips at ten consecutive
                # failures. That is ten minutes of job-thread time per record,
                # spent on a send that cannot land.
                #
                # Measured on the .201 dev lane 2026-09-19: of 1714 topics,
                # `onex.evt.deploy.rebuild-requested.v1` and
                # `...rebuild-completed.v1` are present and
                # `...rebuild-rejected.v1` is ABSENT, so every rejection this
                # agent publishes takes exactly that path. Two attempts for
                # correlation 63858212 each took 60 s, at 11:50:49Z and
                # 11:51:49Z, while a completion publish to the present topic
                # succeeded at 11:49:34Z on the same config.
                #
                # This bounds the COST, and deliberately does not pretend to
                # fix the cause: the topic's absence, and the fact that nothing
                # in any repository consumes it, are recorded on OMN-18143 and
                # are not the agent's to resolve. Ten seconds is far above the
                # sub-second publish this lane achieves when the topic exists,
                # so a healthy publish is unaffected.
                max_block_ms=REJECTION_PUBLISH_MAX_BLOCK_MS,
            )
            producer.send(apply_topic_namespace(TOPIC_REBUILD_REJECTED), payload)
            producer.flush(timeout=5)
            producer.close()
        except Exception:  # noqa: BLE001
            logger.warning(
                "Failed to publish rebuild-rejected (reason=%s) for %s",
                event.reason.value,
                event.correlation_id,
            )
            return False
        return True

    def _retry_pending_publishes(self) -> None:
        """Replay any result still owed to the bus. BLOCKING — see ``_offload``."""
        # Failure reports use their own durable outbox and survive a runtime
        # bus outage. Retry only on a dev-capable instance, off this thread.
        if EnumRuntimeLane.DEV in self._allowed_lanes:
            self._report_pass.start(
                deliver_reports,
                STATE_DIR
                / "dev-boot-guard"
                / lane_config_for(EnumRuntimeLane.DEV).compose_project,
            )
        pending = self.job_store.get_pending_publish()
        for job in pending:
            cid_str = str(job.correlation_id)
            if self._publish_cb.is_tripped(cid_str):
                logger.critical(
                    "Publish circuit breaker tripped for job %s — "
                    "dropping from pending queue after repeated failures. "
                    "Manual investigation required. "
                    "friction_type=publish_circuit_breaker_tripped",
                    cid_str,
                )
                self.job_store.mark_published(job.correlation_id)
                self._publish_cb.clear(cid_str)
                continue

            # OMN-18143. A superseded job owes a REJECTION event, not a
            # completion one. Routing it through the completion builder below
            # would publish a ModelRebuildCompleted whose phases are all
            # SKIPPED onto the completed topic -- an event asserting that a
            # rebuild finished for a command that never started, on the topic
            # the redeploy effect waits on.
            if job.status == "superseded":
                if self._publish_superseded_for_job(job):
                    self.job_store.mark_published(job.correlation_id)
                    self._publish_cb.record_success(cid_str)
                    logger.info("Retried superseded publish for %s: success", cid_str)
                else:
                    self._publish_cb.record_failure(cid_str)
                    logger.warning(
                        "Retried superseded publish for %s: still failing", cid_str
                    )
                continue

            payload = build_completion_payload(job, job.git_sha)
            if publish_result(payload, self._kafka_config):
                self.job_store.mark_published(job.correlation_id)
                self._publish_cb.record_success(cid_str)
                logger.info("Retried publish for %s: success", cid_str)
            else:
                self._publish_cb.record_failure(cid_str)
                logger.warning("Retried publish for %s: still failing", cid_str)

    async def _publish_retry_loop(self) -> None:
        while True:
            await asyncio.sleep(PUBLISH_RETRY_INTERVAL)
            # OMN-18636: onto the job thread, not the loop. A kafka publish
            # blocks for its own timeouts, and this task fires every 30 s for
            # the life of the process, so leaving it here would deny the health
            # surface on a cadence even with no job running at all. The single
            # worker means a retry that lands mid-deploy simply waits for the
            # deploy, which is what it did when the loop was blocked.
            await self._offload(self._retry_pending_publishes)
