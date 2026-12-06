# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A declared branch pin: the branch whose code the dev deploy agent loads (OMN-23039).

THE FAILURE
-----------
``self_update`` rebuilds the agent's code clone onto ``origin/<DEPLOY_AGENT_TRACKING_REF>``
at every idle heartbeat. A fix to the agent's own code (the boot guard, the executor)
could therefore not be shown working on the dev lane before its merge: put the clone
on the fix branch and the next heartbeat put it back on ``dev``. omnibase_infra#5772
was refused hand-off for that reason: no row could record the branch installed on the
h201 agent.

WHAT THIS IS
------------
A pin is a record in the agent's state directory (``ModelDevLaneCodeRefPin``) naming the
branch whose code the agent loads, with an expiry of at most seven days. ``self_update``
asks :func:`followed_branch` which branch to follow and, while a record is live, follows
the pinned one through the same fetch, rebuild and re-exec it uses for the tracking ref.
A released or expired record returns the agent to the tracking ref at its next heartbeat.

The pin never touches ``DEPLOY_AGENT_TRACKING_REF``: that still names the sibling
repository fallback of a build and the ref fence, and a sibling repository has no
branch of the pinned name. An unreadable or invalid record is ignored and journalled
(``friction_type=code_ref_pin_unreadable``): a record the agent cannot read must not
move the code it loads.

DEV ONLY. The agent reads the pin from its own state directory; the prod unit declares
its own and nothing registers a pin there. NO DEFAULTS (rule 8): the state directory is
always named by the caller.

Command line::

    python -m omnibase_infra.nodes.node_dev_lane_code_ref_pin_effect.runtime_code_ref_pin register \\
        --state-dir D --branch B --head SHA --pr N --ticket OMN-n \\
        --registered-by LANE --expires-in-hours 48
    python -m omnibase_infra.nodes.node_dev_lane_code_ref_pin_effect.runtime_code_ref_pin show --state-dir D
    python -m omnibase_infra.nodes.node_dev_lane_code_ref_pin_effect.runtime_code_ref_pin release --state-dir D
"""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import ValidationError

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.models.model_dev_lane_code_ref_pin import ModelDevLaneCodeRefPin
from omnibase_infra.models.model_dev_lane_code_ref_pin_command import (
    ModelDevLaneCodeRefPinCommand,
)

if TYPE_CHECKING:
    from omnibase_infra.models.model_dev_lane_code_ref_pin_request import (
        ModelDevLaneCodeRefPinRequest,
    )
    from omnibase_infra.models.model_dev_lane_code_ref_pin_result import (
        ModelDevLaneCodeRefPinResult,
    )

logger = logging.getLogger(__name__)

ENV_STATE_DIR = "DEPLOY_AGENT_STATE_DIR"
ENV_AGENT_DIR = "DEPLOY_AGENT_DIR"
PIN_FILE_NAME = "code-ref-pin.json"
#: The job boundary at which a loaded one-shot pin is spent (``EnumSelfUpdateBoundary``).
ONE_SHOT_RELEASE_BOUNDARY = "post_terminal"


def pin_path(state_dir: Path) -> Path:
    """Where the record of ``state_dir`` lives."""
    return state_dir / PIN_FILE_NAME


def write_pin(state_dir: Path, pin: ModelDevLaneCodeRefPin) -> Path:
    """Write the record atomically; it replaces any earlier one."""
    target = pin_path(state_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".code-ref-pin.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(pin.model_dump_json(indent=2) + "\n")
        Path(tmp).replace(target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return target


def release_pin(state_dir: Path) -> Path:
    """Drop the record; the agent follows its tracking ref at the next heartbeat."""
    target = pin_path(state_dir)
    target.unlink(missing_ok=True)
    return target


def read_active_pin(state_dir: Path, now: datetime) -> ModelDevLaneCodeRefPin | None:
    """The live record, or None when absent, expired or unreadable."""
    target = pin_path(state_dir)
    try:
        text = target.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as exc:
        logger.warning(
            "code-ref pin %s unreadable, ignored: %s "
            "friction_type=code_ref_pin_unreadable",
            target,
            exc,
        )
        return None
    try:
        pin = ModelDevLaneCodeRefPin.model_validate_json(text)
    except ValidationError as exc:
        logger.warning(
            "code-ref pin %s invalid, ignored: %s "
            "friction_type=code_ref_pin_unreadable",
            target,
            exc.errors(include_url=False, include_input=False),
        )
        return None
    if pin.expires_at <= now:
        logger.info(
            "code-ref pin for %s expired; following the tracking ref", pin.branch
        )
        return None
    return pin


class HandlerDevLaneCodeRefPin:
    """Register, read and release the code-ref pin of one agent state directory."""

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.EFFECT

    def handle(
        self, request: ModelDevLaneCodeRefPinRequest
    ) -> ModelDevLaneCodeRefPinResult:
        """Run the requested operation; the node's single entry point."""
        # The standalone deploy agent loads this module without the request and
        # result models (it only calls followed_branch); the node path has them.
        from omnibase_infra.models.model_dev_lane_code_ref_pin_result import (
            ModelDevLaneCodeRefPinResult,
        )

        if request.operation == "register":
            if request.pin is None:  # unreachable past the request validator
                raise ValueError("register needs a pin")
            path = self.register(request.state_dir, request.pin)
            return ModelDevLaneCodeRefPinResult(
                operation="register", path=path, pin=request.pin
            )
        if request.operation == "active":
            if request.now is None:  # unreachable past the request validator
                raise ValueError("active needs the instant to judge expiry against")
            return ModelDevLaneCodeRefPinResult(
                operation="active",
                path=pin_path(request.state_dir),
                pin=self.active(request.state_dir, request.now),
            )
        return ModelDevLaneCodeRefPinResult(
            operation="release", path=self.release(request.state_dir)
        )

    def register(self, state_dir: Path, pin: ModelDevLaneCodeRefPin) -> Path:
        return write_pin(state_dir, pin)

    def active(self, state_dir: Path, now: datetime) -> ModelDevLaneCodeRefPin | None:
        return read_active_pin(state_dir, now)

    def release(self, state_dir: Path) -> Path:
        return release_pin(state_dir)


def release_landed_pin(
    state_dir: Path,
    tracking_branch: str,
    git: Callable[[list[str]], tuple[int, str]],
    *,
    clock: Callable[[], datetime] | None = None,
) -> bool:
    """Release the live pin when its pull request has landed on the tracking ref (OMN-26703).

    A pin keeps the agent on a branch so a fix runs before its merge. Once the pull
    request has merged the branch has done its work, yet the record outlived the merge
    until its expiry and kept the agent off ``dev`` head: after #6393 squash-merged the
    agent never ran the merged observer fix of #6406. ``git`` runs one git command in
    the agent's clone and returns ``(exit code, stdout)``.

    The pull request has landed when the pinned head is contained in
    ``origin/<tracking_branch>`` or a commit there has a subject ending ``(#<pr>)``
    (this repository squash-merges, which leaves no ancestry). A fetch or git failure
    keeps the pin: an unreadable answer must not move the code the agent loads.
    Returns whether a pin was released.
    """
    pin = read_active_pin(state_dir, (clock or (lambda: datetime.now(UTC)))())
    if pin is None:
        return False
    remote_ref = f"origin/{tracking_branch}"
    code, _ = git(["fetch", "origin", tracking_branch])
    if code != 0:
        return False
    contained, _ = git(["merge-base", "--is-ancestor", pin.head, remote_ref])
    landed = contained == 0
    if not landed:
        code, subjects = git(
            [
                "log",
                remote_ref,
                "--fixed-strings",
                f"--grep=(#{pin.pr})",
                "--format=%s",
                "-n",
                "50",
            ]
        )
        landed = code == 0 and any(
            subject.rstrip().endswith(f"(#{pin.pr})")
            for subject in subjects.splitlines()
        )
    if not landed:
        return False
    release_pin(state_dir)
    logger.info(
        "code-ref pin for %s released: pr=%s landed on %s",
        pin.branch,
        pin.pr,
        remote_ref,
    )
    return True


def followed_branch(
    tracking_branch: str,
    env: Mapping[str, str],
    boundary: str,
    run: Callable[[list[str], int], subprocess.CompletedProcess[str]] | None = None,
    timeout: int = 0,
    *,
    clock: Callable[[], datetime] | None = None,
) -> str:
    """The branch ``self_update`` follows: the live pin's, else the tracking branch.

    ``env`` is the agent's process environment, injected; the state directory is
    ``DEPLOY_AGENT_STATE_DIR``, which the unit declares. A unit that declares none has
    no pin. A live pin whose pull request has landed on the tracking ref is released
    first (:func:`release_landed_pin`, OMN-26703), reading the clone named by
    ``DEPLOY_AGENT_DIR`` through ``run(command, timeout)``, the caller's bounded
    subprocess runner; without ``run`` no landing is judged.
    """
    state_dir = env.get(ENV_STATE_DIR, "").strip()
    if not state_dir:
        return tracking_branch
    now = (clock or (lambda: datetime.now(UTC)))()
    agent_dir = env.get(ENV_AGENT_DIR, "").strip()
    if agent_dir and run is not None:

        def git(args: list[str]) -> tuple[int, str]:
            done = run(["git", "-C", agent_dir, *args], timeout)
            return done.returncode, done.stdout

        release_landed_pin(Path(state_dir), tracking_branch, git, clock=lambda: now)
    pin = read_active_pin(Path(state_dir), now)
    if pin is None:
        return tracking_branch
    if pin.one_shot and pin.loaded_sha and boundary == ONE_SHOT_RELEASE_BOUNDARY:
        # OMN-19998: the head was loaded and a job has since finished; the window the
        # command opened is spent.
        release_pin(Path(state_dir))
        logger.info(
            "self_update[boundary=%s]: one-shot pin for %s spent (loaded_sha=%s); "
            "following %s",
            boundary,
            pin.branch,
            pin.loaded_sha[:12],
            tracking_branch,
        )
        return tracking_branch
    logger.info(
        "self_update[boundary=%s]: following pinned branch %s instead of %s "
        "(pr=%s ticket=%s registered_head=%s expires=%s)",
        boundary,
        pin.branch,
        tracking_branch,
        pin.pr,
        pin.ticket,
        pin.head[:12],
        pin.expires_at.isoformat(),
    )
    return pin.branch


def note_loaded(
    env: Mapping[str, str],
    loaded_sha: str,
    *,
    clock: Callable[[], datetime] | None = None,
) -> ModelDevLaneCodeRefPin | None:
    """Record the sha the agent runs once it runs the live pin's head (OMN-19998).

    Returns the updated record, or None when there is no live pin, the agent does not
    yet run the pin's head, or the sha is already recorded.
    """
    state_dir = env.get(ENV_STATE_DIR, "").strip()
    if not state_dir:
        return None
    pin = read_active_pin(Path(state_dir), (clock or (lambda: datetime.now(UTC)))())
    if pin is None or pin.loaded_sha or loaded_sha != pin.head:
        return None
    recorded = pin.model_copy(update={"loaded_sha": loaded_sha})
    write_pin(Path(state_dir), recorded)
    logger.info(
        "code-ref pin loaded: branch=%s pr=%s loaded_sha=%s one_shot=%s",
        pin.branch,
        pin.pr,
        loaded_sha,
        pin.one_shot,
    )
    return recorded


def apply_pin_command(
    payload: Mapping[str, object],
    allowed_lanes: frozenset[str],
    busy: bool,
    env: Mapping[str, str],
    *,
    clock: Callable[[], datetime] | None = None,
) -> str:
    """Apply a verified code-ref pin command; return "" or the rejection token (OMN-19998).

    ``payload`` is the signed envelope the consumer already verified; ``allowed_lanes``
    is the lane values the agent is fenced to and ``busy`` whether a job is in flight.
    ``set`` writes a one-shot pin, ``release`` drops the record. Nothing is written
    for a payload the model refuses (a lane other than dev, a branch that cannot be
    pinned, an unbounded time limit), an agent not fenced to dev, a busy agent or a
    unit that declares no state directory.
    """
    now = (clock or (lambda: datetime.now(UTC)))()
    try:
        command = ModelDevLaneCodeRefPinCommand.model_validate(
            {k: v for k, v in payload.items() if k != "_signature"}
        )
        pin = (
            ModelDevLaneCodeRefPin(
                branch=command.branch,
                head=command.head,
                pr=command.pr,
                ticket=command.ticket,
                registered_by=command.requested_by,
                registered_at=now,
                expires_at=now + timedelta(minutes=command.ttl_minutes),
                one_shot=True,
            )
            if command.action == "set"
            else None
        )
    except ValidationError as exc:
        logger.warning(
            "code-ref pin command refused: %s",
            exc.errors(include_url=False, include_input=False),
        )
        return "invalid_payload"
    state_dir = env.get(ENV_STATE_DIR, "").strip()
    if command.runtime_lane not in allowed_lanes:
        return "lane_not_allowed"
    if busy:
        return "busy"
    if not state_dir:
        logger.error(
            "code-ref pin command %s refused: %s is not declared "
            "friction_type=code_ref_pin_no_state_dir",
            command.correlation_id,
            ENV_STATE_DIR,
        )
        return "invalid_payload"
    if pin is None:
        release_pin(Path(state_dir))
    else:
        write_pin(Path(state_dir), pin)
    logger.info(
        "code-ref pin command %s applied: action=%s branch=%s head=%s",
        command.correlation_id,
        command.action,
        command.branch,
        command.head[:12],
    )
    return ""


def follow(repo: str, tag: str, state_dir: Path) -> dict[str, object]:
    """The fields that make a rebuild a stability follow of ``tag`` (OMN-24562).

    ``sibling_tags`` names the dev tag the build stages for ``repo``. While a pin is
    live in ``state_dir`` the rebuild also carries the pin's head as its ``git_ref``:
    the agent runs the pinned code, but a job's build reads the compose files of the
    deploy-source clone, which the job resets to its ``git_ref``. Without the pinned
    head the build read the tracking branch's compose files and ignored the change the
    pin installed. A branch build also needs the first-party source audit's declared
    open pull request (``open_pr``) and the rollback declaration that goes with a
    deliberate off-lineage build.
    """
    fields: dict[str, object] = {"sibling_tags": {repo: tag}}
    pin = read_active_pin(state_dir, datetime.now(UTC))
    if pin is not None:
        fields["git_ref"] = pin.head
        fields["open_pr"] = declared_open_pr(pin)
        fields["rollback"] = {
            "actor": pin.registered_by,
            "reason": f"the stability follow builds code-ref pin {pin.branch}",
        }
    return fields


def declared_open_pr(pin: ModelDevLaneCodeRefPin) -> str:
    """The open pull request a stability build of ``pin`` declares."""
    return f"omnibase_infra#{pin.pr}@{pin.head}"


def admit_open_pr(
    stability: bool,
    open_pr: str,
    state_dir: Path,
    *,
    clock: Callable[[], datetime] | None = None,
) -> None:
    """Refuse a stability build whose declared open PR is not the live pin's own.

    ``stability`` is whether the build runs on the stability lane, read by the
    caller from the deploy agent's own lane enum.

    The stability lane builds a declared open pull request only to follow the
    code-ref pin (:func:`follow`, which reads the pin from the same ``state_dir``,
    the agent's ``STATE_DIR``). Any other declaration on that lane -- a different
    pull request, another head of the pinned one, or any declaration while no pin is
    live -- raises ``ValueError`` before the build. The dev lane keeps its own rule
    (``ModelRebuildRequested.validate_open_pr``) and is not read here.
    """
    if not open_pr or not stability:
        return
    pin = read_active_pin(state_dir, (clock or (lambda: datetime.now(UTC)))())
    own = declared_open_pr(pin) if pin is not None else ""
    if open_pr != own:
        raise ValueError(
            "the stability lane builds only the open pull request its live "
            f"code-ref pin declares ({own or 'no pin is live'}); refused {open_pr}"
        )
