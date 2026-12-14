# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""The open-release-PR decision of the nightly release train (OMN-18595).

Pure and stdlib-only: ``scripts/ci/release_train.py`` loads this module by path
on a bare ``python3``. ``HandlerReleasePrDecide.handle`` is the canonical entry:
one request in, one plan out, no I/O.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory


class ReleasePrInputError(Exception):
    """The open-PR list the step handed over cannot be read."""


# The line the workflow writes into every release PR body it opens. The decision
# below reads it back, so the writer and the reader share one shape.
_RECORDED_CANDIDATE_LINE: Final[re.Pattern[str]] = re.compile(
    r"^[ \t]*[-*][ \t]+Candidate commit:[ \t]*(?P<value>.*?)[ \t]*$", re.MULTILINE
)
_RECORDED_CANDIDATE_VALUE: Final[re.Pattern[str]] = re.compile(
    r"^`(?P<sha>[0-9a-fA-F]{40})`$"
)
_FULL_SHA: Final[re.Pattern[str]] = re.compile(r"^[0-9a-fA-F]{40}$")


class ReleasePrAction(StrEnum):
    """What the cut job does about the release PR for this run's branch."""

    # No open PR: build the branch from the candidate and open one.
    OPEN = "open"
    # An open PR was cut from an older candidate: rebuild the branch from the
    # new one, force it with lease, and rewrite the PR body to name it.
    REFRESH = "refresh"
    # An open PR already names this run's candidate: nothing to push or edit.
    NOOP = "noop"
    # The open PR cannot be judged: fail the step, never force-push.
    REFUSE = "refuse"


@dataclass(frozen=True)
class OpenReleasePr:
    """One open PR whose head is the release branch: its number and body."""

    number: int
    body: str


@dataclass(frozen=True)
class ReleaseBranchPr:
    """One open PR whose head is some ``automation/release-*`` branch."""

    number: int
    branch: str


_RELEASE_BRANCH: Final = re.compile(
    r"^automation/release-(?P<version>\d+\.\d+\.\d+)-omn-18595$"
)
_VERSION_PARTS: Final = re.compile(r"^\d+\.\d+\.\d+$")


def _version_key(version: str) -> tuple[int, int, int]:
    major, minor, patch = (int(part) for part in version.split("."))
    return (major, minor, patch)


def superseded_release_prs(
    *, version: str, release_prs: Sequence[ReleaseBranchPr]
) -> tuple[ReleaseBranchPr, ...]:
    """The open release PRs whose branch version is lower than ``version``.

    A branch that is not ``automation/release-<x.y.z>-omn-18595`` is never
    listed, so only the train's own release PRs are ever closed.
    """
    if not _VERSION_PARTS.match(version):
        return ()
    newest = _version_key(version)
    older: list[ReleaseBranchPr] = []
    for pr in release_prs:
        match = _RELEASE_BRANCH.match(pr.branch)
        if match is not None and _version_key(match.group("version")) < newest:
            older.append(pr)
    return tuple(older)


@dataclass(frozen=True)
class ReleasePrPlan:
    """The cut job's decision about the release PR, with what the step needs."""

    action: ReleasePrAction
    reason: str
    pr_number: int | None = None
    previous_candidate: str = ""
    # The remote branch sha observed before the rebuild, for the lease. Empty
    # when the branch is absent, which is the plain-push case.
    lease_sha: str = ""
    # Open release PRs of a lower version, to close once this run's PR exists.
    supersede: tuple[ReleaseBranchPr, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "action": self.action.value,
            "reason": self.reason,
            "pr_number": self.pr_number,
            "previous_candidate": self.previous_candidate,
            "lease_sha": self.lease_sha,
            "supersede": [
                {"number": pr.number, "branch": pr.branch} for pr in self.supersede
            ],
        }


def parse_recorded_candidate(body: str) -> str | None:
    """The 40-hex candidate a release PR body names, lowercased, else ``None``.

    ``None`` covers a body with no ``Candidate commit`` line, a line whose value
    is not one backticked full sha, and a body naming two different candidates:
    in each the PR's provenance cannot be read, and the caller refuses.
    """
    found: set[str] = set()
    for match in _RECORDED_CANDIDATE_LINE.finditer(body):
        value = _RECORDED_CANDIDATE_VALUE.match(match.group("value"))
        if value is None:
            return None
        found.add(value.group("sha").lower())
    if len(found) != 1:
        return None
    return next(iter(found))


def decide_release_pr(
    *,
    candidate_sha: str,
    open_prs: Sequence[OpenReleasePr],
    remote_branch_sha: str,
    version: str = "",
    release_prs: Sequence[ReleaseBranchPr] = (),
) -> ReleasePrPlan:
    """Decide the release PR action and which older release PRs it supersedes.

    The action is :func:`_decide_branch_pr`'s. Unless it refuses, every open
    release PR in ``release_prs`` of a lower version than ``version`` is planned
    for closing (omnimarket 0.4.333 to 0.4.344 stayed open after 0.4.350 merged).
    """
    plan = _decide_branch_pr(
        candidate_sha=candidate_sha,
        open_prs=open_prs,
        remote_branch_sha=remote_branch_sha,
    )
    if plan.action == ReleasePrAction.REFUSE:
        return plan
    return replace(
        plan, supersede=superseded_release_prs(version=version, release_prs=release_prs)
    )


def _decide_branch_pr(
    *,
    candidate_sha: str,
    open_prs: Sequence[OpenReleasePr],
    remote_branch_sha: str,
) -> ReleasePrPlan:
    """Decide what to do about the release PR for this run's branch. Pure.

    ``remote_branch_sha`` is the release branch's sha on the remote as the step
    observed it, ``""`` when the branch is absent. It is both the "branch exists"
    fact and the lease's expected value.

    A superseded candidate refreshes rather than skips: skipping on any open PR
    left omnibase_infra#5256 cut from a candidate that could never go green
    while dev moved on, and the train never replaced it.
    """
    if not _FULL_SHA.match(candidate_sha):
        return ReleasePrPlan(
            action=ReleasePrAction.REFUSE,
            reason=(
                "the decision's candidate_sha is not a 40-hex sha, so the "
                "release PR cannot be compared against it"
            ),
        )
    candidate = candidate_sha.lower()

    if not open_prs:
        return ReleasePrPlan(
            action=ReleasePrAction.OPEN,
            reason=(
                "no open release PR for the branch; the branch is absent, "
                "so a plain push opens it"
                if not remote_branch_sha
                else "no open release PR for the branch, but the branch exists "
                "on the remote; rebuilding it with a lease push"
            ),
            lease_sha=remote_branch_sha,
        )

    if len(open_prs) > 1:
        numbers = ", ".join(f"#{pr.number}" for pr in open_prs)
        return ReleasePrPlan(
            action=ReleasePrAction.REFUSE,
            reason=(
                f"{len(open_prs)} open PRs ({numbers}) share the release branch; "
                "which one to refresh is not decidable"
            ),
        )

    pr = open_prs[0]
    recorded = parse_recorded_candidate(pr.body)
    if recorded is None:
        return ReleasePrPlan(
            action=ReleasePrAction.REFUSE,
            reason=(
                f"open release PR #{pr.number} carries no readable "
                "'Candidate commit' line naming one 40-hex sha; refusing to "
                "force-push a branch whose provenance cannot be read"
            ),
            pr_number=pr.number,
        )
    if recorded == candidate:
        return ReleasePrPlan(
            action=ReleasePrAction.NOOP,
            reason=(
                f"release PR #{pr.number} is already open for candidate "
                f"{candidate}; not opening a second"
            ),
            pr_number=pr.number,
            previous_candidate=recorded,
        )
    return ReleasePrPlan(
        action=ReleasePrAction.REFRESH,
        reason=(
            f"release PR #{pr.number} was cut from candidate {recorded}, "
            f"superseded by {candidate}; rebuilding it"
        ),
        pr_number=pr.number,
        previous_candidate=recorded,
        lease_sha=remote_branch_sha,
    )


def load_open_prs(raw: str) -> list[OpenReleasePr]:
    """Parse ``gh pr list --json number,body`` output."""
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        msg = f"the open-PR list is not JSON: {exc}"
        raise ReleasePrInputError(msg) from exc
    if not isinstance(parsed, list):
        msg = "the open-PR list is not a JSON array"
        raise ReleasePrInputError(msg)
    prs: list[OpenReleasePr] = []
    for entry in parsed:
        if (
            not isinstance(entry, dict)
            or isinstance(entry.get("number"), bool)
            or not isinstance(entry.get("number"), int)
        ):
            msg = f"an open-PR entry has no integer number: {entry!r}"
            raise ReleasePrInputError(msg)
        body = entry.get("body")
        prs.append(
            OpenReleasePr(
                number=entry["number"], body=body if isinstance(body, str) else ""
            )
        )
    return prs


def load_release_branch_prs(raw: str) -> list[ReleaseBranchPr]:
    """Parse ``gh pr list --json number,headRefName`` output."""
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        msg = f"the release PR list is not JSON: {exc}"
        raise ReleasePrInputError(msg) from exc
    if not isinstance(parsed, list):
        msg = "the release PR list is not a JSON array"
        raise ReleasePrInputError(msg)
    prs: list[ReleaseBranchPr] = []
    for entry in parsed:
        if (
            not isinstance(entry, dict)
            or isinstance(entry.get("number"), bool)
            or not isinstance(entry.get("number"), int)
            or not isinstance(entry.get("headRefName"), str)
        ):
            msg = f"a release PR entry has no number and headRefName: {entry!r}"
            raise ReleasePrInputError(msg)
        prs.append(ReleaseBranchPr(number=entry["number"], branch=entry["headRefName"]))
    return prs


@dataclass(frozen=True)
class ReleasePrDecideRequest:
    """Everything one release-pr decision reads."""

    candidate_sha: str
    open_prs: Sequence[OpenReleasePr]
    remote_branch_sha: str
    version: str = ""
    release_prs: Sequence[ReleaseBranchPr] = ()


class HandlerReleasePrDecide:
    """Decide the release PR action and the older release PRs it supersedes."""

    @property
    def handler_type(self) -> EnumHandlerType:
        # Imported on demand: release_train.py loads this module by path on a
        # bare python3, where omnibase_infra is not importable.
        from omnibase_infra.enums import EnumHandlerType

        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        from omnibase_infra.enums import EnumHandlerTypeCategory

        return EnumHandlerTypeCategory.COMPUTE

    def handle(self, request: ReleasePrDecideRequest) -> ReleasePrPlan:
        return decide_release_pr(
            candidate_sha=request.candidate_sha,
            open_prs=request.open_prs,
            remote_branch_sha=request.remote_branch_sha,
            version=request.version,
            release_prs=request.release_prs,
        )
