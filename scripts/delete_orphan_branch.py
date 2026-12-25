#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Sanctioned deletion of an orphan local branch in a canonical clone (OMN-18370).

## The defect this closes

A worktree pruner removes a worktree under the worktrees root and then has to
delete the branch that worktree held. The branch lives in the CLONE, so the
delete lands on the canonical-clone reference-transaction guard
(the `node_canonical_clone_guard_effect` ref guard) and is refused. Each half is
correct alone; where they meet, the worktree goes and the branch stays.

Measured 2026-09-16: a prune pass removed 171 rescue-only worktrees under the
operator consent row at `docs/tracking/ROLLING_WORK_LEDGER.md:3624`, and every
one of the 171 `git branch -D` calls that followed exited 128 against the
guard. Third occurrence of the same defect.

## What this is NOT

It is not a bypass. The guard still refuses a bare `git branch -D`, and the
Claude PreToolUse guard still refuses one typed as a tool call. This tool is the
declared path: it does the policy work the guard cannot do, then opens the
guard's narrow, per-ref door for exactly the refs it has cleared.

## The bar a branch must clear

1. The branch exists in the clone and is not checked out by any live worktree
   (a branch a worktree still holds is not an orphan).
2. It has NO OPEN pull request. A `gh` failure refuses the branch; an
   unanswerable question is not a pass.
3. Its commit survives the deletion as a resolvable reference, on ANY of three
   evidence paths: it is fully merged into the clone's upstream default branch;
   or a MERGED pull request whose head ref is this branch has a head oid that
   CONTAINS the tip; or the tip oid is recorded verbatim in a ledger row of the last 30 days.
4. The consent citation, the UTC stamp of a ledger row, resolves to exactly one
   OPERATOR-CONSENT row.

## Where the rows come from (OMN-28262)

Both ledger reads ask the work-ledger reader node, which answers from the
database, through the command ``ONEX_LEDGER_READER_COMMAND`` declares. No ledger
file is opened or named, and no declared command, or a reader that does not
answer, is a refusal, never a pass.

## Why the merged-pull-request path exists (OMN-18825)

This org squash-merges. A squash merge writes a new commit onto the base and
leaves the branch tip on a lineage the base never absorbs, so clause 3's first
arm is false for almost every branch whose work has in fact landed. Measured
2026-09-19 over 295 confirmed-merged branches: 274 were refused, and roughly
7,227 local branches across 15 canonical clones had no path to clearance at all.

The path is deliberately NOT a name match. A merged pull request named after a
branch says the work landed; it says nothing about commits the branch carries
that were never pushed. A name-only match deleted five unmerged branches once
already (OMN-16564), so the bar is the pull request's own head oid containing
the local tip -- equal to it, or a descendant of it in the clone's own object
store. An oid the clone cannot resolve is an unanswerable question and refuses,
on the same terms as a `gh` that errors.

The lookup is LIVE, per branch, at the moment of deletion. A cached map is a
statement about the past; between building one and acting on it a branch can
acquire an open pull request or new local commits.

Anything that cannot be established refuses the branch. Dry run is the default;
`--execute` is required to delete.

## Honest limit

This enforces evidence and blast radius, not authorisation. No file proves a
human said the words in the cited row. What it removes is the SILENT deletion:
one that leaves no artifact naming a ref, an oid and a consent row.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omnibase_infra.handlers.ledger_bus_calls import (
    LedgerReadRefusedError,
    ledger_holds,
    read_consent_row,
)

OID_RE = re.compile(r"^[0-9a-f]{40}$")
# A reader name the overlay already lists in moved_readers for branch deletion.
READER_NAME = "worktree-triage"


class RefusedError(Exception):
    """A precondition this tool cannot establish. Always fails closed."""


@dataclass(frozen=True)
class BranchVerdict:
    """One branch's outcome. `deleted` is only ever true under --execute."""

    repo: str
    branch: str
    ref: str
    tip: str | None
    eligible: bool
    reason: str
    deleted: bool


def _run(args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    """Run a command with stderr CAPTURED, never discarded (CLAUDE.md rule 16)."""
    return subprocess.run(args, cwd=cwd, capture_output=True, text=True, check=False)


def repo_slug(repo: Path) -> str | None:
    """`OmniNode-ai/<name>` from the clone's origin, or None when there is none."""
    result = _run(["git", "-C", str(repo), "remote", "get-url", "origin"])
    if result.returncode != 0:
        return None
    url = result.stdout.strip()
    match = re.search(r"[:/]([^/:]+/[^/]+?)(?:\.git)?$", url)
    return match.group(1) if match else None


def default_branch(repo: Path) -> str | None:
    """The clone's upstream default ref, resolved from origin/HEAD."""
    result = _run(
        ["git", "-C", str(repo), "symbolic-ref", "--quiet", "refs/remotes/origin/HEAD"]
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def checked_out_branches(repo: Path) -> set[str]:
    """Every branch a live worktree of this clone currently holds."""
    result = _run(["git", "-C", str(repo), "worktree", "list", "--porcelain"])
    if result.returncode != 0:
        raise RefusedError(
            f"cannot enumerate worktrees of {repo}: {result.stderr.strip()}"
        )
    return {
        line.split(" ", 1)[1].strip()
        for line in result.stdout.splitlines()
        if line.startswith("branch ")
    }


def has_open_pr(slug: str, branch: str) -> bool:
    """True when an OPEN pull request exists for the branch. Raises on failure."""
    result = _run(
        [
            "gh",
            "pr",
            "list",
            "--repo",
            slug,
            "--head",
            branch,
            "--state",
            "open",
            "--limit",
            "50",
            "--json",
            "number",
        ]
    )
    if result.returncode != 0:
        raise RefusedError(
            f"cannot determine open pull requests for {slug} {branch}: "
            f"{result.stderr.strip()}"
        )
    return bool(json.loads(result.stdout or "[]"))


@dataclass(frozen=True)
class MergedPullRequest:
    """One MERGED pull request whose head ref name is exactly the branch."""

    number: int
    head_ref_name: str
    head_ref_oid: str
    merged_at: str | None


def merged_pull_requests(slug: str, branch: str) -> list[MergedPullRequest]:
    """Every MERGED pull request whose head ref IS this branch. Raises on failure.

    `--head` is a server-side filter, and the head-ref name is re-checked here
    rather than trusted: a filter that ever loosened would otherwise silently
    widen the deletion set.
    """
    result = _run(
        [
            "gh",
            "pr",
            "list",
            "--repo",
            slug,
            "--head",
            branch,
            "--state",
            "merged",
            "--limit",
            "100",
            "--json",
            "number,headRefName,headRefOid,mergedAt",
        ]
    )
    if result.returncode != 0:
        raise RefusedError(
            f"cannot determine merged pull requests for {slug} {branch}: "
            f"{result.stderr.strip()}"
        )
    try:
        rows = json.loads(result.stdout or "[]")
    except json.JSONDecodeError as exc:
        raise RefusedError(
            f"merged pull request listing for {slug} {branch} is not JSON: {exc}"
        ) from exc

    found: list[MergedPullRequest] = []
    for row in rows:
        oid = str(row.get("headRefOid") or "")
        if str(row.get("headRefName") or "") != branch:
            continue
        if not OID_RE.match(oid):
            continue
        found.append(
            MergedPullRequest(
                number=int(row.get("number") or 0),
                head_ref_name=branch,
                head_ref_oid=oid,
                merged_at=row.get("mergedAt"),
            )
        )
    return found


def head_contains_tip(repo: Path, tip: str, head_oid: str) -> bool:
    """True when `head_oid` IS the tip or has it as an ancestor.

    False when the clone cannot resolve `head_oid` at all: reachability that
    cannot be established is not reachability.
    """
    if head_oid == tip:
        return True
    present = _run(["git", "-C", str(repo), "cat-file", "-e", f"{head_oid}^{{commit}}"])
    if present.returncode != 0:
        return False
    ancestor = _run(
        ["git", "-C", str(repo), "merge-base", "--is-ancestor", tip, head_oid]
    )
    return ancestor.returncode == 0


def classify(
    repo: Path,
    branch: str,
    *,
    slug: str | None,
    upstream: str | None,
    held: set[str],
) -> BranchVerdict:
    """Decide one branch. Every refusal names the clause it failed."""
    ref = f"refs/heads/{branch}"

    def verdict(eligible: bool, reason: str, tip: str | None = None) -> BranchVerdict:
        return BranchVerdict(
            repo=repo.name,
            branch=branch,
            ref=ref,
            tip=tip,
            eligible=eligible,
            reason=reason,
            deleted=False,
        )

    resolved = _run(["git", "-C", str(repo), "rev-parse", "--verify", "--quiet", ref])
    tip = resolved.stdout.strip()
    if resolved.returncode != 0 or not OID_RE.match(tip):
        return verdict(False, "branch_absent")

    if ref in held:
        return verdict(False, "worktree_still_holds_branch", tip)

    if slug is None:
        return verdict(False, "origin_slug_unresolvable", tip)
    if has_open_pr(slug, branch):
        return verdict(False, "open_pull_request", tip)

    merged = False
    if upstream is not None:
        ancestor = _run(
            ["git", "-C", str(repo), "merge-base", "--is-ancestor", tip, upstream]
        )
        merged = ancestor.returncode == 0
    if merged:
        return verdict(True, "merged_into_upstream_default", tip)

    # The merged-pull-request path. Evaluated AFTER the open-pull-request
    # refusal, so a branch carrying both an old merged pull request and a newer
    # open one is still live work.
    merged_prs = merged_pull_requests(slug, branch)
    for pull_request in merged_prs:
        if head_contains_tip(repo, tip, pull_request.head_ref_oid):
            return verdict(True, "merged_pull_request", tip)

    if ledger_holds(os.environ, READER_NAME, tip):
        return verdict(True, "tip_recorded_in_ledger", tip)

    if merged_prs:
        return verdict(False, "merged_pr_head_does_not_contain_local_tip", tip)
    return verdict(False, "unmerged_and_tip_not_recorded", tip)


def guard_citation(repo: Path, consent_row: str, stamp: str) -> str:
    """Keep the consent row the reader answered beside the clone's guard log.

    The canonical-clone ref guard resolves ``<path>:<line>``, so the door hands it
    a copy of the database row. The copy stays, as the guard's log names it.
    """
    found = _run(
        [
            "git",
            "-C",
            str(repo),
            "rev-parse",
            "--path-format=absolute",
            "--git-common-dir",
        ]
    )
    if found.returncode != 0:
        raise RefusedError(f"cannot find the git directory of {repo}")
    directory = Path(found.stdout.strip()) / "onex-branch-delete-consent"
    try:
        directory.mkdir(exist_ok=True)
        path = directory / f"{stamp.replace(':', '')}.row"
        path.write_text(consent_row + "\n", encoding="utf-8")
    except OSError as exc:
        raise RefusedError(f"cannot keep the consent row: {exc}") from exc
    return f"{path}:1"


def delete(repo: Path, verdict: BranchVerdict, citation: str) -> BranchVerdict:
    """Open the guard's per-ref door for exactly this ref, then delete."""
    env = dict(os.environ)
    env["ONEX_BRANCH_DELETE_CONSENT"] = citation
    env["ONEX_BRANCH_DELETE_REFS"] = verdict.ref
    result = subprocess.run(
        ["git", "-C", str(repo), "branch", "-D", verdict.branch],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return BranchVerdict(
            **{
                **asdict(verdict),
                "eligible": False,
                "reason": f"delete_failed: {result.stderr.strip()[:200]}",
            }
        )
    return BranchVerdict(**{**asdict(verdict), "deleted": True})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Delete orphan local branches in a canonical clone, under a "
        "cited operator consent row (OMN-18370).",
    )
    parser.add_argument(
        "--consent",
        required=True,
        help="UTC stamp of the OPERATOR-CONSENT ledger row, as YYYY-MM-DDTHH:MM:SSZ.",
    )
    parser.add_argument("--repo", required=True, help="Path to the canonical clone.")
    parser.add_argument(
        "--branch",
        action="append",
        default=[],
        help="Branch to delete. Repeatable.",
    )
    parser.add_argument(
        "--branches-file",
        help="File of branch names, one per line. Blank lines and `#` comments "
        "are ignored.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually delete. Without it the run is a dry classification.",
    )
    parser.add_argument("--json", action="store_true", help="Emit the report as JSON.")
    args = parser.parse_args(argv)

    branches = list(args.branch)
    if args.branches_file:
        for line in Path(args.branches_file).read_text(encoding="utf-8").splitlines():
            name = line.strip()
            if name and not name.startswith("#"):
                branches.append(name)
    if not branches:
        print("ERROR: no branches given", file=sys.stderr)
        return 2

    repo = Path(args.repo).resolve()
    try:
        consent_row = read_consent_row(os.environ, READER_NAME, args.consent)
        held = checked_out_branches(repo)
        door = guard_citation(repo, consent_row, args.consent) if args.execute else ""
    except (RefusedError, LedgerReadRefusedError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 3

    slug = repo_slug(repo)
    upstream = default_branch(repo)

    verdicts: list[BranchVerdict] = []
    for branch in branches:
        try:
            verdict = classify(
                repo,
                branch,
                slug=slug,
                upstream=upstream,
                held=held,
            )
        except (RefusedError, LedgerReadRefusedError) as exc:
            verdict = BranchVerdict(
                repo=repo.name,
                branch=branch,
                ref=f"refs/heads/{branch}",
                tip=None,
                eligible=False,
                reason=f"refused: {exc}",
                deleted=False,
            )
        if verdict.eligible and args.execute:
            verdict = delete(repo, verdict, door)
        verdicts.append(verdict)

    report = {
        "repo": str(repo),
        "consent": args.consent,
        "consent_row": consent_row[:240],
        "executed": args.execute,
        "eligible": sum(1 for v in verdicts if v.eligible),
        "deleted": sum(1 for v in verdicts if v.deleted),
        "refused": sum(1 for v in verdicts if not v.eligible),
        "branches": [asdict(v) for v in verdicts],
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for v in verdicts:
            state = (
                "DELETED" if v.deleted else ("ELIGIBLE" if v.eligible else "REFUSED")
            )
            print(f"{state:9} {v.branch} {(v.tip or '-')[:12]} {v.reason}")
        print(
            f"-- {report['eligible']} eligible, {report['deleted']} deleted, "
            f"{report['refused']} refused"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
