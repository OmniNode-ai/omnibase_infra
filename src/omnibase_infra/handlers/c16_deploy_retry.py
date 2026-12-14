# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Decide whether C16 may resubmit its healthy delegation after a lane redeploy (OMN-19181).

The probe's budget can be spent while a redeploy restarts the runtime under a
submitted run (run 49256197500: ``published`` until the budget ended, the same
delegation passing 11 minutes later). ``retry_reason`` reads the lane's deploy
agent once more: a busy agent, or a deploy that finished after the submission,
is evidence the run was caught by it. A busy agent is waited out inside the
existing deploy-wait budget. An unreadable agent is never evidence of a deploy
at the first read, and counts as still busy while a wait is in progress, because
the agent re-execs mid-deploy. An agent idle for the whole window returns the
empty string: no retry, the grading stays red.
"""

from __future__ import annotations

import http.client
import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from urllib.parse import urlsplit


def read_deploy_agent(url: str, timeout: float) -> dict[str, object] | None:
    """``GET <url>/health`` as ``{"health": <object>}``; None on any failure."""
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return None
    connect = (
        http.client.HTTPSConnection
        if parsed.scheme == "https"
        else http.client.HTTPConnection
    )
    connection = connect(parsed.hostname, parsed.port, timeout=timeout)
    try:
        # An error status can still carry the agent's state, so the status is not read.
        connection.request("GET", f"{parsed.path.rstrip('/')}/health")
        body = json.loads(connection.getresponse().read())
    except (http.client.HTTPException, OSError, ValueError):
        return None
    finally:
        connection.close()
    return {"health": body} if isinstance(body, dict) else None


@dataclass(frozen=True)
class RetryPolicy:
    """Where to read the lane's deploy agent and how long a deploy may be waited for."""

    agent_url: str
    lane: str
    wait_seconds: float
    poll_seconds: float = 15.0
    read_agent: Callable[[str, float], dict[str, object] | None] = read_deploy_agent
    now: Callable[[], datetime] = field(default=lambda: datetime.now(UTC))
    sleep: Callable[[float], None] = time.sleep


def _health(snapshot: Mapping[str, object] | None) -> Mapping[str, object]:
    health = snapshot.get("health") if snapshot else None
    return health if isinstance(health, dict) else {}


def _this_lanes(job: object, lane: str) -> Mapping[str, object]:
    """The job when it is this lane's (or names no lane); a job of another lane is ignored."""
    if not isinstance(job, dict):
        return {}
    runtime_lane = job.get("runtime_lane")
    return {} if runtime_lane and lane and runtime_lane != lane else job


def busy_reason(snapshot: Mapping[str, object] | None, lane: str) -> str | None:
    """Why the agent is mid-deploy for ``lane`` now, or None (the resolver's own test)."""
    health = _health(snapshot)
    last = health.get("last_result")
    settling = isinstance(last, dict) and bool(last.get("settling"))
    job = health.get("active_job") or (last if settling else {})
    if job and not _this_lanes(job, lane):
        return None
    state = health.get("state")
    if state and state != "idle":
        return f"state={state}"
    if health.get("active_job"):
        return "active_job"
    return "settling" if settling else None


def finished_reason(
    snapshot: Mapping[str, object] | None, lane: str, submitted_at: datetime
) -> str | None:
    """A deploy of ``lane`` that finished at or after the submission, or None."""
    last = _this_lanes(_health(snapshot).get("last_result"), lane)
    completed = last.get("completed_at")
    if not isinstance(completed, str):
        return None
    try:
        at = datetime.fromisoformat(completed)
    except ValueError:
        return None
    if at.tzinfo is None:
        at = at.replace(tzinfo=UTC)
    return f"deploy finished at {completed}" if at >= submitted_at else None


def retry_reason(policy: RetryPolicy, submitted_at: datetime) -> str:
    """The one-line reason to resubmit once, or "" when the run was not caught by a deploy."""
    snapshot = policy.read_agent(policy.agent_url, policy.poll_seconds)
    first = busy_reason(snapshot, policy.lane) or finished_reason(
        snapshot, policy.lane, submitted_at
    )
    if first is None:
        return ""
    waited = 0.0
    while snapshot is None or busy_reason(snapshot, policy.lane):
        remaining = policy.wait_seconds - waited
        if remaining <= 0:
            return ""
        nap = min(policy.poll_seconds, remaining)
        policy.sleep(nap)
        waited += nap
        snapshot = policy.read_agent(policy.agent_url, policy.poll_seconds)
    return f"{first}; waited {waited:g}s for the agent to settle"
