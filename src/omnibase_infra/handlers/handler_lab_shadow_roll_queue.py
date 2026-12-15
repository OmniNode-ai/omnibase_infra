# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The shadow roll's queue: one background worker, latest request wins (OMN-27565).

A roll can take most of an hour (every Deployment is waited on). If merges land
meanwhile, rolling each in turn would leave Kubernetes behind for as long as the
queue is long; instead an unstarted request is replaced by the newer one and the
older sha is logged as superseded. The Kubernetes lane converges on the newest
build, which is what "follows Compose" means. A superseded sha gets no record:
the receipt reader's descendant tolerance (``/lab-overlay-latest``) is built for
exactly that.

The worker is the reason a shadow roll cannot delay the Docker roll: it owns a
thread of its own, so neither the job thread nor the settle worker (which
publishes the next job's terminal event) ever waits on it.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass, field

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.models.model_lab_shadow_roll_request import (
    ModelLabShadowRollRequest,
)

logger = logging.getLogger(__name__)


@dataclass(eq=False)
class HandlerLabShadowRollQueue:
    """Serialise shadow rolls on one thread, coalescing to the newest request."""

    run_one: Callable[[ModelLabShadowRollRequest], object]
    pool: Executor = field(
        default_factory=lambda: ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="deploy-agent-shadow"
        )
    )
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    _pending: ModelLabShadowRollRequest | None = field(default=None, init=False)
    _running: bool = field(default=False, init=False)
    _idle: threading.Event = field(default_factory=threading.Event, init=False)

    def __post_init__(self) -> None:
        self._idle.set()

    @property
    def handler_type(self) -> EnumHandlerType:
        """Infrastructure handler: owns a worker thread that runs shadow rolls."""
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        """Side-effecting: schedules rolls that push images and apply manifests."""
        return EnumHandlerTypeCategory.EFFECT

    def handle(self, request: ModelLabShadowRollRequest) -> None:
        """Queue ``request``, replacing any request that has not started."""
        with self._lock:
            if self._pending is not None:
                logger.info(
                    "lab shadow roll for %s superseded by %s before it started",
                    self._pending.sha,
                    request.sha,
                )
            self._pending = request
            if self._running:
                return
            self._running = True
            self._idle.clear()
        self.pool.submit(self._drain)

    def _drain(self) -> None:
        while True:
            with self._lock:
                request = self._pending
                self._pending = None
                if request is None:
                    self._running = False
                    self._idle.set()
                    return
            try:
                self.run_one(request)
            except Exception:
                logger.exception(
                    "lab shadow roll runner raised past its own handler "
                    "friction_type=lab_shadow_roll_failed"
                )

    def drain(self, timeout: float | None = None) -> bool:
        """Wait until nothing is running or queued. True when idle."""
        return self._idle.wait(timeout)

    def shutdown(self) -> None:
        """Stop taking work; a roll in flight is not waited on (apply is idempotent)."""
        with self._lock:
            self._pending = None
        self.pool.shutdown(wait=False, cancel_futures=True)
