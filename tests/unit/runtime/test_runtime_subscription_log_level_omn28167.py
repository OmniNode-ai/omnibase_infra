# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28167 AC90: the runtime does not log the whole topic list on subscribe.

aiokafka's ``SubscriptionState`` writes every subscribed topic at INFO each time
the subscription changes. The kernel raises that one logger to WARNING.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Coroutine, Iterator

import pytest
from aiokafka.consumer.subscription_state import SubscriptionState

from omnibase_infra.runtime import service_kernel

pytestmark = pytest.mark.unit

_LOGGER_NAME = "aiokafka.consumer.subscription_state"
_TOPICS = frozenset({"omn28167-topic-a", "omn28167-topic-b"})


class _Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@pytest.fixture
def emitted(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """A root logger at INFO, the runtime default, with the library level unset."""
    monkeypatch.delenv("ONEX_LOG_LEVEL", raising=False)
    root = logging.getLogger()
    library = logging.getLogger(_LOGGER_NAME)
    saved_handlers, saved_level = root.handlers[:], root.level
    saved_library_level = library.level
    handler = _Capture()
    root.handlers = [handler]
    root.setLevel(logging.INFO)
    library.setLevel(logging.NOTSET)
    try:
        yield handler.messages
    finally:
        root.handlers = saved_handlers
        root.setLevel(saved_level)
        library.setLevel(saved_library_level)


def _subscribe() -> None:
    loop = asyncio.new_event_loop()
    try:
        SubscriptionState(loop=loop).subscribe(set(_TOPICS))
    finally:
        loop.close()


def test_kernel_entry_point_silences_the_topic_list(
    emitted: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_run(coro: Coroutine[object, object, int]) -> int:
        coro.close()
        return 0

    monkeypatch.setattr(service_kernel, "raise_nofile_soft_limit", lambda: None)
    monkeypatch.setattr(service_kernel.asyncio, "run", fake_run)
    monkeypatch.setattr(
        "omnibase_infra.runtime.tracing.configure_tracing", lambda: None
    )
    with pytest.raises(SystemExit):
        service_kernel.main()
    monkeypatch.undo()

    _subscribe()

    assert not [m for m in emitted if "omn28167-topic-" in m]


def test_library_warnings_still_show(emitted: list[str]) -> None:
    service_kernel.configure_logging()

    logging.getLogger(_LOGGER_NAME).warning("omn28167 warning")

    assert "omn28167 warning" in emitted


def test_positive_control_the_library_prints_the_list_unconfigured(
    emitted: list[str],
) -> None:
    _subscribe()

    assert [m for m in emitted if "omn28167-topic-a" in m]
