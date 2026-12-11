# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""A spinner with the elapsed time while a delegation runs (OMN-26620 AC50).

It draws only when both stdout and stderr are a terminal, so piped or captured
output gets nothing extra. It writes to its own copy of the terminal descriptor,
because the run's own output is redirected to the diagnostics log meanwhile.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from types import TracebackType
from typing import TextIO

__all__ = ["DelegateSpinner"]

_FRAMES = "|/-\\"
_CLEAR = "\r\x1b[K"


class DelegateSpinner:
    """Redraws ``<frame> waiting for a model, <n>s`` until the block ends."""

    def __init__(
        self, write: Callable[[str], None] | None, *, interval: float = 0.1
    ) -> None:
        self._write = write
        self._interval = interval
        self._done = threading.Event()
        self._thread: threading.Thread | None = None
        self._descriptor: int | None = None

    @classmethod
    def for_streams(
        cls,
        stdout: TextIO,
        stderr: TextIO,
        *,
        write: Callable[[str], None] | None = None,
        interval: float = 0.1,
    ) -> DelegateSpinner:
        """A spinner for these streams; an idle one unless both are terminals."""
        if not (stdout.isatty() and stderr.isatty()):
            return cls(None)
        if write is not None:
            return cls(write, interval=interval)
        descriptor = os.dup(stderr.fileno())
        spinner = cls(lambda text: _write_all(descriptor, text), interval=interval)
        spinner._descriptor = descriptor
        return spinner

    def __enter__(self) -> DelegateSpinner:
        if self._write is not None:
            self._thread = threading.Thread(target=self._spin, daemon=True)
            self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._done.set()
        if self._thread is not None:
            self._thread.join()
        if self._write is not None:
            self._write(_CLEAR)
        if self._descriptor is not None:
            os.close(self._descriptor)

    def _spin(self) -> None:
        started = time.monotonic()
        frame = 0
        while self._write is not None:
            elapsed = int(time.monotonic() - started)
            self._write(
                f"\r{_FRAMES[frame % len(_FRAMES)]} waiting for a model, {elapsed}s"
            )
            frame += 1
            if self._done.wait(self._interval):
                return


def _write_all(descriptor: int, text: str) -> None:
    try:
        os.write(descriptor, text.encode("utf-8"))
    except OSError:
        pass  # a terminal that went away must not fail the run
