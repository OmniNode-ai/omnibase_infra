# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28182: hold a CI runner at a moment when it has no job, so that stopping it kills none.

A check and a stop are not enough. On 2026-12-22 a runner that read idle was stopped with a 30 second grace: the signal
reaches the container's start script only, the listener below it took a job one second later, and the job was killed with
the container. The drain waits for a moment with no job, freezes the listener there and looks again. A frozen listener
takes no job, so the caller stops the container with no grace.

This file runs inside the runner's container, sent to its Python over ``docker exec``, so it uses the standard library
only and works for a container of any age. ``drain_then_stop`` renders the lines a caller runs on the runner's host.
"""

from __future__ import annotations

import os
import pwd
import re
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

HELD, BUSY, NO_LISTENER = 0, 42, 43
_TAKEN = re.compile(r"^\[(\S+ \S+?)Z .*Acknowledging runner request '([0-9a-f-]+)'")
_FINISHED = re.compile(r"finish job request for job ([0-9a-f-]+)")
# A listener writes a few hundred bytes a minute between jobs and some 30 KB for one job.
_TAIL_BYTES = 1 << 20
# An acknowledged job that GitHub then gave to another runner never gets a finish line (3 in 1000 on 2026-12-22); a taken
# job has its worker process about a second after the acknowledgement.
_START_LIMIT = timedelta(seconds=120)
# If the caller dies between the freeze and the stop, the listener goes on by itself after this.
THAW_SECONDS = 60.0


class RunnerDrain:
    """Hold the listener of one runner folder at a moment without a job."""

    def __init__(
        self,
        home: Path,
        *,
        settle_seconds: float = 0.2,
        thaw_seconds: float = THAW_SECONDS,
    ) -> None:
        self._home = home
        self._settle = settle_seconds
        self._thaw = thaw_seconds

    def hold(self, wait_seconds: float) -> int:
        """``HELD`` with the listener frozen, or ``BUSY`` or ``NO_LISTENER`` with nothing changed."""
        deadline = time.monotonic() + wait_seconds
        while True:
            listeners = self._pids("Runner.Listener")
            if not listeners and not self._pids("Runner.Worker"):
                return NO_LISTENER
            if not self._has_job() and self._freeze(listeners):
                return HELD
            if time.monotonic() >= deadline:
                return BUSY
            time.sleep(0.2)

    def _pids(self, program: str) -> list[int]:
        """The processes of this runner folder's program; the pattern is anchored to the folder."""
        found = subprocess.run(
            ["pgrep", "-f", f"{self._home}/bin/{program}".replace(".", r"\.")],
            check=False,
            capture_output=True,
            text=True,
        )
        return [int(pid) for pid in found.stdout.split()]

    def _has_job(self) -> bool:
        """True while a worker runs, or from the acknowledgement of a job until its worker exists."""
        if self._pids("Runner.Worker"):
            return True
        taken: tuple[str, str] | None = None
        for log in sorted((self._home / "_diag").glob("Runner_*.log"))[-2:]:
            with log.open("rb") as handle:
                handle.seek(max(0, log.stat().st_size - _TAIL_BYTES))
                lines = handle.read().decode("utf-8", "replace").splitlines()
            for line in lines:
                if match := _TAKEN.search(line):
                    taken = (match[2], match[1])
                elif taken and (match := _FINISHED.search(line)):
                    taken = None if match[1] == taken[0] else taken
        if taken is None:
            return False
        since = datetime.now(UTC) - _START_LIMIT
        return taken[1] >= f"{since:%Y-%m-%d %H:%M:%S}"

    def _freeze(self, listeners: list[int]) -> bool:
        """Freeze the listener and look again; a job taken in between lets it go on."""
        # In a session of its own, because the caller's connection ends before the container stops.
        thaw = subprocess.Popen(
            [
                "sh",
                "-c",
                f"sleep {self._thaw}; kill -CONT {' '.join(map(str, listeners))}",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self._signal(listeners, signal.SIGSTOP)
        time.sleep(self._settle)
        if not self._has_job():
            return True
        thaw.kill()
        thaw.wait()
        self._signal(listeners, signal.SIGCONT)
        return False

    @staticmethod
    def _signal(pids: list[int], number: signal.Signals) -> None:
        for pid in pids:
            try:
                os.kill(pid, number)
            except ProcessLookupError:
                continue


def drain_then_stop(container: str, wait_seconds: int, busy_exit: int) -> str:
    """Host shell lines: drain the container's runner and stop it, or leave it running and exit ``busy_exit``.

    ``container`` is a shell word. The stop has no grace: a grace is time for the listener to take a job. A runner with
    no listener and no worker has no job either, so it is stopped too; any answer but these two leaves it running.
    """
    source = Path(__file__).read_text(encoding="utf-8")
    return (
        "drained=0\n"
        f"docker exec -i {container} python3 -I - {wait_seconds} <<'ONEX_RUNNER_DRAIN' || drained=$?\n"
        f"{source}ONEX_RUNNER_DRAIN\n"
        f'case "$drained" in {HELD}|{NO_LISTENER}) ;; *) exit {busy_exit} ;; esac\n'
        f"docker stop -t 0 {container}"
    )


def main(argv: list[str]) -> int:
    """``<wait seconds> [runner folder]``; the folder is the one of the container's ``runner`` user by default."""
    home = argv[2] if argv[2:] else f"{pwd.getpwnam('runner').pw_dir}/actions-runner"
    return RunnerDrain(Path(home)).hold(float(argv[1]))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
