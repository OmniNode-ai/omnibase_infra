# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28182: hold a CI runner at a moment when it has no job, so that stopping it kills none.

A check and a stop are not enough. On 2026-12-22 a runner that read idle was stopped with a 30 second grace: the signal
reaches the container's start script only, the listener below it took a job one second later, and the job was killed with
the container. The drain waits for a moment with no job, freezes the listener there and looks again. A frozen listener
takes no job, so the caller stops the container with no grace.
"""

from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field


class ModelRunnerDrainPolicy(BaseModel):
    """How a runner is drained and stopped; the roll and the retire of a pool both stop a runner with these lines."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: How long to wait for the gap after a running job; 0 takes only a runner that has no job now.
    wait_seconds: int = Field(default=0, ge=0, le=3600)

    HELD: ClassVar[int] = 0
    BUSY: ClassVar[int] = 42
    NO_LISTENER: ClassVar[int] = 43

    #: Runs in the runner's container, sent to its Python over ``docker exec``, so it is standard library only and works
    #: for a container of any age. ``<wait seconds> [runner folder] [settle seconds] [thaw seconds]``.
    PROGRAM: ClassVar[str] = r'''
import os, pwd, re, signal, subprocess, sys, time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HELD, BUSY, NO_LISTENER = 0, 42, 43
TAKEN = re.compile(r"^\[(\S+ \S+?)Z .*Acknowledging runner request '([0-9a-f-]+)'")
FINISHED = re.compile(r"finish job request for job ([0-9a-f-]+)")
TAIL_BYTES = 1 << 20

wait = float(sys.argv[1])
home = Path(sys.argv[2] if sys.argv[2:] else pwd.getpwnam("runner").pw_dir + "/actions-runner")
settle = float(sys.argv[3]) if sys.argv[3:] else 0.2
thaw_after = float(sys.argv[4]) if sys.argv[4:] else 60.0


def pids(program):
    """The processes of this runner folder's program; the pattern is anchored to the folder."""
    pattern = f"{home}/bin/{program}".replace(".", r"\.")
    found = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True)
    return [int(pid) for pid in found.stdout.split()]


def has_job():
    """True while a worker runs, or from the acknowledgement of a job until its worker exists."""
    if pids("Runner.Worker"):
        return True
    taken = None
    for log in sorted((home / "_diag").glob("Runner_*.log"))[-2:]:
        with log.open("rb") as handle:
            handle.seek(max(0, log.stat().st_size - TAIL_BYTES))
            lines = handle.read().decode("utf-8", "replace").splitlines()
        for line in lines:
            if match := TAKEN.search(line):
                taken = (match[2], match[1])
            elif taken and (match := FINISHED.search(line)):
                taken = None if match[1] == taken[0] else taken
    # An acknowledged job that GitHub then gave to another runner never gets a finish line (3 in 1000 on 2026-12-22);
    # a taken job has its worker about a second after the acknowledgement.
    since = datetime.now(timezone.utc) - timedelta(seconds=120)
    return taken is not None and taken[1] >= f"{since:%Y-%m-%d %H:%M:%S}"


def send(listeners, number):
    for pid in listeners:
        try:
            os.kill(pid, number)
        except ProcessLookupError:
            pass


def freeze(listeners):
    """Freeze the listener and look again; a job taken in between lets it go on."""
    # If the caller dies before it stops the container, the listener goes on by itself.
    again = f"sleep {thaw_after}; kill -CONT " + " ".join(map(str, listeners))
    null = subprocess.DEVNULL
    thaw = subprocess.Popen(["sh", "-c", again], stdin=null, stdout=null, stderr=null, start_new_session=True)
    send(listeners, signal.SIGSTOP)
    time.sleep(settle)
    if not has_job():
        return True
    thaw.kill()
    thaw.wait()
    send(listeners, signal.SIGCONT)
    return False


deadline = time.monotonic() + wait
while True:
    listeners = pids("Runner.Listener")
    if not listeners and not pids("Runner.Worker"):
        sys.exit(NO_LISTENER)
    if not has_job() and freeze(listeners):
        sys.exit(HELD)
    if time.monotonic() >= deadline:
        sys.exit(BUSY)
    time.sleep(0.2)
'''

    def drain_then_stop(self, container: str, busy_exit: int) -> str:
        """Host shell lines: drain the container's runner and stop it, or leave it running and exit ``busy_exit``.

        ``container`` is a shell word. The stop has no grace: a grace is time for the listener to take a job. A runner
        with no listener and no worker has no job either, so it is stopped too; any answer but these two leaves it running.
        """
        return (
            "drained=0\n"
            f"docker exec -i {container} python3 -I - {self.wait_seconds} <<'ONEX_RUNNER_DRAIN' || drained=$?"
            f"{self.PROGRAM}ONEX_RUNNER_DRAIN\n"
            f'case "$drained" in {self.HELD}|{self.NO_LISTENER}) ;; *) exit {busy_exit} ;; esac\n'
            f"docker stop -t 0 {container}"
        )


__all__ = ["ModelRunnerDrainPolicy"]
