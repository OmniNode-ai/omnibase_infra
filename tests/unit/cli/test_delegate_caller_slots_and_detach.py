# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One caller lane's runs in flight are bounded, and a run can be detached (OMN-20288).

* a lane has at most the stored number of runs published and unanswered on one
  host; the others wait before they publish -> :class:`TestCallerBound`
* a killed holder frees its slot -> :class:`TestSlotFreedByAKill`
* ``--detach`` outlives the caller and ``--read-run`` replays the finished run
  -> :class:`TestDetachAndReadRun`
"""

from __future__ import annotations

import multiprocessing
import os
import signal
import subprocess
import sys
import time
import types
import uuid
from multiprocessing.synchronize import Event
from pathlib import Path

import pytest
from click.testing import CliRunner

from omnibase_infra.cli import cli_delegate
from omnibase_infra.cli.cli_delegate import delegate_command, run_delegate
from omnibase_infra.cli.model_delegate_caller import ModelDelegateCaller
from omnibase_infra.cli.model_delegate_locus_decision import (
    ModelDelegateLocusDecision,
)
from omnibase_infra.enums.enum_delegate_locus import EnumDelegateLocus
from omnibase_infra.handlers import store_delegate_run_control as run_control
from tests.helpers.cli_registry_stand_in import (
    install_stand_in_registry,
    wiring_authority,
)

pytestmark = pytest.mark.unit

_FORK = multiprocessing.get_context("fork")
_WAIT_S = 20.0


def _store_bound(monkeypatch: pytest.MonkeyPatch, bound: int | None) -> None:
    """Stand in for omnimarket's stored-number reader."""
    reader = types.ModuleType(run_control.BOUND_READER_MODULE)
    monkeypatch.setattr(
        reader, "read_caller_runs_in_flight", lambda: bound, raising=False
    )
    monkeypatch.setitem(sys.modules, run_control.BOUND_READER_MODULE, reader)


def _stub_bus(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    locus: EnumDelegateLocus = EnumDelegateLocus.DEPLOYED_LANE,
) -> None:
    monkeypatch.setattr(
        cli_delegate,
        "_resolve_packaged_contract",
        lambda _name: tmp_path / "contract.yaml",
    )
    install_stand_in_registry(monkeypatch, wiring_authority())
    decision = ModelDelegateLocusDecision(
        locus=locus,
        resolved_from="test",
        orchestrator_contract=str(tmp_path / "contract.yaml"),
        orchestrator_distribution="stub 0 (test)",
        command_topic="stub.command",
        broker="broker.example:19092",
        lane_consumer_groups=("stub",),
    )
    monkeypatch.setattr(
        cli_delegate, "resolve_delegate_locus", lambda **_kwargs: decision
    )


def _call(tmp_path: Path, lane: str | None = "lane-a") -> int:
    return run_delegate(
        prompt="research the routing architecture",
        task_type=None,
        max_tokens=None,
        bus="kafka",
        kafka_bootstrap="broker.example:19092",
        state_root=tmp_path / "state",
        timeout=30,
        verbose=False,
        emit_socket=tmp_path / "no-daemon.sock",
        caller=ModelDelegateCaller(lane=lane, lane_source="flag"),
    )


def _publishing_bus(
    monkeypatch: pytest.MonkeyPatch, published: Event, answer: Event
) -> None:
    """A bus that records the publish and answers only when told to."""

    def _publish_and_wait(**_kwargs: object) -> int:
        published.set()
        answer.wait(_WAIT_S)
        return 0

    monkeypatch.setattr(cli_delegate, "run_receipt_mode", _publish_and_wait)


class TestCallerBound:
    def test_the_third_caller_publishes_only_after_one_of_two_ends(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _stub_bus(monkeypatch, tmp_path)
        _store_bound(monkeypatch, 2)
        published = [_FORK.Event() for _ in range(3)]
        answer = [_FORK.Event() for _ in range(3)]
        stderr_log = tmp_path / "third.stderr"

        def _caller(index: int) -> None:
            _publishing_bus(monkeypatch, published[index], answer[index])
            if index == 2:
                sys.stderr = stderr_log.open("w", buffering=1, encoding="utf-8")
            _call(tmp_path)

        callers = [_FORK.Process(target=_caller, args=(i,)) for i in range(3)]
        try:
            for index in (0, 1):
                callers[index].start()
                assert published[index].wait(_WAIT_S)
            callers[2].start()
            assert not published[2].wait(2.0), "published with both slots held"
            waiting = stderr_log.read_text(encoding="utf-8")
            assert waiting.count("nothing was sent yet") == 1
            assert "2 runs" in waiting

            answer[0].set()
            assert published[2].wait(_WAIT_S), "did not publish after one ended"
        finally:
            for event in answer:
                event.set()
            for caller in callers:
                if caller.pid is not None:
                    caller.join(_WAIT_S)
                    caller.kill()

    @pytest.mark.parametrize(
        ("bound", "lane", "locus"),
        [
            (None, "lane-a", EnumDelegateLocus.DEPLOYED_LANE),
            (1, None, EnumDelegateLocus.DEPLOYED_LANE),
            (1, "unattributed:host", EnumDelegateLocus.DEPLOYED_LANE),
            (1, "lane-a", EnumDelegateLocus.IN_PROCESS),
        ],
        ids=["no-stored-number", "no-lane", "unattributed", "in-process"],
    )
    def test_runs_the_bound_does_not_cover_take_no_slot(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        bound: int | None,
        lane: str | None,
        locus: EnumDelegateLocus,
    ) -> None:
        _stub_bus(monkeypatch, tmp_path, locus=locus)
        _store_bound(monkeypatch, bound)
        monkeypatch.setattr(cli_delegate, "run_receipt_mode", lambda **_k: 0)

        _call(tmp_path, lane)

        assert not (tmp_path / "state" / run_control.SLOTS_DIRNAME).exists()

    def test_an_install_without_the_reader_has_no_bound(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, run_control.BOUND_READER_MODULE, None)

        assert run_control.read_caller_bound() is None

    def test_a_covered_run_takes_a_slot(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _stub_bus(monkeypatch, tmp_path)
        _store_bound(monkeypatch, 1)
        monkeypatch.setattr(cli_delegate, "run_receipt_mode", lambda **_k: 0)

        _call(tmp_path)

        assert (tmp_path / "state" / run_control.SLOTS_DIRNAME / "lane-a").is_dir()


def _hold_until_killed(state_root: Path, held: Event) -> None:
    with run_control.caller_slot(state_root, "lane-a", 1):
        held.set()
        time.sleep(60)


class TestSlotFreedByAKill:
    def test_a_sigkilled_holder_leaves_no_slot_taken(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        held = _FORK.Event()
        holder = _FORK.Process(target=_hold_until_killed, args=(tmp_path, held))
        holder.start()
        assert held.wait(_WAIT_S)
        assert holder.pid is not None

        os.kill(holder.pid, signal.SIGKILL)
        holder.join(_WAIT_S)
        with run_control.caller_slot(tmp_path, "lane-a", 1):
            pass

        assert "nothing was sent" not in capsys.readouterr().err


class TestDetachAndReadRun:
    def test_read_run_is_75_while_running_and_the_finished_output_after(
        self, tmp_path: Path, capfd: pytest.CaptureFixture[str]
    ) -> None:
        run_id = str(uuid.uuid4())
        release = tmp_path / "release"
        script = (
            "import pathlib, sys, time\n"
            f"while not pathlib.Path({str(release)!r}).exists(): time.sleep(0.05)\n"
            "print('ANSWER'); print('one line', file=sys.stderr); sys.exit(3)\n"
        )
        run_control.start_detached(
            tmp_path, run_id, [sys.executable, "-c", script], None
        )

        assert run_control.read_detached(tmp_path, run_id, 0) == 75
        early = capfd.readouterr()
        assert early.out == ""
        assert "still running" in early.err

        release.touch()
        assert run_control.read_detached(tmp_path, run_id, _WAIT_S) == 3
        finished = capfd.readouterr()
        assert finished.out == "ANSWER\n"
        assert finished.err == "one line\n"

    def test_the_run_survives_the_kill_of_its_callers_process_group(
        self, tmp_path: Path, capfd: pytest.CaptureFixture[str]
    ) -> None:
        run_id = str(uuid.uuid4())
        caller = (
            "import sys, time\n"
            "from pathlib import Path\n"
            "from omnibase_infra.handlers.store_delegate_run_control import "
            "start_detached\n"
            f"start_detached(Path({str(tmp_path)!r}), {run_id!r}, "
            "[sys.executable, '-c', 'import time; time.sleep(2); print(\"DONE\")'], "
            "None)\n"
            "print('started', flush=True)\n"
            "time.sleep(60)\n"
        )
        with subprocess.Popen(
            [sys.executable, "-c", caller],
            stdout=subprocess.PIPE,
            text=True,
            start_new_session=True,
        ) as process:
            assert process.stdout is not None
            assert process.stdout.readline().strip() == "started"
            os.killpg(process.pid, signal.SIGKILL)

        assert run_control.read_detached(tmp_path, run_id, _WAIT_S) == 0
        assert capfd.readouterr().out == "DONE\n"

    def test_read_run_of_an_unknown_run_fails(self, tmp_path: Path) -> None:
        assert run_control.read_detached(tmp_path, str(uuid.uuid4()), 0) == 1

    def test_detach_prints_the_run_id_and_read_run_replays_the_command(
        self, tmp_path: Path
    ) -> None:
        state_root = str(tmp_path / "state")
        runner = CliRunner()

        started = runner.invoke(
            delegate_command,
            ["--detach", "--no-such-option", "--state-root", state_root],
        )
        assert started.exit_code == 2, "an argument error is refused at once"

        started = runner.invoke(
            delegate_command,
            ["say hello", "--detach", "--state-root", state_root, "--bus", "inmemory"],
        )
        assert started.exit_code == 0, started.output
        run_id = started.stdout.strip()
        assert str(uuid.UUID(run_id)) == run_id

        read = subprocess.run(
            [
                sys.executable,
                "-c",
                "from omnibase_infra.cli.cli_delegate import delegate_command; "
                "delegate_command()",
                "--read-run",
                run_id,
                "--wait",
                "60",
                "--state-root",
                state_root,
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=90,
        )
        run_dir = tmp_path / "state" / "runs" / run_id
        # The detached command ran under the id the caller was given.
        assert (run_dir / "receipt.json").is_file()
        assert read.returncode == int(
            (run_dir / run_control.EXIT_FILE).read_text(encoding="utf-8")
        )
        assert read.stderr == (run_dir / run_control.STDERR_FILE).read_text(
            encoding="utf-8"
        )

    def test_the_help_says_when_to_detach(self) -> None:
        text = " ".join(CliRunner().invoke(delegate_command, ["--help"]).output.split())

        assert "use --detach and read the answer with --read-run" in text
