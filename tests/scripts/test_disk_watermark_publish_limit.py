# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Every publish step of the disk watermark script is time-limited (OMN-26097 AC8).

A publisher that never returns left ``onex-disk-gc.service`` in ``activating``,
so no later cleanup pass or disk alarm ran. Each case runs a copy of the script
with the declared limit shortened, against stub ``df``, ``rpk`` and ``curl``.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import signal
import subprocess
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_SCRIPTS = _REPO / "scripts"
_UNIT = _REPO / "deploy" / "disk-gc" / "onex-disk-gc.service"
_COPIED = (
    "disk-watermark-check.sh",
    "disk-watermark-thresholds.json",
    "disk_watermark_thresholds.py",
    "disk_watermark_event.py",
)
_HANG = "exec sleep 600"
_CRITICAL_EXIT = 20
_DF = """cat <<'EOF'
Filesystem     1024-blocks      Used Available Capacity Mounted on
/dev/sda1       1900000000 1890000000  10000000  99% /data
EOF"""


def _stub(bin_dir: Path, name: str, body: str) -> None:
    path = bin_dir / name
    path.write_text(f"#!/usr/bin/env bash\n{body}\n")
    path.chmod(0o755)


def _run(
    tmp_path: Path, *, stubs: dict[str, str], env_extra: dict[str, str]
) -> tuple[int, str]:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in _COPIED:
        shutil.copy(_SCRIPTS / name, scripts / name)
    script = scripts / "disk-watermark-check.sh"
    text = script.read_text()
    text = re.sub(r"(?m)^PUBLISH_TIME_LIMIT_S=\d+$", "PUBLISH_TIME_LIMIT_S=2", text)
    script.write_text(text)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in {"df": _DF, **stubs}.items():
        _stub(bin_dir, name, body)

    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("KAFKA_", "DEV_KAFKA_", "RPK_", "ONEX_BUS_"))
    }
    env.update(PATH=f"{bin_dir}:{env['PATH']}", HOME=str(tmp_path), **env_extra)
    # A new session so a script that hangs is killed with every child it started.
    proc = subprocess.Popen(
        ["bash", str(script), "--mount", str(tmp_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        output, _ = proc.communicate(timeout=25)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        output, _ = proc.communicate()
        pytest.fail(f"the publish step never ended:\n{output}")
    return proc.returncode, output


@pytest.mark.unit
@pytest.mark.parametrize(
    "rpk",
    [_HANG, "trap '' TERM\n" + _HANG],
    ids=["hangs", "ignores-term"],
)
def test_rpk_publish_that_never_returns_is_a_failed_publish(
    tmp_path: Path, rpk: str
) -> None:
    code, output = _run(
        tmp_path,
        stubs={"rpk": rpk},
        env_extra={"KAFKA_BOOTSTRAP_SERVERS": "broker.invalid:9092"},
    )
    assert code == _CRITICAL_EXIT, output
    assert "FAILED to publish via rpk" in output
    assert "2s limit exceeded" in output
    assert "published critical event" not in output


@pytest.mark.unit
def test_rpk_timeout_falls_through_to_the_http_publish(tmp_path: Path) -> None:
    code, output = _run(
        tmp_path,
        stubs={"rpk": _HANG, "curl": "printf 200"},
        env_extra={
            "KAFKA_BOOTSTRAP_SERVERS": "broker.invalid:9092",
            "ONEX_BUS_PUBLISH_URL": "http://publish.invalid/api/events",
        },
    )
    assert code == _CRITICAL_EXIT, output
    assert "published critical event" in output
    assert "via HTTP" in output


@pytest.mark.unit
@pytest.mark.parametrize(
    ("curl", "expected"),
    [(_HANG, "exit=124"), ("exit 7", "exit=7")],
    ids=["hangs", "errors"],
)
def test_http_publish_that_does_not_complete_is_a_failed_publish(
    tmp_path: Path, curl: str, expected: str
) -> None:
    code, output = _run(
        tmp_path,
        stubs={"curl": curl},
        env_extra={"ONEX_BUS_PUBLISH_URL": "http://publish.invalid/api/events"},
    )
    assert code == _CRITICAL_EXIT, output
    assert "FAILED to publish via HTTP" in output
    assert expected in output


@pytest.mark.unit
@pytest.mark.parametrize(
    "login",
    [("stub-user", "stub-value", "SCRAM-SHA-256"), ("unset", "unset", "unset")],
    ids=["named", "absent"],
)
def test_unit_passes_the_broker_login_to_the_script_by_environment(
    tmp_path: Path, login: tuple[str, str, str]
) -> None:
    lines = [
        line.removeprefix("ExecStart=-")
        for line in _UNIT.read_text().splitlines()
        if line.startswith("ExecStart=") and "disk-watermark-check.sh" in line
    ]
    assert len(lines) == 2
    scripts = tmp_path / "omnibase_infra" / "scripts"
    scripts.mkdir(parents=True)
    _stub(
        scripts,
        "disk-watermark-check.sh",
        'printf "%s|%s|%s" "${RPK_USER-unset}" "${RPK_PASS-unset}" '
        '"${RPK_SASL_MECHANISM-unset}"',
    )
    env = {"PATH": os.environ["PATH"], "OMNI_HOME": str(tmp_path)}
    if login[0] != "unset":
        env["DEV_KAFKA_SASL_USERNAME"], env["DEV_KAFKA_SASL_PASSWORD"] = login[:2]
    for line in lines:
        # systemd fills `${OMNI_HOME}` itself and reads `$$` as a literal `$`.
        line = line.replace("${OMNI_HOME}", str(tmp_path)).replace("$$", "$")
        argv = shlex.split(line)
        out = subprocess.run(
            argv, env=env, capture_output=True, text=True, timeout=25, check=True
        ).stdout
        assert tuple(out.split("|")) == login


@pytest.mark.unit
def test_declared_limits_on_the_script_and_the_unit() -> None:
    script = (_SCRIPTS / "disk-watermark-check.sh").read_text()
    assert re.search(r"(?m)^PUBLISH_TIME_LIMIT_S=30$", script)
    # A oneshot unit has no start limit unless it declares one.
    assert re.search(r"(?m)^TimeoutStartSec=45min$", _UNIT.read_text())
