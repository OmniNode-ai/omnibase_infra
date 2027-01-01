# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19998: ``deploy-runners.sh --host`` stands a pool up from the operator's environment and token file.

Two inputs the settings store and ``gh`` used to supply are taken from the installer's own environment when the store
cannot be read: the merge-queue runner group (``MQ_RUNNER_GROUP``) and the org URL (``GITHUB_ORG_URL``) reach every remote
command, and the registration token comes from the file ``REG_TOKEN_FILE`` or ``--token-file`` names instead of a
``gh`` mint. The run is the real script (not ``--dry-run``, which prints neither the remote prefix nor mints a token)
with ``ssh``, ``rsync``, ``gh``, ``uv`` and ``docker`` stubs that record what they were given.
"""

from __future__ import annotations

import os
import re
import stat
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from omnibase_infra.models.model_runner_lab_host_table_policy import (
    ModelRunnerLabHostTablePolicy,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "deploy-runners.sh"
POLICY = ModelRunnerLabHostTablePolicy()
HOST = "h051"
POOL = "hp051-ci-mq-runner"  # a merge-queue pool with no slice unit of its own
RUNNER = f"{POOL}-1"
GROUP = "private-queue-group"
ORG = "https://example.invalid/an-org"
FILE_TOKEN = "token-from-the-file-0123456789"
MINTED_TOKEN = "token-minted-by-gh-9876543210"

TOOLS = {
    # The remote home read answers a path; every other call is recorded with the token it received on stdin.
    "ssh": """\
        { printf 'CALL:'; printf ' [%s]' "$@"; printf '\\n'; } >> "${FAKE_LOG_DIR}/ssh.log"
        case "$*" in *'printf %s "$HOME"'*) printf /home/stub; exit 0 ;; esac
        cat >> "${FAKE_LOG_DIR}/ssh_stdin.log"
        """,
    "rsync": "true",
    # The installer pipes jq into uv; a stub that never reads stdin makes jq die of SIGPIPE under pipefail.
    # OMN-26093: the runner count is asked of the node, so that one module runs for real.
    "uv": """\
        case "$*" in *runtime_runner_jobs_at_once*) shift 4; shift; exec "${NODE_PYTHON}" "$@" ;; esac
        cat > /dev/null
        """,
    # The registry read answers "no runner" once, then "online", so the stand-up creates the runner and then ends.
    "gh": """\
        case "$*" in
          *registration-token*) echo "${MINTED_TOKEN}"; echo mint >> "${FAKE_LOG_DIR}/gh_mint.log" ;;
          *)
            n=$(cat "${FAKE_LOG_DIR}/gh_reads" 2>/dev/null || echo 0); echo $((n + 1)) > "${FAKE_LOG_DIR}/gh_reads"
            if [ "$n" -eq 0 ]; then echo '{"runners":[]}'
            else echo '{"runners":[{"name":"'"${RUNNER}"'","status":"online"}]}'; fi ;;
        esac
        """,
}


@pytest.fixture
def stub_bin(tmp_path: Path) -> Path:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for tool, body in TOOLS.items():
        path = bindir / tool
        path.write_text(
            "#!/usr/bin/env bash\n" + textwrap.dedent(body) + "\nexit 0\n",
            encoding="utf-8",
        )
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return bindir


def _run(
    stub_bin: Path, tmp_path: Path, args: list[str], extra_env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"MQ_RUNNER_GROUP", "GITHUB_ORG_URL", "REG_TOKEN_FILE"}
    }
    env["PATH"] = f"{stub_bin}:{env.get('PATH', '')}"
    env["FAKE_LOG_DIR"] = str(tmp_path)
    env["MINTED_TOKEN"] = MINTED_TOKEN
    env["RUNNER"] = RUNNER
    env["NODE_PYTHON"] = sys.executable
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env.update(extra_env)
    return subprocess.run(
        [
            "bash",
            str(SCRIPT),
            f"--host={HOST}",
            f"--pool={POOL}",
            "--limit=1",
            "--skip-build",
            *args,
        ],
        cwd=REPO_ROOT,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


def _token_file(tmp_path: Path) -> Path:
    path = tmp_path / "reg-token"
    path.write_text(FILE_TOKEN + "\n", encoding="utf-8")
    path.chmod(0o600)
    return path


def _read(tmp_path: Path, name: str) -> str:
    path = tmp_path / name
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _compose_calls(tmp_path: Path) -> list[str]:
    return [
        call
        for call in _read(tmp_path, "ssh.log").split("CALL:")
        if "docker compose" in call and "up -d" in call
    ]


def test_the_group_and_org_url_in_the_environment_lead_the_compose_command(
    stub_bin: Path, tmp_path: Path
) -> None:
    result = _run(
        stub_bin,
        tmp_path,
        [],
        {"MQ_RUNNER_GROUP": GROUP, "GITHUB_ORG_URL": ORG},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    (call,) = _compose_calls(tmp_path)
    exports = f"export MQ_RUNNER_GROUP={GROUP}; export GITHUB_ORG_URL={ORG}; "
    assert exports in call
    assert call.index(exports) < call.index("runtime_host_store_env.py")


def test_nothing_is_exported_and_nothing_is_defaulted_when_the_environment_sets_neither(
    stub_bin: Path, tmp_path: Path
) -> None:
    result = _run(stub_bin, tmp_path, [], {})
    assert result.returncode == 0, result.stdout + result.stderr
    (call,) = _compose_calls(
        tmp_path
    )  # the control: the same call exists, without the words
    assert "export MQ_RUNNER_GROUP=" not in call
    assert "export GITHUB_ORG_URL=" not in call


def test_a_value_with_a_quote_stays_one_shell_word(
    stub_bin: Path, tmp_path: Path
) -> None:
    value = "it's; touch /x"
    result = _run(stub_bin, tmp_path, [], {"MQ_RUNNER_GROUP": value})
    assert result.returncode == 0, result.stdout + result.stderr
    (call,) = _compose_calls(tmp_path)
    words = call.split("export MQ_RUNNER_GROUP=", 1)[1].split("; ", 1)[0]
    # The remote shell reads the exported text back as the one value, not as a second command.
    read_back = subprocess.run(
        ["bash", "-c", f'export MQ_RUNNER_GROUP={words}; printf %s "$MQ_RUNNER_GROUP"'],
        capture_output=True,
        text=True,
        check=True,
    )
    assert read_back.stdout == value


def test_the_names_the_script_forwards_are_the_policys() -> None:
    found = re.search(
        r"^fwd=\"\"; for fwd_name in (?P<names>[A-Z_ ]+); do",
        SCRIPT.read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    assert found is not None
    assert tuple(found["names"].split()) == POLICY.forwarded_setting_names


def test_reg_token_file_is_the_token_the_host_receives_and_gh_mints_none(
    stub_bin: Path, tmp_path: Path
) -> None:
    result = _run(
        stub_bin, tmp_path, [], {"REG_TOKEN_FILE": str(_token_file(tmp_path))}
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert _read(tmp_path, "ssh_stdin.log") == FILE_TOKEN
    assert _read(tmp_path, "gh_mint.log") == ""
    assert FILE_TOKEN not in _read(tmp_path, "ssh.log") + result.stdout + result.stderr


def test_the_token_file_flag_is_the_same_input(stub_bin: Path, tmp_path: Path) -> None:
    result = _run(stub_bin, tmp_path, [f"--token-file={_token_file(tmp_path)}"], {})
    assert result.returncode == 0, result.stdout + result.stderr
    assert _read(tmp_path, "ssh_stdin.log") == FILE_TOKEN
    assert _read(tmp_path, "gh_mint.log") == ""


def test_without_a_token_file_the_token_is_still_minted_through_gh(
    stub_bin: Path, tmp_path: Path
) -> None:
    """Failing control for the two tests above: the mint is what the token file replaces."""
    result = _run(stub_bin, tmp_path, [], {})
    assert result.returncode == 0, result.stdout + result.stderr
    assert _read(tmp_path, "ssh_stdin.log") == MINTED_TOKEN
    assert _read(tmp_path, "gh_mint.log") != ""


def test_a_missing_reg_token_file_refuses_before_any_compose_command(
    stub_bin: Path, tmp_path: Path
) -> None:
    result = _run(stub_bin, tmp_path, [], {"REG_TOKEN_FILE": str(tmp_path / "absent")})
    assert result.returncode != 0
    assert "does not exist" in result.stderr
    assert _compose_calls(tmp_path) == []
