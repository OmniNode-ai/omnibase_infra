# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28190: no runner registers in a group that is public, missing or unreadable.

The installer and its node run for real; ssh, gh, docker and rsync are recording
stand-ins, so no runner is registered and no live group is read.
"""

from __future__ import annotations

import json
import re
import sys
import textwrap
from pathlib import Path

import pytest

from omnibase_infra.models.model_deploy_runners_request import (
    ModelDeployRunnersRequest,
)
from tests.ci.test_deploy_runners_registration_preflight import (
    ROOT,
    boundary,
    run_roll,
)

__all__ = ["boundary"]

pytestmark = pytest.mark.unit

_SSH = r"""
import json, os, sys
from pathlib import Path
root = Path(os.environ["RUNNER_TEST_ROOT"])
command = sys.argv[-1]
if "--force-recreate" in command:
    sys.stdin.read()
    (root / "recreated").write_text(command)
elif "--format json" in command:
    sys.stdin.read()
    print(json.dumps({"services": {"omninode-runner-2": {"environment": {
        "RUNNER_TOKEN": "preflight", "RUNNER_GROUP": "fake-group"}}}}))
elif "systemctl show" in command:
    print(os.environ["RUNNER_TEST_SLICE"])
elif " config " in command:
    print("    RUNNER_LABELS: test-label\n    GITHUB_ORG_URL: https://github.com/FakeOrg")
elif "docker inspect" in command:
    print("true")
elif "docker top" in command:
    print("0")
elif "status=dead" not in command and "docker ps" in command:
    print("omninode-runner-2 running")
"""

_GH = r"""
import json, os, sys
if "runner-groups" in sys.argv[-1]:
    case = os.environ["RUNNER_TEST_GROUP"]
    if case == "unreadable":
        sys.exit(1)
    name = "another-group" if case == "missing" else "fake-group"
    print(json.dumps([{"runner_groups": [
        {"name": name, "allows_public_repositories": case == "public"}]}]))
else:
    print(json.dumps({"runners": [
        {"name": "omninode-runner-2", "status": "online", "busy": False}]}))
"""


def _install(root: Path, env: dict[str, str]) -> None:
    programs = {
        "ssh": _SSH,
        "gh": _GH,
        # `uv run --frozen --project <root> python ...` runs this interpreter.
        "uv": "import os, sys\nos.execv(sys.executable, [sys.executable, *sys.argv[6:]])\n",
    }
    for name, body in programs.items():
        program = root / "bin" / name
        program.write_text(f"#!{sys.executable}\n" + textwrap.dedent(body).lstrip())
        program.chmod(0o755)
    (root / "repo" / "src").symlink_to(ROOT / "src")
    # The uv stand-in runs this checkout even when the project isn't installed.
    env["PYTHONPATH"] = str(ROOT / "src")


@pytest.mark.parametrize(
    ("case", "refusal"),
    [
        ("public", "RUNNER-GROUP-PUBLIC"),
        ("missing", "RUNNER-GROUP-MISSING"),
        ("unreadable", "RUNNER-GROUP-UNREAD"),
    ],
)
def test_runner_group_private_refuses_before_registration(
    boundary: tuple[dict[str, str], Path], case: str, refusal: str
) -> None:
    env, root = boundary
    _install(root, env)
    env["RUNNER_TEST_GROUP"] = case
    env["DEPLOY_RUNNER_TOKEN"] = "test-registration-handle"
    # The installer starts the real node; a loaded host needs more than 30 s.
    result = run_roll(env, timeout=180)
    assert result.returncode != 0, result.stdout
    assert not (root / "recreated").exists(), result.stdout
    assert refusal in result.stdout + result.stderr, result.stderr


def test_runner_group_private_group_registers(
    boundary: tuple[dict[str, str], Path],
) -> None:
    env, root = boundary
    _install(root, env)
    env["RUNNER_TEST_GROUP"] = "private"
    env["DEPLOY_RUNNER_TOKEN"] = "test-registration-handle"
    # The installer starts the real node; a loaded host needs more than 30 s.
    result = run_roll(env, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (root / "recreated").exists()
    assert "RUNNER-GROUP-" not in result.stdout + result.stderr


def test_runner_group_private_check_precedes_every_registration() -> None:
    """The primary modes and the image roll call the check; the other two paths call the node."""
    script = (ROOT / "scripts/deploy-runners.sh").read_text()
    main = script.split("\nmain() {", 1)[1]
    check = main.index(
        '|| ensure_runner_tmp_dirs >&2 || err "runner group check',
        main.index('"${SOFT_DEPLOY}" || "${DRY_RUN}"'),
    )
    for mode in ("add_services_deploy ||", "rolling_deploy\n", "deploy_with_retry\n"):
        assert check < main.index(f"        {mode}"), mode
    assert (
        'SECONDARY_HOST=false ensure_runner_tmp_dirs >&2 || err "runner group check'
        in main
    )
    for function in ("secondary_deploy", "relabel_roll"):
        body = script.split(f"\n{function}() {{", 1)[1].split("\n}\n", 1)[0]
        assert "    ensure_runner_tmp_dirs\n" in body
    assert ".group_check = (.artifacts_only | not)" in script


@pytest.mark.parametrize(
    "path",
    sorted((ROOT / "docker").glob("docker-compose.runners*.yml")),
    ids=lambda path: path.name,
)
def test_runner_group_private_render_needs_only_the_group_lines(path: Path) -> None:
    """The primary file requires variables no preparation step holds; none may reach the render."""
    # Imported here so the refusal tests above still run against a tree without this model.
    from omnibase_infra.models.model_runner_group_policy import ModelRunnerGroupPolicy

    document = ModelRunnerGroupPolicy().group_document(path.read_text())
    named = set(re.findall(r"\$\{([A-Z0-9_]+)", document))
    assert named <= {"MQ_RUNNER_GROUP", "GITHUB_ORG_URL"}, named
    assert json.loads(document)["services"]


def test_runner_group_private_check_runs_for_a_primary_host_with_no_general_pool() -> (
    None
):
    """The primary host declares expected_count 0; only a secondary preparation needs one."""
    fields = {
        "host": "h",
        "host_dir": "/d",
        "compose_file": "c",
        "prefix": "p",
        "count": 0,
    }
    assert (
        ModelDeployRunnersRequest(**fields, secondary=False, group_check=True).count
        == 0
    )
    with pytest.raises(ValueError, match="count >= 1"):
        ModelDeployRunnersRequest(**fields, secondary=True)
