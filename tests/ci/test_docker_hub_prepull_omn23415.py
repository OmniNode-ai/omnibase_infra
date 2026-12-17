# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-23415: the Tests split pre-pulls the images its unit tests run.

On 2026-12-16 the required ``Test-Failure Ratchet Gate`` was red on
omnibase_infra#6764 and #6765 (job 153769920192 and job 153770780483). The
gate only reports the failures of the split jobs: in those, 6 and 28 cases
called ``docker run`` on a hosted runner and Docker Hub answered the anonymous
pull with ``toomanyrequests: too many failed login attempts for username or IP
address`` (``docker`` exit 125). The tests pull ``alpine:3`` and the
digest-pinned nginx image of ``docker/docker-compose.factory-floor-web.yml``
at test time, so each pull was a test failure and the gate's empty baseline
turned every one into a new failure cluster.

The fix is a step before pytest that points the daemon at Google's Docker Hub
mirror and pulls both images with a bounded retry. These tests hold that step
to the images the tests pull, and execute its script against a fake ``docker``
so a failed pull, a flaky pull and a clean pull are each observed.
"""

from __future__ import annotations

import json
import os
import re
import stat
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
CI_WORKFLOW = REPO_ROOT / ".github/workflows/ci.yml"
FACTORY_FLOOR_COMPOSE = REPO_ROOT / "docker/docker-compose.factory-floor-web.yml"
DEPLOY_RUNNERS_TESTS = sorted(
    (REPO_ROOT / "tests/unit/scripts").glob("test_deploy_runners_*.py")
)
STEP_MARKER = "(OMN-23415)"

FAKE_DOCKER = """#!/usr/bin/env bash
set -u
echo "$*" >> "${FAKE_DOCKER_LOG}"
if [ "${1:-}" != "pull" ]; then
  exit 0
fi
image="${2}"
counter="${FAKE_DOCKER_STATE}/$(printf '%s' "${image}" | tr -c 'A-Za-z0-9' '_').count"
count=$(cat "${counter}" 2>/dev/null || echo 0)
echo $((count + 1)) > "${counter}"
if [ "${FAKE_PULL_ALWAYS_FAILS:-}" = "${image}" ]; then
  exit 125
fi
if [ "${FAKE_PULL_FAILS_FIRST:-0}" -gt "${count}" ] && [ "${image}" = "alpine:3" ]; then
  exit 125
fi
exit 0
"""


def _test_parallel_steps() -> list[dict[str, Any]]:
    workflow = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["test-parallel"]["steps"]
    assert isinstance(steps, list)
    return steps


def _prepull_step() -> dict[str, Any]:
    matches = [
        step
        for step in _test_parallel_steps()
        if STEP_MARKER in str(step.get("name", "")) and "run" in step
    ]
    assert len(matches) == 1, (
        f"the Tests split needs exactly one step named for {STEP_MARKER} that "
        f"pre-pulls its unit-test images; found {len(matches)}"
    )
    return matches[0]


def test_the_prepull_step_runs_before_the_first_pytest_step() -> None:
    steps = _test_parallel_steps()
    prepull = _prepull_step()
    first_pytest = next(
        i for i, s in enumerate(steps) if "pytest" in str(s.get("run", ""))
    )
    assert steps.index(prepull) < first_pytest


def test_the_prepull_step_pulls_the_image_the_deploy_runners_tests_run() -> None:
    images_in_tests = {
        image
        for path in DEPLOY_RUNNERS_TESTS
        for image in re.findall(
            r'"docker",\s*"run".*?"(alpine:[0-9A-Za-z.]+)"',
            path.read_text(encoding="utf-8"),
            flags=re.DOTALL,
        )
    }
    assert images_in_tests == {"alpine:3"}, (
        "a deploy_runners test pulls an image the pre-pull step does not know: "
        f"{sorted(images_in_tests)}"
    )
    assert "alpine:3" in str(_prepull_step()["run"])


def test_the_prepull_step_pins_the_nginx_image_the_compose_file_runs() -> None:
    compose = yaml.safe_load(FACTORY_FLOOR_COMPOSE.read_text(encoding="utf-8"))
    compose_image = compose["services"]["factory-floor-web"]["image"]
    step_image = _prepull_step()["env"]["NGINX_IMAGE"]
    assert step_image == compose_image, (
        "the pre-pull step and docker-compose.factory-floor-web.yml name different "
        "nginx images, so the test would pull again at run time"
    )


def _run_step(
    tmp_path: Path,
    *,
    fails_first: int = 0,
    always_fails: str = "",
    existing_daemon_json: dict[str, Any] | None = None,
) -> tuple[subprocess.CompletedProcess[str], Path, Path]:
    step = _prepull_step()
    bindir = tmp_path / "bin"
    bindir.mkdir()
    state = tmp_path / "state"
    state.mkdir()
    log = tmp_path / "docker.log"
    log.write_text("")
    daemon_json = tmp_path / "etc" / "docker" / "daemon.json"
    if existing_daemon_json is not None:
        daemon_json.parent.mkdir(parents=True)
        daemon_json.write_text(json.dumps(existing_daemon_json))

    def stub(name: str, body: str) -> None:
        path = bindir / name
        path.write_text(f"#!/usr/bin/env bash\n{body}\n")
        path.chmod(path.stat().st_mode | stat.S_IEXEC)

    stub("sudo", 'exec "$@"')
    stub("systemctl", 'echo "systemctl $*" >> "${FAKE_DOCKER_LOG}"')
    stub("sleep", "exit 0")
    docker = bindir / "docker"
    docker.write_text(FAKE_DOCKER)
    docker.chmod(docker.stat().st_mode | stat.S_IEXEC)

    env = {
        **os.environ,
        **{k: str(v) for k, v in step.get("env", {}).items()},
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "DOCKER_DAEMON_JSON": str(daemon_json),
        "FAKE_DOCKER_LOG": str(log),
        "FAKE_DOCKER_STATE": str(state),
        "FAKE_PULL_FAILS_FIRST": str(fails_first),
        "FAKE_PULL_ALWAYS_FAILS": always_fails,
    }
    result = subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return result, daemon_json, log


def test_a_clean_run_mirrors_the_daemon_and_pulls_both_images(tmp_path: Path) -> None:
    result, daemon_json, log = _run_step(
        tmp_path, existing_daemon_json={"log-level": "warn"}
    )
    assert result.returncode == 0, result.stdout + result.stderr
    config = json.loads(daemon_json.read_text())
    assert config["registry-mirrors"] == ["https://mirror.gcr.io"]
    assert config["log-level"] == "warn", "an existing daemon setting was dropped"
    lines = log.read_text().splitlines()
    assert "systemctl restart docker" in lines
    nginx = _prepull_step()["env"]["NGINX_IMAGE"]
    assert "pull alpine:3" in lines
    assert f"pull {nginx}" in lines
    assert lines.index("systemctl restart docker") < lines.index("pull alpine:3")


def test_a_flaky_pull_is_retried_and_the_step_passes(tmp_path: Path) -> None:
    result, _, log = _run_step(tmp_path, fails_first=2)
    assert result.returncode == 0, result.stdout + result.stderr
    assert log.read_text().splitlines().count("pull alpine:3") == 3


def test_a_pull_that_never_succeeds_fails_the_step_naming_the_image(
    tmp_path: Path,
) -> None:
    nginx = _prepull_step()["env"]["NGINX_IMAGE"]
    result, _, log = _run_step(tmp_path, always_fails=nginx)
    assert result.returncode == 1
    assert f"::error title=Unit-test image pull failed (OMN-23415)::{nginx}" in (
        result.stdout + result.stderr
    )
    assert log.read_text().splitlines().count(f"pull {nginx}") == 3
