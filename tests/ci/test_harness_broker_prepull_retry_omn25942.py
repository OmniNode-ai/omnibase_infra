# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The harness broker pre-pull steps retry a registry flake (OMN-25942).

Bus ACL Boundary job 143405397130 on omnibase_infra#6440 failed at its
``docker pull`` of the digest-pinned broker image with ``TLS handshake
timeout`` from auth.docker.io. A single bare pull turns a registry blip into a
red required check. Every pre-pull step must retry a bounded number of times
and still fail closed when the pull never succeeds.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

CI_WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"
RECORDED = (
    Path(__file__).parent / "fixtures" / "harness_broker_pull_tls_timeout_omn25942.json"
)
STEP_NAME = "Pre-pull the harness broker image"
REDPANDA = "docker.redpanda.com/redpandadata/redpanda"


def _prepull_steps() -> list[tuple[str, str]]:
    workflow = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    found: list[tuple[str, str]] = []
    for job_id, job in workflow["jobs"].items():
        for step in job.get("steps", []):
            if step.get("name") == STEP_NAME:
                found.append((job_id, step["run"]))
    return found


def test_prepull_steps_exist() -> None:
    assert len(_prepull_steps()) >= 2


@pytest.mark.parametrize(("job_id", "script"), _prepull_steps())
def test_prepull_retries_and_fails_closed(job_id: str, script: str) -> None:
    assert REDPANDA in script, job_id
    assert "for attempt in" in script, (
        f"{job_id}: the broker image pull is a single bare docker pull; "
        "a registry TLS timeout turns the required check red"
    )
    assert "exit 1" in script, f"{job_id}: retries must still fail closed"


@pytest.fixture
def recorded_response() -> dict[str, object]:
    recording: dict[str, object] = json.loads(RECORDED.read_text(encoding="utf-8"))
    return recording


@pytest.mark.live_contact(
    "tests/ci/fixtures/harness_broker_pull_tls_timeout_omn25942.json"
)
@pytest.mark.parametrize(("job_id", "script"), _prepull_steps())
def test_prepull_recovers_from_recorded_registry_timeout(
    job_id: str, script: str, tmp_path: Path, recorded_response: dict[str, object]
) -> None:
    first = recorded_response["first_pull"]
    assert isinstance(first, dict)
    (tmp_path / "stderr.txt").write_text(str(first["stderr"]) + "\n", encoding="utf-8")
    docker = tmp_path / "bin" / "docker"
    docker.parent.mkdir()
    docker.write_text(
        "#!/bin/bash\n"
        f'echo x >> "{tmp_path}/calls"\n'
        f'if [ "$(wc -l < "{tmp_path}/calls")" -eq 1 ]; then\n'
        f'  cat "{tmp_path}/stderr.txt" >&2\n'
        f"  exit {first['exit_code']}\n"
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    docker.chmod(0o755)
    done = subprocess.run(
        ["bash", "-c", script],
        env={"PATH": f"{docker.parent}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, (job_id, done.stderr)
    assert "TLS handshake timeout" in done.stderr
    assert (tmp_path / "calls").read_text(encoding="utf-8").count("x") == 2
