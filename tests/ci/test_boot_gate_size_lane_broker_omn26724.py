# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-26724 — the lane broker's partition ceiling is above the contract corpus.

WHAT BROKE. Delivery run 46790731238 (omnibase_infra 9b103d99a918) built the
runtime candidate, then the render/wiring smoke failed at "Provision the
contract-declared topics": the provisioner Job's pods were refused with
``No nodes are available to perform allocation after hard constraints were
solved``. The lane's Redpanda ceilings partitions at 1536
(``topic_partitions_per_shard=1536``, 512 KiB per partition, 1G of memory) and
the contract corpus is 2315 one-partition topics, so 781 were refused and the
announce to the cloud repo was skipped.

These tests run the gate's sizing step itself, as written in the workflow, with
a stand-in ``kubectl`` that keeps the broker's cluster properties. They pin that
the step raises the ceiling above the corpus before the Job runs, reads each
value back, and fails closed when the broker does not hold it. The Job is not
touched: it still has to create every topic.
"""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import pytest
import yaml

_ROOT = Path(__file__).resolve().parents[2]
_WORKFLOW = _ROOT / ".github" / "workflows" / "deliver-dev-candidate-to-staging.yml"
_STEP_MARK = "partition ceiling"

#: Topics the corpus declared when the smoke failed: 177 in omnibase_infra's
#: nodes plus 2165 in omnimarket's, 2315 distinct. Each is one partition.
CORPUS_TOPICS = 2315
#: The lane broker runs with 1G of memory; Redpanda's ceiling is the smaller of
#: the per-shard value and broker memory / per-partition memory.
BROKER_MEMORY_BYTES = 1024**3

_FAKE_KUBECTL = """#!/bin/bash
# stand-in kubectl: keeps the broker's cluster properties as files in $FAKE_STATE
set -eu
if [ "$1" = "get" ]; then
  if [ "${FAKE_BROKERS:-1}" = "0" ]; then exit 0; fi
  for i in $(seq "${FAKE_BROKERS:-1}"); do echo "deployment.apps/broker-$i"; done
  exit 0
fi
if [ "$1" = "rollout" ]; then
  echo "$*" >> "$FAKE_STATE/rollout.log"
  [ "${FAKE_BROKER_NOT_READY:-0}" = "1" ] && exit 1
  exit 0
fi
if [ "$1" = "exec" ]; then
  echo "$*" >> "$FAKE_STATE/exec.log"
  [ -f "$FAKE_STATE/rollout.log" ] || { echo 'error: unable to upgrade connection: container not found ("redpanda")' >&2; exit 1; }
  case " $* " in *" -c redpanda "*) ;; *) exit 7 ;; esac
  args=("$@")
  while [ "${args[0]}" != "--" ]; do args=("${args[@]:1}"); done
  args=("${args[@]:1}")
  [ "${args[0]} ${args[1]} ${args[2]}" = "rpk cluster config" ] || exit 9
  if [ "${args[3]}" = "set" ]; then
    [ "${FAKE_REFUSE_SET:-0}" = "1" ] && exit 1
    [ "${FAKE_IGNORE_SET:-0}" = "1" ] || printf '%s\\n' "${args[5]}" > "$FAKE_STATE/${args[4]}"
    exit 0
  fi
  cat "$FAKE_STATE/${args[4]}"
  exit 0
fi
exit 8
"""


def _sizing_step_script() -> str:
    steps = yaml.safe_load(_WORKFLOW.read_text())["jobs"]["candidate-boot-gate"][
        "steps"
    ]
    step = next(s for s in steps if _STEP_MARK in str(s.get("name", "")))
    return str(step["run"])


def _run_step(
    tmp_path: Path, **fake: str
) -> tuple[subprocess.CompletedProcess[str], Path]:
    bindir = tmp_path / "bin"
    state = tmp_path / "state"
    bindir.mkdir()
    state.mkdir()
    kubectl = bindir / "kubectl"
    kubectl.write_text(_FAKE_KUBECTL)
    kubectl.chmod(kubectl.stat().st_mode | stat.S_IXUSR)
    # The broker as the infra repository ships it: the base the smoke failed on.
    (state / "topic_partitions_per_shard").write_text("1536\n")
    (state / "topic_memory_per_partition").write_text("524288\n")
    env = {
        **os.environ,
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "FAKE_STATE": str(state),
        "LAB_NAMESPACE": "lane-ns",
        **fake,
    }
    result = subprocess.run(
        ["bash", "-c", _sizing_step_script()],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return result, state


def _ceiling(state: Path) -> int:
    per_shard = int((state / "topic_partitions_per_shard").read_text())
    per_partition = int((state / "topic_memory_per_partition").read_text())
    return min(per_shard, BROKER_MEMORY_BYTES // per_partition)


def test_the_base_ceiling_is_below_the_corpus(tmp_path: Path) -> None:
    """The known bad: the broker as shipped refuses part of the corpus."""
    (tmp_path / "s").mkdir()
    (tmp_path / "s" / "topic_partitions_per_shard").write_text("1536\n")
    (tmp_path / "s" / "topic_memory_per_partition").write_text("524288\n")
    assert _ceiling(tmp_path / "s") == 1536 < CORPUS_TOPICS


def test_the_step_lifts_the_ceiling_above_the_corpus(tmp_path: Path) -> None:
    """The known good: after the step the corpus fits, with headroom."""
    result, state = _run_step(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert _ceiling(state) > CORPUS_TOPICS * 1.5


def test_a_refused_set_fails_the_step(tmp_path: Path) -> None:
    result, state = _run_step(tmp_path, FAKE_REFUSE_SET="1")
    assert result.returncode != 0
    assert _ceiling(state) < CORPUS_TOPICS


def test_a_broker_that_does_not_hold_the_value_fails_the_step(tmp_path: Path) -> None:
    """A set the broker accepted but did not keep must not read as sized."""
    result, _state = _run_step(tmp_path, FAKE_IGNORE_SET="1")
    assert result.returncode != 0
    assert "after it was set to" in result.stdout + result.stderr


@pytest.mark.parametrize("brokers", ["0", "2"])
def test_anything_but_one_broker_fails_the_step(tmp_path: Path, brokers: str) -> None:
    result, _state = _run_step(tmp_path, FAKE_BROKERS=brokers)
    assert result.returncode != 0
    assert "exactly one broker" in result.stdout + result.stderr


def test_the_step_waits_for_the_broker_container_before_exec(tmp_path: Path) -> None:
    """Run 47885397930: exec hit a broker whose container was not running yet.

    kubectl answered ``unable to upgrade connection: container not found
    ("redpanda")`` because the step ran straight after the apply, with nothing
    waiting for the broker Deployment. The step now waits for the rollout and
    names the container.
    """
    result, state = _run_step(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "deployment.apps/broker-1" in (state / "rollout.log").read_text()


def test_a_broker_that_never_becomes_ready_fails_before_any_exec(
    tmp_path: Path,
) -> None:
    result, state = _run_step(tmp_path, FAKE_BROKER_NOT_READY="1")
    assert result.returncode != 0
    assert not (state / "exec.log").exists()


def _steps() -> list[dict[str, object]]:
    return yaml.safe_load(_WORKFLOW.read_text())["jobs"]["candidate-boot-gate"]["steps"]


def test_the_gate_sizes_the_broker_before_the_provisioner_job_runs() -> None:
    names = [str(s.get("name", "")) for s in _steps()]
    size = next(i for i, n in enumerate(names) if _STEP_MARK in n)
    provision = next(
        i for i, n in enumerate(names) if "Provision the contract-declared topics" in n
    )
    assert size < provision, names[size : provision + 1]


def test_the_provisioner_job_still_fails_closed_on_a_refusal() -> None:
    """The check is not widened: the step still waits for the Job and fails on it."""
    step = next(
        s
        for s in _steps()
        if "Provision the contract-declared topics" in str(s.get("name", ""))
    )
    run = str(step["run"])
    assert '"${FAILED}" = "True"' in run
    assert "exit 1" in run


@pytest.mark.unit
@pytest.mark.live_contact(
    "tests/ci/fixtures/ci_live_contact/candidate_topic_provision_partition_ceiling_omn26724.json"
)
def test_recorded_partition_refusal_is_answered_before_the_job_runs(
    recorded_response: dict[str, object],
) -> None:
    """Recorded run 46790731238: the candidate built, then the broker refused topics.

    Pin the failure the sizing step answers: the provisioner Job failed with the
    broker's allocation refusal, and this gate now raises the ceiling in a step
    that runs before that Job.
    """
    response = recorded_response["response"]
    assert isinstance(response, dict)
    jobs = {job["name"]: job for job in response["jobs"]}
    build = jobs[
        "Build runtime stability-candidate / Build + scan + push workspace stability-candidate"
    ]
    smoke = jobs["Candidate render/wiring smoke on an ephemeral kind cluster"]
    assert build["conclusion"] == "success"
    assert smoke["conclusion"] == "failure"
    assert (
        "Provision the contract-declared topics on the lane (OMN-18264)"
        in smoke["failed_steps"]
    )
    log_lines = response["job_log"]["lines"]
    assert any(
        "No nodes are available to perform allocation" in line for line in log_lines
    )
    names = [str(s.get("name", "")) for s in _steps()]
    assert any(_STEP_MARK in n for n in names)
