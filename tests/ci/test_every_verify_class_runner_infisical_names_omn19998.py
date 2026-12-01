# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Every runner that carries the `omnibase-verify` label holds the Infisical names (OMN-19998).

`LAB_PROBE_RUNS_ON_JSON` places the scheduled stability probes (the chain
canary, C16, C28) on the CLASS `["self-hosted","omnibase-verify"]`, so GitHub
hands each run to whichever verify runner is idle, on any lab host. The probes
read their stability credentials through `.github/actions/fetch-stability-secrets`
with the runner's own machine identity: the four names INFISICAL_ADDR,
INFISICAL_PROJECT_ID, INFISICAL_CLIENT_ID and INFISICAL_CLIENT_SECRET in the
container environment.

OMN-19812 passed the four names to the first three verify runners only. The
fourth verify runner, on another host, carries the same label but not the names,
so every run that landed on it failed at "Fetch the stability probe credentials
from the stability Infisical" (chain-canary runs 46498517151 and 46539266261,
2026-11-30), while runs placed on one of the first three passed.

The class is the unit, so this test finds every service in every runners compose
file whose labels name `omnibase-verify` and requires the four names on each,
in the default form `${NAME:-}` (values come from the deployed `.env`, never
from the repo).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKER = REPO_ROOT / "docker"

VERIFY_LABEL = "omnibase-verify"
INFISICAL_NAMES = (
    "INFISICAL_ADDR",
    "INFISICAL_PROJECT_ID",
    "INFISICAL_CLIENT_ID",
    "INFISICAL_CLIENT_SECRET",
)


def _services(compose_text: str) -> dict[str, dict[str, Any]]:
    loaded = yaml.safe_load(compose_text)
    assert isinstance(loaded, dict)
    services = loaded.get("services", {})
    assert isinstance(services, dict)
    return {str(k): v for k, v in services.items() if isinstance(v, dict)}


def _environment(service: dict[str, Any]) -> dict[str, str]:
    env = service.get("environment", {})
    assert isinstance(env, dict), "list-form environment; update this test"
    return {str(k): str(v) for k, v in env.items()}


def _is_verify_class(service: dict[str, Any]) -> bool:
    labels = _environment(service).get("RUNNER_LABELS", "")
    return VERIFY_LABEL in [part.strip() for part in labels.split(",")]


def _names_not_passed(env: dict[str, str]) -> list[str]:
    """The Infisical names an environment does not pass in the default form."""
    return [n for n in INFISICAL_NAMES if env.get(n) != f"${{{n}:-}}"]


def _verify_class_members() -> dict[str, dict[str, Any]]:
    members: dict[str, dict[str, Any]] = {}
    for compose in sorted(DOCKER.glob("docker-compose.runners*.yml")):
        for name, service in _services(compose.read_text(encoding="utf-8")).items():
            if _is_verify_class(service):
                members[f"{compose.name}:{name}"] = service
    return members


def test_the_verify_class_spans_more_than_one_host() -> None:
    """Positive control: the discovery sees several hosts, so an empty set cannot pass."""
    hosts = {
        label.strip()
        for service in _verify_class_members().values()
        for label in _environment(service)["RUNNER_LABELS"].split(",")
        if label.strip().startswith("host-")
    }
    assert len(hosts) >= 2


@pytest.mark.parametrize("member", sorted(_verify_class_members()))
def test_each_verify_class_runner_passes_the_four_infisical_names(member: str) -> None:
    env = _environment(_verify_class_members()[member])
    assert _names_not_passed(env) == [], (
        f"{member} carries the {VERIFY_LABEL} label but does not pass "
        f"{_names_not_passed(env)} in the default form"
    )


def test_the_check_bites_on_a_runner_without_the_names() -> None:
    """Positive control: a verify-class service with no names is reported."""
    bare = _services(
        "services:\n"
        "  r:\n"
        "    environment:\n"
        "      RUNNER_LABELS: self-hosted,omnibase-verify,host-9\n"
    )["r"]
    assert _is_verify_class(bare)
    assert _names_not_passed(_environment(bare)) == list(INFISICAL_NAMES)
    ci = _services(
        "services:\n  r:\n    environment:\n      RUNNER_LABELS: self-hosted,omnibase-ci\n"
    )["r"]
    assert not _is_verify_class(ci)
