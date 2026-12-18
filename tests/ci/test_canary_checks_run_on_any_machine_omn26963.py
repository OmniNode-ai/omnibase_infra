# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The five chain-canary checks run on any machine (OMN-26963).

Operator ruling 2026-12-08T03:40:54Z: a board check is not pinned to one host;
it runs wherever it is scheduled and grades an endpoint read from a setting.
This gate holds that for the C11, C12, C16, C28 and chain-canary node calls and
their two host timers: no handler, request model, contract or unit names a
host, an address or a literal URL, the host-bound endpoint comes from the
store, and the two timers install on any host (no host condition).
It runs in the ``arch-invariants`` job of ``ci.yml`` and as a pre-commit hook.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

_REPO = Path(__file__).resolve().parents[2]
_SRC = _REPO / "src" / "omnibase_infra"
_NODES = (
    "node_c11_negative_paths_effect",
    "node_c12_provider_catalogue_effect",
    "node_c16_receipt_identity_effect",
    "node_c28_consumer_flow_effect",
    "node_chain_canary_check_effect",
)
_HANDLER_STEMS = (
    "c11_negative_paths",
    "c12_provider_catalogue",
    "c16_receipt_identity",
    "c28_consumer_flow",
    "chain_canary_check",
)
_UNIT_DIRS = (
    "deploy/c11-negative-paths",
    "deploy/c12-provider-catalogue",
    "deploy/c16-receipt-identity",
    "deploy/c28-consumer-flow",
)
_GATEWAY_NODES = ("node_c11_negative_paths_effect", "node_c16_receipt_identity_effect")

# An IPv4 literal, a lab host name, a dotted lab suffix or a
# literal URL whose host is not a variable reference.
_PIN = re.compile(
    r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"
    r"|\bh\d{3}\b|\bhp\d{3}\b"
    r"|https?://(?![$\"'{%<])[\w.-]+"
    r"|\bCondition(?:Host|Hostname)\s*="
    r"|\blocalhost\b"
)


def pins(text: str) -> list[str]:
    """Return each host-pinning token on a non-comment line of ``text``."""
    found: list[str] = []
    for line in text.splitlines():
        code = line.split("#", 1)[0]
        found.extend(m.group(0) for m in _PIN.finditer(code))
    return found


def _files() -> list[Path]:
    files: list[Path] = []
    for node in _NODES:
        files.extend(
            p
            for p in (_SRC / "nodes" / node).rglob("*")
            if p.is_file() and p.suffix in {".py", ".yaml"}
        )
    for stem in _HANDLER_STEMS:
        files.append(_SRC / "handlers" / f"handler_{stem}.py")
        files.append(_SRC / "models" / f"model_{stem}_request.py")
    for unit_dir in _UNIT_DIRS:
        files.extend(p for p in (_REPO / unit_dir).iterdir() if p.is_file())
    return sorted(files)


def test_gate_scans_every_check_and_both_timers() -> None:
    names = {p.name for p in _files()}
    for stem in _HANDLER_STEMS:
        assert f"handler_{stem}.py" in names, stem
    assert "onex-c11-negative-paths.timer" in names
    assert "onex-c12-provider-catalogue.timer" in names
    assert "onex-c16-receipt-identity.timer" in names
    assert "onex-c28-consumer-flow.timer" in names


def test_no_check_names_a_host_or_a_literal_endpoint() -> None:
    offenders = {
        str(p.relative_to(_REPO)): hit
        for p in _files()
        if (hit := pins(p.read_text(encoding="utf-8")))
    }
    assert offenders == {}


@pytest.mark.parametrize(
    "planted",
    [
        f'GATEWAY = "http://{".".join(("10", "0", "0", "5"))}:8000"',
        "host = 'h201'",
        "ConditionHost=h201",
        'url = "https://gateway.internal.example"',
    ],
)
def test_gate_flags_a_host_pinned_sample(planted: str) -> None:
    assert pins(planted)


def test_gate_passes_a_setting_read_sample() -> None:
    assert (
        pins('url = os.environ["CHAIN_CANARY_GATEWAY_URL"]  # h201 is not named') == []
    )


@pytest.mark.parametrize("node", _GATEWAY_NODES)
def test_gateway_comes_from_the_store_setting(node: str) -> None:
    raw = yaml.safe_load(
        (_SRC / "nodes" / node / "contract.yaml").read_text(encoding="utf-8")
    )
    assert raw["descriptor"]["gateway_url"] == "${env.CHAIN_CANARY_GATEWAY_URL}"


@pytest.mark.parametrize("unit_dir", _UNIT_DIRS)
def test_timer_units_install_on_any_host(unit_dir: str) -> None:
    for unit in (_REPO / unit_dir).glob("*.timer"):
        assert "Condition" not in unit.read_text(encoding="utf-8"), unit.name
    for unit in (_REPO / unit_dir).glob("*.service"):
        assert "Condition" not in unit.read_text(encoding="utf-8"), unit.name


def test_gate_is_wired_into_ci_and_pre_commit() -> None:
    ci = (_REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "tests/ci/test_canary_checks_run_on_any_machine_omn26963.py" in ci
    hooks = yaml.safe_load(
        (_REPO / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    )
    ids = {h["id"] for repo in hooks["repos"] for h in repo["hooks"]}
    assert "canary-checks-any-machine" in ids
