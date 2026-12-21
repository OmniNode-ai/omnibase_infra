# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28028: a discovery skip that takes a live topic's consumer away fails boot.

Built from the runtime log lines cloud dev recorded on 2026-12-21. On the build
sha256:f3300500 every omninode-runtime pod logged 34 "inactive runtime package domain"
skips; on sha256:d7a0a44f, the build before and the one dev rolled back to, 33. The one
extra was node_delegation_orchestrator, which had gained a publish topic in the
omniintelligence domain (omnimarket#8237) and still consumed
onex.cmd.omnibase-infra.delegation-request.v1. Delegation requests went to the DLQ for
three hours and nothing failed at boot.

The fixtures are the recorded lines (fixtures/omn27474/*.log) and the consumer topics of
each skipped contract, measured with discover_contracts() inside the d7a0a44f image, plus
the orchestrator's topics from the #8237 contract.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from textwrap import dedent

import pytest
import yaml

from omnibase_infra.errors import RuntimeHostError
from omnibase_infra.handlers.lazy_start_boot_split import boot_manifest
from omnibase_infra.models.model_discovery_skip import ModelDiscoverySkip
from omnibase_infra.runtime.auto_wiring.discovery import discover_contracts_from_paths
from omnibase_infra.runtime.auto_wiring.models import ModelAutoWiringManifest
from omnibase_infra.utils.util_runtime_packages import get_active_runtime_packages
from omnibase_infra.validation.checker_serving_skip import (
    ACKNOWLEDGED_SERVING_SKIPS,
    SERVING_SKIP_MARKER,
    enforce_serving_skip_guard,
    find_serving_skips,
)

pytestmark = pytest.mark.unit

_FIXTURES = Path(__file__).parent / "fixtures" / "omn27474"
_LINE = re.compile(
    r"Skipping contract '(?P<name>[^']+)' from (?P<path>\S+) because it targets "
    r"an inactive runtime package domain"
)
_DEV_PACKAGES = "omnibase_infra,omnimarket"
_DEV_ACTIVE = get_active_runtime_packages(_DEV_PACKAGES)
_STRICT_DEV = {
    "ONEX_ACTIVE_RUNTIME_PACKAGES": _DEV_PACKAGES,
    "ONEX_WIRING_STRICT_MODE": "1",
}
_ORCHESTRATOR = "node_delegation_orchestrator"
_DELEGATION_REQUEST = "onex.cmd.omnibase-infra.delegation-request.v1"


def _recorded_manifest(log_name: str, root: Path) -> ModelAutoWiringManifest:
    """The skips one dev runtime pod logged; each skipped contract's consumer side on disk."""
    topics = json.loads(
        (_FIXTURES / "skipped_contract_subscribe_topics.json").read_text()
    )["subscribe_topics"]
    skips = []
    for line in (_FIXTURES / log_name).read_text().splitlines():
        match = _LINE.search(line)
        assert match is not None, line
        name = match["name"]
        contract = root / Path(match["path"]).parent.name / "contract.yaml"
        contract.parent.mkdir(parents=True, exist_ok=True)
        contract.write_text(
            yaml.safe_dump(
                {"name": name, "event_bus": {"subscribe_topics": topics[name]}}
            )
        )
        skips.append(
            ModelDiscoverySkip(
                contract_path=contract,
                reason="inactive_runtime_package",
                message="Contract publishes into an inactive runtime package domain",
            )
        )
    return ModelAutoWiringManifest(contracts=(), errors=(), skips=tuple(skips))


def test_recorded_lines_are_34_against_33_and_differ_by_the_orchestrator(
    tmp_path: Path,
) -> None:
    broken = _recorded_manifest("dev_runtime_skip_lines_f3300500.txt", tmp_path / "b")
    good = _recorded_manifest("dev_runtime_skip_lines_d7a0a44f.txt", tmp_path / "g")
    assert (len(broken.skips), len(good.skips)) == (34, 33)
    names = {s.contract_path.parent.name for s in broken.skips} - {
        s.contract_path.parent.name for s in good.skips
    }
    assert names == {_ORCHESTRATOR}


def test_the_f3300500_boot_fails_in_strict_mode_naming_the_orchestrator(
    tmp_path: Path,
) -> None:
    manifest = _recorded_manifest("dev_runtime_skip_lines_f3300500.txt", tmp_path)
    with pytest.raises(RuntimeHostError) as raised:
        boot_manifest(manifest, environ=_STRICT_DEV)
    text = str(raised.value)
    assert SERVING_SKIP_MARKER in text
    assert _ORCHESTRATOR in text
    assert _DELEGATION_REQUEST in text
    for acknowledged in ACKNOWLEDGED_SERVING_SKIPS:
        assert f"{acknowledged} (" not in text


def test_the_d7a0a44f_boot_passes(tmp_path: Path) -> None:
    manifest = _recorded_manifest("dev_runtime_skip_lines_d7a0a44f.txt", tmp_path)
    assert boot_manifest(manifest, environ=_STRICT_DEV) is manifest


def test_the_acknowledged_list_is_exactly_the_serving_skips_measured_on_d7a0a44f(
    tmp_path: Path,
) -> None:
    manifest = _recorded_manifest("dev_runtime_skip_lines_d7a0a44f.txt", tmp_path)
    measured = {s.skipped_contract for s in find_serving_skips(manifest, _DEV_ACTIVE)}
    assert measured == set(ACKNOWLEDGED_SERVING_SKIPS)


def test_non_strict_logs_at_error_and_boots(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    manifest = _recorded_manifest("dev_runtime_skip_lines_f3300500.txt", tmp_path)
    with caplog.at_level(logging.ERROR):
        new = enforce_serving_skip_guard(
            manifest, {"ONEX_ACTIVE_RUNTIME_PACKAGES": _DEV_PACKAGES}
        )
    assert [s.skipped_contract for s in new] == [_ORCHESTRATOR]
    assert _DELEGATION_REQUEST in new[0].active_subscribe_topics
    assert any(SERVING_SKIP_MARKER in r.getMessage() for r in caplog.records)


def test_a_skip_that_consumes_only_inactive_topics_is_not_a_serving_skip(
    tmp_path: Path,
) -> None:
    contract = tmp_path / "node_memory_storage_effect" / "contract.yaml"
    contract.parent.mkdir()
    contract.write_text(
        yaml.safe_dump(
            {
                "name": "node_memory_storage_effect",
                "event_bus": {
                    "subscribe_topics": ["onex.cmd.omnimemory.memory-store.v1"]
                },
            }
        )
    )
    skip = ModelDiscoverySkip(
        contract_path=contract, reason="inactive_runtime_package", message="m"
    )
    manifest = ModelAutoWiringManifest(contracts=(), errors=(), skips=(skip,))
    assert find_serving_skips(manifest, _DEV_ACTIVE) == ()


def test_a_real_discovery_skip_of_the_8237_orchestrator_fails_a_strict_boot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End to end through discovery's own gate: the #8237 shape is skipped, then refused."""
    monkeypatch.setenv("ONEX_ACTIVE_RUNTIME_PACKAGES", _DEV_PACKAGES)
    contract = tmp_path / _ORCHESTRATOR / "contract.yaml"
    contract.parent.mkdir()
    contract.write_text(
        dedent(f"""\
            name: "{_ORCHESTRATOR}"
            node_type: "ORCHESTRATOR_GENERIC"
            contract_version: {{major: 1, minor: 0, patch: 0}}
            event_bus:
              subscribe_topics:
                - "{_DELEGATION_REQUEST}"
              publish_topics:
                - "onex.evt.omnibase-infra.delegation-completed.v1"
                - "onex.evt.omniintelligence.llm-call-completed.v1"
            """)
    )
    manifest = discover_contracts_from_paths([contract])
    assert manifest.contracts == ()
    assert [s.reason for s in manifest.skips] == ["inactive_runtime_package"]
    with pytest.raises(RuntimeHostError, match=_ORCHESTRATOR):
        boot_manifest(manifest, environ=_STRICT_DEV)
    # Control: the same contract with the topic declared compatible is wired, not skipped.
    text = contract.read_text().replace(
        "event_bus:",
        'compatibility_publish_topics:\n  - "onex.evt.omniintelligence.llm-call-completed.v1"\nevent_bus:',
    )
    contract.write_text(text)
    wired = discover_contracts_from_paths([contract])
    assert [c.name for c in wired.contracts] == [_ORCHESTRATOR]
    assert boot_manifest(wired, environ=_STRICT_DEV) is wired
