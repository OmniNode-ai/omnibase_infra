# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Per-slot pool-share ceilings for lane overlay bindings (OMN-20490).

A unified-KV-pool endpoint shares one token pool across its parallel slots,
so a binding's ``max_tokens`` must fit in ``pool_tokens // parallel_slots``
beneath the prompt headroom. Each test loads an overlay by way of the public
renderer; together they check that the ceiling is held for every binding and every
capacity, and only for endpoints a capacity names.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from omnibase_infra.errors import ProtocolConfigurationError
from omnibase_infra.runtime.render_bifrost_delegation_contract import (
    render_bifrost_delegation_contract_with_source,
)
from omnibase_infra.secret_stores.adapter_env_secret_store import AdapterEnvSecretStore
from tests.helpers.lane_overlay_fixtures import lab_backend, lab_overlay, write_overlay

pytestmark = pytest.mark.integration

_STORE_KEY = "delegation.bifrost.lane_overlay.dev"
_POOL_A_ENDPOINT = "http://pool-a.example.invalid:8000/v1/chat/completions"
_POOL_B_ENDPOINT = "http://pool-b.example.invalid:8000/v1/chat/completions"
_THIRD_ENDPOINT = "http://third.example.invalid:8000/v1/chat/completions"

_POOL_A: dict[str, int] = {
    "pool_tokens": 131072,
    "parallel_slots": 4,
    "prompt_headroom_tokens": 12288,
}
_POOL_B: dict[str, int] = {
    "pool_tokens": 65536,
    "parallel_slots": 4,
    "prompt_headroom_tokens": 4096,
}


def _ceiling(pool: dict[str, int]) -> int:
    return (
        pool["pool_tokens"] // pool["parallel_slots"] - pool["prompt_headroom_tokens"]
    )


def _capacity(endpoint_url: str, pool: dict[str, int]) -> dict[str, Any]:
    host_port = endpoint_url.split("://", 1)[1].split("/", 1)[0]
    return {
        "endpoint": host_port,
        "pool_tokens": pool["pool_tokens"],
        "parallel_slots": pool["parallel_slots"],
        "prompt_headroom_tokens": pool["prompt_headroom_tokens"],
    }


def _write_base(tmp_path: Path, backend_ids: list[str]) -> Path:
    source = tmp_path / "base.yaml"
    source.write_text(
        yaml.safe_dump(
            {
                "backends": [
                    {
                        "backend_id": backend_id,
                        "provider": "local",
                        "model_name": "base-model",
                        "tier": "local",
                    }
                    for backend_id in backend_ids
                ],
                "routing_rules": [
                    {"task_class": "code_generation", "backend_ids": backend_ids}
                ],
                "default_backends": backend_ids,
            }
        ),
        encoding="utf-8",
    )
    return source


def _write_inputs(
    tmp_path: Path,
    backend_ids: list[str],
    backends: list[dict[str, Any]],
    capacities: list[dict[str, Any]],
) -> tuple[Path, Path]:
    source = _write_base(tmp_path, backend_ids)
    overlay = lab_overlay(lane="dev", backends=backends)
    overlay["endpoint_capacity"] = capacities
    return source, write_overlay(tmp_path / "lane.bifrost.yaml", overlay)


def _render(
    tmp_path: Path,
    source: Path,
    overlay: Path,
    target: Path,
) -> dict[str, Any]:
    render_bifrost_delegation_contract_with_source(
        source_path=source,
        overlay_path=overlay,
        target_path=target,
        environ={},
        verify_endpoints=False,
    )
    loaded = yaml.safe_load(target.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _max_tokens_by_id(rendered: dict[str, Any]) -> dict[str, int]:
    backends = rendered["backends"]
    assert isinstance(backends, list)
    result: dict[str, int] = {}
    for backend in backends:
        assert isinstance(backend, dict)
        result[str(backend["backend_id"])] = int(backend["max_tokens"])
    return result


def test_two_capacities_each_binding_at_its_own_ceiling(tmp_path: Path) -> None:
    ceiling_a = _ceiling(_POOL_A)
    ceiling_b = _ceiling(_POOL_B)
    assert ceiling_a == 20480
    assert ceiling_b == 12288
    backend_ids = ["local-coder", "local-heavy-reasoning"]
    source, overlay = _write_inputs(
        tmp_path,
        backend_ids,
        [
            lab_backend(
                "local-coder", endpoint_url=_POOL_A_ENDPOINT, max_tokens=ceiling_a
            ),
            lab_backend(
                "local-heavy-reasoning",
                endpoint_url=_POOL_B_ENDPOINT,
                max_tokens=ceiling_b,
            ),
        ],
        [_capacity(_POOL_A_ENDPOINT, _POOL_A), _capacity(_POOL_B_ENDPOINT, _POOL_B)],
    )
    target = tmp_path / "rendered.yaml"
    rendered = _render(tmp_path, source, overlay, target)
    assert _max_tokens_by_id(rendered) == {
        "local-coder": ceiling_a,
        "local-heavy-reasoning": ceiling_b,
    }


def test_only_named_endpoint_is_held(tmp_path: Path) -> None:
    ceiling_a = _ceiling(_POOL_A)
    backend_ids = ["local-coder", "local-third"]
    source, overlay = _write_inputs(
        tmp_path,
        backend_ids,
        [
            lab_backend(
                "local-coder", endpoint_url=_POOL_A_ENDPOINT, max_tokens=ceiling_a
            ),
            lab_backend("local-third", endpoint_url=_THIRD_ENDPOINT, max_tokens=65536),
        ],
        [_capacity(_POOL_A_ENDPOINT, _POOL_A)],
    )
    target = tmp_path / "rendered.yaml"
    rendered = _render(tmp_path, source, overlay, target)
    assert _max_tokens_by_id(rendered)["local-third"] == 65536


def test_every_binding_is_held(tmp_path: Path) -> None:
    ceiling_a = _ceiling(_POOL_A)
    backend_ids = ["local-coder", "local-heavy-reasoning"]
    source, overlay = _write_inputs(
        tmp_path,
        backend_ids,
        [
            lab_backend(
                "local-coder", endpoint_url=_POOL_A_ENDPOINT, max_tokens=ceiling_a
            ),
            lab_backend(
                "local-heavy-reasoning",
                endpoint_url=_POOL_A_ENDPOINT,
                max_tokens=ceiling_a + 1,
            ),
        ],
        [_capacity(_POOL_A_ENDPOINT, _POOL_A)],
    )
    target = tmp_path / "rendered.yaml"
    with pytest.raises(
        ProtocolConfigurationError, match=re.escape("local-heavy-reasoning")
    ):
        render_bifrost_delegation_contract_with_source(
            source_path=source,
            overlay_path=overlay,
            target_path=target,
            environ={},
            verify_endpoints=False,
        )
    assert not target.exists()


def test_every_capacity_is_held(tmp_path: Path) -> None:
    ceiling_a = _ceiling(_POOL_A)
    ceiling_b = _ceiling(_POOL_B)
    backend_ids = ["local-coder", "local-heavy-reasoning"]
    source, overlay = _write_inputs(
        tmp_path,
        backend_ids,
        [
            lab_backend(
                "local-coder", endpoint_url=_POOL_A_ENDPOINT, max_tokens=ceiling_a
            ),
            lab_backend(
                "local-heavy-reasoning",
                endpoint_url=_POOL_B_ENDPOINT,
                max_tokens=ceiling_b + 1,
            ),
        ],
        [_capacity(_POOL_A_ENDPOINT, _POOL_A), _capacity(_POOL_B_ENDPOINT, _POOL_B)],
    )
    target = tmp_path / "rendered.yaml"
    with pytest.raises(
        ProtocolConfigurationError, match=re.escape("local-heavy-reasoning")
    ):
        render_bifrost_delegation_contract_with_source(
            source_path=source,
            overlay_path=overlay,
            target_path=target,
            environ={},
            verify_endpoints=False,
        )
    assert not target.exists()


def test_store_row_is_held_the_same_way(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ceiling_a = _ceiling(_POOL_A)
    backend_ids = ["local-coder", "local-heavy-reasoning"]
    # Mounted file is a valid overlay for lane dev.
    source, overlay = _write_inputs(
        tmp_path,
        backend_ids,
        [
            lab_backend(
                "local-coder", endpoint_url=_POOL_A_ENDPOINT, max_tokens=ceiling_a
            ),
            lab_backend(
                "local-heavy-reasoning",
                endpoint_url=_POOL_A_ENDPOINT,
                max_tokens=ceiling_a,
            ),
        ],
        [_capacity(_POOL_A_ENDPOINT, _POOL_A)],
    )
    store_overlay = lab_overlay(
        lane="dev",
        backends=[
            lab_backend(
                "local-coder", endpoint_url=_POOL_A_ENDPOINT, max_tokens=ceiling_a
            ),
            lab_backend(
                "local-heavy-reasoning",
                endpoint_url=_POOL_A_ENDPOINT,
                max_tokens=ceiling_a + 1,
            ),
        ],
    )
    store_overlay["endpoint_capacity"] = [_capacity(_POOL_A_ENDPOINT, _POOL_A)]
    monkeypatch.setenv(_STORE_KEY, yaml.safe_dump(store_overlay, sort_keys=False))
    target = tmp_path / "rendered.yaml"
    with pytest.raises(ProtocolConfigurationError, match="is invalid"):
        render_bifrost_delegation_contract_with_source(
            source_path=source,
            overlay_path=overlay,
            target_path=target,
            overlay_store=AdapterEnvSecretStore(),
            lane="dev",
            environ={},
            verify_endpoints=False,
        )
    assert not target.exists()
