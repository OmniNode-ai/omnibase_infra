# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-18925: the Bifrost render writes no output limit into a backend row.

The limit of a provider call follows from the model and its served window, which
the reader of the rendered contract knows and a lane overlay row does not. The
renderer therefore writes none: not for a backend the base contract declares, not
for one the lane adds, not for a dark one, and not for a dogfood fault route. A
value the base contract declares itself is left as the base wrote it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

import omnibase_infra.runtime.render_bifrost_delegation_contract as renderer
from omnibase_infra.runtime.dogfood_delegation_fault_routes import (
    load_dogfood_delegation_fault_routes,
)
from omnibase_infra.runtime.models.enum_bifrost_endpoint_probe_failure_kind import (
    EnumBifrostEndpointProbeFailureKind,
)
from omnibase_infra.runtime.models.model_bifrost_endpoint_probe_failure import (
    ModelBifrostEndpointProbeFailure,
)
from omnibase_infra.runtime.render_bifrost_delegation_contract import (
    EndpointProbe,
    render_bifrost_delegation_contract,
)

pytestmark = pytest.mark.integration

# Documentation-range addresses (RFC 5737): the render must not depend on a host.
_ENDPOINT = "http://192.0.2.10:8000/v1/chat/completions"
_ADDED_ENDPOINT = "http://192.0.2.20:8000/v1/chat/completions"
_CLOUD_ENDPOINT = "https://api.example.test/v1/chat/completions"
_BASE_DECLARED_LIMIT = 8192
_LANE_DECLARED_LIMIT = 16_384


def _base_contract(path: Path) -> Path:
    path.write_text(
        yaml.safe_dump(
            {
                "backends": [
                    {
                        "backend_id": "local-coder",
                        "model_name": "served-model",
                        "tier": "local",
                    },
                    {
                        "backend_id": "local-declared",
                        "model_name": "served-model",
                        "tier": "local",
                        "max_tokens": _BASE_DECLARED_LIMIT,
                    },
                    {
                        "backend_id": "cloud-frontier",
                        "endpoint_url": _CLOUD_ENDPOINT,
                        "model_name": "frontier-model",
                        "tier": "frontier_api",
                        "max_tokens": _BASE_DECLARED_LIMIT,
                    },
                ]
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return path


def _binding(backend_id: str, **overrides: Any) -> dict[str, Any]:
    binding: dict[str, Any] = {
        "backend_id": backend_id,
        "endpoint_url": _ENDPOINT,
        "served_model_id": "served-model",
        "parameter_count": "27B",
        "context_window": 131_072,
        "max_tokens": _LANE_DECLARED_LIMIT,
        "timeout_ms": 300_000,
    }
    binding.update(overrides)
    return binding


def _added(backend_id: str, **overrides: Any) -> dict[str, Any]:
    return _binding(
        backend_id,
        endpoint_url=_ADDED_ENDPOINT,
        provider="local",
        tier="local",
        credential={"kind": "none"},
        **overrides,
    )


def _render(
    tmp_path: Path,
    backends: list[dict[str, Any]],
    *,
    lane: str = "dev",
    endpoint_probe: EndpointProbe | None = None,
) -> dict[str, dict[str, Any]]:
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text(
        yaml.safe_dump(
            {
                "schema_version": "bifrost_lane_overlay.v3",
                "lane": lane,
                "locale": "lab",
                "backends": backends,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    target = tmp_path / "rendered.yaml"
    render_bifrost_delegation_contract(
        source_path=_base_contract(tmp_path / "base.yaml"),
        overlay_path=overlay,
        target_path=target,
        environ={},
        verify_endpoints=endpoint_probe is not None,
        endpoint_probe=endpoint_probe,
    )
    rendered = yaml.safe_load(target.read_text(encoding="utf-8"))
    return {row["backend_id"]: row for row in rendered["backends"]}


def test_a_rebound_base_row_gets_no_limit_from_the_lane(tmp_path: Path) -> None:
    rows = _render(tmp_path, [_binding("local-coder")])

    assert rows["local-coder"]["endpoint_url"] == _ENDPOINT
    assert rows["local-coder"]["timeout_ms"] == 300_000
    assert "max_tokens" not in rows["local-coder"]


def test_an_added_row_carries_no_limit(tmp_path: Path) -> None:
    rows = _render(tmp_path, [_binding("local-coder"), _added("local-second-host")])

    assert rows["local-second-host"]["endpoint_url"] == _ADDED_ENDPOINT
    assert "max_tokens" not in rows["local-second-host"]


def test_a_rung_declared_dark_gets_no_limit(tmp_path: Path) -> None:
    rows = _render(
        tmp_path,
        [
            _binding("local-coder", serving=False),
            _added("local-second-host"),
        ],
    )

    assert rows["local-coder"]["endpoint_url"] is None
    assert "max_tokens" not in rows["local-coder"]


def test_a_rung_marked_dark_by_the_probe_gets_no_limit(tmp_path: Path) -> None:
    def unreachable_first_host(
        endpoint_url: str, model_name: str, timeout: float
    ) -> ModelBifrostEndpointProbeFailure | None:
        if endpoint_url != _ENDPOINT:
            return None
        return ModelBifrostEndpointProbeFailure(
            kind=EnumBifrostEndpointProbeFailureKind.UNREACHABLE,
            detail="nothing answered",
        )

    rows = _render(
        tmp_path,
        [_binding("local-coder"), _added("local-second-host")],
        endpoint_probe=unreachable_first_host,
    )

    assert rows["local-coder"]["endpoint_url"] is None
    assert "max_tokens" not in rows["local-coder"]


def test_a_dogfood_fault_route_carries_no_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lanes = tmp_path / "ci_bus_lanes.yaml"
    lanes.write_text(
        yaml.safe_dump(
            {
                "lanes": {
                    "dogfood": {
                        "delegation_fault_routes": [
                            {
                                "backend_id": "dogfood-fault-503",
                                "endpoint_url": "http://dogfood-delegation-fault-503:8080/v1/chat/completions",
                                "expected_http_status": 503,
                                "requested_timeout_seconds": 240,
                                "max_attempts": 1,
                                "no_escalation": True,
                            }
                        ]
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        renderer,
        "load_dogfood_delegation_fault_routes",
        lambda: load_dogfood_delegation_fault_routes(path_for_test=lanes),
    )

    rows = _render(tmp_path, [_binding("local-coder")], lane="dogfood")

    fault_rows = [r for r in rows.values() if r.get("tier") == "dogfood_fault"]
    assert fault_rows, "the dogfood lane must render its fault routes"
    assert [r["backend_id"] for r in fault_rows if "max_tokens" in r] == []


def test_a_limit_the_base_declares_is_left_as_the_base_wrote_it(
    tmp_path: Path,
) -> None:
    rows = _render(tmp_path, [_binding("local-coder"), _binding("local-declared")])

    assert rows["local-declared"]["max_tokens"] == _BASE_DECLARED_LIMIT
    assert rows["cloud-frontier"]["max_tokens"] == _BASE_DECLARED_LIMIT


def test_a_dark_rung_keeps_the_limit_the_base_declares(tmp_path: Path) -> None:
    rows = _render(
        tmp_path,
        [
            _binding("local-declared", serving=False),
            _added("local-second-host"),
        ],
    )

    assert rows["local-declared"]["endpoint_url"] is None
    assert rows["local-declared"]["max_tokens"] == _BASE_DECLARED_LIMIT
