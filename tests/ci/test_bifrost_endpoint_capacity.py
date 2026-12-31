# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-20490: a rung on a unified-pool endpoint never asks for more than its share.

A llama.cpp server under ``--kv-unified --parallel N`` shares one token pool
between its N slots. A request that outgrows ``pool / N`` can exhaust the pool,
and the server answers HTTP 500. A lane overlay declares the pool, the slots and
the prompt headroom (``endpoint_capacity``), and loading it refuses a binding on
that endpoint whose ``max_tokens`` does not fit beside the headroom.

Each lab lane's overlay file is config held outside this repository (OMN-20932), so
the refusal lives in the overlay model: it holds wherever an overlay is loaded,
the renderer included. These cases use a neutral fixture endpoint.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from omnibase_infra.errors import ProtocolConfigurationError
from omnibase_infra.runtime.models.model_bifrost_lane_overlay import (
    ModelBifrostLaneOverlay,
)
from omnibase_infra.runtime.render_bifrost_delegation_contract import (
    render_bifrost_delegation_contract,
)

pytestmark = pytest.mark.unit

_URL = "http://models.example.invalid:8000/v1/chat/completions"
_POOL, _SLOTS, _HEADROOM = 131_072, 4, 12_288
_CEILING = _POOL // _SLOTS - _HEADROOM


def _overlay(max_tokens: int, *, serving: bool = True) -> dict[str, object]:
    return {
        "schema_version": "bifrost_lane_overlay.v3",
        "lane": "control",
        "locale": "lab",
        "backends": [
            {
                "backend_id": "control-chat",
                "endpoint_url": _URL,
                "served_model_id": "control-model",
                "parameter_count": "1B",
                "context_window": _POOL,
                "max_tokens": max_tokens,
                "timeout_ms": 1_000,
                "serving": serving,
            }
        ],
        "endpoint_capacity": [
            {
                "endpoint": "models.example.invalid:8000",
                "pool_tokens": _POOL,
                "parallel_slots": _SLOTS,
                "prompt_headroom_tokens": _HEADROOM,
            }
        ],
    }


def test_a_ceiling_that_exactly_fills_the_share_loads() -> None:
    overlay = ModelBifrostLaneOverlay.model_validate(_overlay(_CEILING))

    assert overlay.backends[0].max_tokens == _CEILING


@pytest.mark.parametrize("max_tokens", [65_536, _CEILING + 1])
@pytest.mark.parametrize("serving", [True, False])
def test_a_ceiling_past_the_share_is_refused(max_tokens: int, serving: bool) -> None:
    with pytest.raises(ValueError, match=f"over the {_CEILING} left"):
        ModelBifrostLaneOverlay.model_validate(_overlay(max_tokens, serving=serving))


def test_the_renderer_refuses_an_overlay_past_the_share(tmp_path: Path) -> None:
    base = tmp_path / "base.yaml"
    base.write_text(
        yaml.safe_dump(
            {
                "backends": [
                    {
                        "backend_id": "control-chat",
                        "model_name": "control-model",
                        "tier": "local",
                        "max_tokens": _POOL,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text(yaml.safe_dump(_overlay(65_536)), encoding="utf-8")

    with pytest.raises(ProtocolConfigurationError, match=f"over the {_CEILING} left"):
        render_bifrost_delegation_contract(
            source_path=base,
            overlay_path=overlay,
            target_path=tmp_path / "rendered.yaml",
            environ={},
            verify_endpoints=False,
        )
