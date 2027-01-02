# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""outer_field_never_lost: the decision by itself, against hand answers (OMN-28674).

The answers in ``hand_answers.json`` were written before any code that decides.
"""

from __future__ import annotations

from typing import Any

import pytest
import yaml

from omnibase_infra.models.dispatch.model_materialized_dispatch import (
    ModelMaterializedDispatch,
)
from omnibase_infra.runtime.auto_wiring.handler_wiring import (
    _ENVELOPE_MARKER_KEYS,
)
from tests.helpers.unwrap_loss_checks import (
    NOT_BUILT,
    WRAPPER_KEYS,
    envelope_field_names,
    hand_answers,
    handler_class,
    layout,
    load,
    request_model,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("row", hand_answers(), ids=lambda row: row["id"])
def test_outer_field_never_lost_judgement(row: dict[str, Any]) -> None:
    handler = handler_class()()
    registered = row["registered"]
    request = request_model()(
        outer_keys=frozenset(row["outer"]),
        inner_keys=frozenset(row["inner"]),
        envelope_field_names=envelope_field_names(),
        wrapper_keys=WRAPPER_KEYS,
        marker_keys=_ENVELOPE_MARKER_KEYS,
        registered_wire_keys=None if registered is None else frozenset(registered),
    )
    level = handler.handle(request).judge_level
    assert str(level.verdict) == row["verdict"], row["reason"]
    assert level.transport_keys == frozenset(row["transport"]), row["reason"]
    assert level.domain_keys_lost == frozenset(row["lost"]), row["reason"]
    assert level.unknown_keys == frozenset(row["unknown"]), row["reason"]


def test_outer_field_never_lost_wrapper_keys_match_the_wrapper_model() -> None:
    package = load(layout()["node_package"])
    assert package.__file__ is not None, NOT_BUILT
    path = package.__file__.rsplit("/", 1)[0] + "/contract.yaml"
    with open(path, encoding="utf-8") as stream:
        declared = yaml.safe_load(stream)["metadata"]["declared_wrapper_keys"]
    aliases = {
        field.alias
        for field in ModelMaterializedDispatch.model_fields.values()
        if field.alias
    }
    assert set(declared["keys"]) == aliases == set(WRAPPER_KEYS)
    assert declared["source_model"].endswith(".ModelMaterializedDispatch")
