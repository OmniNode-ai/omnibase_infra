# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-17427: the Kafka transport import does not load every infra error module.

A work-ledger point read imports ``omnibase_infra.event_bus.kafka_transport``, which
imports ``omnibase_infra.errors``. That package ``__init__`` imported all 50 error
modules eagerly, among them ``error_chain_propagation`` and, through it,
``omnibase_infra.models.validation`` (about 70 ms of the client's imports in a lab pod,
measured 2026-12-18 with ``python -X importtime``), none of which a bus read raises or
needs. The package now exports its names lazily, so a name is imported when it is used.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys

import pytest

import omnibase_infra.errors as errors_package

pytestmark = pytest.mark.unit

#: Modules a bus read must not load: the chain-propagation error and its model tree.
_UNUSED_ON_BUS_READ = (
    "omnibase_infra.errors.error_chain_propagation",
    "omnibase_infra.models.validation",
)


def _loaded_after(code: str) -> list[str]:
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    loaded: list[str] = json.loads(done.stdout.strip().splitlines()[-1])
    return loaded


def test_kafka_transport_import_loads_no_unused_error_modules() -> None:
    code = f"""
import json, sys
import omnibase_infra.event_bus.kafka_transport
print(json.dumps([m for m in {list(_UNUSED_ON_BUS_READ)!r} if m in sys.modules]))
"""
    assert _loaded_after(code) == []


def test_errors_package_import_loads_no_error_module_until_a_name_is_used() -> None:
    code = """
import json, sys
import omnibase_infra.errors
print(json.dumps(sorted(
    m for m in sys.modules
    if m.startswith("omnibase_infra.errors.") and m != "omnibase_infra.errors.__init__"
)))
"""
    assert _loaded_after(code) == []


def test_every_exported_name_resolves_to_its_defining_module() -> None:
    for name in errors_package.__all__:
        value = getattr(errors_package, name)
        defining = importlib.import_module(errors_package._LAZY_EXPORTS[name])
        assert value is getattr(defining, name), name


def test_a_name_is_still_importable_with_from_import() -> None:
    from omnibase_infra.errors import ChainPropagationError
    from omnibase_infra.errors.error_chain_propagation import (
        ChainPropagationError as Direct,
    )

    assert ChainPropagationError is Direct


def test_an_unknown_name_raises_attribute_error() -> None:
    missing = "NoSuchError"
    with pytest.raises(AttributeError):
        getattr(errors_package, missing)
