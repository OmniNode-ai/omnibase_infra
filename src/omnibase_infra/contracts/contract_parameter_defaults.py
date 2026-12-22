# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Read the packaged contract defaults for runtime parameters (OMN-28055).

Each name below is one section of ``runtime_parameter_defaults.yaml``. A missing
section, or a value that is not a positive number or a non-empty string, raises:
code never substitutes a value of its own.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

import yaml

_PARAMETERS_FILE: Final[Path] = (
    Path(__file__).resolve().parent / "runtime_parameter_defaults.yaml"
)
_DOCUMENT: Final[dict[str, Any]] = yaml.safe_load(
    _PARAMETERS_FILE.read_text(encoding="utf-8")
)


def _checked(name: str, value: object) -> Any:
    if isinstance(value, dict) and value:
        return {key: _checked(f"{name}.{key}", item) for key, item in value.items()}
    if isinstance(value, str) and value:
        return value
    if isinstance(value, int | float) and not isinstance(value, bool) and value > 0:
        return value
    raise ValueError(
        f"{_PARAMETERS_FILE}: {name} must be a positive number or a string"
    )


def section(name: str) -> dict[str, Any]:
    """Return the checked values of the section ``name``."""
    if name not in _DOCUMENT:
        raise ValueError(f"{_PARAMETERS_FILE} must declare {name}")
    checked: dict[str, Any] = _checked(name, _DOCUMENT[name])
    return checked


BUS: Final = section("event_bus_kafka")
TRANSPORT: Final = section("kafka_transport")
DEMAND: Final = section("topic_demand_source")
WIRING: Final = section("auto_wiring")
KERNEL: Final = section("service_kernel")
POOL: Final = section("prepr_runtime_pool")
