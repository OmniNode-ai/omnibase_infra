# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The root conftest runs over a product tree older than the modules it resets.

dod-verify's control for an already-merged fix carries today's ``tests/`` onto that
fix's commit. An autouse reset that imports a module added later errors every test
there, so no bound check can pass at the fix (OMN-22607).
"""

from __future__ import annotations

import importlib.util
from types import ModuleType

import pytest

pytestmark = [pytest.mark.unit]

RESETS = (
    "_contract_topic_scans_start_empty",
    "_delegate_runs_in_the_test_process",
)


def _root_conftest(request: pytest.FixtureRequest) -> ModuleType:
    path = request.config.rootpath / "tests" / "conftest.py"
    plugin = request.config.pluginmanager.get_plugin(str(path))
    assert isinstance(plugin, ModuleType)
    return plugin


@pytest.mark.parametrize("name", RESETS)
def test_reset_does_nothing_when_its_module_is_absent(
    name: str, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    conftest = _root_conftest(request)
    reset = getattr(conftest, name).__wrapped__
    monkeypatch.setattr(conftest, "find_spec", lambda _name: None)
    arguments = (monkeypatch,) if name == "_delegate_runs_in_the_test_process" else ()

    assert reset(*arguments) is None


@pytest.mark.parametrize(
    "module",
    [
        "omnibase_infra.handlers.store_delegate_run_control",
        "omnibase_infra.models.event_bus.model_contract_topic_scan",
    ],
)
def test_reset_module_is_present_in_this_tree(module: str) -> None:
    # A rename would otherwise turn a reset into a silent no-op.
    assert importlib.util.find_spec(module) is not None
