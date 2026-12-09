# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Every module of node_setup_local_provision_effect imports from the published package (OMN-27052).

``runtime_gateway_store_compose.py`` also runs as a script from the gateway host
directory, where its sibling ``runtime_host_store_env`` is on ``sys.path``. Imported as
part of the installed package that sibling is not top level, so the import has to resolve
relative to the package first.
"""

from __future__ import annotations

import importlib
import pkgutil

import pytest

from omnibase_infra.nodes import node_setup_local_provision_effect as package

pytestmark = pytest.mark.unit

MODULES = sorted(
    info.name
    for info in pkgutil.iter_modules(package.__path__, f"{package.__name__}.")
    if not info.ispkg
)


def test_module_list_is_not_empty() -> None:
    assert f"{package.__name__}.runtime_gateway_store_compose" in MODULES


@pytest.mark.parametrize("module_name", MODULES)
def test_module_imports_as_package_member(module_name: str) -> None:
    importlib.import_module(module_name)
