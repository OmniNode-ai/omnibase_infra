# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Node packages ship no web-framework code (OMN-21288).

A node declares an ``http_route`` / ``http_routes`` block and a handler; the
runtime's HTTP ingress serves it. A node package that imports a web framework
is a second web app the runtime does not own. The baseline is empty and there
is no allowlist: the scan is the ratchet, and the planted-offender case proves
it can refuse.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
NODES = ROOT / "src" / "omnibase_infra" / "nodes"
FRAMEWORKS = frozenset(
    {
        "fastapi",
        "starlette",
        "flask",
        "sanic",
        "quart",
        "litestar",
        "bottle",
        "uvicorn",
        "hypercorn",
        "django",
        "tornado",
        "falcon",
    }
)


def web_framework_imports(source: str) -> list[str]:
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names = [node.module]
            if node.module == "aiohttp":
                names += [f"aiohttp.{alias.name}" for alias in node.names]
        else:
            continue
        found += [
            name
            for name in names
            if name.split(".")[0] in FRAMEWORKS
            or name == "aiohttp.web"
            or name.startswith("aiohttp.web.")
        ]
    return found


@pytest.mark.parametrize(
    "source",
    [
        "from fastapi import FastAPI\n",
        "import starlette.routing\n",
        "from aiohttp import web\n",
        "import aiohttp.web\n",
        "def f():\n    import flask\n",
    ],
)
def test_scan_refuses_planted_framework_import(source: str) -> None:
    assert web_framework_imports(source)


@pytest.mark.parametrize(
    "source",
    ["import aiohttp\n", "from aiohttp import ClientSession\n", "import json\n"],
)
def test_scan_accepts_clients_and_plain_code(source: str) -> None:
    assert web_framework_imports(source) == []


def test_node_packages_import_no_web_framework() -> None:
    files = sorted(NODES.rglob("*.py"))
    assert files, "positive control: the scan must read node files"
    offenders = {
        str(path.relative_to(ROOT)): hits
        for path in files
        if (hits := web_framework_imports(path.read_text(encoding="utf-8")))
    }
    assert offenders == {}, (
        "route through http_route/http_routes and the runtime ingress"
    )


def test_runtime_ingress_is_the_replacement_the_ratchet_points_to() -> None:
    from omnibase_infra.handlers.http_ingress import HttpIngress, routes_from_contract

    routes = routes_from_contract(
        {
            "http_route": {
                "methods": ["GET"],
                "path": "/v1/x",
                "auth": "anonymous",
                "handler": {"module": "m", "name": "H"},
            }
        }
    )
    assert [(r.methods, r.path) for r in routes] == [(("GET",), "/v1/x")]
    assert HttpIngress.declared([]) == ()
