# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The laptop bundle requires no lab or ops secret and has one model setting.

OMN-19496. AC1's falsifier is ``pytest tests/unit/docker/catalog -k
laptop_required_env``, so its tests live here under that name. AC4: the model
endpoint is one documented setting in ``docker/local.env.example``, the path of
the overlay file, and the endpoint itself is written once in that file.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path

import pytest

from omnibase_infra.docker.catalog.generator import generate_compose
from omnibase_infra.docker.catalog.resolver import CatalogResolver

pytestmark = pytest.mark.unit

_REPO = Path(__file__).resolve().parents[4]
_CATALOG_DIR = str(_REPO / "docker" / "catalog")
_ENV_TEMPLATE = _REPO / "docker" / "local.env.example"
_OVERLAY_TEMPLATE = _REPO / "docker" / "lane-overlays" / "local.bifrost.example.yaml"
_SETTING = "ONEX_LOCAL_BIFROST_OVERLAY"

#: Lab and ops credentials the profile must never require.
_FORBIDDEN_FRAGMENTS = (
    "DEPLOY_AGENT",
    "GITHUB",
    "LINEAR",
    "SLACK",
    "CI_CALLBACK",
    "INFISICAL",
    "KEYCLOAK",
    "SERVICE_CLIENT",
    "LLM_CODER",
    "LLM_DEEPSEEK",
    "LLM_EMBEDDING",
    "OPENROUTER",
    "GEMINI",
)

#: A compose interpolation the render cannot start without: ``${NAME:?...}`` or ``${NAME?...}``.
_REQUIRED_REFERENCE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*):?\?")

#: An env template key that would be a second place to set the model endpoint.
_ENDPOINT_KEY = re.compile(r"(LLM|MODEL|BIFROST).*(URL|ENDPOINT|OVERLAY)")


def _required_env(bundle: str) -> set[str]:
    return set(CatalogResolver(catalog_dir=_CATALOG_DIR).resolve([bundle]).required_env)


def _rendered_required_secrets(compose: Mapping[str, object]) -> list[str]:
    """Each ``service: NAME`` the render requires whose name is a lab or ops secret."""
    services = compose["services"]
    assert isinstance(services, dict)
    return sorted(
        {
            f"{service}: {name}"
            for service, svc in services.items()
            for name in _REQUIRED_REFERENCE.findall(
                json.dumps(svc.get("environment", {}))
            )
            for fragment in _FORBIDDEN_FRAGMENTS
            if fragment in name
        }
    )


def _render(bundle: str) -> Mapping[str, object]:
    return generate_compose(CatalogResolver(catalog_dir=_CATALOG_DIR).resolve([bundle]))


def _endpoint_settings(template: str) -> list[tuple[str, str]]:
    """Each ``(key, comment above it)`` of an env template that sets the endpoint."""
    settings: list[tuple[str, str]] = []
    comment: list[str] = []
    for line in template.splitlines():
        if line.startswith("#"):
            # A commented-out assignment is an offered setting too.
            key = line.lstrip("# ").partition("=")[0]
            if "=" in line and re.fullmatch(r"[A-Z0-9_]+", key):
                if _ENDPOINT_KEY.search(key):
                    settings.append((key, " ".join(comment)))
                continue
            comment.append(line.lstrip("# "))
            continue
        key, separator, _ = line.partition("=")
        if separator and _ENDPOINT_KEY.search(key):
            settings.append((key, " ".join(comment)))
        comment = []
    return settings


def test_laptop_required_env_names_no_lab_or_ops_secret() -> None:
    offenders = sorted(
        var
        for var in _required_env("local")
        for fragment in _FORBIDDEN_FRAGMENTS
        if fragment in var
    )
    assert offenders == []


def test_laptop_required_env_check_can_fail() -> None:
    """Positive control: the full runtime bundle does require lab and ops secrets."""
    assert {
        "DEPLOY_AGENT_HMAC_SECRET",
        "GITHUB_TOKEN",
        "LLM_CODER_URL",
    } <= _required_env("runtime")


def test_laptop_required_env_in_the_render_names_no_lab_or_ops_secret() -> None:
    """No service of the laptop profile refuses to start without a lab or ops
    secret, beyond what the bundle declares as required."""
    assert _rendered_required_secrets(_render("local")) == []


def test_laptop_required_env_render_check_can_fail() -> None:
    """Positive control: the full runtime bundle's render requires lab and ops secrets."""
    names = {
        hit.split(": ", 1)[1] for hit in _rendered_required_secrets(_render("runtime"))
    }
    assert {"DEPLOY_AGENT_HMAC_SECRET", "GITHUB_TOKEN"} <= names


def test_model_endpoint_setting_is_one_documented_key_of_the_env_template() -> None:
    settings = _endpoint_settings(_ENV_TEMPLATE.read_text(encoding="utf-8"))
    assert [key for key, _ in settings] == [_SETTING]
    assert _OVERLAY_TEMPLATE.relative_to(_REPO).as_posix() in settings[0][1]


def test_model_endpoint_setting_check_can_fail() -> None:
    """Positive control: a second endpoint key, live or commented out, is reported."""
    template = _ENV_TEMPLATE.read_text(encoding="utf-8")
    for second in ("LLM_CODER_URL=http://x", "# LLM_CODER_URL=http://x"):
        keys = [key for key, _ in _endpoint_settings(f"{template}\n{second}\n")]
        assert keys == [_SETTING, "LLM_CODER_URL"]


def test_model_endpoint_setting_names_a_file_that_writes_the_url_once() -> None:
    body = "\n".join(
        line
        for line in _OVERLAY_TEMPLATE.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    )
    assert len(re.findall(r"https?://", body)) == 1
