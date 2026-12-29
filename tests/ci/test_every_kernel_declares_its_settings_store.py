# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Every place that starts a kernel names a settings store or states it has none (OMN-28606).

A kernel that opens a shared database pool reads the pool's connection limit from the
settings store, and refuses when its profile neither names a store nor states that it
has none (OMN-19415). This file reads each compose stack the way compose merges it, the
service catalog and the workflow boots, and fails on a kernel declared without either.

A kernel here is a service that runs the runtime image's own command, or one of the
consumer processes that open those pools themselves. The compose files are found from
the directory, so a new one is judged the day it appears.
"""

from __future__ import annotations

import re
from functools import cache
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.helpers.lane_overlay_fixtures import load_compose

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[2]
DOCKER = REPO / "docker"
CATALOG = DOCKER / "catalog" / "services"
WORKFLOWS = REPO / ".github" / "workflows"

KIND = "ONEX_SETTINGS_STORE_KIND"
ABSENT = "ONEX_SETTINGS_STORE_ABSENT"

_POOL_CONSUMERS = tuple(
    f"omnibase_infra.services.observability.{name}.consumer"
    for name in ("context_audit", "skill_lifecycle", "infra_routing_decisions")
)
_STARTED_PROFILES = {"runtime", "full"}
_LAUNCH = re.compile(r"\bonex-runtime(?![\w-])\s*(>|&|$)", re.MULTILINE)


_BASE = "docker-compose.infra.yml"
_DEV = (_BASE, "docker-compose.dev-lane.yml")
# Files that are read over the dev overlay, not over the base file alone.
_ON_DEV = re.compile(
    r"docker-compose\.(dev-\d+|dev-tenant-fold|partner-cognee|prepr)\.yml"
)


@cache
def _stacks() -> dict[str, tuple[str, ...]]:
    """Every way a compose file of this repository can start a kernel.

    Found from the directory, so a new file is judged the day it appears. An overlay that
    declares a kernel, or touches one of the files it layers on, is read over them; a
    file that runs by itself (it brings its own database, or it joins another host's
    lane) is also read alone.
    """
    stacks: dict[str, tuple[str, ...]] = {"base": (_BASE,), "dev": _DEV}
    for path in sorted(DOCKER.glob("*.yml")):
        name = path.name
        if name in _DEV:
            continue
        own = set(_services(name))
        alone = bool(_kernels((name,)))
        member = "member" in name
        if not member:
            layers = _DEV if _ON_DEV.fullmatch(name) else (_BASE,)
            if alone or own & set(_kernels(layers)):
                stacks[f"layered:{name}"] = (*layers, name)
        if alone and (member or "image" in (_services(name).get("postgres") or {})):
            stacks[f"alone:{name}"] = (name,)
    return stacks


def _environment(service: dict[str, Any]) -> dict[str, Any]:
    env = service.get("environment") or {}
    if isinstance(env, list):
        return {k: v for k, _, v in (item.partition("=") for item in env)}
    return dict(env)


@cache
def _services(file: str) -> dict[str, Any]:
    return load_compose(DOCKER / file).get("services") or {}


def _merged(files: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """The layers' services, environment merged key by key as compose does."""
    merged: dict[str, dict[str, Any]] = {}
    for file in files:
        for name, service in (
            load_compose(DOCKER / file).get("services") or {}
        ).items():
            service = service or {}
            target = merged.setdefault(name, {"environment": {}})
            target["environment"].update(_environment(service))
            for key in ("command", "entrypoint", "profiles"):
                if key in service:
                    target[key] = service[key]
    return merged


def _is_kernel(service: dict[str, Any]) -> bool:
    command = f"{service.get('command') or ''} {service.get('entrypoint') or ''}"
    if any(module in command for module in _POOL_CONSUMERS):
        return True
    env = service["environment"]
    runtime = "RUNTIME_PROFILE" in env or "ONEX_GROUP_ID" in env
    return runtime and (not command.strip() or "onex-runtime" in command)


def _declaration(env: dict[str, Any]) -> str:
    """``store``, ``absent``, or what is wrong with the declaration."""
    kind = str(env.get(KIND) or "").strip()
    stated = str(env.get(ABSENT) or "").strip()
    if kind and stated:
        return "both a store and its absence"
    if kind:
        return "store"
    if stated == "true":
        return "absent"
    return "neither a store nor its absence" if not stated else "an unknown statement"


def _kernels(files: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    return {n: s for n, s in _merged(files).items() if _is_kernel(s)}


def test_the_check_refuses_a_kernel_that_declares_neither_or_both() -> None:
    assert _is_kernel({"environment": {"RUNTIME_PROFILE": "main"}})
    assert _declaration({}) == "neither a store nor its absence"
    assert _declaration({ABSENT: ""}) == "neither a store nor its absence"
    assert _declaration({ABSENT: "yes"}) == "an unknown statement"
    assert _declaration({KIND: "k", ABSENT: "true"}) == "both a store and its absence"


def test_the_stacks_found_include_every_lane_file_kind() -> None:
    stacks = _stacks()
    assert "base" in stacks and "dev" in stacks
    assert any(name.startswith("alone:") for name in stacks)
    assert any(name.startswith("layered:") for name in stacks)


@pytest.mark.parametrize("stack", _stacks())
def test_every_compose_kernel_declares_its_settings_store(stack: str) -> None:
    wrong = {
        name: found
        for name, service in _kernels(_stacks()[stack]).items()
        if (found := _declaration(service["environment"])) not in ("store", "absent")
    }
    assert not wrong, f"{stack}: {wrong}"


def _started(files: tuple[str, ...]) -> dict[str, str]:
    """The declaration of each kernel a plain bring-up of the stack starts."""
    return {
        name: _declaration(service["environment"])
        for name, service in _kernels(files).items()
        if not service.get("profiles") or _STARTED_PROFILES & set(service["profiles"])
    }


def _store_stacks() -> list[str]:
    return [n for n, f in _stacks().items() if "store" in _started(f).values()]


def test_the_dev_stack_is_read_as_a_lane_with_a_store() -> None:
    assert "dev" in _store_stacks()


@pytest.mark.parametrize("stack", _store_stacks())
def test_a_lane_with_a_store_states_no_absence_for_what_it_starts(
    stack: str,
) -> None:
    """A kernel a store lane starts must not inherit the base file's statement."""
    started = _started(_stacks()[stack])
    assert set(started.values()) == {"store"}, f"{stack}: {started}"


def test_every_catalog_kernel_declares_its_settings_store() -> None:
    kernels: dict[str, str] = {}
    for path in sorted(CATALOG.glob("*.yaml")):
        manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
        command = str(manifest.get("command") or "")
        own_command = not command and str(manifest.get("image")).startswith("runtime:")
        if own_command or any(module in command for module in _POOL_CONSUMERS):
            kernels[path.stem] = _declaration(manifest.get("hardcoded_env") or {})
    assert "omninode-runtime" in kernels
    wrong = {n: d for n, d in kernels.items() if d not in ("store", "absent")}
    assert not wrong, f"catalog: {wrong}"


def test_every_workflow_boot_declares_its_settings_store() -> None:
    boots: dict[str, str] = {}
    for path in sorted(WORKFLOWS.glob("*.yml")):
        workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
        for job_id, job in (workflow.get("jobs") or {}).items():
            for step in job.get("steps") or []:
                if _LAUNCH.search(str(step.get("run") or "")):
                    env = {
                        **(workflow.get("env") or {}),
                        **(job.get("env") or {}),
                        **(step.get("env") or {}),
                    }
                    key = f"{path.name}:{job_id}:{step.get('name')}"
                    boots[key] = _declaration(env)
    assert boots, "no workflow boot was found, so the check read nothing"
    wrong = {n: d for n, d in boots.items() if d not in ("store", "absent")}
    assert not wrong, f"workflow boots: {wrong}"


@pytest.mark.live_contact(
    "tests/ci/fixtures/ci_live_contact/merge_queue_boot_settings_store_omn28606.json"
)
def test_the_recorded_merge_queue_boot_came_up_on_the_stated_declaration(
    recorded_response: dict[str, Any],
) -> None:
    """Both kernels of the merge queue boot were really booted with what it states.

    The recording holds what each launch step was given and what ``/health`` answered.
    A launch step that states something else than the recorded boot needs a new one.
    """
    workflow = WORKFLOWS / "reusable-runtime-boot.yml"
    steps = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]["boot"][
        "steps"
    ]
    launches = {
        step["name"]: step.get("env") or {}
        for step in steps
        if _LAUNCH.search(str(step.get("run") or ""))
    }
    recorded = recorded_response["launches"]
    assert set(launches) == set(recorded)
    for name, env in launches.items():
        boot = recorded[name]
        assert [env.get(k) for k in (KIND, ABSENT)] == [
            boot["env"].get(k) for k in (KIND, ABSENT)
        ], name
        for answer in (boot["health_initial"], boot["health_after_hold"]):
            assert answer["status"] == "healthy", name
            assert answer["is_running"] is True, name
