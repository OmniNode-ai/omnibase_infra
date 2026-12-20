# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Installed unit files are compared to the tracked copies (OMN-20037).

omnibase_infra#4125 (OMN-19522) fixed the tracked deploy-agent-dev.service PATH,
but the copy installed on the lab host predated it, so every job failed for two
days. ``deploy_agent.unit_drift`` reads a declared manifest, compares tracked and
installed bytes, and reports OK / DRIFT / MISSING. It only reads, except
``sync_own_unit``, which the agent's self-update calls to re-install its own unit.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pytest
from aiohttp.test_utils import TestClient, TestServer
from deploy_agent import unit_drift
from deploy_agent.agent import _unit_drift_report
from deploy_agent.executor import load_dev_boot_guard
from deploy_agent.health import create_health_app
from deploy_agent.job_state import JobStore
from deploy_agent.unit_drift import (
    EnumUnitStatus,
    ModelUnitEntry,
    check_units,
    has_drift,
    load_manifest,
    own_unit_name_from_cgroup,
    sync_own_unit,
)

_REPO_ROOT = Path(__file__).resolve().parents[4]


def _no_store_check(text: str, home: Path) -> None:
    return None


_NO_STORE_CHECK = _no_store_check
_HOST = "labhost"


def _entry(
    name: str = "x.service", *, installed: str = "~/units/x.service"
) -> ModelUnitEntry:
    return ModelUnitEntry(
        name=name, tracked=f"tracked/{name}", installed=installed, hosts=[_HOST]
    )


def _tree(tmp_path: Path, tracked: str, installed: str | None) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    (repo / "tracked").mkdir(parents=True)
    (repo / "tracked" / "x.service").write_text(tracked)
    home = tmp_path / "home"
    (home / "units").mkdir(parents=True)
    if installed is not None:
        (home / "units" / "x.service").write_text(installed)
    return repo, home


@pytest.mark.unit
def test_identical_copy_is_ok_and_a_differing_copy_is_drift(tmp_path: Path) -> None:
    repo, home = _tree(tmp_path, "PATH=a\n", "PATH=a\n")
    ok = check_units([_entry()], repo_root=repo, hostname=_HOST, home=home)
    assert [r.status for r in ok] == [EnumUnitStatus.OK]
    assert not has_drift(ok)

    (home / "units" / "x.service").write_text("PATH=stale\n")
    drift = check_units([_entry()], repo_root=repo, hostname=_HOST, home=home)
    assert [r.status for r in drift] == [EnumUnitStatus.DRIFT]
    assert has_drift(drift)


@pytest.mark.unit
def test_absent_installed_copy_on_a_declared_host_is_missing(tmp_path: Path) -> None:
    repo, home = _tree(tmp_path, "a\n", None)
    results = check_units([_entry()], repo_root=repo, hostname=_HOST, home=home)
    assert [r.status for r in results] == [EnumUnitStatus.MISSING]
    assert has_drift(results)


@pytest.mark.unit
def test_an_entry_for_another_host_is_not_applicable_and_not_drift(
    tmp_path: Path,
) -> None:
    repo, home = _tree(tmp_path, "a\n", "different\n")
    results = check_units([_entry()], repo_root=repo, hostname="other", home=home)
    assert [r.status for r in results] == [EnumUnitStatus.NOT_APPLICABLE]
    assert not has_drift(results)


@pytest.mark.unit
def test_installed_override_points_an_entry_at_a_backup_file(tmp_path: Path) -> None:
    repo, home = _tree(tmp_path, "new\n", "new\n")
    backup = tmp_path / "x.service.bak-pre-fix"
    backup.write_text("old\n")
    results = check_units(
        [_entry()],
        repo_root=repo,
        hostname=_HOST,
        home=home,
        overrides={"x.service": backup},
    )
    assert results[0].status is EnumUnitStatus.DRIFT
    assert results[0].installed_path == backup


@pytest.mark.unit
def test_the_shipped_manifest_loads_and_every_tracked_file_exists() -> None:
    entries = load_manifest(_REPO_ROOT / "deploy" / "unit-drift-manifest.yaml")
    assert entries, "manifest must declare units"
    names = [e.name for e in entries]
    assert "deploy-agent-dev.service" in names
    for entry in entries:
        assert (_REPO_ROOT / entry.tracked).is_file(), entry.tracked


_DISK_GC_INSTALLER = _REPO_ROOT / "deploy" / "disk-gc" / "install-disk-gc.sh"


def _disk_gc_entry() -> ModelUnitEntry:
    entries = load_manifest(_REPO_ROOT / "deploy" / "unit-drift-manifest.yaml")
    return next(entry for entry in entries if entry.name == "onex-disk-gc.service")


def _registry_with_disk_gc_scripts(root: Path) -> Path:
    scripts = root / "omnibase_infra" / "scripts"
    scripts.mkdir(parents=True)
    for name in ("disk-gc.sh", "docker-volume-gc.sh", "disk-watermark-check.sh"):
        (scripts / name).write_text("#!/bin/sh\n")
    return root


def _install_with_the_installers_renderer(root: Path, destination: Path) -> None:
    """Run the installer's own render heredoc, not a copy of its logic (OMN-20210)."""
    installer = _DISK_GC_INSTALLER.read_text()
    renderer = installer.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    subprocess.run(
        [
            sys.executable,
            "-c",
            renderer,
            str(_REPO_ROOT / _disk_gc_entry().tracked),
            str(destination),
            str(root),
        ],
        check=True,
    )


@pytest.mark.unit
@pytest.mark.parametrize("root_name", ["registry", 'registry%with"quote\\backslash'])
def test_disk_gc_service_installed_by_its_installer_is_ok(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, root_name: str
) -> None:
    entry = _disk_gc_entry()
    root = _registry_with_disk_gc_scripts(tmp_path / root_name)
    installed = tmp_path / "onex-disk-gc.service"
    _install_with_the_installers_renderer(root, installed)
    monkeypatch.setenv("UNIT_DRIFT_REGISTRY_ROOT", str(root))
    kwargs = {
        "repo_root": _REPO_ROOT,
        "hostname": entry.hosts[0],
        "home": tmp_path,
        "overrides": {entry.name: installed},
    }
    assert check_units([entry], **kwargs)[0].status is EnumUnitStatus.OK

    installed.write_bytes((_REPO_ROOT / entry.tracked).read_bytes())
    assert check_units([entry], **kwargs)[0].status is EnumUnitStatus.DRIFT


@pytest.mark.unit
@pytest.mark.parametrize("registry_root", [None, "relative/registry"])
def test_rendered_unit_requires_an_absolute_registry_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registry_root: str | None
) -> None:
    if registry_root is None:
        monkeypatch.delenv("UNIT_DRIFT_REGISTRY_ROOT", raising=False)
    else:
        monkeypatch.setenv("UNIT_DRIFT_REGISTRY_ROOT", registry_root)
    entry = _disk_gc_entry()
    with pytest.raises(ValueError, match="UNIT_DRIFT_REGISTRY_ROOT"):
        check_units(
            [entry], repo_root=_REPO_ROOT, hostname=entry.hosts[0], home=tmp_path
        )


@pytest.mark.unit
def test_rendered_unit_without_the_named_default_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, home = _tree(tmp_path, "[Service]\nType=oneshot\n", "[Service]\n")
    monkeypatch.setenv("UNIT_DRIFT_REGISTRY_ROOT", str(tmp_path / "registry"))
    entry = _entry().model_copy(update={"render_registry_root_env": "OMNI_HOME"})
    with pytest.raises(ValueError, match="no OMNI_HOME default"):
        check_units([entry], repo_root=repo, hostname=_HOST, home=home)


@pytest.mark.unit
def test_an_entry_has_one_renderer() -> None:
    with pytest.raises(ValueError, match="exclusive"):
        ModelUnitEntry(
            name="x.service",
            tracked="tracked/x.service",
            installed="~/x.service",
            hosts=[_HOST],
            render_script="render.sh",
            render_registry_root_env="OMNI_HOME",
        )


@pytest.mark.unit
def test_cli_exits_nonzero_and_prints_a_drift_line(tmp_path: Path) -> None:
    repo, home = _tree(tmp_path, "new\n", "old\n")
    manifest = repo / "manifest.yaml"
    manifest.write_text(
        "units:\n"
        "  - name: x.service\n"
        "    tracked: tracked/x.service\n"
        "    installed: ~/units/x.service\n"
        f"    hosts: [{_HOST}]\n"
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "deploy_agent.unit_drift",
            "--manifest",
            str(manifest),
            "--repo-root",
            str(repo),
            "--hostname",
            _HOST,
            "--home",
            str(home),
            "--json",
        ],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[2],
        check=False,
    )
    assert proc.returncode == 1, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["drift"] is True
    assert payload["units"][0]["status"] == "DRIFT"


@pytest.mark.unit
def test_own_unit_name_is_read_from_the_cgroup_path() -> None:
    cgroup = (
        "0::/user.slice/user-1000.slice/user@1000.service/app.slice/"
        "deploy-agent-dev.service\n"
    )
    assert own_unit_name_from_cgroup(cgroup) == "deploy-agent-dev.service"
    assert own_unit_name_from_cgroup("0::/init.scope\n") is None


@pytest.mark.unit
def test_self_update_sync_installs_the_tracked_unit_keeps_a_backup_and_reloads(
    tmp_path: Path,
) -> None:
    repo, home = _tree(tmp_path, "PATH=new\n", "PATH=stale\n")
    calls: list[list[str]] = []

    def runner(cmd: list[str]) -> int:
        calls.append(cmd)
        return 0

    changed = sync_own_unit(
        [_entry()],
        unit_name="x.service",
        repo_root=repo,
        hostname=_HOST,
        home=home,
        runner=runner,
        stamp="20260929T000000Z",
        store_check=_NO_STORE_CHECK,
    )
    assert changed is True
    installed = home / "units" / "x.service"
    assert installed.read_text() == "PATH=new\n"
    backup = home / "units" / "x.service.bak-unit-drift-20260929T000000Z"
    assert backup.read_text() == "PATH=stale\n"
    assert ["systemctl", "--user", "daemon-reload"] in calls


@pytest.mark.unit
def test_self_update_sync_does_nothing_when_the_copies_match_or_unit_unknown(
    tmp_path: Path,
) -> None:
    repo, home = _tree(tmp_path, "same\n", "same\n")
    calls: list[list[str]] = []

    def runner(cmd: list[str]) -> int:
        calls.append(cmd)
        return 0

    kwargs = {
        "repo_root": repo,
        "hostname": _HOST,
        "home": home,
        "runner": runner,
        "stamp": "s",
        "store_check": _NO_STORE_CHECK,
    }
    assert sync_own_unit([_entry()], unit_name="x.service", **kwargs) is False
    assert sync_own_unit([_entry()], unit_name=None, **kwargs) is False
    assert sync_own_unit([_entry()], unit_name="other.service", **kwargs) is False
    assert calls == []


@pytest.mark.unit
def test_self_update_sync_does_not_restart_when_the_reload_fails(
    tmp_path: Path,
) -> None:
    repo, home = _tree(tmp_path, "new\n", "old\n")
    with pytest.raises(RuntimeError, match="daemon-reload"):
        sync_own_unit(
            [_entry()],
            unit_name="x.service",
            repo_root=repo,
            hostname=_HOST,
            home=home,
            runner=lambda cmd: 1,
            stamp="s",
            store_check=_NO_STORE_CHECK,
        )


_IDENTITY = (
    "INFISICAL_ADDR=http://store.invalid:8080\n"
    "INFISICAL_PROJECT_ID=p\nINFISICAL_ENVIRONMENT_SLUG=dev\n"
    "INFISICAL_CLIENT_ID=c\nINFISICAL_CLIENT_SECRET=s\n"
)
_VALUE = "value-that-must-never-print"


def _unit_naming(*names: str) -> str:
    return (
        "[Service]\nExecStart=/usr/bin/python3 /x/runtime_host_store_env.py "
        f"%h/.omnibase/.env --folder /shared/env --timeout-seconds 10 {' '.join(names)} "
        "-- /x/launch.sh\n"
    )


def _reader() -> ModuleType:
    return load_dev_boot_guard(
        "nodes.node_setup_local_provision_effect.runtime_host_store_env"
    )


def _store_holding(monkeypatch: pytest.MonkeyPatch, *held: str) -> ModuleType:
    reader = _reader()

    def call(
        method: str, url: str, headers: object, body: object, timeout: float
    ) -> dict[str, object]:
        if method == "POST":
            return {"accessToken": "t"}
        if any(f"/raw/{key}?" in url for key in held):
            return {"secret": {"secretValue": _VALUE}}
        raise OSError("store answered HTTP 404")

    monkeypatch.setattr(reader, "_call", call)
    return reader


def _sync(repo: Path, home: Path, reader: ModuleType, calls: list[list[str]]) -> bool:
    (home / ".omnibase").mkdir(exist_ok=True)
    (home / ".omnibase" / ".env").write_text(_IDENTITY)
    return sync_own_unit(
        [_entry()],
        unit_name="x.service",
        repo_root=repo,
        hostname=_HOST,
        home=home,
        runner=lambda cmd: calls.append(cmd) or 0,
        stamp="s",
        store_check=reader.refuse_absent_store_names,
    )


@pytest.mark.unit
def test_a_unit_naming_an_absent_store_key_is_refused_and_the_running_unit_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    running = "PATH=stale\n"
    repo, home = _tree(tmp_path, _unit_naming("HELD_KEY", "ABSENT_KEY"), running)
    reader = _store_holding(monkeypatch, "HELD_KEY")
    calls: list[list[str]] = []
    with pytest.raises(_reader().UnitStoreNamesAbsentError) as refusal:
        _sync(repo, home, reader, calls)
    text = str(refusal.value)
    assert "ABSENT_KEY" in text
    assert "/shared/env" in text
    assert "HELD_KEY" not in text
    assert _VALUE not in text
    installed = home / "units" / "x.service"
    assert installed.read_text() == running
    assert list(installed.parent.glob("*bak-unit-drift*")) == []
    assert calls == []


@pytest.mark.unit
def test_a_unit_whose_store_names_are_all_held_installs_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    new = _unit_naming("HELD_KEY", "OTHER_KEY")
    repo, home = _tree(tmp_path, new, "PATH=stale\n")
    reader = _store_holding(monkeypatch, "HELD_KEY", "OTHER_KEY")
    calls: list[list[str]] = []
    assert _sync(repo, home, reader, calls) is True
    assert (home / "units" / "x.service").read_text() == new
    assert ["systemctl", "--user", "daemon-reload"] in calls


@pytest.mark.unit
async def test_route_serves_the_drift_report(tmp_path: Path) -> None:
    store = JobStore(state_dir=tmp_path / "jobs")
    report = {"drift": True, "units": [{"name": "x.service", "status": "DRIFT"}]}
    app = create_health_app(store, lambda: "idle", get_unit_drift=lambda: report)
    async with TestClient(TestServer(app)) as client:
        resp = await client.get("/unit-drift")
        assert resp.status == 200
        assert await resp.json() == report


@pytest.mark.unit
async def test_route_without_a_provider_says_indeterminate_not_clean(
    tmp_path: Path,
) -> None:
    store = JobStore(state_dir=tmp_path / "jobs")
    app = create_health_app(store, lambda: "idle")
    async with TestClient(TestServer(app)) as client:
        resp = await client.get("/unit-drift")
        body = await resp.json()
        assert body["drift"] is None
        assert unit_drift.INDETERMINATE_REASON in body["reason"]


@pytest.mark.unit
@pytest.mark.parametrize(
    "script",
    [
        "disk-gc.sh",
        "docker-volume-gc.sh",
        "disk-watermark-check.sh",
        "buildx-orphan-sweep.sh",
        "runner-disk-admission-restore.sh",
        "onex-build-loop-trigger.sh",
        "monitor_logs.py",
    ],
)
def test_scheduled_scripts_detect_stale_installed_bytes(
    tmp_path: Path, script: str
) -> None:
    entries = load_manifest(_REPO_ROOT / "deploy" / "unit-drift-manifest.yaml")
    entry = next((entry for entry in entries if entry.name == script), None)
    assert entry is not None, f"scheduled script is unobserved: {script}"
    assert entry.tracked == f"scripts/{script}"
    assert "omninode-pc" in entry.hosts
    expected = (_REPO_ROOT / entry.tracked).read_bytes()
    installed = tmp_path / script
    installed.write_bytes(expected)
    kwargs = {
        "repo_root": _REPO_ROOT,
        "hostname": "omninode-pc",
        "home": tmp_path,
        "overrides": {script: installed},
    }
    matching = check_units([entry], **kwargs)
    assert matching[0].status is EnumUnitStatus.OK
    assert not has_drift(matching)
    installed.write_bytes(expected + b"\n# stale installed revision\n")
    stale = check_units([entry], **kwargs)
    assert stale[0].status is EnumUnitStatus.DRIFT
    assert has_drift(stale)


@pytest.mark.unit
def test_registry_bound_script_uses_declared_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, home = _tree(tmp_path, "new\n", None)
    registry = tmp_path / "registry"
    registry.mkdir()
    installed = registry / "installed.sh"
    installed.write_text("new\n")
    monkeypatch.setenv("UNIT_DRIFT_REGISTRY_ROOT", str(registry))
    monkeypatch.setenv("OMNI_HOME", str(tmp_path / "deploy-source"))
    entry = _entry(installed="{registry_root}/installed.sh")
    results = check_units([entry], repo_root=repo, hostname=_HOST, home=home)
    assert results[0].installed_path == installed
    assert results[0].status is EnumUnitStatus.OK
    installed.write_text("old\n")
    assert (
        check_units([entry], repo_root=repo, hostname=_HOST, home=home)[0].status
        is EnumUnitStatus.DRIFT
    )


@pytest.mark.unit
def test_registry_bound_script_refuses_an_undeclared_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, home = _tree(tmp_path, "new\n", None)
    monkeypatch.delenv("UNIT_DRIFT_REGISTRY_ROOT", raising=False)
    with pytest.raises(ValueError, match="UNIT_DRIFT_REGISTRY_ROOT"):
        check_units(
            [_entry(installed="{registry_root}/installed.sh")],
            repo_root=repo,
            hostname=_HOST,
            home=home,
        )


@pytest.mark.unit
def test_registry_binding_is_not_required_for_another_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, home = _tree(tmp_path, "new\n", None)
    monkeypatch.delenv("UNIT_DRIFT_REGISTRY_ROOT", raising=False)
    results = check_units(
        [_entry(installed="{registry_root}/installed.sh")],
        repo_root=repo,
        hostname="other",
        home=home,
    )
    assert results[0].status is EnumUnitStatus.NOT_APPLICABLE
    assert not has_drift(results)


@pytest.mark.unit
@pytest.mark.parametrize("bound", [True, False])
def test_health_provider_resolves_registry_scripts_and_reports_missing_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bound: bool
) -> None:
    repo, home = _tree(tmp_path, "new\n", None)
    agent_dir = repo / "scripts" / "deploy-agent"
    agent_dir.mkdir(parents=True)
    (repo / "deploy").mkdir()
    (repo / "deploy" / "unit-drift-manifest.yaml").write_text(
        "units:\n  - name: installed.sh\n    tracked: tracked/x.service\n"
        "    installed: '{registry_root}/installed.sh'\n    hosts: [labhost]\n"
    )
    registry = tmp_path / "registry"
    registry.mkdir()
    (registry / "installed.sh").write_text("old\n")
    monkeypatch.setenv("DEPLOY_AGENT_DIR", str(agent_dir))
    monkeypatch.setenv("OMNI_HOME", str(tmp_path / "deploy-source"))
    if bound:
        monkeypatch.setenv("UNIT_DRIFT_REGISTRY_ROOT", str(registry))
    else:
        monkeypatch.delenv("UNIT_DRIFT_REGISTRY_ROOT", raising=False)
    with (
        patch("deploy_agent.agent.socket.gethostname", return_value=_HOST),
        patch.object(Path, "home", return_value=home),
    ):
        payload = _unit_drift_report()
    if bound:
        assert payload["drift"] is True
        assert payload["units"][0]["installed_path"] == str(registry / "installed.sh")
        assert payload["units"][0]["status"] == "DRIFT"
    else:
        assert payload["drift"] is None
        assert "UNIT_DRIFT_REGISTRY_ROOT" in payload["reason"]


@pytest.mark.unit
def test_dev_agent_declares_and_protects_registry_binding() -> None:
    unit = (
        _REPO_ROOT / "scripts/deploy-agent/deploy/deploy-agent-dev.service"
    ).read_text()
    declarations = [
        line for line in unit.splitlines() if line.startswith("Environment=")
    ]
    root = next(
        line
        for line in declarations
        if line.startswith("Environment=UNIT_DRIFT_REGISTRY_ROOT=")
    )
    assert Path(root.split("=", 2)[2]).is_absolute()
    protected = next(
        line for line in declarations if "DEPLOY_AGENT_ENV_PROTECTED=" in line
    )
    assert "UNIT_DRIFT_REGISTRY_ROOT" in protected.split("=", 2)[2].rstrip('"').split()
    source = next(
        line for line in declarations if line.startswith("Environment=OMNI_HOME=")
    )
    assert root.split("=", 2)[2] != source.split("=", 2)[2]


_PIN_BYTES = "ExecStart=/prod/pinned\n"
_PIN_SHA256 = hashlib.sha256(_PIN_BYTES.encode()).hexdigest()


def _pinned_entry(sha256: str = _PIN_SHA256) -> ModelUnitEntry:
    return ModelUnitEntry(
        name="x.service",
        tracked="tracked/x.service",
        installed="~/units/x.service",
        hosts=[_HOST],
        pinned="prod",
        pinned_sha256=sha256,
    )


@pytest.mark.unit
def test_installed_copy_at_the_recorded_prod_pin_reads_pinned_prod_not_drift(
    tmp_path: Path,
) -> None:
    repo, home = _tree(tmp_path, "ExecStart=/tracked\n", _PIN_BYTES)
    results = check_units([_pinned_entry()], repo_root=repo, hostname=_HOST, home=home)
    assert [r.status for r in results] == [EnumUnitStatus.PINNED_PROD]
    assert not has_drift(results)
    assert unit_drift.report(results, _HOST)["drift"] is False


@pytest.mark.unit
def test_a_pinned_unit_whose_digest_changed_still_reads_drift(tmp_path: Path) -> None:
    repo, home = _tree(tmp_path, "ExecStart=/tracked\n", "ExecStart=/hand-edited\n")
    results = check_units([_pinned_entry()], repo_root=repo, hostname=_HOST, home=home)
    assert [r.status for r in results] == [EnumUnitStatus.DRIFT]
    assert has_drift(results)


@pytest.mark.unit
def test_an_unpinned_unit_at_the_same_bytes_still_reads_drift(tmp_path: Path) -> None:
    repo, home = _tree(tmp_path, "ExecStart=/tracked\n", _PIN_BYTES)
    results = check_units([_entry()], repo_root=repo, hostname=_HOST, home=home)
    assert [r.status for r in results] == [EnumUnitStatus.DRIFT]


@pytest.mark.unit
def test_a_pinned_unit_matching_tracked_reads_ok_and_a_missing_one_reads_missing(
    tmp_path: Path,
) -> None:
    repo, home = _tree(tmp_path, _PIN_BYTES, _PIN_BYTES)
    ok = check_units([_pinned_entry()], repo_root=repo, hostname=_HOST, home=home)
    assert [r.status for r in ok] == [EnumUnitStatus.OK]
    (home / "units" / "x.service").unlink()
    missing = check_units([_pinned_entry()], repo_root=repo, hostname=_HOST, home=home)
    assert [r.status for r in missing] == [EnumUnitStatus.MISSING]


@pytest.mark.unit
def test_a_pin_needs_a_full_sha256_and_both_fields_together() -> None:
    base = {
        "name": "x.service",
        "tracked": "t/x.service",
        "installed": "~/x.service",
        "hosts": [_HOST],
    }
    with pytest.raises(ValueError, match="pinned_sha256"):
        ModelUnitEntry(**base, pinned="prod")
    with pytest.raises(ValueError, match="pinned_sha256"):
        ModelUnitEntry(**base, pinned="prod", pinned_sha256="fdeb07f61b6c")
    with pytest.raises(ValueError, match="pinned"):
        ModelUnitEntry(**base, pinned_sha256=_PIN_SHA256)


@pytest.mark.unit
def test_the_shipped_manifest_pins_only_the_prod_agent_unit() -> None:
    entries = load_manifest(_REPO_ROOT / "deploy" / "unit-drift-manifest.yaml")
    pinned = {e.name: e.pinned_sha256 for e in entries if e.pinned is not None}
    assert pinned == {
        "deploy-agent.service": (
            "fdeb07f61b6c4feb18dee9008282102173aeefd47e797fb0ee5e36bc0b7a3430"
        )
    }


@pytest.mark.unit
def test_cli_text_report_shows_pinned_prod_and_exits_zero(tmp_path: Path) -> None:
    repo, home = _tree(tmp_path, "ExecStart=/tracked\n", _PIN_BYTES)
    manifest = repo / "manifest.yaml"
    manifest.write_text(
        "units:\n"
        "  - name: x.service\n"
        "    tracked: tracked/x.service\n"
        "    installed: ~/units/x.service\n"
        f"    hosts: [{_HOST}]\n"
        "    pinned: prod\n"
        f"    pinned_sha256: {_PIN_SHA256}\n"
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "deploy_agent.unit_drift",
            "--manifest",
            str(manifest),
            "--repo-root",
            str(repo),
            "--hostname",
            _HOST,
            "--home",
            str(home),
        ],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[2],
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "UNIT-DRIFT PINNED_PROD x.service" in proc.stdout
    assert "pinned_prod=1" in proc.stdout


@pytest.mark.unit
def test_self_update_sync_leaves_a_pinned_prod_unit_alone(tmp_path: Path) -> None:
    repo, home = _tree(tmp_path, "ExecStart=/tracked\n", _PIN_BYTES)
    calls: list[list[str]] = []
    changed = sync_own_unit(
        [_pinned_entry()],
        unit_name="x.service",
        repo_root=repo,
        hostname=_HOST,
        home=home,
        runner=lambda cmd: calls.append(cmd) or 0,
        stamp="s",
        store_check=_NO_STORE_CHECK,
    )
    assert changed is False
    assert calls == []
    assert (home / "units" / "x.service").read_text() == _PIN_BYTES
