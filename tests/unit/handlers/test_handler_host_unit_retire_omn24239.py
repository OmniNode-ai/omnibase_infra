# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-24239: a declared verb retires a host unit that a CronJob or node replaced, and drops it from the manifest.

The lab-nightly-sweep CronJob runs the nightly sweep. h201's ``onex-nightly-sweep`` user unit duplicated it and failed
every night because the Docker container it publishes through is gone. No uninstaller existed and a new shell script
is refused, so the verb is a node. It acts only on a unit that ``deploy/retired-host-units.yaml`` declares retired for
the host it reaches, so a live unit can never be removed by a typo, and a unit that is not read back gone leaves the
manifest alone.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from omnibase_infra.handlers.handler_host_unit_retire import HandlerHostUnitRetire
from omnibase_infra.models.model_host_unit_retire_request import (
    ModelHostUnitRetireRequest,
)
from omnibase_infra.models.model_host_unit_retire_result import (
    ModelHostUnitRetireResult,
)

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
CONTRACT = ROOT / "src/omnibase_infra/nodes/node_host_unit_retire/contract.yaml"
REAL_MANIFEST = ROOT / "deploy/unit-drift-manifest.yaml"
REAL_RETIRED = ROOT / "deploy/retired-host-units.yaml"
HOST = "lab-host-a"
SERVICE = "onex-nightly-sweep.service"
TIMER = "onex-nightly-sweep.timer"

MANIFEST = """\
# header comment
units:
  - name: onex-build-loop.service
    tracked: scripts/systemd/onex-build-loop.service
    installed: ~/.config/systemd/user/onex-build-loop.service
    hosts:
      - lab-host-a
  - name: onex-nightly-sweep.service
    tracked: scripts/systemd/onex-nightly-sweep.service
    installed: ~/.config/systemd/user/onex-nightly-sweep.service
    hosts:
      - lab-host-a
  - name: onex-nightly-sweep.timer
    tracked: scripts/systemd/onex-nightly-sweep.timer
    installed: ~/.config/systemd/user/onex-nightly-sweep.timer
    hosts:
      - lab-host-a
  # kept: the next unit's own comment
  - name: onex-disk-gc.timer
    tracked: deploy/disk-gc/onex-disk-gc.timer
    installed: ~/.config/systemd/user/onex-disk-gc.timer
    hosts:
      - lab-host-a
"""

RETIRED = f"""\
retired:
  - name: {SERVICE}
    hosts: [h201]
    ticket: OMN-24239
    reason: the lab-nightly-sweep CronJob runs the sweep
  - name: {TIMER}
    hosts: [h201]
    ticket: OMN-24239
    reason: the lab-nightly-sweep CronJob runs the sweep
  - name: onex-elsewhere.service
    hosts: [h999]
    ticket: OMN-24239
    reason: retired on another host only
"""

WRITES = ("rm ", "stop ", "disable ", "daemon-reload", "reset-failed")


class _Host:
    """A host's user systemd manager as the handler's one seam sees it."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        handler: HandlerHostUnitRetire,
        *,
        hostname: str = HOST,
        installed: tuple[str, ...] = (SERVICE, TIMER),
        sticky: tuple[str, ...] = (),
        unreachable: bool = False,
    ) -> None:
        self.hostname = hostname
        self.installed = set(installed)
        self.sticky = set(sticky)
        self.unreachable = unreachable
        self.scripts: list[str] = []
        monkeypatch.setattr(handler, "_remote", self.remote)

    async def remote(
        self, _host: str, script: str, *, timeout: int = 30
    ) -> tuple[int, str]:
        self.scripts.append(script)
        if self.unreachable:
            return 255, ""
        if script.strip() == "hostname":
            return 0, self.hostname
        if "daemon-reload" in script:
            # The remove script: stop, disable, delete the files, reload, clear the failed state.
            for name in sorted(self.installed - self.sticky):
                if name in script:
                    self.installed.discard(name)
            return 0, ""
        # The readback: one line per name, `gone` or `present`.
        return 0, "\n".join(
            f"{name} {'present' if name in self.installed else 'gone'}"
            for name in (SERVICE, TIMER)
            if name in script
        )

    @property
    def writes(self) -> list[str]:
        return [s for s in self.scripts if any(w in s for w in WRITES)]


def _files(tmp_path: Path, manifest: str = MANIFEST, retired: str = RETIRED) -> Path:
    (tmp_path / "manifest.yaml").write_text(manifest, encoding="utf-8")
    (tmp_path / "retired.yaml").write_text(retired, encoding="utf-8")
    return tmp_path


def _request(tmp_path: Path, **fields: object) -> ModelHostUnitRetireRequest:
    values: dict[str, object] = {
        "host": "h201",
        "unit": "onex-nightly-sweep",
        "manifest": tmp_path / "manifest.yaml",
        "retired": tmp_path / "retired.yaml",
        **fields,
    }
    return ModelHostUnitRetireRequest(**values)


# ------------------------------------------------------------------ refusals


@pytest.mark.asyncio
async def test_a_unit_not_declared_retired_is_refused_before_any_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _files(tmp_path)
    handler = HandlerHostUnitRetire()
    host = _Host(monkeypatch, handler, installed=("onex-build-loop.service",))
    result = await handler.handle(_request(tmp_path, unit="onex-build-loop"))
    assert result.success is False
    assert result.error_message is not None
    assert "not declared retired" in result.error_message
    assert host.writes == []
    assert (tmp_path / "manifest.yaml").read_text(encoding="utf-8") == MANIFEST


@pytest.mark.asyncio
async def test_a_unit_retired_on_another_host_is_refused_here(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _files(tmp_path)
    handler = HandlerHostUnitRetire()
    host = _Host(monkeypatch, handler)
    result = await handler.handle(_request(tmp_path, unit="onex-elsewhere"))
    assert result.success is False
    assert result.error_message is not None
    assert "not declared retired" in result.error_message
    assert host.writes == []


@pytest.mark.asyncio
async def test_a_retired_name_that_the_manifest_still_declares_live_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One half of a service and timer pair retired: the other half is live, so nothing is removed."""
    _files(
        tmp_path,
        retired=RETIRED.replace(f"  - name: {TIMER}", "  - name: other.timer"),
    )
    handler = HandlerHostUnitRetire()
    host = _Host(monkeypatch, handler)
    result = await handler.handle(_request(tmp_path))
    assert result.success is False
    assert result.error_message is not None
    assert TIMER in result.error_message
    assert host.writes == []
    assert (tmp_path / "manifest.yaml").read_text(encoding="utf-8") == MANIFEST


@pytest.mark.asyncio
async def test_a_host_that_cannot_be_read_is_refused_and_nothing_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _files(tmp_path)
    handler = HandlerHostUnitRetire()
    host = _Host(monkeypatch, handler, unreachable=True)
    result = await handler.handle(_request(tmp_path))
    assert result.success is False
    assert host.writes == []
    assert (tmp_path / "manifest.yaml").read_text(encoding="utf-8") == MANIFEST


@pytest.mark.parametrize(
    "unit", ["../x", "a b", "x;y", "x.service", "", "-x", "X", "a/b", "$(id)"]
)
def test_the_request_names_a_unit_stem_and_nothing_else(unit: str) -> None:
    with pytest.raises(ValidationError):
        ModelHostUnitRetireRequest(
            host="h201",
            unit=unit,
            manifest=Path("m.yaml"),
            retired=Path("r.yaml"),
        )


@pytest.mark.asyncio
async def test_a_declared_name_with_a_path_in_it_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _files(
        tmp_path,
        retired="retired:\n  - name: onex-nightly-sweep.service/../../x\n    hosts: [h201]\n"
        "    ticket: OMN-24239\n    reason: a path is not a unit name\n",
    )
    handler = HandlerHostUnitRetire()
    host = _Host(monkeypatch, handler)
    result = await handler.handle(_request(tmp_path))
    assert result.success is False
    assert host.writes == []


# ------------------------------------------------------------------- dry run


@pytest.mark.asyncio
async def test_a_dry_run_plans_the_units_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _files(tmp_path)
    handler = HandlerHostUnitRetire()
    host = _Host(monkeypatch, handler)
    result = await handler.handle(_request(tmp_path, dry_run=True))
    assert result.success is True
    assert result.host_name == HOST
    assert result.planned == (TIMER, SERVICE)
    assert result.removed == ()
    assert result.manifest_dropped == ()
    assert host.writes == []
    assert (tmp_path / "manifest.yaml").read_text(encoding="utf-8") == MANIFEST


# ---------------------------------------------------------------- real retire


@pytest.mark.asyncio
async def test_retire_stops_the_timer_before_the_service_and_reloads_after_the_files_go(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _files(tmp_path)
    handler = HandlerHostUnitRetire()
    host = _Host(monkeypatch, handler)
    result = await handler.handle(_request(tmp_path))
    assert result.success is True, result.error_message
    (script,) = [s for s in host.scripts if "daemon-reload" in s]
    assert script.index(f"stop {TIMER}") < script.index(f"stop {SERVICE}")
    assert script.index("rm -f") < script.index("daemon-reload")
    assert script.index("daemon-reload") < script.index("reset-failed")
    assert "--user" in script


@pytest.mark.asyncio
async def test_retire_removes_the_units_and_drops_only_them_from_the_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _files(tmp_path)
    handler = HandlerHostUnitRetire()
    host = _Host(monkeypatch, handler)
    result = await handler.handle(_request(tmp_path))
    assert result.success is True, result.error_message
    assert result.removed == (TIMER, SERVICE)
    assert result.manifest_dropped == (SERVICE, TIMER)
    assert host.installed == set()
    after = (tmp_path / "manifest.yaml").read_text(encoding="utf-8")
    assert "onex-nightly-sweep" not in after
    kept = yaml.safe_load(after)["units"]
    assert [u["name"] for u in kept] == [
        "onex-build-loop.service",
        "onex-disk-gc.timer",
    ]
    assert after.startswith("# header comment\nunits:\n")
    assert "  # kept: the next unit's own comment\n" in after
    expected = MANIFEST.split("  - name: onex-nightly-sweep.service")[0] + (
        "  # kept: the next unit's own comment"
        + MANIFEST.split("  # kept: the next unit's own comment")[1]
    )
    assert after == expected


@pytest.mark.asyncio
async def test_a_unit_declared_on_two_hosts_loses_only_this_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = MANIFEST.replace(
        "    installed: ~/.config/systemd/user/onex-nightly-sweep.timer\n    hosts:\n      - lab-host-a\n",
        "    installed: ~/.config/systemd/user/onex-nightly-sweep.timer\n    hosts:\n      - lab-host-a\n      - another-host\n",
    )
    _files(tmp_path, manifest=manifest)
    handler = HandlerHostUnitRetire()
    _Host(monkeypatch, handler)
    result = await handler.handle(_request(tmp_path))
    assert result.success is True, result.error_message
    units = {
        u["name"]: u["hosts"]
        for u in yaml.safe_load((tmp_path / "manifest.yaml").read_text("utf-8"))[
            "units"
        ]
    }
    assert SERVICE not in units
    assert units[TIMER] == ["another-host"]


@pytest.mark.asyncio
async def test_a_unit_that_is_still_loaded_is_not_dropped_from_the_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _files(tmp_path)
    handler = HandlerHostUnitRetire()
    _Host(monkeypatch, handler, sticky=(SERVICE,))
    result = await handler.handle(_request(tmp_path))
    assert result.success is False
    assert result.removed == (TIMER,)
    assert result.manifest_dropped == ()
    assert result.error_message is not None
    assert SERVICE in result.error_message
    assert (tmp_path / "manifest.yaml").read_text(encoding="utf-8") == MANIFEST


@pytest.mark.asyncio
async def test_retire_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _files(tmp_path)
    handler = HandlerHostUnitRetire()
    _Host(monkeypatch, handler)
    assert (await handler.handle(_request(tmp_path))).success is True
    first = (tmp_path / "manifest.yaml").read_text(encoding="utf-8")
    second = await handler.handle(_request(tmp_path))
    assert second.success is True, second.error_message
    assert second.manifest_dropped == ()
    assert (tmp_path / "manifest.yaml").read_text(encoding="utf-8") == first


# ------------------------------------------------------- the committed files


def test_the_committed_declaration_retires_the_nightly_sweep_on_the_lab_host() -> None:
    declared = yaml.safe_load(REAL_RETIRED.read_text(encoding="utf-8"))["retired"]
    names = {row["name"]: row for row in declared}
    for name in (SERVICE, TIMER):
        assert names[name]["hosts"] == ["h201"]
        assert names[name]["ticket"] == "OMN-24239"
        assert names[name]["reason"]


def test_no_unit_is_both_declared_live_and_retired() -> None:
    live = {
        unit["name"]
        for unit in yaml.safe_load(REAL_MANIFEST.read_text(encoding="utf-8"))["units"]
    }
    retired = {
        row["name"]
        for row in yaml.safe_load(REAL_RETIRED.read_text(encoding="utf-8"))["retired"]
    }
    assert live & retired == set()


def test_the_timer_installer_no_longer_installs_the_retired_units() -> None:
    text = (ROOT / "scripts/deploy-timers.sh").read_text(encoding="utf-8")
    assert "onex-nightly-sweep" not in text


# --------------------------------------------------------- the real contract


@pytest.mark.integration
def test_the_real_contract_runs_through_the_node_cli_and_refuses_an_undeclared_unit(
    tmp_path: Path,
) -> None:
    """The contract the operator runs: input from stdin, a refusal is exit 1 with the reason in the state file."""
    _files(tmp_path)
    request = _request(tmp_path, unit="not-a-declared-unit", dry_run=True)
    state = tmp_path / "state"
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            "from omnibase_infra.cli.cli_node import run_node_by_name; run_node_by_name()",
            "node_host_unit_retire",
            "--contract",
            str(CONTRACT),
            "--input",
            "/dev/stdin",
            "--timeout",
            "60",
            "--state-root",
            str(state),
        ],
        input=request.model_dump_json(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 1, done.stderr
    result = json.loads((state / "workflow_result.json").read_text(encoding="utf-8"))
    refusal = ModelHostUnitRetireResult.model_validate(result["handler_result"])
    assert refusal.success is False
    assert refusal.planned == ()
    assert refusal.error_message is not None
    assert "not declared retired" in refusal.error_message
