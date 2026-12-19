# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-24239: the real retire handler removes a unit through a real ``ssh`` process and drops it from the manifest.

No handler method is replaced: ``ssh`` is a real executable on PATH that runs the handler's script in a shell against
a throwaway HOME, with a ``systemctl`` that reports a unit loaded while its file exists, so the handler's own remove
script, readback and manifest edit run.
"""

from __future__ import annotations

import stat
from pathlib import Path

import pytest

from omnibase_infra.handlers.handler_host_unit_retire import HandlerHostUnitRetire
from omnibase_infra.models.model_host_unit_retire_request import (
    ModelHostUnitRetireRequest,
)

pytestmark = pytest.mark.integration
SERVICE = "onex-nightly-sweep.service"
TIMER = "onex-nightly-sweep.timer"

MANIFEST = """\
units:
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
  - name: onex-build-loop.service
    tracked: scripts/systemd/onex-build-loop.service
    installed: ~/.config/systemd/user/onex-build-loop.service
    hosts:
      - lab-host-a
"""

RETIRED = f"""\
retired:
  - name: {SERVICE}
    hosts: [h201]
    ticket: OMN-24239
    reason: replaced by a CronJob
  - name: {TIMER}
    hosts: [h201]
    ticket: OMN-24239
    reason: replaced by a CronJob
"""


def _executable(path: Path, body: str) -> None:
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    units = home / ".config/systemd/user"
    units.mkdir(parents=True)
    for name in (SERVICE, TIMER):
        (units / name).write_text("[Unit]\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _executable(
        bin_dir / "ssh", '#!/bin/sh\nfor last; do :; done\nexec sh -c "$last"\n'
    )
    _executable(bin_dir / "hostname", "#!/bin/sh\necho lab-host-a\n")
    _executable(
        bin_dir / "systemctl",
        '#!/bin/sh\n[ "$2" = show ] && { [ -e "$HOME/.config/systemd/user/$6" ] && echo loaded || echo not-found; }\nexit 0\n',
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    return units


@pytest.mark.asyncio
async def test_a_retire_deletes_the_unit_files_and_drops_the_manifest_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    units = _host(tmp_path, monkeypatch)
    (tmp_path / "manifest.yaml").write_text(MANIFEST, encoding="utf-8")
    (tmp_path / "retired.yaml").write_text(RETIRED, encoding="utf-8")
    request = ModelHostUnitRetireRequest(
        host="h201",
        unit="onex-nightly-sweep",
        manifest=tmp_path / "manifest.yaml",
        retired=tmp_path / "retired.yaml",
    )
    result = await HandlerHostUnitRetire().handle(request)
    assert result.success is True, result.error_message
    assert result.host == "lab-host-a"
    assert sorted(result.removed) == [SERVICE, TIMER]
    assert not (units / SERVICE).exists()
    assert not (units / TIMER).exists()
    manifest = (tmp_path / "manifest.yaml").read_text(encoding="utf-8")
    assert "onex-nightly-sweep" not in manifest
    assert "onex-build-loop.service" in manifest
