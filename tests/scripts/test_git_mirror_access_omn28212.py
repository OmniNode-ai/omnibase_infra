# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Who may reach the git mirror daemon (OMN-28212).

git:// has no login, and the address the daemon listens on limits nothing by
itself: a bridge gateway is a host address, so every container, pod and LAN
peer that routes to it can read the private repositories. Each daemon unit
therefore denies every source and allows only the host itself; a host names its
runner subnets in a drop-in (lists accumulate), so a host that names none is
closed and its CI clones from GitHub.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_SYSTEMD = Path(__file__).resolve().parents[2] / "docker/runners/systemd"
_DAEMONS = sorted(_SYSTEMD.rglob("omninode-git-mirror-daemon.service"))


def _values(unit: Path, key: str) -> list[str]:
    return [
        value
        for line in unit.read_text().splitlines()
        if line.startswith(f"{key}=")
        for value in line.split("=", 1)[1].split()
    ]


def test_every_daemon_unit_is_found() -> None:
    assert len(_DAEMONS) == 4


@pytest.mark.parametrize("unit", _DAEMONS, ids=lambda u: str(u.relative_to(_SYSTEMD)))
def test_daemon_unit_denies_every_source_it_does_not_name(unit: Path) -> None:
    assert _values(unit, "IPAddressDeny") == ["any"]
    allowed = _values(unit, "IPAddressAllow")
    assert "localhost" in allowed
    assert "any" not in allowed


def test_no_daemon_unit_names_a_source_network() -> None:
    for unit in _DAEMONS:
        assert _values(unit, "IPAddressAllow") == ["localhost"], unit
