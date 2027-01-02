# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28167: the host install puts CPU weight 100 on the h051 runner pool slice.

The real ``install_runner_slice`` of ``deploy-runners.sh`` runs against a stand-in host: ``ssh`` runs the remote
command locally, ``sudo install`` copies the unit into a scratch directory and ``systemctl show`` reads the limits
back from that installed copy. Either h051 pool file may be the one installed, since both use one unit name.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from tests.unit.scripts.test_deploy_runners_runner_slice_omn19077 import (
    _PRELUDE,
    _extract_function,
    _run,
)

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[3]
POOLS = REPO_ROOT / "docker" / "runners" / "systemd" / "pools"
H051_POOLS = ("hp051-ci-runner", "hp051-omnibase-ci-runner")


def _slice_section(pool: str) -> list[str]:
    text = (POOLS / pool / "omnirunners.slice").read_text(encoding="utf-8")
    return text.split("[Slice]", 1)[1].split()


@pytest.mark.parametrize("pool", H051_POOLS)
def test_the_installed_slice_reads_back_cpu_weight_100(
    pool: str, tmp_path: Path
) -> None:
    installed = tmp_path / "omnirunners.slice"
    # `systemctl show` prints sizes as bytes; awk converts the installed file the same way.
    show = (
        f"awk -F= '/^(MemoryHigh|MemoryMax|MemorySwapMax|CPUWeight)=/ "
        f'{{v=$2; if (sub(/G$/,"",v)) v=sprintf("%.0f", v*1073741824); print $1"="v}}\' {installed}'
    )
    # The host already holds the synced copy of the pool file, which is what the installer installs.
    synced = tmp_path / "docker" / "runners" / "systemd" / "pools" / pool
    synced.mkdir(parents=True)
    shutil.copy(POOLS / pool / "omnirunners.slice", synced)
    stubs = {
        "ssh": 'shift; exec bash -c "$1"',
        "sudo": 'shift; exec "$@"',
        "install": f'cp "$3" "{installed}"',
        "systemctl": f'case "$1" in show) {show} ;; esac',
    }
    result = _run(
        [
            *_PRELUDE,
            "SECONDARY_HOST=true",
            f'RUNNER_NAME_PREFIX="{pool}"',
            f'POOL_SLICE_SOURCE="{POOLS / pool / "omnirunners.slice"}"',
            f'RUNNER_HOST_DIR="{tmp_path}"',
            _extract_function("runner_slice_expected"),
            _extract_function("install_runner_slice"),
            "install_runner_slice",
        ],
        stubs,
    )

    assert result.returncode == 0, result.stderr
    assert "CPUWeight=100" in result.stdout
    assert "CPUWeight=100" in installed.read_text(encoding="utf-8")


def test_both_h051_pool_files_declare_the_same_limits() -> None:
    first, second = (_slice_section(pool) for pool in H051_POOLS)
    assert first == second
