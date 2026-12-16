# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27559: the memory-need validator over the repository's real compose files.

No double: the real ``docker/docker-compose*.yml`` and ``docker/runtime-policy.env`` are read, and a compose file
written to disk with an 8g limit on a service that declares a larger need is refused by the same scan.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from omnibase_infra.validation.validator_service_memory_need import (
    MemoryNeedError,
    check_memory_limit,
    compose_memory_limits,
    load_needs,
)

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[3]
NEEDS = REPO_ROOT / "config" / "service_memory_needs.yaml"


def test_real_compose_limits_all_cover_declared_needs() -> None:
    needs = load_needs(NEEDS)
    limits = compose_memory_limits(REPO_ROOT / "docker")
    assert limits, "no compose memory limits found; the scan is blind"
    for _source, service, limit in limits:
        check_memory_limit(service, limit, needs)


def test_on_disk_compose_with_8g_limit_on_larger_need_is_refused(
    tmp_path: Path,
) -> None:
    (tmp_path / "runtime-policy.env").write_text("# none\n", encoding="utf-8")
    (tmp_path / "docker-compose.yml").write_text(
        "services:\n  big-service:\n    mem_limit: 8g\n", encoding="utf-8"
    )
    limits = compose_memory_limits(tmp_path)
    assert limits == [("docker-compose.yml", "big-service", "8g")]
    needs = {"big-service": 16 << 30}
    with pytest.raises(MemoryNeedError, match="big-service"):
        check_memory_limit(limits[0][1], limits[0][2], needs)
