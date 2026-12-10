# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27081: the dev delegation member takes its active package set from the policy file.

The Test-Failure Ratchet Gate blocked omnibase_infra#6284 and #6621 on one new failure
cluster, ``tests.unit.runtime``: ``test_prebuilt_manifest_boot_uses_manifest_build_reads_the_set_every_compose_file_passes``
failed with ``('docker-compose.dev-delegation-member.yml', 'omnibase_infra,omnimarket')``.
The member file declared a literal list while the build stamps the list from
``docker/runtime-policy.env``. The ratchet was right; the compose file was the cause.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[3]
_COMPOSE = _REPO / "docker" / "docker-compose.dev-delegation-member.yml"
_DECLARATION = re.compile(r"^\s*ONEX_ACTIVE_RUNTIME_PACKAGES:\s*(.+?)\s*$")


@pytest.mark.unit
def test_delegation_member_active_packages_interpolates_the_policy_variable() -> None:
    declared = [
        match.group(1)
        for line in _COMPOSE.read_text(encoding="utf-8").splitlines()
        if (match := _DECLARATION.match(line))
    ]
    assert len(declared) == 1, declared
    assert declared[0].startswith("${ONEX_ACTIVE_RUNTIME_PACKAGES:?"), declared[0]
