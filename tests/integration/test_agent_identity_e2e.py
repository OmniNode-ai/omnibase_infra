# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Integration test for agent identity lifecycle.

Tests: create agents -> register -> bind -> unbind.
"""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from omnibase_infra.models.agent_identity import (
    ModelAgentBinding,
    ModelAgentEntity,
)
from omnibase_infra.services.agent_registry.registry import AgentRegistry


@pytest.mark.integration
class TestAgentIdentityRoundTrip:
    def test_multi_agent_concurrent_sessions(self, tmp_path: Path) -> None:
        """Test that multiple agents can have independent sessions."""
        registry = AgentRegistry(state_dir=tmp_path)
        now = datetime.now(tz=UTC)

        for name in ["CAIA", "SENTINEL"]:
            registry.register(
                ModelAgentEntity(
                    agent_id=name,
                    display_name=f"{name} agent",
                    created_at=now,
                )
            )
            registry.bind(
                name,
                ModelAgentBinding(
                    terminal_id=f"terminal-{name.lower()}",
                    session_id=f"sess-{name.lower()}",
                    machine="test-machine",
                    bound_at=now,
                ),
            )

        caia = registry.get("CAIA")
        sentinel = registry.get("SENTINEL")
        assert caia is not None and sentinel is not None
        assert caia.current_binding is not None
        assert sentinel.current_binding is not None
        assert caia.current_binding.terminal_id != sentinel.current_binding.terminal_id

        # Unbinding one doesn't affect the other
        registry.unbind("CAIA")
        assert registry.get("CAIA").current_binding is None
        assert registry.get("SENTINEL").current_binding is not None
