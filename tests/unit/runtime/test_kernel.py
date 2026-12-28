# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Unit tests for the ONEX runtime kernel.

Tests the contract-driven bootstrap entrypoint including:
- Configuration loading from contracts
- Environment variable overrides
- RuntimeHostProcess integration
- Signal handler setup
- Graceful shutdown
"""

from __future__ import annotations

from collections.abc import Coroutine
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml

from omnibase_core.container import ModelONEXContainer
from omnibase_infra.errors import ProtocolConfigurationError
from omnibase_infra.runtime.auto_wiring.models import (
    ModelAutoWiringManifest,
    ModelContractVersion,
    ModelDiscoveredContract,
    ModelEventBusWiring,
)
from omnibase_infra.runtime.auto_wiring.report import (
    EnumWiringOutcome,
    ModelAutoWiringReport,
    ModelContractWiringResult,
)

# Import shared service registry availability check
from tests.conftest import check_service_registry_available

# Check if service_registry is available (circular import bug in omnibase_core 0.6.2)
_SERVICE_REGISTRY_AVAILABLE = check_service_registry_available()
_SKIP_REASON = (
    "service_registry is None due to circular import bug in omnibase_core 0.6.2. "
    "Upgrade to omnibase_core >= 0.6.3 to run these tests."
)
from omnibase_infra.models.network_binding import load_network_binding_settings
from omnibase_infra.protocols import ProtocolEventBusLike
from omnibase_infra.runtime.models import ModelRuntimeConfig
from omnibase_infra.runtime.service_kernel import (
    DEFAULT_GROUP_ID,
    DEFAULT_INPUT_TOPIC,
    DEFAULT_OUTPUT_TOPIC,
    bootstrap,
    configure_logging,
    load_runtime_config,
    main,
)

if TYPE_CHECKING:
    from collections.abc import Generator


@pytest.mark.unit
class TestLoadRuntimeConfig:
    """Tests for load_runtime_config function."""

    def test_load_config_from_file(self, tmp_path: Path) -> None:
        """Test loading config from a valid YAML file."""
        # Create contracts directory structure
        runtime_dir = tmp_path / "runtime"
        runtime_dir.mkdir(parents=True)
        config_file = runtime_dir / "runtime_config.yaml"

        # Write test config
        test_config = {
            "input_topic": "test-requests",
            "output_topic": "test-responses",
            "group_id": "test-group",
        }
        with config_file.open("w", encoding="utf-8") as f:
            yaml.dump(test_config, f)

        # Load config
        config = load_runtime_config(tmp_path)

        assert isinstance(config, ModelRuntimeConfig)
        assert config.input_topic == "test-requests"
        assert config.output_topic == "test-responses"
        assert config.consumer_group == "test-group"

    def test_repo_runtime_config_enables_main_profile_ingress(self) -> None:
        """The shipped runtime config enables the main-profile skill ingress path."""
        repo_root = Path(__file__).resolve().parents[3]

        config = load_runtime_config(repo_root / "contracts")

        assert config.local_ingress.enabled is True
        assert config.local_ingress.socket_path == "/run/onex-runtime/onex-runtime.sock"
        assert config.local_ingress.package_names == ("omnibase_infra", "omnimarket")
        assert config.local_ingress.enabled_profiles == ("main",)
        assert config.pattern_b_broker.enabled is True
        assert (
            config.pattern_b_broker.command_topic
            == "onex.cmd.omnimarket.pattern-b-dispatch.v1"
        )
        assert config.pattern_b_broker.package_names == (
            "omnibase_infra",
            "omnimarket",
        )
        assert config.pattern_b_broker.enabled_profiles == ("main",)

    def test_load_config_file_not_found_uses_defaults(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test that missing config file returns ModelRuntimeConfig with defaults."""
        # Clear env vars to ensure we test true defaults
        monkeypatch.delenv("ONEX_INPUT_TOPIC", raising=False)
        monkeypatch.delenv("ONEX_OUTPUT_TOPIC", raising=False)
        monkeypatch.delenv("ONEX_GROUP_ID", raising=False)

        config = load_runtime_config(tmp_path)

        assert isinstance(config, ModelRuntimeConfig)
        assert config.input_topic == DEFAULT_INPUT_TOPIC
        assert config.output_topic == DEFAULT_OUTPUT_TOPIC
        assert config.consumer_group == DEFAULT_GROUP_ID

    def test_load_config_with_deprecated_topic_env_vars_raises_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """OMN-8784: deprecated topic env vars now raise ProtocolConfigurationError."""
        monkeypatch.setenv("ONEX_INPUT_TOPIC", "env-requests")
        monkeypatch.setenv("ONEX_OUTPUT_TOPIC", "env-responses")
        monkeypatch.setenv("ONEX_GROUP_ID", "env-group")

        with pytest.raises(ProtocolConfigurationError) as exc_info:
            load_runtime_config(tmp_path)

        assert "ONEX_INPUT_TOPIC" in str(exc_info.value)
        assert "OMN-8784" in str(exc_info.value)

    def test_load_config_empty_yaml(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test loading from empty YAML file returns ModelRuntimeConfig with defaults."""
        # Clear env vars to ensure we test true defaults from ModelRuntimeConfig
        monkeypatch.delenv("ONEX_INPUT_TOPIC", raising=False)
        monkeypatch.delenv("ONEX_OUTPUT_TOPIC", raising=False)
        monkeypatch.delenv("ONEX_GROUP_ID", raising=False)

        runtime_dir = tmp_path / "runtime"
        runtime_dir.mkdir(parents=True)
        config_file = runtime_dir / "runtime_config.yaml"

        # Write empty file
        config_file.write_text("")

        config = load_runtime_config(tmp_path)

        # Empty YAML parses as None (empty dict), ModelRuntimeConfig uses defaults
        assert isinstance(config, ModelRuntimeConfig)
        assert config.input_topic == DEFAULT_INPUT_TOPIC
        assert config.output_topic == DEFAULT_OUTPUT_TOPIC
        assert config.consumer_group == DEFAULT_GROUP_ID

    def test_load_config_invalid_yaml_raises_error(self, tmp_path: Path) -> None:
        """Test that invalid YAML raises ProtocolConfigurationError."""
        runtime_dir = tmp_path / "runtime"
        runtime_dir.mkdir(parents=True)
        config_file = runtime_dir / "runtime_config.yaml"

        # Write invalid YAML
        config_file.write_text("invalid: yaml: content: [")

        with pytest.raises(ProtocolConfigurationError) as exc_info:
            load_runtime_config(tmp_path)

        assert "Failed to parse runtime config YAML" in str(exc_info.value)

    def test_load_config_contract_validation_fails(self, tmp_path: Path) -> None:
        """Test that contract validation errors raise ProtocolConfigurationError."""
        runtime_dir = tmp_path / "runtime"
        runtime_dir.mkdir(parents=True)
        config_file = runtime_dir / "runtime_config.yaml"

        # Write config with invalid topic name (spaces not allowed)
        test_config = {
            "input_topic": "invalid topic with spaces",
        }
        with config_file.open("w", encoding="utf-8") as f:
            yaml.dump(test_config, f)

        with pytest.raises(ProtocolConfigurationError) as exc_info:
            load_runtime_config(tmp_path)

        assert "Contract validation failed" in str(exc_info.value)
        assert "input_topic" in str(exc_info.value)

    def test_load_config_contract_validation_multiple_errors(
        self, tmp_path: Path
    ) -> None:
        """Test that multiple contract validation errors are reported with full error list."""
        runtime_dir = tmp_path / "runtime"
        runtime_dir.mkdir(parents=True)
        config_file = runtime_dir / "runtime_config.yaml"

        # Write config with multiple invalid fields
        test_config = {
            "input_topic": "invalid topic",
            "output_topic": "also invalid",
            "event_bus": {"type": "unknown-type"},
        }
        with config_file.open("w", encoding="utf-8") as f:
            yaml.dump(test_config, f)

        with pytest.raises(ProtocolConfigurationError) as exc_info:
            load_runtime_config(tmp_path)

        error = exc_info.value
        assert "Contract validation failed" in str(error)
        # Should report error count
        assert "3 error(s)" in str(error)

        # Verify structured error context is available via model.context
        # The error includes validation_errors and error_count in kwargs
        assert hasattr(error, "model")
        error_context = error.model.context
        assert error_context is not None
        # validation_errors contains full list (not truncated)
        assert "validation_errors" in error_context
        assert isinstance(error_context["validation_errors"], list)
        assert len(error_context["validation_errors"]) == 3
        # error_count is available for structured access
        assert "error_count" in error_context
        assert error_context["error_count"] == 3

    def test_load_config_contract_validation_more_than_three_errors(
        self, tmp_path: Path
    ) -> None:
        """Test that 4+ errors show 'and N more...' in message but full list in context."""
        runtime_dir = tmp_path / "runtime"
        runtime_dir.mkdir(parents=True)
        config_file = runtime_dir / "runtime_config.yaml"

        # Write config with 4+ invalid fields to trigger "(and N more...)"
        test_config = {
            "input_topic": "invalid topic",
            "output_topic": "also invalid",
            "consumer_group": "bad group name",
            "event_bus": {"type": "unknown-type"},
        }
        with config_file.open("w", encoding="utf-8") as f:
            yaml.dump(test_config, f)

        with pytest.raises(ProtocolConfigurationError) as exc_info:
            load_runtime_config(tmp_path)

        error = exc_info.value
        error_message = str(error)

        # Should have 4 errors total
        assert "4 error(s)" in error_message
        # Message should include "(and 1 more...)" since only first 3 are shown
        assert "(and 1 more...)" in error_message

        # Verify full error list is in structured context
        assert hasattr(error, "model")
        error_context = error.model.context
        assert error_context is not None
        # validation_errors contains ALL errors, not truncated
        assert "validation_errors" in error_context
        assert isinstance(error_context["validation_errors"], list)
        assert len(error_context["validation_errors"]) == 4
        # error_count matches full count
        assert "error_count" in error_context
        assert error_context["error_count"] == 4

    def test_load_config_yaml_with_env_override_group_id(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test that ONEX_GROUP_ID env var overrides group_id from YAML while other fields are preserved."""
        runtime_dir = tmp_path / "runtime"
        runtime_dir.mkdir(parents=True)
        config_path = runtime_dir / "runtime_config.yaml"
        test_config = {
            "input_topic": "yaml-input",
            "output_topic": "yaml-output",
            "group_id": "from-yaml",
        }
        with open(config_path, "w") as f:
            yaml.dump(test_config, f)

        monkeypatch.setenv("ONEX_GROUP_ID", "from-env")
        monkeypatch.delenv("ONEX_INPUT_TOPIC", raising=False)
        monkeypatch.delenv("ONEX_OUTPUT_TOPIC", raising=False)

        config = load_runtime_config(contracts_dir=tmp_path)

        assert config.consumer_group == "from-env"
        assert config.input_topic == "yaml-input"
        assert config.output_topic == "yaml-output"

    def test_load_config_yaml_with_deprecated_topic_env_vars_raises_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """OMN-8784: deprecated topic env vars raise error even when YAML config present."""
        runtime_dir = tmp_path / "runtime"
        runtime_dir.mkdir(parents=True)
        config_path = runtime_dir / "runtime_config.yaml"
        test_config = {
            "input_topic": "yaml-input",
            "output_topic": "yaml-output",
            "group_id": "yaml-group",
        }
        with open(config_path, "w") as f:
            yaml.dump(test_config, f)

        monkeypatch.setenv("ONEX_GROUP_ID", "env-group")
        monkeypatch.setenv("ONEX_INPUT_TOPIC", "env-input")
        monkeypatch.setenv("ONEX_OUTPUT_TOPIC", "env-output")

        with pytest.raises(ProtocolConfigurationError) as exc_info:
            load_runtime_config(contracts_dir=tmp_path)

        assert "ONEX_INPUT_TOPIC" in str(exc_info.value)
        assert "OMN-8784" in str(exc_info.value)

    def test_load_config_yaml_env_vars_not_set_uses_yaml(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test that YAML values are used when no env vars are set."""
        runtime_dir = tmp_path / "runtime"
        runtime_dir.mkdir(parents=True)
        config_path = runtime_dir / "runtime_config.yaml"
        test_config = {
            "input_topic": "yaml-input",
            "output_topic": "yaml-output",
            "group_id": "yaml-group",
        }
        with open(config_path, "w") as f:
            yaml.dump(test_config, f)

        monkeypatch.delenv("ONEX_GROUP_ID", raising=False)
        monkeypatch.delenv("ONEX_INPUT_TOPIC", raising=False)
        monkeypatch.delenv("ONEX_OUTPUT_TOPIC", raising=False)

        config = load_runtime_config(contracts_dir=tmp_path)

        assert config.consumer_group == "yaml-group"
        assert config.input_topic == "yaml-input"
        assert config.output_topic == "yaml-output"

    def test_load_config_yaml_with_deprecated_input_topic_only_raises_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """OMN-8784: ONEX_INPUT_TOPIC alone raises ProtocolConfigurationError."""
        runtime_dir = tmp_path / "runtime"
        runtime_dir.mkdir(parents=True)
        config_path = runtime_dir / "runtime_config.yaml"
        test_config = {
            "input_topic": "yaml-input",
            "output_topic": "yaml-output",
            "group_id": "yaml-group",
        }
        with open(config_path, "w") as f:
            yaml.dump(test_config, f)

        monkeypatch.setenv("ONEX_INPUT_TOPIC", "env-input")
        monkeypatch.delenv("ONEX_GROUP_ID", raising=False)
        monkeypatch.delenv("ONEX_OUTPUT_TOPIC", raising=False)

        with pytest.raises(ProtocolConfigurationError) as exc_info:
            load_runtime_config(contracts_dir=tmp_path)

        assert "ONEX_INPUT_TOPIC" in str(exc_info.value)
        assert "OMN-8784" in str(exc_info.value)

    def test_load_config_env_override_invalid_topic_raises_deprecated_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """OMN-8784: setting ONEX_INPUT_TOPIC (even invalid) raises deprecated-var error."""
        runtime_dir = tmp_path / "runtime"
        runtime_dir.mkdir(parents=True)
        config_path = runtime_dir / "runtime_config.yaml"
        test_config = {
            "input_topic": "yaml-input",
            "output_topic": "yaml-output",
            "group_id": "yaml-group",
        }
        with open(config_path, "w") as f:
            yaml.dump(test_config, f)

        # Set a deprecated env var (spaces not allowed, but deprecation check fires first)
        monkeypatch.setenv("ONEX_INPUT_TOPIC", "invalid topic with spaces")
        monkeypatch.delenv("ONEX_GROUP_ID", raising=False)
        monkeypatch.delenv("ONEX_OUTPUT_TOPIC", raising=False)

        with pytest.raises(ProtocolConfigurationError) as exc_info:
            load_runtime_config(contracts_dir=tmp_path)

        error = exc_info.value
        assert "ONEX_INPUT_TOPIC" in str(error)
        assert "OMN-8784" in str(error)

    def test_load_config_env_override_invalid_group_id_raises_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test that invalid ONEX_GROUP_ID env-var override raises ProtocolConfigurationError."""
        runtime_dir = tmp_path / "runtime"
        runtime_dir.mkdir(parents=True)
        config_path = runtime_dir / "runtime_config.yaml"
        test_config = {
            "input_topic": "yaml-input",
            "output_topic": "yaml-output",
            "group_id": "yaml-group",
        }
        with open(config_path, "w") as f:
            yaml.dump(test_config, f)

        # Set an invalid consumer group (spaces not allowed)
        monkeypatch.setenv("ONEX_GROUP_ID", "bad group name")
        monkeypatch.delenv("ONEX_INPUT_TOPIC", raising=False)
        monkeypatch.delenv("ONEX_OUTPUT_TOPIC", raising=False)

        with pytest.raises(ProtocolConfigurationError) as exc_info:
            load_runtime_config(contracts_dir=tmp_path)

        error = exc_info.value
        assert "Environment variable override validation failed" in str(error)
        assert "consumer_group" in str(error)

    def test_load_config_env_override_empty_string_raises_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test that empty-string env var override raises ProtocolConfigurationError.

        When ONEX_GROUP_ID (or other override env vars) is set to an empty
        string, load_runtime_config should reject it with a clear diagnostic
        rather than letting it produce a confusing Pydantic validation error.
        """
        runtime_dir = tmp_path / "runtime"
        runtime_dir.mkdir(parents=True)
        config_path = runtime_dir / "runtime_config.yaml"
        test_config = {
            "input_topic": "yaml-input",
            "output_topic": "yaml-output",
            "group_id": "yaml-group",
        }
        with open(config_path, "w") as f:
            yaml.dump(test_config, f)

        monkeypatch.setenv("ONEX_GROUP_ID", "")
        monkeypatch.delenv("ONEX_INPUT_TOPIC", raising=False)
        monkeypatch.delenv("ONEX_OUTPUT_TOPIC", raising=False)

        with pytest.raises(ProtocolConfigurationError) as exc_info:
            load_runtime_config(contracts_dir=tmp_path)

        error = exc_info.value
        assert "set but empty" in str(error)
        assert "ONEX_GROUP_ID" in str(error)

    def test_load_config_group_id_env_override_still_works(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """ONEX_GROUP_ID env override still works after OMN-8784 topic var removal."""
        runtime_dir = tmp_path / "runtime"
        runtime_dir.mkdir(parents=True)
        config_path = runtime_dir / "runtime_config.yaml"
        test_config = {
            "input_topic": "yaml-input",
            "output_topic": "yaml-output",
            "group_id": "yaml-group",
        }
        with open(config_path, "w") as f:
            yaml.dump(test_config, f)

        monkeypatch.delenv("ONEX_INPUT_TOPIC", raising=False)
        monkeypatch.delenv("ONEX_OUTPUT_TOPIC", raising=False)
        monkeypatch.setenv("ONEX_GROUP_ID", "valid-env-group")

        config = load_runtime_config(contracts_dir=tmp_path)

        assert config.input_topic == "yaml-input"
        assert config.output_topic == "yaml-output"
        assert config.consumer_group == "valid-env-group"

    def test_no_config_group_id_empty_string_raises_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """ONEX_GROUP_ID empty string raises ProtocolConfigurationError in no-config path."""
        monkeypatch.setenv("ONEX_GROUP_ID", "")
        monkeypatch.delenv("ONEX_INPUT_TOPIC", raising=False)
        monkeypatch.delenv("ONEX_OUTPUT_TOPIC", raising=False)

        with pytest.raises(ProtocolConfigurationError) as exc_info:
            load_runtime_config(contracts_dir=tmp_path)

        error = exc_info.value
        assert "set but empty" in str(error)
        assert "ONEX_GROUP_ID" in str(error)

    def test_no_config_group_id_valid_override_works(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """ONEX_GROUP_ID valid value is accepted in no-config path."""
        monkeypatch.setenv("ONEX_GROUP_ID", "my-test-group")
        monkeypatch.delenv("ONEX_INPUT_TOPIC", raising=False)
        monkeypatch.delenv("ONEX_OUTPUT_TOPIC", raising=False)

        config = load_runtime_config(contracts_dir=tmp_path)

        assert config.consumer_group == "my-test-group"


@pytest.mark.skipif(not _SERVICE_REGISTRY_AVAILABLE, reason=_SKIP_REASON)
class TestBootstrap:
    """Tests for the bootstrap function."""

    @pytest.fixture(autouse=True)
    def use_inmemory_event_bus(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Ensure inmemory event bus is used for all bootstrap tests by default.

        Most tests in this class focus on bootstrap behavior, not event bus
        configuration, so we force inmemory to avoid Kafka configuration
        errors — via a configured local-profile runtime config reached through
        the ONEX_CONTRACTS_DIR bootstrap pointer (OMN-17304; the old
        ONEX_EVENT_BUS_TYPE mechanism holds no tier any more).

        Tests that specifically test Kafka behavior (like
        test_bootstrap_creates_kafka_event_bus_when_configured) override this
        by explicitly setting/clearing environment variables.
        """
        from tests.unit.runtime.conftest import force_inmemory_runtime_config

        force_inmemory_runtime_config(monkeypatch, tmp_path)
        monkeypatch.delenv("OMNIBASE_INFRA_DB_URL", raising=False)

    @pytest.fixture
    def mock_runtime_host(self) -> Generator[MagicMock, None, None]:
        """Create a mock RuntimeHostProcess.

        Uses side_effect with async no-op functions to ensure coroutines
        created by AsyncMock are properly awaited and cleaned up, avoiding
        'coroutine was never awaited' warnings when asyncio.wait_for wraps
        the stop() call.
        """

        async def noop_start() -> None:
            """Async no-op for start that completes immediately."""

        async def noop_stop() -> None:
            """Async no-op for stop that completes immediately."""

        with patch(
            "omnibase_infra.runtime.service_kernel.RuntimeHostProcess"
        ) as mock_cls:
            mock_instance = MagicMock()
            mock_instance.start = AsyncMock(side_effect=noop_start)
            mock_instance.stop = AsyncMock(side_effect=noop_stop)
            mock_instance.input_topic = "requests"
            mock_instance.output_topic = "responses"
            mock_cls.return_value = mock_instance
            yield mock_cls

    @pytest.fixture
    def mock_event_bus(self) -> Generator[MagicMock, None, None]:
        """Create a mock event bus via select_event_bus.

        Since OMN-7076 moved bus creation into auto_configure.select_event_bus(),
        we patch that function to return a mock in-memory bus instance.
        """
        mock_instance = MagicMock()
        # Event bus async methods must be AsyncMocks
        mock_instance.start = AsyncMock()
        mock_instance.close = AsyncMock()
        # subscribe returns an async unsubscribe callback
        mock_unsubscribe = AsyncMock()
        mock_instance.subscribe = AsyncMock(return_value=mock_unsubscribe)
        with patch(
            "omnibase_infra.backends.auto_configure.select_event_bus",
            return_value=mock_instance,
        ) as mock_select:
            yield mock_select

    @pytest.fixture
    def mock_health_server(self) -> Generator[MagicMock, None, None]:
        """Create a mock ServiceHealth.

        Uses side_effect with async no-op functions to ensure coroutines
        are properly awaited and cleaned up.
        """

        async def noop_start() -> None:
            """Async no-op for start that completes immediately."""

        async def noop_stop() -> None:
            """Async no-op for stop that completes immediately."""

        with patch("omnibase_infra.services.health_checker.ServiceHealth") as mock_cls:
            mock_instance = MagicMock()
            mock_instance.start = AsyncMock(side_effect=noop_start)
            mock_instance.stop = AsyncMock(side_effect=noop_stop)
            mock_instance.is_running = True
            mock_cls.return_value = mock_instance
            yield mock_cls

    async def test_bootstrap_starts_and_stops_runtime(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_inmemory_runtime_config: MagicMock,
        mock_runtime_host: MagicMock,
        mock_event_bus: MagicMock,
        mock_health_server: MagicMock,
    ) -> None:
        """Test that bootstrap starts runtime and handles shutdown."""
        mock_instance = mock_runtime_host.return_value
        mock_health_instance = mock_health_server.return_value

        # Create a task that will set shutdown after a short delay
        async def delayed_shutdown() -> int:
            # Create a patched bootstrap that returns quickly
            with patch(
                "omnibase_infra.runtime.service_kernel.asyncio.Event"
            ) as mock_event:
                event_instance = MagicMock()
                # Make wait() return immediately
                event_instance.wait = AsyncMock(return_value=None)
                mock_event.return_value = event_instance

                return await bootstrap()

        exit_code = await delayed_shutdown()

        assert exit_code == 0
        mock_instance.start.assert_called_once()
        mock_instance.stop.assert_called_once()
        mock_health_instance.start.assert_called_once()
        mock_health_instance.stop.assert_called_once()

    @pytest.mark.parametrize("mounted", [False, True])
    async def test_bootstrap_shared_listener_lifecycle_requires_mount(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_inmemory_runtime_config: MagicMock,
        mock_runtime_host: MagicMock,
        mock_event_bus: MagicMock,
        mock_health_server: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        mounted: bool,
    ) -> None:
        """Only opted-in boots latch and drain, before the runtime stops."""
        import asyncio
        import signal

        from omnibase_infra.handlers import mixin_shared_listener

        mount = tmp_path / "handover"
        if mounted:
            mount.mkdir()
        monkeypatch.setattr(mixin_shared_listener, "HANDOVER_MOUNT", mount)
        health = mock_health_server.return_value

        async def drain() -> None:
            mock_runtime_host.return_value.stop.assert_not_called()
            health.mark_stopping.assert_called_once()

        # An unmounted provider retains its existing API: its new method is
        # deliberately not an AsyncMock, so awaiting it would fail bootstrap.
        if mounted:
            health.drain_shared_listener = AsyncMock(side_effect=drain)

        loop = asyncio.get_running_loop()
        with (
            patch.object(loop, "add_signal_handler") as register_signal,
            patch("omnibase_infra.runtime.service_kernel.asyncio.Event") as event,
        ):

            async def shutdown() -> None:
                handlers = [
                    call.args[1]
                    for call in register_signal.call_args_list
                    if call.args[0] == signal.SIGTERM
                ]
                if not handlers:
                    return  # Earlier boot steps also wait on asyncio.Event.
                if mounted:
                    mount.rmdir()  # Shutdown must retain the boot-time opt-in.
                handlers[0](signal.SIGTERM)

            event.return_value.wait = AsyncMock(side_effect=shutdown)
            assert await bootstrap() == 0

        if mounted:
            health.mark_stopping.assert_called_once()
            health.drain_shared_listener.assert_awaited_once()
        else:
            health.mark_stopping.assert_not_called()
            health.drain_shared_listener.assert_not_called()

    async def test_bootstrap_returns_error_on_unexpected_exception(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_inmemory_runtime_config: MagicMock,
        mock_runtime_host: MagicMock,
        mock_event_bus: MagicMock,
        mock_health_server: MagicMock,
    ) -> None:
        """Test that bootstrap returns 1 on unexpected exception."""
        mock_instance = mock_runtime_host.return_value
        mock_instance.start = AsyncMock(side_effect=Exception("Test error"))

        # Patch the shutdown event wait to avoid hanging
        with patch("omnibase_infra.runtime.service_kernel.asyncio.Event") as mock_event:
            event_instance = MagicMock()
            event_instance.wait = AsyncMock(return_value=None)
            mock_event.return_value = event_instance

            exit_code = await bootstrap()

        assert exit_code == 1
        # Cleanup attempted via finally block
        mock_instance.stop.assert_called_once()

    async def test_bootstrap_returns_error_on_config_error(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_runtime_host: MagicMock,
        mock_event_bus: MagicMock,
        mock_health_server: MagicMock,
    ) -> None:
        """Test that bootstrap returns 1 on ProtocolConfigurationError."""
        # Force config load to raise ProtocolConfigurationError
        with patch(
            "omnibase_infra.runtime.service_kernel.load_runtime_config",
            side_effect=ProtocolConfigurationError("Config error"),
        ):
            exit_code = await bootstrap()

        assert exit_code == 1
        # Runtime was never created, so stop should not be called
        mock_runtime_host.return_value.stop.assert_not_called()

    async def test_bootstrap_creates_event_bus_with_environment(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_inmemory_runtime_config: MagicMock,
        mock_runtime_host: MagicMock,
        mock_event_bus: MagicMock,
        mock_health_server: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Test that bootstrap creates event bus with correct environment."""
        monkeypatch.setenv("ONEX_ENVIRONMENT", "test-env")
        # Clear KAFKA_ENVIRONMENT so ONEX_ENVIRONMENT takes effect
        monkeypatch.delenv("KAFKA_ENVIRONMENT", raising=False)
        monkeypatch.delenv("KAFKA_BOOTSTRAP_SERVERS", raising=False)

        # Mock config declaring the inmemory transport (OMN-17304: the
        # config IS the resolution authority — this mock stands in for a
        # local-profile runtime config, so no env var is needed or honoured).
        mock_config = MagicMock()
        mock_config.name = "test-runtime"
        mock_config.input_topic = "test-input"
        mock_config.output_topic = "test-output"
        mock_config.group_id = "test-group"
        mock_config.contract_version = "v1"
        mock_config.event_bus = MagicMock()
        mock_config.event_bus.type = "inmemory"
        mock_config.event_bus.profile = "local"
        mock_config.event_bus.environment = "test-env"

        with (
            patch("omnibase_infra.runtime.service_kernel.asyncio.Event") as mock_event,
            patch(
                "omnibase_infra.runtime.service_kernel.load_runtime_config",
                return_value=mock_config,
            ),
        ):
            event_instance = MagicMock()
            event_instance.wait = AsyncMock(return_value=None)
            mock_event.return_value = event_instance

            await bootstrap()

        # Verify select_event_bus was called with correct environment
        mock_event_bus.assert_called_once()
        call_kwargs = mock_event_bus.call_args[1]
        assert call_kwargs["environment"] == "test-env"

    async def test_bootstrap_creates_kafka_event_bus_when_configured(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_runtime_host: MagicMock,
        mock_health_server: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Test that bootstrap calls select_event_bus with kafka params when configured."""
        monkeypatch.setenv("KAFKA_ENVIRONMENT", "dev")
        monkeypatch.setenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
        # Allow kafka: prefix in broker allowlist for this test
        monkeypatch.setenv("KAFKA_BROKER_ALLOWLIST", "kafka:,localhost:")
        # Clear ONEX_ENVIRONMENT to avoid interference
        monkeypatch.delenv("ONEX_ENVIRONMENT", raising=False)
        # OMN-17304: "configured" means the runtime's OWN config declares
        # kafka — override the class autouse fixture's inmemory pointer with
        # a kafka-declaring runtime config (the env var holds no tier).
        kafka_contracts = tmp_path / "kafka-contracts"
        (kafka_contracts / "runtime").mkdir(parents=True, exist_ok=True)
        (kafka_contracts / "runtime" / "runtime_config.yaml").write_text(
            (
                'name: "runtime_config"\n'
                'description: "Test-local kafka runtime config (OMN-17304)"\n'
                'input_topic: "requests"\n'
                'output_topic: "responses"\n'
                'group_id: "onex-runtime"\n'
                "event_bus:\n"
                '  type: "kafka"\n'
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv("ONEX_CONTRACTS_DIR", str(kafka_contracts))
        monkeypatch.delenv("ONEX_EVENT_BUS_TYPE", raising=False)

        mock_bus_instance = MagicMock(spec=ProtocolEventBusLike)
        mock_bus_instance.start = AsyncMock()
        mock_bus_instance.close = AsyncMock()
        mock_bus_instance.subscribe = AsyncMock(return_value=AsyncMock())

        with (
            patch(
                "omnibase_infra.backends.auto_configure.select_event_bus",
                return_value=mock_bus_instance,
            ) as mock_select,
            patch("omnibase_infra.runtime.service_kernel.asyncio.Event") as mock_event,
        ):
            event_instance = MagicMock()
            event_instance.wait = AsyncMock(return_value=None)
            mock_event.return_value = event_instance

            await bootstrap()

        # Verify select_event_bus was called with kafka bootstrap servers AND
        # the config-resolved kafka transport (OMN-17304: the configured
        # authority, not an env var, selected it).
        mock_select.assert_called_once()
        call_kwargs = mock_select.call_args[1]
        assert call_kwargs["bus_type"] == "kafka"
        assert call_kwargs["kafka_bootstrap_servers"] == "kafka:9092"
        assert call_kwargs["environment"] == "dev"

    @staticmethod
    def _never_wiring_manifest() -> ModelAutoWiringManifest:
        """Three contracts, three ordinary reasons not to wire (OMN-15474).

        No ``handler_routing`` (declares no local handler), no
        ``subscribe_topics`` (consumes nothing), and ``plugin_managed`` (a
        domain plugin owns the subscription, OMN-10864). None is an error
        state; all three are shapes the live discovered manifest carries at
        steady state, and none of them may vanish from the wiring report.
        """

        def _c(name: str, **overrides: object) -> ModelDiscoveredContract:
            return ModelDiscoveredContract(
                name=name,
                node_type="COMPUTE_GENERIC",
                contract_version=ModelContractVersion(major=1, minor=0, patch=0),
                contract_path=Path("/fake") / f"{name}.yaml",
                entry_point_name=name,
                package_name="omnibase_infra",
                **overrides,  # type: ignore[arg-type]
            )

        return ModelAutoWiringManifest(
            contracts=(
                _c("node_totality_boot_no_handler_routing"),
                _c(
                    "node_totality_boot_no_subscribe_topics",
                    event_bus=ModelEventBusWiring(
                        subscribe_topics=(), publish_topics=()
                    ),
                ),
                _c(
                    "node_totality_boot_plugin_managed",
                    event_bus=ModelEventBusWiring(
                        subscribe_topics=("onex.evt.platform.totality-boot.v1",),
                        publish_topics=(),
                        plugin_managed=True,
                    ),
                ),
            ),
            errors=(),
        )

    async def test_bootstrap_completes_when_auto_wiring_reports_no_wired_contracts(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_inmemory_runtime_config: MagicMock,
        mock_runtime_host: MagicMock,
        mock_event_bus: MagicMock,
        mock_health_server: MagicMock,
    ) -> None:
        """OMN-15474 regression: a boot that wires nothing must not abort.

        This is the failure that took 24 kernel tests down: discovery finds
        contracts, the wiring engine wires none of them, and
        ``subscribe_wired_contract_topics`` compares a real manifest against a
        report that reached no verdict on any of it. The report is required to
        be TOTAL — every contract carries an explicit skipped-with-a-reason
        row — so the bijection holds and boot proceeds with zero
        subscriptions.

        ``subscribe_wired_contract_topics`` and ``MessageDispatchEngine`` are
        real here; only the wiring engine is the suite's shared stand-in. The
        seam under test is therefore the product's, not the fixture's.
        """
        with (
            patch(
                "omnibase_infra.runtime.auto_wiring.discover_contracts",
                return_value=self._never_wiring_manifest(),
            ),
            patch("omnibase_infra.runtime.service_kernel.asyncio.Event") as mock_event,
        ):
            event_instance = MagicMock()
            event_instance.wait = AsyncMock(return_value=None)
            mock_event.return_value = event_instance

            exit_code = await bootstrap()

        assert exit_code == 0

    async def test_bootstrap_completes_with_the_real_wiring_engine(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_inmemory_runtime_config: MagicMock,
        mock_runtime_host: MagicMock,
        mock_event_bus: MagicMock,
        mock_health_server: MagicMock,
    ) -> None:
        """The same boot with the wiring engine UNSTUBBED (OMN-15474).

        ``mock_wire_infrastructure`` patches ``wire_from_manifest`` out; this
        test puts the real one back so discover -> wire -> freeze -> subscribe
        is product code end to end. It is the artifact that runs: the engine's
        totality post-condition and the subscription identity check are
        exercised against each other with no fixture in between.
        """
        from omnibase_infra.runtime.auto_wiring.handler_wiring import (
            wire_from_manifest as real_wire_from_manifest,
        )

        with (
            patch(
                "omnibase_infra.runtime.auto_wiring.discover_contracts",
                return_value=self._never_wiring_manifest(),
            ),
            patch(
                "omnibase_infra.runtime.auto_wiring.wire_from_manifest",
                new=real_wire_from_manifest,
            ),
            patch("omnibase_infra.runtime.service_kernel.asyncio.Event") as mock_event,
        ):
            event_instance = MagicMock()
            event_instance.wait = AsyncMock(return_value=None)
            mock_event.return_value = event_instance

            exit_code = await bootstrap()

        assert exit_code == 0

    @pytest.mark.parametrize(
        ("prefetched_value", "kernel_status"),
        [
            (None, "degraded_error"),
            (None, "skipped"),
            ("", "ok"),
            ("   ", "ok"),
            ("test-token", "ok"),
        ],
    )
    async def test_required_secret_gate_after_infisical_prefetch(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_inmemory_runtime_config: MagicMock,
        mock_runtime_host: MagicMock,
        mock_event_bus: MagicMock,
        mock_health_server: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
        prefetched_value: str | None,
        kernel_status: str,
    ) -> None:
        """A failed/empty prefetch cannot admit a secret-dependent contract.

        A skipped kernel prefetch (no inline credentials) stays pending, so the
        runtime retries with its handler registry's secret resolver.
        """
        from omnibase_infra.runtime.auto_wiring.handler_wiring import (
            wire_from_manifest as real_wire_from_manifest,
        )
        from omnibase_infra.runtime.runtime_profile import load_runtime_profile

        monkeypatch.setenv("INFISICAL_ADDR", "https://infisical.example")
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        monkeypatch.delenv("ONEX_RUNTIME_NODE_SELECTION", raising=False)
        monkeypatch.delenv("ONEX_RUNTIME_FOLDED_PROFILES", raising=False)
        monkeypatch.setenv("RUNTIME_PROFILE", "main")
        profile = load_runtime_profile().model_copy(
            update={"prefetch_policy": "best_effort"}
        )
        source = self._never_wiring_manifest()
        gated_name = source.contracts[0].name
        manifest = source.model_copy(
            update={
                "contracts": (
                    source.contracts[0].model_copy(
                        update={"required_secrets": ("GITHUB_TOKEN",)}
                    ),
                    source.contracts[1],
                )
            }
        )
        order: list[str] = []

        async def prefetch(**kwargs: object) -> str:
            order.append("prefetch")
            if prefetched_value is not None:
                monkeypatch.setenv("GITHUB_TOKEN", prefetched_value)
            return kernel_status

        async def wire(**kwargs: object) -> ModelAutoWiringReport:
            order.append("wire")
            return await real_wire_from_manifest(**kwargs)

        with (
            patch(
                "omnibase_infra.runtime.service_kernel.prefetch_runtime_config",
                new=prefetch,
            ),
            patch(
                "omnibase_infra.runtime.service_kernel.load_runtime_profile",
                return_value=profile,
            ),
            patch(
                "omnibase_infra.runtime.auto_wiring.discover_contracts",
                return_value=manifest,
            ),
            patch(
                "omnibase_infra.runtime.auto_wiring.wire_from_manifest",
                side_effect=wire,
            ) as wiring,
            patch("omnibase_infra.runtime.service_kernel.asyncio.Event") as event,
        ):
            event.return_value.wait = AsyncMock(return_value=None)
            assert await bootstrap() == 0

        wired_manifest = wiring.call_args.kwargs["manifest"]
        assert (gated_name in {c.name for c in wired_manifest.contracts}) is bool(
            prefetched_value and prefetched_value.strip()
        )
        served_manifest = (
            mock_health_server.return_value.attach_manifest.call_args.args[0]
        )
        skips = [
            s for s in served_manifest.skips if s.reason == "required_secret_absent"
        ]
        if prefetched_value and prefetched_value.strip():
            assert not skips
        else:
            assert len(skips) == 1
            assert skips[0].membership[0].contract == gated_name
            assert skips[0].membership[0].joined is False
            assert skips[0].membership[0].token == "absent"
        assert order == ["prefetch", "wire"]
        assert mock_runtime_host.call_args.kwargs["config_prefetch_status"] == (
            "pending" if kernel_status == "skipped" else kernel_status
        )

    @pytest.mark.parametrize("selection", ["profile", "node"])
    async def test_required_secret_gate_ignores_excluded_contracts(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_inmemory_runtime_config: MagicMock,
        mock_runtime_host: MagicMock,
        mock_event_bus: MagicMock,
        mock_health_server: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        selection: str,
    ) -> None:
        """Only selected nodes contribute required secrets or absence records."""
        from omnibase_infra.runtime.auto_wiring import required_secret_names

        monkeypatch.delenv("INFISICAL_ADDR", raising=False)
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        monkeypatch.setenv("RUNTIME_PROFILE", "main")
        monkeypatch.delenv("ONEX_RUNTIME_NODE_SELECTION", raising=False)
        monkeypatch.delenv("ONEX_RUNTIME_FOLDED_PROFILES", raising=False)
        source = self._never_wiring_manifest()
        excluded = source.contracts[0].model_copy(
            update={
                "required_secrets": ("GITHUB_TOKEN",),
                "runtime_profiles": ("effects",) if selection == "profile" else (),
            }
        )
        selected = source.contracts[1]
        if selection == "node":
            monkeypatch.setenv("ONEX_RUNTIME_NODE_SELECTION", selected.name)
        manifest = source.model_copy(update={"contracts": (excluded, selected)})
        with (
            patch(
                "omnibase_infra.runtime.auto_wiring.discover_contracts",
                return_value=manifest,
            ),
            patch(
                "omnibase_infra.runtime.auto_wiring.required_secret_names",
                wraps=required_secret_names,
            ) as names,
            patch("omnibase_infra.runtime.service_kernel.asyncio.Event") as event,
        ):
            event.return_value.wait = AsyncMock(return_value=None)
            assert await bootstrap() == 0

        served_manifest = (
            mock_health_server.return_value.attach_manifest.call_args.args[0]
        )
        assert not any(
            s.reason == "required_secret_absent" for s in served_manifest.skips
        )
        assert "token=absent" not in caplog.text
        assert "GITHUB_TOKEN" not in caplog.text
        names.assert_called_once()
        assert {c.name for c in names.call_args.args[0].contracts} == {selected.name}

    async def test_bootstrap_defers_auto_wiring_subscriptions_until_after_freeze(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_inmemory_runtime_config: MagicMock,
        mock_runtime_host: MagicMock,
        mock_event_bus: MagicMock,
        mock_health_server: MagicMock,
    ) -> None:
        order: list[str] = []

        manifest = ModelAutoWiringManifest(
            contracts=(
                ModelDiscoveredContract(
                    name="node_registration_orchestrator",
                    node_type="ORCHESTRATOR_GENERIC",
                    contract_version=ModelContractVersion(major=1, minor=1, patch=0),
                    contract_path=Path("/fake/contract.yaml"),
                    entry_point_name="node_registration_orchestrator",
                    package_name="omnibase_infra",
                    event_bus=ModelEventBusWiring(
                        subscribe_topics=("onex.evt.platform.node-introspection.v1",),
                        publish_topics=(),
                    ),
                    handler_routing=None,
                ),
            ),
            errors=(),
        )

        async def fake_wire_from_manifest(**kwargs: object) -> ModelAutoWiringReport:
            order.append("wire")
            assert kwargs["subscribe_immediately"] is False
            return ModelAutoWiringReport(
                results=(
                    ModelContractWiringResult(
                        contract_name="node_registration_orchestrator",
                        package_name="omnibase_infra",
                        outcome=EnumWiringOutcome.WIRED,
                    ),
                ),
                duplicates=(),
            )

        async def fake_subscribe_wired_contract_topics(
            **kwargs: object,
        ) -> dict[str, tuple[str, ...]]:
            order.append("subscribe")
            return {
                "node_registration_orchestrator": (
                    "onex.evt.platform.node-introspection.v1",
                )
            }

        def freeze_and_record(
            engine_self: object, *, freeze_gc_heap: bool = False
        ) -> None:
            assert freeze_gc_heap is True
            order.append("freeze")

        with (
            patch(
                "omnibase_infra.runtime.auto_wiring.discover_contracts",
                return_value=manifest,
            ),
            patch(
                "omnibase_infra.runtime.auto_wiring.wire_from_manifest",
                side_effect=fake_wire_from_manifest,
            ),
            patch(
                "omnibase_infra.runtime.auto_wiring.subscribe_wired_contract_topics",
                side_effect=fake_subscribe_wired_contract_topics,
            ),
            patch(
                "omnibase_infra.runtime.message_dispatch_engine.MessageDispatchEngine.freeze",
                new=freeze_and_record,
            ),
            patch("omnibase_infra.runtime.service_kernel.asyncio.Event") as mock_event,
        ):
            event_instance = MagicMock()
            event_instance.wait = AsyncMock(return_value=None)
            mock_event.return_value = event_instance

            exit_code = await bootstrap()

        assert exit_code == 0
        assert order == ["wire", "freeze", "subscribe"]

    async def test_bootstrap_starts_plugin_consumers_before_auto_wired_joins(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_inmemory_runtime_config: MagicMock,
        mock_runtime_host: MagicMock,
        mock_event_bus: MagicMock,
        mock_health_server: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """OMN-18087: plugin consumers (delegation's among them) join first.

        Behind the auto-wired interleave they waited for every auto-wired
        group join; on the dev lane on 2026-10-28 that left delegation without a
        consumer for 37 minutes after a recreate.
        """
        from omnibase_infra.adapters.llm.plugin_llm import PluginLlm

        # PluginLlm is the one plugin this harness activates on its own, and
        # only when an LLM endpoint is configured; configure one so the test
        # does not depend on the host's environment.
        monkeypatch.setenv("LLM_CODER_URL", "http://127.0.0.1:9/v1")
        from omnibase_infra.runtime.models.model_domain_plugin_config import (
            ModelDomainPluginConfig,
        )
        from omnibase_infra.runtime.models.model_domain_plugin_result import (
            ModelDomainPluginResult,
        )

        order: list[str] = []
        manifest = ModelAutoWiringManifest(
            contracts=(
                ModelDiscoveredContract(
                    name="node_registration_orchestrator",
                    node_type="ORCHESTRATOR_GENERIC",
                    contract_version=ModelContractVersion(major=1, minor=1, patch=0),
                    contract_path=Path("/fake/contract.yaml"),
                    entry_point_name="node_registration_orchestrator",
                    package_name="omnibase_infra",
                    event_bus=ModelEventBusWiring(
                        subscribe_topics=("onex.evt.platform.node-introspection.v1",),
                        publish_topics=(),
                    ),
                    handler_routing=None,
                ),
            ),
            errors=(),
        )
        original_start_consumers = PluginLlm.start_consumers

        async def record_plugin_consumers(
            self: PluginLlm, config: ModelDomainPluginConfig
        ) -> ModelDomainPluginResult:
            order.append("plugin_consumers")
            return await original_start_consumers(self, config)

        async def fake_wire_from_manifest(**kwargs: object) -> ModelAutoWiringReport:
            return ModelAutoWiringReport(
                results=(
                    ModelContractWiringResult(
                        contract_name="node_registration_orchestrator",
                        package_name="omnibase_infra",
                        outcome=EnumWiringOutcome.WIRED,
                    ),
                ),
                duplicates=(),
            )

        async def fake_subscribe_wired_contract_topics(
            **kwargs: object,
        ) -> dict[str, tuple[str, ...]]:
            order.append("auto_wired_joins")
            return {}

        with (
            patch(
                "omnibase_infra.runtime.auto_wiring.discover_contracts",
                return_value=manifest,
            ),
            patch(
                "omnibase_infra.runtime.auto_wiring.wire_from_manifest",
                side_effect=fake_wire_from_manifest,
            ),
            patch(
                "omnibase_infra.runtime.auto_wiring.subscribe_wired_contract_topics",
                side_effect=fake_subscribe_wired_contract_topics,
            ),
            patch.object(PluginLlm, "start_consumers", new=record_plugin_consumers),
            patch("omnibase_infra.runtime.service_kernel.asyncio.Event") as mock_event,
        ):
            event_instance = MagicMock()
            event_instance.wait = AsyncMock(return_value=None)
            mock_event.return_value = event_instance

            exit_code = await bootstrap()

        assert exit_code == 0
        assert "plugin_consumers" in order
        assert "auto_wired_joins" in order
        assert order.index("plugin_consumers") < order.index("auto_wired_joins")

    @pytest.mark.parametrize(
        ("selected", "group_id"),
        [(False, "onex-runtime-main"), (True, ""), (True, "onex-runtime-member")],
        ids=["main", "node-bound", "node-bound-declared"],
    )
    async def test_bootstrap_hands_the_host_process_a_selection_scoped_service(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_inmemory_runtime_config: MagicMock,
        mock_runtime_host: MagicMock,
        mock_event_bus: MagicMock,
        mock_health_server: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
        selected: bool,
        group_id: str,
    ) -> None:
        """OMN-18087: a node-bound process joins no consumer group of the main runtime.

        The writer and the main runtime read one ``runtime_config.yaml`` under one
        ``KAFKA_INSTANCE_ID``; the service name the host process and the plugin
        consumers derive their groups from is the only part that differs between
        them. Runs ``bootstrap`` and reads what it handed to both.
        """
        from omnibase_infra.adapters.llm.plugin_llm import PluginLlm
        from omnibase_infra.runtime.models.model_domain_plugin_config import (
            ModelDomainPluginConfig,
        )
        from omnibase_infra.runtime.models.model_domain_plugin_result import (
            ModelDomainPluginResult,
        )

        contract_name = "node_registration_orchestrator"
        monkeypatch.setenv("LLM_CODER_URL", "http://127.0.0.1:9/v1")
        monkeypatch.delenv("ONEX_RUNTIME_NODE_SELECTION", raising=False)
        monkeypatch.delenv("ONEX_RUNTIME_NODE_EXCLUSION", raising=False)
        if group_id:
            monkeypatch.setenv("ONEX_GROUP_ID", group_id)
        else:
            monkeypatch.delenv("ONEX_GROUP_ID", raising=False)
        if selected:
            monkeypatch.setenv("ONEX_RUNTIME_NODE_SELECTION", contract_name)
        manifest = ModelAutoWiringManifest(
            contracts=(
                ModelDiscoveredContract(
                    name=contract_name,
                    node_type="ORCHESTRATOR_GENERIC",
                    contract_version=ModelContractVersion(major=1, minor=1, patch=0),
                    contract_path=Path("/fake/contract.yaml"),
                    entry_point_name=contract_name,
                    package_name="omnibase_infra",
                    event_bus=ModelEventBusWiring(
                        subscribe_topics=("onex.evt.platform.node-introspection.v1",),
                        publish_topics=(),
                    ),
                    handler_routing=None,
                ),
            ),
            errors=(),
        )
        plugin_services: list[str] = []
        original_start_consumers = PluginLlm.start_consumers

        async def record_plugin_identity(
            self: PluginLlm, config: ModelDomainPluginConfig
        ) -> ModelDomainPluginResult:
            assert config.node_identity is not None
            plugin_services.append(config.node_identity.service)
            return await original_start_consumers(self, config)

        async def fake_wire_from_manifest(**kwargs: object) -> ModelAutoWiringReport:
            return ModelAutoWiringReport(results=(), duplicates=())

        async def fake_subscribe_wired_contract_topics(
            **kwargs: object,
        ) -> dict[str, tuple[str, ...]]:
            return {}

        with (
            patch(
                "omnibase_infra.runtime.auto_wiring.discover_contracts",
                return_value=manifest,
            ),
            patch(
                "omnibase_infra.runtime.auto_wiring.wire_from_manifest",
                side_effect=fake_wire_from_manifest,
            ),
            patch(
                "omnibase_infra.runtime.auto_wiring.subscribe_wired_contract_topics",
                side_effect=fake_subscribe_wired_contract_topics,
            ),
            patch.object(PluginLlm, "start_consumers", new=record_plugin_identity),
            patch("omnibase_infra.runtime.service_kernel.asyncio.Event") as mock_event,
        ):
            event_instance = MagicMock()
            event_instance.wait = AsyncMock(return_value=None)
            mock_event.return_value = event_instance

            exit_code = await bootstrap()

        assert exit_code == 0
        host_config = mock_runtime_host.call_args.kwargs["config"]
        node_name = host_config["node_name"]
        assert node_name
        assert plugin_services, "the plugin consumers were never started"
        if selected:
            assert host_config["service_name"] != node_name
            assert host_config["service_name"].startswith(node_name)
            assert host_config["service_name"].endswith(group_id or contract_name)
        else:
            assert host_config["service_name"] == node_name
        assert plugin_services == [host_config["service_name"]]

    async def test_bootstrap_fails_when_kafka_configured_without_bootstrap_servers(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_runtime_host: MagicMock,
        mock_health_server: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Test that bootstrap returns error when kafka is configured but KAFKA_BOOTSTRAP_SERVERS is not set.

        This prevents implicit localhost:9092 fallback which can cause confusing behavior
        when someone configures event_bus.type='kafka' but forgets to set the env var.

        Note: bootstrap() catches ProtocolConfigurationError and returns exit code 1,
        so we verify via return value and logged error message.
        """
        # Clear KAFKA_BOOTSTRAP_SERVERS to ensure it's not set
        monkeypatch.delenv("KAFKA_BOOTSTRAP_SERVERS", raising=False)
        # Clear any CI override that would force inmemory event bus
        monkeypatch.delenv("ONEX_EVENT_BUS_TYPE", raising=False)
        monkeypatch.setenv("ONEX_ENVIRONMENT", "test-env")
        monkeypatch.setenv("ONEX_CONTRACTS_DIR", str(tmp_path))

        # Create config that requests kafka event bus
        runtime_config_dir = tmp_path / "runtime"
        runtime_config_dir.mkdir()
        config_file = runtime_config_dir / "runtime_config.yaml"
        config_file.write_text(
            """
input_topic: requests
output_topic: responses
consumer_group: onex-runtime
event_bus:
  type: kafka
  environment: test
  circuit_breaker_threshold: 5
shutdown:
  grace_period_seconds: 30
"""
        )

        # Bootstrap should return error exit code (1)
        exit_code = await bootstrap()
        assert exit_code == 1, "Expected exit code 1 for configuration error"

        # Verify error message was logged with helpful information
        assert "KAFKA_BOOTSTRAP_SERVERS" in caplog.text
        assert "kafka" in caplog.text.lower()

    async def test_bootstrap_uses_contracts_dir_from_env(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_inmemory_runtime_config: MagicMock,
        mock_runtime_host: MagicMock,
        mock_event_bus: MagicMock,
        mock_health_server: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Test that bootstrap uses ONEX_CONTRACTS_DIR from environment.

        Uses pytest's tmp_path fixture for automatic temporary directory cleanup.
        """
        monkeypatch.setenv("ONEX_CONTRACTS_DIR", str(tmp_path))

        # Create a minimal runtime config with required name field (OMN-1602)
        runtime_dir = tmp_path / "runtime"
        runtime_dir.mkdir(parents=True)
        config_file = runtime_dir / "runtime_config.yaml"
        config_file.write_text(
            # OMN-17304: an omitted event_bus block means the model default
            # (kafka), which needs a broker — these tests want the in-memory
            # bus, so the config declares it first-class under local profile.
            'name: test-kernel\nevent_bus:\n  type: "inmemory"\n  profile: "local"\n'
        )

        with patch("omnibase_infra.runtime.service_kernel.asyncio.Event") as mock_event:
            event_instance = MagicMock()
            event_instance.wait = AsyncMock(return_value=None)
            mock_event.return_value = event_instance

            exit_code = await bootstrap()

        assert exit_code == 0

    async def test_bootstrap_handles_windows_signal_setup(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_inmemory_runtime_config: MagicMock,
        mock_runtime_host: MagicMock,
        mock_event_bus: MagicMock,
        mock_health_server: MagicMock,
    ) -> None:
        """Test that bootstrap sets up signal handlers on Windows."""
        import signal

        with patch("omnibase_infra.runtime.service_kernel.sys.platform", "win32"):
            with patch(
                "omnibase_infra.runtime.service_kernel.signal.signal"
            ) as mock_signal:
                with patch(
                    "omnibase_infra.runtime.service_kernel.asyncio.Event"
                ) as mock_event:
                    event_instance = MagicMock()
                    event_instance.wait = AsyncMock(return_value=None)
                    mock_event.return_value = event_instance

                    exit_code = await bootstrap()

                assert exit_code == 0
                # Verify signal.signal was called for SIGINT on Windows
                mock_signal.assert_called_once()
                call_args = mock_signal.call_args
                assert call_args[0][0] == signal.SIGINT

    async def test_bootstrap_shutdown_timeout_logs_warning(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_inmemory_runtime_config: MagicMock,
        mock_runtime_host: MagicMock,
        mock_event_bus: MagicMock,
        mock_health_server: MagicMock,
    ) -> None:
        """Test that shutdown timeout logs warning and continues gracefully."""
        import asyncio

        mock_instance = mock_runtime_host.return_value

        # Make stop() hang indefinitely (simulating a stuck shutdown)
        async def never_complete() -> None:
            await asyncio.sleep(100)  # Will be cancelled by timeout

        mock_instance.stop = AsyncMock(side_effect=never_complete)

        # Create config with very short grace period for testing
        from omnibase_infra.runtime.models import (
            ModelEventBusConfig,
            ModelRuntimeConfig,
            ModelShutdownConfig,
        )

        test_config = ModelRuntimeConfig(
            name="test-kernel",  # Required for introspection subscription (OMN-1602)
            # OMN-17304: config is the transport authority — declare the
            # in-memory bus first-class (local profile) instead of relying on
            # the removed ONEX_EVENT_BUS_TYPE tier.
            event_bus=ModelEventBusConfig(type="inmemory", profile="local"),
            shutdown=ModelShutdownConfig(
                grace_period_seconds=0
            ),  # 0 second timeout for instant timeout
        )

        with patch(
            "omnibase_infra.runtime.service_kernel.load_runtime_config",
            return_value=test_config,
        ):
            with patch(
                "omnibase_infra.runtime.service_kernel.asyncio.Event"
            ) as mock_event:
                event_instance = MagicMock()
                event_instance.wait = AsyncMock(return_value=None)
                mock_event.return_value = event_instance

                with patch(
                    "omnibase_infra.runtime.service_kernel.logger"
                ) as mock_logger:
                    exit_code = await bootstrap()

        # Should still exit successfully despite timeout
        assert exit_code == 0
        # Verify warning was logged about timeout
        warning_calls = [
            call
            for call in mock_logger.warning.call_args_list
            if "timed out" in str(call).lower()
        ]
        assert len(warning_calls) == 1
        # The warning uses %s formatting, so check for the format string and arg
        call_args = warning_calls[0][0]  # positional args tuple
        assert "timed out" in call_args[0].lower()
        assert call_args[1] == 0  # grace_period_seconds value

    async def test_bootstrap_uses_config_grace_period(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_inmemory_runtime_config: MagicMock,
        mock_runtime_host: MagicMock,
        mock_event_bus: MagicMock,
        mock_health_server: MagicMock,
    ) -> None:
        """Test that bootstrap uses grace_period_seconds from config."""
        # Create config with custom grace period
        from omnibase_infra.runtime.models import (
            ModelEventBusConfig,
            ModelRuntimeConfig,
            ModelShutdownConfig,
        )

        test_config = ModelRuntimeConfig(
            name="test-kernel",  # Required for introspection subscription (OMN-1602)
            # OMN-17304: config is the transport authority — declare the
            # in-memory bus first-class (local profile) instead of relying on
            # the removed ONEX_EVENT_BUS_TYPE tier.
            event_bus=ModelEventBusConfig(type="inmemory", profile="local"),
            shutdown=ModelShutdownConfig(grace_period_seconds=45),  # Custom timeout
        )

        async def mock_wait_for_impl(
            coro: Coroutine[object, object, None], *, timeout: float
        ) -> None:
            """Mock wait_for that properly closes the coroutine argument."""
            coro.close()  # Close the coroutine to prevent RuntimeWarning

        with patch(
            "omnibase_infra.runtime.service_kernel.load_runtime_config",
            return_value=test_config,
        ):
            with patch(
                "omnibase_infra.runtime.service_kernel.asyncio.Event"
            ) as mock_event:
                event_instance = MagicMock()
                event_instance.wait = AsyncMock(return_value=None)
                mock_event.return_value = event_instance

                with patch(
                    "omnibase_infra.runtime.service_kernel.asyncio.wait_for",
                    side_effect=mock_wait_for_impl,
                ) as mock_wait_for:
                    exit_code = await bootstrap()

        assert exit_code == 0
        # Verify wait_for was called with correct timeout for shutdown
        # Note: wait_for may be called multiple times (once for producer start,
        # once for shutdown), so we check that at least one call used our timeout
        assert mock_wait_for.call_count >= 1
        # Find the shutdown call that used our configured grace period
        shutdown_calls = [
            call
            for call in mock_wait_for.call_args_list
            if call[1].get("timeout") == 45
        ]
        assert len(shutdown_calls) >= 1, (
            f"Expected at least one wait_for call with timeout=45, "
            f"got calls: {mock_wait_for.call_args_list}"
        )

    async def test_bootstrap_passes_container_to_service_health(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_inmemory_runtime_config: MagicMock,
        mock_runtime_host: MagicMock,
        mock_event_bus: MagicMock,
        mock_health_server: MagicMock,
    ) -> None:
        """Test that bootstrap passes container to ServiceHealth.

        Verifies that the ModelONEXContainer instance created during bootstrap
        is correctly passed to the ServiceHealth constructor.
        """
        with patch("omnibase_infra.runtime.service_kernel.asyncio.Event") as mock_event:
            event_instance = MagicMock()
            event_instance.wait = AsyncMock(return_value=None)
            mock_event.return_value = event_instance

            exit_code = await bootstrap()

        assert exit_code == 0
        # Verify ServiceHealth was called with container parameter
        mock_health_server.assert_called_once()
        call_kwargs = mock_health_server.call_args.kwargs
        assert "container" in call_kwargs, (
            "Expected 'container' parameter to be passed to ServiceHealth"
        )
        # Verify the container is the mocked container instance
        # (mock_wire_infrastructure mocks ModelONEXContainer, so it returns MagicMock)
        container_arg = call_kwargs["container"]
        assert container_arg is not None, "Container should not be None"

    @pytest.mark.unit
    async def test_bootstrap_starts_service_health_before_runtime_attach(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_inmemory_runtime_config: MagicMock,
        mock_runtime_host: MagicMock,
        mock_event_bus: MagicMock,
        mock_health_server: MagicMock,
    ) -> None:
        """Test that bootstrap starts ServiceHealth before runtime attachment.

        OMN-9741 binds /health before long Kafka subscription startup, so the
        ServiceHealth constructor must not require RuntimeHostProcess.
        """
        from omnibase_infra.runtime.service_kernel import KERNEL_VERSION
        from omnibase_infra.services.health_checker import DEFAULT_HTTP_PORT

        with patch("omnibase_infra.runtime.service_kernel.asyncio.Event") as mock_event:
            event_instance = MagicMock()
            event_instance.wait = AsyncMock(return_value=None)
            mock_event.return_value = event_instance

            exit_code = await bootstrap()

        assert exit_code == 0
        mock_health_server.assert_called_once()
        call_kwargs = mock_health_server.call_args.kwargs

        # Runtime is attached later after RuntimeHostProcess construction.
        expected_params = {"container", "port", "version"}
        actual_params = set(call_kwargs.keys())
        assert expected_params == actual_params, (
            f"Expected ServiceHealth params {expected_params}, got {actual_params}"
        )

        assert call_kwargs["container"] is not None, "Container should not be None"
        assert call_kwargs["port"] == DEFAULT_HTTP_PORT
        assert call_kwargs["version"] == KERNEL_VERSION
        mock_health_server.return_value.start.assert_awaited_once()
        mock_health_server.return_value.attach_runtime.assert_called_once_with(
            mock_runtime_host.return_value
        )
        method_names = [
            method_call[0]
            for method_call in mock_health_server.return_value.method_calls
        ]
        assert method_names.index("start") < method_names.index("attach_runtime"), (
            "Expected ServiceHealth.start() before attach_runtime()"
        )

    async def test_bootstrap_logs_run_loop_entered_and_shutdown_reason(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_inmemory_runtime_config: MagicMock,
        mock_runtime_host: MagicMock,
        mock_event_bus: MagicMock,
        mock_health_server: MagicMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Test that bootstrap emits RUN_LOOP_ENTERED and RUN_LOOP_EXITED logs (OMN-3591).

        The run-loop markers let operators verify in ``docker logs`` that the
        kernel reached the blocking wait and did not exit prematurely.
        """
        with patch("omnibase_infra.runtime.service_kernel.asyncio.Event") as mock_event:
            event_instance = MagicMock()
            event_instance.wait = AsyncMock(return_value=None)
            mock_event.return_value = event_instance

            with caplog.at_level(
                "INFO", logger="omnibase_infra.runtime.service_kernel"
            ):
                exit_code = await bootstrap()

        assert exit_code == 0

        # Verify RUN_LOOP_ENTERED is logged
        run_loop_entered = [
            r for r in caplog.records if "RUN_LOOP_ENTERED" in r.message
        ]
        assert len(run_loop_entered) == 1, (
            "Expected exactly one RUN_LOOP_ENTERED log message"
        )

        # Verify RUN_LOOP_EXITED is logged with reason
        run_loop_exited = [r for r in caplog.records if "RUN_LOOP_EXITED" in r.message]
        assert len(run_loop_exited) == 1, (
            "Expected exactly one RUN_LOOP_EXITED log message"
        )
        # When no signal triggers shutdown (mock returns immediately),
        # the reason should be "unknown" (no signal handler was invoked)
        assert "reason=unknown" in run_loop_exited[0].message

    async def test_bootstrap_banner_includes_runtime_profile(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_inmemory_runtime_config: MagicMock,
        mock_runtime_host: MagicMock,
        mock_event_bus: MagicMock,
        mock_health_server: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Test that bootstrap banner includes RUNTIME_PROFILE (OMN-3591).

        Workers set RUNTIME_PROFILE=workers so operators can distinguish
        main/effects/workers in container logs.
        """
        monkeypatch.setenv("RUNTIME_PROFILE", "workers")

        with patch("omnibase_infra.runtime.service_kernel.asyncio.Event") as mock_event:
            event_instance = MagicMock()
            event_instance.wait = AsyncMock(return_value=None)
            mock_event.return_value = event_instance

            with caplog.at_level(
                "INFO", logger="omnibase_infra.runtime.service_kernel"
            ):
                exit_code = await bootstrap()

        assert exit_code == 0

        # Find the banner log message (contains the "=" separator)
        banner_msgs = [
            r.message for r in caplog.records if "ONEX Runtime Kernel" in r.message
        ]
        assert len(banner_msgs) >= 1, "Expected banner log message"
        # Banner should include profile
        assert "Profile: workers" in banner_msgs[0]


class TestConfigureLogging:
    """Tests for configure_logging function."""

    def test_configure_logging_default_level(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test that default log level is INFO."""
        monkeypatch.delenv("ONEX_LOG_LEVEL", raising=False)
        with patch("logging.basicConfig") as mock_config:
            configure_logging()

            mock_config.assert_called_once()
            call_kwargs = mock_config.call_args[1]
            assert call_kwargs["level"] == 20  # logging.INFO

    def test_configure_logging_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test that log level can be set via environment."""
        monkeypatch.setenv("ONEX_LOG_LEVEL", "DEBUG")
        with patch("logging.basicConfig") as mock_config:
            configure_logging()

        mock_config.assert_called_once()
        call_kwargs = mock_config.call_args[1]
        assert call_kwargs["level"] == 10  # logging.DEBUG


class TestMain:
    """Tests for main entry point."""

    def test_main_calls_bootstrap(self) -> None:
        """Test that main runs bootstrap and exits with code."""

        def mock_asyncio_run(coro: Coroutine[object, object, int]) -> int:
            """Mock asyncio.run that properly closes the unawaited coroutine."""
            coro.close()  # Close the coroutine to prevent RuntimeWarning
            return 0

        with patch("omnibase_infra.runtime.service_kernel.configure_logging"):
            with patch(
                "omnibase_infra.runtime.service_kernel.asyncio.run",
                side_effect=mock_asyncio_run,
            ):
                with pytest.raises(SystemExit) as exc_info:
                    main()

                assert exc_info.value.code == 0

    def test_main_exits_with_error_code(self) -> None:
        """Test that main exits with error code from bootstrap."""

        def mock_asyncio_run(coro: Coroutine[object, object, int]) -> int:
            """Mock asyncio.run that properly closes the unawaited coroutine."""
            coro.close()  # Close the coroutine to prevent RuntimeWarning
            return 1

        with patch("omnibase_infra.runtime.service_kernel.configure_logging"):
            with patch(
                "omnibase_infra.runtime.service_kernel.asyncio.run",
                side_effect=mock_asyncio_run,
            ):
                with pytest.raises(SystemExit) as exc_info:
                    main()

                assert exc_info.value.code == 1


@pytest.mark.skipif(not _SERVICE_REGISTRY_AVAILABLE, reason=_SKIP_REASON)
class TestIntegration:
    """Integration tests for kernel with real components."""

    @pytest.fixture(autouse=True)
    def use_inmemory_event_bus(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Ensure inmemory event bus is used for all integration tests.

        These integration tests use real EventBusInmemory but mocked shutdown,
        so we force inmemory to avoid Kafka configuration errors — via a
        configured local-profile runtime config (OMN-17304; the old env-var
        mechanism holds no tier any more).
        """
        from tests.unit.runtime.conftest import force_inmemory_runtime_config

        force_inmemory_runtime_config(monkeypatch, tmp_path)
        monkeypatch.delenv("OMNIBASE_INFRA_DB_URL", raising=False)
        from tests.unit.runtime.conftest import _default_node_graph_config

        config = _default_node_graph_config().model_copy(update={"scan_deny_paths": ()})
        monkeypatch.setattr(
            "omnibase_infra.runtime.service_kernel._load_node_graph_config",
            lambda: config,
        )

    async def test_full_bootstrap_with_real_event_bus(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_inmemory_runtime_config: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Test bootstrap with real EventBusInmemory but mocked wait and health server.

        Uses pytest's tmp_path fixture for automatic temporary directory cleanup.
        This test uses real components except for the shutdown wait and health server.
        Health server is mocked to avoid port conflicts in parallel tests.
        """
        # Create a minimal runtime config with required name field (OMN-1602)
        runtime_dir = tmp_path / "runtime"
        runtime_dir.mkdir(parents=True)
        runtime_config_file = runtime_dir / "runtime_config.yaml"
        runtime_config_file.write_text(
            # OMN-17304: an omitted event_bus block means the model default
            # (kafka), which needs a broker — these tests want the in-memory
            # bus, so the config declares it first-class under local profile.
            'name: test-kernel\nevent_bus:\n  type: "inmemory"\n  profile: "local"\n'
        )

        # Create a minimal handler contract in tmp_path for discovery
        handlers_dir = tmp_path / "handlers" / "http"
        handlers_dir.mkdir(parents=True)
        contract_file = handlers_dir / "handler_contract.yaml"
        contract_file.write_text(
            yaml.dump(
                {
                    "name": "handler-http",
                    "handler_class": "omnibase_infra.handlers.handler_http.HandlerHttpRest",
                    "handler_type": "effect",
                    "tags": ["http", "test"],
                }
            )
        )
        monkeypatch.setenv("ONEX_CONTRACTS_DIR", str(tmp_path))

        with patch(
            "omnibase_infra.services.health_checker.ServiceHealth"
        ) as mock_health:
            mock_health_instance = MagicMock()
            mock_health_instance.start = AsyncMock()
            mock_health_instance.stop = AsyncMock()
            mock_health.return_value = mock_health_instance

            with patch(
                "omnibase_infra.runtime.service_kernel.asyncio.Event"
            ) as mock_event:
                event_instance = MagicMock()
                event_instance.wait = AsyncMock(return_value=None)
                event_instance.set = MagicMock()
                mock_event.return_value = event_instance

                exit_code = await bootstrap()

        assert exit_code == 0

    async def test_bootstrap_passes_container_to_service_health_integration(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_inmemory_runtime_config: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Integration test verifying container is passed to ServiceHealth.

        Uses mock_wire_infrastructure to bypass auto-wiring (OMN-8735: strict
        invariant now aborts startup on any DI resolution failure).
        This test uses real components (EventBusInmemory, RuntimeHostProcess)
        but mocks ServiceHealth to verify the container injection.
        """
        # Create a minimal runtime config with required name field (OMN-1602)
        runtime_dir = tmp_path / "runtime"
        runtime_dir.mkdir(parents=True)
        runtime_config_file = runtime_dir / "runtime_config.yaml"
        runtime_config_file.write_text(
            # OMN-17304: an omitted event_bus block means the model default
            # (kafka), which needs a broker — these tests want the in-memory
            # bus, so the config declares it first-class under local profile.
            'name: test-kernel\nevent_bus:\n  type: "inmemory"\n  profile: "local"\n'
        )

        # Create a minimal handler contract in tmp_path for discovery
        handlers_dir = tmp_path / "handlers" / "http"
        handlers_dir.mkdir(parents=True)
        contract_file = handlers_dir / "handler_contract.yaml"
        contract_file.write_text(
            yaml.dump(
                {
                    "name": "handler-http",
                    "handler_class": "omnibase_infra.handlers.handler_http.HandlerHttpRest",
                    "handler_type": "effect",
                    "tags": ["http", "test"],
                }
            )
        )
        monkeypatch.setenv("ONEX_CONTRACTS_DIR", str(tmp_path))

        with patch(
            "omnibase_infra.services.health_checker.ServiceHealth"
        ) as mock_health:
            mock_health_instance = MagicMock()
            mock_health_instance.start = AsyncMock()
            mock_health_instance.stop = AsyncMock()
            mock_health.return_value = mock_health_instance

            with patch(
                "omnibase_infra.runtime.service_kernel.asyncio.Event"
            ) as mock_event:
                event_instance = MagicMock()
                event_instance.wait = AsyncMock(return_value=None)
                event_instance.set = MagicMock()
                mock_event.return_value = event_instance

                exit_code = await bootstrap()

        assert exit_code == 0

        # Verify container was passed to ServiceHealth
        mock_health.assert_called_once()
        call_kwargs = mock_health.call_args.kwargs
        assert "container" in call_kwargs, (
            "Expected 'container' parameter to be passed to ServiceHealth"
        )
        # Container class is mocked by mock_wire_infrastructure (OMN-8735), so we
        # verify it's the mock instance rather than doing an isinstance check.
        container_arg = call_kwargs["container"]
        assert container_arg is not None, "Expected non-None container to be passed"


@pytest.mark.skipif(not _SERVICE_REGISTRY_AVAILABLE, reason=_SKIP_REASON)
class TestHttpPortValidation:
    """Tests for HTTP port validation in bootstrap."""

    @pytest.fixture(autouse=True)
    def use_inmemory_event_bus(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Ensure inmemory event bus is used for all port validation tests.

        These tests focus on HTTP port validation, not event bus
        configuration, so we force inmemory to avoid Kafka configuration
        errors — via a configured local-profile runtime config (OMN-17304;
        the old env-var mechanism holds no tier any more).
        """
        from tests.unit.runtime.conftest import force_inmemory_runtime_config

        force_inmemory_runtime_config(monkeypatch, tmp_path)
        monkeypatch.delenv("OMNIBASE_INFRA_DB_URL", raising=False)

    @pytest.fixture
    def mock_runtime_host(self) -> Generator[MagicMock, None, None]:
        """Create a mock RuntimeHostProcess.

        Uses side_effect with async no-op functions to ensure coroutines
        created by AsyncMock are properly awaited and cleaned up, avoiding
        'coroutine was never awaited' warnings when asyncio.wait_for wraps
        the stop() call.
        """

        async def noop_start() -> None:
            """Async no-op for start that completes immediately."""

        async def noop_stop() -> None:
            """Async no-op for stop that completes immediately."""

        with patch(
            "omnibase_infra.runtime.service_kernel.RuntimeHostProcess"
        ) as mock_cls:
            mock_instance = MagicMock()
            mock_instance.start = AsyncMock(side_effect=noop_start)
            mock_instance.stop = AsyncMock(side_effect=noop_stop)
            mock_instance.input_topic = "requests"
            mock_instance.output_topic = "responses"
            mock_cls.return_value = mock_instance
            yield mock_cls

    @pytest.fixture
    def mock_event_bus(self) -> Generator[MagicMock, None, None]:
        """Create a mock event bus via select_event_bus.

        Since OMN-7076 moved bus creation into auto_configure.select_event_bus(),
        we patch that function to return a mock in-memory bus instance.
        """
        mock_instance = MagicMock()
        # Event bus async methods must be AsyncMocks
        mock_instance.start = AsyncMock()
        mock_instance.close = AsyncMock()
        # subscribe returns an async unsubscribe callback
        mock_unsubscribe = AsyncMock()
        mock_instance.subscribe = AsyncMock(return_value=mock_unsubscribe)
        with patch(
            "omnibase_infra.backends.auto_configure.select_event_bus",
            return_value=mock_instance,
        ) as mock_select:
            yield mock_select

    @pytest.fixture
    def mock_health_server(self) -> Generator[MagicMock, None, None]:
        """Create a mock ServiceHealth.

        Uses side_effect with async no-op functions to ensure coroutines
        are properly awaited and cleaned up.
        """

        async def noop_start() -> None:
            """Async no-op for start that completes immediately."""

        async def noop_stop() -> None:
            """Async no-op for stop that completes immediately."""

        with patch("omnibase_infra.services.health_checker.ServiceHealth") as mock_cls:
            mock_instance = MagicMock()
            mock_instance.start = AsyncMock(side_effect=noop_start)
            mock_instance.stop = AsyncMock(side_effect=noop_stop)
            mock_instance.is_running = True
            mock_cls.return_value = mock_instance
            yield mock_cls

    def test_port_constants_are_valid(self) -> None:
        """Test that the declared port bounds are the TCP port range."""
        port_bounds = load_network_binding_settings()
        assert port_bounds.tcp_port_min == 1
        assert port_bounds.tcp_port_max == 65535

    async def test_bootstrap_rejects_port_zero(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_inmemory_runtime_config: MagicMock,
        mock_runtime_host: MagicMock,
        mock_event_bus: MagicMock,
        mock_health_server: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Test that port 0 is rejected and falls back to default."""
        from omnibase_infra.services.health_checker import DEFAULT_HTTP_PORT

        monkeypatch.setenv("ONEX_HTTP_PORT", "0")

        with patch("omnibase_infra.runtime.service_kernel.asyncio.Event") as mock_event:
            event_instance = MagicMock()
            event_instance.wait = AsyncMock(return_value=None)
            mock_event.return_value = event_instance

            with patch("omnibase_infra.runtime.service_kernel.logger") as mock_logger:
                exit_code = await bootstrap()

        assert exit_code == 0
        # Verify ServiceHealth was created with default port
        mock_health_server.assert_called_once()
        call_kwargs = mock_health_server.call_args[1]
        assert call_kwargs["port"] == DEFAULT_HTTP_PORT

        # Verify warning was logged about port out of range
        warning_calls = [
            call
            for call in mock_logger.warning.call_args_list
            if "outside valid range" in str(call).lower()
        ]
        assert len(warning_calls) == 1

    async def test_bootstrap_rejects_port_above_max(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_inmemory_runtime_config: MagicMock,
        mock_runtime_host: MagicMock,
        mock_event_bus: MagicMock,
        mock_health_server: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Test that port 65536 is rejected and falls back to default."""
        from omnibase_infra.services.health_checker import DEFAULT_HTTP_PORT

        monkeypatch.setenv("ONEX_HTTP_PORT", "65536")

        with patch("omnibase_infra.runtime.service_kernel.asyncio.Event") as mock_event:
            event_instance = MagicMock()
            event_instance.wait = AsyncMock(return_value=None)
            mock_event.return_value = event_instance

            with patch("omnibase_infra.runtime.service_kernel.logger") as mock_logger:
                exit_code = await bootstrap()

        assert exit_code == 0
        # Verify ServiceHealth was created with default port
        mock_health_server.assert_called_once()
        call_kwargs = mock_health_server.call_args[1]
        assert call_kwargs["port"] == DEFAULT_HTTP_PORT

        # Verify warning was logged about port out of range
        warning_calls = [
            call
            for call in mock_logger.warning.call_args_list
            if "outside valid range" in str(call).lower()
        ]
        assert len(warning_calls) == 1

    async def test_bootstrap_accepts_min_port(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_inmemory_runtime_config: MagicMock,
        mock_runtime_host: MagicMock,
        mock_event_bus: MagicMock,
        mock_health_server: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Test that port 1 (MIN_PORT) is accepted."""
        monkeypatch.setenv("ONEX_HTTP_PORT", "1")

        with patch("omnibase_infra.runtime.service_kernel.asyncio.Event") as mock_event:
            event_instance = MagicMock()
            event_instance.wait = AsyncMock(return_value=None)
            mock_event.return_value = event_instance

            exit_code = await bootstrap()

        assert exit_code == 0
        # Verify ServiceHealth was created with port 1
        mock_health_server.assert_called_once()
        call_kwargs = mock_health_server.call_args[1]
        assert call_kwargs["port"] == 1

    async def test_bootstrap_accepts_max_port(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_inmemory_runtime_config: MagicMock,
        mock_runtime_host: MagicMock,
        mock_event_bus: MagicMock,
        mock_health_server: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Test that port 65535 (MAX_PORT) is accepted."""
        monkeypatch.setenv("ONEX_HTTP_PORT", "65535")

        with patch("omnibase_infra.runtime.service_kernel.asyncio.Event") as mock_event:
            event_instance = MagicMock()
            event_instance.wait = AsyncMock(return_value=None)
            mock_event.return_value = event_instance

            exit_code = await bootstrap()

        assert exit_code == 0
        # Verify ServiceHealth was created with port 65535
        mock_health_server.assert_called_once()
        call_kwargs = mock_health_server.call_args[1]
        assert call_kwargs["port"] == 65535

    async def test_bootstrap_rejects_negative_port(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_inmemory_runtime_config: MagicMock,
        mock_runtime_host: MagicMock,
        mock_event_bus: MagicMock,
        mock_health_server: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Test that negative port is rejected and falls back to default."""
        from omnibase_infra.services.health_checker import DEFAULT_HTTP_PORT

        monkeypatch.setenv("ONEX_HTTP_PORT", "-1")

        with patch("omnibase_infra.runtime.service_kernel.asyncio.Event") as mock_event:
            event_instance = MagicMock()
            event_instance.wait = AsyncMock(return_value=None)
            mock_event.return_value = event_instance

            with patch("omnibase_infra.runtime.service_kernel.logger") as mock_logger:
                exit_code = await bootstrap()

        assert exit_code == 0
        # Verify ServiceHealth was created with default port
        mock_health_server.assert_called_once()
        call_kwargs = mock_health_server.call_args[1]
        assert call_kwargs["port"] == DEFAULT_HTTP_PORT

        # Verify warning was logged about port out of range
        warning_calls = [
            call
            for call in mock_logger.warning.call_args_list
            if "outside valid range" in str(call).lower()
        ]
        assert len(warning_calls) == 1

    async def test_bootstrap_rejects_very_large_port(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_inmemory_runtime_config: MagicMock,
        mock_runtime_host: MagicMock,
        mock_event_bus: MagicMock,
        mock_health_server: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Test that very large port number is rejected."""
        from omnibase_infra.services.health_checker import DEFAULT_HTTP_PORT

        monkeypatch.setenv("ONEX_HTTP_PORT", "100000")

        with patch("omnibase_infra.runtime.service_kernel.asyncio.Event") as mock_event:
            event_instance = MagicMock()
            event_instance.wait = AsyncMock(return_value=None)
            mock_event.return_value = event_instance

            exit_code = await bootstrap()

        assert exit_code == 0
        # Verify ServiceHealth was created with default port
        mock_health_server.assert_called_once()
        call_kwargs = mock_health_server.call_args[1]
        assert call_kwargs["port"] == DEFAULT_HTTP_PORT

    async def test_bootstrap_rejects_non_numeric_port(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_inmemory_runtime_config: MagicMock,
        mock_runtime_host: MagicMock,
        mock_event_bus: MagicMock,
        mock_health_server: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Test that non-numeric port string is rejected and falls back to default."""
        from omnibase_infra.services.health_checker import DEFAULT_HTTP_PORT

        monkeypatch.setenv("ONEX_HTTP_PORT", "not_a_number")
        # The inmemory transport comes from mock_inmemory_runtime_config's
        # configured local-profile runtime config (OMN-17304).

        with patch("omnibase_infra.runtime.service_kernel.asyncio.Event") as mock_event:
            event_instance = MagicMock()
            event_instance.wait = AsyncMock(return_value=None)
            mock_event.return_value = event_instance

            with patch("omnibase_infra.runtime.service_kernel.logger") as mock_logger:
                exit_code = await bootstrap()

        assert exit_code == 0
        # Verify ServiceHealth was created with default port
        mock_health_server.assert_called_once()
        call_kwargs = mock_health_server.call_args[1]
        assert call_kwargs["port"] == DEFAULT_HTTP_PORT

        # Verify warning was logged about invalid port value
        warning_calls = [
            call
            for call in mock_logger.warning.call_args_list
            if "invalid" in str(call).lower() and "onex_http_port" in str(call).lower()
        ]
        assert len(warning_calls) == 1

    @pytest.mark.parametrize(
        ("invalid_port_value", "description"),
        [
            ("abc", "alphabetic string"),
            ("", "empty string"),
            ("   ", "whitespace only"),
            ("12abc", "mixed numeric and alphabetic"),
            ("8080.5", "decimal number string"),
            ("port", "word string"),
        ],
    )
    async def test_bootstrap_rejects_non_numeric_port_edge_cases(
        self,
        mock_wire_infrastructure: MagicMock,
        mock_inmemory_runtime_config: MagicMock,
        mock_runtime_host: MagicMock,
        mock_event_bus: MagicMock,
        mock_health_server: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
        invalid_port_value: str,
        description: str,
    ) -> None:
        """Test that various non-numeric port strings are rejected and fall back to default.

        Tests edge cases including:
        - Alphabetic strings ("abc")
        - Empty strings ("")
        - Whitespace strings ("   ")
        - Mixed numeric/alphabetic ("12abc")
        - Decimal strings ("8080.5")
        """
        from omnibase_infra.services.health_checker import DEFAULT_HTTP_PORT

        monkeypatch.setenv("ONEX_HTTP_PORT", invalid_port_value)
        # The inmemory transport comes from mock_inmemory_runtime_config's
        # configured local-profile runtime config (OMN-17304).

        with patch("omnibase_infra.runtime.service_kernel.asyncio.Event") as mock_event:
            event_instance = MagicMock()
            event_instance.wait = AsyncMock(return_value=None)
            mock_event.return_value = event_instance

            with patch("omnibase_infra.runtime.service_kernel.logger") as mock_logger:
                exit_code = await bootstrap()

        assert exit_code == 0, f"Expected success for {description}"
        # Verify ServiceHealth was created with default port
        mock_health_server.assert_called_once()
        call_kwargs = mock_health_server.call_args[1]
        assert call_kwargs["port"] == DEFAULT_HTTP_PORT, (
            f"Expected default port for {description}"
        )

        # Verify warning was logged about invalid port value
        warning_calls = [
            call
            for call in mock_logger.warning.call_args_list
            if "invalid" in str(call).lower() and "onex_http_port" in str(call).lower()
        ]
        assert len(warning_calls) == 1, (
            f"Expected exactly one warning logged for {description}"
        )


@pytest.mark.unit
class TestEventBusTypeHonored:
    """Tests that kernel.py reads and honors config.event_bus.type (OMN-4848)."""

    def test_no_reserved_comment_in_service_kernel(self) -> None:
        """The RESERVED/partially-ignored comment for event_bus should be gone."""
        kernel_path = (
            Path(__file__).resolve().parents[3]
            / "src"
            / "omnibase_infra"
            / "runtime"
            / "service_kernel.py"
        )
        content = kernel_path.read_text(encoding="utf-8")
        # The old comment said event_bus was PARTIAL/only environment used
        assert "PARTIAL - only environment field used" not in content
        # The defense-in-depth assertion should be present as executable code,
        # profile-aware since OMN-17304 (lane rejects, local accepts).
        assert (
            "if not config.event_bus.type.is_production_safe"
            " and not _profile_is_local:" in content
        )

    def test_model_runtime_config_event_bus_active(self) -> None:
        """model_runtime_config.py should mark event_bus as ACTIVE, not PARTIAL."""
        config_path = (
            Path(__file__).resolve().parents[3]
            / "src"
            / "omnibase_infra"
            / "runtime"
            / "models"
            / "model_runtime_config.py"
        )
        content = config_path.read_text(encoding="utf-8")
        # Find the specific docstring line for event_bus
        event_bus_line = next(
            line
            for line in content.splitlines()
            if "event_bus: Event bus configuration" in line
        )
        assert "[ACTIVE" in event_bus_line
        assert "PARTIAL" not in event_bus_line
