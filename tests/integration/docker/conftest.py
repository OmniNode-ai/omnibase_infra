# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Pytest fixtures for Docker integration tests.

Shared fixtures for Docker integration tests including:
- Docker client initialization with availability detection
- Image build and cleanup helpers
- Container lifecycle management
- Port allocation utilities

All fixtures handle proper cleanup to prevent orphan containers/images.

Fixture Scoping Strategy
------------------------
Fixtures are organized by scope to optimize test execution:

Session-scoped (run once per test session):
    - docker_available: Docker daemon availability check
    - buildkit_available: BuildKit support detection
    - project_root, docker_dir: Path fixtures (immutable)
    - dockerfile_path, compose_file_path: File path fixtures

Module-scoped (shared within test module):
    - test_image_name: Unique image name per module
    - built_test_image: Expensive image build, reused across module tests

Function-scoped (per-test isolation):
    - available_port: Dynamic port allocation (prevents conflicts)
    - container_runner: Container lifecycle context manager
    - wait_for_healthy_fixture: Health check polling
    - wait_for_log_message_fixture: Log message detection

Module-Level Utilities
----------------------
Helper functions available for direct import:
    - run_container(): Context manager for container lifecycle
    - wait_for_healthy(): Poll container health status
    - wait_for_log_message(): Wait for log output
    - _run_subprocess_with_group_kill(): group-kill-safe subprocess runner,
      shared with test_docker_integration.py via ``from .conftest import ...``
      (OMN-15567 -- see docstring on the function itself for why this matters
      for the ``built_test_image`` fixture specifically).
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import signal
import socket
import subprocess
import time
from collections.abc import Callable, Generator, Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path

import pytest

# Default Postgres probe target (host port exposed by local Docker infra)
_POSTGRES_PROBE_HOST = "localhost"
_POSTGRES_PROBE_PORT = 5436
_POSTGRES_PROBE_TIMEOUT = 2  # seconds

# Project root and Docker directory paths.
# Navigate from this file's location to project root:
# Path traversal: tests/integration/docker/conftest.py
#   .parent -> tests/integration/docker/
#   .parent -> tests/integration/
#   .parent -> tests/
#   .parent -> project_root (omnibase_infra2/)
# This is fragile if the file moves - consider using a marker file like pyproject.toml
# to find project root dynamically if this becomes a maintenance burden.
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
DOCKER_DIR = PROJECT_ROOT / "docker"
DOCKERFILE_PATH = DOCKER_DIR / "Dockerfile.runtime"
COMPOSE_FILE_PATH = DOCKER_DIR / "docker-compose.infra.yml"


def _is_postgres_available(
    host: str = _POSTGRES_PROBE_HOST,
    port: int = _POSTGRES_PROBE_PORT,
    timeout: float = _POSTGRES_PROBE_TIMEOUT,
) -> bool:
    """Probe whether Postgres is reachable at the given host/port.

    This is a TCP-level probe only — it does not authenticate or run any SQL.
    Used to skip tests that require an active Postgres instance (e.g. on CI
    runners that don't have Docker infra running).

    Args:
        host: Hostname to probe.
        port: Port to probe.
        timeout: Connection timeout in seconds.

    Returns:
        bool: True if a TCP connection could be established, False otherwise.
    """
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except (OSError, ConnectionRefusedError, TimeoutError):
        return False


def _is_docker_available() -> bool:
    """Check if Docker daemon is available and running.

    Returns:
        bool: True if Docker is available, False otherwise.
    """
    try:
        result = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            shell=False,
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return False


def _is_buildkit_available() -> bool:
    """Check if Docker BuildKit is available.

    Returns:
        bool: True if BuildKit is available, False otherwise.
    """
    try:
        result = subprocess.run(
            ["docker", "buildx", "version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            shell=False,
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return False


def _find_available_port(start: int = 18000, end: int = 19000) -> int:
    """Find an available port in the specified range.

    Args:
        start: Start of port range (inclusive).
        end: End of port range (exclusive).

    Returns:
        int: An available port number.

    Raises:
        RuntimeError: If no available port found in range.
    """
    for port in range(start, end):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    msg = f"No available port found in range {start}-{end}"
    raise RuntimeError(msg)


@pytest.fixture(scope="session")
def docker_available() -> bool:
    """Session-scoped fixture indicating Docker availability.

    Returns:
        bool: True if Docker daemon is available.
    """
    return _is_docker_available()


@pytest.fixture(scope="session")
def buildkit_available(docker_available: bool) -> bool:
    """Session-scoped fixture indicating BuildKit availability.

    Args:
        docker_available: Whether Docker is available.

    Returns:
        bool: True if BuildKit is available.
    """
    if not docker_available:
        return False
    return _is_buildkit_available()


@pytest.fixture(scope="session")
def skip_if_no_docker(docker_available: bool) -> None:
    """Skip test if Docker is not available.

    Args:
        docker_available: Whether Docker is available.
    """
    if not docker_available:
        pytest.skip("Docker daemon not available")


@pytest.fixture(scope="session")
def postgres_available() -> bool:
    """Session-scoped fixture indicating Postgres availability via TCP probe.

    Probes localhost:5436 (the external port exposed by omnibase-infra-postgres
    in local Docker).  This port is not available on standard ubuntu-latest CI
    runners — only on self-hosted runners that run the local Docker infra stack.

    Returns:
        bool: True if a TCP connection to Postgres could be established.
    """
    return _is_postgres_available()


@pytest.fixture(scope="session")
def skip_if_no_postgres(postgres_available: bool) -> None:
    """Skip test if Postgres is not reachable.

    Intended for tests that start a runtime container which connects to Postgres
    during startup.  Without a live Postgres instance the container will fail to
    initialise regardless of the configured event-bus transport, causing spurious CI failures
    on ubuntu-latest runners.

    Args:
        postgres_available: Whether Postgres is reachable.
    """
    if not postgres_available:
        pytest.skip(
            "Postgres not available in this CI environment (localhost:5436 unreachable)"
        )


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Return project root directory path.

    Returns:
        Path: Absolute path to project root.
    """
    return PROJECT_ROOT


def inmemory_mount_args(image_stamp: list[str], host_dir: Path) -> list[str]:
    """Write the inmemory config and its stamp; return the ``docker run`` args.

    Args:
        image_stamp: Lines of the image's build-time ``contracts_runtime.sha256``.
        host_dir: Directory the two mounted files are written into.
    """
    import yaml

    baked = PROJECT_ROOT / "contracts" / "runtime" / "runtime_config.yaml"
    data = yaml.safe_load(baked.read_text(encoding="utf-8"))
    data["event_bus"]["type"] = "inmemory"
    data["event_bus"]["profile"] = "local"
    host_cfg = host_dir / "runtime_config.yaml"
    host_cfg.write_text(yaml.safe_dump(data), encoding="utf-8")

    edited = f"{hashlib.sha256(host_cfg.read_bytes()).hexdigest()}  ./{baked.name}"
    stamp = [
        edited if line.partition("  ")[2] == f"./{baked.name}" else line
        for line in image_stamp
    ]
    # The image stamps the tree twice, so a file may have two lines.
    assert edited in stamp, f"image stamp does not list {baked.name}"
    host_stamp = host_dir / "contracts_runtime.sha256"
    host_stamp.write_text("\n".join(stamp) + "\n", encoding="utf-8")

    # The container runs as a non-root user; make the mounts world-readable.
    host_cfg.chmod(0o644)
    host_stamp.chmod(0o644)
    host_dir.chmod(0o755)
    return [
        "-v",
        f"{host_cfg}:/app/contracts/runtime/runtime_config.yaml:ro",
        "-v",
        f"{host_stamp}:/tmp/inmemory-contracts.sha256:ro",
        "-e",
        "ONEX_CONTRACTS_STAMP_PATH=/tmp/inmemory-contracts.sha256",
    ]


@pytest.fixture(scope="module")
def inmemory_runtime_config_mount(
    built_test_image: str,
    tmp_path_factory: pytest.TempPathFactory,
) -> list[str]:
    """``docker run`` args mounting an inmemory runtime config over the baked one.

    OMN-17304: ``ONEX_EVENT_BUS_TYPE`` holds no tier in transport resolution
    any more, so "boot this container without Kafka" is expressed the ruled
    way — per-runtime configuration. This fixture copies the image's own
    ``contracts/runtime/runtime_config.yaml``, flips ``event_bus.type`` to
    ``inmemory`` under ``event_bus.profile: local`` (the first-class
    configured form), and returns the ``-v`` arguments that bind-mount it
    read-only over ``/app/contracts/runtime/runtime_config.yaml``. Everything
    else in the baked config (name, topics, ingress) is preserved.

    OMN-25856: the entrypoint refuses a runtime contract the image did not
    stamp. The fixture therefore also mounts the image's own stamp with the
    one line for ``runtime_config.yaml`` rewritten for the edited copy, so the
    guard still judges every other file.
    """
    image_stamp = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--entrypoint",
            "cat",
            built_test_image,
            "/app/config/contracts_runtime.sha256",
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    ).stdout.splitlines()
    return inmemory_mount_args(
        image_stamp, tmp_path_factory.mktemp("inmemory-runtime-config")
    )


@pytest.fixture(scope="session")
def docker_dir() -> Path:
    """Return Docker configuration directory path.

    Returns:
        Path: Absolute path to Docker directory.
    """
    return DOCKER_DIR


@pytest.fixture(scope="session")
def dockerfile_path() -> Path:
    """Return Dockerfile path.

    Returns:
        Path: Absolute path to Dockerfile.runtime.
    """
    return DOCKERFILE_PATH


@pytest.fixture(scope="session")
def compose_file_path() -> Path:
    """Return docker-compose file path.

    Returns:
        Path: Absolute path to docker-compose.infra.yml.
    """
    return COMPOSE_FILE_PATH


@pytest.fixture
def available_port() -> int:
    """Find an available port for test containers.

    Returns:
        int: Available port number.
    """
    return _find_available_port()


@pytest.fixture(scope="module")
def test_image_name() -> str:
    """Generate unique test image name.

    Returns:
        str: Unique image name for testing.
    """
    return f"omnibase-infra-test:{os.getpid()}"


def _run_subprocess_with_group_kill(
    cmd: list[str],
    *,
    timeout: int,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess, killing its whole process group on timeout.

    ``subprocess.run(..., timeout=...)`` only terminates the immediate child on
    a ``TimeoutExpired`` -- a killed ``docker build`` invocation (and any
    grandchild ``buildkit``/``runc`` processes it spawned) is left orphaned on
    the runner, still consuming CPU/network after pytest has moved on. Running
    the child in its own session (``start_new_session=True``) lets us kill the
    whole process group via ``os.killpg`` instead of just the direct child.

    OMN-15567: defined here (not in test_docker_integration.py) so the
    ``built_test_image`` fixture below and the explicit build tests in
    test_docker_integration.py share one group-kill implementation instead of
    the fixture using a bare ``subprocess.run`` that can orphan build
    processes. test_docker_integration.py imports this via
    ``from .conftest import _run_subprocess_with_group_kill``.
    """
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
        # Drain pipes so the killed child doesn't leave zombie fds behind.
        stdout, stderr = proc.communicate()
        raise
    return subprocess.CompletedProcess(
        cmd, proc.returncode, stdout=stdout, stderr=stderr
    )


@pytest.fixture(scope="module")
def built_test_image(
    docker_available: bool,
    project_root: Path,
    test_image_name: str,
) -> Generator[str, None, None]:
    """Build test Docker image with cleanup.

    This fixture builds the Docker image once per test module and
    cleans up after all tests in the module complete.

    OMN-15567: this is a module-scoped fixture, so its build only actually
    runs for the first test in the module that requests it -- that test item
    is charged the full build wall-clock under pytest-timeout (func_only
    defaults to False, so the timer wraps setup+call+teardown). Every class
    below that consumes this fixture carries a class-level
    ``pytestmark = [pytest.mark.timeout(...)]`` sized for a cold build, so
    the budget applies regardless of which test happens to be the first
    consumer -- see the module docstring in test_docker_integration.py for
    the full "why this can't regress via reordering" argument.

    Args:
        docker_available: Whether Docker is available.
        project_root: Project root directory.
        test_image_name: Name for the test image.

    Yields:
        str: Name of the built image.
    """
    if not docker_available:
        pytest.skip("Docker daemon not available")

    # Build image without GitHub token (tests public dependencies only)
    build_cmd = [
        "docker",
        "build",
        "-f",
        str(DOCKERFILE_PATH),
        "-t",
        test_image_name,
        "--build-arg",
        "RUNTIME_VERSION=test",
        str(project_root),
    ]

    env = os.environ.copy()
    env["DOCKER_BUILDKIT"] = "1"

    result = _run_subprocess_with_group_kill(
        build_cmd,
        timeout=int(os.getenv("OMNI_DOCKER_BUILD_TIMEOUT_SECONDS", "1200")),
        env=env,
    )

    if result.returncode != 0:
        pytest.fail(f"Docker build failed: {result.stderr}")

    yield test_image_name

    # Cleanup: remove test image
    subprocess.run(
        ["docker", "rmi", "-f", test_image_name],
        capture_output=True,
        timeout=60,
        check=False,
        shell=False,
    )


@contextmanager
def run_container(
    image: str,
    name: str,
    *,
    ports: dict[str, int] | None = None,
    environment: dict[str, str] | None = None,
    command: list[str] | None = None,
    detach: bool = True,
    remove_on_exit: bool = True,
) -> Iterator[str]:
    """Context manager for running a container with automatic cleanup.

    Args:
        image: Docker image name/tag.
        name: Container name.
        ports: Port mappings (container_port: host_port).
        environment: Environment variables.
        command: Override container command.
        detach: Run in detached mode.
        remove_on_exit: Remove container on exit.

    Yields:
        str: Container ID.
    """
    container_id = None
    run_cmd = ["docker", "run"]

    if detach:
        run_cmd.append("-d")

    run_cmd.extend(["--name", name])

    if ports:
        for container_port, host_port in ports.items():
            run_cmd.extend(["-p", f"{host_port}:{container_port}"])

    if environment:
        for key, value in environment.items():
            run_cmd.extend(["-e", f"{key}={value}"])

    run_cmd.append(image)

    if command:
        run_cmd.extend(command)

    try:
        result = subprocess.run(
            run_cmd,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
            shell=False,
        )

        if result.returncode != 0:
            msg = f"Failed to start container: {result.stderr}"
            raise RuntimeError(msg)

        container_id = result.stdout.strip()
        yield container_id

    finally:
        if container_id or name:
            # Stop container
            subprocess.run(
                ["docker", "stop", name],
                capture_output=True,
                timeout=30,
                check=False,
                shell=False,
            )
            if remove_on_exit:
                # Remove container
                subprocess.run(
                    ["docker", "rm", "-f", name],
                    capture_output=True,
                    timeout=30,
                    check=False,
                    shell=False,
                )


@pytest.fixture
def container_runner() -> Callable[..., AbstractContextManager[str]]:
    """Provide the run_container context manager.

    Returns:
        The run_container context manager function.
    """
    return run_container


def wait_for_healthy(
    container_name: str,
    timeout: int = 60,
    interval: int = 2,
) -> bool:
    """Wait for container to become healthy.

    Args:
        container_name: Name of the container.
        timeout: Maximum wait time in seconds.
        interval: Check interval in seconds.

    Returns:
        bool: True if container became healthy, False if timeout.
    """
    start_time = time.monotonic()

    while time.monotonic() - start_time < timeout:
        result = subprocess.run(
            [
                "docker",
                "inspect",
                "--format",
                "{{.State.Health.Status}}",
                container_name,
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            shell=False,
        )

        if result.returncode == 0:
            status = result.stdout.strip()
            if status == "healthy":
                return True
            if status == "unhealthy":
                return False

        time.sleep(interval)

    return False


def wait_for_log_message(
    container_name: str,
    message: str,
    timeout: int = 30,
) -> bool:
    """Wait for a specific message in container logs.

    Args:
        container_name: Name of the container.
        message: Message to search for in logs.
        timeout: Maximum wait time in seconds.

    Returns:
        bool: True if message found, False if timeout.
    """
    start_time = time.monotonic()

    while time.monotonic() - start_time < timeout:
        result = subprocess.run(
            ["docker", "logs", container_name],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            shell=False,
        )

        if message in result.stdout or message in result.stderr:
            return True

        time.sleep(1)

    return False


@pytest.fixture
def wait_for_healthy_fixture() -> Callable[[str, int, int], bool]:
    """Provide the wait_for_healthy function.

    Returns:
        The wait_for_healthy function.
    """
    return wait_for_healthy


@pytest.fixture
def wait_for_log_message_fixture() -> Callable[[str, str, int], bool]:
    """Provide the wait_for_log_message function.

    Returns:
        The wait_for_log_message function.
    """
    return wait_for_log_message
