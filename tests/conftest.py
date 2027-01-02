# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Pytest configuration and shared fixtures for omnibase_infra tests.  # ai-slop-ok: pre-existing

==============================================================================
IMPORTANT: Event Loop Scope Configuration (pytest-asyncio 0.25+)
==============================================================================

This module provides session-scoped and function-scoped async fixtures. With
pytest-asyncio 0.25+, the default event loop scope changed from "session" to
"function", which can cause "attached to a different loop" errors when sharing
async resources across tests.

Global Configuration (pyproject.toml)
-------------------------------------
This project uses ``asyncio_mode = "auto"`` in ``[tool.pytest.ini_options]``.
This auto-detects async tests but does NOT set a global loop scope.

When to Configure loop_scope
----------------------------
**Test modules that use session-scoped async fixtures** must explicitly set
the loop_scope via pytestmark:

.. code-block:: python

    # For session-scoped fixtures (shared across entire test session)
    pytestmark = [pytest.mark.asyncio(loop_scope="session")]

    # For module-scoped fixtures (shared within a single test module)
    pytestmark = [pytest.mark.asyncio(loop_scope="module")]

    # For function-scoped fixtures only (default - no config needed)
    # Each test gets its own event loop

Why This Matters
----------------
- **Session/Module-scoped async fixtures**: Require matching loop_scope to
  share async resources (database connections, Kafka producers, etc.)
- **Function-scoped async fixtures**: Work with default settings (each test
  gets isolated event loop)
- **RuntimeError symptoms**: "attached to a different loop" or "Event loop is
  closed" typically indicate loop_scope mismatch

Fixture Scope Reference
-----------------------
This module provides the following async fixtures:

Session-scoped (require loop_scope="session" in test modules):
    - (none currently - add here if session-scoped fixtures are added)

Function-scoped (work with default settings):
    - event_bus: In-memory event bus for testing
    - container_with_registries: Real ONEX container with wired services

Reference Documentation
-----------------------
- https://pytest-asyncio.readthedocs.io/en/latest/concepts.html#event-loop-scope
- https://pytest-asyncio.readthedocs.io/en/latest/how-to-guides/change_default_loop_scope.html

Related Tickets:
    - OMN-1361: pytest-asyncio 0.25+ upgrade and loop_scope configuration
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import subprocess
from collections.abc import AsyncGenerator, Mapping
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from dotenv import load_dotenv

from tests.helpers.retired_work_record import PATH_VARIABLE


def _strip_inherited_git_environment() -> None:
    """Remove caller-owned Git process state before tests are collected.

    Git hooks export repository and command-scoped ``GIT_*`` variables. Those
    variables override both ``cwd`` and ``git -C`` in subprocesses, so a test
    constructing a disposable repository can otherwise mutate the repository
    whose hook launched pytest. Run this during pytest configuration so module-
    level environment snapshots are also hermetic.
    """
    for key in tuple(os.environ):
        if key.startswith("GIT_"):
            os.environ.pop(key)


_NEEDS_INTERNAL_CLONE = frozenset({"test_ledger_write_guard_omn19513.py"})


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Deselect tests that drive the real ``onex-ledger`` when no omnibase_internal clone exists.

    Hosted CI has neither ``OMNI_HOME`` nor the clone (OMN-19626). The skip-count
    baseline only shrinks, so these are deselected rather than skipped.
    """
    omni_home = os.environ.get("OMNI_HOME")
    internal = os.environ.get("OMNIBASE_INTERNAL_HOME") or (
        str(Path(omni_home).parent / "omnibase_internal") if omni_home else ""
    )
    if internal and (Path(internal) / "pyproject.toml").is_file():
        return
    kept = [i for i in items if i.path.name not in _NEEDS_INTERNAL_CLONE]
    if len(kept) != len(items):
        config.hook.pytest_deselected(
            items=[i for i in items if i.path.name in _NEEDS_INTERNAL_CLONE]
        )
        items[:] = kept


def pytest_configure(config: pytest.Config) -> None:
    """Make every test root independent of an invoking Git hook, and refuse
    to collect a single test against an impure canonical venv.

    The venv-purity check (OMN-15620) runs here -- before collection, before
    any test module import, before any test executes -- so a hand-installed
    sibling distribution (e.g. ``uv pip install omnimarket`` straight into
    the canonical clone) surfaces as ONE named refusal instead of dozens of
    unrelated ``DUPLICATE_REGISTRATION`` test failures with no pointer back
    to the actual cause.

    A small number of CI jobs (``kafka-boundary-compat``) DELIBERATELY
    co-install a sibling ONEX repo into this exact venv to run genuine
    cross-boundary tests (``tests/integration/event_bus/
    test_kafka_boundary_compat.py``) -- that is not the undeclared-pollution
    failure mode this gate exists to catch. Those jobs opt out by setting
    ``ONEX_ALLOW_VENV_IMPURITY=1`` on the step that runs pytest, named and
    logged loudly every time (never a silent bypass), mirroring
    ``omnimarket_drift_guard.DRIFT_OVERRIDE_ENV``'s established pattern.
    """
    del config
    _strip_inherited_git_environment()
    _install_children_inherit_ld_library_path()

    from omnibase_infra.runtime.venv_purity import (
        VENV_PURITY_OVERRIDE_ENV,
        VenvPurityError,
        assert_venv_purity,
        find_undeclared_onex_providers,
    )

    if os.environ.get(VENV_PURITY_OVERRIDE_ENV) == "1":
        undeclared = find_undeclared_onex_providers()
        if undeclared:
            names = ", ".join(f"{p.name}=={p.version}" for p in undeclared)
            logging.getLogger(__name__).warning(
                "OMN-15620 venv-purity gate OVERRIDDEN because %s=1 -- "
                "proceeding with undeclared ONEX-node providers present: %s. "
                "Results touching those providers' nodes are NOT gate evidence.",
                VENV_PURITY_OVERRIDE_ENV,
                names,
            )
        return

    try:
        assert_venv_purity()
    except VenvPurityError as exc:
        pytest.exit(f"OMN-15620 venv-purity gate: {exc}", returncode=1)


#: Names a lane's shell exports for the ledger bus write, mirror and emit journal (OMN-19513).
_LEDGER_BUS_ENV = (
    "ONEX_LEDGER_WRITE_VIA",
    "ONEX_LEDGER_BUS_APPEND_COMMAND",
    "ONEX_LEDGER_BUS_MIRROR",
    "ONEX_LEDGER_BUS_TIMEOUT_S",
    "ONEX_LEDGER_HOST_NAME",
    "ONEX_LEDGER_EMIT_APPENDER",
    "ONEX_LEDGER_EMIT_DRAINER_STATUS",
    "ONEX_HOOK_EMIT_JOURNAL_DIR",
)


@pytest.fixture(autouse=True)
def _host_workspace_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give each test no route to the host's workspace (OMN-25600).

    ``onex skill``, ``node`` and ``delegate`` read ``$OMNIBASE_PATH`` and may run
    that workspace's venv reconciler, and a host that runs this suite can export
    it. A test that wants a workspace root sets one of its own.
    """
    monkeypatch.delenv("OMNIBASE_PATH", raising=False)


@pytest.fixture(autouse=True)
def _ledger_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give each test no route to the real ledger (OMN-19513).

    The write path's own guard (``handler_ledger_write_guard``) refuses a test's write to the
    canonical ledger whatever this fixture does; this is the second layer: the shell's bus
    route and record path are removed, so a test that forgets has nowhere to write. A test
    that needs a bus uses the in-memory ``event_bus`` fixture. The suite-wide broker variables
    stay: integration tests need them, and the guard judges the topic itself.
    """
    for name in (*_LEDGER_BUS_ENV, PATH_VARIABLE):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ONEX_TEST_CONTEXT", "pytest")


@pytest.fixture(autouse=True)
def _delegate_runs_in_the_test_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """``onex delegate`` called in-process stays in it, where a test's stand-ins are (OMN-20288).

    A program's call runs in a process of its own, which no monkeypatch reaches. A test that
    starts the command as a real process gets that behaviour.
    """
    # Absent in a tree older than the module, such as the dod-verify control at an
    # already-merged fix, which runs this file over that tree's product code.
    if not find_spec("omnibase_infra.handlers.store_delegate_run_control"):
        return

    from omnibase_infra.handlers import store_delegate_run_control

    monkeypatch.setattr(
        store_delegate_run_control, "called_by_a_program", lambda _prompt_file: False
    )


@pytest.fixture(autouse=True)
def _contract_topic_scans_start_empty() -> None:
    """A test never reads a contract-topic scan another test stored (OMN-22607).

    ``ModelContractTopicScan`` keeps a scan for the whole process; tests patch what a
    scan reads, so each starts with none stored. A tree older than the model stores
    no scan, so there is nothing to clear there.
    """
    if not find_spec("omnibase_infra.models.event_bus.model_contract_topic_scan"):
        return

    from omnibase_infra.models.event_bus.model_contract_topic_scan import (
        ModelContractTopicScan,
    )

    ModelContractTopicScan.clear()


@pytest.fixture(autouse=True)
def _strip_test_local_git_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent one test's Git process state from leaking into the next test.

    Also blinds every git subprocess a test shells out to against the
    developer's REAL user-level git config (OMN-16584). Deleting leaked
    ``GIT_*`` overrides above is not sufficient on its own: with none set,
    git falls back to its default global-config resolution and reads the
    caller's actual ``~/.gitconfig``. A contractor's legitimate personal
    config (``[tag] gpgsign = true``) forces any bare ``git tag <name>``
    (no ``-a``/``-m``) in these tests to upgrade to an annotated tag -- GPG
    can only sign annotated tag objects -- which then has no message and
    opens ``$GIT_EDITOR``/``$VISUAL``/``$EDITOR``/``core.editor`` (default
    ``vi``) for ``TAG_EDITMSG``. Under a non-interactive test runner that
    either hangs waiting on stdin or fails fast with "fatal: no tag
    message?" depending on environment. ``GIT_CONFIG_GLOBAL=/dev/null`` +
    ``GIT_CONFIG_NOSYSTEM=1`` make git ignore the real global/system config
    files entirely (not merely override one key); ``GIT_EDITOR=true`` is a
    second line of defense against any OTHER config path that still tries
    to launch an interactive editor.
    """
    for key in tuple(os.environ):
        if key.startswith("GIT_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_EDITOR", "true")


_LD_LIBRARY_PATH_KEY = "LD_LIBRARY_PATH"

#: The ``LD_LIBRARY_PATH`` the session started with, captured once when this
#: conftest is imported, before collection (OMN-23967). A test that later clears
#: ``os.environ`` does not change what its children are given.
SESSION_LD_LIBRARY_PATH = os.environ.get(_LD_LIBRARY_PATH_KEY, "")

#: ``Popen.__init__`` as it was before the wrapper, held while it is installed.
_popen_state: dict[str, Any] = {}


def _with_session_ld_library_path(env: object, session_value: str) -> object:
    """Return ``env`` plus the session ``LD_LIBRARY_PATH``, or ``env`` itself.

    Only an explicit mapping that does not name the variable (as ``str`` or as
    ``bytes``) gains it; ``env=None``, an explicit value (even empty) and an
    empty session value leave the argument untouched. The caller's mapping is
    never mutated: a copy is returned.
    """
    if not isinstance(env, Mapping) or not session_value:
        return env
    if _LD_LIBRARY_PATH_KEY in env or _LD_LIBRARY_PATH_KEY.encode() in env:
        return env
    if any(isinstance(key, bytes) for key in env):
        return {**env, _LD_LIBRARY_PATH_KEY.encode(): os.fsencode(session_value)}
    return {**env, _LD_LIBRARY_PATH_KEY: session_value}


def _install_children_inherit_ld_library_path() -> None:
    """Give every child a test spawns the session's LD_LIBRARY_PATH (OMN-23967).

    Many tests build a child environment from scratch (``env={"PATH": ...}``)
    and so drop ``LD_LIBRARY_PATH``. On runners whose venv python is a
    shared-libpython CPython the library is found only through that variable,
    so such a child dies with exit 127. This wraps ``subprocess.Popen.__init__``
    (also the base of ``subprocess.run`` and of asyncio's subprocess transport
    on the default loop) for the whole pytest process, from ``pytest_configure``
    to ``pytest_unconfigure``. Because it is not a function-scoped fixture it
    covers children spawned at collection time and by session-, module- and
    class-scoped fixtures, as well as by test functions.

    Scope and known limits:

    * Every ``Popen`` in the process is wrapped, including one built by product
      code under test. A product path that scrubs its child's env therefore
      gains the session ``LD_LIBRARY_PATH`` here, and a test asserting a child's
      exact env sees the variable whenever the session holds it. Hosted CI holds
      it on every runner, so the suite already runs that way (OMN-23967).
    * Not covered: ``os.posix_spawn``, ``os.exec*e`` and ``os.spawn*e`` with an
      explicit env, and asyncio on a loop that does not use ``Popen`` (uvloop).
      ``tests/ci/test_child_env_ld_library_path_omn23967.py`` fails when a test
      adds such a spawn, so the exclusion cannot grow silently.
    """
    if "original_init" in _popen_state:
        return
    original_init = subprocess.Popen.__init__
    _popen_state["original_init"] = original_init
    # Position of ``env`` among the arguments after ``self``.
    env_index = list(inspect.signature(original_init).parameters).index("env") - 1

    def _patched_init(
        self: subprocess.Popen[Any],
        *args: Any,
        **kwargs: Any,
    ) -> None:
        if "env" in kwargs:
            kwargs["env"] = _with_session_ld_library_path(
                kwargs["env"], SESSION_LD_LIBRARY_PATH
            )
        elif env_index < len(args):
            args = (
                *args[:env_index],
                _with_session_ld_library_path(args[env_index], SESSION_LD_LIBRARY_PATH),
                *args[env_index + 1 :],
            )
        original_init(self, *args, **kwargs)

    subprocess.Popen.__init__ = _patched_init


def pytest_unconfigure(config: pytest.Config) -> None:
    """Remove the ``Popen`` wrapper that ``pytest_configure`` installed."""
    del config
    original_init = _popen_state.pop("original_init", None)
    if original_init is not None:
        subprocess.Popen.__init__ = original_init


# Load environment variables from .env file at test session start
# This enables tests to use infrastructure config (KAFKA_BOOTSTRAP_SERVERS, etc.)
# without needing to set env vars on command line
_env_file = Path(__file__).parent.parent / ".env"
if _env_file.exists():
    load_dotenv(_env_file)
    logging.getLogger(__name__).debug(f"Loaded environment from {_env_file}")

# OMN-7227: Provide test defaults for required env vars (no more localhost fallbacks in src/).
# KAFKA_BOOTSTRAP_SERVERS is set so tests can use it for Kafka config construction and CLI tests
# that explicitly access os.environ['KAFKA_BOOTSTRAP_SERVERS']. The E2E conftest (registration/e2e)
# additionally requires KAFKA_INTEGRATION_TESTS=1 before running real-broker tests, so setting
# this value here does not cause E2E tests to run in CI without a live broker.
_TEST_ENV_DEFAULTS: dict[str, str] = {
    "POSTGRES_HOST": "localhost",
    "KAFKA_BOOTSTRAP_SERVERS": "localhost:19092",
    "ONEX_RUNTIME_TARGET": "localhost:8085",
    "QDRANT_URL": "http://localhost:6333",
    "GRAPH_BOLT_URI": "bolt://localhost:7687",
    "VALKEY_HOST": "localhost",
    "INTELLIGENCE_URL": "http://localhost:8053",
}
for _key, _val in _TEST_ENV_DEFAULTS.items():
    if _key not in os.environ:
        os.environ[_key] = _val

import omnibase_infra
from omnibase_infra.models import ModelNodeIdentity
from omnibase_infra.utils import sanitize_error_message

# Module-level logger for test cleanup diagnostics
logger = logging.getLogger(__name__)


# =============================================================================
# Hermetic import guard (OMN-15019 / OMN-14420)
# =============================================================================
# An ambient PYTHONPATH exported by the parent shell/session (see OMN-14420:
# "Ambient PYTHONPATH makes worktree test runs silently execute
# canonical-clone source") can place a stale sibling canonical clone of
# omnibase_infra ahead of this repo's own checkout (worktree src/ or the
# installed venv copy) on sys.path. When that happens, `import omnibase_infra`
# silently resolves to a *different*, possibly out-of-date copy of the
# package than the one physically checked out here, so local test runs can
# exercise the wrong source tree -- a false-green (a real bug looks fixed) or
# a false-red (a real fix looks broken), and pre-push gates can fail with a
# confusing ModuleNotFoundError/AttributeError pointing at code that isn't
# even the code under test.
#
# OMN-15019 was exactly this: `ModuleNotFoundError: No module named
# 'omnibase_infra.contracts.canary'` was diagnosed as an omnibase_infra
# packaging gap, but reproduced identically with a fully clean `.venv`
# rebuild -- because the failure was never about packaging. It was ambient
# PYTHONPATH redirecting the import to a stale canonical clone that predated
# the commit which added `contracts/canary/`. `env -u PYTHONPATH` made the
# failure disappear immediately; a plain `uv sync` did not.
#
# Fail fast at collection time with the exact remediation, instead of letting
# this surface many tests later as an unrelated-looking error.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_resolved_infra_path = Path(omnibase_infra.__file__).resolve()
if _REPO_ROOT not in _resolved_infra_path.parents:
    raise RuntimeError(
        "Hermetic import guard failed: `omnibase_infra` resolved OUTSIDE this "
        f"repo checkout ({_REPO_ROOT}); got {_resolved_infra_path} instead. "
        "This almost always means an ambient PYTHONPATH in your shell is "
        "shadowing this checkout with a different (possibly stale) copy of "
        "omnibase_infra -- see OMN-14420. Re-run with 'env -u PYTHONPATH' "
        "prefixed on your command."
    )


# =============================================================================
# Test Node Identity Helper
# =============================================================================


def make_test_node_identity(
    suffix: str = "",
    *,
    env: str = "test",
    service: str = "test-service",
    node_name: str = "test-node",
    version: str = "v1",
) -> ModelNodeIdentity:
    """Create a test node identity for subscribe() calls.

    This is the consolidated helper for creating ModelNodeIdentity instances
    in unit and integration tests. For E2E tests with specialized documentation,
    use the helper in tests/integration/registration/e2e/conftest.py.

    Args:
        suffix: Optional suffix to differentiate identities for tests
               that need multiple distinct consumer groups.
        env: Environment name (default: "test").
        service: Service name (default: "test-service").
        node_name: Node name base (default: "test-node").
        version: Version string (default: "v1").

    Returns:
        A ModelNodeIdentity configured for testing.

    Example:
        >>> identity = make_test_node_identity()
        >>> identity.node_name
        'test-node'

        >>> identity = make_test_node_identity("subscriber-1")
        >>> identity.node_name
        'test-node-subscriber-1'

        >>> identity = make_test_node_identity(service="kafka-tests")
        >>> identity.service
        'kafka-tests'

    Note:
        used for consumer group derivation, but it's still required by the
        subscribe() signature.

    .. versionadded:: 0.2.7
        Consolidated from duplicate helpers across test modules (OMN-1602).
    """
    actual_node_name = f"{node_name}-{suffix}" if suffix else node_name
    return ModelNodeIdentity(
        env=env, service=service, node_name=actual_node_name, version=version
    )


if TYPE_CHECKING:
    # TYPE_CHECKING imports: These imports are only used for type annotations.
    # They are NOT imported at runtime, which:
    # 1. Avoids circular import issues (container modules may import test utilities)
    # 2. Reduces import overhead during test collection
    # 3. Prevents runtime errors if these modules have heavy dependencies
    from omnibase_core.container import ModelONEXContainer
    from omnibase_infra.runtime.handler_registry import RegistryProtocolBinding
    from omnibase_infra.runtime.registry_policy import RegistryPolicy


# =============================================================================
# Service Registry Availability Check
# =============================================================================


def check_service_registry_available() -> bool:
    """Check if ServiceRegistry is available in ModelONEXContainer.

    Creates a temporary container to check for service_registry availability,
    then explicitly cleans up the container to prevent resource leaks.

    This function is used by test modules to determine whether to skip tests
    that require ServiceRegistry. The check is needed because omnibase_core 0.6.x
    has a circular import issue that causes ServiceRegistry to be None when
    the container is initialized.

    Returns:
        True if service_registry is available and not None, False otherwise.

    Note:
        The circular import path in omnibase_core 0.6.2 is:
        model_onex_container.py -> container_service_registry.py ->
        container/__init__.py -> container_service_resolver.py ->
        ModelONEXContainer (still loading)

        Tests requiring ServiceRegistry should skip gracefully when this
        function returns False. Upgrade to omnibase_core >= 0.6.3 to resolve.
    """
    container = None
    try:
        from omnibase_core.container import ModelONEXContainer

        container = ModelONEXContainer()
        return container.service_registry is not None
    except AttributeError:
        # service_registry attribute removed in omnibase_core 0.6.x
        return False
    except TypeError:
        # ModelONEXContainer.__init__ signature changed (new required params)
        return False
    except ImportError:
        # omnibase_core not installed or import failed
        return False
    finally:
        # Explicit cleanup of temporary container
        del container


# =============================================================================
# Duck Typing Conformance Helpers
# =============================================================================
# Protocol Compliance Strategy:
#
# ONEX uses TWO complementary approaches for protocol conformance:
#
# 1. Duck Typing Helpers (assert_has_methods, assert_has_async_methods):
#    - Check method presence and callability at runtime
#    - Work with ANY object, regardless of explicit Protocol inheritance
#    - Preferred for verifying expected interface contracts
#    - No dependency on @runtime_checkable decorator
#
# 2. isinstance() with @runtime_checkable Protocols:
#    - Used when protocols are marked with @runtime_checkable
#    - Provides IDE autocompletion and type checker support
#    - Valid for integration tests verifying handler compliance
#    - Example: assert isinstance(handler, ProtocolDiscoveryOperations)
#
# WHY BOTH APPROACHES:
#   - Duck typing: Maximum flexibility, works with any implementation
#   - isinstance: Type safety, IDE support, explicit contract verification
#   - Tests may use EITHER or BOTH depending on context
#
# WHEN TO USE WHICH:
#   - Use duck typing helpers when testing generic interfaces
#   - Use isinstance when testing specific protocol implementations
#   - Use both when you want to verify BOTH interface shape AND type
#
# Related: src/omnibase_infra/protocols/ (protocol definitions with @runtime_checkable)
# =============================================================================


def assert_has_methods(
    obj: object, required_methods: list[str], *, protocol_name: str | None = None
) -> None:
    """Assert that an object has all required methods (duck typing conformance).

    This helper verifies protocol conformance via duck typing by checking
    for required method presence and callability. This approach works with
    any object regardless of explicit Protocol inheritance.

    For @runtime_checkable protocols, you can ALSO use isinstance() checks
    in addition to or instead of these helpers. Both approaches are valid
    in ONEX tests.

    Args:
        obj: The object to check for method presence.
        required_methods: List of method names that must be present and callable.
        protocol_name: Optional protocol name for clearer error messages.

    Raises:
        AssertionError: If any required method is missing or not callable.

    Example:
        >>> assert_has_methods(
        ...     registry,
        ...     ["register", "get", "list_keys", "is_registered"],
        ...     protocol_name="RegistryPolicy",
        ... )
    """
    name: str = protocol_name or obj.__class__.__name__
    for method_name in required_methods:
        assert hasattr(obj, method_name), f"{name} must have '{method_name}' method"
        # __len__ and __iter__ are special - they are callable via len()/iter()
        if not method_name.startswith("__"):
            assert callable(getattr(obj, method_name)), (
                f"{name}.{method_name} must be callable"
            )


def assert_has_async_methods(
    obj: object, required_methods: list[str], *, protocol_name: str | None = None
) -> None:
    """Assert that an object has all required async methods.

    Extended duck typing verification that also checks that methods are
    coroutine functions (async).

    Args:
        obj: The object to check for async method presence.
        required_methods: List of method names that must be async and callable.
        protocol_name: Optional protocol name for clearer error messages.

    Raises:
        AssertionError: If any method is missing, not callable, or not async.

    Example:
        >>> assert_has_async_methods(
        ...     reducer,
        ...     ["reduce"],
        ...     protocol_name="ProtocolReducer",
        ... )
    """
    name: str = protocol_name or obj.__class__.__name__
    for method_name in required_methods:
        assert hasattr(obj, method_name), f"{name} must have '{method_name}' method"
        method: object = getattr(obj, method_name)
        assert callable(method), f"{name}.{method_name} must be callable"
        assert asyncio.iscoroutinefunction(method), (
            f"{name}.{method_name} must be async (coroutine function)"
        )


def assert_method_signature(
    obj: object,
    method_name: str,
    expected_params: list[str],
    *,
    protocol_name: str | None = None,
) -> None:
    """Assert that a method has the expected parameter signature.

    Verifies that a method's signature contains the expected parameters.
    Does not check parameter types, only names.

    Args:
        obj: The object containing the method.
        method_name: Name of the method to check.
        expected_params: List of expected parameter names (excluding 'self').
        protocol_name: Optional protocol name for clearer error messages.

    Raises:
        AssertionError: If method is missing or parameters don't match.

    Example:
        >>> assert_method_signature(
        ...     reducer,
        ...     "reduce",
        ...     ["state", "event"],
        ...     protocol_name="ProtocolReducer",
        ... )
    """
    name: str = protocol_name or obj.__class__.__name__
    assert hasattr(obj, method_name), f"{name} must have '{method_name}' method"

    method: object = getattr(obj, method_name)
    sig: inspect.Signature = inspect.signature(method)
    params: list[str] = list(sig.parameters.keys())

    assert len(params) == len(expected_params), (
        f"{name}.{method_name} must have {len(expected_params)} parameters "
        f"({', '.join(expected_params)}), got {len(params)}: {params}"
    )

    for expected in expected_params:
        assert expected in params, (
            f"{name}.{method_name} must have '{expected}' parameter, got: {params}"
        )


# =============================================================================
# Registry-Specific Conformance Helpers
# =============================================================================


def assert_policy_registry_interface(registry: object) -> None:
    """Assert that an object implements the RegistryPolicy interface.

    Per ONEX conventions, protocol conformance is verified via duck typing.
    Collection-like protocols must include __len__ for complete duck typing.

    Args:
        registry: The object to verify as a RegistryPolicy implementation.

    Raises:
        AssertionError: If required methods are missing.

    Example:
        >>> async def example_test(container):
        ...     from omnibase_infra.runtime.registry_policy import RegistryPolicy
        ...     registry = await container.service_registry.resolve_service(RegistryPolicy)
        ...     assert_policy_registry_interface(registry)
        ...     assert len(registry) == 0  # Empty initially
    """
    required_methods = [
        "register",
        "register_policy",
        "get",
        "list_keys",
        "is_registered",
        "__len__",
    ]
    assert_has_methods(registry, required_methods, protocol_name="RegistryPolicy")


def assert_handler_registry_interface(registry: object) -> None:
    """Assert that an object implements the RegistryProtocolBinding interface.

    Per ONEX conventions, protocol conformance is verified via duck typing.
    Collection-like protocols must include __len__ for complete duck typing.

    Args:
        registry: The object to verify as a RegistryProtocolBinding implementation.

    Raises:
        AssertionError: If required methods are missing.

    Example:
        >>> async def example_test(container):
        ...     from omnibase_infra.runtime.handler_registry import RegistryProtocolBinding
        ...     registry = await container.service_registry.resolve_service(RegistryProtocolBinding)
        ...     assert_handler_registry_interface(registry)
        ...     assert len(registry) == 0
    """
    required_methods = [
        "register",
        "get",
        "list_protocols",
        "is_registered",
        "__len__",
    ]
    assert_has_methods(
        registry, required_methods, protocol_name="RegistryProtocolBinding"
    )


def assert_reducer_protocol_interface(reducer: object) -> None:
    """Assert that an object implements the ProtocolReducer interface.

    Verifies that the reducer has the required async reduce() method with
    the correct signature (state, event).

    Args:
        reducer: The object to verify as a ProtocolReducer implementation.

    Raises:
        AssertionError: If required methods/signatures don't match.

    Example:
        >>> assert_reducer_protocol_interface(mock_reducer)
    """
    assert_has_async_methods(reducer, ["reduce"], protocol_name="ProtocolReducer")
    assert_method_signature(
        reducer, "reduce", ["state", "event"], protocol_name="ProtocolReducer"
    )


def assert_effect_protocol_interface(effect: object) -> None:
    """Assert that an object implements the ProtocolEffect interface.

    Verifies that the effect has the required async execute_intent() method
    with the correct signature (intent, correlation_id).

    Args:
        effect: The object to verify as a ProtocolEffect implementation.

    Raises:
        AssertionError: If required methods/signatures don't match.

    Example:
        >>> assert_effect_protocol_interface(mock_effect)
    """
    assert_has_async_methods(effect, ["execute_intent"], protocol_name="ProtocolEffect")
    assert_method_signature(
        effect,
        "execute_intent",
        ["intent", "correlation_id"],
        protocol_name="ProtocolEffect",
    )


def assert_dispatcher_protocol_interface(dispatcher: object) -> None:
    """Assert that an object implements the ProtocolMessageDispatcher interface.

    Verifies that the dispatcher has all required properties and methods.

    Args:
        dispatcher: The object to verify as a ProtocolMessageDispatcher.

    Raises:
        AssertionError: If required properties/methods are missing.

    Example:
        >>> assert_dispatcher_protocol_interface(my_dispatcher)
    """
    required_props = ["dispatcher_id", "category", "message_types", "node_kind"]
    for prop in required_props:
        assert hasattr(dispatcher, prop), (
            f"ProtocolMessageDispatcher must have '{prop}' property"
        )

    assert hasattr(dispatcher, "handle"), (
        "ProtocolMessageDispatcher must have 'handle' method"
    )
    assert callable(dispatcher.handle), (
        "ProtocolMessageDispatcher.handle must be callable"
    )


@pytest.fixture
def mock_container() -> MagicMock:
    """Create mock ONEX container for testing.

    Provides a mock ModelONEXContainer with service_registry that supports
    basic resolution and registration patterns. Methods are AsyncMock since
    omnibase_core 0.4.x+ uses async container methods.

    Returns:
        MagicMock configured to mimic ModelONEXContainer API.

    Example:
        >>> async def test_with_container(mock_container):
        ...     # Configure the mock to return your service
        ...     mock_container.service_registry.resolve_service.return_value = some_service
        ...     # Call with await (resolve_service is async in omnibase_core 0.4.x+)
        ...     result = await mock_container.service_registry.resolve_service(SomeType)
        ...     assert result is some_service
    """
    container = MagicMock()

    container.get_config.return_value = {}

    # Mock service_registry for container-based DI
    # Note: Both resolve_service and register_instance are async in omnibase_core 0.4.x+
    # For integration tests with real containers, use container_with_registries.
    container.service_registry = MagicMock()
    container.service_registry.resolve_service = (
        AsyncMock()
    )  # Async in omnibase_core 0.4+
    container.service_registry.register_instance = AsyncMock(
        return_value="mock-uuid"
    )  # Async for wire functions

    return container


@pytest.fixture
def simple_mock_container() -> MagicMock:
    """Create a simple mock ONEX container for basic node tests.

    This provides a minimal mock container with just the basic
    container.config attribute needed for NodeOrchestrator initialization.
    Use this for unit tests that don't need full container wiring.

    For tests requiring service_registry or async methods, use mock_container.
    For integration tests requiring real container behavior, use
    container_with_registries.

    Returns:
        MagicMock configured with minimal container.config attribute.

    Example::

        def test_orchestrator_creates(simple_mock_container: MagicMock) -> None:
            orchestrator = NodeRegistrationOrchestrator(simple_mock_container)
            assert orchestrator is not None

    """
    container = MagicMock()
    container.config = MagicMock()
    return container


@pytest.fixture
def container_with_policy_registry(mock_container: MagicMock) -> RegistryPolicy:
    """Create RegistryPolicy and configure mock container to resolve it.

    Provides a real RegistryPolicy instance registered in a mock container.
    This fixture demonstrates the container-based DI pattern for testing.

    Args:
        mock_container: Mock container fixture (automatically injected).

    Returns:
        RegistryPolicy instance that can be resolved from mock_container.

    Example:
        >>> async def test_container_based_policy_access(container_with_policy_registry, mock_container):
        ...     # Registry is already registered in mock_container
        ...     from omnibase_infra.runtime.registry_policy import RegistryPolicy
        ...     registry = await mock_container.service_registry.resolve_service(RegistryPolicy)
        ...     assert registry is container_with_policy_registry
        ...
        ...     # Use registry to register and retrieve policies
        ...     from omnibase_infra.enums import EnumPolicyType
        ...     registry.register_policy(
        ...         policy_id="test_policy",
        ...         policy_class=MockPolicy,
        ...         policy_type=EnumPolicyType.ORCHESTRATOR,
        ...     )
        ...     assert registry.is_registered("test_policy")
    """
    from omnibase_infra.runtime.registry_policy import RegistryPolicy

    # Create real RegistryPolicy instance
    registry = RegistryPolicy()

    # Configure mock container to return this registry when resolved
    async def resolve_service_side_effect(interface_type: type) -> RegistryPolicy:
        if interface_type is RegistryPolicy:
            return registry
        raise ValueError(f"Service not registered: {interface_type}")

    mock_container.service_registry.resolve_service.side_effect = (
        resolve_service_side_effect
    )

    return registry


@pytest.fixture
async def container_with_registries() -> ModelONEXContainer:
    """Create real ONEX container with wired infrastructure services.

    Provides a fully wired ModelONEXContainer with RegistryPolicy and
    RegistryProtocolBinding registered as global services. This fixture
    demonstrates the real container-based DI pattern for integration tests.

    Note: This fixture is async because wire_infrastructure_services() is async.

    Important (OMN-1257):
        In omnibase_core 0.6.2+, container.service_registry may return None if:
        - enable_service_registry=False was passed to constructor
        - The ServiceRegistry module is not installed/available
        This fixture explicitly enables service_registry and validates it.

    Returns:
        ModelONEXContainer instance with infrastructure services wired.

    Raises:
        pytest.skip: If service_registry is None (ServiceRegistry module unavailable).

    Example:
        >>> async def test_with_real_container(container_with_registries):
        ...     from omnibase_infra.runtime.registry_policy import RegistryPolicy
        ...     from omnibase_infra.runtime.handler_registry import RegistryProtocolBinding
        ...
        ...     # Resolve services from real container (async)
        ...     policy_reg = await container_with_registries.service_registry.resolve_service(RegistryPolicy)
        ...     handler_reg = await container_with_registries.service_registry.resolve_service(RegistryProtocolBinding)
        ...
        ...     # Verify interface via duck typing (ONEX convention)
        ...     # Per ONEX conventions, check for required methods rather than isinstance
        ...     assert hasattr(policy_reg, "register_policy")
        ...     assert hasattr(handler_reg, "register")

    Raises:
        pytest.skip: If omnibase_core has a circular import bug causing
            service_registry to be None. This is a known issue in
            omnibase_core 0.6.2 where the import chain
            model_onex_container.py -> container_service_registry.py ->
            container/__init__.py -> container_service_resolver.py ->
            ModelONEXContainer (still loading) causes a circular import failure.
    """
    from omnibase_core.container import ModelONEXContainer
    from omnibase_infra.runtime.util_container_wiring import (
        ServiceRegistryUnavailableError,
        wire_infrastructure_services,
    )

    # Create real container with service_registry explicitly enabled
    # In omnibase_core 0.6.2+, this may still return None if module unavailable
    container = ModelONEXContainer(enable_service_registry=True)

    # Check for omnibase_core circular import bug (service_registry is None)
    # This occurs in omnibase_core 0.6.2 due to circular import:
    # model_onex_container.py -> container_service_registry.py ->
    # container/__init__.py -> container_service_resolver.py ->
    # ModelONEXContainer (still loading) -> CIRCULAR IMPORT FAILURE
    if container.service_registry is None:
        pytest.skip(
            "Skipped: omnibase_core circular import bug - service_registry is None. "
            "This is a known issue in omnibase_core 0.6.2 where ServiceRegistry "
            "import fails during ModelONEXContainer initialization due to circular "
            "imports. See: model_onex_container.py -> container_service_registry.py "
            "-> container/__init__.py -> container_service_resolver.py -> "
            "ModelONEXContainer (still loading)"
        )

    # Additional validation: check that service_registry has required methods
    if not hasattr(container.service_registry, "register_instance"):
        pytest.skip(
            "Skipped: omnibase_core API incompatibility - service_registry missing "
            "'register_instance' method. This may indicate an omnibase_core version "
            "mismatch or incomplete ServiceRegistry initialization."
        )

    try:
        # Wire infrastructure services (async operation)
        await wire_infrastructure_services(container)
    except ServiceRegistryUnavailableError as e:
        pytest.skip(f"ServiceRegistry unavailable: {e}")

    # Return container. Note: ModelONEXContainer doesn't have explicit cleanup
    # methods currently. If future cleanup needs arise, change this to yield.
    return container


@pytest.fixture
async def container_with_handler_registry(
    container_with_registries: ModelONEXContainer,
) -> RegistryProtocolBinding:
    """Get RegistryProtocolBinding from wired container.

    Convenience fixture that extracts RegistryProtocolBinding from the
    container_with_registries fixture. Use this when you only need the
    handler registry without the full container.

    Note: This fixture is async because resolve_service() is async.

    Args:
        container_with_registries: Container fixture (automatically injected).

    Returns:
        RegistryProtocolBinding instance from container.

    Example:
        >>> async def test_handler_registry(container_with_handler_registry):
        ...     from omnibase_infra.runtime.handler_registry import HANDLER_TYPE_HTTP
        ...     container_with_handler_registry.register(HANDLER_TYPE_HTTP, MockHandler)
        ...     assert container_with_handler_registry.is_registered(HANDLER_TYPE_HTTP)
    """
    from omnibase_infra.runtime.handler_registry import RegistryProtocolBinding

    registry: RegistryProtocolBinding = (
        await container_with_registries.service_registry.resolve_service(
            RegistryProtocolBinding
        )
    )
    return registry


# =============================================================================
# Infrastructure Cleanup Fixtures
# =============================================================================
# These fixtures ensure test isolation by cleaning up shared infrastructure
# resources (PostgreSQL, Kafka) after tests complete. They are designed
# to be used in integration tests that interact with real infrastructure.
#
# Related: tests/integration/registration/e2e/conftest.py (E2E-specific cleanup)
# =============================================================================


@pytest.fixture
async def cleanup_postgres_test_projections() -> AsyncGenerator[None, None]:
    """Clean up stale PostgreSQL projection rows after tests.

    This fixture provides comprehensive PostgreSQL cleanup by:
    1. Yielding to let the test run
    2. After the test, deleting projection rows matching test patterns

    Cleanup Targets:
        - registration_projections table: Rows with entity_id matching test patterns
        - Patterns: UUID entity_id values (cleaned up by test-specific fixtures)
        - Rows where node_id starts with test prefixes are cleaned

    Table Cleanup Patterns:
        - registration_projections: Test node registrations

    Usage:
        For tests that create projection rows and need cleanup:

        >>> async def test_projector(cleanup_postgres_test_projections, postgres_pool):
        ...     # Create test projection
        ...     await projector.upsert(node_id=test_node_id, ...)
        ...     # Fixture will cleanup test patterns after test

    Note:
        This fixture requires PostgreSQL to be available. It skips cleanup
        gracefully if the database is not reachable or tables don't exist.

    Warning:
        PRODUCTION DATABASE SAFETY: This fixture executes DELETE operations
        against the configured database. The cleanup query uses pattern matching
        (LIKE '%test%', '%integration%') to target only test data. However:

        - NEVER run tests against a production database
        - Always verify OMNIBASE_INFRA_DB_URL points to a test/dev environment
        - The .env file should specify isolated test infrastructure
        - Production databases should use network isolation or read-only users

        The query intentionally uses restrictive WHERE clauses to minimize
        risk of accidental production data deletion.
    """

    yield  # Let the test run

    # Check if PostgreSQL is configured via OMNIBASE_INFRA_DB_URL or fallback vars
    from tests.helpers.util_postgres import PostgresConfig

    pg_config = PostgresConfig.from_env()
    if not pg_config.is_configured:
        return  # PostgreSQL not configured, skip cleanup
    postgres_dsn = pg_config.build_dsn()

    try:
        import asyncpg

        conn = await asyncpg.connect(postgres_dsn, timeout=10.0)

        try:
            # Clean up registration_projections with test-like metadata
            # This targets rows that may have been left by failed tests
            # by checking for common test patterns in metadata or status fields
            await conn.execute(
                """
                DELETE FROM registration_projections
                WHERE metadata::text LIKE '%test%'
                   OR metadata::text LIKE '%integration%'
                   OR status = 'TEST'
                """
            )
        except asyncpg.UndefinedTableError:
            pass  # Table doesn't exist, nothing to cleanup
        except Exception as e:  # noqa: BLE001 — boundary: logs warning and degrades
            # Note: exc_info omitted to prevent credential exposure in tracebacks
            # Exception is sanitized to prevent DSN/credential leakage
            logger.warning(
                "PostgreSQL projection cleanup query failed: %s",
                sanitize_error_message(e),
            )

        finally:
            await conn.close()

    except Exception as e:  # noqa: BLE001 — boundary: logs warning and degrades
        # Note: exc_info omitted to prevent credential exposure in tracebacks
        # (DSN contains password and would be visible in exception traceback)
        # Exception is sanitized to prevent DSN/credential leakage
        logger.warning("PostgreSQL test cleanup failed: %s", sanitize_error_message(e))


@pytest.fixture
async def cleanup_kafka_test_consumer_groups() -> AsyncGenerator[None, None]:
    """Reset Kafka consumer group offsets for test consumer groups after tests.

    This fixture provides Kafka consumer group cleanup by:
    1. Yielding to let the test run
    2. After the test, deleting consumer groups matching test patterns

    Test Consumer Group Identification Patterns:
        - Group ID starts with "test-"
        - Group ID contains "-test-"
        - Group ID starts with "e2e-"
        - Group ID contains "integration"

    Usage:
        For tests that create Kafka consumer groups and need cleanup:

        >>> async def test_kafka_consumer(cleanup_kafka_test_consumer_groups):
        ...     # Subscribe with test consumer group
        ...     await bus.subscribe("topic", "test-group-123", handler)
        ...     # Fixture will delete consumer group after test

    Note:
        This fixture requires Kafka to be available. It skips cleanup
        gracefully if Kafka is not reachable or not configured.
        Consumer groups are deleted using the Kafka admin client.
    """

    yield  # Let the test run

    # Check if Kafka is configured
    bootstrap_servers = os.getenv("KAFKA_BOOTSTRAP_SERVERS")
    if not bootstrap_servers:
        return  # Kafka not configured, skip cleanup

    try:
        from aiokafka.admin import AIOKafkaAdminClient
        from aiokafka.errors import KafkaError

        admin_client = AIOKafkaAdminClient(bootstrap_servers=bootstrap_servers)

        try:
            await admin_client.start()

            # List all consumer groups
            consumer_groups = await admin_client.list_consumer_groups()

            # Identify test consumer groups
            test_groups: list[str] = []
            for group_info in consumer_groups:
                group_id = (
                    group_info[0] if isinstance(group_info, tuple) else str(group_info)
                )

                group_id_lower = group_id.lower()
                is_test_group = (
                    group_id.startswith(("test-", "e2e-"))
                    or "-test-" in group_id_lower
                    or "integration" in group_id_lower
                )

                if is_test_group:
                    test_groups.append(group_id)

            # Delete test consumer groups
            if test_groups:
                try:
                    await admin_client.delete_consumer_groups(test_groups)
                except KafkaError as e:
                    # Note: exc_info omitted for consistency with other cleanup handlers
                    logger.warning(
                        "Kafka consumer group cleanup failed: %s",
                        sanitize_error_message(e),
                    )

        finally:
            await admin_client.close()

    except Exception as e:  # noqa: BLE001 — boundary: logs warning and degrades
        # Note: exc_info omitted for consistency with other cleanup handlers
        logger.warning("Kafka test cleanup failed: %s", sanitize_error_message(e))


@pytest.fixture
async def full_infrastructure_cleanup(
    cleanup_postgres_test_projections: None,
    cleanup_kafka_test_consumer_groups: None,
) -> None:
    """Combined fixture that provides cleanup for all infrastructure components.

    This is a convenience fixture that combines all infrastructure cleanup
    fixtures into a single dependency. Use this for E2E tests that interact
    with multiple infrastructure components.

    Components Cleaned:
        - PostgreSQL: Test projection rows (rows matching test patterns)
        - Kafka: Test consumer groups (groups matching test patterns)

    Usage:
        >>> async def test_full_e2e_flow(full_infrastructure_cleanup):
        ...     # Test that uses PostgreSQL and Kafka
        ...     # All test artifacts will be cleaned up after test

    Note:
        Each cleanup fixture operates independently and handles errors
        gracefully. If one infrastructure component is unavailable,
        cleanup for other components will still proceed.

        The dependent fixtures use yield and handle their own teardown,
        so this fixture returns immediately after they yield.
    """
    return  # Dependent fixtures handle their own teardown


# =============================================================================
# Dependency Materialization Skip Fixture
# =============================================================================
# Moved to tests/unit/conftest.py to scope to unit tests only.
# Integration tests that need this mock should define their own local fixture.
# See tests/unit/conftest.py for the implementation.
# =============================================================================


@pytest.fixture
def mock_runtime_handler() -> MagicMock:
    """Create a pre-configured mock handler suitable for runtime handler seeding.

    Returns a MagicMock configured with:
    - execute: AsyncMock for handling envelopes
    - initialize: AsyncMock for handler initialization
    - shutdown: AsyncMock for cleanup
    - health_check: AsyncMock returning {"healthy": True}
    - initialized: True (for health check compatibility)

    This fixture is useful when tests need access to the mock handler
    for assertions or additional configuration.

    Returns:
        MagicMock configured as a minimal handler implementation.

    Example:
        >>> async def test_something(mock_runtime_handler):
        ...     process = RuntimeHostProcess()
        ...     process._handlers = {"mock": mock_runtime_handler}
        ...     await process.start()
        ...     mock_runtime_handler.health_check.assert_called()
    """
    from omnibase_infra.protocols.protocol_container_aware import ProtocolContainerAware

    # spec=ProtocolContainerAware constrains the mock to the handler protocol,
    # preventing tests from accidentally relying on auto-created attributes.
    # This matches the pattern used in tests.helpers.runtime_helpers.seed_mock_handlers.
    mock_handler = MagicMock(spec=ProtocolContainerAware)
    mock_handler.execute = AsyncMock(return_value={"success": True, "result": "mock"})
    mock_handler.initialize = AsyncMock()
    mock_handler.shutdown = AsyncMock()
    mock_handler.health_check = AsyncMock(return_value={"healthy": True})
    mock_handler.initialized = True
    return mock_handler


# =============================================================================
# Event Bus Fixtures
# =============================================================================
# These fixtures provide in-memory event bus instances for testing.
# The EventBusInmemory uses async yield pattern to guarantee cleanup
# even when tests fail, preventing resource leaks.
#
# Configuration Defaults:
#   - environment: "local" (appropriate for local development/testing)
#   - group: "default" (generic consumer group)
#   These defaults align with local development scenarios. Tests can
#   override by creating their own fixtures with custom values.
#
# Transport Type:
#   EventBusInmemory uses EnumInfraTransportType.INMEMORY (not KAFKA)
#   to correctly identify its transport in error contexts and logging.
# =============================================================================


@pytest.fixture
async def event_bus() -> AsyncGenerator[object, None]:
    """Create and start an in-memory event bus with guaranteed cleanup.

    This fixture provides an EventBusInmemory instance configured for testing.
    The async yield pattern ensures proper cleanup even if tests fail.

    Default Configuration:
        - environment: "test" (identifies test environment in logs)
        - group: "test-group" (test-specific consumer group)
        - max_history: 1000 (sufficient for most test scenarios)

    Yields:
        Started EventBusInmemory instance.

    Note:
        The cleanup (await bus.close()) is guaranteed to run after each test,
        even if the test fails. This prevents resource leaks in test suites.

    Example:
        >>> async def test_publish_subscribe(event_bus):
        ...     received = []
        ...     async def handler(msg):
        ...         received.append(msg)
        ...     await event_bus.subscribe("topic", "group", handler)
        ...     await event_bus.publish("topic", None, b"test")
        ...     assert len(received) == 1
    """
    from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory

    bus = EventBusInmemory(environment="test", group="test-group", max_history=1000)
    await bus.start()
    yield bus
    await bus.close()


class _SuiteConnectionLimitStore:
    """The connection limits a settings store would hold for the suite (OMN-19415)."""

    async def read_current(self, overlay_id: str) -> dict[str, object]:
        from importlib.resources import files

        import yaml

        contract = files("omnibase_infra") / "contracts/database_connection_limits.yaml"
        services = yaml.safe_load(contract.read_text(encoding="utf-8"))["services"]
        return {"document": {name: {"max_connections": 5} for name in services}}


@pytest.fixture(autouse=True)
def _connection_limit_store(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give pools a stored limit; a test of the refusal replaces this store."""
    from omnibase_infra.models import model_db_connection_limit

    monkeypatch.setattr(
        model_db_connection_limit,
        "_open_store",
        lambda environ, overlay_id: _SuiteConnectionLimitStore(),
    )
