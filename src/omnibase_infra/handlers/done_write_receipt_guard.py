# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Done-write receipt guard: the one check every Linear Done writer calls.

OMN-20368. Operator ruling (2026-10-02): a ticket reaches Done only on a PASS dod_verify whose checks bind every criterion. The rule itself is
``node_done_write_receipt_gate_compute`` (lifted out of the evidence-
autoclose closer so that omnimarket and this repo evaluate one implementation).
This module is the infra half: it runs the verifier the way the closer does,
reads the verdict off either declared receipt arm, and hands verdict plus the
ticket's current description to the core rule.

Fail-closed at every step. A verifier that cannot be launched, times out,
prints no JSON, declares no receipt arm, or reaches no verdict is a refusal:
"I could not check" never resolves to "so I will write".

This is a guard, not an ONEX handler: it defines no ``handler_type`` or
``handler_category`` and implements no handler protocol, so the module name does
not carry the ``handler_`` prefix that ``tests/ci/test_handler_architecture_invariants.py``
reserves for handler classes.

Callers: the sync-revert watchdog re-flip, and the generic Linear adapters
(``AdapterTicketLinear``, ``AdapterLinearGraphQLProjectTracker``) for any write
whose target state is a Done state. Writes to any other state do not touch
this module.
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.resources
import json
import logging
import os
import sys
import tempfile
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import cast

import yaml

from omnibase_core.models.ticket.model_ac_binding_row import ModelAcBindingRow
from omnibase_core.models.ticket.model_done_write_decision import (
    ModelDoneWriteDecision,
)
from omnibase_core.models.ticket.model_done_write_receipt_request import (
    ModelDoneWriteReceiptRequest,
)
from omnibase_core.validators.no_unguarded_git_subprocess import (
    scrub_git_location_env,
)
from omnibase_infra.enums import EnumInfraTransportType
from omnibase_infra.errors import ContainerWiringError, ModelInfraErrorContext
from omnibase_infra.models.operational_timeouts import TIMEOUTS
from omnibase_infra.protocols.protocol_done_write_receipt_gate import (
    ProtocolDoneWriteReceiptGate,
)

DONE_WRITE_RECEIPT_GATE_NODE = "node_done_write_receipt_gate_compute"


class DoneWriteGateResolutionError(ContainerWiringError):
    """The packaged Done-write contract cannot bind a compatible gate."""


class DoneWriteReceiptGateBinding:
    """Bind the contract's handler and its validated public helper functions."""

    def __init__(
        self,
        handle: Callable[[ModelDoneWriteReceiptRequest], ModelDoneWriteDecision],
        exports: ProtocolDoneWriteReceiptGate,
    ) -> None:
        self._handle = handle
        self.has_verified_bound_check = exports.has_verified_bound_check
        self.as_int = exports.as_int
        self.extract_dod_verify_verdict = exports.extract_dod_verify_verdict
        self.live_acceptance_criteria_items = exports.live_acceptance_criteria_items
        self.canonical_ac_label = exports.canonical_ac_label
        self.criterion_is_state_shaped = exports.criterion_is_state_shaped
        self.ac_binding_gap = exports.ac_binding_gap
        self.check_records = exports.check_records
        self.check_status = exports.check_status
        self.verdict_is_all_verified = exports.verdict_is_all_verified
        self.evaluate_done_write_receipt = exports.evaluate_done_write_receipt

    def decide(self, request: ModelDoneWriteReceiptRequest) -> ModelDoneWriteDecision:
        return self._handle(request)


@lru_cache(maxsize=1)
def resolve_done_write_receipt_gate() -> ProtocolDoneWriteReceiptGate:
    """Bind node_done_write_receipt_gate_compute from its packaged contract.

    An incompatible or unreadable contract refuses resolution; no alternate
    handler or implementation is selected.
    """
    try:
        nodes_package = "omnibase_core.nodes"
        contract_path = importlib.resources.files(nodes_package).joinpath(
            DONE_WRITE_RECEIPT_GATE_NODE, "contract.yaml"
        )
        contract = yaml.safe_load(contract_path.read_text(encoding="utf-8"))
        expected = {
            "name": DONE_WRITE_RECEIPT_GATE_NODE,
            "input_model": f"{ModelDoneWriteReceiptRequest.__module__}.{ModelDoneWriteReceiptRequest.__qualname__}",
            "output_model": f"{ModelDoneWriteDecision.__module__}.{ModelDoneWriteDecision.__qualname__}",
        }
        if not isinstance(contract, dict):
            raise ValueError("contract must be a mapping")
        for key, value in expected.items():
            if contract.get(key) != value:
                raise ValueError(f"contract {key} does not match the gate protocol")
        routing = contract.get("handler_routing")
        if not isinstance(routing, dict):
            raise ValueError("handler_routing must be a mapping")
        default = routing.get("default_handler")
        if not isinstance(default, str) or default.count(":") != 1:
            raise ValueError("default_handler must name a node-relative module:Class")
        module_name, class_name = default.split(":")
        if not class_name.isidentifier() or not all(
            part.isidentifier() for part in module_name.split(".")
        ):
            raise ValueError("default_handler must name a node-relative module:Class")
        contract_package = f"{nodes_package}.{DONE_WRITE_RECEIPT_GATE_NODE}"
        module = importlib.import_module(f"{contract_package}.{module_name}")
        exported = getattr(module, "__all__", ())
        members = tuple(
            name
            for protocol in ProtocolDoneWriteReceiptGate.__mro__
            for name in protocol.__dict__
            if not name.startswith("_") and name != "decide"
        )
        if not isinstance(exported, (list, tuple)) or class_name not in exported:
            raise ValueError("contract handler class is missing from __all__")
        for name in members:
            if name not in exported or not callable(getattr(module, name, None)):
                raise ValueError(
                    f"protocol member {name} is missing from __all__ or not callable"
                )
        handler_class = getattr(module, class_name, None)
        if not isinstance(handler_class, type) or not callable(
            getattr(handler_class, "handle", None)
        ):
            raise ValueError("default_handler names no class with handle")
        handle = handler_class().handle
        return DoneWriteReceiptGateBinding(
            cast(
                "Callable[[ModelDoneWriteReceiptRequest], ModelDoneWriteDecision]",
                handle,
            ),
            cast("ProtocolDoneWriteReceiptGate", module),
        )
    except (
        OSError,
        ImportError,
        AttributeError,
        TypeError,
        ValueError,
        yaml.YAMLError,
    ) as exc:
        raise DoneWriteGateResolutionError(
            f"Cannot resolve {DONE_WRITE_RECEIPT_GATE_NODE}: {exc}",
            context=ModelInfraErrorContext.with_correlation(
                transport_type=EnumInfraTransportType.RUNTIME,
                operation="resolve_done_write_receipt_gate",
            ),
        ) from exc


logger = logging.getLogger(__name__)

#: Linear's workflow-state type for every Done-like state.
LINEAR_COMPLETED_STATE_TYPE = "completed"
#: The state NAME a Done write carries when the caller does not know the type.
LINEAR_DONE_STATE_NAME = "done"
#: A verifier run executes the contract's checks, so it is slow by design.
DEFAULT_DOD_VERIFY_TIMEOUT_SECONDS = TIMEOUTS.done_write_verify_seconds
#: Longest verifier stderr kept in a refusal reason. A traceback's cause is its
#: tail, so an over-long text keeps its last characters, with the omitted count
#: stated at the head (OMN-25667).
MAX_VERIFIER_ERROR_CHARS = 4000
#: omnimarket truncates a refusal cause at this length, so the failing check
#: has to sit inside it (OMN-26725).
MAX_REFUSAL_REASON_CHARS = 300
#: Longest tail of a failing check's output kept in the verdict file (OMN-26927).
MAX_FAILING_OUTPUT_TAIL_CHARS = 2000
#: Directory under the runtime state directory that holds refusal verdict files.
VERDICT_FILE_SUBDIR = "done-write-verdicts"
#: Characters of the verifier revision a refusal reason carries.
REVISION_REASON_CHARS = 12
#: Per-check statuses a refusal names, as ``EnumEvidenceCheckStatus`` spells them.
_NOT_PASSING_CHECK_STATUSES = frozenset({"failed", "skipped"})

# Injectable runner signature (the real one execs the dispatch venv's `onex`;
# tests inject fakes with the same shape).
TypeRunDodVerifyCommand = Callable[
    [str, str, float], Awaitable[tuple[dict[str, object] | None, int, str]]
]


def dod_verify_argv(
    ticket_id: str, *, contract_path: str = "", state_root: str = ""
) -> list[str]:
    """Argv that dispatches the verifier from THIS process's own environment.

    OMN-16846. This used to be ``["uv", "run", "onex", "skill", "dod_verify",
    ticket_id]``, which does not name an environment at all — ``uv run``
    re-resolves the project at the subprocess's cwd and uses that project's
    venv. The sweep's cwd is the omnibase_infra product clone, so the verifier
    landed in the PRODUCT venv, and the only way to make the verifier
    resolvable was to co-install its provider (omnimarket, which ships
    ``node_dod_verify``) into that same venv.

    That is the collision. dod_verify's behaviour checks are ``uv run pytest``
    with ``cwd: "${OMNI_HOME}/omnibase_infra"``, so they resolve the very same
    venv, where ``tests/conftest.py`` calls ``assert_venv_purity()``
    (OMN-15620) and correctly refuses an undeclared ``onex.nodes`` provider.
    Both halves are right; only their collapse onto one venv is wrong. Run
    33194402437 is the receipt: all three OMN-16759 behaviour checks recorded
    ``FAILED ... Canonical venv is IMPURE``, ``behavior_proving=0``, without
    a single test having executed.

    Dispatching through ``sys.executable`` itself makes the verifier's
    environment a property of how the SWEEP was composed rather than of where
    it happens to be standing. The dispatch venv can then carry the
    co-installed omnimarket while the product clone's venv stays pure and the
    behaviour checks actually run. It is also strictly more determinate for
    the existing local path, where both resolved to the same venv anyway.

    OMN-25070. The ``onex`` launcher moves out of omnibase-core into the
    customer package omninode-onex, so a runtime or dispatch venv that carries
    omnibase-core alone has no ``onex`` beside its interpreter. The argv
    therefore runs omnibase-core's own CLI module, ``sys.executable -m
    omnibase_core.cli.cli_commands``, the same form the sweep workflow uses,
    and needs no launcher file.

    A venv without omnibase-core fails the import at exec time with a non-zero
    exit, which the caller already converts into a named per-ticket error; the
    sweep job's "Compose the dispatch venv" step additionally imports the
    module in the dispatch venv and fails before any ticket is scanned, so the
    loud failure comes first.

    OMN-25667. ``onex skill`` writes its input payload under ``--state-root``,
    whose default is the cwd-relative ``.onex_state``. The runtime's cwd is
    ``/app``, which its unprivileged user cannot write, so every Done write
    died on ``PermissionError: '.onex_state'`` before the verifier produced a
    verdict. ``state_root`` names a directory the caller owns; with none the
    CLI default applies, as before.
    """
    return [
        sys.executable,
        "-m",
        "omnibase_core.cli.cli_commands",
        "skill",
        "dod_verify",
        ticket_id,
        "--execution-audience",
        "hosted",
        *(["--contract-path", contract_path] if contract_path else []),
        *(["--state-root", state_root] if state_root else []),
    ]


def bound_verifier_error(text: str) -> str:
    """The verifier's stderr, whole up to ``MAX_VERIFIER_ERROR_CHARS``.

    Over the bound it keeps the tail (the exception line of a traceback) and
    says how many leading characters it dropped.
    """
    if len(text) <= MAX_VERIFIER_ERROR_CHARS:
        return text
    omitted = len(text) - MAX_VERIFIER_ERROR_CHARS
    return f"[{omitted} chars omitted] ...{text[-MAX_VERIFIER_ERROR_CHARS:]}"


async def reap_timed_out_process(proc: asyncio.subprocess.Process) -> None:
    """Kill and reap a subprocess whose ``communicate()`` await timed out.

    ``asyncio.wait_for`` cancels the *await*, not the child process: without
    this, a `gh`/`onex` invocation that hangs past its timeout keeps running
    with its stdout/stderr pipes held open, leaking a process per timeout on
    every scheduled sweep tick.
    """
    if proc.returncode is not None:
        return
    proc.kill()
    try:
        await asyncio.wait_for(proc.wait(), timeout=TIMEOUTS.kill_wait_seconds)
    except TimeoutError:
        logger.warning(
            "Timed-out subprocess (pid=%s) did not exit after kill()", proc.pid
        )


def materialised_product_clone(contract_root: str, registry_root: str) -> str:
    """The full product clone beside ``OMNI_HOME`` for a contract-reading root, or ``""``.

    OMN-26650. The hosted sweep reads contracts from a sparse, contracts-only
    clone (``contract-roots/<repo>``: ``git sparse-checkout set contracts``,
    which in cone mode keeps the repository's root files such as ``conftest.py``
    and ``pyproject.toml`` and nothing else). The verifier anchors a relative
    check ``cwd`` at the repository that owns the contract file, so a contract
    that says ``cwd: .`` ran ``uv run pytest`` inside that sparse tree: pytest
    loaded the root ``conftest.py``, which imports ``scripts.hooks...``, and
    died with ``ModuleNotFoundError: No module named 'scripts'`` (exit 4, no
    test collected) on every such check. The checks' own code lives in the
    clone the workflow materialises at ``${OMNI_HOME}/<repo>``; that is the
    tree a relative ``cwd`` has to mean.

    Returns that clone's path when ``contract_root`` is a different directory
    with the same repository name under ``registry_root`` (the caller's
    ``OMNI_HOME``) and it exists. Returns ``""`` (no override, the verifier's
    own anchoring stands) when ``registry_root`` is empty, no such clone exists,
    or the contract root already is it, which is every operator-machine run.
    """
    if not contract_root or not registry_root:
        return ""
    root = Path(contract_root).resolve()
    clone = (Path(registry_root) / root.name).resolve()
    if clone == root or not clone.is_dir():
        return ""
    return str(clone)


def process_registry_root(environ: Mapping[str, str] | None = None) -> str:
    """The registry root (``OMNI_HOME``) of the process, or ``""`` when it names none.

    OMN-26650. The one place the product-clone anchor reads the environment:
    handlers take the registry root as an injected value and fall back to this
    reader only when none was injected, so a handler file never touches
    ``os.environ`` itself. ``environ`` is injectable for the same reason.
    """
    source = os.environ if environ is None else environ
    return source.get("OMNI_HOME", "")


def product_clone_verifier_env(
    contract_root: str,
    registry_root: str,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str] | None:
    """The verifier's environment with ``CONTRACT_REPO_DIR`` at the product clone.

    ``None`` (the subprocess inherits the process environment unchanged) when
    ``materialised_product_clone`` finds no clone to anchor at.
    """
    clone = materialised_product_clone(contract_root, registry_root)
    if not clone:
        return None
    source = os.environ if environ is None else environ
    return {**source, "CONTRACT_REPO_DIR": clone}


async def run_dod_verify_command(
    ticket_id: str,
    cwd: str,
    timeout: float,
    *,
    contract_path: str = "",
    env: Mapping[str, str] | None = None,
) -> tuple[dict[str, object] | None, int, str]:
    # The verifier's payload and capture files live in a scratch directory of
    # this call, never under the cwd (OMN-25667): the verdict comes back on
    # stdout and no caller reads a file the verifier wrote.
    with tempfile.TemporaryDirectory(prefix="onex-dod-verify-") as state_root:
        return await _run_dod_verify_in(
            ticket_id,
            cwd,
            timeout,
            contract_path=contract_path,
            state_root=state_root,
            env=env,
        )


async def _run_dod_verify_in(
    ticket_id: str,
    cwd: str,
    timeout: float,
    *,
    contract_path: str,
    state_root: str,
    env: Mapping[str, str] | None = None,
) -> tuple[dict[str, object] | None, int, str]:
    # OMN-16846: resolved from THIS process's interpreter, not re-resolved
    # by `uv run` from the cwd. See `dod_verify_argv`.
    args = dod_verify_argv(
        ticket_id, contract_path=contract_path, state_root=state_root
    )
    try:
        proc = await asyncio.create_subprocess_exec(
            *args,
            cwd=cwd or None,
            env=dict(env) if env is not None else None,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as exc:
        # Process creation itself can raise (missing executable, invalid
        # cwd) before there is any `proc` to reap — must be caught here,
        # not only around `communicate()` below.
        return None, -1, f"OS error launching dod_verify for {ticket_id}: {exc}"
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except TimeoutError:
        await reap_timed_out_process(proc)
        return None, -1, f"Timeout running dod_verify for {ticket_id}"
    except OSError as exc:
        await reap_timed_out_process(proc)
        return None, -1, f"OS error running dod_verify for {ticket_id}: {exc}"
    exit_code = proc.returncode if proc.returncode is not None else -1
    stderr_text = stderr.decode(errors="replace").strip()
    # Parse stdout REGARDLESS of exit code (OMN-16736). `onex skill` exits
    # non-zero whenever the verdict is `failed` — i.e. on every genuine
    # evidence GAP — while still printing a complete, valid ModelSkillResult
    # on stdout. A prior revision discarded stdout the moment the exit code
    # was non-zero, so every real gap was misrecorded as
    # ERROR_VERIFY_NONZERO_EXIT ("the verifier crashed") instead of
    # GAP_POSTED ("the ticket is not proven"). Those are different facts and
    # only one of them is actionable by the ticket's owner.
    try:
        parsed = json.loads(stdout.decode(errors="replace"))
    except json.JSONDecodeError as exc:
        # No parseable verdict. Prefer stderr when the process also failed —
        # that is where a dispatch error (missing node, bad contract) lands.
        return (
            None,
            exit_code,
            bound_verifier_error(stderr_text)
            if exit_code != 0
            else f"Invalid dod_verify JSON: {exc}",
        )
    if not isinstance(parsed, dict):
        return None, exit_code, "dod_verify output was not a JSON object"
    return parsed, exit_code, ""


def is_done_state(name: str | None = None, state_type: str | None = None) -> bool:
    """Whether a Linear workflow state is a Done state.

    ``state_type`` is Linear's own classification (``completed``); ``name`` is
    the human label. Either one says Done. Canceled and Duplicate are a
    different type and are not Done.
    """
    if state_type is not None and state_type.strip().lower() == (
        LINEAR_COMPLETED_STATE_TYPE
    ):
        return True
    return name is not None and name.strip().lower() == LINEAR_DONE_STATE_NAME


def lead_with_failing_check(
    gate: ProtocolDoneWriteReceiptGate,
    verdict: Mapping[str, object],
    counts_reason: str,
    evidence_prefix: str = "",
) -> str:
    """Refusal reason led by the first failed or skipped check, within the cap.

    OMN-26927. ``evidence_prefix`` (the verdict file name and verifier
    revision) sits ahead of the failing check id, inside the same cap.

    OMN-26725. The core rule's reason carries counts only; the check that
    failed (``evidence_id`` and the head of its ``message``) is in the verdict
    and never reached the reason, which omnimarket truncates at
    ``MAX_REFUSAL_REASON_CHARS``. With no such check record the counts reason
    stands unchanged.
    """
    for check in gate.check_records(dict(verdict)):
        if gate.check_status(check) in _NOT_PASSING_CHECK_STATUSES:
            break
    else:
        return prefix_reason(evidence_prefix, counts_reason)
    lead = (
        f"{check.get('evidence_id') or '?'} "
        f"{gate.check_status(check)}: {check.get('message') or ''}"
    ).strip()
    lead_prefix = f"{evidence_prefix} | " if evidence_prefix else ""
    room = MAX_REFUSAL_REASON_CHARS - len(lead_prefix) - len(counts_reason) - len(" | ")
    if room < len("?"):
        return prefix_reason(evidence_prefix, counts_reason)
    if len(lead) > room:
        lead = lead[: room - 1] + "…"
    return f"{lead_prefix}{lead} | {counts_reason}"


def prefix_reason(evidence_prefix: str, reason: str) -> str:
    """``reason`` behind ``evidence_prefix``, cut to ``MAX_REFUSAL_REASON_CHARS``."""
    text = f"{evidence_prefix} | {reason}" if evidence_prefix else reason
    return text[:MAX_REFUSAL_REASON_CHARS]


async def verifier_revision(cwd: str, timeout: float) -> tuple[str, str]:
    """``(revision, note)`` of the tree the verifier ran in (OMN-26927).

    ``git rev-parse HEAD`` in ``cwd``. Without one the revision is ``unknown``
    and ``note`` says why; a refusal never fails on this read.
    """
    if not cwd:
        return "unknown", "no verifier cwd"
    try:
        proc = await asyncio.create_subprocess_exec(
            "git",
            "-C",
            cwd,
            "rev-parse",
            "HEAD",
            env=scrub_git_location_env(os.environ),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except TimeoutError:
            await reap_timed_out_process(proc)
            return "unknown", "git rev-parse timed out"
    except OSError as exc:
        return "unknown", f"git unavailable: {exc.__class__.__name__}"
    revision = out.decode(errors="replace").strip()
    if proc.returncode != 0 or not revision:
        detail = err.decode(errors="replace").strip().splitlines()
        return "unknown", detail[-1][:120] if detail else "git rev-parse failed"
    return revision, ""


def resolve_state_dir(
    state_dir: str = "", environ: Mapping[str, str] | None = None
) -> Path:
    """The runtime state directory: the injected one, then the environment, then cwd."""
    if state_dir:
        return Path(state_dir)
    source = os.environ if environ is None else environ
    named = (
        source.get("ONEX_STATE_DIR", "").strip()
        or source.get("ONEX_STATE_ROOT", "").strip()
    )
    return Path(named) if named else Path(".onex_state")


def write_refusal_verdict_file(
    gate: ProtocolDoneWriteReceiptGate,
    *,
    ticket_id: str,
    verdict: Mapping[str, object],
    reason: str,
    revision: str,
    revision_note: str,
    directory: Path,
    now: datetime | None = None,
) -> Path | None:
    """Write the full verdict and each failing check's output tail; ``None`` if it cannot.

    OMN-26927. One file named by ticket and UTC time under ``directory``. The
    write never raises: an unwritable directory leaves the refusal itself intact.
    """
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%S%fZ")
    safe_ticket = "".join(c if c.isalnum() or c in "-_" else "_" for c in ticket_id)
    tails = {
        str(check.get("evidence_id") or "?"): str(check.get("message") or "")[
            -MAX_FAILING_OUTPUT_TAIL_CHARS:
        ]
        for check in gate.check_records(dict(verdict))
        if gate.check_status(check) in _NOT_PASSING_CHECK_STATUSES
    }
    record = {
        "ticket_id": ticket_id,
        "written_at": stamp,
        "reason": reason,
        "revision": revision,
        "revision_note": revision_note,
        "verdict": dict(verdict),
        "failing_output_tails": tails,
    }
    path = directory / VERDICT_FILE_SUBDIR / f"{safe_ticket}-{stamp}.json"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    except OSError as exc:
        logger.warning("Cannot write Done-write verdict file %s: %s", path, exc)
        return None
    return path


class DoneWriteRefusedError(Exception):
    """Raised when the Done-write receipt gate refuses a write.

    Attributes:
        ticket_id: The Linear identifier the Done write targeted.
        decision: The structured refusal verdict (``allowed=False`` + reason).
    """

    def __init__(self, ticket_id: str, decision: ModelDoneWriteDecision) -> None:
        self.ticket_id = ticket_id
        self.decision = decision
        super().__init__(f"Refusing Done write for {ticket_id}: {decision.reason}")


class DoneWriteReceiptGuard:
    """Run the verifier and apply the core Done-write rule to its verdict."""

    def __init__(
        self,
        *,
        run_dod_verify: TypeRunDodVerifyCommand | None = None,
        cwd: str = "",
        timeout_seconds: float = DEFAULT_DOD_VERIFY_TIMEOUT_SECONDS,
        state_dir: str = "",
    ) -> None:
        self._state_dir = state_dir
        self._run_dod_verify = run_dod_verify or run_dod_verify_command
        self._cwd = cwd
        self._timeout_seconds = timeout_seconds

    async def decide(
        self, *, ticket_id: str, description: str
    ) -> ModelDoneWriteDecision:
        """Verdict for one Done write. Never raises on a verifier failure."""
        if not ticket_id.strip():
            return ModelDoneWriteDecision(
                allowed=False,
                reason=(
                    "no ticket id: a Done write needs the issue identifier so "
                    "its dod_verify receipt can be read (OMN-20368)."
                ),
            )
        result, exit_code, error = await self._run_dod_verify(
            ticket_id, self._cwd, self._timeout_seconds
        )
        if result is None:
            return ModelDoneWriteDecision(
                allowed=False,
                reason=(
                    f"dod_verify reached no output for {ticket_id} "
                    f"(exit_code={exit_code}): {error}"
                ),
            )
        gate = resolve_done_write_receipt_gate()
        verdict, why = gate.extract_dod_verify_verdict(result)
        if verdict is None:
            return ModelDoneWriteDecision(
                allowed=False,
                reason=f"dod_verify exit_code={exit_code}: {why}",
            )
        decision = gate.decide(
            ModelDoneWriteReceiptRequest(
                ticket_id=ticket_id, description=description, verdict=verdict
            )
        )
        if decision.allowed:
            return decision
        revision, note = await verifier_revision(self._cwd, self._timeout_seconds)
        path = write_refusal_verdict_file(
            gate,
            ticket_id=ticket_id,
            verdict=verdict,
            reason=decision.reason,
            revision=revision,
            revision_note=note,
            directory=resolve_state_dir(self._state_dir),
        )
        rev_text = (
            revision[:REVISION_REASON_CHARS]
            if revision != "unknown"
            else f"unknown ({note})"
        )
        prefix = f"{path.name if path else 'verdict file unwritten'} rev {rev_text}"
        if gate.verdict_is_all_verified(verdict):
            return decision.model_copy(
                update={"reason": prefix_reason(prefix, decision.reason)}
            )
        return decision.model_copy(
            update={
                "reason": lead_with_failing_check(
                    gate, verdict, decision.reason, prefix
                )
            }
        )

    async def enforce(
        self, *, ticket_id: str, description: str
    ) -> ModelDoneWriteDecision:
        """:meth:`decide`, raising :class:`DoneWriteRefusedError` on a refusal."""
        decision = await self.decide(ticket_id=ticket_id, description=description)
        if not decision.allowed:
            raise DoneWriteRefusedError(ticket_id, decision)
        return decision


__all__ = [
    "DEFAULT_DOD_VERIFY_TIMEOUT_SECONDS",
    "MAX_VERIFIER_ERROR_CHARS",
    "MAX_FAILING_OUTPUT_TAIL_CHARS",
    "bound_verifier_error",
    "DoneWriteReceiptGuard",
    "DoneWriteGateResolutionError",
    "resolve_done_write_receipt_gate",
    "DoneWriteRefusedError",
    "LINEAR_COMPLETED_STATE_TYPE",
    "LINEAR_DONE_STATE_NAME",
    "TypeRunDodVerifyCommand",
    "dod_verify_argv",
    "is_done_state",
    "materialised_product_clone",
    "process_registry_root",
    "product_clone_verifier_env",
    "reap_timed_out_process",
    "run_dod_verify_command",
]
