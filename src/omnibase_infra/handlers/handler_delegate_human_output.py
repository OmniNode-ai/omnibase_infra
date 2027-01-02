# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Render a delegate receipt for a person (OMN-20124).

``onex delegate`` used to print one 10 KB receipt JSON line on stdout and
nothing a person could read: the answer sat in a hidden run folder, and a
failure's reason sat inside the JSON. By default (or with ``--human``) the
output is now:

* success: the answer text on stdout, then one receipt-summary line on stderr
  (model, time, cost and savings; OMN-26620);
* failure: stdout empty, one line on stderr saying what failed and the fix, and
  a non-zero exit.

With ``--verbose`` or ``--json`` (``plain=False``) the summary also names the
run id and the full receipt, and a failure names the typed cause and reason.

With ``--json``, the receipt JSON line is unchanged for parsing programs,
and failures still have a plain stderr line. Pure functions only: they read the
serialized receipt and return text, so the same envelope the run-file writer
reads is the one rendered here.

.. versionadded:: OMN-20124
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

import click

from omnibase_infra.cli.delegate_pre_publish_failure import (
    pre_publish_failure_error,
    pre_publish_failure_from_receipt,
)
from omnibase_infra.cli.delegate_terminal_resolver import (
    DelegateTerminalUnresolvedError,
    resolve_delegate_terminal,
)
from omnibase_infra.cli.model_delegate_human_outcome import ModelDelegateHumanOutcome
from omnibase_infra.cli.model_delegate_terminal import ModelDelegateTerminal
from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.handlers.delegate_plain_failure import (
    plain_delegate_failure,
    redact_secret_spans,
    scrub_capture_file,
)
from omnibase_infra.models.delegation.model_delegate_human_output_request import (
    ModelDelegateHumanOutputRequest,
)

__all__ = [
    "ENVELOPE_META_KEY",
    "HandlerDelegateHumanOutput",
    "capture_diagnostics",
    "emit_for_person",
    "emit_result_only",
    "last_diagnostic_failure",
    "one_line",
    "redact_refusal_text",
    "render_delegate_outcome",
    "render_receipt_for_person",
    "replay_diagnostics",
    "result_only_failure",
    "run_receipt_path",
]

_MAX_REASON_CHARS = 400
_DELEGATE_WORKFLOW = "node_delegate_skill_orchestrator"


def one_line(text: str, *, limit: int = _MAX_REASON_CHARS) -> str:
    """Collapse ``text`` to one line, keeping the last non-empty line of a traceback."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    line = lines[-1] if lines[0].startswith("Traceback") else " ".join(lines)
    return line if len(line) <= limit else line[: limit - 3] + "..."


def _money(value: float | None) -> str:
    """Dollars; an amount under a cent keeps its digits, never ``$0.0000``."""
    if value is None:
        return "n/a"
    if value == 0:
        return "$0.00"
    sign, size = "-" if value < 0 else "", abs(value)
    if size >= 0.01:
        return f"{sign}${size:.4f}"
    digits = f"{size:.8f}".rstrip("0")
    if digits == "0.":
        return f"{sign}under $0.00000001"
    return f"{sign}${digits}"


def run_receipt_path(state_root: Path, run_id: str) -> Path:
    """Where the run's full receipt lives, the same path the run-file writer uses."""
    return (state_root / "runs" / run_id).resolve() / "receipt.json"


def _terminal_of(envelope: dict[str, object]) -> ModelDelegateTerminal | None:
    result = envelope.get("result")
    if not isinstance(result, dict):
        return None
    if "ModelDelegateSkill" in str(envelope.get("result_model") or ""):
        carriers: tuple[object, ...] = (result,)
    else:
        carriers = (result.get("terminal_payload"), result.get("handler_result"))
    for carrier in carriers:
        if carrier is None:
            continue
        try:
            return resolve_delegate_terminal(carrier)
        except DelegateTerminalUnresolvedError:
            continue
    return None


def _is_delegation(envelope: dict[str, object]) -> bool:
    result = envelope.get("result")
    if not isinstance(result, dict):
        return False
    model = str(envelope.get("result_model") or "")
    if "ModelDelegateSkill" in model:
        return True
    return "ModelReceiptRuntimeSummary" in model and _DELEGATE_WORKFLOW in str(
        result.get("workflow") or ""
    )


def _failure_text(
    envelope: dict[str, object], terminal: ModelDelegateTerminal | None
) -> str:
    """The cause and the reason, as one sentence fragment."""
    result = envelope.get("result")
    summary = result if isinstance(result, dict) else {}
    if terminal is not None:
        cause = (terminal.terminal_failure_cause or "").strip()
        reason = one_line(terminal.terminal_failure_reason or "")
        error = one_line(terminal.error_message or "")
        if error and error != reason:
            reason = f"{reason}; {error}" if reason else error
        if not reason:
            reason = one_line(
                " ".join(a.error_message for a in terminal.attempts if a.error_message)
            )
        refusal = terminal.budget_refusal
        if refusal is not None:
            reason = (f"{reason}; " if reason else "") + (
                f"`--timeout` {refusal.requested_timeout_seconds} "
                "(`requested_timeout_seconds`) exceeds the "
                f"{refusal.task_class_timeout_ceiling_seconds}s ceiling for task "
                f"type `{refusal.task_type}`; pass a `--timeout` of "
                f"{refusal.task_class_timeout_ceiling_seconds} or less, or omit it"
            )
        if cause and reason:
            return f"{cause}: {reason}"
        if cause or reason:
            return cause or reason
    if pre_publish_failure_from_receipt(envelope) is not None:
        return one_line(pre_publish_failure_error(envelope))
    error_type = str(summary.get("runtime_error_type") or "").strip()
    error = one_line(str(summary.get("error") or ""))
    if error_type and error and error_type not in error:
        return f"{error_type}: {error}"
    if error or error_type:
        return error or error_type
    return f"the run ended with status {envelope.get('status')}"


def render_delegate_outcome(
    envelope: dict[str, object], *, state_root: Path, plain: bool = False
) -> ModelDelegateHumanOutcome | None:
    """Render a delegate receipt for a person, or ``None`` if it is not a delegation.

    ``plain`` is the default terminal form: no run id, path or internal words.

    ``None`` tells the caller to fall back to the receipt JSON: a receipt this
    module does not recognise must never be swallowed.
    """
    if not _is_delegation(envelope):
        return None
    run_id = str(envelope.get("run_id") or "")
    receipt_path = run_receipt_path(state_root, run_id)
    terminal = _terminal_of(envelope)
    exit_code = envelope.get("exit_code")
    accepted = terminal.accepted_attempt if terminal is not None else None

    if terminal is not None and exit_code == 0 and accepted is not None:
        model = (accepted.model_id or terminal.model_name or "unknown model").strip()
        metrics = terminal.metrics
        duration = envelope.get("duration_ms")
        took = (
            f"{duration / 1000:.1f} s"
            if isinstance(duration, (int, float))
            else "time n/a"
        )
        # OMN-26620 Amendment 23 fixer f10, item 4: a saving that was not measured
        # is not said at all, never "saved n/a".
        # OMN-26688: a cost that was not measured is not said as an amount, and a
        # saving against it is not said either.
        if metrics is not None and metrics.cost_measured is False:
            cost, saved = "not known", None
        else:
            cost = _money(metrics.cost_usd if metrics else None)
            saved = metrics.cost_savings_usd if metrics else None
        line = f"onex delegate: model {model}, {took}, cost {cost}" + (
            f", saved {_money(saved)}" if saved is not None else ""
        )
        if not plain:
            line += f", run {run_id}, full receipt {receipt_path}"
        return ModelDelegateHumanOutcome(
            succeeded=True, stdout=terminal.response, stderr=(line,)
        )

    if plain:
        return ModelDelegateHumanOutcome(
            succeeded=False,
            stderr=(plain_delegate_failure(_failure_text(envelope, terminal)),),
        )
    return ModelDelegateHumanOutcome(
        succeeded=False,
        stderr=(
            f"onex delegate failed: {_failure_text(envelope, terminal)} "
            f"(run {run_id}; full receipt {receipt_path}; pass --json for the "
            "receipt as JSON)",
        ),
    )


#: A credential carried in the text: userinfo in a URL, a ``key=value`` pair whose
#: key names a secret, or key material.
_URL_USERINFO = re.compile(r"(?P<scheme>[A-Za-z][A-Za-z0-9+.-]*://)[^/\s@]+@")


_SECRET_PAIR = re.compile(
    r"(?P<key>(?:pass(?:word|wd)?|secret|(?:api[_-]?|access[_-]?|auth[_-]?)?"
    r"(?:key|token))\s*=\s*)(?P<value>[^\s,;]+)",
    re.IGNORECASE,
)


_KEY_MATERIAL = re.compile(
    r"-----BEGIN[^-]*-----.*?(?:-----END[^-]*-----|$)", re.DOTALL
)


_REFUSAL_TEXT_LIMIT = 2000


#: How omnimarket's damaged-settings sentence opens (SETTINGS_UNREADABLE_START there).
_SETTINGS_UNREADABLE = "onex could not read its settings file"


def redact_refusal_text(text: str) -> str:
    """Remove credentials from a refusal's text and keep every word of the cause.

    :func:`~omnibase_infra.utils.util_error_sanitization.sanitize_error_string`
    withholds a whole message when it contains any of a list of words, and one of
    them is ``token``: the refusal ``--caller-lane 'two words' is not a lane
    token`` came out as ``[REDACTED - potentially sensitive data]``, which is the
    bare, unactionable receipt this module exists to remove. A refusal's message
    is the flag and the rule it broke, so the credentials are taken out of it and
    the rest is kept.
    """
    from omnibase_infra.utils.util_dlq_credential_redaction import (
        redact_credential_value_patterns,
    )

    text = redact_credential_value_patterns(text, "[REDACTED]")
    text = _KEY_MATERIAL.sub("[REDACTED key material]", text)
    text = _URL_USERINFO.sub(r"\g<scheme>[REDACTED]@", text)
    text = _SECRET_PAIR.sub(r"\g<key>[REDACTED]", text)
    if len(text) > _REFUSAL_TEXT_LIMIT:
        return text[:_REFUSAL_TEXT_LIMIT] + "... [truncated]"
    return text


#: Receipt classes the CLI writes when no terminal arrived. They name no cause.
_GENERIC_RECEIPT_CLASSES = frozenset({"in_flight", "failed"})


@contextmanager
def capture_diagnostics(
    log_path: Path | None, *, descriptors: tuple[int, ...] = (1, 2)
) -> Iterator[None]:
    """Send everything this process writes to stdout and stderr to ``log_path``.

    ``descriptors`` names the streams held back: ``(2,)`` leaves stdout alone, for
    ``--json``, whose stdout is the receipt a program reads (OMN-26620 Amendment
    23, item 11).

    ``--result-only`` (OMN-21088) must leave the caller exactly one thing on
    each stream, and the lines it suppresses come from everywhere: ``click.echo``,
    ``logging``'s last-resort handler, ``warnings``, a library writing to
    ``sys.stderr`` and a native library writing to file descriptor 2. So both
    layers are redirected: the Python streams and the descriptors under them.
    Both are restored on the way out, before the caller's own line is written.
    ``None`` discards the output (no run directory could be made for it).
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except (OSError, ValueError):
            pass
    with open(
        log_path if log_path is not None else os.devnull,
        "a",
        encoding="utf-8",
        errors="replace",
        buffering=1,
    ) as sink:
        saved_streams = (sys.stdout, sys.stderr)
        saved_descriptors: list[tuple[int, int]] = []
        try:
            for descriptor in descriptors:
                try:
                    saved_descriptors.append((descriptor, os.dup(descriptor)))
                except OSError:
                    continue
            for descriptor, _saved in saved_descriptors:
                os.dup2(sink.fileno(), descriptor)
            if 1 in descriptors:
                sys.stdout = sink
            if 2 in descriptors:
                sys.stderr = sink
            yield
        finally:
            try:
                sink.flush()
            except (OSError, ValueError):
                pass
            sys.stdout, sys.stderr = saved_streams
            for descriptor, saved in saved_descriptors:
                os.dup2(saved, descriptor)
                os.close(saved)
    # Amended 2026-12-06 (OMN-26620 Amendment 23, review fix 5): the log a run
    # leaves behind holds no key a provider echoed; the rest stays as written.
    if log_path is not None:
        with suppress(OSError):
            scrub_capture_file(log_path, redact=redact_secret_spans)


def replay_diagnostics(log_path: Path | None) -> None:
    """Write what ``capture_diagnostics`` held back to stderr, keys cut out.

    Amended 2026-12-06 (OMN-26620 Amendment 23, review fix 5): ``--verbose``
    replayed a provider's raw text, key and all; every key shape is cut out and
    the rest is written as it was.
    """
    if log_path is None or not log_path.is_file():
        return
    held = redact_secret_spans(log_path.read_text(encoding="utf-8", errors="replace"))
    if held:
        sys.stderr.write(held)
        sys.stderr.flush()


def last_diagnostic_failure(log_path: Path | None) -> str:
    """The last failure sentence the suppressed diagnostics hold, or ``""``.

    Amended 2026-12-06 (OMN-26620 Amendment 23, review fix 4): bytes that are
    not UTF-8 are read as replacement characters, as ``replay_diagnostics``
    reads them, so a provider's bad byte cannot turn a failure into a crash.
    """
    if log_path is None or not log_path.is_file():
        return ""
    prefixes = ("onex delegate failed:", "receipt mode:", "onex delegate:")
    held = log_path.read_text(encoding="utf-8", errors="replace")
    for line in reversed(held.splitlines()):
        for prefix in prefixes:
            if line.startswith(prefix):
                return redact_secret_spans(line[len(prefix) :].strip())
    return ""


def result_only_failure(
    run_dir: Path | None,
    *,
    exit_code: int,
    detail: str,
    default_cause: str = "delegate_failed",
) -> str:
    """The one stderr line for a run that did not answer (OMN-21088).

    ``Error: <terminal cause>: <error_message> (receipt: <abs path>)``. The cause
    and message come from the run's ``receipt.json``, which every ending of this
    command writes; ``detail`` is what the failure itself said and stands in for
    a receipt field that is empty. Everything is folded to one line and has its
    credentials removed.
    """
    receipt_path = run_dir / "receipt.json" if run_dir is not None else None
    receipt: dict[str, object] = {}
    if receipt_path is not None and receipt_path.is_file():
        try:
            loaded = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            loaded = None
        if isinstance(loaded, dict):
            receipt = loaded
    refusal = receipt.get("refusal")
    stage = refusal.get("stage") if isinstance(refusal, dict) else None
    causes = [
        receipt.get("terminal_failure_cause"),
        stage,
        receipt.get("terminal_class"),
    ]
    messages = [
        # A refusal's failure_reason is its message plus the remedy; the line
        # carries the message, and the remedy stays in the receipt.
        refusal.get("message") if isinstance(refusal, dict) else None,
        receipt.get("failure_reason"),
        receipt.get("terminal_failure_reason"),
        detail,
    ]
    if receipt.get("terminal_class") in _GENERIC_RECEIPT_CLASSES:
        # A provisional or settled-by-the-CLI receipt says only that no terminal
        # arrived; what the failure itself said is the better line.
        causes.insert(0, default_cause if default_cause != "delegate_failed" else None)
        messages.insert(0, detail)
    cause = next(
        (str(c).strip() for c in causes if isinstance(c, str) and c.strip()),
        default_cause,
    )
    message = next(
        (one_line(m) for m in messages if isinstance(m, str) and one_line(m)),
        f"onex delegate exited with {exit_code}",
    )
    where = (
        f"(receipt: {receipt_path.resolve()})"
        if receipt_path is not None and receipt_path.is_file()
        else "(receipt: none written)"
    )
    return f"Error: {cause}: {redact_refusal_text(message)} {where}"


def emit_result_only(
    run_dir: Path | None,
    *,
    exit_code: int,
    detail: str,
    default_cause: str = "delegate_failed",
) -> int:
    """Write the caller's one output and return the exit code (OMN-21088).

    Success is ``result.txt`` (``result.response``) on stdout and nothing on
    stderr; anything else is one ``Error:`` line on stderr and nothing on stdout.
    The streams are the restored, real ones: this runs after the capture closes.
    """
    if exit_code == 0:
        result_path = run_dir / "result.txt" if run_dir is not None else None
        response = (
            result_path.read_bytes().decode("utf-8")
            if result_path is not None and result_path.is_file()
            else ""
        )
        if response:
            buffer = getattr(sys.stdout, "buffer", None)
            if buffer is not None:
                sys.stdout.flush()
                buffer.write(response.encode("utf-8"))
                buffer.flush()
            else:
                sys.stdout.write(response)
                sys.stdout.flush()
            return 0
        failure = result_only_failure(
            run_dir,
            exit_code=exit_code,
            detail="the run produced no answer",
            default_cause="empty_response",
        )
        exit_code = 1
    else:
        failure = result_only_failure(
            run_dir, exit_code=exit_code, detail=detail, default_cause=default_cause
        )
    click.echo(failure, err=True)
    return exit_code


#: Where the renderer leaves the receipt for the default form to say (OMN-26620).
ENVELOPE_META_KEY = "omnibase_infra.delegate.envelope"


#: A refusal that says one of these is not in words a person can act on.
_HANDED_BACK_WORDS = ("returned_to_caller", "do the task in this session", "tenant")


def emit_for_person(
    run_dir: Path | None,
    *,
    exit_code: int,
    detail: str,
    default_cause: str = "delegate_failed",
    envelope: object = None,
    refused: bool = False,
) -> int:
    """The default form: the answer then one line, or one plain failure line.

    ``envelope`` is the receipt the run rendered. A run refused before dispatch
    keeps the refusal's own message, which already says what to do.
    """
    outcome = (
        render_delegate_outcome(envelope, state_root=run_dir.parent.parent, plain=True)
        if run_dir is not None and isinstance(envelope, dict)
        else None
    )
    if outcome is not None and outcome.succeeded == (exit_code == 0):
        if outcome.stdout:
            click.echo(outcome.stdout)
            sys.stdout.flush()
        for line in outcome.stderr:
            click.echo(line, err=True)
        return exit_code
    if exit_code == 0:
        if isinstance(envelope, dict):
            # Not a delegation receipt: show it rather than drop it.
            click.echo(json.dumps(envelope))
            return 0
        # No receipt in memory: the answer is in result.txt, never only the log.
        path = run_dir / "result.txt" if run_dir is not None else None
        if path is not None and path.is_file():
            answer = path.read_text(encoding="utf-8")
            if answer:
                click.echo(answer.removesuffix("\n"))
                return 0
        click.echo(
            "onex delegate finished with no answer to show. Run it again with "
            "--verbose to see its output.",
            err=True,
        )
        return 0
    if default_cause == "interrupted" or exit_code > 128:
        click.echo("onex delegate was interrupted before a model answered.", err=True)
        return exit_code
    if refused and detail:
        said = redact_refusal_text(detail)
        if any(word in said for word in _HANDED_BACK_WORDS):
            said = plain_delegate_failure(said)
        elif not said.startswith(_SETTINGS_UNREADABLE):
            # OMN-26620 Amendment 23 fixer f10, item 6: a damaged settings file is
            # said as onex models list and onex secret list say it, with no prefix.
            said = f"Error: {said}"
        click.echo(said, err=True)
        return exit_code
    failure = result_only_failure(
        run_dir, exit_code=exit_code, detail=detail, default_cause=default_cause
    ).removeprefix("Error: ")
    click.echo(plain_delegate_failure(failure.split(" (receipt: ", 1)[0]), err=True)
    return exit_code


def render_receipt_for_person(
    receipt: object,
    *,
    state_root: Path,
    json_output: bool = False,
    result_only: bool = False,
) -> bool:
    """Print the default, human form of one receipt and say whether it succeeded (OMN-20124).

    The answer goes to stdout, the one-line summary or failure line to stderr.
    JSON mode still prints a plain failure before the full receipt.
    A receipt that is not a delegation is printed as JSON rather than dropped.
    ``result_only`` (OMN-21088) prints no answer here: the command prints it from
    ``result.txt`` once the run's diagnostics are closed, so only the success
    verdict is taken from this renderer.
    """
    dump = getattr(receipt, "model_dump", None)
    dump_json = getattr(receipt, "model_dump_json", None)
    if not callable(dump_json):
        raise ValueError("delegate receipt is not a serializable typed result")
    envelope = dump(mode="json") if callable(dump) else None
    context = click.get_current_context(silent=True)
    if context is not None:
        context.meta[ENVELOPE_META_KEY] = envelope
    outcome = (
        render_delegate_outcome(envelope, state_root=state_root)
        if isinstance(envelope, dict)
        else None
    )
    if outcome is None:
        if not result_only:
            click.echo(dump_json())
        return True
    if not json_output or not outcome.succeeded:
        for line in outcome.stderr:
            click.echo(line, err=True)
    if result_only:
        return outcome.succeeded
    if json_output:
        click.echo(dump_json())
    elif outcome.stdout:
        click.echo(outcome.stdout)
    return outcome.succeeded


class HandlerDelegateHumanOutput:
    """The contract-bound entry: one receipt in, what a person reads out."""

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.EFFECT

    @staticmethod
    def handle(
        request: ModelDelegateHumanOutputRequest,
    ) -> ModelDelegateHumanOutcome | None:
        return render_delegate_outcome(
            request.envelope, state_root=request.state_root, plain=request.plain
        )
