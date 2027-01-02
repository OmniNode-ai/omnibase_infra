# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-20150: a developer machine's lab bus principal is issued with no operator step.

Covers the issuer's refusals, what it grants, what it records, and the two
declared files the onboarding script reads. The broker is a fake: no network,
no Docker.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import socket
import stat
import subprocess
import tempfile
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from http import HTTPStatus
from http.client import HTTPResponse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from scripts import lab_principal_issuer as lpi

REPO_ROOT = Path(__file__).resolve().parents[2]
GRANTS = REPO_ROOT / "deploy" / "lab" / "developer-principal-grants.yaml"
DERIVED = REPO_ROOT / "deploy" / "lab" / "developer-principal-derived-grants.json"
LOGIN = "dev.person@omninode.ai"
UNIX_ONLY = pytest.mark.skipif(
    not hasattr(socket, "SO_PEERCRED"), reason="SO_PEERCRED is Linux-only"
)


class FakeBroker(lpi.Broker):
    def __init__(self) -> None:
        self.users: dict[str, str] = {}
        self.acl_argvs: list[list[str]] = []
        self.set_calls: list[tuple[str, bool]] = []
        self.topic_calls: list[str] = []

    def user_exists(self, name: str) -> bool:
        return name in self.users

    def set_user(self, name: str, password: str, *, exists: bool) -> None:
        self.set_calls.append((name, exists))
        self.users[name] = password

    def grant(self, principal: str, grant: lpi.Grant) -> None:
        assert not grant.templated
        if grant.create_topic:
            assert grant.name in self.topic_calls
        self.acl_argvs.append(
            [principal, grant.resource, grant.name, grant.pattern, *grant.operations]
        )

    def ensure_topic(self, name: str) -> None:
        self.topic_calls.append(name)


@pytest.fixture
def declaration() -> lpi.Declaration:
    return lpi.load_declaration(GRANTS)


@pytest.fixture
def broker() -> FakeBroker:
    return FakeBroker()


@pytest.fixture
def ledger_path(tmp_path: Path) -> Path:
    return tmp_path / "issuances.jsonl"


@pytest.fixture
def issuer(
    declaration: lpi.Declaration, broker: FakeBroker, ledger_path: Path
) -> lpi.Issuer:
    return lpi.Issuer(declaration, broker, lpi.Ledger(ledger_path))


@pytest.fixture
def apply_broker(broker: FakeBroker, monkeypatch: pytest.MonkeyPatch) -> FakeBroker:
    monkeypatch.setenv("RPK_USER", "su")
    monkeypatch.setenv("RPK_PASS", "su-pass")
    monkeypatch.setenv("RPK_ADMIN_HOSTS", "admin:9644")

    def configured_broker(config: lpi.BrokerConfig) -> FakeBroker:
        assert config == lpi.BrokerConfig("http://admin:9644", "su", "su-pass")
        return broker

    monkeypatch.setattr(lpi, "Broker", configured_broker)
    return broker


def _grant_file(tmp_path: Path, grants: list[dict[str, object]]) -> Path:
    doc = yaml.safe_load(GRANTS.read_text())
    shutil.copy(
        GRANTS.parent / doc["machine_grants_from"],
        tmp_path / doc["machine_grants_from"],
    )
    del doc["grants_from"]
    del doc["principal_grants_from"]
    del doc["read_only_withholds"]
    doc["grants"] = grants
    path = tmp_path / "grants.yaml"
    path.write_text(yaml.safe_dump(doc))
    return path


# --- the declaration ------------------------------------------------------


def test_the_issuer_takes_its_grants_from_the_derived_file_not_the_policy_file() -> (
    None
):
    doc = yaml.safe_load(GRANTS.read_text())
    assert "grants" not in doc
    assert doc["grants_from"] == DERIVED.name
    declaration = lpi.load_declaration(GRANTS)
    derived = json.loads(DERIVED.read_text())["grants"]
    assert {
        (g.resource, g.name, g.pattern, op)
        for g in declaration.grants
        for op in g.operations
    } == {
        (
            r["resource_type"].lower(),
            r["resource"],
            r["pattern"].lower(),
            r["operation"].lower(),
        )
        for r in derived
    }
    templated = [g for g in declaration.grants if g.templated]
    # The ledger writer topic is written by its principal; the compaction replies are
    # read by theirs (OMN-22103). A topic the principal owns is created for it either way,
    # since the broker does not auto-create topics.
    assert [(g.name, g.create_topic) for g in templated] == [
        (
            "onex.cmd.omniintelligence.context-compaction-package-for-{principal}.v1",
            True,
        ),
        ("onex.cmd.omnimarket.work-ledger-append-from-{principal}.v1", True),
        ("onex.evt.omnimarket.context-compaction-fallback-for-{principal}.v1", True),
        ("onex.evt.omnimarket.context-compaction-prepared-for-{principal}.v1", True),
    ]
    assert declaration.digest != hashlib.sha256(GRANTS.read_bytes()).hexdigest()


def test_a_policy_file_cannot_carry_typed_grants_beside_the_derived_ones(
    tmp_path: Path,
) -> None:
    shutil.copy(DERIVED, tmp_path / DERIVED.name)
    doc = yaml.safe_load(GRANTS.read_text())
    doc["grants"] = [
        {
            "resource": "topic",
            "name": "typed.v1",
            "pattern": "literal",
            "operations": ["read"],
        }
    ]
    path = tmp_path / "grants.yaml"
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(lpi.DeclarationError, match="exclusive"):
        lpi.load_declaration(path)


@pytest.mark.parametrize(
    "row",
    [
        {
            "resource_type": "GROUP",
            "resource": "*",
            "operation": "READ",
            "pattern": "LITERAL",
        },
        {
            "resource_type": "GROUP",
            "resource": "short.",
            "operation": "READ",
            "pattern": "PREFIXED",
        },
        {
            "resource_type": "TOPIC",
            "resource": "x.v1",
            "operation": "CREATE",
            "pattern": "LITERAL",
        },
    ],
)
def test_a_derived_row_is_held_to_the_issuers_rules(
    tmp_path: Path, row: dict[str, str]
) -> None:
    derived = {"principal": "{principal}", "grants": [{"broker": "dev", **row}]}
    (tmp_path / DERIVED.name).write_text(json.dumps(derived))
    path = tmp_path / "grants.yaml"
    path.write_text(GRANTS.read_text())
    with pytest.raises(lpi.DeclarationError):
        lpi.load_declaration(path)


def test_a_derived_row_for_another_broker_is_refused(tmp_path: Path) -> None:
    row = {
        "broker": "cloud",
        "resource_type": "TOPIC",
        "resource": "x.v1",
        "operation": "READ",
        "pattern": "LITERAL",
    }
    (tmp_path / DERIVED.name).write_text(
        json.dumps({"principal": "{principal}", "grants": [row]})
    )
    path = tmp_path / "grants.yaml"
    path.write_text(GRANTS.read_text())
    with pytest.raises(lpi.DeclarationError, match="not lane dev"):
        lpi.load_declaration(path)


def test_the_checked_in_grant_file_is_valid(declaration: lpi.Declaration) -> None:
    assert declaration.lane == "dev"
    names = {(g.resource, g.name) for g in declaration.grants}
    assert ("topic", "onex.cmd.omnimarket.delegate-skill.v1") in names
    assert all(
        set(g.operations) <= {"read", "write", "describe"} for g in declaration.grants
    )


def test_only_the_commands_and_the_delegate_terminals_are_writable(
    declaration: lpi.Declaration,
) -> None:
    # A machine that runs a harness task publishes the terminal event itself, so it
    # holds write on the two delegate-skill terminals. The ledger write path
    # (OMN-20275) adds write on its append command only: the ledger host's serve
    # process alone writes the append terminals. Literal names, no prefix or
    # wildcard grant. The memory lifecycle proof (OMN-21045) adds write on the
    # expire-memory command only. The pr-polish proof (OMN-21034) adds write on the
    # start command only: the lab runtime writes the two result topics. The morning
    # ground-state run (OMN-20673) adds write on its start command, its two terminals (as
    # for the delegate terminals) and the delegation request.
    # The morning friction sweep caller (OMN-21400) adds write on its start command only: the
    # lab runtime writes the two terminals. The same holds for the omnimarket sweep's start
    # command and terminals.
    # The DoD closeout proof (OMN-21048) adds write on the decide command only.
    # The work-ledger query path (OMN-21339) adds write on the query request only:
    # the lab runtime writes the completed terminal.
    # The laptop lane mirror (OMN-19983) adds write on the delegation topic set it
    # republishes onto the lab lane, which reads none of them.
    # The Claude Code hook edge (OMN-17427) adds write on the 29 `onex.evt.omniclaude.*`
    # hook topics the operator's hook principal holds, and on no command topic.
    # The compaction receipt-mode client (OMN-21099) adds write on its request topic only.
    # The machine profile (OMN-21622) adds write on the twelve work-ledger row events the
    # hook-emit drainer publishes and on credential registration, and on no command topic.
    # The landing decision chain (OMN-23395) adds write on the decision node's command topic and
    # its success terminal, which the chain tests serve themselves; the failure terminal is
    # granted too (OMN-23459), so the principal may publish the node's decision or error.
    # The lane ticket mint (OMN-23410) adds write on the ticket node's command topic only; the
    # principal cannot write either terminal.
    # The floor projection snapshots (OMN-23402) add write on the two snapshot topics the
    # owner map publisher and the overlay store fleet reader publish.
    # The floor task ticket mint (OMN-23471) adds write on the ticket node's command topic
    # only; the principal cannot write its completed terminal.
    # The landing snapshot record (OMN-23458) adds write on the record topic the snapshot step
    # publishes and on its failure terminal, which no test process consumes; the principal
    # holds no read on the failure terminal.
    # The lane work worker lane (OMN-27556) adds write on the orchestrator's ingress topic only;
    # the principal cannot write its three result topics.
    writable = [g for g in declaration.grants if "write" in g.operations]
    hook_edge = {g.name for g in writable if g.name.startswith("onex.evt.omniclaude.")}
    assert len(hook_edge) == 29
    assert "onex.evt.omniclaude.hook-event.v1" in hook_edge
    machine = {
        g.name
        for g in writable
        if g.name.startswith("onex.evt.omnimarket.work-ledger-")
        or g.name == "onex.evt.omnimarket.credential-registered.v1"
    }
    assert machine == set()
    machine_grants = declaration.machine_grants
    assert len(machine_grants) == 14
    assert all(g.operations == ("describe", "write") for g in machine_grants)
    assert not {g.name for g in machine_grants} & {g.name for g in writable}
    assert all(
        g.operations == ("describe", "write") for g in writable if g.name in machine
    )
    assert {g.name for g in writable} - hook_edge - machine == {
        "onex.cmd.omnimarket.delegate-skill.v1",
        "onex.evt.omnimarket.delegate-skill-completed.v1",
        "onex.evt.omnimarket.delegate-skill-failed.v1",
        "onex.cmd.omnimarket.work-ledger-append-from-{principal}.v1",
        "onex.cmd.omnimarket.pr-handoff-requested.v1",
        "onex.cmd.omnimarket.github-repo-gateway-read-requested.v1",
        "onex.cmd.omnimemory.expire-memory.v1",
        "onex.cmd.omnimarket.pr-polish-start.v1",
        "onex.cmd.omnimarket.morning-ground-state-start.v1",
        "onex.cmd.omnibase-internal.morning-friction-sweep.v1",
        "onex.cmd.omnimarket.morning-friction-sweep-start.v1",
        "onex.evt.omnimarket.morning-ground-state-completed.v1",
        "onex.evt.omnimarket.morning-ground-state-failed.v1",
        "onex.cmd.omnibase-infra.delegation-request.v1",
        "onex.cmd.omnimarket.dod-closeout-sweep-decide-requested.v1",
        "onex.cmd.omnimarket.work-ledger-query-requested.v1",
        "onex.cmd.omnimarket.work-ledger-point-query-requested.v1",
        "onex.evt.omnibase-infra.delegation-completed.v1",
        # The port gate broker round trip publishes its own gate record (OMN-27592).
        "onex.evt.omnimarket.quality-gate-record.v1",
        "onex.evt.omnibase-infra.delegation-failed.v1",
        "onex.evt.omniintelligence.llm-call-completed.v1",
        "onex.cmd.omniintelligence.context-compaction-requested.v1",
        "onex.cmd.omnimarket.pr-landing-decision-requested.v1",
        "onex.evt.omnimarket.pr-landing-decision-completed.v1",
        "onex.evt.omnimarket.pr-landing-decision-failed.v1",
        "onex.cmd.omnimarket.linear-ticket-write-requested.v1",
        "onex.cmd.omnimarket.floor-task-ticket-mint-requested.v1",
        "onex.snapshot.projection.floor-owner-map.v1",
        "onex.snapshot.projection.floor-overlay-store-fleet.v1",
        "onex.evt.omnimarket.pr-landing-tick-facts-recorded.v1",
        "onex.evt.omnimarket.pr-landing-snapshot-failed.v1",
        "onex.evt.omnimarket.pr-landing-tick-compared.v1",
        "onex.evt.omnimarket.pr-landing-tick-compare-failed.v1",
        "onex.evt.omnimarket.host-job-claim-run-completed.v1",
        "onex.cmd.omnimarket.lane-work-event.v1",
    }
    assert all(g.resource == "topic" and g.pattern == "literal" for g in writable)


def test_scm_read_caller_reads_the_gateway_terminal_and_never_its_serve_group(
    declaration: lpi.Declaration,
) -> None:
    # OMN-21000: `onex scm job-log` (and every gateway read verb) publishes the
    # gateway read command and reads the one completed terminal under its own
    # per-call group. Without these three grants the dev broker refused the
    # terminal subscribe with TopicAuthorizationFailedError.
    grants = {g.name: g for g in declaration.grants}
    command = grants["onex.cmd.omnimarket.github-repo-gateway-read-requested.v1"]
    assert (command.resource, command.pattern) == ("topic", "literal")
    assert set(command.operations) == {"write", "describe"}
    terminal = grants["onex.evt.omnimarket.github-repo-gateway-read-completed.v1"]
    assert (terminal.resource, terminal.pattern) == ("topic", "literal")
    assert set(terminal.operations) == {"read", "describe"}

    prefix = "local.omnimarket.scm_command_client.consume.v1."
    caller = grants[prefix]
    assert (caller.resource, caller.pattern) == ("group", "prefixed")
    assert set(caller.operations) == {"read", "describe"}
    # The bus client consumes as <group>.__t.<topic>; the per-call group adds a
    # 12-hex suffix to the derived caller group.
    assert (
        f"{prefix}0123456789ab.__t.onex.evt.omnimarket."
        "github-repo-gateway-read-completed.v1"
    ).startswith(caller.name)
    for version in ("1.0.0", "1.1.0", "1.2.0"):
        serve = f"local.omnimarket.node_github_repo_gateway_effect.consume.{version}"
        assert not serve.startswith(caller.name)

    # The write node mutates GitHub; a developer principal holds none of it.
    assert not any("github-repo-write" in g.name for g in declaration.grants)


def test_handoff_caller_can_read_replies_without_writing_them(
    declaration: lpi.Declaration,
) -> None:
    grants = {g.name: g for g in declaration.grants}
    command = grants["onex.cmd.omnimarket.pr-handoff-requested.v1"]
    assert command.resource == "topic"
    assert command.pattern == "literal"
    assert set(command.operations) == {"write", "describe"}
    for event in ("accepted", "handed-off", "failed"):
        reply = grants[f"onex.evt.omnimarket.pr-handoff-{event}.v1"]
        assert reply.resource == "topic"
        assert reply.pattern == "literal"
        assert set(reply.operations) == {"read", "describe"}


def test_handoff_caller_group_cannot_join_runtime_groups(
    declaration: lpi.Declaration,
) -> None:
    prefix = "pr-handoff-request."
    caller = next(g for g in declaration.grants if g.name == prefix)
    assert caller.resource == "group"
    assert caller.pattern == "prefixed"
    assert set(caller.operations) == {"read", "describe"}
    assert f"{prefix}0123456789ab".startswith(caller.name)
    for node in ("node_pr_handoff_orchestrator", "node_pr_handoff_ledger_effect"):
        assert not f"local.omnimarket.{node}.consume.v1".startswith(caller.name)


def test_ledger_append_caller_group_cannot_join_the_serve_group(
    declaration: lpi.Declaration,
) -> None:
    # OMN-20275: a developer principal reads the append terminals under its own
    # caller group prefix. The ledger host's serve group must not start with any
    # prefix a developer may read under, or a developer could take its commands.
    serve_group = "local.omnimarket.node_work_ledger_append_effect.consume.v1"
    readable_prefixes = [
        g.name
        for g in declaration.grants
        if g.resource == "group" and g.pattern == "prefixed" and "read" in g.operations
    ]
    assert "local.omnimarket.work_ledger_append_client.consume.v1." in readable_prefixes
    assert not any(serve_group.startswith(prefix) for prefix in readable_prefixes)
    terminals = {
        g.name: set(g.operations)
        for g in declaration.grants
        if g.name.startswith("onex.evt.omnimarket.work-ledger-append-")
    }
    assert terminals == {
        "onex.evt.omnimarket.work-ledger-append-completed.v1": {"read", "describe"},
        "onex.evt.omnimarket.work-ledger-append-failed.v1": {"read", "describe"},
    }


@pytest.mark.parametrize(
    ("overrides", "refusal"),
    [
        ({"pattern": "prefixed"}, "literal topic"),
        ({"resource": "group"}, "literal topic"),
        ({"name": "t-{principal}-{principal}"}, "exactly once"),
        ({"name": "t-{login}"}, "only the"),
        ({"name": "t-{principal}-{login}"}, "only the"),
        ({"name": "t-{principal"}, "only the"),
        ({"name": "t-principal}"}, "only the"),
        ({"name": "t", "create_topic": True}, "only on templated"),
        ({"name": "t", "create_topic": False}, "only on templated"),
        ({"create_topic": "true"}, "must be a bool"),
        ({"create_topic": 1}, "must be a bool"),
    ],
)
def test_invalid_writer_topic_templates_are_refused(
    tmp_path: Path, overrides: dict[str, object], refusal: str
) -> None:
    grant = {
        "resource": "topic",
        "name": "t-{principal}",
        "pattern": "literal",
        "operations": ["write", "describe"],
        **overrides,
    }
    with pytest.raises(lpi.DeclarationError, match=refusal):
        lpi.load_declaration(_grant_file(tmp_path, [grant]))


def test_a_template_without_topic_creation_defaults_to_false(tmp_path: Path) -> None:
    grant = lpi.load_declaration(
        _grant_file(
            tmp_path,
            [
                {
                    "resource": "topic",
                    "name": "t-{principal}",
                    "pattern": "literal",
                    "operations": ["write"],
                }
            ],
        )
    ).grants[0]
    assert grant.templated and not grant.create_topic
    resolved = grant.for_principal("dev-a-b")
    assert resolved.name == "t-dev-a-b"
    assert not resolved.templated and not resolved.create_topic


@pytest.mark.parametrize(
    ("grant", "refusal"),
    [
        (
            {
                "resource": "topic",
                "name": "*",
                "pattern": "literal",
                "operations": ["read"],
            },
            "describe only",
        ),
        (
            {
                "resource": "group",
                "name": "local.",
                "pattern": "prefixed",
                "operations": ["read"],
            },
            "at least",
        ),
        (
            {
                "resource": "topic",
                "name": "t",
                "pattern": "literal",
                "operations": ["alter"],
            },
            "subset",
        ),
        (
            {
                "resource": "cluster",
                "name": "k",
                "pattern": "literal",
                "operations": ["describe"],
            },
            "resource",
        ),
        (
            {
                "resource": "topic",
                "name": "*",
                "pattern": "prefixed",
                "operations": ["describe"],
            },
            "literal",
        ),
    ],
)
def test_a_grant_broader_than_the_rules_is_refused(
    tmp_path: Path, grant: dict[str, object], refusal: str
) -> None:
    path = _grant_file(tmp_path, [grant])
    with pytest.raises(lpi.DeclarationError, match=refusal):
        lpi.load_declaration(path)


def test_check_command_validates_the_repo_file(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert lpi.main(["check", "--grants", str(GRANTS)]) == 0
    assert "grants for lane dev" in capsys.readouterr().out


# --- naming ---------------------------------------------------------------


def test_principal_is_named_from_login_and_device(declaration: lpi.Declaration) -> None:
    assert (
        lpi.principal_name(declaration, LOGIN, "Jakes-MacBook Pro")
        == "dev-dev-person-jakes-macbook-pro"
    )


def test_a_long_name_is_capped_and_stays_unique(declaration: lpi.Declaration) -> None:
    a = lpi.principal_name(declaration, LOGIN, "x" * 80 + "a")
    b = lpi.principal_name(declaration, LOGIN, "x" * 80 + "b")
    assert len(a) <= lpi.PRINCIPAL_MAX_LEN and len(b) <= lpi.PRINCIPAL_MAX_LEN
    assert a != b
    assert re.fullmatch(r"[a-z0-9-]+", a)


# --- issuance -------------------------------------------------------------


def test_a_request_without_a_tailnet_user_is_refused(
    issuer: lpi.Issuer, broker: FakeBroker
) -> None:
    with pytest.raises(lpi.IssuerError) as exc:
        issuer.issue(None, {"lane": "dev", "device": "mac"})
    assert exc.value.status is HTTPStatus.FORBIDDEN
    assert broker.users == {}


def test_another_lane_is_refused(issuer: lpi.Issuer) -> None:
    with pytest.raises(lpi.IssuerError) as exc:
        issuer.issue(LOGIN, {"lane": "stability-test", "device": "mac"})
    assert exc.value.status is HTTPStatus.BAD_REQUEST


def test_a_login_outside_the_allowed_domains_is_refused(
    tmp_path: Path, broker: FakeBroker, ledger_path: Path
) -> None:
    doc = yaml.safe_load(GRANTS.read_text())
    doc["allowed_login_domains"] = ["omninode.ai"]
    shutil.copy(
        GRANTS.parent / doc["machine_grants_from"],
        tmp_path / doc["machine_grants_from"],
    )
    shutil.copy(DERIVED, tmp_path / DERIVED.name)
    for source in doc["principal_grants_from"].values():
        shutil.copy(GRANTS.parent / source, tmp_path / source)
    path = tmp_path / "grants.yaml"
    path.write_text(yaml.safe_dump(doc))
    issuer = lpi.Issuer(lpi.load_declaration(path), broker, lpi.Ledger(ledger_path))
    with pytest.raises(lpi.IssuerError) as exc:
        issuer.issue("someone@example.com", {"lane": "dev", "device": "mac"})
    assert exc.value.status is HTTPStatus.FORBIDDEN
    assert issuer.issue(LOGIN, {"lane": "dev", "device": "mac"})["action"] == "created"


def test_issuance_creates_the_user_applies_every_declared_grant_and_records_it(
    issuer: lpi.Issuer,
    broker: FakeBroker,
    declaration: lpi.Declaration,
    ledger_path: Path,
) -> None:
    answer = issuer.issue(LOGIN, {"lane": "dev", "device": "Jakes-MBP"})
    principal = answer["principal"]
    assert answer["action"] == "created"
    assert answer["mechanism"] == "SCRAM-SHA-256"
    assert broker.users[principal] == answer["password"]
    assert len(answer["password"]) >= 40
    assert [argv[0] for argv in broker.acl_argvs] == [principal] * len(
        declaration.grants
    )
    assert broker.topic_calls == [
        g.for_principal(principal).name for g in declaration.grants if g.create_topic
    ]
    assert f"onex.cmd.omnimarket.work-ledger-append-from-{principal}.v1" in (
        broker.topic_calls
    )
    assert broker.acl_argvs == [
        [principal, g.resource, g.name, g.pattern, *g.operations]
        for declared in declaration.grants
        for g in [declared.for_principal(principal)]
    ]
    ledger = ledger_path.read_text()
    row = json.loads(ledger)
    assert (
        row["principal"] == principal
        and row["login"] == LOGIN
        and row["action"] == "created"
    )
    assert row["grants_sha256"] == declaration.digest
    assert answer["password"] not in ledger


def test_each_principal_can_write_only_its_own_ledger_topic(
    issuer: lpi.Issuer,
    broker: FakeBroker,
) -> None:
    a = issuer.issue(LOGIN, {"lane": "dev", "device": "mac-a"})["principal"]
    b = issuer.issue(LOGIN, {"lane": "dev", "device": "mac-b"})["principal"]
    for principal, other in ((a, b), (b, a)):
        applied = [argv for argv in broker.acl_argvs if argv[0] == principal]
        own_topic = f"onex.cmd.omnimarket.work-ledger-append-from-{principal}.v1"
        other_topic = f"onex.cmd.omnimarket.work-ledger-append-from-{other}.v1"
        assert not any(argv[2] == other_topic for argv in applied)
        writer_grants = [
            argv for argv in applied if argv[1] == "topic" and "write" in argv[4:]
        ]
        assert own_topic in {argv[2] for argv in writer_grants}
        for refused in (
            other_topic,
            "onex.cmd.omnimarket.work-ledger-append-requested.v1",
        ):
            assert not any(
                argv[2] in {"*", refused}
                or (argv[3] == "prefixed" and refused.startswith(argv[2]))
                for argv in writer_grants
            )


def test_asking_again_for_the_same_device_rotates(
    issuer: lpi.Issuer, broker: FakeBroker
) -> None:
    first = issuer.issue(LOGIN, {"lane": "dev", "device": "mac"})
    second = issuer.issue(LOGIN, {"lane": "dev", "device": "mac"})
    assert second["principal"] == first["principal"]
    assert second["action"] == "rotated"
    assert second["password"] != first["password"]
    assert broker.set_calls == [(first["principal"], False), (first["principal"], True)]


def test_a_login_holds_at_most_the_declared_number_of_devices(
    issuer: lpi.Issuer, declaration: lpi.Declaration
) -> None:
    for i in range(declaration.max_devices_per_login):
        issuer.issue(LOGIN, {"lane": "dev", "device": f"mac-{i}"})
    with pytest.raises(lpi.IssuerError) as exc:
        issuer.issue(LOGIN, {"lane": "dev", "device": "one-more"})
    assert exc.value.status is HTTPStatus.CONFLICT
    # An existing device may still rotate at the cap.
    assert (
        issuer.issue(LOGIN, {"lane": "dev", "device": "mac-0"})["action"] == "rotated"
    )


# --- the broker adapter never puts a secret in an argv --------------------


def test_acl_argv_carries_no_secret(declaration: lpi.Declaration) -> None:
    seen: list[Sequence[str]] = []

    def run(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        seen.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, "", "")

    broker = lpi.Broker(lpi.BrokerConfig("http://admin:9644", "su", "su-pass"), run=run)
    for declared in declaration.grants:
        grant = declared.for_principal("dev-a-b")
        if grant.create_topic:
            broker.ensure_topic(grant.name)
        broker.grant("dev-a-b", grant)
    flat = " ".join(" ".join(argv) for argv in seen)
    assert "su-pass" not in flat
    assert "--allow-principal User:dev-a-b" in flat
    assert "--resource-pattern-type prefixed" in flat
    assert [
        "rpk",
        "topic",
        "create",
        "onex.cmd.omnimarket.work-ledger-append-from-dev-a-b.v1",
        "--partitions",
        "1",
        "--replicas",
        "1",
    ] in seen


@pytest.mark.parametrize(
    ("stdout", "stderr"),
    [("TOPIC_ALREADY_EXISTS", ""), ("", "TOPIC_ALREADY_EXISTS")],
)
def test_ensuring_an_existing_topic_is_success(stdout: str, stderr: str) -> None:
    def run(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 1, stdout, stderr)

    broker = lpi.Broker(lpi.BrokerConfig("http://admin:9644", "su", "su-pass"), run=run)
    broker.ensure_topic("t")


@pytest.mark.parametrize("operation", ["topic", "grant"])
def test_other_rpk_failures_are_bad_gateway(
    declaration: lpi.Declaration,
    operation: str,
) -> None:
    def run(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 1, "", "authorization failed")

    broker = lpi.Broker(lpi.BrokerConfig("http://admin:9644", "su", "su-pass"), run=run)
    with pytest.raises(lpi.IssuerError, match="authorization failed") as exc:
        if operation == "topic":
            broker.ensure_topic("t")
        else:
            broker.grant("dev-a-b", declaration.grants[0])
    assert exc.value.status is HTTPStatus.BAD_GATEWAY


def test_user_password_travels_in_the_admin_api_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[urllib.request.Request] = []

    class Response:
        def __init__(self, body: bytes) -> None:
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> Response:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

    def urlopen(request: urllib.request.Request, timeout: float) -> Response:
        requests.append(request)
        return Response(b"[]" if request.get_method() == "GET" else b"")

    monkeypatch.setattr(lpi.urllib.request, "urlopen", urlopen)
    broker = lpi.Broker(lpi.BrokerConfig("http://admin:9644", "su", "su-pass"))
    assert broker.user_exists("dev-a-b") is False
    broker.set_user("dev-a-b", "new-secret", exists=False)
    create = requests[-1]
    assert create.get_method() == "POST"
    assert "new-secret" not in create.full_url
    assert json.loads(create.data)["password"] == "new-secret"  # type: ignore[arg-type]


# --- grant re-application --------------------------------------------------


def test_apply_grants_updates_every_issued_principal_in_the_lane(
    issuer: lpi.Issuer,
    apply_broker: FakeBroker,
    declaration: lpi.Declaration,
    ledger_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    principals = [
        issuer.issue(LOGIN, {"lane": "dev", "device": device})["principal"]
        for device in ("mac-a", "mac-b", "mac-a")
    ]
    ledger = lpi.Ledger(ledger_path)
    ledger.append({"principal": "other-lane", "lane": "other", "action": "created"})
    apply_broker.users["dev-c-mac"] = "existing-secret"
    ledger.append({"principal": "dev-c-mac", "lane": "dev", "action": "grants-applied"})
    passwords = dict(apply_broker.users)
    apply_broker.acl_argvs.clear()
    apply_broker.topic_calls.clear()
    apply_broker.set_calls.clear()
    assert (
        lpi.main(
            ["apply-grants", "--grants", str(GRANTS), "--ledger", str(ledger_path)]
        )
        == 0
    )
    assert apply_broker.set_calls == []
    assert apply_broker.users == passwords
    expected = sorted({*principals, "dev-c-mac"})
    assert capsys.readouterr().out.splitlines() == [
        f"applied {len(declaration.grants)} grants to {principal}"
        for principal in expected
    ]
    assert apply_broker.topic_calls == [
        g.for_principal(principal).name
        for principal in expected
        for g in declaration.grants
        if g.create_topic
    ]
    assert apply_broker.acl_argvs == [
        [principal, g.resource, g.name, g.pattern, *g.operations]
        for principal in expected
        for declared in declaration.grants
        for g in [declared.for_principal(principal)]
    ]
    rows = [json.loads(line) for line in ledger_path.read_text().splitlines()][
        -len(expected) :
    ]
    for row, principal in zip(rows, expected, strict=True):
        assert row == {
            "at": row["at"],
            "principal": principal,
            "lane": "dev",
            "action": "grants-applied",
            "grants_sha256": declaration.digest,
        }
        assert row["at"]


def test_apply_grants_accepts_multiple_names_and_deduplicates_them(
    apply_broker: FakeBroker,
    declaration: lpi.Declaration,
    ledger_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    apply_broker.users.update({"dev-a-mac": "a-secret", "dev-b-mac": "b-secret"})
    assert (
        lpi.main(
            [
                "apply-grants",
                "--grants",
                str(GRANTS),
                "--ledger",
                str(ledger_path),
                "--principal",
                "dev-a-mac",
                "dev-b-mac",
                "--principal",
                "dev-a-mac",
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.splitlines() == [
        f"applied {len(declaration.grants)} grants to dev-a-mac",
        f"applied {len(declaration.grants)} grants to dev-b-mac",
    ]
    assert apply_broker.set_calls == []
    assert len(ledger_path.read_text().splitlines()) == 2


def test_apply_grants_refuses_a_principal_missing_from_the_broker(
    apply_broker: FakeBroker,
    ledger_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    apply_broker.users["dev-known-mac"] = "existing-secret"
    assert (
        lpi.main(
            [
                "apply-grants",
                "--grants",
                str(GRANTS),
                "--ledger",
                str(ledger_path),
                "--principal",
                "dev-known-mac",
                "--principal",
                "unknown",
            ]
        )
        == 2
    )
    output = capsys.readouterr()
    assert "the broker has no principal unknown" in output.err
    assert output.out == ""
    assert apply_broker.set_calls == []
    assert apply_broker.acl_argvs == []
    assert apply_broker.topic_calls == []
    assert not ledger_path.exists()


# --- HTTP -----------------------------------------------------------------


@pytest.fixture
def socket_path() -> Iterator[str]:
    # macOS tmp_path can exceed AF_UNIX's 104-byte path limit.
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        yield str(Path(directory) / "issuer.sock")


@contextmanager
def _unix_server(issuer: lpi.Issuer, path: str, proxy_uid: int) -> Iterator[str]:
    with lpi.UnixHTTPServer(path, lpi.make_handler(issuer, proxy_uid)) as httpd:
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            yield path
        finally:
            httpd.shutdown()
            thread.join()


@pytest.fixture
def server(issuer: lpi.Issuer, socket_path: str) -> Iterator[str]:
    with _unix_server(issuer, socket_path, os.getuid()) as path:
        yield path


def _unix_request(
    path: str, method: str, body: bytes, headers: dict[str, str]
) -> tuple[int, dict[str, str], str]:
    headers = {**headers, "Content-Length": str(len(body))}
    request = f"{method} /v1/principals HTTP/1.0\r\n"
    request += "".join(f"{name}: {value}\r\n" for name, value in headers.items())
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(5)
        client.connect(path)
        client.sendall(request.encode() + b"\r\n" + body)
        with HTTPResponse(client) as response:
            response.begin()
            return (
                response.status,
                json.loads(response.read()),
                response.getheader("Cache-Control", ""),
            )


def _post(
    path: str, body: object, login: str | None
) -> tuple[int, dict[str, str], str]:
    headers = {"Content-Type": "application/json"}
    if login:
        headers[lpi.LOGIN_HEADER] = login
    return _unix_request(path, "POST", json.dumps(body).encode(), headers)


@contextmanager
def _proxy(path: str, login: str | None) -> Iterator[str]:
    """Simulate tailscale serve's header stripping and Unix socket forwarding."""

    class ProxyHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            for name in list(self.headers):
                if name.lower().startswith("tailscale-"):
                    del self.headers[name]
            if login is not None:
                self.headers[lpi.LOGIN_HEADER] = login
            status, payload, cache = _unix_request(
                path, "POST", body, dict(self.headers.items())
            )
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", cache)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - http.server's name
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), ProxyHandler) as httpd:
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{httpd.server_address[1]}"
        finally:
            httpd.shutdown()
            thread.join()


def _proxy_post(
    url: str, body: object, login: str | None
) -> tuple[int, dict[str, str], str]:
    request = urllib.request.Request(  # noqa: S310 - a loopback test server
        f"{url}/v1/principals", data=json.dumps(body).encode(), method="POST"
    )
    request.add_header("Content-Type", "application/json")
    if login:
        request.add_header(lpi.LOGIN_HEADER, login)
    try:
        with urllib.request.urlopen(request, timeout=5) as response:  # noqa: S310 - a loopback test server
            return (
                response.status,
                json.loads(response.read()),
                response.headers.get("Cache-Control", ""),
            )
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read()), exc.headers.get("Cache-Control", "")


@UNIX_ONLY
def test_http_issues_to_a_tailnet_user_and_is_never_cached(server: str) -> None:
    with _proxy(server, LOGIN) as url:
        status, body, cache = _proxy_post(url, {"lane": "dev", "device": "mac"}, LOGIN)
    assert status == HTTPStatus.CREATED
    assert body["principal"].startswith("dev-")
    assert cache == "no-store"


@UNIX_ONLY
def test_http_refuses_a_request_with_no_tailnet_user(server: str) -> None:
    with _proxy(server, None) as url:
        status, body, _ = _proxy_post(url, {"lane": "dev", "device": "mac"}, None)
    assert status == HTTPStatus.FORBIDDEN
    assert "tagged devices" in body["error"]


@UNIX_ONLY
def test_a_forged_login_from_a_peer_that_is_not_the_proxy_is_refused(
    issuer: lpi.Issuer,
    socket_path: str,
    broker: FakeBroker,
    ledger_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    forged = "someone.else@omninode.ai"
    with _unix_server(issuer, socket_path, os.getuid() + 1) as path:
        status, body, _ = _post(path, {"lane": "dev", "device": "mac"}, forged)
    assert status == HTTPStatus.FORBIDDEN
    assert "tailscale serve" in body["error"]
    assert broker.users == {}
    assert not ledger_path.exists()
    log = capsys.readouterr().err
    assert f"peer_uid={os.getuid()}" in log
    assert forged not in log


@UNIX_ONLY
def test_a_proxied_request_is_issued(
    server: str, broker: FakeBroker, declaration: lpi.Declaration, ledger_path: Path
) -> None:
    forged = "someone.else@omninode.ai"
    with _proxy(server, LOGIN) as url:
        status, body, _ = _proxy_post(url, {"lane": "dev", "device": "mac"}, forged)
    assert status == HTTPStatus.CREATED
    assert body["principal"] == lpi.principal_name(declaration, LOGIN, "mac")
    assert lpi.principal_name(declaration, forged, "mac") not in broker.users
    assert set(broker.users) == {body["principal"]}
    assert json.loads(ledger_path.read_text())["login"] == LOGIN


@UNIX_ONLY
def test_a_proxied_request_from_a_tagged_device_is_refused(
    server: str, broker: FakeBroker, ledger_path: Path
) -> None:
    with _proxy(server, None) as url:
        status, body, _ = _proxy_post(
            url, {"lane": "dev", "device": "mac"}, "someone.else@omninode.ai"
        )
    assert status == HTTPStatus.FORBIDDEN
    assert "tagged devices" in body["error"]
    assert broker.users == {}
    assert not ledger_path.exists()


@UNIX_ONLY
def test_the_socket_is_owner_only(server: str) -> None:
    assert stat.S_IMODE(os.stat(server).st_mode) == 0o600  # noqa: PTH116 - check the socket's mode


@UNIX_ONLY
def test_peer_uid_reads_the_kernel_credential() -> None:
    a, b = socket.socketpair()
    with a, b:
        assert lpi.peer_uid(a) == os.getuid()


@UNIX_ONLY
def test_health_command(server: str) -> None:
    assert lpi.main(["health", "--socket", server]) == 0
    assert lpi.main(["health", "--socket", server + ".missing"]) == 1


@UNIX_ONLY
def test_serve_refuses_a_path_that_is_not_a_socket(
    issuer: lpi.Issuer, socket_path: str
) -> None:
    path = Path(socket_path)
    path.write_text("leave this file untouched")
    with pytest.raises(SystemExit, match="non-socket path"):
        lpi.UnixHTTPServer(path, lpi.make_handler(issuer, os.getuid()))
    assert path.read_text() == "leave this file untouched"


# --- OMN-19975: a principal holds exactly the rows derived from the grant file ---

ACL_HEADER = "PRINCIPAL  HOST  RESOURCE-TYPE  RESOURCE-NAME  RESOURCE-PATTERN-TYPE  OPERATION  PERMISSION  ERROR"


def _derived_listing(principal: str) -> list[str]:
    """Rows spelled from the raw YAML, independent of the issuer's own parser."""
    doc = json.loads(DERIVED.read_text())
    return [
        f"User:{principal}  *  {g['resource_type']}  "
        f"{g['resource'].replace('{principal}', principal)}  {g['pattern']}  "
        f"{g['operation']}  ALLOW"
        for g in doc["grants"]
    ]


def _listing(rows: Sequence[str]) -> str:
    return "\n".join([ACL_HEADER, *rows]) + "\n"


class ListingBroker(FakeBroker):
    def __init__(self, listings: dict[str, str]) -> None:
        super().__init__()
        self.listings = listings
        self.users = dict.fromkeys(listings, "x")

    def list_acls(self, principal: str) -> str:
        return self.listings[principal]


def test_expected_rows_are_the_grant_file_spelled_per_operation(
    declaration: lpi.Declaration,
) -> None:
    principal = "dev-a-mac"
    assert lpi.expected_acl_rows(declaration, principal) == lpi.parse_acl_listing(
        _listing(_derived_listing(principal)), principal
    )
    assert len(lpi.expected_acl_rows(declaration, principal)) == len(
        _derived_listing(principal)
    )


def test_an_exact_listing_audits_clean(declaration: lpi.Declaration) -> None:
    principal = "dev-a-mac"
    live = lpi.parse_acl_listing(_listing(_derived_listing(principal)), principal)
    assert lpi.audit_acl_rows(declaration, principal, live) == ((), ())


def test_a_row_the_file_does_not_derive_is_reported_extra(
    declaration: lpi.Declaration,
) -> None:
    principal = "dev-a-mac"
    rows = [
        *_derived_listing(principal),
        f"User:{principal}  *  TOPIC  onex.cmd.omnimarket.not-declared.v1  LITERAL  WRITE  ALLOW",
    ]
    live = lpi.parse_acl_listing(_listing(rows), principal)
    missing, extra = lpi.audit_acl_rows(declaration, principal, live)
    assert missing == ()
    assert extra == (
        lpi.AclRow(
            "topic", "onex.cmd.omnimarket.not-declared.v1", "literal", "write", "*"
        ),
    )


def _delegate_write_row(rows: list[str]) -> int:
    """Index of the delegate command's WRITE row, wherever the derivation sorts it."""
    return next(
        i for i, row in enumerate(rows) if "delegate-skill.v1  LITERAL  WRITE" in row
    )


def test_a_derived_row_the_broker_lacks_is_reported_missing(
    declaration: lpi.Declaration,
) -> None:
    principal = "dev-a-mac"
    rows = _derived_listing(principal)
    dropped = rows.pop(_delegate_write_row(rows))
    live = lpi.parse_acl_listing(_listing(rows), principal)
    missing, extra = lpi.audit_acl_rows(declaration, principal, live)
    assert extra == ()
    assert [(r.resource, r.name, r.operation) for r in missing] == [
        ("topic", "onex.cmd.omnimarket.delegate-skill.v1", "write")
    ]
    assert "delegate-skill.v1  LITERAL  WRITE" in dropped


def test_only_allow_rows_of_the_audited_principal_count(
    declaration: lpi.Declaration,
) -> None:
    principal = "dev-a-mac"
    rows = [
        *_derived_listing(principal),
        f"User:{principal}  *  TOPIC  denied.v1  LITERAL  WRITE  DENY",
        "User:dev-b-mac  *  TOPIC  someone.elses.v1  LITERAL  WRITE  ALLOW",
    ]
    live = lpi.parse_acl_listing(_listing(rows), principal)
    assert lpi.audit_acl_rows(declaration, principal, live) == ((), ())


def test_an_allow_row_bound_to_one_host_is_extra(declaration: lpi.Declaration) -> None:
    principal = "dev-a-mac"
    rows = [
        *_derived_listing(principal),
        f"User:{principal}  lab-host-b  TOPIC  onex.cmd.omnimarket.delegate-skill.v1  LITERAL  WRITE  ALLOW",
    ]
    live = lpi.parse_acl_listing(_listing(rows), principal)
    _, extra = lpi.audit_acl_rows(declaration, principal, live)
    assert [r.host for r in extra] == ["lab-host-b"]


def test_a_listing_without_a_header_is_refused_and_an_empty_one_is_no_rows() -> None:
    assert lpi.parse_acl_listing("", "dev-a-mac") == frozenset()
    with pytest.raises(lpi.IssuerError, match="header") as exc:
        lpi.parse_acl_listing("authorization failed\n", "dev-a-mac")
    assert exc.value.status is HTTPStatus.BAD_GATEWAY


def test_listing_acls_asks_rpk_for_one_principal_and_carries_no_secret() -> None:
    seen: list[Sequence[str]] = []

    def run(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        seen.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, ACL_HEADER, "")

    broker = lpi.Broker(lpi.BrokerConfig("http://admin:9644", "su", "su-pass"), run=run)
    assert broker.list_acls("dev-a-b") == ACL_HEADER
    assert seen == [
        ["rpk", "security", "acl", "list", "--allow-principal", "User:dev-a-b"]
    ]


def test_a_failed_listing_is_bad_gateway() -> None:
    def run(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 1, "", "authorization failed")

    broker = lpi.Broker(lpi.BrokerConfig("http://admin:9644", "su", "su-pass"), run=run)
    with pytest.raises(lpi.IssuerError, match="authorization failed") as exc:
        broker.list_acls("dev-a-b")
    assert exc.value.status is HTTPStatus.BAD_GATEWAY


def test_audit_grants_exits_zero_when_every_principal_holds_exactly_the_derived_rows(
    apply_broker: FakeBroker,
    monkeypatch: pytest.MonkeyPatch,
    ledger_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    broker = ListingBroker(
        {p: _listing(_derived_listing(p)) for p in ("dev-a-mac", "dev-b-mac")}
    )
    monkeypatch.setattr(lpi, "Broker", lambda config: broker)
    ledger = lpi.Ledger(ledger_path)
    for principal in broker.listings:
        ledger.append({"principal": principal, "lane": "dev", "action": "created"})
    assert (
        lpi.main(
            ["audit-grants", "--grants", str(GRANTS), "--ledger", str(ledger_path)]
        )
        == 0
    )
    count = len(_derived_listing("dev-a-mac"))
    assert capsys.readouterr().out.splitlines() == [
        f"principal=dev-a-mac expected={count} live={count} missing=0 extra=0",
        f"principal=dev-b-mac expected={count} live={count} missing=0 extra=0",
    ]
    assert broker.acl_argvs == [] and broker.set_calls == []


def test_audit_grants_exits_one_and_names_each_drifted_row(
    apply_broker: FakeBroker,
    monkeypatch: pytest.MonkeyPatch,
    ledger_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rows = _derived_listing("dev-a-mac")
    rows.pop(_delegate_write_row(rows))
    rows.append("User:dev-a-mac  *  TOPIC  extra.v1  LITERAL  READ  ALLOW")
    broker = ListingBroker({"dev-a-mac": _listing(rows)})
    monkeypatch.setattr(lpi, "Broker", lambda config: broker)
    code = lpi.main(
        [
            "audit-grants",
            "--grants",
            str(GRANTS),
            "--ledger",
            str(ledger_path),
            "--principal",
            "dev-a-mac",
        ]
    )
    assert code == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].endswith("missing=1 extra=1")
    assert (
        "MISSING dev-a-mac topic literal onex.cmd.omnimarket.delegate-skill.v1 write"
        in lines
    )
    assert "EXTRA dev-a-mac topic literal extra.v1 read" in lines


def test_audit_grants_refuses_a_principal_the_broker_does_not_have(
    apply_broker: FakeBroker,
    ledger_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = lpi.main(
        [
            "audit-grants",
            "--grants",
            str(GRANTS),
            "--ledger",
            str(ledger_path),
            "--principal",
            "dev-ghost-mac",
        ]
    )
    assert code == 2
    assert "the broker has no principal dev-ghost-mac" in capsys.readouterr().err


# --- OMN-19975: the issuer reads the developer.principal overlay --------------

OVERLAY_ROW = {
    "principal": "dev-jake-logyyks-macbook-pro",
    "login": "jake@omninode.ai",
    "device": "logyyks-macbook-pro",
}
SECOND_ROW = {
    "principal": "dev-ana-ana-laptop",
    "login": "ana@omninode.ai",
    "device": "ana-laptop",
}


def _overlay_doc(*rows: dict[str, str]) -> dict[str, object]:
    return {
        "schema_version": "developer_principal.v1",
        "grants_source": "omnibase_infra:deploy/lab/developer-principal-grants.yaml",
        "principals": list(rows),
    }


def _overlay_file(tmp_path: Path, doc: dict[str, object]) -> Path:
    path = tmp_path / "developer-principal-overlay.yaml"
    path.write_text(yaml.safe_dump(doc))
    return path


@pytest.fixture
def overlay_path(tmp_path: Path) -> Path:
    return _overlay_file(tmp_path, _overlay_doc(OVERLAY_ROW, SECOND_ROW))


def test_the_issuer_overlay_rules_agree_with_the_core_model(
    declaration: lpi.Declaration, tmp_path: Path
) -> None:
    from omnibase_core.models.config_overlay.model_developer_principal_overlay import (
        ModelDeveloperPrincipalOverlay,
    )

    good = _overlay_doc(OVERLAY_ROW, SECOND_ROW)
    ModelDeveloperPrincipalOverlay.model_validate(good)
    assert len(lpi.load_overlay(_overlay_file(tmp_path, good), declaration).rows) == 2

    faults = {
        "grant": _overlay_doc({**OVERLAY_ROW, "grants": "topic"}),
        "duplicate principal": _overlay_doc(OVERLAY_ROW, OVERLAY_ROW),
        "duplicate holder": _overlay_doc(
            OVERLAY_ROW, {**OVERLAY_ROW, "principal": "dev-other"}
        ),
        "blank login": _overlay_doc({**OVERLAY_ROW, "login": " "}),
        "bad device": _overlay_doc({**OVERLAY_ROW, "device": "Mac_Book"}),
        "no principals": _overlay_doc(),
    }
    for doc in faults.values():
        with pytest.raises(ValidationError):
            ModelDeveloperPrincipalOverlay.model_validate(doc)
        with pytest.raises(lpi.DeclarationError):
            lpi.load_overlay(_overlay_file(tmp_path, doc), declaration)


def test_an_overlay_row_must_hold_the_name_the_issuer_derives(
    declaration: lpi.Declaration, tmp_path: Path
) -> None:
    doc = _overlay_doc({**OVERLAY_ROW, "principal": "dev-someone-else"})
    with pytest.raises(lpi.DeclarationError, match="dev-jake-logyyks-macbook-pro"):
        lpi.load_overlay(_overlay_file(tmp_path, doc), declaration)


def test_an_overlay_must_name_this_issuers_grant_file(
    declaration: lpi.Declaration, tmp_path: Path
) -> None:
    doc = {**_overlay_doc(OVERLAY_ROW), "grants_source": "somewhere:else.yaml"}
    with pytest.raises(lpi.DeclarationError, match="grants_source"):
        lpi.load_overlay(_overlay_file(tmp_path, doc), declaration)


def test_an_overlay_cannot_exceed_the_devices_one_login_may_hold(
    declaration: lpi.Declaration, tmp_path: Path
) -> None:
    rows = [
        {
            "principal": f"dev-jake-mac{n}",
            "login": "jake@omninode.ai",
            "device": f"mac{n}",
        }
        for n in range(declaration.max_devices_per_login + 1)
    ]
    with pytest.raises(lpi.DeclarationError, match="more than"):
        lpi.load_overlay(_overlay_file(tmp_path, _overlay_doc(*rows)), declaration)


def test_check_validates_the_overlay_and_refuses_a_bad_one(
    overlay_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        lpi.main(["check", "--grants", str(GRANTS), "--overlay", str(overlay_path)])
        == 0
    )
    assert "2 developer principals" in capsys.readouterr().out
    bad = _overlay_file(tmp_path, _overlay_doc({**OVERLAY_ROW, "principal": "x"}))
    assert lpi.main(["check", "--grants", str(GRANTS), "--overlay", str(bad)]) == 2


def _issued(ledger_path: Path, row: dict[str, str], *, lane: str = "dev") -> None:
    lpi.Ledger(ledger_path).append(
        {
            "at": "2026-10-01T08:47:12+00:00",
            "login": row["login"],
            "device": row["device"],
            "principal": row["principal"],
            "lane": lane,
            "action": "created",
            "grants_sha256": "0" * 64,
        }
    )


def _check_coverage(overlay_path: Path, ledger_path: Path) -> int:
    return lpi.main(
        [
            "check",
            "--grants",
            str(GRANTS),
            "--overlay",
            str(overlay_path),
            "--ledger",
            str(ledger_path),
        ]
    )


def test_check_with_a_ledger_passes_when_the_overlay_declares_every_issued_machine(
    overlay_path: Path, ledger_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _issued(ledger_path, OVERLAY_ROW)
    lpi.Ledger(ledger_path).append(
        {
            "principal": OVERLAY_ROW["principal"],
            "lane": "dev",
            "action": "grants-applied",
        }
    )
    assert _check_coverage(overlay_path, ledger_path) == 0
    out = capsys.readouterr().out
    assert "issued=1 undeclared=0" in out


def test_check_with_a_ledger_names_each_issued_machine_the_overlay_does_not_declare(
    overlay_path: Path, ledger_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Serving under this overlay would refuse to rotate a machine it already issued."""
    lane_login = {
        "principal": "dev-dev-person-lab-host",
        "login": LOGIN,
        "device": "lab-host",
    }
    _issued(ledger_path, OVERLAY_ROW)
    _issued(ledger_path, lane_login)
    _issued(ledger_path, lane_login)
    assert _check_coverage(overlay_path, ledger_path) == 1
    captured = capsys.readouterr()
    assert "issued=2 undeclared=1" in captured.out
    assert captured.err.splitlines() == [
        "UNDECLARED dev-dev-person-lab-host: issued by this issuer, absent from the "
        "developer.principal overlay; serve --overlay would refuse to rotate it"
    ]
    assert LOGIN not in captured.out + captured.err


def test_check_with_a_ledger_holds_the_login_to_the_overlay_row(
    overlay_path: Path, ledger_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _issued(ledger_path, {**OVERLAY_ROW, "login": "someone@omninode.ai"})
    assert _check_coverage(overlay_path, ledger_path) == 1
    assert f"UNDECLARED {OVERLAY_ROW['principal']}" in capsys.readouterr().err


def test_check_with_a_ledger_ignores_another_lane_and_an_absent_ledger(
    overlay_path: Path, ledger_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _check_coverage(overlay_path, ledger_path) == 0
    assert "issued=0 undeclared=0" in capsys.readouterr().out
    _issued(ledger_path, {**SECOND_ROW, "principal": "dev-other"}, lane="prod")
    assert _check_coverage(overlay_path, ledger_path) == 0


def test_check_refuses_a_ledger_without_an_overlay(
    ledger_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = lpi.main(["check", "--grants", str(GRANTS), "--ledger", str(ledger_path)])
    assert code == 2
    assert "--ledger needs --overlay" in capsys.readouterr().err


def test_apply_grants_with_an_overlay_grants_exactly_the_derived_rows_to_its_principals(
    apply_broker: FakeBroker,
    declaration: lpi.Declaration,
    overlay_path: Path,
    ledger_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    lpi.Ledger(ledger_path).append(
        {"principal": "dev-in-ledger-only", "lane": "dev", "action": "created"}
    )
    expected = sorted({OVERLAY_ROW["principal"], SECOND_ROW["principal"]})
    for principal in expected:
        apply_broker.users[principal] = "existing-secret"
    code = lpi.main(
        [
            "apply-grants",
            "--grants",
            str(GRANTS),
            "--ledger",
            str(ledger_path),
            "--overlay",
            str(overlay_path),
        ]
    )
    assert code == 0
    assert apply_broker.set_calls == []
    assert apply_broker.acl_argvs == [
        [principal, g.resource, g.name, g.pattern, *g.operations]
        for principal in expected
        for declared in declaration.grants
        for g in [declared.for_principal(principal)]
    ]
    assert capsys.readouterr().out.splitlines() == [
        f"applied {len(declaration.grants)} grants to {principal}"
        for principal in expected
    ]


def test_a_principal_outside_the_overlay_is_refused_by_apply_and_audit(
    apply_broker: FakeBroker,
    overlay_path: Path,
    ledger_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for command in ("apply-grants", "audit-grants"):
        code = lpi.main(
            [
                command,
                "--grants",
                str(GRANTS),
                "--ledger",
                str(ledger_path),
                "--overlay",
                str(overlay_path),
                "--principal",
                "dev-not-declared",
            ]
        )
        assert code == 2
        assert "not declared in the developer.principal overlay" in (
            capsys.readouterr().err
        )
    assert apply_broker.acl_argvs == []


def test_audit_grants_with_an_overlay_reads_back_one_developer_row(
    apply_broker: FakeBroker,
    monkeypatch: pytest.MonkeyPatch,
    overlay_path: Path,
    ledger_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    principal = OVERLAY_ROW["principal"]
    broker = ListingBroker({principal: _listing(_derived_listing(principal))})
    monkeypatch.setattr(lpi, "Broker", lambda config: broker)
    argv = [
        "audit-grants",
        "--grants",
        str(GRANTS),
        "--ledger",
        str(ledger_path),
        "--overlay",
        str(overlay_path),
        "--principal",
        principal,
    ]
    assert lpi.main(argv) == 0
    count = len(_derived_listing(principal))
    assert capsys.readouterr().out.splitlines() == [
        f"principal={principal} expected={count} live={count} missing=0 extra=0"
    ]
    broker.listings[principal] = _listing(_derived_listing(principal)[1:])
    assert lpi.main(argv) == 1
    assert "missing=1 extra=0" in capsys.readouterr().out
    assert broker.acl_argvs == [] and broker.set_calls == []


def test_audit_grants_with_an_overlay_covers_every_declared_principal(
    apply_broker: FakeBroker,
    monkeypatch: pytest.MonkeyPatch,
    overlay_path: Path,
    ledger_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    broker = ListingBroker(
        {
            p["principal"]: _listing(_derived_listing(p["principal"]))
            for p in (OVERLAY_ROW, SECOND_ROW)
        }
    )
    monkeypatch.setattr(lpi, "Broker", lambda config: broker)
    code = lpi.main(
        [
            "audit-grants",
            "--grants",
            str(GRANTS),
            "--ledger",
            str(ledger_path),
            "--overlay",
            str(overlay_path),
        ]
    )
    assert code == 0
    assert [line.split()[0] for line in capsys.readouterr().out.splitlines()] == [
        "principal=dev-ana-ana-laptop",
        "principal=dev-jake-logyyks-macbook-pro",
    ]


def test_an_issuer_with_an_overlay_issues_only_a_declared_login_and_device(
    declaration: lpi.Declaration,
    broker: FakeBroker,
    ledger_path: Path,
    tmp_path: Path,
) -> None:
    overlay = lpi.load_overlay(
        _overlay_file(tmp_path, _overlay_doc(OVERLAY_ROW)), declaration
    )
    issuer = lpi.Issuer(declaration, broker, lpi.Ledger(ledger_path), overlay)
    issued = issuer.issue(
        OVERLAY_ROW["login"], {"lane": "dev", "device": OVERLAY_ROW["device"]}
    )
    assert issued["principal"] == OVERLAY_ROW["principal"]
    assert issued["action"] == "created"
    for login, device in (
        (OVERLAY_ROW["login"], "another-mac"),
        ("jake@elsewhere.example", OVERLAY_ROW["device"]),
    ):
        with pytest.raises(lpi.IssuerError, match="overlay") as exc:
            issuer.issue(login, {"lane": "dev", "device": device})
        assert exc.value.status is HTTPStatus.FORBIDDEN
    assert list(broker.users) == [OVERLAY_ROW["principal"]]


def test_the_lab_overlay_shape_validates(
    declaration: lpi.Declaration, tmp_path: Path
) -> None:
    """The row the lab dev lane's overlay document declares today."""
    path = _overlay_file(tmp_path, _overlay_doc(OVERLAY_ROW))
    overlay = lpi.load_overlay(path, declaration)
    assert overlay.principals == {"dev-jake-logyyks-macbook-pro"}


# --- The documented client request (OMN-17427) ------------------------------


def _client_section() -> str:
    doc = lpi.__doc__ or ""
    start = doc.index("THE CLIENT REQUEST")
    end = doc.index("HOW A PRINCIPAL IS HELD TO THE FILE")
    return doc[start:end]


def _documented_json(first_key: str) -> str:
    """The JSON block in the client section whose first key is ``first_key``."""
    section = _client_section()
    start = section.index("{" + json.dumps(first_key) + ":")
    return section[start : section.index("}", start) + 1]


def test_the_client_section_names_the_route_and_its_content_type() -> None:
    section = _client_section()
    assert "POST /v1/principals" in section
    assert "Content-Type: application/json" in section
    assert lpi.LOGIN_HEADER in section


@UNIX_ONLY
def test_the_documented_request_is_issued_with_exactly_the_documented_fields(
    server: str, declaration: lpi.Declaration
) -> None:
    request = json.loads(
        _documented_json("lane").replace("<a device name for this machine>", "nuc")
    )
    assert set(request) == {"lane", "device"}
    documented = json.loads(_documented_json("principal"))
    with _proxy(server, LOGIN) as url:
        status, body, cache = _proxy_post(url, request, None)
    assert status == HTTPStatus.CREATED
    assert set(body) == set(documented)
    assert body["principal"] == lpi.principal_name(declaration, LOGIN, "nuc")
    for field in ("lane", "mechanism", "security_protocol", "action"):
        assert body[field] == documented[field], field
    assert cache == "no-store"
    with _proxy(server, LOGIN) as url:
        status, again, _ = _proxy_post(url, request, None)
    assert status == HTTPStatus.CREATED
    assert again["action"] == "rotated"


@pytest.mark.parametrize("command", ["apply-grants", "audit-grants"])
def test_no_selected_principals_is_a_refusal(
    command: str,
    apply_broker: FakeBroker,
    ledger_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert not ledger_path.exists()
    assert (
        lpi.main([command, "--grants", str(GRANTS), "--ledger", str(ledger_path)]) == 2
    )
    assert "no developer principals selected" in capsys.readouterr().err
    assert not ledger_path.exists()
    assert apply_broker.acl_argvs == [] and apply_broker.set_calls == []


def test_a_listing_row_with_an_error_is_refused() -> None:
    listing = (
        ACL_HEADER + "\n"
        "User:dev-a-mac  *  TOPIC  some-topic  LITERAL  READ  ALLOW  AUTHORIZATION_FAILED\n"
    )
    with pytest.raises(lpi.IssuerError, match=r"ACL row.*error"):
        lpi.parse_acl_listing(listing, "dev-a-mac")


def test_audit_refuses_a_listing_row_with_an_error(
    apply_broker: FakeBroker,
    monkeypatch: pytest.MonkeyPatch,
    ledger_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    principal = "dev-a-mac"
    rows = _derived_listing(principal)
    rows[0] += "  AUTHORIZATION_FAILED"
    broker = ListingBroker({principal: _listing(rows)})
    monkeypatch.setattr(lpi, "Broker", lambda config: broker)
    assert (
        lpi.main(
            [
                "audit-grants",
                "--grants",
                str(GRANTS),
                "--ledger",
                str(ledger_path),
                "--principal",
                principal,
            ]
        )
        == 2
    )
    captured = capsys.readouterr()
    assert "ACL row carries an error" in captured.err
    assert "missing=0 extra=0" not in captured.out
    assert not ledger_path.exists()
    assert broker.acl_argvs == [] and broker.set_calls == []


# OPERATOR-CONSENT 2026-10-25T02:09:09Z, rolling ledger line 3204: h105 only, terminal
# reads. OPERATOR-CONSENT 2026-10-25T23:01:04Z adds WRITE on the one command topic.
H105 = "dev-jonah-omnibook"
H105_DERIVED = GRANTS.parent / "h105-scm-pr-create-derived-grants.json"
SCM_WRITE_TERMINALS = (
    "onex.evt.omnimarket.github-repo-write-completed.v1",
    "onex.evt.omnimarket.github-repo-write-failed.v1",
)
SCM_WRITE_REQUESTED = "onex.cmd.omnimarket.github-repo-write-requested.v1"
SCM_TOPICS = (*SCM_WRITE_TERMINALS, SCM_WRITE_REQUESTED)


def test_h105_scm_pr_create_adds_exactly_the_consented_grants(
    declaration: lpi.Declaration,
) -> None:
    shared = frozenset(
        lpi.AclRow(g.resource, g.name, g.pattern, operation)
        for declared in declaration.grants
        for g in [declared.for_principal(H105)]
        for operation in g.operations
    )
    actual = lpi.expected_acl_rows(declaration, H105)
    assert actual - shared == {
        lpi.AclRow("topic", topic, "literal", operation)
        for topic in SCM_WRITE_TERMINALS
        for operation in ("read", "describe")
    } | {
        lpi.AclRow("topic", SCM_WRITE_REQUESTED, "literal", operation)
        for operation in ("write", "describe")
    }
    assert shared - actual == set()
    prefix = "local.omnimarket.scm_command_client.consume.v1."
    assert {row for row in actual if row.name == prefix} == {
        lpi.AclRow("group", prefix, "prefixed", operation)
        for operation in ("read", "describe")
    }
    assert not any(
        row.resource == "group" and row.operation == "read"
        for row in actual
        if "node_github_repo_write_effect" in row.name
    )


@pytest.mark.parametrize(
    "principal",
    [
        "dev-fixture-laptop",
        "dev-fixture-desktop",
        H105 + "-other",
        "dev-other-omnibook",
    ],
)
def test_h105_scm_pr_create_does_not_grant_another_principal(
    declaration: lpi.Declaration, principal: str
) -> None:
    assert declaration.grants_for(principal) == declaration.grants
    assert not any(
        row.name in SCM_TOPICS for row in lpi.expected_acl_rows(declaration, principal)
    )


def test_h105_apply_and_audit_use_the_scoped_grants_without_rotating(
    declaration: lpi.Declaration, apply_broker: FakeBroker, ledger_path: Path
) -> None:
    apply_broker.users[H105] = "existing-fixture"
    args = ["--grants", str(GRANTS), "--ledger", str(ledger_path), "--principal", H105]
    assert lpi.main(["apply-grants", *args]) == 0
    assert apply_broker.set_calls == []
    assert apply_broker.users == {H105: "existing-fixture"}
    applied = frozenset(
        lpi.AclRow(resource, name, pattern, operation)
        for principal, resource, name, pattern, *operations in apply_broker.acl_argvs
        for operation in operations
        if principal == H105
    )
    assert applied == lpi.expected_acl_rows(declaration, H105)
    assert {row.name for row in applied if row.name in SCM_TOPICS} == set(SCM_TOPICS)
    assert lpi.audit_acl_rows(declaration, H105, applied) == ((), ())
    without = frozenset(row for row in applied if row.name not in SCM_TOPICS)
    missing, extra = lpi.audit_acl_rows(declaration, H105, without)
    assert frozenset(missing) == applied - without
    assert len(missing) == 6
    assert not extra


def test_h105_scoped_only_apply_writes_exactly_the_principal_additions(
    declaration: lpi.Declaration, apply_broker: FakeBroker, ledger_path: Path
) -> None:
    apply_broker.users[H105] = "existing-fixture"
    args = ["--grants", str(GRANTS), "--ledger", str(ledger_path), "--principal", H105]
    assert lpi.main(["apply-grants", "--scoped-only", *args]) == 0
    assert apply_broker.set_calls == []
    applied = frozenset(
        lpi.AclRow(resource, name, pattern, operation)
        for principal, resource, name, pattern, *operations in apply_broker.acl_argvs
        for operation in operations
        if principal == H105
    )
    assert applied == frozenset(
        lpi.AclRow(g.resource, g.name, g.pattern, operation)
        for g in declaration.scoped_grants_for(H105)
        for operation in g.operations
    )
    assert lpi.AclRow("topic", SCM_WRITE_REQUESTED, "literal", "write") in applied
    assert not any(row.name == "*" for row in applied)
    assert len(applied) < len(lpi.expected_acl_rows(declaration, H105))


def test_h105_scoped_only_apply_refuses_a_principal_without_additions(
    apply_broker: FakeBroker, ledger_path: Path
) -> None:
    other = "dev-fixture-laptop"
    apply_broker.users[other] = "existing-fixture"
    args = ["--grants", str(GRANTS), "--ledger", str(ledger_path), "--principal", other]
    assert lpi.main(["apply-grants", "--scoped-only", *args]) == 2
    assert apply_broker.acl_argvs == []


def _h105_policy_copy(tmp_path: Path) -> tuple[Path, dict[str, object]]:
    doc = yaml.safe_load(GRANTS.read_text())
    for source in [
        doc["grants_from"],
        doc["machine_grants_from"],
        *doc["principal_grants_from"].values(),
    ]:
        shutil.copy(GRANTS.parent / source, tmp_path / source)
    path = tmp_path / GRANTS.name
    path.write_text(yaml.safe_dump(doc))
    return path, doc


def test_h105_scoped_grants_are_dev_only(tmp_path: Path) -> None:
    path, doc = _h105_policy_copy(tmp_path)
    doc["lane"] = "prod"
    # Make the shared fixture valid for prod so the scoped-policy guard is exercised.
    shared = tmp_path / DERIVED.name
    derived = json.loads(shared.read_text())
    for row in derived["grants"]:
        row["broker"] = "prod"
    shared.write_text(json.dumps(derived))
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(lpi.DeclarationError, match="dev-only"):
        lpi.load_declaration(path)


@pytest.mark.parametrize(
    ("field", "value", "refusal"),
    [
        ("principal", "dev-other-machine", "derived principal"),
        ("broker", "prod", "not lane dev"),
        ("operation", "WRITE", "concrete reads"),
    ],
)
def test_h105_scoped_source_cannot_change_owner_lane_or_add_writes(
    tmp_path: Path, field: str, value: str, refusal: str
) -> None:
    path, _ = _h105_policy_copy(tmp_path)
    source = tmp_path / H105_DERIVED.name
    doc = json.loads(source.read_text())
    if field == "principal":
        doc[field] = value
    else:
        doc["grants"][-1][field] = value
    source.write_text(json.dumps(doc))
    with pytest.raises(lpi.DeclarationError, match=refusal):
        lpi.load_declaration(path)


def test_h105_scoped_write_is_only_the_command_topic(tmp_path: Path) -> None:
    path, _ = _h105_policy_copy(tmp_path)
    source = tmp_path / H105_DERIVED.name
    doc = json.loads(source.read_text())
    writes = {row["resource"] for row in doc["grants"] if row["operation"] == "WRITE"}
    assert writes == {SCM_WRITE_REQUESTED}
    assert lpi.load_declaration(path)
    for field, value in (("pattern", "PREFIXED"), ("resource", SCM_WRITE_TERMINALS[0])):
        write = next(row for row in doc["grants"] if row["operation"] == "WRITE")
        changed = {**doc, "grants": [{**write, field: value}]}
        source.write_text(json.dumps(changed))
        with pytest.raises(lpi.DeclarationError, match="concrete reads"):
            lpi.load_declaration(path)


def test_h105_scoped_source_is_part_of_the_audit_digest(tmp_path: Path) -> None:
    path, _ = _h105_policy_copy(tmp_path)
    before = lpi.load_declaration(path)
    source = tmp_path / H105_DERIVED.name
    source.write_text(source.read_text() + "\n")
    assert lpi.load_declaration(path).digest != before.digest


def test_h105_issuer_image_copies_every_scoped_source() -> None:
    dockerfile = (REPO_ROOT / "docker/Dockerfile.principal-issuer").read_text()
    doc = yaml.safe_load(GRANTS.read_text())
    assert doc["principal_grants_from"] == {H105: H105_DERIVED.name}
    for source in doc["principal_grants_from"].values():
        assert f"COPY deploy/lab/{source} /app/{source}" in dockerfile


@pytest.mark.parametrize("missing_terminals", [False, True])
def test_h105_audit_cli_reports_missing_terminal_grants(
    missing_terminals: bool,
    apply_broker: FakeBroker,
    monkeypatch: pytest.MonkeyPatch,
    ledger_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rows = _derived_listing(H105)
    if not missing_terminals:
        rows.extend(
            f"User:{H105}  *  {g['resource_type']}  {g['resource']}  "
            f"{g['pattern']}  {g['operation']}  ALLOW"
            for g in json.loads(H105_DERIVED.read_text())["grants"]
        )
    broker = ListingBroker({H105: _listing(rows)})
    monkeypatch.setattr(lpi, "Broker", lambda config: broker)
    assert lpi.main(
        [
            "audit-grants",
            "--grants",
            str(GRANTS),
            "--ledger",
            str(ledger_path),
            "--principal",
            H105,
        ]
    ) == int(missing_terminals)
    output = capsys.readouterr().out
    assert f"missing={6 if missing_terminals else 0} extra=0" in output
    assert broker.set_calls == []
    assert broker.acl_argvs == []


# --- onex scm pr-create is declared whole or not at all (OMN-17427, lane pr-create-acl-1310) ---
# `onex scm pr-create` produces the command topic, then reads the completed or failed terminal. A
# principal that holds only some of those six topic rows fails with TopicAuthorizationFailedError
# on the first topic it lacks: h203's lane login did on github-repo-write-completed from
# 2026-10-18 (declared 2026-10-21, still unapplied on 2026-10-30), and h105 sat on the terminal reads alone until
# the command write was consented. Every principal addition that touches a pr-create topic must
# hold all six rows; a later addition is held to the same rule without being named here.
SCM_PR_CREATE_TOPIC_ROWS = frozenset(
    {
        lpi.AclRow("topic", SCM_WRITE_REQUESTED, "literal", operation)
        for operation in ("write", "describe")
    }
    | {
        lpi.AclRow("topic", topic, "literal", operation)
        for topic in SCM_WRITE_TERMINALS
        for operation in ("read", "describe")
    }
)


def _missing_pr_create_rows(declaration: lpi.Declaration, principal: str) -> list[str]:
    """The pr-create topic rows `principal` lacks, or nothing when it holds none of them."""
    held = lpi.expected_acl_rows(declaration, principal)
    if not any(row.name in SCM_TOPICS for row in held):
        return []
    return sorted(
        f"{row.name} {row.operation}" for row in SCM_PR_CREATE_TOPIC_ROWS - held
    )


def test_every_declared_pr_create_principal_holds_all_six_topic_rows(
    declaration: lpi.Declaration,
) -> None:
    owners = [owner for owner, _ in declaration.principal_grants]
    assert H105 in owners
    for principal in owners:
        assert _missing_pr_create_rows(declaration, principal) == [], principal


@pytest.mark.parametrize("row", sorted(SCM_PR_CREATE_TOPIC_ROWS, key=str))
def test_a_pr_create_topic_without_its_acl_is_found(
    tmp_path: Path, row: lpi.AclRow
) -> None:
    """The planted fault: one pr-create topic row is absent from the principal's grants."""
    path, _ = _h105_policy_copy(tmp_path)
    planted = tmp_path / H105_DERIVED.name
    doc = json.loads(planted.read_text())
    kept = [
        grant
        for grant in doc["grants"]
        if not (
            grant["resource"] == row.name
            and grant["operation"] == row.operation.upper()
        )
    ]
    assert len(kept) == len(doc["grants"]) - 1, "the row to remove must exist"
    planted.write_text(json.dumps({**doc, "grants": kept}))
    declaration = lpi.load_declaration(path)
    assert _missing_pr_create_rows(declaration, H105) == [f"{row.name} {row.operation}"]
    assert _missing_pr_create_rows(lpi.load_declaration(GRANTS), H105) == []


def test_a_principal_holding_only_the_terminal_reads_is_found(tmp_path: Path) -> None:
    """h105 before the command-write consent: the terminals are readable, nothing is published."""
    path, _ = _h105_policy_copy(tmp_path)
    planted = tmp_path / H105_DERIVED.name
    doc = json.loads(planted.read_text())
    doc["grants"] = [g for g in doc["grants"] if g["resource"] != SCM_WRITE_REQUESTED]
    planted.write_text(json.dumps(doc))
    assert _missing_pr_create_rows(lpi.load_declaration(path), H105) == [
        f"{SCM_WRITE_REQUESTED} describe",
        f"{SCM_WRITE_REQUESTED} write",
    ]


def test_a_principal_without_any_pr_create_topic_is_not_asked_to_hold_them(
    declaration: lpi.Declaration,
) -> None:
    assert _missing_pr_create_rows(declaration, "dev-fixture-laptop") == []
