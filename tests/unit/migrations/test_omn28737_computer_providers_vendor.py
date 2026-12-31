# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-28737: the table for the providers of a signed-in computer, ready before omnimarket writes it.

Realistic failure modes:
1. The vendored 0012 differs from omnimarket's file, has no ledger binding, or a
   wrong class, so the forward runner refuses it.
2. A topology lacks the table. The writer of saved keys resolves all its tables at
   start, so it does not start and saved keys are not stored.
3. The grant runs before the table exists, or gives more than the topology says.
4. The table gets a column for a key or an address.
5. The dashboard's reader gets no SELECT, or more than SELECT.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from unittest.mock import create_autospec

import pytest
import yaml
from pydantic import SecretStr

from omnibase_core.models.contracts.subcontracts.model_db_table_declaration import (
    ModelDbTableDeclaration,
)
from omnibase_infra.runtime.auto_wiring.standalone_projection_bindings import (
    resolve_standalone_projection_bindings,
)
from omnibase_infra.runtime.secret_resolver import SecretResolver
from omnibase_infra.topology import load_topology_profile

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[3]
_FORWARD = _ROOT / "docker" / "migrations" / "forward"
_NODE = "node_projection_tenant_credentials"
_VENDOR = _FORWARD / "nodes" / _NODE
_TABLE = "tenant_computer_providers"
_SIBLING = "tenant_inference_credentials"
_CREATE = "0012_create_tenant_computer_providers.sql"
_GRANT = "005_grant_tenant_projection_writer_tenant_computer_providers.sql"
_READ = "0013_grant_app_dashboard_select_tenant_computer_providers.sql"
# The git blobs of omnimarket's own files, which its Sibling Release Compatibility
# Gate compares with the ones vendored here. A change on one side moves both.
_BLOBS = {
    _CREATE: "903f53d9be14e538d1f3d4b9a73a4355047a24d5",
    _READ: "7f1c395b51e0194a12c4605d6162af89fff31a91",
}
_INSTANCES = sorted((_ROOT / "src/omnibase_infra/topology/instances").glob("*.yaml"))
_TOPOLOGY_FILES = [
    *sorted((_ROOT / "docker" / "catalog" / "database-topology").glob("*.yaml")),
    *_INSTANCES,
]


def _statements(filename: str) -> str:
    return "\n".join(
        line
        for line in (_VENDOR / filename).read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("--")
    )


@pytest.mark.parametrize("filename", sorted(_BLOBS))
def test_the_vendored_file_is_omnimarkets_file(filename: str) -> None:
    data = (_VENDOR / filename).read_bytes()
    blob = hashlib.sha1(
        b"blob %d\0" % len(data) + data, usedforsecurity=False
    ).hexdigest()
    assert blob == _BLOBS[filename]


@pytest.mark.parametrize(
    ("filename", "migration_class"),
    # Row level security makes 0012 forward-only, as for run_trace.
    [(_CREATE, "forward-only"), (_GRANT, "expand-only"), (_READ, "expand-only")],
)
def test_the_ledger_and_the_class_name_the_file_exactly(
    filename: str, migration_class: str
) -> None:
    path = f"nodes/{_NODE}/{filename}"
    ledger = (_FORWARD / "_ledger" / "application-migrations.tsv").read_text("utf-8")
    rows = [r.split("\t") for r in ledger.splitlines() if r.startswith(f"{path}\t")]
    assert rows == [
        [
            path,
            f"node:{_NODE}",
            f"node:{_NODE}",
            "tenant",
            f"node:{_NODE}:{filename}",
            hashlib.sha256((_VENDOR / filename).read_bytes()).hexdigest(),
        ]
    ]
    classes = yaml.safe_load(
        (_ROOT / "config" / "migration_classes.yaml").read_text("utf-8")
    )["migrations"]
    assert classes[f"forward/{path}"] == migration_class


def test_the_grant_runs_after_the_table_and_gives_no_delete() -> None:
    order = sorted(path.name for path in _VENDOR.glob("*.sql"))
    assert order.index(_CREATE) < order.index(_GRANT)
    grant = _statements(_GRANT)
    assert re.findall(r"GRANT ([A-Z, ]+) ON (\S+) TO (\w+);", grant) == [
        ("SELECT, INSERT, UPDATE", f"public.{_TABLE}", "tenant_projection_writer")
    ]


def test_the_dashboard_reader_gets_select_and_no_write() -> None:
    order = sorted(path.name for path in _VENDOR.glob("*.sql"))
    assert order.index(_CREATE) < order.index(_READ)
    assert re.findall(r"GRANT ([A-Z, ]+) ON (.+?) TO (\w+);", _statements(_READ)) == [
        ("SELECT", f"public.{_TABLE}", "app_dashboard"),
    ]


def test_the_table_has_no_place_for_a_key_or_an_address() -> None:
    body = re.search(r"\((.*?)\n\);", _statements(_CREATE), re.DOTALL)
    assert body is not None
    columns = [line.split()[0] for line in body[1].splitlines() if line.strip()]
    assert columns == [
        "tenant_id",
        "computer_id",
        "computer_name",
        "providers",
        "reported_at",
        "signed_out_at",
        "PRIMARY",
    ]


@pytest.mark.parametrize(
    "path", _TOPOLOGY_FILES, ids=lambda p: f"{p.parent.name}-{p.stem}"
)
def test_every_topology_with_the_saved_keys_also_has_the_computers(path: Path) -> None:
    def table_lists(node: object) -> list[list[str]]:
        if isinstance(node, dict):
            return [found for value in node.values() for found in table_lists(value)]
        if isinstance(node, list):
            if _SIBLING in node:
                return [node]
            return [found for value in node for found in table_lists(value)]
        return []

    lists = table_lists(yaml.safe_load(path.read_text("utf-8")))
    assert lists, "control: this topology names the saved keys"
    assert all(_TABLE in tables for tables in lists)


@pytest.mark.parametrize("profile", [path.stem for path in _INSTANCES])
def test_the_writer_of_saved_keys_starts_with_the_new_table(
    profile: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Only resolved, never opened. A deployed one names its DSN in the secret store.
    store = create_autospec(SecretResolver, instance=True)
    store.get_secret.return_value = SecretStr("postgresql://tenant.invalid/x")
    monkeypatch.setenv("ONEX_TENANT_DB_URL", "postgresql://tenant.invalid/x")
    monkeypatch.setenv("OMNINODE_INTERNAL_DB_URL", "postgresql://internal.invalid/x")
    tables = [
        ModelDbTableDeclaration(
            name=name,
            database_ref="application",
            schema="public",
            migration="0000.sql",
            access="read_write",
            role=name,
        )
        for name in (_SIBLING, _TABLE)
    ]
    resolved = resolve_standalone_projection_bindings(
        tables, load_topology_profile(profile), secret_resolver=store
    )
    assert resolved.write_binding_for(_TABLE) == resolved.write_binding_for(_SIBLING)

    unknown = tables[1].model_copy(update={"name": "a_table_nobody_declared"})
    with pytest.raises(ValueError, match="lacks declared"):
        resolve_standalone_projection_bindings(
            [tables[0], unknown],
            load_topology_profile(profile),
            secret_resolver=store,
        )
