# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A node-bound process must not join the kernel consumer groups of the main runtime.

``projection-claude-hook-events-writer`` runs the same kernel as
``omninode-runtime`` under ``KAFKA_INSTANCE_ID=runtime-main`` (so the hook-events
group keeps its committed offsets). The kernel's own consumers (contract
registry, plugins, savings, runtime-error triage) derive their group from
``config.name``, which both processes read from the same ``runtime_config.yaml``.
Both therefore joined ``<env>.<name>.<node>.consume.<ver>.__i.runtime-main.__t.<topic>``:
two members on a one-partition topic, one of them with an empty assignment, and
``/ready`` 503 whenever the writer won the join (OMN-18087, 18 of 192 groups
measured on the dev lane on 2026-11-01).

The kernel's consumer service name of a process bound to contracts by
``ONEX_RUNTIME_NODE_SELECTION`` carries the deployment's declared ``ONEX_GROUP_ID``,
so it owns its own kernel groups and keeps them when the selection changes. A
process that declares no group id is named by its selected contracts instead,
while the selected contract's own group (``package_name`` / contract name) is not
built from it and keeps ``runtime-main``. That ``bootstrap`` hands those names to its
consumers is asserted by ``test_kernel.py::TestBootstrap``.
"""

import re
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml

from omnibase_infra.enums import EnumConsumerGroupPurpose
from omnibase_infra.models import ModelNodeIdentity
from omnibase_infra.models.runtime.model_runtime_node_selection import (
    ENV_RUNTIME_NODE_SELECTION,
    ModelRuntimeNodeSelection,
)
from omnibase_infra.utils import apply_instance_discriminator, compute_consumer_group_id

pytestmark = [pytest.mark.unit]

CONFIG_NAME = "runtime_config"
INSTANCE_ID = "runtime-main"
WRITER_CONTRACT = "projection_claude_hook_events"
# The node names the kernel builds its own consumer identities for.
KERNEL_NODES = (
    "contract-registry",
    "node_savings_estimation_compute",
    "runtime-error-triage",
    CONFIG_NAME,
)
TOPIC_SUFFIX = ".__t.onex.evt.platform.contract-registered.v1"
# Spelled here so this module still imports at a merge base without the constant.
GROUP_ID_ENV = "ONEX_GROUP_ID"


def _kernel_group(selection: ModelRuntimeNodeSelection, node_name: str) -> str:
    """The effective group a kernel consumer of ``node_name`` joins on one topic."""
    identity = selection.kernel_identity("local", CONFIG_NAME, node_name, "1.0.0")
    base = compute_consumer_group_id(identity, EnumConsumerGroupPurpose.CONSUME)
    return apply_instance_discriminator(base, INSTANCE_ID) + TOPIC_SUFFIX


def _selection(raw: str) -> ModelRuntimeNodeSelection:
    return ModelRuntimeNodeSelection.from_env({ENV_RUNTIME_NODE_SELECTION: raw})


def test_writer_and_main_share_no_kernel_group() -> None:
    main = _selection("")
    writer = _selection(WRITER_CONTRACT)
    for node_name in KERNEL_NODES:
        assert _kernel_group(main, node_name) != _kernel_group(writer, node_name), (
            f"{node_name}: main runtime and writer join the same group, so one "
            "member of the one-partition topic holds an empty assignment"
        )


def test_unselected_process_keeps_its_existing_kernel_groups() -> None:
    """No selection changes nothing: the main runtime's 169 groups keep their offsets."""
    assert _selection("").consumer_service(CONFIG_NAME) == CONFIG_NAME
    assert _selection("").excluded == ()
    excluding = ModelRuntimeNodeSelection.from_env(
        {"ONEX_RUNTIME_NODE_EXCLUSION": WRITER_CONTRACT}
    )
    assert excluding.consumer_service(CONFIG_NAME) == CONFIG_NAME


def test_two_writers_of_different_contracts_do_not_collide() -> None:
    first = _selection("projection_claude_hook_events")
    second = _selection("projection_other")
    assert first.consumer_service(CONFIG_NAME) != second.consumer_service(CONFIG_NAME)


def test_kernel_identity_is_the_old_identity_when_nothing_is_selected() -> None:
    identity = _selection("").kernel_identity(
        "local", CONFIG_NAME, "contract-registry", None
    )
    assert identity == ModelNodeIdentity(
        env="local", service=CONFIG_NAME, node_name="contract-registry", version="v1"
    )
    assert _selection("").kernel_identity("local", None, "x", "1.0.0").service == (
        "onex-kernel"
    )


def test_multi_contract_selection_ignores_blanks_and_repeats() -> None:
    """The service name follows the parsed selection, not the raw env spelling."""
    spaced = _selection(" a , b ,a,, ")
    assert spaced.contracts == ("a", "b")
    assert spaced.consumer_service(CONFIG_NAME) == _selection("a,b").consumer_service(
        CONFIG_NAME
    )
    assert spaced.consumer_service(CONFIG_NAME) != _selection("a").consumer_service(
        CONFIG_NAME
    )


# Enough contracts that the group id passes the 255-character limit and is cut to a
# digest, which is the shape a large member has on a broker.
LARGE_SELECTION = tuple(f"projection_contract_{index:03d}" for index in range(120))


def _declared(contracts: tuple[str, ...], group_id: str) -> ModelRuntimeNodeSelection:
    return ModelRuntimeNodeSelection.from_env(
        {
            ENV_RUNTIME_NODE_SELECTION: ",".join(contracts),
            GROUP_ID_ENV: group_id,
        }
    )


@pytest.mark.parametrize(
    "changed",
    [
        (*LARGE_SELECTION, "projection_added"),
        LARGE_SELECTION[:-1],
        tuple(reversed(LARGE_SELECTION)),
    ],
    ids=["contract-added", "contract-removed", "contracts-reordered"],
)
def test_declared_group_id_keeps_kernel_groups_when_the_selection_changes(
    changed: tuple[str, ...],
) -> None:
    """A renamed group is left behind with no member and a lag that only grows."""
    before = _declared(LARGE_SELECTION, "onex-runtime-member")
    after = _declared(changed, "onex-runtime-member")
    for node_name in KERNEL_NODES:
        assert _kernel_group(before, node_name) == _kernel_group(after, node_name)


def test_members_with_different_group_ids_share_no_kernel_group() -> None:
    first = _declared(LARGE_SELECTION, "onex-runtime-member-a")
    second = _declared(LARGE_SELECTION, "onex-runtime-member-b")
    main = _selection("")
    for node_name in KERNEL_NODES:
        groups = {_kernel_group(s, node_name) for s in (first, second, main)}
        assert len(groups) == 3, node_name


def test_blank_group_id_names_the_member_by_its_contracts() -> None:
    blank = _declared((WRITER_CONTRACT,), "  ")
    assert blank.consumer_service(CONFIG_NAME) == f"{CONFIG_NAME}-{WRITER_CONTRACT}"


def test_unselected_process_ignores_its_declared_group_id() -> None:
    """The main runtime declares a group id too; its groups keep their names."""
    assert _declared((), "onex-runtime-main").consumer_service(CONFIG_NAME) == (
        CONFIG_NAME
    )


# A member compose file is one service rendered once per host row of the member
# table, so the rows, not the file, are the processes that declare an id.
MEMBER_ROWS = {
    "docker-compose.dev-projection-member.yml": ("members", "DEV_PROJECTION_MEMBER"),
    "docker-compose.dev-delegation-member.yml": (
        "delegation_members",
        "DEV_DELEGATION_MEMBER",
    ),
}


def _render_rows(
    docker: Path, file_name: str, environment: dict[str, object]
) -> Iterator[tuple[str, dict[str, object]]]:
    """The service environment once for each host row that renders it."""
    table, prefix = MEMBER_ROWS[file_name]
    spec = yaml.safe_load(
        (docker.parent / "config" / "dev_member_hosts.yaml").read_text()
    )
    for row in spec[table]:
        values = {
            f"{prefix}_HOST": str(row["host"]),
            f"{prefix}_HOSTNAME": str(row["hostname"]),
            f"{prefix}_NODE_SELECTION": ",".join(row.get("nodes", ())),
        }
        rendered: dict[str, object] = {}
        for key, value in environment.items():
            text = str(value)
            for name, replacement in values.items():
                text = re.sub(r"\$\{" + name + r"(?::[?-][^}]*)?\}", replacement, text)
            rendered[key] = text
        yield str(row["host"]), rendered


def _selected_services() -> Iterator[tuple[str, str, dict[str, object]]]:
    """Every process this repository declares with a node selection.

    Yields a label, the process it is (empty when the selection tells: a compose
    service and the catalog entry that renders it are one process) and its
    environment.
    """
    docker = Path(__file__).resolve().parents[3] / "docker"
    for path in sorted(docker.glob("docker-compose*.yml")):
        document = _ComposeLoader(path.read_text()).get_single_data()
        for name, service in (document.get("services") or {}).items():
            environment = (service or {}).get("environment") or {}
            if not isinstance(environment, dict) or (
                ENV_RUNTIME_NODE_SELECTION not in environment
            ):
                continue
            label = f"{path.name}:{name}"
            if path.name not in MEMBER_ROWS:
                yield label, "", environment
                continue
            for host, rendered in _render_rows(docker, path.name, environment):
                yield f"{label}@{host}", f"{label}@{host}", rendered
    for path in sorted((docker / "catalog" / "services").glob("*.yaml")):
        text = path.read_text()
        if f"{ENV_RUNTIME_NODE_SELECTION}:" in text:
            document = yaml.safe_load(text)
            yield (
                f"catalog:{path.name}",
                "",
                {
                    **(document.get("operational_defaults") or {}),
                    **(document.get("hardcoded_env") or {}),
                },
            )


class _ComposeLoader(yaml.SafeLoader):
    """Compose files may carry merge tags (``!reset``, ``!override``)."""


_ComposeLoader.add_multi_constructor("!", lambda _loader, _suffix, _node: None)


def test_every_selected_service_declares_its_own_group_id() -> None:
    """Two selected processes with one group id would join one set of groups."""
    owners: dict[str, set[str]] = {}
    for label, process, environment in _selected_services():
        group_id = str(environment.get(GROUP_ID_ENV) or "")
        assert group_id, f"{label} selects contracts and declares no group id"
        owners.setdefault(group_id, set()).add(
            process or str(environment[ENV_RUNTIME_NODE_SELECTION])
        )
    assert owners, "no selected service was found"
    shared = {key: value for key, value in owners.items() if len(value) > 1}
    assert not shared, f"one group id, several processes: {shared}"
