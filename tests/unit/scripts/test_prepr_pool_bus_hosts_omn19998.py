# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Any lab host the bus advertises can take a pre-merge proof (OMN-19998).

The landing controller's prover returned INCONCLUSIVE or no_host for a day
because the pool was three fixed members (one isolated host and two pre-PR
slots), and the isolated slot's host ports were fixed: one neighbour stack
listening on the slot's broker port read ``BUSY 1 listeners on the slot ports``
for 29 hours (the last prover job ended ``stopped:no_host``). These tests hold the driver
to the two changes that end that:

* a host the caller names with ``--bus-host NAME=TARGET`` (the prover takes them
  from the lab-work capacity advertisements) is an isolated member, unless the
  pool table already declares that machine, whose entry (an exclusion included)
  wins;
* an isolated member whose slot ports are taken moves its whole stack to the
  first port block the table's ``port_offsets`` leaves free, and the run carries
  the moved ports, so a neighbour's listener no longer takes a host out of the pool.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from typing import Any

import pytest

from omnibase_infra.docker.catalog.generator import (
    generate_compose,
)
from omnibase_infra.docker.catalog.resolver import CatalogResolver
from omnibase_infra.models.docker.model_local_env_file import (
    GENERATED,
    OVERLAY_KEY,
    ModelLocalEnvFile,
)
from omnibase_infra.models.docker.model_published_port import (
    HOST_PORT_OFFSET_ENV,
    REDPANDA_EXTERNAL_PORT,
)
from tests.helpers.prepr_pool_overlay import pool_overlay_env
from tests.unit.scripts.test_prepr_runtime_pool_omn18893 import (
    CFG,
    NOW,
    FakeHost,
    FakeTransport,
    _params,
    pool,
)

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("pool_overlay_env")]

CATALOG_DIR = str(Path(__file__).resolve().parents[3] / "docker" / "catalog")


class ListeningHost(FakeHost):
    def __init__(
        self, listening: tuple[int, ...] = (), projects: str = "", **kw: Any
    ) -> None:
        super().__init__(**kw)
        self.listening = listening
        self.projects = projects or "neighbour-lane:7,"


class ListeningTransport(FakeTransport):
    """The probe also prints every listening port, as the driver's probe does."""

    def __init__(self, hosts: dict[str, FakeHost]) -> None:
        super().__init__(hosts)
        self.env_files: dict[str, str] = {}

    def run(self, host: Any, command: str, timeout: float) -> tuple[int, str]:
        h = self.hosts.get(host.name)
        if "CORES=$(getconf" in command and isinstance(h, ListeningHost) and h.online:
            ports = set(host.ports)
            taken = [p for p in h.listening if p in ports]
            return 0, (
                f"CORES={h.cores}\nLOAD={h.load}\nSLOT={h.slot}\nLISTEN={len(taken)}\n"
                f"LISTENING={','.join(str(p) for p in h.listening)},\n"
                f"PROJECTS={h.projects}\nLEASE={h.lease or ''}\n"
            )
        return super().run(host, command, timeout)

    def put(self, host: Any, local: Path, remote: str) -> int:
        if remote.endswith("params.env"):
            self.env_files[host.name] = local.read_text(encoding="utf-8")
        return super().put(host, local, remote)


def _offsets(*offsets: int) -> Any:
    return dataclasses.replace(CFG, port_offsets=offsets)


# ------------------------------------------------------------------ bus members


def test_a_bus_host_joins_the_pool_as_an_isolated_member() -> None:
    cfg = pool.with_bus_hosts(_offsets(0, 1000), ["bus-a=bus-a"])
    member = cfg.host("bus-a")
    assert member.status == "pool" and member.kind == "isolated"
    assert member.ssh_target == "bus-a" and member.surface == "bus-a-runtime"
    assert member.compose_project == CFG.compose_project
    assert member.ports == CFG.ports
    assert member.positive_control == pool.AUTO_POSITIVE_CONTROL


def test_the_pool_table_wins_over_a_bus_host_for_a_machine_it_declares() -> None:
    # pool-c is excluded in the table and pool-a is a member: the bus never adds a
    # second member on either machine, by name or by ssh target
    cfg = pool.with_bus_hosts(CFG, ["pool-c=192.0.2.21", "a2=192.0.2.11", "pool-a=x"])
    assert [h.name for h in cfg.hosts] == [h.name for h in CFG.hosts]


@pytest.mark.parametrize(
    "spec", ["bus-a", "=bus-a", "bus-a=", "h 051=bus-a", "bus-a=a b"]
)
def test_a_malformed_bus_host_is_refused(spec: str) -> None:
    with pytest.raises(ValueError, match="--bus-host"):
        pool.with_bus_hosts(CFG, [spec])


def test_an_auto_control_is_the_busiest_running_project_on_the_host() -> None:
    cfg = pool.with_bus_hosts(_offsets(0), ["bus-a=bus-a"])
    hosts = {
        "bus-a": ListeningHost(
            cores=80, load=20.0, projects="ci-runner:15,neighbour-stack:2,"
        )
    }
    states = {
        s.host.name: s for s in pool.survey(cfg, ListeningTransport(hosts), {}, NOW)
    }
    assert states["bus-a"].verdict == "FREE", states["bus-a"].detail
    assert states["bus-a"].host.positive_control == "ci-runner"


def test_an_auto_control_with_nothing_running_is_busy() -> None:
    cfg = pool.with_bus_hosts(_offsets(0), ["bus-a=bus-a"])
    hosts = {"bus-a": ListeningHost(projects="(none):3,")}
    (state,) = [
        s
        for s in pool.survey(cfg, ListeningTransport(hosts), {}, NOW)
        if s.host.name == "bus-a"
    ]
    assert state.verdict == "BUSY" and "positive control" in state.detail


# ------------------------------------------------------------------ port blocks


def test_a_neighbour_on_a_slot_port_moves_the_slot_to_a_free_block() -> None:
    # the recorded reading: one neighbour listening on the slot's broker port
    hosts = {"pool-d": ListeningHost(listening=(22, 19092))}
    cfg = _offsets(0, 1000, 2000)
    (state,) = [
        s
        for s in pool.survey(cfg, ListeningTransport(hosts), {}, NOW)
        if s.host.name == "pool-d"
    ]
    assert state.verdict == "FREE", state.detail
    assert state.host.port_offset == 1000
    assert state.host.ports == tuple(p + 1000 for p in CFG.ports)
    assert (state.host.main_port, state.host.effects_port) == (9085, 9086)
    assert "ports moved by 1000" in state.detail


def test_the_next_block_is_taken_when_the_first_moved_one_is_also_taken() -> None:
    hosts = {"pool-d": ListeningHost(listening=(19092, 9086))}
    (state,) = [
        s
        for s in pool.survey(
            _offsets(0, 1000, 2000), ListeningTransport(hosts), {}, NOW
        )
        if s.host.name == "pool-d"
    ]
    assert state.verdict == "FREE" and state.host.port_offset == 2000


def test_with_every_block_taken_the_host_stays_busy() -> None:
    hosts = {"pool-d": ListeningHost(listening=(19092, 20092))}
    (state,) = [
        s
        for s in pool.survey(_offsets(0, 1000), ListeningTransport(hosts), {}, NOW)
        if s.host.name == "pool-d"
    ]
    assert state.verdict == "BUSY" and "listeners on the slot ports" in state.detail


def test_a_pre_pr_slot_is_never_moved() -> None:
    slot = CFG.host("pool-c-slot-1")
    hosts = {"pool-c-slot-1": ListeningHost(listening=(slot.ports[0],))}
    (state,) = [
        s
        for s in pool.survey(_offsets(0, 1000), ListeningTransport(hosts), {}, NOW)
        if s.host.name == "pool-c-slot-1"
    ]
    assert state.verdict == "BUSY" and state.host.port_offset == 0


def test_a_probe_without_the_listening_line_is_not_moved() -> None:
    # an older probe output: the count alone cannot show a free block
    hosts = {"pool-d": FakeHost(listen=1)}
    (state,) = [
        s
        for s in pool.survey(_offsets(0, 1000), FakeTransport(hosts), {}, NOW)
        if s.host.name == "pool-d"
    ]
    assert state.verdict == "BUSY"


def test_a_moved_run_carries_its_ports_and_offset_to_the_host(tmp_path: Path) -> None:
    cfg = pool.with_bus_hosts(_offsets(0, 1000), ["bus-a=bus-a"])
    hosts: dict[str, FakeHost] = {
        "bus-a": ListeningHost(cores=80, listening=(19092,), projects="ci-runner:15,")
    }
    tp = ListeningTransport(hosts)
    _code, text = pool.run_proof(
        cfg,
        tp,
        _params(tmp_path),
        "me",
        60,
        "bus-a",
        [],
        now_fn=lambda: NOW,
        log=lambda s: None,
    )
    env = tp.env_files["bus-a"]
    assert f"export {HOST_PORT_OFFSET_ENV}=1000" in env.splitlines()
    assert "export REDPANDA_EXTERNAL_PORT=20092" in env.splitlines()
    assert "MAIN_PORT=9085" in env and "EFFECTS_PORT=9086" in env
    assert "SLOT_PORTS='6436|20092|17379|9085|9086'" in env
    assert "POSITIVE_CONTROL=ci-runner" in env
    assert text.startswith("LAB PROOF "), text


def test_params_cannot_set_the_moved_render() -> None:
    assert {"ONEX_HOST_PORT_OFFSET", "REDPANDA_EXTERNAL_PORT"} <= set(
        pool.RESERVED_PARAMS
    )


def test_an_unmoved_run_exports_nothing(tmp_path: Path) -> None:
    hosts: dict[str, FakeHost] = {"pool-d": ListeningHost()}
    tp = ListeningTransport(hosts)
    pool.run_proof(
        _offsets(0, 1000),
        tp,
        _params(tmp_path),
        "me",
        60,
        "pool-d",
        [],
        now_fn=lambda: NOW,
        log=lambda s: None,
    )
    assert "export " not in tp.env_files["pool-d"]
    assert "MAIN_PORT=8085" in tp.env_files["pool-d"]


def test_the_broker_port_constant_is_the_catalogs() -> None:
    resolved = CatalogResolver(catalog_dir=CATALOG_DIR).resolve(bundles=["local"])
    ports = resolved.manifests["redpanda"].ports
    assert ports is not None and ports.external == REDPANDA_EXTERNAL_PORT


def test_the_health_gate_reads_the_members_own_ports() -> None:
    # a moved member's runtimes answer on 9085/9086; the base-control gate must
    # read those checks, not health_8085/health_8086
    src = Path(pool.__file__).read_text(encoding="utf-8")
    assert 'rb.checks.get("health_8085"' not in src


# ------------------------------------------------------------------ the render


def test_the_render_moves_every_published_port_by_the_offset() -> None:
    resolved = CatalogResolver(catalog_dir=CATALOG_DIR).resolve(bundles=["local"])
    base = generate_compose(resolved, environment={})
    moved = generate_compose(resolved, environment={HOST_PORT_OFFSET_ENV: "1000"})

    def published(compose: dict[str, Any]) -> dict[str, list[str]]:
        return {
            name: list(svc["ports"])
            for name, svc in compose["services"].items()
            if svc.get("ports")
        }

    before, after = published(base), published(moved)
    assert before and before.keys() == after.keys()
    for name, ports in before.items():
        for b, a in zip(ports, after[name], strict=True):
            *bh, bp, bc = b.split(":")
            *ah, ap, ac = a.split(":")
            assert (ah, int(ap), ac) == (bh, int(bp) + 1000, bc), name


@pytest.mark.parametrize("bad", ["-1", "x", "70000"])
def test_a_bad_offset_is_refused(bad: str) -> None:
    resolved = CatalogResolver(catalog_dir=CATALOG_DIR).resolve(bundles=["local"])
    with pytest.raises(ValueError, match=HOST_PORT_OFFSET_ENV):
        generate_compose(resolved, environment={HOST_PORT_OFFSET_ENV: bad})


# ------------------------------------------------------------------ no make on the host

REPO = Path(__file__).resolve().parents[3]


def _env(path: Path) -> dict[str, str]:
    return dict(
        ln.split("=", 1)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if "=" in ln and not ln.startswith("#")
    )


def test_the_prove_script_never_runs_make() -> None:
    # the two largest lab hosts have no make: `make: command not found` left no env file
    from tests.unit.scripts.test_prepr_runtime_pool_omn18893 import PROVE_SH

    code = [ln.strip() for ln in PROVE_SH.read_text(encoding="utf-8").splitlines()]
    assert not [ln for ln in code if ln.startswith("make ") or "&& make " in ln]
    assert any("ModelLocalEnvFile" in ln for ln in code)


def test_the_local_env_file_is_written_from_the_template(tmp_path: Path) -> None:
    env_file, overlay = (
        tmp_path / "w" / "local.env",
        tmp_path / "w" / "local.bifrost.yaml",
    )
    done = ModelLocalEnvFile.write(REPO, env_file, overlay)
    assert len(done) == 2 and "Wrote env file" in done[1]
    values = _env(env_file)
    assert all(re.fullmatch(r"[0-9a-f]{64}", values[k]) for k in GENERATED)
    assert len({values[k] for k in GENERATED}) == len(GENERATED)
    assert values[OVERLAY_KEY] == str(overlay)
    assert (
        overlay.read_bytes()
        == (REPO / "docker/lane-overlays/local.bifrost.example.yaml").read_bytes()
    )
    assert env_file.stat().st_mode & 0o777 == 0o600
    template = _env(REPO / "docker/local.env.example")
    assert values.keys() == template.keys()


def test_an_existing_env_file_only_gains_the_passwords_it_lacks(tmp_path: Path) -> None:
    env_file, overlay = tmp_path / "local.env", tmp_path / "local.bifrost.yaml"
    env_file.write_text(
        "POSTGRES_PASSWORD=mine\nOMNINODE_RUNTIME_PASSWORD=kept", encoding="utf-8"
    )
    overlay.write_text("kept: true\n", encoding="utf-8")
    ModelLocalEnvFile.write(REPO, env_file, overlay)
    values = _env(env_file)
    assert values["POSTGRES_PASSWORD"] == "mine"
    assert values["OMNINODE_RUNTIME_PASSWORD"] == "kept"
    assert re.fullmatch(r"[0-9a-f]{64}", values["REDPANDA_SUPERUSER_PASSWORD"])
    assert "VALKEY_PASSWORD" not in values
    assert overlay.read_text(encoding="utf-8") == "kept: true\n"
