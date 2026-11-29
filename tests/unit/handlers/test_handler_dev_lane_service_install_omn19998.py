# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The dev branch install can name a compose service by a pinned compose file (OMN-19998).

omnibase_infra#6393 adds a new dev service (the settings store's own Valkey). A file
record only copies files into a running container, so nothing declared could start
a service that does not exist yet. A service record keeps the branch's compose file
by sha256 beside the record; the agent applies it with ``docker compose up`` of that
one service, re-applies it after every recreate until it expires, and removes the
service when it expires. Never a hand ``docker run``.
"""

from __future__ import annotations

import hashlib
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from omnibase_infra.enums.enum_dev_lane_branch_install_release_reason import (
    EnumDevLaneBranchInstallReleaseReason,
)
from omnibase_infra.handlers.handler_dev_lane_branch_install import (
    DevLaneBranchInstallRefusedError,
    HandlerDevLaneBranchInstall,
    StoreDevLaneBranchInstall,
    register,
    register_service,
    release,
)

pytestmark = pytest.mark.unit

PROJECT = "omnibase-infra"
SERVICE = "settings-store-valkey"
HEAD = "6393" * 10
COMPOSE_PATH = "docker/docker-compose.infra.yml"
LANE_FILES = ("/srv/infra/docker/docker-compose.infra.yml", "/srv/infra/docker/x.yml")
NOW = datetime(2026, 11, 29, 6, 0, tzinfo=UTC)
COMPOSE_BYTES = b"services:\n  settings-store-valkey:\n    image: valkey/valkey:8\n"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _done(argv: list[str], code: int = 0, out: str = "", err: str = ""):
    return subprocess.CompletedProcess(argv, code, out, err)


class _Docker:
    """A fake Docker: compose up creates the service container, rm removes it."""

    def __init__(self) -> None:
        self.container = ""
        self.calls: list[list[str]] = []
        self.up_fails = False
        self.rm_fails = False

    def recreate(self) -> None:
        self.container = ""

    def __call__(self, argv: list[str], timeout: float = 0.0):
        self.calls.append(list(argv))
        if argv[:2] == ["docker", "ps"]:
            return _done(argv, out=(self.container + "\n") if self.container else "")
        if argv[:2] == ["docker", "inspect"]:
            return _done(argv, out="running|healthy\n")
        if argv[:2] == ["docker", "compose"]:
            if "up" in argv:
                if self.up_fails:
                    return _done(argv, code=1, err="no such service")
                self.container = f"{7:064x}"
                return _done(argv)
            if "rm" in argv:
                if self.rm_fails:
                    return _done(argv, code=1, err="boom")
                self.container = ""
                return _done(argv)
        return _done(argv, code=1, err=f"unexpected {argv}")

    def compose_calls(self) -> list[list[str]]:
        return [c for c in self.calls if c[:2] == ["docker", "compose"]]


def _store(tmp_path: Path) -> StoreDevLaneBranchInstall:
    return StoreDevLaneBranchInstall(tmp_path / "state")


def _source(tmp_path: Path, data: bytes = COMPOSE_BYTES) -> Path:
    path = tmp_path / "compose-from-branch.yml"
    path.write_bytes(data)
    return path


def _register(tmp_path: Path, store: StoreDevLaneBranchInstall, **over):
    args: dict[str, object] = {
        "lane": "dev",
        "install_id": "settings-store-6393",
        "repo": "omnibase_infra",
        "pr": 6393,
        "branch": "omn-26700-settings-store",
        "head": HEAD,
        "ticket": "OMN-19998",
        "registered_by": "q-svcinst-184000",
        "service": SERVICE,
        "compose_path": COMPOSE_PATH,
        "compose_source": _source(tmp_path),
        "expires_at": NOW + timedelta(hours=48),
        "now": NOW,
    }
    args.update(over)
    return register_service(store, **args)


def _handler(store, docker, now=NOW):
    return HandlerDevLaneBranchInstall(
        store,
        PROJECT,
        run=docker,
        clock=lambda: now,
        sleep=lambda _s: None,
        compose_files=LANE_FILES,
    )


def test_register_keeps_the_pinned_bytes_and_the_record(tmp_path: Path) -> None:
    store = _store(tmp_path)
    install = _register(tmp_path, store)
    assert install.compose_sha256 == _sha(COMPOSE_BYTES)
    assert store.blobs.path(install.compose_sha256).read_bytes() == COMPOSE_BYTES
    assert store.load().service_installs == (install,)


@pytest.mark.parametrize(
    "over",
    [
        {"lane": "prod"},
        {"expires_at": NOW + timedelta(days=8)},
        {"expires_at": NOW - timedelta(hours=1)},
        {"expected_sha256": "0" * 64},
        {"head": "abc"},
    ],
)
def test_register_refuses(tmp_path: Path, over: dict) -> None:
    store = _store(tmp_path)
    with pytest.raises(DevLaneBranchInstallRefusedError):
        _register(tmp_path, store, **over)
    assert store.load().service_installs == ()


def test_register_refuses_a_duplicate_id_without_replace(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _register(tmp_path, store)
    with pytest.raises(DevLaneBranchInstallRefusedError):
        _register(tmp_path, store)


def test_check_is_read_only_and_reports_the_missing_service(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _register(tmp_path, store)
    docker = _Docker()
    receipt = _handler(store, docker).check()
    assert not receipt.ok
    assert receipt.readbacks[0].install_key == "settings-store-6393"
    assert docker.compose_calls() == []


def test_apply_starts_only_that_service_from_the_pinned_file(tmp_path: Path) -> None:
    store = _store(tmp_path)
    install = _register(tmp_path, store)
    docker = _Docker()
    receipt = _handler(store, docker).apply()
    assert receipt.ok
    (up,) = docker.compose_calls()
    blob = str(store.blobs.path(install.compose_sha256))
    assert up[:4] == ["docker", "compose", "-p", PROJECT]
    assert up.count("-f") == 2
    assert blob in up and LANE_FILES[0] not in up and LANE_FILES[1] in up
    assert up[-4:] == ["up", "-d", "--no-deps", SERVICE]
    assert not any(c[:2] == ["docker", "run"] for c in docker.calls)
    assert receipt.readbacks[0].state.value == "reapplied"


def test_apply_reapplies_after_every_recreate_and_not_when_present(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    _register(tmp_path, store)
    docker = _Docker()
    handler = _handler(store, docker)
    handler.apply()
    handler.apply()
    assert len(docker.compose_calls()) == 1
    docker.recreate()
    assert handler.apply().ok
    assert len(docker.compose_calls()) == 2


def test_apply_fails_loudly_when_compose_up_fails(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _register(tmp_path, store)
    docker = _Docker()
    docker.up_fails = True
    receipt = _handler(store, docker).apply()
    assert not receipt.ok
    assert receipt.readbacks[0].state.value == "failed"


def test_apply_refuses_a_corrupt_stored_file(tmp_path: Path) -> None:
    store = _store(tmp_path)
    install = _register(tmp_path, store)
    store.blobs.path(install.compose_sha256).write_bytes(b"services: {}\n")
    docker = _Docker()
    receipt = _handler(store, docker).apply()
    assert not receipt.ok
    assert docker.compose_calls() == []


def test_apply_without_the_lane_compose_files_fails_not_guesses(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    _register(tmp_path, store)
    docker = _Docker()
    handler = HandlerDevLaneBranchInstall(
        store, PROJECT, run=docker, clock=lambda: NOW, sleep=lambda _s: None
    )
    assert not handler.apply().ok
    assert docker.compose_calls() == []


def test_expiry_removes_the_service_then_drops_the_record(tmp_path: Path) -> None:
    store = _store(tmp_path)
    install = _register(tmp_path, store)
    docker = _Docker()
    _handler(store, docker).apply()
    later = NOW + timedelta(hours=49)
    released = _handler(store, docker, later).release_due()
    assert [r.reason.value for r in released] == ["expired"]
    rm = [c for c in docker.compose_calls() if "rm" in c]
    assert len(rm) == 1
    assert rm[0][-4:] == ["rm", "-s", "-f", SERVICE]
    assert docker.container == ""
    assert store.load().service_installs == ()
    assert not store.blobs.path(install.compose_sha256).exists()


def test_expired_record_stays_when_the_removal_fails(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _register(tmp_path, store)
    docker = _Docker()
    _handler(store, docker).apply()
    docker.rm_fails = True
    later = NOW + timedelta(hours=49)
    assert _handler(store, docker, later).release_due() == ()
    assert len(store.load().service_installs) == 1


def test_a_file_record_keeps_the_service_records(tmp_path: Path) -> None:
    store = _store(tmp_path)
    service = _register(tmp_path, store)
    handler_file = tmp_path / "h.py"
    handler_file.write_text("x = 1\n")
    register(
        store,
        lane="dev",
        install_id="omnimarket-file-1",
        repo="omnimarket",
        pr=1,
        branch="b",
        head=HEAD,
        ticket="OMN-19998",
        registered_by="lane",
        services=["omninode-runtime"],
        sources={"/app/h.py": handler_file},
        expires_at=NOW + timedelta(hours=1),
        now=NOW,
    )
    records = store.load()
    assert records.service_installs == (service,)
    assert len(records.installs) == 1


def test_operator_release_of_a_service_record(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _register(tmp_path, store)
    done = release(
        store,
        "settings-store-6393",
        EnumDevLaneBranchInstallReleaseReason.OPERATOR,
        "test",
        now=NOW,
    )
    assert done is not None
    assert store.load().service_installs == ()


def test_cli_registers_and_applies_a_service(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from omnibase_infra.handlers.handler_dev_lane_branch_install import main

    state = tmp_path / "state"
    src = _source(tmp_path)
    docker = _Docker()
    common = ["--state-dir", str(state)]
    assert (
        main(
            [
                "register-service",
                *common,
                "--lane",
                "dev",
                "--repo",
                "omnibase_infra",
                "--pr",
                "6393",
                "--branch",
                "b",
                "--head",
                HEAD,
                "--ticket",
                "OMN-19998",
                "--registered-by",
                "lane",
                "--service",
                SERVICE,
                "--compose-path",
                COMPOSE_PATH,
                "--compose-source",
                str(src),
                "--expires-in-hours",
                "48",
            ],
            run=docker,
        )
        == 0
    )
    code = main(
        [
            "apply",
            *common,
            "--compose-project",
            PROJECT,
            *[a for f in LANE_FILES for a in ("-f", f)],
        ],
        run=docker,
        sleep=lambda _s: None,
    )
    assert code == 0
    assert "RECEIPT" in capsys.readouterr().out
    assert len(docker.compose_calls()) == 1


def test_declared_repos_names_a_service_record_repo(tmp_path: Path) -> None:
    from omnibase_infra.nodes.node_dev_roll_events_effect.runtime_dev_registered_installs import (
        declared_repos,
    )

    store = _store(tmp_path)
    _register(tmp_path, store)
    assert declared_repos(tmp_path / "state", None) == ["omnibase_infra"]


RUNTIME = "omninode-runtime"


def test_in_job_apply_starts_a_missing_service_record_and_leaves_a_running_one(
    tmp_path: Path,
) -> None:
    """The window's in-job apply of the runtime also starts a service record with no container."""
    from omnibase_infra.nodes.node_dev_roll_events_effect.runtime_dev_service_installs import (
        apply_service_installs,
    )

    store = _store(tmp_path)
    _register(tmp_path, store)
    docker = _Docker()
    receipt = apply_service_installs(
        tmp_path / "state",
        PROJECT,
        RUNTIME,
        run=docker,
        clock=lambda: NOW,
        sleep=lambda _s: None,
        compose_files=LANE_FILES,
    )
    assert receipt.ok
    (up,) = docker.compose_calls()
    assert up[-4:] == ["up", "-d", "--no-deps", SERVICE]
    assert docker.container != ""
    assert receipt.readbacks[0].state.value == "reapplied"
    again = apply_service_installs(
        tmp_path / "state",
        PROJECT,
        RUNTIME,
        run=docker,
        clock=lambda: NOW,
        sleep=lambda _s: None,
        compose_files=LANE_FILES,
    )
    assert again.ok
    assert len(docker.compose_calls()) == 1, "a running service is not restarted"
    assert store.load().service_installs != (), "the shared records are not edited"


def test_in_job_entry_cli_takes_the_lane_compose_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from omnibase_infra.nodes.node_dev_roll_events_effect import (
        runtime_dev_service_installs as entry,
    )

    store = _store(tmp_path)
    _register(tmp_path, store)
    args = [
        "--state-dir",
        str(tmp_path / "state"),
        "--compose-project",
        "omnibase-infra-prod",
        "--service",
        RUNTIME,
    ]
    # a prod project is still refused, with or without compose files
    assert entry.main([*args, "--compose-file", LANE_FILES[0]]) != 0
    assert "REFUSED" in capsys.readouterr().out


def test_roll_step_applies_for_a_state_dir_with_only_a_service_record(
    tmp_path: Path,
) -> None:
    from omnibase_infra.handlers.handler_dev_boot_guard import _declares_installs_for

    store = _store(tmp_path)
    assert not _declares_installs_for(tmp_path / "state", RUNTIME)
    _register(tmp_path, store)
    assert _declares_installs_for(tmp_path / "state", RUNTIME)
