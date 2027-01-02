# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A register names the store the deploy agent reads, or is refused (OMN-19998).

Twice on 2026-11-29 a lane registered with ``--state-dir jobs-dev/branch-installs``;
the record landed in ``jobs-dev/branch-installs/branch-installs`` which the agent
never reads, so it silently never applied.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from omnibase_infra.handlers import handler_dev_lane_branch_install as bi
from omnibase_infra.handlers.handler_dev_lane_branch_install import (
    StoreDevLaneBranchInstall,
)

pytestmark = pytest.mark.unit

HEAD = "8020dbdcc9a4961cdc5684d14c63b3bc024eef30"
PATH = "/app/.venv/lib/python3.12/site-packages/omnimarket/x/handler.py"


def _argv(src: Path, state_dir: Path | None) -> list[str]:
    argv = ["register"]
    if state_dir is not None:
        argv += ["--state-dir", str(state_dir)]
    argv += [
        "--lane", "dev", "--repo", "omnimarket", "--branch", "b", "--head", HEAD,
        "--ticket", "OMN-19998", "--registered-by", "lane-x",
        "--service", "omninode-runtime", "--expires-in-hours", "24",
        "--file", f"{PATH}={src}",
    ]  # fmt: skip
    return argv


@pytest.fixture
def src(tmp_path: Path) -> Path:
    path = tmp_path / "h.py"
    path.write_bytes(b"# fix\n")
    return path


@pytest.fixture
def agent_dir(tmp_path: Path) -> Path:
    return tmp_path / "state" / "jobs-dev"


def _env(agent_dir: Path) -> dict[str, str]:
    return {bi.ENV_AGENT_STATE_DIR: str(agent_dir)}


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(("jobs-dev", "branch-installs"), id="896-nested-store-root"),
        pytest.param(
            ("jobs-dev", "branch-installs", "branch-installs"), id="895-double-nested"
        ),
        pytest.param(("jobs",), id="legacy-jobs-store"),
    ],
)
def test_register_with_a_store_the_agent_does_not_read_is_refused(
    tmp_path: Path,
    src: Path,
    agent_dir: Path,
    bad: tuple[str, ...],
    capsys: pytest.CaptureFixture[str],
) -> None:
    wrong = tmp_path.joinpath("state", *bad)

    code = bi.main(_argv(src, wrong), env=_env(agent_dir))

    out = capsys.readouterr().out
    assert code == bi.EXIT_REFUSED
    assert out.startswith("REFUSED")
    assert f"--state-dir {agent_dir}" in out
    assert not wrong.exists()
    assert not agent_dir.exists()


def test_register_with_the_agents_state_dir_is_written_where_the_agent_reads(
    src: Path, agent_dir: Path
) -> None:
    assert bi.main(_argv(src, agent_dir), env=_env(agent_dir)) == bi.EXIT_OK
    assert len(StoreDevLaneBranchInstall(agent_dir).load().installs) == 1


def test_register_without_state_dir_resolves_the_agents_declared_one(
    src: Path, agent_dir: Path
) -> None:
    assert bi.main(_argv(src, None), env=_env(agent_dir)) == bi.EXIT_OK
    assert len(StoreDevLaneBranchInstall(agent_dir).load().installs) == 1


def test_declared_dir_is_read_from_the_installed_unit_when_env_names_none(
    tmp_path: Path, src: Path, agent_dir: Path
) -> None:
    unit = tmp_path / "deploy-agent-dev.service"
    unit.write_text(
        'Environment="DEPLOY_AGENT_ENV_PROTECTED=PATH DEPLOY_AGENT_STATE_DIR"\n'
        f"Environment=DEPLOY_AGENT_STATE_DIR={agent_dir}\n"
    )

    code = bi.main([*_argv(src, None), f"--agent-unit-file={unit}"], env={})

    assert code == bi.EXIT_OK
    assert len(StoreDevLaneBranchInstall(agent_dir).load().installs) == 1


def test_register_refuses_when_no_declared_state_dir_resolves(
    tmp_path: Path, src: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = bi.main(
        [
            *_argv(src, tmp_path / "state" / "jobs-dev"),
            f"--agent-unit-file={tmp_path / 'absent.service'}",
        ],
        env={},
    )

    assert code == bi.EXIT_REFUSED
    assert bi.ENV_AGENT_STATE_DIR in capsys.readouterr().out


def test_release_still_reaches_a_nested_orphan_store(
    tmp_path: Path, src: Path, agent_dir: Path
) -> None:
    nested = agent_dir / "branch-installs"
    store = StoreDevLaneBranchInstall(nested)
    from datetime import UTC, datetime, timedelta

    now = datetime.now(UTC)
    bi.register(
        store, lane="dev", install_id="orphan", repo="omnimarket", pr=None,
        branch="b", head=HEAD, ticket="OMN-19998", registered_by="x",
        services=["omninode-runtime"], sources={PATH: src},
        expires_at=now + timedelta(hours=1), now=now,
    )  # fmt: skip

    code = bi.main(
        ["release", "--state-dir", str(nested), "--id", "orphan", "--reason", "orphan"],
        env=_env(agent_dir),
    )

    assert code == bi.EXIT_OK
    assert store.load().installs == ()
