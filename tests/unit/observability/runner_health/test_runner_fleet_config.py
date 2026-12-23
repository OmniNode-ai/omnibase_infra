# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Tests for authoritative runner fleet configuration."""

from __future__ import annotations

import re
import shlex
from pathlib import Path
from urllib.parse import urlsplit

import pytest
import yaml
from pydantic import ValidationError

from omnibase_infra.observability.runner_health.model_runner_fleet_config import (
    load_runner_fleet_config,
)
from tests.ci._runner_compose_text import RUNNER_HOME, read_runner_compose

REPO_ROOT = Path(__file__).parents[4]


def test_runner_fleet_config_loads_from_repo_config() -> None:
    config = load_runner_fleet_config(REPO_ROOT / "config" / "runner_fleet.yaml")

    assert config.github_org == "OmniNode-ai"
    assert config.runner_host == "omninode-pc.tail75df5e.ts.net"
    assert config.runner_group == "omnibase-ci"
    assert config.runner_name_prefix == "omninode-runner"
    # OMN-18411: capped 88 -> 60 after a CI burst drove one-minute load to
    # 100.9 on the 32-core host -- the registered runner count is the
    # worst-case concurrent-job ceiling. OMN-19077 proposed capping 60 -> 40
    # after 58 concurrent jobs drove IO pressure to 52.8 and crashed dockerd;
    # operator ruling 2026-09-24 (ROLLING_WORK_LEDGER.md:3794) kept the fleet
    # at 60 and fixed the incident with the aggregate omnirunners.slice
    # cgroup instead. All 60 are always-on steady-state (no burst tier), so
    # burst_count == expected_count. OMN-19895 (operator consent
    # ROLLING_WORK_LEDGER.md:13156) SPREAD the 60 across two hosts: these
    # scalars are the primary host's 44, and .202's omnipc2-ci-runner pool
    # carries the other 16, so the action fleet's declared total stays 60.
    # OMN-19077 (operator consent ROLLING_WORK_LEDGER.md:66460) cut the
    # primary host's share 44 -> 10, so the declared total was 26. OMN-22111
    # declares h053's 8 `omnibase-ci` runners before the primary share is
    # lowered (OMN-19998 resized it from 8 to 5), so it is 31 until `--retire-surplus` follows the proof.
    # OMN-22898 (operator, 2026-11-09: the primary host swaps all the time, take
    # its CI runners off first) cut the primary host's share 10 -> 0 once the
    # 16 runners of the second amd64 host and the 5 `hp053-ci-runner` carried its labels, so
    # the declared total is 16 + 5 = 21.
    # OMN-25674 declares the 16 runners h051 takes over from the second amd64 host before its
    # 16 are drained (make before break), so it is 16 + 16 + 5 = 37 until the
    # pool there is removed, and 21 again after.
    assert config.expected_count == 0
    assert config.burst_count == 0
    assert config.declared_total("action") == 44


def test_runner_compose_matches_configured_count() -> None:
    config = load_runner_fleet_config(REPO_ROOT / "config" / "runner_fleet.yaml")
    compose = yaml.safe_load(
        read_runner_compose(REPO_ROOT / "docker" / "docker-compose.runners.yml")
    )

    services = compose["services"]
    steady_runner_services = [
        name
        for name, definition in services.items()
        if re.fullmatch(rf"{config.runner_name_prefix}-\d+", name)
        and "profiles" not in definition
    ]
    all_runner_services = [
        name
        for name in services
        if re.fullmatch(rf"{config.runner_name_prefix}-\d+", name)
    ]

    assert len(steady_runner_services) == config.expected_count
    assert len(all_runner_services) == config.burst_count


def test_primary_host_declares_only_its_host_specific_runners() -> None:
    """OMN-22898: the primary host declares no general runner, and every
    host-specific runner it carries is still declared in the config and the
    compose file, so removing the general pool took nothing else with it.
    """
    config = load_runner_fleet_config(REPO_ROOT / "config" / "runner_fleet.yaml")
    compose = yaml.safe_load(
        read_runner_compose(REPO_ROOT / "docker" / "docker-compose.runners.yml")
    )
    primary = config.primary_host()
    assert primary.expected_count == 0
    pools = {pool.runner_name_prefix: pool.expected_count for pool in primary.pools}
    assert pools == {
        "omninode-verify-runner": 3,
        "omninode-customer-plane-runner": 2,
    }
    assert set(compose["services"]) == {
        "omninode-deploy-runner",
        "omninode-prod-deploy-runner-1",
        *(f"omninode-verify-runner-{n}" for n in range(1, 4)),
        *(f"omninode-customer-plane-runner-{n}" for n in range(1, 3)),
    }
    # The general runners are not gone from the fleet, they are on the hosts
    # that carry the same labels.
    action_hosts = {
        host.host for host in config.hosts if host.declared_count("action") > 0
    }
    # OMN-25674: h051 declares the pool that takes over the second amd64 host's capacity.
    second_host = next(
        host
        for host in config.hosts
        if host.host not in {"h051", "h053"} and host.declared_count("action") > 0
    )
    assert action_hosts == {"h051", "h053", second_host.host}
    assert config.runner_host not in action_hosts


def test_runner_compose_resource_limits_match_live_capacity() -> None:
    compose = yaml.safe_load(
        read_runner_compose(REPO_ROOT / "docker" / "docker-compose.runners.yml")
    )

    base = compose["x-runner-base"]
    assert base["mem_limit"] == "6g"
    assert base["memswap_limit"] == "12g"
    assert base["cpus"] == "2.0"
    assert base["pids_limit"] == 4096


def test_runner_compose_has_fleet_uv_concurrency_cap() -> None:
    """OMN-14027 C3: the x-runner-env anchor pins the uv download/build/install
    concurrency ceiling and the 600s HTTP timeout as FLEET defaults so the raw
    ``uv sync`` paths that bypass the hardened setup-python-uv composite
    (OMN-14193) inherit the stampede cap too.

    The value is the deliberate pre-cache fail-safe of 1: the composite already
    pins ``${...:-1}`` = 1, so a fleet default of 1 keeps that proven-safe path
    UNCHANGED while capping the currently-uncapped raw-uv paths down from uv's
    built-in default. A fleet default of 2 would loosen the composite path.
    """
    compose = yaml.safe_load(
        read_runner_compose(REPO_ROOT / "docker" / "docker-compose.runners.yml")
    )
    env = compose["x-runner-base"]["environment"]
    assert env["UV_CONCURRENT_DOWNLOADS"] == "1"
    assert env["UV_CONCURRENT_BUILDS"] == "1"
    assert env["UV_CONCURRENT_INSTALLS"] == "1"
    assert env["UV_HTTP_TIMEOUT"] == "600"


def test_runner_compose_pypi_index_wiring_stays_inert() -> None:
    """OMN-14027 C1: the fleet-wide PyPI cache index wiring must stay INERT
    (commented out) until the soak-gated rollout. A merged, active
    ``UV_DEFAULT_INDEX`` would point all 88 runners at a cache host that is not
    yet stood up. This guards against accidentally activating the egress cache
    from the design/canary PR.
    """
    raw = read_runner_compose(REPO_ROOT / "docker" / "docker-compose.runners.yml")
    compose = yaml.safe_load(raw)
    env = compose["x-runner-base"]["environment"]
    # Not an active env key...
    assert "UV_DEFAULT_INDEX" not in env
    assert "PIP_INDEX_URL" not in env
    # ...but the shovel-ready wiring exists as an inert comment.
    assert "# UV_DEFAULT_INDEX:" in raw


def test_runner_fleet_config_pypi_cache_is_recorded_but_fleet_inert() -> None:
    """OMN-14027 C1: the PyPI pull-through cache endpoint is recorded as fleet
    source-of-truth and stays FLEET-inert (active=False) until the soak-gated
    step-5 rollout wires the fleet env. Proves the record parses under the strict
    (extra='forbid') fleet-config model and does not activate the cache fleet-wide.

    ``active`` means FLEET-active. A non-empty ``canary_runners`` with
    ``active=False`` is the normal mid-rollout state and is asserted separately
    below — do not read a live canary as fleet activation.
    """
    config = load_runner_fleet_config(REPO_ROOT / "config" / "runner_fleet.yaml")

    assert config.pypi_cache is not None
    assert config.pypi_cache.active is False
    assert config.pypi_cache.host == "omninode-pc.tail75df5e.ts.net"
    assert config.pypi_cache.port == 3141
    assert config.pypi_cache.simple_index_url.endswith("/root/pypi/+simple/")
    assert config.pypi_cache.fallback_index_url == "https://pypi.org/simple/"


def test_pypi_canary_ended_with_its_runners() -> None:
    """OMN-22898 retired omninode-runner-2/4/5, the only runners the C1 canary
    wired at the cache, so the canary ended: ``pypi_cache.canary_runners`` is
    empty and the override file that named those services is gone.

    A compose override that names a service the base file lacks renders a
    service with no image, which fails `docker compose config` and so blocks
    the monitor's auto-repair. This keeps the recorded canary membership, the
    override file and the layering list agreeing that no canary exists.
    """
    config = load_runner_fleet_config(REPO_ROOT / "config" / "runner_fleet.yaml")
    assert config.pypi_cache is not None
    assert config.pypi_cache.canary_runners == ()

    assert not (REPO_ROOT / "docker" / "docker-compose.pypi-canary.yml").exists()

    compose = yaml.safe_load(
        read_runner_compose(REPO_ROOT / "docker" / "docker-compose.runners.yml")
    )
    overrides_list = REPO_ROOT / "docker" / "compose-overrides.list"
    entries = {
        line.split("#", 1)[0].strip()
        for line in overrides_list.read_text(encoding="utf-8").splitlines()
        if line.split("#", 1)[0].strip()
    }
    for entry in sorted(entries):
        override = yaml.safe_load(
            (REPO_ROOT / "docker" / entry).read_text(encoding="utf-8")
        )
        named = set(override.get("services") or {})
        assert named <= set(compose["services"]), (
            f"{entry} names services absent from the fleet compose file: "
            f"{sorted(named - set(compose['services']))}"
        )


def test_compose_overrides_are_layered_by_auto_repair() -> None:
    """OMN-14027 C1: the override files listed in docker/compose-overrides.list
    must be consumed by runner-monitor.sh.

    The auto-bounce cron recreates runner containers unattended. If it recreates
    from docker-compose.runners.yml alone, override wiring is stripped with no
    log line and no alert. This gate keeps that path wired. The C1 PyPI canary
    entry itself was removed when the canary ended (OMN-22898); the model-review
    overlay stays listed.
    """
    overrides_list = REPO_ROOT / "docker" / "compose-overrides.list"
    entries = {
        line.split("#", 1)[0].strip()
        for line in overrides_list.read_text(encoding="utf-8").splitlines()
        if line.split("#", 1)[0].strip()
    }
    assert "docker-compose.pypi-canary.yml" not in entries
    assert "docker-compose.model-review-canary.yml" in entries

    monitor = (REPO_ROOT / "docker" / "runners" / "runner-monitor.sh").read_text(
        encoding="utf-8"
    )
    assert "COMPOSE_OVERRIDES_LIST" in monitor
    # The force-recreate call sites must use the layered args, not COMPOSE_FILE
    # alone -- that regression is exactly what strips an override.
    assert 'docker compose "${COMPOSE_FILE_ARGS[@]}" up -d --force-recreate' in monitor
    assert 'docker compose -f "${COMPOSE_FILE}" up -d --force-recreate' not in monitor


def test_a_primary_host_with_no_general_runners_is_a_valid_config(
    tmp_path: Path,
) -> None:
    """OMN-22898: ``expected_count`` and ``burst_count`` of 0 are legal, so a
    host can drop its general pool and keep its other pools. A negative count
    is still refused."""
    body = (
        "version: '1.0'\n"
        "github_org: OmniNode-ai\n"
        "runner_host: example.ts.net\n"
        "runner_group: omnibase-ci\n"
        "runner_name_prefix: omninode-runner\n"
        "expected_count: {count}\n"
        "burst_count: {count}\n"
    )
    zero = tmp_path / "zero.yaml"
    zero.write_text(body.format(count=0), encoding="utf-8")
    config = load_runner_fleet_config(zero)
    assert (config.expected_count, config.burst_count) == (0, 0)
    assert config.declared_total("action") == 0

    negative = tmp_path / "negative.yaml"
    negative.write_text(body.format(count=-1), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_runner_fleet_config(negative)


def test_runner_fleet_config_pypi_cache_is_optional(tmp_path: Path) -> None:
    """A fleet config predating the egress-cache work (no pypi_cache block) must
    still validate — the field is optional and defaults to None."""
    minimal = tmp_path / "runner_fleet.yaml"
    minimal.write_text(
        "version: '1.0'\n"
        "github_org: OmniNode-ai\n"
        "runner_host: example.ts.net\n"
        "runner_group: omnibase-ci\n"
        "runner_name_prefix: omninode-runner\n"
        "expected_count: 64\n",
        encoding="utf-8",
    )

    config = load_runner_fleet_config(minimal)

    assert config.pypi_cache is None


def test_runner_fleet_config_git_mirror_is_recorded() -> None:
    """OMN-16053 (OMN-14027 C2): the host-local git-mirror component is recorded
    as fleet source-of-truth and parses under the strict (extra='forbid')
    fleet-config model. active=True reflects deployed reality: the daemon,
    refresh timer, and fail-open pre-seed are live on the runner host.
    """
    config = load_runner_fleet_config(REPO_ROOT / "config" / "runner_fleet.yaml")

    assert config.git_mirror is not None
    assert config.git_mirror.active is True
    # Docker bridge gateway ONLY — git:// is unauthenticated, so the mirrors of
    # private repos must never be bound to a LAN/Tailscale address.
    assert config.git_mirror.bind_address == "172.18.0.1"
    assert config.git_mirror.port == 9418
    assert config.git_mirror.serialized is True
    assert config.git_mirror.refresh_interval_seconds == 120
    assert "onex_change_control" not in config.git_mirror.repos
    assert config.git_mirror.kill_switch_env == "OMNI_GIT_MIRROR_DISABLE"


def test_runner_fleet_config_git_mirror_covers_every_ci_repo() -> None:
    """OMN-16056: the C2 git mirror's original 5-repo set (OMN-16053) left
    several CI repositories doing full remote fetches. Sibling checkouts
    saw the same GnuTLS and early-EOF failures as primary checkouts
    (OMN-16030). This test checks the full mirror set.

    OMN-20597: knowledge-base-internal was the largest gap of all. Over
    2026-10-04T18:09Z..10-05T11:05Z its unmirrored depth-1 checkout spent
    2,048 of ~2,075 self-hosted checkout minutes (p50 158 s, max 1831 s),
    while the mirrored repos checked out in 0-4 s.
    """
    config = load_runner_fleet_config(REPO_ROOT / "config" / "runner_fleet.yaml")

    assert config.git_mirror is not None
    assert set(config.git_mirror.repos) == {
        "omnibase_infra",
        "omninode_infra",
        "omnibase_core",
        "omnimarket",
        "omniclaude",
        "omniweb",
        "omnimemory",
        "knowledge_base",
        "knowledge-base-internal",
    }


def _refresh_script_mirror_repos(script_text: str) -> list[str]:
    """The MIRROR_REPOS bash array as the refresh script executes it."""
    match = re.search(r"^MIRROR_REPOS=\(\n(.*?)^\)$", script_text, re.M | re.S)
    assert match is not None, "MIRROR_REPOS=( ... ) array not found"
    repos: list[str] = []
    for line in match.group(1).splitlines():
        entry = line.split("#", 1)[0].strip()
        if entry:
            repos.append(entry)
    return repos


def test_runner_fleet_config_git_mirror_repos_match_refresh_script() -> None:
    """OMN-20597: the yaml list is the fleet record and the script's
    MIRROR_REPOS is what the host actually mirrors. Nothing compared them, so
    omninode_infra was added to the script (OMN-19895) and never to the record.
    A repo in one and not the other is either mirrored without a record or
    recorded without a mirror; both read as coverage that is not there.
    """
    config = load_runner_fleet_config(REPO_ROOT / "config" / "runner_fleet.yaml")
    script = REPO_ROOT / "docker" / "runners" / "git-mirror-refresh.sh"

    assert config.git_mirror is not None
    assert list(config.git_mirror.repos) == _refresh_script_mirror_repos(
        script.read_text(encoding="utf-8")
    )


def test_refresh_script_mirror_repos_parser_sees_a_divergence() -> None:
    """Positive control for the parity test: the parser must return the array
    entries and skip comments, or the parity assertion proves nothing."""
    text = (
        "set -euo pipefail\n"
        "MIRROR_REPOS=(\n"
        "    alpha\n"
        "    # a comment line\n"
        "    beta  # trailing comment\n"
        ")\n"
        'for repo in "${MIRROR_REPOS[@]}"; do :; done\n'
    )
    assert _refresh_script_mirror_repos(text) == ["alpha", "beta"]
    assert _refresh_script_mirror_repos(text) != ["alpha", "beta", "gamma"]


def test_runner_fleet_config_tool_cache_durability_is_recorded() -> None:
    """OMN-16053 (OMN-14027 C2): RUNNER_TOOL_CACHE lives in the container
    filesystem (durable=False), so fleet recreates must be bracketed by the
    recorded seed script and a recreate procedure that resolves somewhere real.

    ``seed_script`` is executable code and stays a repo file. ``recreate_procedure``
    is prose, and OMN-16607 moved this repo's prose into the knowledge bases, so it
    is now a ``knowledge-base:``/``knowledge-base-internal:`` reference. This repo
    cannot open the far side, so what it asserts instead is that the value is a
    well-formed reference into a named knowledge base rather than a bare string --
    which is what keeps a typo or an emptied field from passing.
    """
    config = load_runner_fleet_config(REPO_ROOT / "config" / "runner_fleet.yaml")

    assert config.tool_cache is not None
    assert config.tool_cache.durable is False
    assert (REPO_ROOT / config.tool_cache.seed_script).is_file()

    procedure = config.tool_cache.recreate_procedure
    kb, _, kb_path = procedure.partition(":")
    assert config.git_mirror is not None
    knowledge_bases = {r for r in config.git_mirror.repos if r.startswith("knowledge")}
    assert kb in knowledge_bases, procedure
    assert kb_path.endswith(".md"), procedure
    assert not kb_path.startswith("/"), procedure
    assert len(Path(kb_path).parts) >= 2, procedure


def test_runner_fleet_config_dns_cache_is_recorded_but_inert() -> None:
    """OMN-15736: the local DNS-cache endpoint is recorded as fleet
    source-of-truth but stays inert (active=False) until the operator-gated
    rollout repoints canary runners' `dns:` directive. Proves the
    shovel-ready record parses under the strict (extra='forbid') fleet-config
    model and does not activate the cache.
    """
    config = load_runner_fleet_config(REPO_ROOT / "config" / "runner_fleet.yaml")

    assert config.dns_cache is not None
    assert config.dns_cache.active is False
    assert config.dns_cache.host == "192.168.86.201"
    assert config.dns_cache.port == 53
    assert config.dns_cache.upstream_forwarders == (
        "192.168.86.1",
        "1.1.1.1",
        "8.8.8.8",
    )


def test_runner_fleet_config_git_mirror_and_tool_cache_are_optional(
    tmp_path: Path,
) -> None:
    """A fleet config predating the git-transport egress and DNS-cache work
    must still validate — the fields are optional and default to None."""
    minimal = tmp_path / "runner_fleet.yaml"
    minimal.write_text(
        "version: '1.0'\n"
        "github_org: OmniNode-ai\n"
        "runner_host: example.ts.net\n"
        "runner_group: omnibase-ci\n"
        "runner_name_prefix: omninode-runner\n"
        "expected_count: 64\n",
        encoding="utf-8",
    )

    config = load_runner_fleet_config(minimal)

    assert config.git_mirror is None
    assert config.tool_cache is None
    assert config.dns_cache is None


def test_runner_scripts_do_not_embed_legacy_count() -> None:
    deploy_script = (REPO_ROOT / "scripts" / "deploy-runners.sh").read_text(
        encoding="utf-8"
    )
    monitor_script = (REPO_ROOT / "docker" / "runners" / "runner-monitor.sh").read_text(
        encoding="utf-8"
    )

    assert "RUNNER_COUNT=10" not in deploy_script
    assert "EXPECTED_RUNNERS=10" not in monitor_script


def test_deploy_runner_monitor_cron_uses_bash_for_source() -> None:
    """Runner monitor cron must not rely on /bin/sh accepting ``source``.

    Cron runs commands with /bin/sh unless SHELL is overridden. On Ubuntu that is
    dash, so a line like ``set -a && source .monitor-env`` exits before loading
    Slack/GitHub credentials and no alert is sent. The deploy script must install
    a cron line that explicitly uses bash and captures setup failures in the log.
    """
    deploy_script = (REPO_ROOT / "scripts" / "deploy-runners.sh").read_text(
        encoding="utf-8"
    )

    assert "/bin/bash -lc" in deploy_script
    assert "source ${monitor_env}" in deploy_script
    # OMN-18819 moved the logs off /tmp into the fleet state dir; OMN-20805
    # moved the schedule from a crontab line to a user timer whose service
    # appends to the same file.
    assert 'local log_dir="${RUNNER_HOST_DIR}/.onex_state/runner-fleet-logs"' in (
        deploy_script
    )
    assert '"omninode-runner-monitor|*:0/3||runner-monitor.log"' in deploy_script
    assert "StandardOutput=append:${log_dir}/${logfile}" in deploy_script
    assert "StandardError=append:${log_dir}/${logfile}" in deploy_script
    assert "/tmp/runner-monitor.log" not in deploy_script  # noqa: S108
    assert 'local monitor_cron_line="*/3 * * * *' not in deploy_script


def test_deploy_runner_repair_cron_runs_every_ten_minutes() -> None:
    """Runner repair must be a bounded timer, not an ad hoc operator command."""
    deploy_script = (REPO_ROOT / "scripts" / "deploy-runners.sh").read_text(
        encoding="utf-8"
    )

    assert (
        '"omninode-runner-repair|*:0/10|MONITOR_AUTO_BOUNCE=1 '
        'OFFLINE_IDLE_RECREATE_AGE_SECONDS=600|runner-repair.log"'
    ) in deploy_script
    assert "runner-repair-check" in deploy_script  # the legacy line it retires
    # OMN-18819 moved the logs off /tmp into the fleet state dir; OMN-20805
    # moved the schedule to a user timer whose service appends to the same file.
    assert "StandardOutput=append:${log_dir}/${logfile}" in deploy_script
    assert "/tmp/runner-repair.log" not in deploy_script  # noqa: S108
    assert "grep -Ev 'runner-monitor|runner-repair-check'" in deploy_script


def test_runner_healthcheck_probes_github_egress() -> None:
    """OMN-12433: the runner healthcheck must verify github.com egress.

    A pgrep-only healthcheck passes while a runner has silently lost its
    connection to GitHub (egress fault), letting dead runners stay "healthy"
    in Docker and wedge the merge queue. The healthcheck script must prove both
    the listener is alive AND github.com is reachable.
    """
    script = (REPO_ROOT / "docker" / "runners" / "healthcheck.sh").read_text(
        encoding="utf-8"
    )
    # OMN-13915: the pgrep pattern is RUNNER_HOME-anchored so wrapper
    # processes (or another runner's listener) can never satisfy it.
    assert 'pgrep -f "${listener_pattern}"' in script
    assert "bin/Runner\\.Listener" in script
    assert "--max-time" in script
    assert "--connect-timeout" in script
    assert "-fsS" in script
    # OMN-13915: the egress curl is gated behind RUNNER_HEALTH_EGRESS_CHECK
    # (default on) and therefore indented — strip before matching.
    curl_commands = [
        shlex.split(line.strip().removeprefix("if ! ").removesuffix("; then").strip())
        for line in script.splitlines()
        if line.strip().startswith("if ! curl ")
    ]
    assert len(curl_commands) == 1
    assert any(arg.startswith("-") and "I" in arg for arg in curl_commands[0])
    endpoint = urlsplit(curl_commands[0][-1])
    assert (endpoint.scheme, endpoint.netloc, endpoint.path) == (
        "https",
        "github.com",
        "/",
    )


def test_runner_entrypoint_disables_self_update_and_relaunches_clean_exit() -> None:
    """Runner self-update can make ``run.sh`` exit 0 and leave no listener.

    The entrypoint must disable self-update on registration and treat clean
    runner exits as relaunchable so a container does not stay Up without
    ``Runner.Listener``.
    """
    script = (REPO_ROOT / "docker" / "runners" / "entrypoint.sh").read_text(
        encoding="utf-8"
    )
    assert "--disableupdate" in script
    assert "Relaunching listener after short backoff" in script
    assert "continue" in script


def test_runner_compose_healthcheck_uses_egress_script() -> None:
    """OMN-12433: every runner service must run the egress healthcheck script,
    not the old pgrep-only test, and mount the script into the container."""
    compose = yaml.safe_load(
        read_runner_compose(REPO_ROOT / "docker" / "docker-compose.runners.yml")
    )

    base_test = compose["x-runner-base"]["healthcheck"]["test"]
    assert base_test == ["CMD-SHELL", "/opt/onex-runner-hooks/healthcheck.sh"]

    hc_mount = "./runners:/opt/onex-runner-hooks:ro"
    for name, definition in compose["services"].items():
        if not re.fullmatch(r"omninode-runner-\d+", name):
            continue
        # Per-service volumes override the anchor (YAML lists don't deep-merge),
        # so each runner must mount the healthcheck script explicitly.
        assert hc_mount in definition["volumes"], f"{name} missing healthcheck mount"
        # No runner may regress to the bare pgrep-only healthcheck.
        resolved_test = definition.get("healthcheck", {}).get("test", base_test)
        assert resolved_test == ["CMD-SHELL", "/opt/onex-runner-hooks/healthcheck.sh"]


def test_runner_compose_reconciled_to_the_spread_60_fleet() -> None:
    """OMN-18411, reaffirmed by OMN-19077's operator ruling 2026-09-24
    (ROLLING_WORK_LEDGER.md:3794): the action fleet is 60 always-on
    steady-state runners. OMN-19895 (operator consent
    ROLLING_WORK_LEDGER.md:13156) spread them across two hosts so no required
    check relies on one machine: 44 in the primary compose file and 16 in
    .202's docker-compose.runners-omnipc2-ci-runner.yml. Each file must match
    its own declared count exactly, so `deploy-runners.sh` can neither
    orphan-remove nor resurrect a runner, and every runner in both mounts the
    OMN-12433 egress healthcheck script and is steady (no burst profile).
    OMN-19077 (operator consent ROLLING_WORK_LEDGER.md:66460) cut the primary
    file 44 -> 10, so the fleet was 26. OMN-22898 cut it 10 -> 0, so the primary
    file declares no general runner and the two files hold 16.

    Capped down from 88 (OMN-15978) after a CI burst drove one-minute load to
    100.9 on the 32-core `.201` host: idle runners cost nothing, so the
    registered runner count is what sets the worst-case concurrent-job
    ceiling on a fixed-core box.
    """
    hc_mount = "./runners:/opt/onex-runner-hooks:ro"
    total = 0
    for filename, prefix, volume_prefix, count in (
        ("docker-compose.runners.yml", "omninode-runner", "runner", 0),
        (
            "docker-compose.runners-omnipc2-ci-runner.yml",
            "omnipc2-ci-runner",
            "omnipc2-ci-runner",
            16,
        ),
    ):
        compose = yaml.safe_load(read_runner_compose(REPO_ROOT / "docker" / filename))
        runner_services = {
            name: definition
            for name, definition in compose["services"].items()
            if re.fullmatch(rf"{prefix}-\d+", name)
        }
        assert len(runner_services) == count, f"{filename}: expected {count}"
        indices = sorted(int(name.rsplit("-", 1)[1]) for name in runner_services)
        assert indices == list(range(1, count + 1)), f"{filename}: gaps {indices}"
        for name, definition in runner_services.items():
            assert "profiles" not in definition, f"{name} unexpectedly profile-gated"
            assert hc_mount in definition["volumes"], (
                f"{name} missing healthcheck mount"
            )
            index = name.rsplit("-", 1)[1]
            host_volume = f"{volume_prefix}-{index}-creds"
            # OMN-26105: a pool compose may key the volume ``creds-<n>`` and keep the host volume through its
            # explicit ``name``, so editing the file leaves no pool name on a changed line.
            source = (
                host_volume if host_volume in compose["volumes"] else f"creds-{index}"
            )
            assert compose["volumes"][source].get("name", source) == host_volume
            assert definition["volumes"][-1] == f"{source}:{RUNNER_HOME}/.runner-creds"
        volume_names = {
            name
            for name, declared in compose["volumes"].items()
            if re.fullmatch(
                rf"{volume_prefix}-\d+-creds", (declared or {}).get("name", name)
            )
        }
        assert len(volume_names) == count
        total += count
    assert total == 16


def test_every_general_pool_runner_runs_in_the_aggregate_slice() -> None:
    """OMN-19077: the general pool shares ONE cgroup whose aggregate limits
    live in docker/runners/systemd/omnirunners.slice. A runner outside it is a
    sibling of the lab lanes in system.slice again, and a CI burst is
    reclaimed from the lanes. The non-pool runners (deploy, verify,
    customer-plane, prod-deploy) are deliberately not in it.
    """
    compose = yaml.safe_load(
        read_runner_compose(REPO_ROOT / "docker" / "docker-compose.runners.yml")
    )
    slice_unit = REPO_ROOT / "docker" / "runners" / "systemd" / "omnirunners.slice"
    assert slice_unit.is_file()
    pool = {
        name: definition
        for name, definition in compose["services"].items()
        if re.fullmatch(r"omninode-runner-\d+", name)
    }
    # OMN-22898: the primary host declares no general pool, so there is none to
    # check. The loop below still holds a general runner added back to the slice.
    assert pool == {}
    for name, definition in pool.items():
        assert definition.get("cgroup_parent") == slice_unit.name, name
    for name, definition in compose["services"].items():
        if name not in pool:
            assert "cgroup_parent" not in definition, name


def test_deploy_ships_healthcheck_script_to_host() -> None:
    """OMN-12582: the compose bind-mounts ./runners/healthcheck.sh, so the deploy
    rsync MUST ship that file to the host. Without it the bind mount resolves to
    an empty path on the host and every runner's healthcheck breaks. This guards
    the latent gap where OMN-12433 added the mount but deploy never synced the
    artifact.
    """
    deploy_script = (REPO_ROOT / "scripts" / "deploy-runners.sh").read_text(
        encoding="utf-8"
    )
    # Declared in the SYNC_PATHS manifest (drives the dry-run log).
    assert '"docker/runners/healthcheck.sh"' in deploy_script
    # And in the real rsync invocation that ships into docker/runners/.
    assert '"${REPO_ROOT}/docker/runners/healthcheck.sh" \\' in deploy_script


def test_job_dir_host_root_is_an_absolute_path_or_absent() -> None:
    """OMN-26093: a host row's job-directory root is absolute; h053 and the two OMN-19998 merge-queue hosts declare one."""
    config = load_runner_fleet_config(REPO_ROOT / "config" / "runner_fleet.yaml")
    declared = {
        host.host: host.job_dir_host_root
        for host in config.hosts
        if host.job_dir_host_root is not None
    }
    assert declared == {
        "h053": "/mnt/h053-nvme/runners/hp053-ci-runner",
        "omnidad": "/var/lib/onex/runners/omnidad-ci-mq-runner",
        "omni-minipc1": "/var/lib/onex/runners/omni-minipc1-ci-mq-runner",
    }
    document = yaml.safe_load(
        (REPO_ROOT / "config" / "runner_fleet.yaml").read_text(encoding="utf-8")
    )
    row = next(h for h in document["hosts"] if h["host"] == "h053")
    row["job_dir_host_root"] = "relative/path"
    with pytest.raises(ValidationError):
        type(config).model_validate(document)
