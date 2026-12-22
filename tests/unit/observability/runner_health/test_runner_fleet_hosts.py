# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The runner fleet is a declared multi-host inventory (OMN-17477).

Before this, `config/runner_fleet.yaml` described ONE host in scalar fields:
`runner_host`, `runner_name_prefix`, `expected_count`. Every consumer read
those scalars, so a second host was not merely unconfigured -- it was
unrepresentable, and a second host's runners would have collided on container
and runner names with the first host's.

The inventory adds a `hosts:` list without removing the scalars, which stay as
the PRIMARY host's values so that no existing consumer changes behaviour on the
day the list is introduced. What the list buys is the three things a second
host needs and a scalar cannot express: which CPU architecture it is, a name
prefix that cannot collide with another host's, and which runner CLASSES it
carries -- because a host that runs only deploy/verify-class runners must not
be counted toward the action fleet's capacity floor.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from omnibase_infra.observability.runner_health.model_runner_fleet_config import (
    ModelRunnerFleetConfig,
    load_runner_fleet_config,
)

REPO_ROOT = Path(__file__).parents[4]
FLEET_CONFIG = REPO_ROOT / "config" / "runner_fleet.yaml"


def _config() -> ModelRunnerFleetConfig:
    return load_runner_fleet_config(FLEET_CONFIG)


# The declared hosts, as (address, arch, expected_count). Named here rather
# than spelled inline so the lookups below are dict `.get()` calls: a `"literal"
# in mapping` membership test is indistinguishable from a URL substring check to
# a static analyser, and the two CodeQL high-severity
# `py/incomplete-url-substring-sanitization` alerts this file first raised were
# exactly that false shape. `.get()` says the same thing and does not.
# The primary host's row is named by the config's own top-level runner_host,
# resolved in the test, so this table needs no second copy of that address.
_PRIMARY = "<runner_host>"
EXPECTED_HOSTS: tuple[tuple[str, str, int], ...] = (
    # OMN-22898: no general runner on the primary host; its verify and customer-plane
    # pools stay declared under the row.
    (_PRIMARY, "amd64", 0),
    ("192.168.86.202", "amd64", 1),
    ("stickybeatz-studio.tail75df5e.ts.net", "arm64", 1),
    # OMN-17232: the HP DL560 Gen8 (h051) pool, four `omnibase-ci-multiarch` runners.
    ("h051", "amd64", 4),
    # OMN-22111: the HP ProLiant Gen9 (h053), eight `omnibase-ci` runners on an AVX2 CPU.
    ("h053", "amd64", 12),
    # OMN-19998: two 7 GiB hosts, each a small merge-queue pool (the row is the pool).
    ("omnidad", "amd64", 2),
    ("omni-minipc1", "amd64", 1),
)


def test_inventory_declares_every_lab_host_with_its_architecture() -> None:
    config = _config()
    by_host = {host.host: host for host in config.hosts}
    expected = [
        (config.runner_host if address == _PRIMARY else address, arch, count)
        for address, arch, count in EXPECTED_HOSTS
    ]
    assert config.primary_host().host == config.runner_host
    # OMN-17427: the retired .105 host must not inflate declared capacity.
    assert set(by_host) == {address for address, _, _ in expected}

    for address, arch, expected_count in expected:
        row = by_host.get(address)
        assert row is not None, (
            f"the inventory must declare the host {address!r}; it declares "
            f"{sorted(by_host)}"
        )
        assert row.arch.value == arch, (
            f"{address} is declared {row.arch.value}, expected {arch}"
        )
        assert row.expected_count == expected_count, (
            f"{address} declares expected_count={row.expected_count}, "
            f"expected {expected_count}"
        )


def test_primary_host_row_agrees_with_the_legacy_scalars() -> None:
    """The scalars are the primary host's values, not a second source of truth.

    If these two ever disagree, a consumer's answer depends on which of the two
    it happens to read -- the exact split-brain the inventory exists to end.
    """
    config = _config()
    primary = config.primary_host()

    assert primary.host == config.runner_host
    assert primary.runner_name_prefix == config.runner_name_prefix
    assert primary.expected_count == config.expected_count


def test_runner_name_prefixes_cannot_collide_across_hosts() -> None:
    """No host's prefix may be a prefix of another's.

    Runner names are `<prefix>-<N>`, and the fleet's own compose test matches
    services with `rf"{prefix}-\\d+"`. A second host prefixed `omninode-runner-101`
    would produce `omninode-runner-101-1`, and the primary host's pattern would
    claim `omninode-runner-101` itself -- one host silently counting another's
    runners as its own.
    """
    config = _config()
    # OMN-19895: pool prefixes share the one namespace with host prefixes.
    prefixes = [prefix for host in config.hosts for prefix in host.all_prefixes()]
    assert len(prefixes) == len(set(prefixes)), f"duplicate prefixes: {prefixes}"
    for a in prefixes:
        for b in prefixes:
            if a is not b and b.startswith(f"{a}-"):
                pytest.fail(f"prefix {b!r} collides with {a!r}")


def test_declared_total_sums_only_the_hosts_carrying_that_class() -> None:
    """Capacity is summed PER CLASS, never across the whole inventory.

    A verify-class runner cannot pick up an action-class job, so counting it in
    the action fleet's declared total would raise the router's degraded floor by
    capacity that can never satisfy it -- the router would read the fleet as
    healthy while the action fleet was short.
    """
    config = _config()

    # OMN-19895: 44 on the primary host plus .202's 16-runner pool. The spread
    # moved capacity between hosts; it did not change the declared total.
    # OMN-19077 then cut the primary host's share 44 -> 10, so 10 + 16.
    # OMN-22111 declares h053's 8 before the primary host's share is lowered, so 10 + 16 + 8;
    # OMN-19998 sizes it to 5 from the host's measured memory, so 10 + 16 + 5.
    # OMN-22898 cuts the primary host's share 10 -> 0 (h201 swaps under load), so
    # 0 + 16 + 5 = 21.
    # OMN-25674 declares h051's 16-runner pool before the second amd64 host's pool is drained: 16 + 16 + 12 = 44.
    assert config.declared_total("action") == 44
    assert config.declared_total("customer-plane") == 3
    # The h101 mini host's one verify runner was retired with Docker on the Macs: 6 - 1.
    assert config.declared_total("verify") == 5
    # A class nothing declares is zero, not an error and not the whole fleet.
    assert config.declared_total("no-such-class") == 0


def test_host_rows_reject_an_unknown_architecture() -> None:
    raw = yaml.safe_load(FLEET_CONFIG.read_text(encoding="utf-8"))
    raw["hosts"][0]["arch"] = "sparc64"
    with pytest.raises(ValueError):
        ModelRunnerFleetConfig.model_validate(raw)


def test_host_rows_reject_an_empty_class_list() -> None:
    """A host that carries no class is capacity nothing can ever use."""
    raw = yaml.safe_load(FLEET_CONFIG.read_text(encoding="utf-8"))
    raw["hosts"][0]["classes"] = []
    with pytest.raises(ValueError):
        ModelRunnerFleetConfig.model_validate(raw)


# --- OMN-19895: a host carries more than one pool ---------------------------


def test_the_action_fleet_spans_two_hosts() -> None:
    """No required CI context may rely on one machine (operator rulings
    2026-09-28T01:58:06Z and 01:58:17Z), so the action class is declared on
    two hosts, and the customer-plane class likewise."""
    config = _config()
    for runner_class in ("action", "customer-plane"):
        hosts = [h.host for h in config.hosts if h.declared_count(runner_class) > 0]
        assert len(hosts) >= 2, f"{runner_class} is declared on {hosts} only"


def test_a_runner_name_resolves_to_the_host_its_pool_is_on() -> None:
    config = _config()
    primary = config.primary_host().host
    by_name = {
        "omninode-runner-44": primary,
        "omninode-verify-runner-2": primary,
        "omninode-customer-plane-runner-1": primary,
        "omnipc2-ci-runner-16": "192.168.86.202",
        "omnipc2-customer-plane-runner-1": "192.168.86.202",
        "omnipc2-verify-runner-1": "192.168.86.202",
    }
    for name, host in by_name.items():
        found = config.host_of_runner(name)
        assert found is not None and found.host == host, (name, found)
    # An unknown name is claimed by no host, and a prefix is not a runner name.
    assert config.host_of_runner("mystery-box-1") is None
    assert config.host_of_runner("omnipc2-ci-runner") is None


def _with_pool(prefix: str) -> dict[str, Any]:
    raw = cast(
        "dict[str, Any]", yaml.safe_load(FLEET_CONFIG.read_text(encoding="utf-8"))
    )
    raw["hosts"][1].setdefault("pools", []).append(
        {"runner_name_prefix": prefix, "expected_count": 1, "classes": ["verify"]}
    )
    return raw


def test_a_pool_prefix_may_not_repeat_another_hosts_prefix() -> None:
    with pytest.raises(ValueError, match="unique"):
        ModelRunnerFleetConfig.model_validate(_with_pool("omnipc2-ci-runner"))


def test_a_pool_prefix_may_not_nest_under_another_prefix() -> None:
    with pytest.raises(ValueError, match="nested"):
        ModelRunnerFleetConfig.model_validate(_with_pool("omninode-runner-extra"))


def test_a_pool_needs_a_class() -> None:
    raw = yaml.safe_load(FLEET_CONFIG.read_text(encoding="utf-8"))
    raw["hosts"][0]["pools"][0]["classes"] = []
    with pytest.raises(ValueError):
        ModelRunnerFleetConfig.model_validate(raw)
