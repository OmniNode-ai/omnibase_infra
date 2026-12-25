# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Keep hook-subprocess tests from spending a real lab host's cores (OMN-16991).

Several tests in this directory run the REAL pre-push hook with the heavy
escalation forced (``PREPUSH_FULL_SUITE=1``) and every designated host
de-designated, to prove the refusal. Until OMN-16991 that was harmless: the
hook's host scan was truncated after its first ssh probe, so the picker only
ever saw ``h200`` and never had a remote host to dispatch to.

Fixing the scan removed that accidental containment. Observed live on
2026-08-30, minutes after the fix: `pytest tests/ci/` shipped a real git bundle
to ``gate-host-d``, took that host's exclusive slot, and started the full
``tests/unit/`` suite there -- ORIGIN on the remote wrapper named this very test
process. That is the OMN-16425/OMN-16489 F-01 recursion in its distributed form,
reached from a unit test instead of a push, and it burns a lab host for an hour
per test run.

The isolation below uses the picker's OWN deterministic override surface rather
than a new knob. ``PREPUSH_SLOT_OVERRIDE_MAP`` is consulted before any network
call, and a label absent from the map resolves to "slot unknown", which the
picker treats as unfit and skips -- the same fail-closed posture it applies to
an unreachable host. A map naming no real label therefore makes EVERY row unfit
with zero ssh, and stays correct when a row is added.

It can only make the gate stricter. With no host placeable the lab leg produces
no evidence and the hook falls through to its pre-existing precedence
(GitHub-hosted verify -> grant -> die), which is exactly what these tests assert.

OMN-20063 closes the third network surface: the GitHub-hosted remote-verify
leg (OMN-16688) reads the real Actions API for HEAD's sha. On a queue-landed
dev push, a green merge_group full-suite run on that exact sha already exists,
so the hook passes instead of refusing. ``gh_offline_env`` (a ``gh`` that only
refuses, first on PATH, plus an empty gh config directory and empty
authentication tokens) keeps that leg offline. This can only remove evidence,
preserving the same strict direction as the lab isolation.
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
from pathlib import Path

_GH_CONFIG_DIR = tempfile.mkdtemp(prefix="prepush-gh-isolation-")
atexit.register(shutil.rmtree, _GH_CONFIG_DIR, ignore_errors=True)

#: Says why ``gh`` failed, so a harness can tell the isolation from a logged-out gh.
GH_HIDDEN_MESSAGE = "gh is hidden by the pre-push lab isolation (OMN-20063)"

_GH_HIDING_BIN = Path(_GH_CONFIG_DIR) / "bin"
_GH_HIDING_BIN.mkdir()
(_GH_HIDING_BIN / "gh").write_text(
    f"#!/bin/sh\necho '{GH_HIDDEN_MESSAGE}' >&2\nexit 4\n", encoding="utf-8"
)
(_GH_HIDING_BIN / "gh").chmod(0o755)

#: Deliberately names no real row label. See the module docstring.
#:
#: ``PREPUSH_REACH_OVERRIDE_MAP`` (OMN-17280) closes the second network surface
#: this module exists to close. The same-host route probes lab reachability
#: with a real ``ssh ... true`` before it may fire, and a hook-subprocess test
#: that reached a designated row would otherwise open real connections from
#: pytest. ``default=up`` reports EVERY row -- including rows added later --
#: as reachable, which makes the same-host route DECLINE. That is the strict
#: direction: the leg produces no evidence and the hook falls through to its
#: pre-existing precedence, which is exactly what these tests assert.
LAB_ISOLATION_ENV = {
    "PREPUSH_SLOT_OVERRIDE_MAP": "no-such-host=unknown",
    "PREPUSH_REACH_OVERRIDE_MAP": "default=up",
}


def network_free_lab_env() -> dict[str, str]:
    """Env fragment that makes the lab-dispatch leg network-free."""
    return dict(LAB_ISOLATION_ENV)


#: gh reads its credentials from these variables or from ``GH_CONFIG_DIR``.
#: Empty values are "unset" to gh, and an empty config directory holds no
#: hosts.yml. The credentials are emptied as well as the binary hidden, so a
#: call that reaches gh by absolute path still refuses before any request. Kept
#: apart from ``network_free_lab_env`` on purpose: that fragment is pinned to the
#: placement-map class the override-grant carve-out admits
#: (``test_the_lab_isolation_seam_is_in_the_class_the_carve_out_admits``).
GH_AUTH_ENV_NAMES = (
    "GH_TOKEN",
    "GITHUB_TOKEN",
    "GH_ENTERPRISE_TOKEN",
    "GITHUB_ENTERPRISE_TOKEN",
)


def gh_offline_env(path: str) -> dict[str, str]:
    """Env fragment that hides ``gh`` from the hook run whose PATH is ``path``."""
    fragment = dict.fromkeys(GH_AUTH_ENV_NAMES, "")
    fragment["GH_CONFIG_DIR"] = _GH_CONFIG_DIR
    fragment["PATH"] = f"{_GH_HIDING_BIN}{os.pathsep}{path}"
    return fragment
