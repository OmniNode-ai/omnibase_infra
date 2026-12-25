#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

# install-lane-census.sh — Register the hourly lane-census pass on a lab host
# (OMN-13011; memory pass and standalone mode OMN-19959).
#
# ONE SCHEDULE PER HOST.
#   * A host that runs onex-disk-gc.service (.201): the census is a systemd
#     override (onex-disk-gc.service.d/20-lane-census.conf) that appends its
#     ExecStart to that one unit (COORDINATION OMN-13008 / PR #1952: no second
#     timer). This is the default mode, and it fails fast when the base unit is
#     absent.
#   * A host with NO onex-disk-gc.service (.202, omnipc2): `--standalone`
#     installs onex-lane-census.service + .timer instead. It REFUSES when the
#     base unit is present, so a host can never carry both schedules. Installing
#     the disk-GC unit on such a host is not an option: its GC passes run with
#     --execute from a path that host does not have and fail the unit before any
#     drop-in runs.
#
# THE TRANSPORT (OMN-19959, OMN-27649). Both modes run the census with --memory,
# and its events go to the Kubernetes broker of the bus lane named here with
# --bus-lane, written into the installed unit as LANE_CENSUS_BUS_LANE. The lane's
# address is its declaration in the config root's config/lab/ci_bus_lanes.yaml.
# There is no default. The unit also carries LANE_CENSUS_PYTHON, an interpreter
# that imports the Kafka client.
#
# THE UNITS (OMN-20933). The units are lab configuration, so they ship from the
# operator's private config root, never from this repository (operator ruling
# 2026-10-10T21:57:38Z): $ONEX_WORKSPACE_CONFIG_ROOT/systemd/lane-census/. There
# is no fallback and no default root: with the variable unset, or with a unit
# absent there, an install refuses and names how to supply them. --uninstall,
# --verify and --status read no unit source and need no config root.
#
# THE CLONE. The shipped units name %h/Code/omni_home/omnibase_infra, which is
# the clone on .201 but not on .202 (/data/omninode/omnibase_infra there). The
# installer rewrites that path to the clone it is run from, or to --repo-root.
#
# Usage (user scope, no sudo):
#   bash deploy/lane-census/install-lane-census.sh --bus-lane dev
#   bash deploy/lane-census/install-lane-census.sh --standalone --bus-lane dev
#   bash deploy/lane-census/install-lane-census.sh ... --repo-root /data/omninode/omnibase_infra
#   bash deploy/lane-census/install-lane-census.sh --uninstall
#   bash deploy/lane-census/install-lane-census.sh --status   # print effective unit
#   bash deploy/lane-census/install-lane-census.sh --verify   # exit 1 if not installed
#
# After a drop-in install: run now with `systemctl --user start onex-disk-gc.service`, read it with
# `journalctl --user -u onex-disk-gc.service -f`, or run once by hand with
# `bash scripts/lane-census-check.sh --json`.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
UNITS_REL="systemd/lane-census"
DROPIN_REL="onex-disk-gc.service.d/20-lane-census.conf"
STANDALONE_SERVICE_REL="standalone/onex-lane-census.service"
STANDALONE_TIMER_REL="standalone/onex-lane-census.timer"
USER_UNIT_DIR="${HOME}/.config/systemd/user"
BASE_SERVICE="${USER_UNIT_DIR}/onex-disk-gc.service"
DROPIN_DST_DIR="${USER_UNIT_DIR}/onex-disk-gc.service.d"
DROPIN_DST="${DROPIN_DST_DIR}/20-lane-census.conf"
STANDALONE_SERVICE_DST="${USER_UNIT_DIR}/onex-lane-census.service"
STANDALONE_TIMER_DST="${USER_UNIT_DIR}/onex-lane-census.timer"
SHIPPED_REPO_ROOT='%h/Code/omni_home/omnibase_infra'

MODE=""
STANDALONE=false
BUS_LANE=""
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --uninstall|--verify|--status) MODE="$1"; shift ;;
    --standalone) STANDALONE=true; shift ;;
    --bus-lane)
      [[ $# -ge 2 && -n "$2" ]] || { echo "ERROR: --bus-lane requires a bus lane id" >&2; exit 2; }
      BUS_LANE="$2"; shift 2 ;;
    --repo-root)
      [[ $# -ge 2 && -n "$2" ]] || { echo "ERROR: --repo-root requires a path" >&2; exit 2; }
      REPO_ROOT="$2"; shift 2 ;;
    --help|-h) grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ "$MODE" == "--uninstall" ]]; then
  echo "Removing lane-census drop-in and standalone units..."
  systemctl --user disable --now onex-lane-census.timer 2>/dev/null || true
  rm -f "$DROPIN_DST" "$STANDALONE_SERVICE_DST" "$STANDALONE_TIMER_DST"
  systemctl --user daemon-reload 2>/dev/null || true
  echo "Done. lane-census removed (base onex-disk-gc unit untouched)."
  exit 0
fi

if [[ "$MODE" == "--verify" ]]; then
  # OMN-18606 AC5. `--status` PRINTS the effective unit; a reader has to notice
  # the census ExecStart is absent. That is how D1 survived: the drop-in was
  # never installed on .201, `systemctl --user status onex-disk-gc.service`
  # reported a clean SUCCESS every hour with no census pass in the unit at all,
  # and nothing anywhere distinguished that from a healthy install. --verify
  # makes the same fact an exit code, so a probe or a tick can assert it.
  rc=0
  unit=""
  if [[ -f "$DROPIN_DST" && -f "$STANDALONE_SERVICE_DST" ]]; then
    echo "DOUBLE INSTALL: both $DROPIN_DST and $STANDALONE_SERVICE_DST exist — one schedule per host" >&2
    rc=1
  elif [[ -f "$DROPIN_DST" ]]; then
    unit="onex-disk-gc.service"
  elif [[ -f "$STANDALONE_SERVICE_DST" ]]; then
    unit="onex-lane-census.service"
    if ! systemctl --user is-enabled onex-lane-census.timer >/dev/null 2>&1; then
      echo "NOT SCHEDULED: onex-lane-census.timer is not enabled" >&2
      rc=1
    fi
  else
    echo "NOT INSTALLED: neither $DROPIN_DST nor $STANDALONE_SERVICE_DST exists — the hourly census pass is not registered" >&2
    rc=1
  fi
  if [[ -n "$unit" ]]; then
    effective="$(systemctl --user cat "$unit" --no-pager 2>/dev/null || true)"
    if ! grep -q -- "--snapshot" <<<"$effective"; then
      echo "STALE INSTALL: the effective $unit carries no --snapshot census ExecStart" >&2
      echo "  re-run: bash deploy/lane-census/install-lane-census.sh" >&2
      rc=1
    fi
    if ! grep -q -- "--memory" <<<"$effective"; then
      echo "STALE INSTALL: the effective $unit runs no --memory pass (OMN-19959)" >&2
      rc=1
    fi
    if ! grep -q "LANE_CENSUS_BUS_LANE=." <<<"$effective"; then
      echo "NO BUS LANE: the effective $unit names no LANE_CENSUS_BUS_LANE; every memory pass exits 6" >&2
      rc=1
    fi
    # OMN-26379: a rendered unit is not a running one. The ExecStart is fail-soft ('-'), so a
    # collector path that is gone exits 127 behind a successful unit; read the path itself.
    collector="$(grep -o '[^ =]*lane-census-check\.sh' <<<"$effective" | head -n1)"
    collector="${collector//%h/$HOME}"
    [[ -n "$collector" && -f "$collector" ]] || { echo "STALE INSTALL: the effective $unit runs lane-census-check.sh at '${collector:-<none>}', which does not exist" >&2; rc=1; }
    grep -q "LANE_CENSUS_REVISION=." <<<"$effective" || { echo "NO REVISION: the effective $unit records no LANE_CENSUS_REVISION; re-run the installer (OMN-26379)" >&2; rc=1; }
  fi
  if [[ $rc -eq 0 ]]; then
    echo "OK: lane-census pass is registered on $unit, writes a snapshot and publishes the memory event"
  fi
  exit $rc
fi

if [[ "$MODE" == "--status" ]]; then
  for unit in onex-disk-gc.service onex-lane-census.service; do
    echo "Effective ${unit}:"
    systemctl --user cat "$unit" --no-pager 2>/dev/null || echo "  (not installed)"
  done
  exit 0
fi

if [[ -z "$BUS_LANE" ]]; then
  echo "ERROR: --bus-lane <id> is required: the bus lane the census publishes on (a lab host: dev)" >&2
  exit 2
fi
if [[ ! -f "${REPO_ROOT}/scripts/lane-census-check.sh" ]]; then
  echo "ERROR: ${REPO_ROOT}/scripts/lane-census-check.sh not found; pass --repo-root <omnibase_infra clone>" >&2
  exit 2
fi
# OMN-26379: the installed unit names the revision it runs. A clone path alone
# is not a record: a hand-placed copy of the scripts (a proof copy under a lab
# scratch path) carries none, and ran a host's census for weeks with nothing to
# say which code it was. The revision is the clone's HEAD, with -dirty when a
# tracked file under scripts/ or deploy/lane-census/ differs from it. A
# directory that is not a git work tree installs nothing.
REVISION="$(git -C "$REPO_ROOT" rev-parse --verify HEAD 2>/dev/null)" || { echo "ERROR: ${REPO_ROOT} is not a git work tree, so the unit would run code with no revision record; pass --repo-root <omnibase_infra clone>" >&2; exit 2; }
git -C "$REPO_ROOT" diff --quiet HEAD -- scripts deploy/lane-census || REVISION="${REVISION}-dirty"
# The unit also outlives the install, so its source must be a durable clone. A linked
# worktree is removed when its lane ends; h202's census named one and exited 127 hourly.
[[ "$(git -C "$REPO_ROOT" rev-parse --path-format=absolute --git-dir)" == "$(git -C "$REPO_ROOT" rev-parse --path-format=absolute --git-common-dir)" ]] || { echo "ERROR: ${REPO_ROOT} is a linked git worktree, which is removed when its lane ends; install from the durable omnibase_infra clone (--repo-root <clone>)" >&2; exit 2; }

# resolve_unit_dir -- the private directory that holds the units, or rc=1 with
# the reason on stderr. There is no fallback directory.
resolve_unit_dir() {
  local dir rel
  if [[ -z "${ONEX_WORKSPACE_CONFIG_ROOT:-}" ]]; then
    echo "ERROR: lane-census units are not configured: set ONEX_WORKSPACE_CONFIG_ROOT to the private config root that holds ${UNITS_REL}/" >&2
    return 1
  fi
  dir="${ONEX_WORKSPACE_CONFIG_ROOT}/${UNITS_REL}"
  for rel in "$DROPIN_REL" "$STANDALONE_SERVICE_REL" "$STANDALONE_TIMER_REL"; do
    if [[ ! -f "${dir}/${rel}" ]]; then
      echo "ERROR: lane-census unit ${dir}/${rel} not found; set ONEX_WORKSPACE_CONFIG_ROOT to the private config root that holds ${UNITS_REL}/" >&2
      return 1
    fi
  done
  printf '%s' "$dir"
}

UNIT_DIR="$(resolve_unit_dir)" || exit 2
DROPIN_SRC="${UNIT_DIR}/${DROPIN_REL}"
STANDALONE_SERVICE_SRC="${UNIT_DIR}/${STANDALONE_SERVICE_REL}"
STANDALONE_TIMER_SRC="${UNIT_DIR}/${STANDALONE_TIMER_REL}"

# OMN-20934: the census reads the lane manifest from the same private config
# root, never from this repository, and a unit runs under a bare interpreter
# that cannot resolve that root itself. The unit carries the root this install
# was run with; there is no default (resolve_unit_dir refused an unset root).
CENSUS_MANIFEST_REL="config/lab/lane-census/lane-manifest.yaml"
[[ -f "${ONEX_WORKSPACE_CONFIG_ROOT}/${CENSUS_MANIFEST_REL}" ]] || { echo "ERROR: ${ONEX_WORKSPACE_CONFIG_ROOT}/${CENSUS_MANIFEST_REL} not found; set ONEX_WORKSPACE_CONFIG_ROOT to the private config root that holds it, or the census has no desired state" >&2; exit 2; }

# OMN-22152: the census reads the host registry from the lane census node's
# overlay, and a unit runs under a bare interpreter with no overlay roots, so the
# unit carries the registry's absolute path, the file the node's `registry path`
# verb prints. An install that names none installs nothing: a unit that exits 3
# every hour is not an install.
CENSUS_REGISTRY="${LANE_CENSUS_REGISTRY:-}"
[[ -f "$CENSUS_REGISTRY" ]] || { echo "ERROR: LANE_CENSUS_REGISTRY is '${CENSUS_REGISTRY:-unset}', not a file; set it to the absolute path of the lane census node's overlay.yaml (the node's \`registry path\` verb prints it) so the unit can read the host registry" >&2; exit 2; }

# OMN-27649: the publisher reads the lane's declaration from the config root and
# imports the Kafka client, which a bare system python3 does not carry.
"${LANE_CENSUS_PYTHON:-false}" -c 'import click, confluent_kafka, pydantic, yaml' >/dev/null 2>&1 || { echo "ERROR: LANE_CENSUS_PYTHON is '${LANE_CENSUS_PYTHON:-unset}'; set it to an interpreter that imports click, confluent_kafka, pydantic and yaml" >&2; exit 2; }

# Render a shipped unit: the clone path, then the bus lane, the
# revision, the config root and the host registry as the last [Service] settings (every shipped unit ends inside its
# [Service] section or carries [Install] after it, so the lines are inserted
# before [Install] if any).
render_unit() {
  local src="$1" dst="$2"
  local env_line="Environment=LANE_CENSUS_BUS_LANE=${BUS_LANE}\nEnvironment=LANE_CENSUS_PYTHON=${LANE_CENSUS_PYTHON}\nEnvironment=LANE_CENSUS_REVISION=${REVISION}"
  local root_line="Environment=ONEX_WORKSPACE_CONFIG_ROOT=${ONEX_WORKSPACE_CONFIG_ROOT}\nEnvironment=LANE_CENSUS_REGISTRY=${CENSUS_REGISTRY}"
  sed "s#${SHIPPED_REPO_ROOT}#${REPO_ROOT}#g" "$src" | awk -v line="$env_line" -v root="$root_line" '
    /^\[Install\]/ && !done { print line; print root; print ""; done=1 }
    { print }
    END { if (!done) { print line; print root } }
  ' >"$dst"
}

mkdir -p "$USER_UNIT_DIR"

if [[ "$STANDALONE" == true ]]; then
  if [[ -f "$BASE_SERVICE" ]]; then
    echo "ERROR: $BASE_SERVICE exists; this host's census rides on it. Install without --standalone." >&2
    exit 1
  fi
  echo "Installing standalone onex-lane-census.service + .timer (no onex-disk-gc on this host)..."
  render_unit "$STANDALONE_SERVICE_SRC" "$STANDALONE_SERVICE_DST"
  cp "$STANDALONE_TIMER_SRC" "$STANDALONE_TIMER_DST"
  rm -f "$DROPIN_DST"
  systemctl --user daemon-reload
  systemctl --user enable --now onex-lane-census.timer
  echo "Done. Unit: $STANDALONE_SERVICE_DST (clone ${REPO_ROOT}, bus lane ${BUS_LANE})"
  echo "Run now:  systemctl --user start onex-lane-census.service"
  echo "Logs:     journalctl --user -u onex-lane-census.service -f"
  exit 0
fi

if [[ ! -f "$BASE_SERVICE" ]]; then
  echo "ERROR: base onex-disk-gc.service not installed at $BASE_SERVICE" >&2
  echo "Run OMN-13008's installer first:  bash deploy/disk-gc/install-disk-gc.sh" >&2
  echo "or, on a host that runs no disk GC, install with --standalone." >&2
  exit 1
fi

echo "Installing lane-census drop-in onto the shared onex-disk-gc.service..."
mkdir -p "$DROPIN_DST_DIR"
render_unit "$DROPIN_SRC" "$DROPIN_DST"
systemctl --user disable --now onex-lane-census.timer 2>/dev/null || true
rm -f "$STANDALONE_SERVICE_DST" "$STANDALONE_TIMER_DST"
systemctl --user daemon-reload

echo "Done. lane-census reconcile registered on the shared onex-disk-gc timer."
echo "  Drop-in: $DROPIN_DST (clone ${REPO_ROOT}, bus lane ${BUS_LANE})"
