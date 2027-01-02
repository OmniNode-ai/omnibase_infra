# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Installer effects for rolling the image of one existing secondary runner pool."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import re
import shlex
import stat
import tarfile
import time
from pathlib import Path
from typing import cast

import yaml

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.models.model_runner_config_drift_policy import (
    ModelRunnerConfigDriftPolicy,
)
from omnibase_infra.models.model_runner_drain_policy import ModelRunnerDrainPolicy
from omnibase_infra.models.model_runner_error_line_policy import (
    ModelRunnerErrorLinePolicy,
)
from omnibase_infra.models.model_runner_image_build_policy import (
    ModelRunnerImageBuildPolicy,
)
from omnibase_infra.models.model_runner_image_roll_request import (
    ModelRunnerImageRollRequest,
)
from omnibase_infra.models.model_runner_image_roll_result import (
    ModelRunnerImageRollResult,
)
from omnibase_infra.models.model_runner_lab_host_table_policy import (
    ModelRunnerLabHostTablePolicy,
)
from omnibase_infra.models.model_runner_tmp_policy import ModelRunnerTmpPolicy
from omnibase_infra.observability.runner_health.model_runner_fleet_config import (
    load_runner_fleet_config,
)
from omnibase_infra.observability.runner_health.model_runner_fleet_host import (
    ModelRunnerFleetHost,
)
from omnibase_infra.utils.util_error_sanitization import sanitize_error_string

_LOG = logging.getLogger(__name__)
_COMMAND_LIMIT_SECONDS = 30
_STAGE_LIMIT_SECONDS = 180
_BUILD_LIMIT_SECONDS = 2400
_POLL_INTERVAL_SECONDS = 15
_BUILD_INPUTS = (
    ".github/actions/setup-python-uv/action.yml",
    "pyproject.toml",
    "uv.lock",
    "docker/runners/Dockerfile",
    "docker/runners/runner-image.lock.json",
    "docker/runners/entrypoint.sh",
    "docker/runners/cgroup-cpu-env.sh",
    "docker/runners/runner-job-started.sh",
    "docker/runners/healthcheck.sh",
    "docker/runners/omni-curl",
    "scripts/ci/build_runner_image.sh",
    "scripts/ci/ci_env_digest.py",
    "scripts/ci/ensure_ci_env.sh",
    "scripts/ci/runner_image_identity.py",
)
# OMN-19998: the files a pool's Compose mounts from ``./runners`` (the hooks, entrypoint and healthcheck). They sync
# with the declared Compose file, so a recreate never starts a container on a stale copy of either.
_RUNNER_HOOKS = (
    "docker/runners/entrypoint.sh",
    "docker/runners/healthcheck.sh",
    "docker/runners/runner-job-started.sh",
    "docker/runners/cgroup-cpu-env.sh",
    "docker/runners/omni-curl",
    "docker/runners/omni-curl.sh",
)
_DOCKER_RELATIVE = ".omnibase/runners/docker"
_RUNNERS_RELATIVE = ".omnibase/runners"
_DOCKER_DIR = f'"$HOME/{_DOCKER_RELATIVE}"'
_DOCKER_ENV = (
    'export PATH="/usr/local/bin:/opt/homebrew/bin:$PATH"; '
    'if test -f "$HOME/.omnibase/runners/docker-cli/config.json"; then '
    'export DOCKER_CONFIG="$HOME/.omnibase/runners/docker-cli"; fi; '
)
_CONTAINER_FORMAT = (
    "{{.Id}} {{.Image}} {{.State.Status}} "
    '{{index .Config.Labels "com.docker.compose.project"}} '
    '{{index .Config.Labels "com.docker.compose.service"}}'
)
# OMN-24239: a container in a stopped state runs no job, so a roll may replace it without a busy check.
_RUNNING_STATES = frozenset({"running"})
_STOPPED_STATES = frozenset({"exited", "created"})
_RETRY_PASSES = 3
_ONLINE_POLLS = 20
_BUSY = 42
_CACHED = "cached"
_CACHED_OTHER = "cached-other-labels"
# OMN-28167: marks a cache entry the roll copied for one recreate, so that it is removed again.
_STAGED_MARK = ".staged-for-label-change"
# OMN-28167: the newest cache entry under <root> holding the registration of runner <name> in <org>, whatever label
# set it was saved under. Runs inside the runner image with three arguments: root, name, org URL.
_REGISTRATION_LOOKUP = r"""
found=
for entry in "$1"/*; do
    test -f "$entry/.runner" && test -f "$entry/.credentials" || continue
    jq -e --arg n "$2" --arg o "${3%/}" \
        '.agentName == $n and ((.gitHubUrl // "") | rtrimstr("/")) == $o' "$entry/.runner" >/dev/null || continue
    if test -z "$found" || test "$entry/.credentials" -nt "$found/.credentials"; then found="$entry"; fi
done
test -n "$found"
"""
# A failed copy must end the script before the entry is filed: the roll recreates the runner on exit 0.
_STAGE_REGISTRATION = (
    "set -euo pipefail\n"
    + _REGISTRATION_LOOKUP
    + f"""rm -rf -- "$1/$4.tmp"
mkdir -- "$1/$4.tmp"
cp -p -- "$found/.runner" "$found/.credentials" "$1/$4.tmp/"
if test -f "$found/.credentials_rsaparams"; then cp -p -- "$found/.credentials_rsaparams" "$1/$4.tmp/"; fi
touch "$1/$4.tmp/{_STAGED_MARK}"
mv -- "$1/$4.tmp" "$1/$4"
"""
)


class RunnerRollError(Exception):
    """An installer refusal safe to show without subprocess output."""


class RunnerUncertainRecreateError(RunnerRollError):
    """The remote recreate may still be running."""


def _drift_probe_exports(compose_text: str) -> str:
    """OMN-24239: a placeholder assignment for the fleet signing key when the pool Compose file names it.

    The read-only drift render must render a file that requires the key, yet reads no stored value: the drift filters
    drop the key from both documents, so the placeholder never leaves the host. Empty for a file that does not name it.
    """
    key = ModelRunnerLabHostTablePolicy().signing_key_setting
    return f"{key}=onex-drift-probe" if key in compose_text else ""


def _declared_layout(host: ModelRunnerFleetHost, prefix: str) -> tuple[str, str]:
    """OMN-19998: the compose file and service prefix the fleet file declares for a pool.

    Only the host row's own pool may declare them (``compose_file`` and ``compose_service_prefix``), the same two
    fields ``deploy-runners.sh`` reads; any other pool, or an undeclared field, keeps the names derived from the
    runner name prefix. The runner and container keep their registered name either way.
    """
    if prefix != host.runner_name_prefix:
        return f"docker-compose.runners-{prefix}.yml", prefix
    return (
        host.compose_file or f"docker-compose.runners-{prefix}.yml",
        host.compose_service_prefix or prefix,
    )


def _service(runner: str, prefix: str, service_prefix: str) -> str:
    """The compose service of a runner: ``<prefix>-<N>`` becomes ``<service_prefix>-<N>``."""
    return service_prefix + runner.removeprefix(prefix)


def _cache_script(
    name: str,
    service: str,
    token_vars: tuple[str, ...],
    compose_env: str,
    compose: str,
    *,
    write: bool,
) -> str:
    """The shell that names a runner's cache ``$key`` and ``$root`` and reaches its volume.

    ``test_in`` runs a command and ``bash_in`` a script where the volume is mounted: inside the running runner,
    else in a throwaway container of its own image, read-only unless ``write``.
    """
    exports = " ".join(f"{var}=onex-drift-probe" for var in token_vars)
    mode = "" if write else ":ro"
    return (
        f"set -eo pipefail; cd {_DOCKER_DIR}\n"
        f"identity=$({compose_env}{exports} {compose} config --format json | "
        f"jq -r --arg n {shlex.quote(service)} '.services[$n].environment | .RUNNER_LABELS + \":\" + .GITHUB_ORG_URL')\n"
        'key=$(printf %s "$identity" | sha256sum | cut -d" " -f1)\n'
        f'mount=$(docker inspect --type container --format \'{{{{range .Mounts}}}}{{{{if eq .Type "volume"}}}}'
        f"{{{{.Name}}}} {{{{.Destination}}}}{{{{println}}}}{{{{end}}}}{{{{end}}}}' {shlex.quote(name)} | "
        "awk '$2 ~ /\\/\\.runner-creds$/ {print $1, $2}')\n"
        f"image=$(docker inspect --type container --format '{{{{.Image}}}}' {shlex.quote(name)})\n"
        f"state=$(docker inspect --type container --format '{{{{.State.Status}}}}' {shlex.quote(name)})\n"
        'test -n "$mount"\ntest -n "$key"\n'
        # OMN-28167: a new container waits for the system disk, more than 180 s on a host where it was stalled.
        # ``hit`` is set when the entry of the declared label set exists.
        f'if [ "$state" = running ]; then docker exec {shlex.quote(name)} test -d "${{mount#* }}/$key" '
        "&& hit=1 || hit=\n"
        'root="${mount#* }"\n'
        f'test_in() {{ docker exec {shlex.quote(name)} "$@"; }}\n'
        f'bash_in() {{ docker exec {shlex.quote(name)} bash -c "$@"; }}\n'
        'else docker run --rm --entrypoint test -v "${mount%% *}":/data:ro "$image" -d "/data/$key" '
        "&& hit=1 || hit=\n"
        "root=/data\n"
        'test_in() { docker run --rm --entrypoint "$1" -v "${mount%% *}":/data'
        f'{mode} "$image" "${{@:2}}"; }}\n'
        'bash_in() { docker run --rm --entrypoint bash -v "${mount%% *}":/data'
        f'{mode} "$image" -c "$@"; }}; fi\n'
    )


def _job_folder_commands(compose: Path, service: str) -> str:
    """OMN-28167: host lines that leave each job folder of ``service`` owned by the runner user.

    The folders behind its named volumes (the engine creates none) and the source of its ``TMPDIR`` bind (the engine
    creates it as root). A symlink is refused. Empty for a service that has neither.
    """
    document = yaml.safe_load(compose.read_text())
    declared = document["services"][service]
    mounts = [
        volume.partition(":")[::2]
        for volume in declared.get("volumes", ())
        if isinstance(volume, str)
    ]
    mounted = {source for source, _ in mounts}
    tmpdir = (declared.get("environment") or {}).get("TMPDIR")
    policy = ModelRunnerTmpPolicy()
    folders = {
        spec["driver_opts"]["device"]: policy.job_dir_mode
        for name, spec in (document.get("volumes") or {}).items()
        if name in mounted and "device" in (spec or {}).get("driver_opts", {})
    }
    folders.update(
        (source, policy.mode)
        for source, target in mounts
        if target == tmpdir and source.startswith("/")
    )
    return "".join(
        f"test ! -L {shlex.quote(folder)}\n"
        f"sudo -n install -d -o {policy.uid} -m {mode} -- {shlex.quote(folder)}\n"
        for folder, mode in sorted(folders.items())
    )


def _archive(root: Path, members: tuple[str, ...]) -> bytes:
    """The members as one tar stream, built here so neither end needs a particular rsync."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for member in members:
            path = root / member
            if not path.is_file() or path.is_symlink():
                raise RunnerRollError(f"Declared input is missing: {member}.")
            info = archive.gettarinfo(str(path), arcname=member)
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            with path.open("rb") as handle:
                archive.addfile(info, handle)
    return buffer.getvalue()


class HandlerRunnerImageRoll:
    """Plan the pool locally, then recreate only verified idle pool members."""

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.EFFECT

    async def handle(
        self, request: ModelRunnerImageRollRequest
    ) -> ModelRunnerImageRollResult:
        try:
            token = (
                self._read_token(request.token_path)
                if request.token_path is not None
                else b""
            )
            org, targets, token_vars = self._pool_plan(request)
            if request.drift_report:
                return await self._report_drift(request, targets, token_vars)
            unlisted: tuple[str, ...] = ()
            relabelled: dict[str, tuple[str, ...]] = {}
            if not token:
                relabelled = await self._require_cached_credentials(
                    request, targets, token_vars
                )
                await self._require_listed_registrations(request, org, targets)
                unlisted = await self._labels_unlisted(request, org, relabelled)
            version, identity = self._image_lock(request.repo_root)
            image_tag = f"omninode-runner-{request.prefix}:v{version}-{identity}"
            if request.dry_run:
                plan = targets[: request.limit or None]
                _LOG.info(
                    "[DRY RUN] %s on %s: would roll %s",
                    image_tag,
                    request.host,
                    ", ".join(plan),
                )
                synced = self._sync_files(request)
                _LOG.info(
                    "[DRY RUN] would sync to %s:%s: %s",
                    request.host,
                    _RUNNERS_RELATIVE,
                    ", ".join(synced),
                )
                return ModelRunnerImageRollResult(
                    success=True,
                    image=image_tag,
                    planned=plan,
                    synced=synced,
                    labels_unlisted=unlisted,
                )
            result = await self._run_with_lock(
                request,
                org,
                targets,
                token_vars,
                image_tag,
                token,
                frozenset(relabelled),
            )
            return result.model_copy(update={"labels_unlisted": unlisted})
        except RunnerRollError as exc:
            return ModelRunnerImageRollResult(success=False, error_message=str(exc))
        except TimeoutError:
            return ModelRunnerImageRollResult(
                success=False,
                error_message=f"Installer command timed out on {request.host}.",
            )
        except (OSError, ValueError, yaml.YAMLError):
            return ModelRunnerImageRollResult(
                success=False,
                error_message="Could not read the token, fleet, Compose or image lock.",
            )

    @staticmethod
    def _read_token(path: Path) -> bytes:
        if (
            path.is_symlink()
            or not path.is_file()
            or stat.S_IMODE(path.stat().st_mode) != 0o600
        ):
            raise RunnerRollError(
                "Secondary --rolling requires a regular 0600 --token-file."
            )
        token = path.read_bytes().strip()
        if len(token.split()) != 1 or b"\0" in token or token == b"null":
            raise RunnerRollError(
                "--token-file must contain one nonempty registration token."
            )
        return token

    @staticmethod
    def _layout(request: ModelRunnerImageRollRequest) -> tuple[str, str]:
        fleet = load_runner_fleet_config(request.fleet_config)
        host = next((h for h in fleet.hosts if h.host == request.host), None)
        if host is None:
            raise RunnerRollError("Image roll requires a declared secondary host.")
        return _declared_layout(host, request.prefix)

    @staticmethod
    def _pool_plan(
        request: ModelRunnerImageRollRequest,
    ) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
        fleet = load_runner_fleet_config(request.fleet_config)
        host = next((host for host in fleet.hosts if host.host == request.host), None)
        if host is None or request.host == fleet.runner_host:
            raise RunnerRollError("Image roll requires a declared secondary host.")
        pools = {
            host.runner_name_prefix: (host.expected_count, host.classes),
            **{
                pool.runner_name_prefix: (pool.expected_count, pool.classes)
                for pool in host.pools
            },
        }
        count, classes = pools.get(request.prefix, (0, ()))
        if not count or "deploy" in classes:
            raise RunnerRollError("Image roll requires a declared secondary CI pool.")
        all_targets = tuple(f"{request.prefix}-{i}" for i in range(1, count + 1))
        if request.only and request.only not in all_targets:
            raise RunnerRollError(
                "--only must name a service in the selected host's declared pool."
            )
        compose_file, service_prefix = _declared_layout(host, request.prefix)
        source = (request.repo_root / "docker" / compose_file).read_text()
        declaration: object = yaml.safe_load(source)
        services: object = (
            declaration.get("services") if isinstance(declaration, dict) else None
        )
        declared_services = {
            _service(target, request.prefix, service_prefix) for target in all_targets
        }
        if not isinstance(services, dict) or set(services) != declared_services:
            raise RunnerRollError("Compose services disagree with the declared pool.")
        token_vars = tuple(
            sorted(set(re.findall(r"RUNNER_TOKEN:\s*\$\{([A-Z0-9_]+)", source)))
        )
        if not token_vars:
            raise RunnerRollError(
                "The declared Compose file has no runner token variable."
            )
        return (
            fleet.github_org,
            (request.only,) if request.only else all_targets,
            token_vars,
        )

    @staticmethod
    def _image_lock(repo_root: Path) -> tuple[str, str]:
        lock: object = json.loads(
            (repo_root / "docker/runners/runner-image.lock.json").read_bytes()
        )
        if not isinstance(lock, dict):
            raise RunnerRollError("Invalid runner image lock.")
        version, identity = (
            str(lock.get("image_version")),
            str(lock.get("identity_digest")),
        )
        if not re.fullmatch(r"[1-9][0-9]*", version) or not re.fullmatch(
            r"[a-f0-9]{32}", identity
        ):
            raise RunnerRollError("Invalid runner image lock version or identity.")
        return version, identity

    @staticmethod
    async def _command(
        *argv: str, stdin: bytes | None = None, timeout: int = _COMMAND_LIMIT_SECONDS
    ) -> tuple[int, str]:
        process = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE
            if stdin is not None
            else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(stdin), timeout=timeout
            )
        except (TimeoutError, asyncio.CancelledError):
            if process.returncode is None:
                process.kill()
            await process.wait()
            raise
        code = cast("int", process.returncode)
        # OMN-26105: a failed gh call hands back why; its stdout is no result.
        output = stderr if code and argv[0] == "gh" else stdout
        return code, output.decode(errors="replace").strip()

    async def _remote(
        self,
        host: str,
        script: str,
        *,
        stdin: bytes | None = None,
        timeout: int = _COMMAND_LIMIT_SECONDS,
    ) -> tuple[int, str]:
        return await self._command(
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "--",
            host,
            _DOCKER_ENV + "exec bash -c " + shlex.quote(script),
            stdin=stdin,
            timeout=timeout,
        )

    @staticmethod
    def _read_snapshot(request: ModelRunnerImageRollRequest) -> str:
        """OMN-24139: the registry the orchestrator supplied; unreadable, symlinked or stale refuses."""
        path = Path(request.registry_snapshot)
        try:
            if path.is_symlink() or not path.is_file():
                raise RunnerRollError(
                    "The registry snapshot must be a regular file that exists."
                )
            age = time.time() - path.stat().st_mtime
            if age > request.registry_snapshot_max_age_seconds:
                raise RunnerRollError(
                    f"The registry snapshot is {int(age)}s old; refresh it (limit "
                    f"{request.registry_snapshot_max_age_seconds}s)."
                )
            return path.read_text()
        except OSError as exc:
            raise RunnerRollError("Could not read the registry snapshot.") from exc

    async def _registry(
        self, org: str, name: str, request: ModelRunnerImageRollRequest
    ) -> tuple[str, bool | None]:
        rows = await self._registry_rows(org, name, request)
        if len(rows) == 1:
            busy = rows[0].get("busy")
            return str(rows[0].get("status")), busy if isinstance(busy, bool) else None
        return "unknown", None

    async def _registry_rows(
        self, org: str, name: str, request: ModelRunnerImageRollRequest
    ) -> list[dict[str, object]]:
        """The registry rows that carry ``name``, from the supplied snapshot or one uncached read."""
        if request.registry_snapshot:
            response = self._read_snapshot(request)
        else:
            rc, response = await self._command(
                "gh",
                "api",
                "--paginate",
                "--slurp",
                "-H",
                "Cache-Control: no-cache",
                f"/orgs/{org}/actions/runners?per_page=100",
            )
            if rc:
                raise RunnerRollError(
                    "Could not read the organization runner registry "
                    f"(gh exit {rc}): {ModelRunnerErrorLinePolicy().first_line(response)}"
                )
        try:
            return [
                row
                for page in json.loads(response)
                for row in page["runners"]
                if row["name"] == name
            ]
        except (KeyError, TypeError, ValueError) as exc:
            raise RunnerRollError(
                "Could not decode the "
                + (
                    "registry snapshot."
                    if request.registry_snapshot
                    else "organization runner registry."
                )
            ) from exc

    def _sync_files(self, request: ModelRunnerImageRollRequest) -> tuple[str, ...]:
        """OMN-19998: the declared Compose file and the hooks it mounts, repo-relative."""
        compose_file, _ = self._layout(request)
        return (f"docker/{compose_file}", *_RUNNER_HOOKS)

    async def _push(
        self,
        request: ModelRunnerImageRollRequest,
        members: tuple[str, ...],
        destination: str,
    ) -> None:
        """Extract ``members`` under ``$HOME/<destination>`` on the host, keeping their relative paths."""
        rc, _ = await self._remote(
            request.host,
            f'set -eu; mkdir -p "$HOME/{destination}"; tar -x -f - -C "$HOME/{destination}"',
            stdin=_archive(request.repo_root, members),
            timeout=_STAGE_LIMIT_SECONDS,
        )
        if rc:
            raise RunnerRollError(
                f"Could not stage {len(members)} declared file(s) on {request.host} (exit {rc})."
            )

    async def _sync_declared(self, request: ModelRunnerImageRollRequest) -> None:
        """OMN-19998: put the declared Compose file and hooks on the host before anything reads them there.

        The secondary rolling path used whatever Compose file the host already held, so a host with the file from
        before a service rename waited on a service label no container carried. Only the declared pool's Compose
        file and the hooks it mounts sync; the host's ``.env`` and every other pool's file are left alone.
        """
        await self._push(request, self._sync_files(request), _RUNNERS_RELATIVE)

    def _compose_env(
        self, request: ModelRunnerImageRollRequest, *, signing_key: bool = True
    ) -> str:
        """OMN-24239: the store read and table export the pool's compose commands start with; empty for a pool whose
        Compose file does not mount the lab host table. No host file carries either.

        OMN-27551: the read-only drift render passes ``signing_key=False`` so the key name stays out of its script (a
        test pins that); every other render reads the key from the settings store first."""
        table = ModelRunnerLabHostTablePolicy()
        compose = request.repo_root / "docker" / self._layout(request)[0]
        return table.pool_env_prefix(compose.read_text(), signing_key=signing_key)

    def _compose(self, request: ModelRunnerImageRollRequest) -> str:
        compose_file, _ = self._layout(request)
        return f"docker compose -p {request.prefix} -f {compose_file}"

    async def _run_with_lock(
        self,
        request: ModelRunnerImageRollRequest,
        org: str,
        targets: tuple[str, ...],
        token_vars: tuple[str, ...],
        image_tag: str,
        token: bytes,
        relabelled: frozenset[str] = frozenset(),
    ) -> ModelRunnerImageRollResult:
        # Prove registry access before creating lock directories or building an image.
        await self._registry(org, targets[0], request)
        lock = f"{_DOCKER_DIR}/.image-roll-{request.prefix}.lock"
        rc, _ = await self._remote(request.host, f"mkdir -- {lock}")
        if rc:
            raise RunnerRollError(
                f"Could not acquire the pool roll lock on {request.host} (exit {rc})."
            )
        release = True
        try:
            await self._sync_declared(request)
            await self._converge_lab_host_table(request)
            await self._verify_compose(request, targets, token_vars)
            return await self._roll(
                request,
                targets=targets,
                image_tag=image_tag,
                token=token,
                org=org,
                token_vars=token_vars,
                relabelled=relabelled,
            )
        except (RunnerUncertainRecreateError, asyncio.CancelledError):
            release = False
            _LOG.error(
                "Pool roll lock kept on %s pending recreate inspection: %s",
                request.host,
                lock,
            )
            raise
        finally:
            if release:
                rc, _ = await self._remote(request.host, f"rmdir -- {lock}")
                if rc:
                    raise RunnerRollError(
                        f"Could not release the pool roll lock on {request.host} (exit {rc})."
                    )

    async def _converge_lab_host_table(
        self, request: ModelRunnerImageRollRequest
    ) -> None:
        """OMN-26098: the recreate below mounts the lab host table; copy it and write its key first.

        Only a pool whose own Compose file names the key is touched. A refusal halts before any container is stopped.
        """
        table = ModelRunnerLabHostTablePolicy()
        compose = request.repo_root / "docker" / self._layout(request)[0]
        if table.env_key not in compose.read_text():
            return

        async def run(host: str, command: str, timeout: int) -> str:
            rc, output = await self._remote(host, command, timeout=timeout)
            if rc:
                raise OSError(f"SSH exited {rc}")
            return output

        async def write(host: str, word: str, data: str, timeout: int) -> None:
            rc, _ = await self._remote(
                host,
                f"set -eu; test -f {word}; cat > {word}",
                stdin=data.encode(),
                timeout=timeout,
            )
            if rc:
                raise OSError(f"SSH exited {rc}")

        result = await table.converge(
            host=request.host,
            env_file=table.env_file_home_relative,
            projection=request.lab_host_table_projection,
            run=run,
            write=write,
        )
        if not result.success:
            raise RunnerRollError(
                result.error_message or "The lab host table copy was refused."
            )

    async def _verify_compose(
        self,
        request: ModelRunnerImageRollRequest,
        targets: tuple[str, ...],
        token_vars: tuple[str, ...],
    ) -> None:
        exports = " ".join(f"{var}=onex-roll-preflight" for var in token_vars)
        # Keep the rendered environment on the host. Return only checked runner names.
        guard = (
            ".services | to_entries[] | select(.value.container_name == .value.environment.RUNNER_NAME and "
            '.value.environment.RUNNER_TOKEN == "onex-roll-preflight") | .value.container_name'
        )
        rc, output = await self._remote(
            request.host,
            f"set -eo pipefail; cd {_DOCKER_DIR}; "
            f"{self._compose_env(request)}{exports} {self._compose(request)} config --format json | jq -r {shlex.quote(guard)}",
        )
        if rc or not set(targets).issubset(output.splitlines()):
            raise RunnerRollError(
                "Installed Compose could not confirm target names and token wiring."
            )

    async def _prepare_image(
        self, request: ModelRunnerImageRollRequest, image_tag: str
    ) -> str:
        installed = await self._verified_image_id(request, image_tag)
        if installed is not None:
            return installed
        if not request.skip_build:
            await self._require_build_disk(request)
            policy = ModelRunnerImageBuildPolicy
            stage_root = f"{_DOCKER_RELATIVE}/.image-roll-{request.prefix}.lock"
            rc, name = await self._remote(
                request.host, f'cd "$HOME/{stage_root}" && mktemp -d build.XXXXXXXX'
            )
            if rc or not re.fullmatch(r"build\.[A-Za-z0-9]{8}", name):
                raise RunnerRollError(
                    "Could not allocate the runner image build directory."
                )
            stage = f"{stage_root}/{name}"
            try:
                await self._push(request, _BUILD_INPUTS, stage)
                # An absent input would otherwise end as bash's exit 127 with nothing named.
                inputs = " ".join(_BUILD_INPUTS)
                rc, output = await self._remote(
                    request.host,
                    f'cd "$HOME/{stage}" && '
                    f'for f in {inputs}; do test -f "$f" || {{ echo "staged input missing: $f"; exit 66; }}; done && '
                    f"{policy.priority_prefix}"
                    f"{{ $low bash scripts/ci/build_runner_image.sh --tag {image_tag} 2>&1 | tail -n 8; "
                    f"exit ${{PIPESTATUS[0]}}; }}",
                    timeout=_BUILD_LIMIT_SECONDS,
                )
                if rc:
                    tail = sanitize_error_string(output, max_length=400)
                    raise RunnerRollError(
                        f"Declared runner image build failed (exit {rc}): {tail}"
                    )
            finally:
                rc, _ = await self._remote(request.host, f'rm -rf -- "$HOME/{stage}"')
                if rc:
                    _LOG.warning(
                        "Could not remove image build directory %s on %s",
                        stage,
                        request.host,
                    )
        image = await self._verified_image_id(request, image_tag)
        if image is None:
            raise RunnerRollError(
                "Host image could not be verified against the declared image lock."
            )
        return image

    async def _require_build_disk(self, request: ModelRunnerImageRollRequest) -> None:
        """OMN-26105: no image build on a host under the declared free-space floor, or whose free space is unread."""
        policy = ModelRunnerImageBuildPolicy.from_repo(request.repo_root)
        rc, output = await self._remote(request.host, policy.free_space_command)
        reason = policy.refusal("" if rc else output)
        if reason:
            raise RunnerRollError(
                f"Runner image not built on {request.host}: {reason}."
            )

    async def _image_differs(
        self, request: ModelRunnerImageRollRequest, name: str, image_id: str
    ) -> bool:
        """OMN-26105: the running runner's image does not carry the lock's version and identity."""
        fmt = '{{index .Config.Labels "org.omninode.runner.image.version"}} {{index .Config.Labels "org.omninode.runner.image.identity"}}'
        rc, output = await self._remote(
            request.host,
            f"docker image inspect --format {shlex.quote(fmt)} {shlex.quote(image_id)}",
        )
        if rc:
            raise RunnerRollError(f"{name}: could not read the running image.")
        return output.split() != list(self._image_lock(request.repo_root))

    async def _verified_image_id(
        self, request: ModelRunnerImageRollRequest, image_tag: str
    ) -> str | None:
        fmt = '{{.Id}} {{index .Config.Labels "org.omninode.runner.image.version"}} {{index .Config.Labels "org.omninode.runner.image.identity"}}'
        rc, output = await self._remote(
            request.host,
            f"docker image inspect --format {shlex.quote(fmt)} {image_tag}",
        )
        version, identity = self._image_lock(request.repo_root)
        fields = output.split()
        if rc or len(fields) != 3 or fields[1:] != [version, identity]:
            return None
        return fields[0]

    async def _container(
        self, request: ModelRunnerImageRollRequest, name: str
    ) -> tuple[str, str] | None:
        return await self._container_in(request, name, _RUNNING_STATES)

    async def _stopped_container(
        self, request: ModelRunnerImageRollRequest, name: str
    ) -> tuple[str, str] | None:
        """OMN-24239: the runner's container id and image id when the container is stopped (exited or created)."""
        return await self._container_in(request, name, _STOPPED_STATES)

    async def _container_in(
        self,
        request: ModelRunnerImageRollRequest,
        name: str,
        states: frozenset[str],
    ) -> tuple[str, str] | None:
        rc, output = await self._remote(
            request.host,
            f"docker inspect --type container --format {shlex.quote(_CONTAINER_FORMAT)} {name}",
        )
        fields = output.split()
        service = _service(name, request.prefix, self._layout(request)[1])
        # OMN-19998: before a service rename the container carries the old service label, which was the runner name.
        if (
            rc
            or len(fields) != 5
            or fields[2] not in states
            or fields[3] != request.prefix
            or fields[4] not in {service, name}
        ):
            return None
        return fields[0], fields[1]

    async def _idle_container(
        self, request: ModelRunnerImageRollRequest, name: str, org: str
    ) -> tuple[str, str] | None:
        container = await self._container(request, name)
        if container is None:
            return None
        status, busy = await self._registry(org, name, request)
        # OMN-28182: with a wait the runner's own drain decides, and it takes the gap after the job that runs now.
        idle = busy is False or (request.drain_wait_seconds > 0 and busy is True)
        return container if status == "online" and idle else None

    async def _config_drift(
        self,
        request: ModelRunnerImageRollRequest,
        name: str,
        container_id: str,
        token_vars: tuple[str, ...],
    ) -> tuple[str, ...]:
        """OMN-26105: mounts and declared env keys of the running container that differ from the synced Compose.

        Read-only. The host renders the Compose service with a placeholder token and filters both documents to the
        declared env keys (``ModelRunnerConfigDriftPolicy.env_keys``) before anything crosses SSH, so neither the
        registration token nor any other secret leaves the host. An unreadable runner refuses; it is never in sync.
        """
        policy = ModelRunnerConfigDriftPolicy()
        keys = shlex.quote(json.dumps(policy.env_keys))
        exports = " ".join(f"{var}=onex-drift-probe" for var in token_vars)
        compose_text = (
            request.repo_root / "docker" / self._layout(request)[0]
        ).read_text()
        exports = f"{exports} {_drift_probe_exports(compose_text)}".strip()
        rc, output = await self._remote(
            request.host,
            f"set -eo pipefail; cd {_DOCKER_DIR}; "
            f"{self._compose_env(request, signing_key=False)}{exports} {self._compose(request)} config --format json | "
            f"jq -c --arg n {shlex.quote(_service(name, request.prefix, self._layout(request)[1]))} --argjson keys {keys} {shlex.quote(policy.RENDERED_FILTER)}; "
            f"docker inspect --type container {shlex.quote(container_id)} | "
            f"jq -c --argjson keys {keys} {shlex.quote(policy.RUNNING_FILTER)}",
        )
        lines = output.splitlines()
        if rc or len(lines) != 2:
            raise RunnerRollError(f"{name}: could not read the running configuration.")
        try:
            return policy.drift(lines[0], lines[1])
        except ValueError as exc:
            raise RunnerRollError(
                f"{name}: could not decode the running configuration."
            ) from exc

    async def _report_drift(
        self,
        request: ModelRunnerImageRollRequest,
        targets: tuple[str, ...],
        token_vars: tuple[str, ...],
    ) -> ModelRunnerImageRollResult:
        """OMN-26105: read each runner of the pool against the synced Compose and image lock; recreate nothing, read no registry.

        Host drift counts running containers per pool, so a runner created before a Compose change reads healthy. The
        reading syncs only the declared Compose file and hooks (what every roll syncs first, nothing in a dry run) so it
        compares against the declaration the repository holds, then reads each running container through
        ``_config_drift``. A stopped container reads ``stopped`` without a probe; an unreadable one fails the reading.
        """
        if not request.dry_run:
            await self._sync_declared(request)
            await self._converge_lab_host_table(request)
        drifted: list[str] = []
        observed: list[str] = []
        for name in targets:
            container = await self._container(request, name)
            if container is None:
                if await self._stopped_container(request, name) is None:
                    return ModelRunnerImageRollResult(
                        success=False,
                        drifted=tuple(drifted),
                        observed=tuple(observed),
                        error_message=f"{name}: no container to read.",
                    )
                drifted.append(f"{name}=stopped")
                observed.append(f"{name}=stopped")
                continue
            try:
                labels = await self._config_drift(
                    request, name, container[0], token_vars
                )
                if await self._image_differs(request, name, container[1]):
                    labels = ("image", *labels)
            except RunnerRollError as exc:
                return ModelRunnerImageRollResult(
                    success=False,
                    drifted=tuple(drifted),
                    observed=tuple(observed),
                    error_message=str(exc),
                )
            reading = f"{name}={','.join(labels) if labels else 'in-sync'}"
            observed.append(reading)
            if labels:
                drifted.append(reading)
        return ModelRunnerImageRollResult(
            success=True, drifted=tuple(drifted), observed=tuple(observed)
        )

    async def _require_cached_credentials(
        self,
        request: ModelRunnerImageRollRequest,
        targets: tuple[str, ...],
        token_vars: tuple[str, ...],
    ) -> dict[str, tuple[str, ...]]:
        """OMN-26105: a roll with no token file recreates only runners that restore their registration from cache.

        The entrypoint restores ``.runner`` and ``.credentials`` from ``<creds volume>/<sha256 of labels:org>`` and needs
        no registration token when that entry exists. Read-only on the host: the key comes from the rendered Compose
        service, the volume from the existing container's creds mount, and the entry is tested inside the runner while
        it runs, else through the container's own image. Anything but a positive read refuses, naming ``--token-file``.

        OMN-28167: a change of the declared labels changes the key. An entry holding this runner's own registration
        under another key then counts too; the roll copies it under the new key for the recreate. Returns the declared
        labels of each such runner.
        """
        lookup = shlex.quote(_REGISTRATION_LOOKUP)
        relabelled: dict[str, tuple[str, ...]] = {}
        missing: list[str] = []
        for name in targets:
            rc, output = await self._remote_in_cache(
                request,
                name,
                token_vars,
                f'if test -n "$hit" && ! test_in test -e "$root/$key/{_STAGED_MARK}"; then '
                f"echo {_CACHED}\n"
                f'elif bash_in {lookup} lookup "$root" {shlex.quote(name)} "${{identity#*:}}"; then\n'
                f'echo "{_CACHED_OTHER} ${{identity%%:*}}"\n'
                "else exit 1; fi",
                header="# onex-cached-credentials-probe\n",
            )
            verdict, _, labels = output.strip().partition(" ")
            if not rc and verdict == _CACHED_OTHER:
                relabelled[name] = tuple(labels.split(","))
            elif rc or verdict != _CACHED:
                missing.append(name)
        if missing:
            raise RunnerRollError(
                f"No registration token was given and no cached credentials were confirmed for {', '.join(missing)}; "
                "pass --token-file so the entrypoint can register them."
            )
        return relabelled

    async def _remote_in_cache(
        self,
        request: ModelRunnerImageRollRequest,
        name: str,
        token_vars: tuple[str, ...],
        body: str,
        *,
        header: str = "",
        write: bool = False,
    ) -> tuple[int, str]:
        """OMN-28167: run ``body`` on the host with the runner's cache ``$key``, ``$root`` and volume in reach."""
        script = _cache_script(
            name,
            _service(name, request.prefix, self._layout(request)[1]),
            token_vars,
            self._compose_env(request),
            self._compose(request),
            write=write,
        )
        return await self._remote(
            request.host, header + script + body, timeout=_STAGE_LIMIT_SECONDS
        )

    async def _stage_registration(
        self,
        request: ModelRunnerImageRollRequest,
        name: str,
        token_vars: tuple[str, ...],
    ) -> None:
        """OMN-28167: copy the runner's own registration under the declared label set's key before its recreate."""
        stage = shlex.quote(_STAGE_REGISTRATION)
        rc, _ = await self._remote_in_cache(
            request,
            name,
            token_vars,
            f'test_in test -e "$root/$key/{_STAGED_MARK}" || '
            f'bash_in {stage} stage "$root" {shlex.quote(name)} "${{identity#*:}}" "$key"',
            write=True,
        )
        if rc:
            raise RunnerRollError(
                f"HALT: could not keep the cached registration of {name} (exit {rc}); it was not recreated."
            )

    async def _drop_staged_registration(
        self,
        request: ModelRunnerImageRollRequest,
        name: str,
        token_vars: tuple[str, ...],
    ) -> None:
        """OMN-28167: remove the copied entry, so that a later recreate with a token registers the declared labels."""
        rc, _ = await self._remote_in_cache(
            request,
            name,
            token_vars,
            f'if test_in test -e "$root/$key/{_STAGED_MARK}"; then test_in rm -rf -- "$root/$key"; fi',
            write=True,
        )
        if rc:
            _LOG.warning(
                "%s: the copied registration entry could not be removed on %s (exit %s)",
                name,
                request.host,
                rc,
            )

    async def _labels_unlisted(
        self,
        request: ModelRunnerImageRollRequest,
        org: str,
        relabelled: dict[str, tuple[str, ...]],
    ) -> tuple[str, ...]:
        """OMN-28167: the declared labels GitHub does not list for a runner that keeps its registration.

        A recreate from the cache changes no label on GitHub, so the roll names each one still to be added. A row
        with no label list reads ``<runner>=unread``.
        """
        unlisted: list[str] = []
        for name, declared in relabelled.items():
            rows = await self._registry_rows(org, name, request)
            listed = rows[0].get("labels") if len(rows) == 1 else None
            if not isinstance(listed, list):
                unlisted.append(f"{name}=unread")
                continue
            held = {
                str(label.get("name")).lower()
                for label in listed
                if isinstance(label, dict)
            }
            absent = [label for label in declared if label.lower() not in held]
            if absent:
                unlisted.append(f"{name}={','.join(absent)}")
        if unlisted:
            _LOG.warning(
                "Registration kept; GitHub does not list these declared labels: %s",
                "; ".join(unlisted),
            )
        return tuple(unlisted)

    async def _require_listed_registrations(
        self,
        request: ModelRunnerImageRollRequest,
        org: str,
        targets: tuple[str, ...],
    ) -> None:
        """OMN-24239: a cached credential is only usable while GitHub still lists the runner.

        GitHub removes a runner that stays offline, and its credential volume keeps the entry. Recreating it with no
        token would start a runner that can never come online, so a target the registry does not list refuses
        before any host change.
        """
        unlisted = [
            name
            for name in targets
            if (await self._registry(org, name, request))[0] == "unknown"
        ]
        if unlisted:
            raise RunnerRollError(
                f"GitHub lists no registration for {', '.join(unlisted)}, so a cached credential cannot bring "
                "the runner back; pass --token-file so the entrypoint can register it."
            )

    async def _recreate(
        self,
        request: ModelRunnerImageRollRequest,
        name: str,
        previous_id: str,
        token: bytes,
        image_tag: str,
        token_vars: tuple[str, ...],
        *,
        stopped: bool = False,
    ) -> bool:
        # Do the process check and stop back-to-back on the host. Use the inspected
        # ID so a concurrent replacement cannot cause us to stop a different runner.
        exports = " ".join(f'export {var}="$handle";' for var in token_vars)
        service = _service(name, request.prefix, self._layout(request)[1])
        override = json.dumps({"services": {service: {"image": image_tag}}})
        retiring = f"{name}-retiring-{previous_id[:12]}"
        if stopped:
            # OMN-24239: no process to check and nothing to stop; a container that started since it was read is busy.
            guard = (
                "state=$(docker inspect --type container --format '{{.State.Status}}' \"$current\") "
                f"|| exit {_BUSY}\n"
                f'case "$state" in exited|created) ;; *) exit {_BUSY} ;; esac'
            )
            stop = "true"
        else:
            # OMN-28182: a check and a stop with a grace killed a job the listener took in between.
            guard = "true"
            stop = ModelRunnerDrainPolicy(
                wait_seconds=request.drain_wait_seconds
            ).drain_then_stop('"$current"', _BUSY)
        # OMN-28167: made before the stop, so a folder that cannot be made leaves the runner running.
        create = _job_folder_commands(
            request.repo_root / "docker" / self._layout(request)[0], service
        )
        # OMN-26105: with no token the entrypoint restores the cached registration; the handle stays empty.
        token_guard = 'test -n "$handle"' if token else "true"
        script = f"""
set +x
set -euo pipefail
cd {_DOCKER_DIR}
handle=$(cat)
{token_guard}
dead=$(docker ps -a --filter 'name=^/{request.prefix}-[0-9]+$' --filter status=dead -q) || exit {_BUSY}
test -z "$dead" || exit {_BUSY}
current=$(docker inspect --type container --format '{{{{.Id}}}}' {name}) || exit {_BUSY}
test "$current" = {shlex.quote(previous_id)} || exit {_BUSY}
{guard}
old_service=$(docker inspect --type container --format '{{{{index .Config.Labels "com.docker.compose.service"}}}}' "$current")
{create}{stop}
set_aside=no
if [ "$old_service" != {service} ]; then
    # The renamed service keeps container_name, so the old container must free the name for the new one. It is only
    # renamed and stays stopped; it is removed after the new container reads back online.
    docker rename "$current" {retiring}
    set_aside=yes
fi
{self._compose_env(request)}{exports}
if ! printf '%s\n' {shlex.quote(override)} |
    {self._compose(request)} -f - up -d --force-recreate --no-deps --no-build --pull never {service}; then
    if [ "$set_aside" = yes ]; then
        docker rm -f {name} || true
        docker rename {retiring} {name}
        docker start {name}
    fi
    exit 1
fi
"""
        try:
            rc, _ = await self._remote(
                request.host,
                script,
                stdin=token,
                timeout=_STAGE_LIMIT_SECONDS + request.drain_wait_seconds,
            )
        except (OSError, TimeoutError) as exc:
            raise RunnerUncertainRecreateError(
                f"HALT: lost recreate readback for {name}."
            ) from exc
        if rc == _BUSY:
            return False
        if rc == 255:
            raise RunnerUncertainRecreateError(
                f"HALT: SSH lost recreate readback for {name}."
            )
        if rc:
            raise RunnerRollError(f"HALT: recreate failed for {name} (exit {rc}).")
        return True

    async def _wait_online(
        self,
        request: ModelRunnerImageRollRequest,
        name: str,
        previous_id: str,
        image: str,
        org: str,
    ) -> bool:
        for _ in range(_ONLINE_POLLS):
            container = await self._container(request, name)
            if (
                container is not None
                and container[0] != previous_id
                and container[1] == image
            ):
                rc, _ = await self._remote(
                    request.host,
                    f"set -o pipefail; docker logs --tail 80 {shlex.quote(container[0])} 2>&1 | grep -F 'Listening for Jobs'",
                )
                # A snapshot predates the recreate: the new container's listener line is the readback then.
                if rc == 0 and (
                    request.registry_snapshot
                    or (await self._registry(org, name, request))[0] == "online"
                ):
                    return True
            await asyncio.sleep(_POLL_INTERVAL_SECONDS)
        return False

    async def _remove_set_aside(
        self, request: ModelRunnerImageRollRequest, name: str, previous_id: str
    ) -> None:
        """OMN-19998: remove the previous container once its replacement has read back online.

        Compose removes the old container itself when the service name did not change; only a renamed service leaves
        one behind. It is addressed by the ID inspected before the recreate and removed only if still present.
        """
        quoted = shlex.quote(previous_id)
        rc, _ = await self._remote(
            request.host,
            f"if docker inspect --type container {quoted} >/dev/null 2>&1; then docker rm {quoted}; fi",
        )
        if rc:
            _LOG.warning(
                "%s: replaced container %s could not be removed on %s (exit %s)",
                name,
                previous_id[:12],
                request.host,
                rc,
            )

    @staticmethod
    async def _retry_pause() -> None:
        await asyncio.sleep(_POLL_INTERVAL_SECONDS)

    async def _roll(
        self,
        request: ModelRunnerImageRollRequest,
        *,
        targets: tuple[str, ...],
        image_tag: str,
        token: bytes,
        org: str,
        token_vars: tuple[str, ...],
        relabelled: frozenset[str] = frozenset(),
    ) -> ModelRunnerImageRollResult:
        image = await self._prepare_image(request, image_tag)
        recreated: list[str] = []
        pending = list(targets)
        for attempt in range(_RETRY_PASSES + 1):
            if attempt:
                await self._retry_pause()
            retry: list[str] = []
            for name in pending:
                try:
                    container = await self._idle_container(request, name, org)
                    # OMN-24239: a stopped container runs no job, so it is idle by construction and is judged without a
                    # registry read (GitHub drops a runner that was offline for two weeks).
                    stopped = False
                    if container is None:
                        container = await self._stopped_container(request, name)
                        stopped = container is not None
                    if container is None:
                        retry.append(name)
                        continue
                    previous_id, current_image = container
                    drift: tuple[str, ...] = ()
                    if stopped:
                        # OMN-24239: a stopped container is always replaced, whatever image it holds.
                        _LOG.info("%s: stopped container, recreating", name)
                    elif current_image == image:
                        drift = await self._config_drift(
                            request, name, previous_id, token_vars
                        )
                        if not drift:
                            _LOG.info(
                                "%s: online on the declared image, configuration in sync",
                                name,
                            )
                            continue
                        _LOG.info(
                            "%s: configuration differs from the synced Compose: %s",
                            name,
                            ", ".join(drift),
                        )
                    if name in relabelled:
                        await self._stage_registration(request, name, token_vars)
                    if not await self._recreate(
                        request,
                        name,
                        previous_id,
                        token,
                        image_tag,
                        token_vars,
                        **({"stopped": True} if stopped else {}),
                    ):
                        if name in relabelled:
                            await self._drop_staged_registration(
                                request, name, token_vars
                            )
                        retry.append(name)
                        continue
                    if not await self._wait_online(
                        request, name, previous_id, image, org
                    ):
                        raise RunnerRollError(
                            f"HALT: {name} did not return online on {image_tag}; "
                            f"the previous container {previous_id[:12]} was stopped, not removed."
                        )
                    # Only a runner read back online has restored the copy; a halted one keeps it.
                    if name in relabelled:
                        await self._drop_staged_registration(request, name, token_vars)
                    await self._remove_set_aside(request, name, previous_id)
                    if drift:
                        # A comparison that cannot converge stops at this runner, not the pool.
                        replaced = await self._container(request, name)
                        if replaced is None or await self._config_drift(
                            request, name, replaced[0], token_vars
                        ):
                            raise RunnerRollError(
                                f"HALT: {name} still differs from the synced Compose after its recreate."
                            )
                except RunnerUncertainRecreateError:
                    raise
                except (RunnerRollError, OSError, TimeoutError) as exc:
                    reason = (
                        str(exc)
                        if isinstance(exc, RunnerRollError)
                        else type(exc).__name__
                    )
                    return ModelRunnerImageRollResult(
                        success=False,
                        image=image_tag,
                        recreated=tuple(recreated),
                        error_message=f"{name}: {reason}",
                    )
                recreated.append(name)
                _LOG.info("%s: recreated and read back online on %s", name, image_tag)
                if request.limit and len(recreated) == request.limit:
                    return ModelRunnerImageRollResult(
                        success=True, image=image_tag, recreated=tuple(recreated)
                    )
            pending = retry
            if not pending:
                return ModelRunnerImageRollResult(
                    success=True, image=image_tag, recreated=tuple(recreated)
                )
            _LOG.info("Busy or unreadable, left untouched: %s", ", ".join(pending))
        return ModelRunnerImageRollResult(
            success=False,
            image=image_tag,
            recreated=tuple(recreated),
            error_message=f"Still busy or unreadable after retries: {', '.join(pending)}",
        )
