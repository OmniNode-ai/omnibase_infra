# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Converge TMPDIR binds using Compose and SSH, without recreating a runner."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shlex
import sys
from pathlib import Path

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.enums.enum_compose_mount_type import EnumComposeMountType
from omnibase_infra.enums.enum_host_volume_writer import EnumHostVolumeWriter
from omnibase_infra.models.model_action_archive_cache_fill_result import (
    ModelActionArchiveCacheFillResult,
)
from omnibase_infra.models.model_deploy_runners_request import ModelDeployRunnersRequest
from omnibase_infra.models.model_deploy_runners_result import ModelDeployRunnersResult
from omnibase_infra.models.model_runner_group_policy import ModelRunnerGroupPolicy
from omnibase_infra.models.model_runner_host_volume_policy import (
    ModelRunnerHostVolumePolicy,
)
from omnibase_infra.models.model_runner_lab_host_table_policy import (
    ModelRunnerLabHostTablePolicy,
)
from omnibase_infra.models.model_runner_lab_host_table_result import (
    ModelRunnerLabHostTableResult,
)
from omnibase_infra.models.model_runner_tmp_compose import ModelRunnerTmpCompose
from omnibase_infra.models.model_runner_tmp_policy import ModelRunnerTmpPolicy
from omnibase_infra.observability.runner_health.model_runner_fleet_config import (
    load_runner_fleet_config,
)

_LOG = logging.getLogger(__name__)
_PAUSE_DIR_TARGET_SUFFIX = "/.onex-disk-admission-pause"
_WORK_TARGET_SUFFIX = "/actions-runner/_work"
_COMPOSE_PREAMBLE = (
    'export PATH="/usr/local/bin:/opt/homebrew/bin:$PATH"; '
    'if [ -f "$HOME/.omnibase/runners/docker-cli/config.json" ]; then '
    'export DOCKER_CONFIG="$HOME/.omnibase/runners/docker-cli"; fi; '
)
# The node's runtime entry for the cache fill, run as a file so this handler names no
# node module (the node-boundary gate keeps handlers from importing their node).
_FILL_ENTRY = (
    Path(__file__).resolve().parents[1]
    / "nodes"
    / "node_deploy_runners"
    / "runtime_action_archive_cache_fill.py"
)


class HandlerDeployRunners:
    """Own the SSH effects and return one typed success or named refusal."""

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.EFFECT

    async def _remote(self, host: str, command: str, timeout: int) -> str:
        process = await asyncio.create_subprocess_exec(
            "ssh",
            "--",
            host,
            command,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
        )
        try:
            stdout, _ = await asyncio.wait_for(process.communicate(), timeout)
        except TimeoutError:
            process.kill()
            await process.wait()
            raise
        if process.returncode:
            raise OSError(f"SSH exited {process.returncode}")
        return stdout.decode()

    async def _rsync(self, source: str, host: str, target: str, timeout: int) -> None:
        process = await asyncio.create_subprocess_exec(
            "rsync",
            "-a",
            "--ignore-existing",
            "--exclude=.sources",
            f"{source}/",
            f"{host}:{target}/",
            stdin=asyncio.subprocess.DEVNULL,
        )
        try:
            await asyncio.wait_for(process.wait(), timeout)
        except TimeoutError:
            process.kill()
            await process.wait()
            raise
        if process.returncode:
            raise OSError(f"rsync exited {process.returncode}")

    async def _fill(
        self, fleet_config: str, clone_root: str, timeout: int
    ) -> ModelActionArchiveCacheFillResult:
        """Run the fill through its node runtime entry and read its one result line."""
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            str(_FILL_ENTRY),
            "--config",
            fleet_config,
            "--clone-root",
            clone_root,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
        )
        try:
            stdout, _ = await asyncio.wait_for(process.communicate(), timeout)
        except TimeoutError:
            process.kill()
            await process.wait()
            raise
        prefix = "[action-archive-cache-fill] "
        for line in stdout.decode().splitlines():
            if line.startswith(prefix):
                return ModelActionArchiveCacheFillResult.model_validate_json(
                    line[len(prefix) :]
                )
        raise ValueError("the fill printed no result line")

    async def _sync_action_archive_cache(
        self, request: ModelDeployRunnersRequest, timeout: int
    ) -> tuple[str, ...]:
        """OMN-24299: fill the cache on this host and copy it to the runner host.

        Fail-open by construction: a runner that finds no archive downloads from
        GitHub as it always did, so every problem is a named warning, never a
        refusal. rsync ``--ignore-existing`` because an archive is keyed by its
        sha and immutable; ``--exclude=.sources`` because the fill's fetch mirrors
        are deploy-host working state.
        """
        if not request.fleet_config or not request.clone_root:
            return ()
        try:
            fleet = load_runner_fleet_config(Path(request.fleet_config))
        except (OSError, ValueError):
            return ("ACTION-ARCHIVE-CONFIG: the fleet declaration cannot be read.",)
        row = next((h for h in fleet.hosts if h.host == request.host), None)
        cache = fleet.action_archive_cache
        if (
            row is None
            or row.action_archive_host_root is None
            or not (cache and cache.active)
        ):
            return ()
        try:
            filled = await self._fill(
                request.fleet_config, request.clone_root, cache.refresh_interval_seconds
            )
        except (OSError, TimeoutError, ValueError):
            return ("ACTION-ARCHIVE-FILL the fill did not finish.",)
        warnings = [
            f"ACTION-ARCHIVE-FILL {f.reason_code} {f.ref}" for f in filled.failed
        ]
        if not filled.staging_root:
            return tuple(warnings)
        root = row.action_archive_host_root
        try:
            # Owned by the deploy user (so rsync can write it) and read-only to the
            # runner containers, which mount it ro; sudo as the TMPDIR directories do.
            await self._remote(
                request.host,
                f'set -eu; sudo -n install -d -o "$(id -un)" -m 0755 -- {shlex.quote(root)}',
                timeout,
            )
            await self._rsync(filled.staging_root, request.host, root, timeout)
        except (OSError, TimeoutError):
            warnings.append(
                f"ACTION-ARCHIVE-SYNC host={request.host}: cannot copy the cache to {root}."
            )
        return tuple(warnings)

    async def _write_remote(
        self, host: str, word: str, data: str, timeout: int
    ) -> None:
        """Overwrite the file named by the shell word ``word`` in place (inode, owner and mode kept)."""
        process = await asyncio.create_subprocess_exec(
            "ssh",
            "--",
            host,
            f"set -eu; test -f {word}; cat > {word}",
            stdin=asyncio.subprocess.PIPE,
        )
        try:
            await asyncio.wait_for(process.communicate(data.encode()), timeout)
        except TimeoutError:
            process.kill()
            await process.wait()
            raise
        if process.returncode:
            raise OSError(f"SSH exited {process.returncode}")

    async def _converge_lab_host_table(
        self, request: ModelDeployRunnersRequest, timeout: int
    ) -> ModelRunnerLabHostTableResult:
        """OMN-26098: the lab host table copy; its path is exported into the compose process, never written (OMN-24239)."""
        return await ModelRunnerLabHostTablePolicy().converge(
            host=request.host,
            env_file=str(Path(request.host_dir) / "docker" / ".env"),
            projection=request.lab_host_table_projection,
            run=self._remote,
            write=self._write_remote,
        )

    @staticmethod
    def _job_dir_root(request: ModelDeployRunnersRequest) -> str | None:
        """OMN-26093: the host root the pool's job directories are declared under, if any.

        Unreadable or absent declarations read as no root, so a pool with no declared root
        keeps preparing the TMPDIR and pause directories alone, as before.
        """
        if not request.fleet_config:
            return None
        try:
            fleet = load_runner_fleet_config(Path(request.fleet_config))
        except (OSError, ValueError):
            return None
        row = next((h for h in fleet.hosts if h.host == request.host), None)
        if row is None or row.runner_name_prefix != request.prefix.removesuffix("-eph"):
            return None
        return row.job_dir_host_root

    async def _volume_refusal(
        self,
        request: ModelDeployRunnersRequest,
        writers: dict[str, EnumHostVolumeWriter],
        timeout: int,
    ) -> tuple[str | None, tuple[str, ...]]:
        """OMN-28173: refuse a work folder or cache on a volume the host does not declare for it, or one past its mark."""
        try:
            fleet = load_runner_fleet_config(Path(request.fleet_config or ""))
        except (OSError, ValueError):
            return None, ()
        row = next((h for h in fleet.hosts if h.host == request.host), None)
        if row is None or not writers:
            return None, ()
        if not row.volumes:
            return None, (
                f"RUNNER-VOLUME-UNCHECKED host={request.host}: its row declares no volumes.",
            )
        volumes = ModelRunnerHostVolumePolicy(host=request.host, declared=row.volumes)
        script = volumes.reading_script(
            tuple(sorted(writers)), ModelRunnerLabHostTablePolicy().store_read_fragment
        )
        try:
            reading = await self._remote(request.host, script, timeout)
            return volumes.refusal(writers, reading), ()
        except (OSError, TimeoutError, ValueError):
            return (
                f"RUNNER-VOLUME-UNREAD host={request.host}: its volumes could not be read.",
                (),
            )

    async def _render_local_compose(
        self, request: ModelDeployRunnersRequest, timeout: int
    ) -> ModelRunnerTmpCompose:
        """Render the group lines of this checkout's Compose file on the runner host."""
        compose_text = Path(request.compose_file).read_text()
        document = ModelRunnerGroupPolicy().group_document(compose_text)
        table = ModelRunnerLabHostTablePolicy()
        env_prefix = table.pool_env_prefix(
            compose_text, signing_key=False, environ=request.forwarded_environment
        )
        # The installer reads the org URL from the store for every pool.
        if "${GITHUB_ORG_URL" in document:
            env_prefix += table.store_read_fragment(("GITHUB_ORG_URL",))
        compose = shlex.join(
            [
                "docker",
                "compose",
                "--project-directory",
                str(Path(request.host_dir) / "docker"),
                "-f",
                "-",
                "config",
                "--format",
                "json",
            ]
        )
        process = await asyncio.create_subprocess_exec(
            "ssh",
            "--",
            request.host,
            f"set -eu; {_COMPOSE_PREAMBLE}{env_prefix}{compose}",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        )
        try:
            stdout, _ = await asyncio.wait_for(
                process.communicate(document.encode()), timeout
            )
        except TimeoutError:
            process.kill()
            await process.wait()
            raise
        if process.returncode:
            raise OSError(f"SSH exited {process.returncode}")
        return ModelRunnerTmpCompose.model_validate_json(stdout)

    async def _read_runner_groups(self, org: str, timeout: int) -> object:
        """The organisation's runner groups, read with the deploying machine's gh login."""
        process = await asyncio.create_subprocess_exec(
            "gh",
            "api",
            "--paginate",
            "--slurp",
            f"/orgs/{org}/actions/runner-groups?per_page=100",
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
        )
        try:
            stdout, _ = await asyncio.wait_for(process.communicate(), timeout)
        except TimeoutError:
            process.kill()
            await process.wait()
            raise
        if process.returncode:
            raise OSError(f"gh exited {process.returncode}")
        return json.loads(stdout)

    async def _group_refusal(
        self, request: ModelDeployRunnersRequest, timeout: int
    ) -> str | None:
        """OMN-28190: why no runner may register from this Compose file, or None."""
        policy = ModelRunnerGroupPolicy()
        try:
            rendered = await self._render_local_compose(request, timeout)
            targets = policy.targets(rendered, request.org)
        except (OSError, ValueError, TimeoutError):
            targets = ()
        if not targets:
            return f"RUNNER-GROUP-UNREAD host={request.host}: the group its runners register in cannot be read from the Compose file."
        for org, group in targets:
            try:
                listing = await self._read_runner_groups(org, timeout)
                refused = policy.refusal(org, group, listing)
            except (OSError, ValueError, TimeoutError):
                return f"RUNNER-GROUP-UNREAD org={org} group={group}: its settings could not be read."
            if refused is not None:
                return refused
        return None

    async def handle(
        self, request: ModelDeployRunnersRequest
    ) -> ModelDeployRunnersResult:
        if request.group_check and not request.dry_run:
            refusal = await self._group_refusal(
                request, ModelRunnerTmpPolicy().timeout_seconds
            )
            if refusal is not None:
                return ModelDeployRunnersResult(success=False, error_message=refusal)
        if request.dry_run:
            return ModelDeployRunnersResult(success=True)
        if not request.secondary:
            if request.env_file_converge:
                converged = await ModelRunnerLabHostTablePolicy().converge(
                    host=request.host,
                    env_file=str(Path(request.host_dir) / "docker" / ".env"),
                    projection=None,
                    run=self._remote,
                    write=self._write_remote,
                )
                if not converged.success:
                    return ModelDeployRunnersResult(
                        success=False, error_message=converged.error_message
                    )
            return ModelDeployRunnersResult(success=True)
        try:
            policy = ModelRunnerTmpPolicy()
            compose_text = Path(request.compose_file).read_text()
            # Read only the registration variable names; no credential value
            # leaves the remote Compose stdout -> typed model boundary.
            token_vars = sorted(
                set(re.findall(r"RUNNER_TOKEN:\s*\$\{([A-Z0-9_]+)", compose_text))
            )
            # OMN-26098: a compose that mounts the lab host table needs the copy and the env key in place before
            # Compose renders it, here and at the container create that follows.
            # OMN-24239: that compose's settings come from the store and the table path from the process
            # environment, so the host's docker/.env holds nothing.
            table = ModelRunnerLabHostTablePolicy()
            env_prefix = table.pool_env_prefix(
                compose_text, environ=request.forwarded_environment
            )
            if table.env_key in compose_text:
                converged = await self._converge_lab_host_table(
                    request, policy.timeout_seconds
                )
                if not converged.success:
                    return ModelDeployRunnersResult(
                        success=False, error_message=converged.error_message
                    )
            exports = " ".join(f"export {name}=preflight;" for name in token_vars)
            compose = shlex.join(
                [
                    "docker",
                    "compose",
                    "-p",
                    request.prefix,
                    "-f",
                    str(
                        Path(request.host_dir)
                        / "docker"
                        / Path(request.compose_file).name
                    ),
                    "config",
                    "--format",
                    "json",
                ]
            )
            rendered = await self._remote(
                request.host,
                f"set -eu; {_COMPOSE_PREAMBLE}{env_prefix}{exports} {compose}",
                policy.timeout_seconds,
            )
            rendered_compose = ModelRunnerTmpCompose.model_validate_json(rendered)
            services = rendered_compose.services
            job_root = self._job_dir_root(request)
            directories: dict[str, str] = {}
            writers: dict[str, EnumHostVolumeWriter] = {}
            for number in range(1, request.count + 1):
                service = services[f"{request.prefix}-{number}"]
                tmpdir = service.environment.get("TMPDIR")
                for volume in service.volumes:
                    if volume.type is EnumComposeMountType.BIND:
                        if policy.is_cache_target(volume.target):
                            writers[volume.source] = EnumHostVolumeWriter.RUNNER_CACHE
                        elif volume.target == tmpdir or volume.target.endswith(
                            _WORK_TARGET_SUFFIX
                        ):
                            writers[volume.source] = EnumHostVolumeWriter.RUNNER_WORK
                    # OMN-28167: a named volume backed by a host folder needs that folder created runner-owned.
                    if volume.type is EnumComposeMountType.VOLUME:
                        declaration = rendered_compose.volumes.get(volume.source)
                        device = (
                            declaration.driver_opts.get("device")
                            if declaration is not None
                            else None
                        )
                        if device:
                            if not Path(device).is_absolute() or "\n" in device:
                                raise ValueError("invalid TMPDIR source")
                            writers[device] = EnumHostVolumeWriter.RUNNER_WORK
                            directories[device] = policy.job_dir_mode
                    # OMN-25674: the disk-admission pause directory is a bind source too;
                    # Docker creates it root-owned and the hook writes its marker as runner.
                    # OMN-26093: every other bind whose source is under the pool's declared
                    # job-directory root (workspace, caches) is created runner-owned too, so a
                    # runner's first job does not meet a root-owned cache directory.
                    # OMN-26113: and so is every cache bind (``~/.npm``, ``~/.cache/<name>``) of any
                    # pool, declared root or not: a pool's prefix is never its host row's, so the
                    # declared root alone left the h051 caches to Docker, which creates them root-owned.
                    under_job_root = (
                        job_root is not None
                        and Path(volume.source).is_absolute()
                        and Path(volume.source).is_relative_to(job_root)
                    ) or policy.is_cache_target(volume.target)
                    if volume.type is EnumComposeMountType.BIND and (
                        volume.target == tmpdir
                        or volume.target.endswith(_PAUSE_DIR_TARGET_SUFFIX)
                        or under_job_root
                    ):
                        if (
                            not Path(volume.source).is_absolute()
                            or "\n" in volume.source
                        ):
                            raise ValueError("invalid TMPDIR source")
                        if volume.target == tmpdir:
                            directories[volume.source] = policy.mode
                        elif volume.target.endswith(_PAUSE_DIR_TARGET_SUFFIX):
                            directories[volume.source] = policy.pause_dir_mode
                        else:
                            directories[volume.source] = policy.job_dir_mode
        except (OSError, ValueError, KeyError, TimeoutError):
            return ModelDeployRunnersResult(
                success=False,
                error_message=f"RUNNER-TMP-DISCOVERY host={request.host}: cannot resolve TMPDIR binds.",
            )

        refused, unchecked = await self._volume_refusal(
            request, writers, policy.timeout_seconds
        )
        if refused is not None:
            return ModelDeployRunnersResult(success=False, error_message=refused)

        prepared: list[str] = []
        for directory, mode in sorted(directories.items()):
            quoted = shlex.quote(directory)
            install = shlex.join(
                [
                    "sudo",
                    "-n",
                    "install",
                    "-d",
                    "-o",
                    str(policy.uid),
                    "-m",
                    mode,
                    "--",
                    directory,
                ]
            )
            try:
                await self._remote(
                    request.host,
                    f"set -eu; test ! -L {quoted}; {install}",
                    policy.timeout_seconds,
                )
            except (OSError, TimeoutError):
                return ModelDeployRunnersResult(
                    success=False,
                    prepared=tuple(prepared),
                    error_message=f"RUNNER-TMP-PREPARE host={request.host} path={directory}: cannot prepare directory.",
                )
            try:
                actual = await self._remote(
                    request.host,
                    f"LC_ALL=C stat -c '%F:%u:%a' -- {quoted}",
                    policy.timeout_seconds,
                )
                if actual.strip() != f"directory:{policy.uid}:{mode}":
                    raise ValueError("directory readback differs")
            except (OSError, ValueError, TimeoutError):
                return ModelDeployRunnersResult(
                    success=False,
                    prepared=tuple(prepared),
                    error_message=f"RUNNER-TMP-VERIFY host={request.host} path={directory}: owner or mode readback failed.",
                )
            prepared.append(directory)
            _LOG.info(
                "RUNNER-TMP-READY host=%s path=%s uid=%s mode=%s",
                request.host,
                directory,
                policy.uid,
                mode,
            )
        warnings = await self._sync_action_archive_cache(
            request, policy.timeout_seconds
        )
        return ModelDeployRunnersResult(
            success=True, prepared=tuple(prepared), warnings=(*unchecked, *warnings)
        )
