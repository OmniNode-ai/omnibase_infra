# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Where the runner installer reads the lab host table from, where the containers read it, and how it is converged."""

from __future__ import annotations

import logging
import re
import shlex
from collections.abc import Awaitable, Callable, Mapping

from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.models.model_runner_lab_host_table_result import (
    ModelRunnerLabHostTableResult,
)
from omnibase_infra.models.model_runner_memory_policy import ModelRunnerMemoryPolicy

_LOG = logging.getLogger(__name__)

# ``(host, shell command, timeout seconds) -> stdout``; raises OSError or TimeoutError on a failed command.
RunOnHost = Callable[[str, str, int], Awaitable[str]]
# ``(host, shell word naming the file, new content, timeout seconds)``; overwrites the file in place.
WriteOnHost = Callable[[str, str, str, int], Awaitable[None]]


class ModelRunnerLabHostTablePolicy(BaseModel):
    """OMN-26098: the declared source and the installer-owned copy of the lab host table.

    The declared source is the overlay projection on the runner host (owner-only, mode 0600, owned by the deploy user).
    A runner container cannot read that file, so each deploy copies it to ``copy_home_relative`` and exports the
    copy's absolute path as ``env_key`` into the compose process (:meth:`export_prefix`); every runner compose mounts
    that path read-only at ``/etc/onex/lab_run_hosts.yaml``. No host file carries the key (OMN-24239, operator rulings
    2026-12-08T13:10:12Z and 13:15:15Z: a host keeps only its bootstrap file): a key a former deploy wrote into the
    host's ``docker/.env`` is removed by :meth:`converge`, and the file itself is removed once every line it still
    holds is a served name the store answers for (:meth:`held_names`, :meth:`store_answer_script`); a file holding any
    other line is left alone. The settings the pool composes read from that file by hand
    (:attr:`store_setting_names`) are read from the settings store at start instead (:meth:`store_read_fragment`).

    Both paths are relative to the home directory of the SSH user on the runner host, resolved on that host. The
    deploy request's ``lab_host_table_projection`` (``RUNNER_LAB_HOST_TABLE_PROJECTION`` in the deploying
    environment) replaces the projection path.

    ``reader_uid`` is the uid the Runner.Worker runs as: ``docker/runners/Dockerfile`` creates ``runner`` as uid 1001,
    the entrypoint starts as root and drops to it with gosu. The copy is owned by that uid and by the deploy user's
    group, mode 0440: the runner and the deploy user read it, no other host user does, and nobody writes it but root.

    The two installers that end in ``docker compose up`` of such a pool (the deploy effect and the secondary pool image
    roll) each hand their own SSH seam to :meth:`converge`.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    env_key: str = "RUNNER_LAB_HOST_TABLE"
    projection_home_relative: str = (
        ".local/state/onex/overlay-store/lab_hosts/overlay.yaml"
    )
    env_file_home_relative: str = ".omnibase/runners/docker/.env"
    #: Pool compose settings the host's ``docker/.env`` used to hold by hand; the installer reads them from the store.
    store_setting_names: tuple[str, ...] = (
        "GITHUB_ORG_URL",
        "LLM_ENDPOINT_CIDR_ALLOWLIST",
        "UV_HTTP_TIMEOUT",
    )
    #: The merge-queue pool's runner group name; read in a call of its own, only by a compose that names it.
    mq_group_setting: str = "MQ_RUNNER_GROUP"
    #: The fleet's local LLM signing key; read in a call of its own, only by a compose that names it.
    signing_key_setting: str = "LOCAL_LLM_SHARED_SECRET"
    #: OMN-19998: the two names an installer's own environment may supply when the store cannot be read. Neither is a
    #: secret, which matters because the remote command string is an ssh argv; the signing key is never in this list.
    forwarded_setting_names: tuple[str, ...] = ("MQ_RUNNER_GROUP", "GITHUB_ORG_URL")
    #: OMN-24239: the names the main fleet file and its overrides interpolate, each with the store key it is read
    #: from, without the host's prefix. The probe's four identity names are the ``ENV_`` keys: the keys without it
    #: belong to another identity.
    fleet_setting_keys: tuple[tuple[str, str], ...] = (
        ("DEPLOY_RUNNER_OMNI_HOME", "DEPLOY_RUNNER_OMNI_HOME"),
        ("DEPLOY_RUNNER_OPERATOR_ENV_FILE", "DEPLOY_RUNNER_OPERATOR_ENV_FILE"),
        ("OMNI_PYPI_CACHE_INDEX", "OMNI_PYPI_CACHE_INDEX"),
        ("INFISICAL_ADDR", "ENV_INFISICAL_ADDR"),
        ("INFISICAL_PROJECT_ID", "ENV_INFISICAL_PROJECT_ID"),
        ("INFISICAL_CLIENT_ID", "ENV_INFISICAL_CLIENT_ID"),
        ("INFISICAL_CLIENT_SECRET", "ENV_INFISICAL_CLIENT_SECRET"),
    )
    fleet_compose_file: str = "docker-compose.runners.yml"
    #: The name under which a host declares its own short name (environment or bootstrap file); upper-cased it is
    #: the prefix of the host's store keys. No prefix is written here.
    host_name_setting: str = "ONEX_LEDGER_HOST_NAME"
    store_reader_home_relative: str = ".omnibase/runners/src/omnibase_infra/nodes/node_setup_local_provision_effect/runtime_host_store_env.py"
    store_folder: str = "/shared/env"
    store_timeout_seconds: int = Field(default=10, gt=0)
    bootstrap_home_relative: str = ".omnibase/.env"
    copy_home_relative: str = ".omnibase/runners/lab-host-table/lab_run_hosts.yaml"
    #: OMN-19311: the runner-readable copy of the bootstrap file's store identity, mounted at ``~/.omnibase/.env`` in a
    #: runner container beside the store reader (``reader_env_key``), so a job can read its settings from the store.
    bootstrap_copy_home_relative: str = (
        ".omnibase/runners/store-bootstrap/bootstrap.env"
    )
    bootstrap_identity_prefix: str = "INFISICAL_"
    reader_env_key: str = "RUNNER_STORE_READER"
    bootstrap_env_key: str = "RUNNER_STORE_BOOTSTRAP"
    reader_uid: int = Field(default=1001, ge=0)
    copy_mode: str = "440"
    copy_dir_mode: str = "750"
    timeout_seconds: int = Field(default=60, gt=0)

    @staticmethod
    def home_path(value: str) -> str:
        """A shell word for ``value``: absolute as is, otherwise under the remote user's home."""
        if value.startswith("/"):
            return shlex.quote(value)
        return f'"$HOME"/{shlex.quote(value)}'

    def without_env_value(self, content: str) -> str:
        """``content`` with every ``env_key=`` line removed and every other byte untouched.

        Lines are split on LF alone, so a last line with no newline keeps none.
        """
        return "".join(
            line
            for line in re.findall(r"[^\n]*\n|[^\n]+", content)
            if not line.startswith(f"{self.env_key}=")
        )

    def held_names(self, content: str) -> tuple[str, ...] | None:
        """The served names ``content`` assigns, or ``None`` when any line holds anything else.

        A blank line and a comment are nothing; every other line must be an assignment (an ``export`` prefix is
        allowed) of a name the store serves. Any other line is a hand-placed value the store does not serve, and the
        file holding it is left alone. Only names are collected, never a value.
        """
        served = self.store_setting_names + (
            self.mq_group_setting,
            self.signing_key_setting,
            *dict(self.fleet_setting_keys),
        )
        held: set[str] = set()
        for raw in content.split("\n"):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            found = re.match(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=", line)
            if found is None or found.group(1) not in served:
                return None
            held.add(found.group(1))
        return tuple(sorted(held))

    def export_prefix(self) -> str:
        """The shell fragment that exports the copy's path as ``env_key`` for the commands after it.

        The path is where :meth:`copy_script` puts the copy, under the SSH user's home on the host, so a command that
        runs after a converge needs nothing from it.
        """
        return (
            f"export {self.env_key}={self.home_path(self.copy_home_relative)}; "
            f"export {self.reader_env_key}={self.home_path(self.store_reader_home_relative)}; "
            f"export {self.bootstrap_env_key}={self.home_path(self.bootstrap_copy_home_relative)}; "
        )

    def compose_env_prefix(self) -> str:
        """The store read and the key export a compose command of a pool that mounts the table starts with."""
        return self.store_read_fragment() + self.export_prefix()

    def pool_env_prefix(
        self,
        compose_text: str,
        *,
        signing_key: bool = True,
        environ: Mapping[str, str] | None = None,
    ) -> str:
        """Every store read and export the commands of the pool whose Compose file is ``compose_text`` start with.

        The signing key and the merge-queue group are each read in a call of their own, and only when the file names
        them (``signing_key=False`` leaves the key to a caller whose script must not name it); the shared settings and the table path follow when it mounts the table. Empty for a file that needs none.
        ``environ`` (the installer's own environment) supplies the forwarded names ahead of every read as ``export NAME=value;`` words, each only when the compose names it and ``environ`` sets it non-empty (no default is supplied). They lead the store reads, which run with ``--only-unset`` and so keep them.
        """
        env = environ or {}
        prefix = "".join(
            f"export {name}={shlex.quote(env[name])}; "
            for name in self.forwarded_setting_names
            if name in compose_text and env.get(name)
        )
        # OMN-28045: before the shared store reads, the pool's memory default from the node contract or the store's override.
        prefix += ModelRunnerMemoryPolicy.from_contract().env_prefix(
            compose_text, self.store_read_fragment
        )
        names = ((self.signing_key_setting,) if signing_key else ()) + (
            self.mq_group_setting,
        )
        for name in names:
            if name in compose_text:
                prefix += self.store_read_fragment((name,))
        # OMN-24239: the main fleet file's own names, read when one of its Compose commands runs.
        if f"${{{self.fleet_setting_keys[0][0]}" in compose_text:
            prefix += self.fleet_read_fragment()
        # OMN-27700: a pool that mounts only the store reader and identity copy (no lab host table) still needs the
        # exports, or Compose refuses the unset name at the TMPDIR discovery render before any runner is created.
        if any(
            key in compose_text
            for key in (self.env_key, self.reader_env_key, self.bootstrap_env_key)
        ):
            prefix += self.compose_env_prefix()
        return prefix

    def store_read_fragment(self, names: tuple[str, ...] | None = None) -> str:
        """The remote shell fragment that exports ``names`` (default :attr:`store_setting_names`) from the settings store.

        A call of its own, apart from the signing-key read of ``deploy-runners.sh``: the reader is all or nothing, so a
        setting the store does not hold yet never blanks the secret. A value the environment already sets is kept, and
        before the first sync the reader is absent and this does nothing, so compose refuses the unset name, naming it.
        """
        reader = f'"$HOME"/{self.store_reader_home_relative}'
        bootstrap = f'"$HOME"/{self.bootstrap_home_relative}'
        joined = " ".join(self.store_setting_names if names is None else names)
        return (
            f'r={reader}; if [ -f "$r" ]; then eval "$(python3 "$r" --folder {self.store_folder} '
            f'--timeout-seconds {self.store_timeout_seconds} --only-unset {bootstrap} {joined})"; fi; '
        )

    def host_prefix_script(self) -> str:
        """The remote shell fragment that sets ``p`` to the host's store key prefix, from the host's own declaration.

        The environment wins over the bootstrap file. A host that declares nothing gets a prefix that says so, which
        the store holds no key under, so a read that needs one refuses naming it.
        """
        name = self.host_name_setting
        bootstrap = f'"$HOME"/{self.bootstrap_home_relative}'
        return (
            f'h="${{{name}:-}}"; [ -n "$h" ] || h="$(sed -n "s/^export //; s/^{name}=//p" {bootstrap} | tr -d \\")" || h=; '
            f'p="$(printf %s "$h" | tr a-z A-Z | tr -c A-Z0-9 _)"; p="${{p:-NO_{name}_DECLARED}}"; '
        )

    def _fleet_requests(self, names: tuple[str, ...]) -> str:
        """The reader's words for ``names``: a fleet name reads its prefixed key, any other name its own."""
        keys = dict(self.fleet_setting_keys)
        return " ".join(
            f'"{name}=${{p}}_{keys[name]}"' if name in keys else name for name in names
        )

    def fleet_read_fragment(self) -> str:
        """The remote shell fragment that makes a Compose command of the main fleet file start from the store.

        It defines ``docker`` so that only a command naming ``fleet_compose_file`` reads, all or nothing, every
        ``fleet_setting_keys`` name the environment does not set. A read that fails refuses that command, and the
        reader's stderr names each missing name. The probe's identity names default to empty in Compose, so without
        this a verify runner would be recreated with no store identity and no error.
        """
        reader = f'"$HOME"/{self.store_reader_home_relative}'
        bootstrap = f'"$HOME"/{self.bootstrap_home_relative}'
        requests = self._fleet_requests(tuple(dict(self.fleet_setting_keys)))
        return (
            f'docker() {{ case " $* " in *{self.fleet_compose_file}\\ *) {self.host_prefix_script()}'
            f'fleet="$(python3 {reader} --folder {self.store_folder} '
            f'--timeout-seconds {self.store_timeout_seconds} --only-unset {bootstrap} {requests})" '
            f'|| return 1; eval "$fleet";; esac; command docker "$@"; }}; '
        )

    def store_answer_script(self, names: tuple[str, ...]) -> str:
        """The remote shell fragment that tells whether the store answers for every name in ``names``.

        Prints ``STORE-OK`` or ``STORE-NO`` and nothing else: the reader prints values on stdout, so its stdout goes
        to ``/dev/null``, while its stderr (names only) is left alone. A reader file that is not installed yet is a
        ``STORE-NO``. With no names nothing is asked and the answer is ``STORE-OK``.
        """
        if not names:
            return "printf 'STORE-OK\\n'; "
        reader = f'"$HOME"/{self.store_reader_home_relative}'
        bootstrap = f'"$HOME"/{self.bootstrap_home_relative}'
        joined = self._fleet_requests(names)
        prefix = (
            self.host_prefix_script()
            if set(names) & set(dict(self.fleet_setting_keys))
            else ""
        )
        return (
            f"{prefix}r={reader}; b={bootstrap}; "
            f'if [ -f "$r" ] && python3 "$r" --folder {self.store_folder} '
            f'--timeout-seconds {self.store_timeout_seconds} "$b" {joined} >/dev/null; '
            f"then printf 'STORE-OK\\n'; else printf 'STORE-NO\\n'; fi; "
        )

    def copy_script(self, projection: str) -> str:
        """The remote script that copies the projection for the runner user and prints ``COPIED:<path>``.

        A missing or empty projection prints ``MISSING:<path>`` and creates nothing.
        """
        uid = self.reader_uid
        return "; ".join(
            [
                "set -eu",
                f"src={self.home_path(projection or self.projection_home_relative)}",
                f"dst={self.home_path(self.copy_home_relative)}",
                'if [ ! -s "$src" ]; then printf "MISSING:%s\\n" "$src"; exit 0; fi',
                'test ! -L "$dst"',
                'grp="$(id -g)"',
                f'sudo -n install -d -o {uid} -g "$grp" -m {self.copy_dir_mode} -- "$(dirname "$dst")"',
                f'if [ ! -e "$dst" ]; then sudo -n install -o {uid} -g "$grp" -m {self.copy_mode} /dev/null "$dst"; fi',
                'sudo -n sh -c \'cat -- "$1" > "$2"\' sh "$src" "$dst"',
                f'sudo -n chown {uid}:"$grp" -- "$dst"',
                f'sudo -n chmod {self.copy_mode} -- "$dst"',
                'printf "COPIED:%s\\n" "$dst"',
            ]
        )

    async def converge(
        self,
        *,
        host: str,
        env_file: str,
        projection: str,
        run: RunOnHost,
        write: WriteOnHost,
    ) -> ModelRunnerLabHostTableResult:
        """Copy the projection for the runner user, then take the key out of ``env_file``.

        ``env_file`` and ``projection`` are absolute or relative to the SSH user's home on ``host``. A missing or
        empty projection refuses, naming the path; nothing is created. The result's path is what the caller exports
        (:meth:`export_prefix`); the file is only ever cleaned, and an absent file is not an error. A file whose every
        remaining line is a served name the store answers for is removed outright; a file holding anything else keeps
        its bytes minus the key. A file kept for holding another line still loses its signing-key line when the store
        answers for that key alone.
        """
        timeout = self.timeout_seconds
        uid = self.reader_uid
        try:
            answer = (await run(host, self.copy_script(projection), timeout)).strip()
        except (OSError, TimeoutError):
            return self._refusal(f"COPY host={host}: cannot copy the projection.")
        kind, _, path = answer.partition(":")
        if kind == "MISSING" and path:
            return self._refusal(
                f"PROJECTION host={host} path={path}: the overlay projection is missing or empty."
            )
        if kind != "COPIED" or not path.startswith("/"):
            return self._refusal(f"COPY host={host}: unreadable copy answer.")
        try:
            actual = await run(
                host, f"LC_ALL=C stat -c '%F:%u:%a' -- {shlex.quote(path)}", timeout
            )
        except (OSError, TimeoutError):
            actual = ""
        if actual.strip() != f"regular file:{uid}:{self.copy_mode}":
            return self._refusal(
                f"VERIFY host={host} path={path}: owner or mode readback failed."
            )
        try:
            bootstrap = (await run(host, bootstrap_copy_script(self), timeout)).strip()
        except (OSError, TimeoutError):
            return self._refusal(
                f"BOOTSTRAP host={host}: cannot copy the store identity."
            )
        if bootstrap.partition(":")[0] not in ("COPIED", "MISSING"):
            return self._refusal(f"BOOTSTRAP host={host}: unreadable copy answer.")
        env_word = self.home_path(env_file)
        try:
            current = await run(
                host, f"if [ -f {env_word} ]; then cat -- {env_word}; fi", timeout
            )
            updated = self.without_env_value(current)
            if updated != current:
                await write(host, env_word, updated, timeout)
            held = self.held_names(updated)
            removed = False
            if held is not None and current != "":
                answered = not held
                if not answered:
                    lines = (
                        (await run(host, self.store_answer_script(held), timeout))
                        .strip()
                        .splitlines()
                    )
                    answered = lines[-1:] == ["STORE-OK"]
                if answered:
                    await run(host, f"rm -f -- {env_word}", timeout)
                    removed = True
                    _LOG.info(
                        "RUNNER-ENV-FILE-REMOVED host=%s path=%s names=%s",
                        host,
                        env_file,
                        held,
                    )
            if not removed:
                stripped = without_signing_key(self, updated)
                if stripped != updated:
                    lines = (
                        (
                            await run(
                                host,
                                self.store_answer_script((self.signing_key_setting,)),
                                timeout,
                            )
                        )
                        .strip()
                        .splitlines()
                    )
                    if lines[-1:] == ["STORE-OK"]:
                        await write(host, env_word, stripped, timeout)
                        _LOG.info(
                            "RUNNER-ENV-FILE-KEY-REMOVED host=%s path=%s name=%s",
                            host,
                            env_file,
                            self.signing_key_setting,
                        )
        except (OSError, TimeoutError, ValueError):
            return self._refusal(
                f"ENV host={host} path={env_file}: cannot update the key."
            )
        _LOG.info(
            "RUNNER-LAB-HOST-TABLE-READY host=%s path=%s uid=%s mode=%s",
            host,
            path,
            uid,
            self.copy_mode,
        )
        return ModelRunnerLabHostTableResult(success=True, path=path)

    @staticmethod
    def _refusal(detail: str) -> ModelRunnerLabHostTableResult:
        return ModelRunnerLabHostTableResult(
            success=False, error_message=f"RUNNER-LAB-HOST-TABLE-{detail}"
        )


def without_signing_key(policy: ModelRunnerLabHostTablePolicy, content: str) -> str:
    """``content`` with every ``signing_key_setting`` assignment removed and every other byte untouched.

    An assignment is a line whose stripped text matches ``^(?:export\\s+)?NAME=``; a commented line is not
    one. Lines are split on LF alone, so a last line with no newline keeps none.
    """
    pattern = re.compile(rf"^(?:export\s+)?{re.escape(policy.signing_key_setting)}=")
    return "".join(
        line
        for line in re.findall(r"[^\n]*\n|[^\n]+", content)
        if not pattern.match(line.strip())
    )


def bootstrap_copy_script(policy: ModelRunnerLabHostTablePolicy) -> str:
    """The remote script that copies the bootstrap file's store identity for the runner user (OMN-19311).

    Only the ``bootstrap_identity_prefix`` lines are copied, so no unrelated setting of the host file reaches a
    runner container. Prints ``COPIED:<path>``; an absent or empty host file prints ``MISSING:<path>`` and creates
    nothing.
    """
    uid = policy.reader_uid
    return "; ".join(
        [
            "set -eu",
            f"src={policy.home_path(policy.bootstrap_home_relative)}",
            f"dst={policy.home_path(policy.bootstrap_copy_home_relative)}",
            'if [ ! -s "$src" ]; then printf "MISSING:%s\\n" "$src"; exit 0; fi',
            'test ! -L "$dst"',
            'grp="$(id -g)"',
            f'sudo -n install -d -o {uid} -g "$grp" -m {policy.copy_dir_mode} -- "$(dirname "$dst")"',
            f'if [ ! -e "$dst" ]; then sudo -n install -o {uid} -g "$grp" -m {policy.copy_mode} /dev/null "$dst"; fi',
            f'sudo -n sh -c \'grep -- "^$1" "$2" > "$3" || true\' sh {shlex.quote(policy.bootstrap_identity_prefix)} "$src" "$dst"',
            f'sudo -n chown {uid}:"$grp" -- "$dst"',
            f'sudo -n chmod {policy.copy_mode} -- "$dst"',
            'printf "COPIED:%s\\n" "$dst"',
        ]
    )
