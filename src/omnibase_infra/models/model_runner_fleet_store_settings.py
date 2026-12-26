# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The settings the main runner fleet file starts from, and how a host's store key for each is built (OMN-24239)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ModelRunnerFleetStoreSettings(BaseModel):
    """OMN-24239: the names the main fleet file and its overrides interpolate, read from the settings store."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: Each name with the store key it is read from, without the host's prefix. The probe's four identity names are
    #: the ``ENV_`` keys: the keys without it belong to another identity.
    setting_keys: tuple[tuple[str, str], ...] = (
        ("DEPLOY_RUNNER_OMNI_HOME", "DEPLOY_RUNNER_OMNI_HOME"),
        ("DEPLOY_RUNNER_OPERATOR_ENV_FILE", "DEPLOY_RUNNER_OPERATOR_ENV_FILE"),
        ("OMNI_PYPI_CACHE_INDEX", "OMNI_PYPI_CACHE_INDEX"),
        ("INFISICAL_ADDR", "ENV_INFISICAL_ADDR"),
        ("INFISICAL_PROJECT_ID", "ENV_INFISICAL_PROJECT_ID"),
        ("INFISICAL_CLIENT_ID", "ENV_INFISICAL_CLIENT_ID"),
        ("INFISICAL_CLIENT_SECRET", "ENV_INFISICAL_CLIENT_SECRET"),
    )
    compose_file: str = "docker-compose.runners.yml"
    #: The second host's verify pool: its file interpolates only the four identity names, which its hand-placed
    #: ``docker/.env`` supplied until the store holds that host's keys.
    identity_compose_file: str = "docker-compose.runners-omnipc2-verify-runner.yml"
    #: A name only that file interpolates, which is how a Compose text is told to be that pool's.
    identity_pool_marker: str = "OMNIPC2_VERIFY_RUNNER_TOKEN"
    identity_prefix: str = "INFISICAL_"
    #: The name under which a host declares its own short name (environment or bootstrap file); upper-cased it is
    #: the prefix of the host's store keys. No prefix is written here.
    host_name_setting: str = "ONEX_LEDGER_HOST_NAME"
    #: The fleet config the installer syncs to every runner host, and the host row field naming a host's prefix.
    fleet_config_home_relative: str = ".omnibase/runners/config/runner_fleet.yaml"
    fleet_config_name_field: str = "short_name"

    def identity_names(self) -> tuple[str, ...]:
        """The names of ``setting_keys`` that make up the probe's store identity."""
        return tuple(
            name
            for name, _ in self.setting_keys
            if name.startswith(self.identity_prefix)
        )

    def applies_to(self, compose_text: str) -> bool:
        """Whether ``compose_text`` is the Compose file of a pool whose names are read here."""
        return any(
            f"${{{marker}" in compose_text
            for marker in (self.setting_keys[0][0], self.identity_pool_marker)
        )

    def host_prefix_script(self, bootstrap: str) -> str:
        """The remote shell fragment that sets ``p`` to the host's store key prefix, from the host's declaration.

        ``bootstrap`` is the shell word naming the host's bootstrap file. The environment wins over that file, and both
        win over the deployed fleet config: the config is synced to every runner host, so a row's name is taken only
        where the row is this machine's own, being the ``runner_host`` row where ``hostname`` matches it, or else the row
        declared by one of this machine's own addresses (``hostname -I``). A host with no name from any of these gets a
        prefix that says so, which the store holds no key under, so a read that needs one refuses.
        """
        name = self.host_name_setting
        config = f'"$HOME"/{self.fleet_config_home_relative}'
        row = f"/^  - host: $onex_p\\$/,/^  - host:/s/^    {self.fleet_config_name_field}: *//p"
        return (
            f'h="${{{name}:-}}"; [ -n "$h" ] || h="$(sed -n "s/^export //; s/^{name}=//p" {bootstrap} | tr -d \\")" || h=; '
            f'if [ -z "$h" ] && [ -f {config} ]; then onex_p="$(sed -n "s/^runner_host: *//p" {config})"; '
            f'if [ "${{onex_p%%.*}}" != "$(hostname | cut -d. -f1)" ]; then onex_p=; for onex_a in $(hostname -I); do '
            f'if grep -qxF "  - host: $onex_a" {config}; then onex_p="$onex_a"; fi; done; fi; '
            f'if [ -n "$onex_p" ]; then h="$(sed -n "{row}" {config})"; fi; fi; '
            f'p="$(printf %s "$h" | tr a-z A-Z | tr -c A-Z0-9 _)"; p="${{p:-NO_{name}_DECLARED}}"; '
        )

    def requests(self, names: tuple[str, ...]) -> str:
        """The reader's words for ``names``: a fleet name reads its prefixed key, any other name its own."""
        keys = dict(self.setting_keys)
        return " ".join(
            f'"{name}=${{p}}_{keys[name]}"' if name in keys else name for name in names
        )

    def read_fragment(
        self,
        *,
        reader: str,
        bootstrap: str,
        folder: str,
        timeout_seconds: int,
        env_file: str,
    ) -> str:
        """The remote shell fragment that makes a Compose command of a declared file start from the store.

        It defines ``docker`` so that only a command naming ``compose_file`` or ``identity_compose_file`` reads, all or
        nothing, that file's names the environment does not set. A read that fails refuses the command, and the reader's
        stderr names each missing name. The probe's identity names default to empty in Compose, so without this a verify
        runner would be recreated with no store identity and no error. For ``identity_compose_file`` alone, a failed
        read lets the command run while ``env_file`` still assigns every identity name, because that host's store keys
        are not all seeded yet; Compose then reads the file as before, and no value is printed. ``reader``,
        ``bootstrap`` and ``env_file`` are shell words naming the store reader, the host's bootstrap file and the
        Compose directory's ``.env``. The text holds no single quote: ``deploy-runners.sh`` assigns it inside one.
        """
        identity = self.identity_names()

        def read(names: tuple[str, ...]) -> str:
            return (
                f'fleet="$(python3 {reader} --folder {folder} '
                f'--timeout-seconds {timeout_seconds} --only-unset {bootstrap} {self.requests(names)})"'
            )

        every = tuple(dict(self.setting_keys))
        prefix = self.host_prefix_script(bootstrap)
        return (
            f'docker() {{ case " $* " in *{self.compose_file}\\ *) {prefix}'
            f'{read(every)} || return 1; eval "$fleet";; '
            f"*{self.identity_compose_file}\\ *) {prefix}"
            f'if {read(identity)}; then eval "$fleet"; else for onex_n in {" ".join(identity)}; do '
            f'grep -Eq "^(export )?$onex_n=.*[[:alnum:]]" {env_file} || return 1; done; fi;; '
            f'esac; command docker "$@"; }}; '
        )
