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
    #: The name under which a host declares its own short name (environment or bootstrap file); upper-cased it is
    #: the prefix of the host's store keys. No prefix is written here.
    host_name_setting: str = "ONEX_LEDGER_HOST_NAME"

    def host_prefix_script(self, bootstrap: str) -> str:
        """The remote shell fragment that sets ``p`` to the host's store key prefix, from the host's own declaration.

        ``bootstrap`` is the shell word naming the host's bootstrap file. The environment wins over that file. A host
        that declares nothing gets a prefix that says so, which the store holds no key under, so a read that needs one
        refuses naming it.
        """
        name = self.host_name_setting
        return (
            f'h="${{{name}:-}}"; [ -n "$h" ] || h="$(sed -n "s/^export //; s/^{name}=//p" {bootstrap} | tr -d \\")" || h=; '
            f'p="$(printf %s "$h" | tr a-z A-Z | tr -c A-Z0-9 _)"; p="${{p:-NO_{name}_DECLARED}}"; '
        )

    def requests(self, names: tuple[str, ...]) -> str:
        """The reader's words for ``names``: a fleet name reads its prefixed key, any other name its own."""
        keys = dict(self.setting_keys)
        return " ".join(
            f'"{name}=${{p}}_{keys[name]}"' if name in keys else name for name in names
        )

    def read_fragment(
        self, *, reader: str, bootstrap: str, folder: str, timeout_seconds: int
    ) -> str:
        """The remote shell fragment that makes a Compose command of the main fleet file start from the store.

        It defines ``docker`` so that only a command naming ``compose_file`` reads, all or nothing, every
        ``setting_keys`` name the environment does not set. A read that fails refuses that command, and the reader's
        stderr names each missing name. The probe's identity names default to empty in Compose, so without this a
        verify runner would be recreated with no store identity and no error. ``reader`` and ``bootstrap`` are shell
        words naming the store reader and the host's bootstrap file.
        """
        requests = self.requests(tuple(dict(self.setting_keys)))
        return (
            f'docker() {{ case " $* " in *{self.compose_file}\\ *) {self.host_prefix_script(bootstrap)}'
            f'fleet="$(python3 {reader} --folder {folder} '
            f'--timeout-seconds {timeout_seconds} --only-unset {bootstrap} {requests})" '
            f'|| return 1; eval "$fleet";; esac; command docker "$@"; }}; '
        )
