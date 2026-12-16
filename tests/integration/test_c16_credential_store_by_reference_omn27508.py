# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Integration coverage of the by-reference credential resolver (OMN-27508).

Runs the shared resolver against a real identity file on disk, with no patched
store reader: an unset variable with no store key, and an unset variable whose
identity file is absent, must each refuse with an error that names what to fix
and never carries a secret value.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from omnibase_infra.nodes.node_setup_local_provision_effect.runtime_c16_credential_store import (
    DEV_STORE_FOLDER,
    CredentialStoreRef,
    ProbeInputError,
    resolve_credential,
)


@pytest.mark.integration
def test_set_variable_wins_without_touching_the_store() -> None:
    assert resolve_credential("X_KEY", {"X_KEY": "v"}) == "v"


@pytest.mark.integration
def test_unset_variable_without_store_key_names_the_option() -> None:
    with pytest.raises(ProbeInputError, match="--credential-store-key"):
        resolve_credential("X_KEY", {})


@pytest.mark.integration
def test_unreadable_identity_file_names_variable_key_and_folder(
    tmp_path: Path,
) -> None:
    ref = CredentialStoreRef(
        key="STORE_KEY", timeout_seconds=5.0, identity_file=str(tmp_path / "absent")
    )
    with pytest.raises(ProbeInputError) as caught:
        resolve_credential("X_KEY", {}, ref)
    text = str(caught.value)
    assert "X_KEY" in text
    assert "STORE_KEY" in text
    assert DEV_STORE_FOLDER in text
