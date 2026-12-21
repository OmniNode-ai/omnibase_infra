# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The one-line help ``onex --help`` prints for each omnibase_infra command (OMN-26615).

``[project.entry-points."onex.cli.help"]`` names each string below by ``module:ATTRIBUTE``,
so the help page imports this small module and not the command. Each string must equal what
the command prints for its own help; ``tests/unit/cli/test_onex_cli_help_table_omn26615.py``
enforces it. The entry value is a reference and not the text because ``importlib_metadata``
8.x parses every entry point value as ``module:attr`` and raises ValueError on help text
(OMN-24239).
"""

from __future__ import annotations

AUTH = "Manage the gateway credential and the tokens minted from it."
DELEGATE = "Send one task to your models and print the answer."
IDENTITY = "Runtime-identity stamp: what code ran, where, against what config."
KAFKA = "Kafka utilities — publish to command topics without SSH."
LEDGER = "Read the cloud hook ledger and the dev work ledger."
NODE = "Run a packaged onex node on the local runtime, resolved by NAME."
PROFILE = "Per-developer defaults in ~/.onex/config.yaml (OMN-19973)."
SKILL = "Dispatch a skill to its backing node and print one typed result."
