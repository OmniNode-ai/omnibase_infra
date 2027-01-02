# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Check the runtime image's PyNaCl install and build-time import."""

from __future__ import annotations

import re
import shlex

import pytest

from tests.unit.docker.test_runtime_build_arg_cache_order_omn26316 import _instructions

pytestmark = pytest.mark.unit


def test_builder_installs_pynacl_with_plugin_dependencies(
    dockerfile_content: str,
) -> None:
    install = re.compile(r"^RUN (?:--mount=\S+ )*uv-with-retry pip install ")
    pins: list[str] = []
    for step in _instructions(dockerfile_content):
        if step.stage != "builder" or not install.match(step.text):
            continue
        # Unquoted < and > are shell redirections, not version constraints.
        lexer = shlex.shlex(step.text, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        args = list(lexer)
        if {"--no-deps", "&&", "||", ";", "|"} & set(args):
            continue
        pins.extend(arg for arg in args if re.match(r"^pynacl\b", arg, re.IGNORECASE))

    assert pins == ["pynacl>=1.5.0,<2.0.0"]


def test_runtime_imports_pynacl_from_the_copied_venv(dockerfile_content: str) -> None:
    runtime = [
        step for step in _instructions(dockerfile_content) if step.stage == "runtime"
    ]
    copies = [
        step.index
        for step in runtime
        if step.text.startswith("COPY --from=builder ")
        and step.text.endswith(" /app/.venv /app/.venv")
    ]
    assert copies, "The runtime must copy the builder's virtual environment"
    assert any(
        step.index > copies[-1]
        and step.text
        == 'RUN gosu omniinfra /app/.venv/bin/python -c "import nacl.signing"'
        for step in runtime
    ), "Check the native PyNaCl bindings with the runtime user's interpreter"
