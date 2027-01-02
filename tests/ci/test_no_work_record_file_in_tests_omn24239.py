# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""No test file uses the retired work record file, its path or its variable (OMN-28617).

The work ledger is a store behind the bus. A test that needs a bus uses the in-memory
``event_bus`` fixture. This test refuses a new use in any test tree of the repository.

A use is a mention on a line of code. A comment, a docstring, a document and a citation of a
past row (the name followed by ``:<line>``) are none. The names are imported from
``tests/helpers/retired_work_record.py``, the one place in the tree that spells them.

The census ratchet's per-file table is held to the same: no test file may be booked in it.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
from pathlib import Path

import pytest
import yaml

from tests.helpers.retired_work_record import PATH_VARIABLE, RECORD_NAME

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
RATCHET_FILE = REPO_ROOT / "config" / "ledger_file_census_ratchet.yaml"
CODE_SUFFIXES = frozenset(
    [
        ".py",
        ".sh",
        ".bash",
        ".zsh",
        ".yaml",
        ".yml",
        ".json",
        ".toml",
        ".plist",
        ".service",
        ".timer",
        ".cfg",
        ".ini",
        ".js",
        ".ts",
        ".mjs",
        ".cjs",
        ".tmpl",
        ".j2",
        ".env",
    ]
)
HASH_COMMENT_SUFFIXES = frozenset(
    [
        ".sh",
        ".bash",
        ".zsh",
        ".yaml",
        ".yml",
        ".toml",
        ".cfg",
        ".ini",
        ".env",
        ".tmpl",
        ".j2",
    ]
)
_USE = re.compile(
    rf"(?<![A-Za-z0-9_])(?:{RECORD_NAME}|{PATH_VARIABLE})(?![A-Za-z0-9_])"
)
_CITATION = re.compile(rf"(?<![A-Za-z0-9_]){RECORD_NAME}(?:\.md)?:\d+")


def _test_files() -> list[Path]:
    roots = [REPO_ROOT / "tests", *REPO_ROOT.glob("scripts/**/tests")]
    return sorted(
        path
        for root in roots
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix in CODE_SUFFIXES
        and "__pycache__" not in path.parts
    )


def _python_code_lines(text: str) -> list[str]:
    """The lines of a Python source with comments and docstrings blanked."""
    lines = text.splitlines()
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.COMMENT:
            row, col = token.start
            lines[row - 1] = lines[row - 1][:col]
    for node in ast.walk(ast.parse(text)):
        if not isinstance(
            node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef
        ):
            continue
        first = node.body[0] if node.body else None
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            for row in range(first.lineno, (first.end_lineno or first.lineno) + 1):
                lines[row - 1] = ""
    return lines


def uses(suffix: str, text: str) -> list[int]:
    """The line numbers of ``text`` that use the retired file."""
    if suffix == ".py":
        lines = _python_code_lines(text)
    elif suffix in HASH_COMMENT_SUFFIXES:
        lines = [re.sub(r"(^|\s)#.*$", "", line) for line in text.splitlines()]
    else:
        lines = text.splitlines()
    return [
        number
        for number, line in enumerate(lines, 1)
        if _USE.search(_CITATION.sub(" ", line))
    ]


def test_no_test_file_uses_the_work_record_file() -> None:
    files = _test_files()
    assert Path(__file__).resolve() in files, "the scan must reach the test tree"
    offenders = [
        f"{path.relative_to(REPO_ROOT)}:{number}"
        for path in files
        for number in uses(
            path.suffix, path.read_text(encoding="utf-8", errors="replace")
        )
    ]
    assert not offenders, (
        "these test lines use the retired work record file; use the in-memory "
        "event_bus fixture, or import the names from "
        "tests/helpers/retired_work_record.py to assert its absence:\n"
        + "\n".join(offenders)
    )


def test_the_census_ratchet_books_no_test_file() -> None:
    ratchet = yaml.safe_load(RATCHET_FILE.read_text(encoding="utf-8"))
    booked = [
        path
        for path in ratchet["files"]["omnibase_infra"]
        if "tests" in Path(path).parts
    ]
    assert not booked, f"test files booked as users of the record file: {booked}"


@pytest.mark.parametrize(
    ("suffix", "text"),
    [
        (".py", f'path = tmp_path / "{RECORD_NAME}.md"\n'),
        (".py", f'env.pop("{PATH_VARIABLE}", None)\n'),
        (".sh", f'cat "${PATH_VARIABLE}"\n'),
        (".yaml", f"why: the row in {RECORD_NAME}.md says so\n"),
    ],
)
def test_a_new_use_is_refused(suffix: str, text: str) -> None:
    assert uses(suffix, text) == [1]


@pytest.mark.parametrize(
    ("suffix", "text"),
    [
        (".py", f'"""The {PATH_VARIABLE} is gone."""\n'),
        (".py", f"x = 1  # {RECORD_NAME}.md\n"),
        (".py", f'ROW = "{RECORD_NAME}.md:5272"\n'),
        (".sh", f"# export {PATH_VARIABLE}\n"),
        (".py", 'name = "ONEX_LEDGER_BUS_APPEND_COMMAND"\n'),
    ],
)
def test_a_mention_that_is_no_use_passes(suffix: str, text: str) -> None:
    assert uses(suffix, text) == []
