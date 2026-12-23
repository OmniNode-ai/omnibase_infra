# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""No test may run a mutating ``docker compose`` verb on a declared lane (OMN-17427).

On 2026-09-29T23:57:58Z ``tests/integration/test_catalog_roundtrip.py`` ran
``docker compose -f docker/docker-compose.generated.yml up -d`` and then
``down`` on the .201 lab host. The generated file's top-level ``name:`` was
``omnibase-infra`` and its container names were the dev lane's, so the test
recreated and then removed the dev lane's postgres, redpanda, valkey, keycloak
and infisical containers.

Two ratchets, both static (no docker daemon, so they run in unit CI):

1. Every ``subprocess``, ``os.system``/``os.popen`` or ``asyncio`` subprocess
   call in ``tests/``, argv list or shell string, whose command resolves to
   ``docker compose ... <up|down|start|stop|restart|rm|kill|create|run|pause>``
   must name its project with ``-p``/``--project-name``, and a literal project
   must be a test project (the ``onex-test-`` prefix). OMN-20934 turned that
   from a denylist read out of the lane manifest, which is private deployment
   config, into an allowlist that needs no list of lanes. Without ``-p`` the
   compose file's own ``name:`` decides, which is how the incident happened.
2. The document the catalog round-trip test starts is isolated: its project,
   container names, volumes and networks are the test's own.

Each ratchet carries a red control that reconstructs the incident's shape and
shows the check rejects it.
"""

from __future__ import annotations

import ast
import os
import re
import shlex
from pathlib import Path

import pytest

from omnibase_infra.docker.catalog.generator import generate_compose
from omnibase_infra.docker.catalog.resolver import CatalogResolver
from tests.helpers.compose_isolation import (
    ISOLATED_PREFIX,
    compose_isolation_violations,
    is_isolated,
    isolated_project_name,
    without_host_ports,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
TESTS_DIR = REPO_ROOT / "tests"
CATALOG_DIR = REPO_ROOT / "docker" / "catalog"

MUTATING_VERBS = frozenset(
    {"up", "down", "start", "stop", "restart", "rm", "kill", "create", "run", "pause"}
)
# How each process-starting callable takes its command: an argv (or shell string)
# as first argument, a shell string, or the argv spread over its arguments.
_RUNNERS = {
    **{
        ("subprocess", func): "first"
        for func in ("run", "call", "check_call", "check_output", "Popen")
    },
    ("subprocess", "getoutput"): "first",
    ("subprocess", "getstatusoutput"): "first",
    ("os", "system"): "first",
    ("os", "popen"): "first",
    ("asyncio", "create_subprocess_shell"): "first",
    ("asyncio", "create_subprocess_exec"): "spread",
}
_DYNAMIC = "__dynamic__"
_SHELL_SEPARATORS = re.compile(r"&&|\|\||;|\||\n")
_GLOBAL_OPTS_WITH_VALUE = frozenset(
    {
        "-p",
        "--project-name",
        "-f",
        "--file",
        "--env-file",
        "--project-directory",
        "--profile",
        "--ansi",
        "--progress",
        "--parallel",
    }
)
_UNRESOLVED = object()


def _assignments(scope: ast.AST) -> dict[str, ast.expr]:
    found: dict[str, ast.expr] = {}
    for node in ast.walk(scope):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                found[target.id] = node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            if isinstance(node.target, ast.Name):
                found[node.target.id] = node.value
    return found


def _flatten(
    expr: ast.expr, names: dict[str, ast.expr], depth: int = 0
) -> list[object]:
    """An argv expression as constants, ``ast`` nodes for dynamic parts, or _UNRESOLVED."""
    if depth > 4:
        return [_UNRESOLVED]
    if isinstance(expr, ast.Name) and expr.id in names:
        return _flatten(names[expr.id], names, depth + 1)
    if isinstance(expr, ast.List | ast.Tuple):
        out: list[object] = []
        for elt in expr.elts:
            if isinstance(elt, ast.Starred):
                out.extend(_flatten(elt.value, names, depth + 1))
            elif isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                out.append(elt.value)
            else:
                out.append(elt)
        return out
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        return _flatten(expr.left, names, depth + 1) + _flatten(
            expr.right, names, depth + 1
        )
    return [_UNRESOLVED]


def _project_is_foreign(value: object, names: dict[str, ast.expr]) -> bool | None:
    """True when a resolvable project is not a test project; None when dynamic."""
    if isinstance(value, str):
        literal, placeholder, _ = value.partition(_DYNAMIC)
        if placeholder and not literal:
            return None
        return not is_isolated(literal)
    if isinstance(value, ast.JoinedStr):
        return _project_is_foreign(_render(value), names)
    if isinstance(value, ast.Name) and value.id in names:
        return _project_is_foreign(names[value.id], names)
    if isinstance(value, ast.Constant) and isinstance(value.value, str):
        return not is_isolated(value.value)
    return None  # an f-string, a call or an attribute: computed per run


def _render(expr: ast.JoinedStr) -> str:
    """An f-string with each computed part replaced by a placeholder."""
    return "".join(
        part.value
        if isinstance(part, ast.Constant) and isinstance(part.value, str)
        else _DYNAMIC
        for part in expr.values
    )


def _imported_names(tree: ast.AST) -> tuple[dict[str, str], dict[str, tuple[str, str]]]:
    """Local aliases of the process modules, and of functions imported from them."""
    modules = {module: module for module, _ in _RUNNERS}
    functions: dict[str, tuple[str, str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname and alias.name in modules:
                    modules[alias.asname] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                if (node.module, alias.name) in _RUNNERS:
                    functions[alias.asname or alias.name] = (node.module, alias.name)
    return modules, functions


def _commands(
    node: ast.Call, style: str, names: dict[str, ast.expr]
) -> list[list[object]]:
    """The argv of each command the call starts; a shell string can start several."""
    if style == "spread":
        return [_flatten(ast.Tuple(elts=node.args), names)]
    expr = node.args[0] if node.args else None
    for keyword in node.keywords:
        if keyword.arg == "args":
            expr = keyword.value
    if expr is None:
        return []
    if isinstance(expr, ast.Name) and expr.id in names:
        expr = names[expr.id]
    if isinstance(expr, ast.JoinedStr):
        text = _render(expr)
    elif isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        text = expr.value
    else:
        return [_flatten(expr, names)]
    commands: list[list[object]] = []
    for segment in _SHELL_SEPARATORS.split(text):
        try:
            tokens: list[object] = list(shlex.split(segment))
        except ValueError:
            tokens = list(segment.split())
        for index, token in enumerate(tokens):
            if token == "docker-compose" or tokens[index : index + 2] == [
                "docker",
                "compose",
            ]:
                commands.append(tokens[index:])
                break
    return commands


def _argv_violation(argv: list[object], names: dict[str, ast.expr]) -> str | None:
    """Why one argv is an unsafe mutating compose command, or None."""
    if argv[:2] == ["docker", "compose"]:
        rest = argv[2:]
    elif argv[:1] == ["docker-compose"]:
        rest = argv[1:]
    else:
        return None
    project: object = None
    verb: object = None
    i = 0
    while i < len(rest):
        item = rest[i]
        if isinstance(item, str) and item.startswith("-"):
            if item in ("-p", "--project-name") and i + 1 < len(rest):
                project = rest[i + 1]
            if item.startswith("--project-name="):
                project = item.split("=", 1)[1]
            i += 2 if item in _GLOBAL_OPTS_WITH_VALUE else 1
            continue
        verb = item
        break
    if not (isinstance(verb, str) and verb in MUTATING_VERBS):
        return None
    if project is None:
        return (
            f"docker compose {verb} with no -p, so the compose "
            "file's own name: picks the project"
        )
    if _project_is_foreign(project, names):
        shown = _render(project) if isinstance(project, ast.JoinedStr) else project
        return (
            f"docker compose {verb} on project {shown!r}, "
            f"which is not a test project ({ISOLATED_PREFIX!r} prefix)"
        )
    return None


def compose_violations(source: str, label: str) -> list[str]:
    """Every process call in ``source`` that runs a mutating compose verb unsafely."""
    tree = ast.parse(source)
    module_names = _assignments(tree)
    modules, functions = _imported_names(tree)
    problems: list[str] = []
    scopes: list[ast.AST] = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
    ]
    seen: set[int] = set()
    for scope in [*scopes, tree]:
        names = {**module_names, **(_assignments(scope) if scope is not tree else {})}
        for node in ast.walk(scope):
            if id(node) in seen or not isinstance(node, ast.Call):
                continue
            func = node.func
            runner: tuple[str, str] | None = None
            if isinstance(func, ast.Name):
                runner = functions.get(func.id)
            elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                runner = (modules.get(func.value.id, ""), func.attr)
            if runner is None or runner not in _RUNNERS:
                continue
            seen.add(id(node))
            for argv in _commands(node, _RUNNERS[runner], names):
                problem = _argv_violation(argv, names)
                if problem:
                    problems.append(f"{label}:{node.lineno}: {problem}")
    return problems


# ----------------------------------------------------------------------------- ratchet 1


def test_only_a_minted_test_name_is_isolated() -> None:
    """The allowlist needs no lane list: a name a test did not mint is refused.

    The incident's own project and an arbitrary lane-shaped one are both refused
    without either being declared anywhere; a minted name is accepted.
    """
    assert not is_isolated("omnibase-infra")
    assert not is_isolated("example-lane")
    assert is_isolated(isolated_project_name("anything"))


def test_no_test_runs_a_mutating_compose_verb_on_a_lane_project() -> None:
    problems: list[str] = []
    scanned = 0
    for path in sorted(TESTS_DIR.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        if "compose" not in source:
            continue
        scanned += 1
        problems.extend(compose_violations(source, str(path.relative_to(REPO_ROOT))))
    assert scanned > 0, "positive control: the scan found no file mentioning compose"
    assert not problems, "\n".join(problems)


PRE_FIX_ROUNDTRIP = """
import subprocess
def test_x():
    subprocess.run(["docker", "compose", "-f", "docker/docker-compose.generated.yml", "up", "-d"])
    subprocess.run(["docker", "compose", "-f", "docker/docker-compose.generated.yml", "down"])
"""


def test_red_control_the_incident_shape_is_rejected() -> None:
    """The exact pre-fix argv (no -p, generated file named omnibase-infra) fails."""
    problems = compose_violations(PRE_FIX_ROUNDTRIP, "pre-fix")
    assert len(problems) == 2, problems


@pytest.mark.parametrize(
    ("source", "bad"),
    [
        (
            'import subprocess\nsubprocess.run(["docker", "compose", "-p", '
            '"omnibase-infra-judge", "down"])\n',
            True,
        ),
        (
            'import subprocess\nP = "omninode-ci-bus"\nC = ["docker", "compose", "-p", P]\n'
            'subprocess.run([*C, "stop"])\n',
            True,
        ),
        (
            'import os, subprocess\ndef t():\n    p = f"onex-test-proof-{os.getpid()}"\n'
            '    c = ["docker", "compose", "-p", p, "-f", "f.yml"]\n'
            '    subprocess.run([*c, "up", "-d"])\n    subprocess.run([*c, "down", "-v"])\n',
            False,
        ),
        (
            'import subprocess\nsubprocess.run(["docker", "compose", "-p", '
            '"omnibase-infra-lakshman", "config"])\n',
            False,
        ),
    ],
)
def test_checker_controls(source: str, bad: bool) -> None:
    assert bool(compose_violations(source, "control")) is bad


# Each of these runs the incident verb on a project no test minted, in a spelling
# other than ``subprocess.run([...])``.
OTHER_SPELLINGS = {
    "from-import": 'from subprocess import run\nrun(["docker", "compose", "up", "-d"])\n',
    "from-import-alias": (
        'from subprocess import check_call as sh\nsh(["docker", "compose", "down"])\n'
    ),
    "module-alias": (
        'import subprocess as sp\nsp.run(["docker", "compose", "up", "-d"])\n'
    ),
    "args-keyword": (
        'import subprocess\nsubprocess.run(args=["docker", "compose", "down"])\n'
    ),
    "shell-string": (
        "import subprocess\n"
        'subprocess.run("cd x && docker compose -f f.yml down", shell=True)\n'
    ),
    "os-system": 'import os\nos.system("docker compose up -d")\n',
    "os-system-fstring": (
        'import os\nf = "f.yml"\nos.system(f"docker compose -f {f} down")\n'
    ),
    "asyncio-exec": (
        'import asyncio\nasyncio.create_subprocess_exec("docker", "compose", "up")\n'
    ),
    "asyncio-shell": (
        "import asyncio\n"
        'asyncio.create_subprocess_shell("docker compose -p example-lane stop")\n'
    ),
    "fstring-project": (
        'import subprocess\nx = "j"\nsubprocess.run(["docker", "compose", "-p", '
        'f"omnibase-infra-{x}", "down"])\n'
    ),
}


@pytest.mark.parametrize("spelling", sorted(OTHER_SPELLINGS))
def test_red_control_other_spellings_are_rejected(spelling: str) -> None:
    problems = compose_violations(OTHER_SPELLINGS[spelling], spelling)
    assert len(problems) == 1, problems


@pytest.mark.parametrize(
    "source",
    [
        'import os\nos.system("docker compose -p onex-test-a up -d")\n',
        'import os\nos.system("docker compose -f f.yml config")\n',
        "import os\nos.system(\"echo 'docker compose up'\")\n",
        'from mylib import run\nrun(["docker", "compose", "up"])\n',
    ],
)
def test_other_spellings_allowed_controls(source: str) -> None:
    assert compose_violations(source, "control") == []


# ----------------------------------------------------------------------------- ratchet 2


def _roundtrip_compose(project: str | None) -> dict[str, object]:
    resolved = CatalogResolver(catalog_dir=str(CATALOG_DIR)).resolve(["core"])
    if project is not None:
        resolved.project = project
    return without_host_ports(generate_compose(resolved, environment=os.environ))


def test_catalog_roundtrip_document_is_isolated() -> None:
    """The document the integration test starts touches nothing a lane owns."""
    compose = _roundtrip_compose(isolated_project_name("catalog-roundtrip"))
    assert compose_isolation_violations(compose) == []
    services = compose["services"]
    assert isinstance(services, dict)
    for svc in services.values():
        assert "ports" not in svc


def test_red_control_default_project_document_is_rejected() -> None:
    """The pre-fix document (default project, lane container names) is refused."""
    problems = compose_isolation_violations(_roundtrip_compose(None))
    assert any("project 'omnibase-infra' is not" in p for p in problems), problems
    assert any("omnibase-infra-postgres" in p for p in problems), problems
