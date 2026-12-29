# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Writes the files of node_unwrap_loss_compute from kept inputs (OMN-28674).

The frame program (omnimarket node_node_frame_compute) turns
``frame_request.json`` into a frame output. This script lays that output out the
way this repository wants it: one model or enum per file, the handler under
``handlers/`` and the node package with its contract and declarative node. The
frame program writes neither a contract nor a node class, so those two come from
the templates below and ``layout.json``. It decides nothing.

Usage: unwrap_loss_frame.py frame_output.json layout.json output_root
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

_HEADER = (
    "# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.\n# SPDX-License-Identifier: MIT\n"
)


def _snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def _segment(source: str, node: ast.stmt) -> str:
    lines = source.splitlines(keepends=True)
    return "".join(lines[node.lineno - 1 : node.end_lineno])


def _names(code: str) -> set[str]:
    return {n.id for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Name)}


def _contract(layout: dict[str, Any], request: str, result: str, handler: str) -> str:
    package = layout["model_package"]
    wrapper = "".join(f"    - {json.dumps(key)}\n" for key in layout["wrapper_keys"])
    name = layout["node_package"].rsplit(".", 1)[1]
    operation = layout["operation"]
    return f"""# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
name: {name}
contract_name: {name}
node_name: {name}
contract_version: {{major: 1, minor: 0, patch: 0}}
node_version: {{major: 1, minor: 0, patch: 0}}
node_type: COMPUTE_GENERIC
descriptor:
  node_archetype: compute
  purity: pure
  idempotent: true
description: {layout["description"]}
input_model:
  name: {request}
  module: {package}.{_snake(request)}
  description: The key names of one peeled level.
output_model:
  name: {result}
  module: {package}.{_snake(result)}
  description: Transport keys, domain keys lost, unknown keys and the verdict.
capabilities:
  - name: {operation}
    description: Judge one peeled level by its key names.
handler_routing:
  routing_strategy: operation_match
  handlers:
    - operation: {operation}
      handler:
        name: {handler}
        module: {layout["handler_module"]}
      description: Pure judgement of one level.
      supported_operations: [{operation}]
      input_model:
        name: {request}
        module: {package}.{_snake(request)}
        description: The key names of one peeled level.
error_handling:
  retry_policy:
    max_retries: 0
    initial_delay_ms: 0
    max_delay_ms: 0
    exponential_base: 1
    retry_on: []
metadata:
  description: {layout["description"]}
  author: OmniNode Team
  license: MIT
  tags: [compute, dispatch, envelope]
  related_tickets: [{layout["ticket"]}]
  declared_wrapper_keys:
    source_model: {layout["wrapper_source_model"]}
    keys:
{wrapper.replace("    - ", "      - ")}"""


def assemble(frame_path: Path, layout_path: Path, root: Path) -> list[Path]:
    """Write every file and return the paths, formatted by the pinned tools."""
    frame = json.loads(frame_path.read_text(encoding="utf-8"))
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    files = {f["relative_path"]: f["content"] for f in frame["files"]}
    models_source = files[frame["models_path"]]
    handler_source = files[frame["handler_path"]]
    written: list[Path] = []

    def write(relative: str, text: str) -> None:
        path = root / layout["source_root"] / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        written.append(path)

    def module_path(module: str) -> str:
        return f"{module.replace('.', '/')}.py"

    classes = {
        node.name: node
        for node in ast.parse(models_source).body
        if isinstance(node, ast.ClassDef)
    }
    modules: dict[str, str] = {}
    for name, node in classes.items():
        is_enum = any(ast.unparse(base) == "StrEnum" for base in node.bases)
        package = layout["enum_package" if is_enum else "model_package"]
        modules[name] = f"{package}.{_snake(name)}"

    def imports(code: str, own: str) -> str:
        return "".join(
            f"from {modules[n]} import {n}\n"
            for n in sorted(_names(code) & set(modules))
            if n != own
        )

    for name, node in classes.items():
        is_enum = any(ast.unparse(base) == "StrEnum" for base in node.bases)
        text = _segment(models_source, node)
        library = (
            "from enum import StrEnum\n"
            if is_enum
            else "from pydantic import BaseModel, ConfigDict\n"
        )
        write(
            module_path(modules[name]),
            f'{_HEADER}"""{name} ({layout["ticket"]})."""\n\n'
            f"from __future__ import annotations\n\n{library}{imports(text, name)}\n\n"
            f'{text}\n\n__all__ = ["{name}"]\n',
        )

    body = [
        _segment(handler_source, node)
        for node in ast.parse(handler_source).body
        if isinstance(node, ast.FunctionDef | ast.ClassDef)
    ]
    code = "\n\n".join(body)
    handler_class = next(
        node.name
        for node in ast.parse(handler_source).body
        if isinstance(node, ast.ClassDef)
    )
    write(
        module_path(layout["handler_module"]),
        f'{_HEADER}"""Handler of node_unwrap_loss_compute ({layout["ticket"]})."""\n\n'
        f"from __future__ import annotations\n\n{imports(code, '')}\n\n{code}\n\n"
        f'__all__ = ["{handler_class}"]\n',
    )

    node_dir = layout["node_package"].replace(".", "/")
    node_class = "Node" + handler_class.removeprefix("Handler")
    write(
        f"{node_dir}/__init__.py",
        files[f"{layout['node_package'].rsplit('.', 1)[1]}/__init__.py"],
    )
    write(
        f"{node_dir}/node.py",
        f'{_HEADER}"""Declarative compute node for the unwrap loss judgement ({layout["ticket"]})."""\n\n'
        "from omnibase_core.nodes.node_compute import NodeCompute\n\n\n"
        f"class {node_class}(NodeCompute):\n"
        '    """Judge one peeled level through the contract\'s pure handler."""\n',
    )
    write(
        f"{node_dir}/contract.yaml",
        _contract(layout, frame["request_model"], frame["result_model"], handler_class),
    )
    python = [str(path) for path in written if path.suffix == ".py"]
    for command in (["check", "--select", "I", "--fix"], ["format"]):
        subprocess.run(["ruff", *command, "--quiet", *python], check=True)
    return written


if __name__ == "__main__":
    for written_path in assemble(*[Path(value) for value in sys.argv[1:4]]):
        sys.stdout.write(f"{written_path}\n")
