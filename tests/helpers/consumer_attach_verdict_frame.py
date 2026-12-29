# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Writes the files of node_consumer_attach_verdict_compute from kept inputs (OMN-28648).

The frame program (omnimarket node_node_frame_compute) turns
``frame_request.json`` into a frame output. This script lays that output out the
way this repository wants it, one model or enum per file, and carries the finished
decision bodies and the request validator over from the files of an earlier run,
which may be its own output. A decision named in ``open_decisions`` of
``layout.json`` gets no body: the frame's own docstring, which is its whole
requirement, and ``raise NotImplementedError``. The frame request's
``ModelHandlerProperties`` supplies the enum members for the handler properties.
Folders, imports, request defaults and renames come from ``layout.json``.

Usage: frame_output.json layout.json output_root handler.py models.py [models.py ...]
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
    first = min(
        [node.lineno] + [item.lineno for item in getattr(node, "decorator_list", [])]
    )
    return "".join(lines[first - 1 : node.end_lineno])


def _used_names(code: str) -> set[str]:
    return {n.id for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Name)}


def _renamed_body(
    source: str,
    function: ast.FunctionDef,
    facts: frozenset[str],
    attributes: dict[str, str],
) -> str:
    """The body lines of ``function``, with the two mechanical renames applied."""
    edits: list[tuple[int, int, int, str]] = []
    for node in ast.walk(function):
        line, end = getattr(node, "lineno", 0), getattr(node, "end_col_offset", 0)
        if node in (function.returns, *function.args.args):
            continue
        if isinstance(node, ast.Name) and node.id in facts:
            edits.append((line, node.col_offset, end, f"facts.{node.id}"))
        elif isinstance(node, ast.Attribute) and node.attr in attributes:
            edits.append((line, end - len(node.attr), end, attributes[node.attr]))
    lines = [line.encode() for line in source.splitlines(keepends=True)]
    for line, start, stop, text in sorted(edits, reverse=True):
        row = lines[line - 1]
        lines[line - 1] = row[:start] + text.encode() + row[stop:]
    assert function.end_lineno is not None
    body = lines[function.body[0].lineno - 1 : function.end_lineno]
    return b"".join(body).decode()


class _Writer:
    def __init__(self, layout: dict[str, Any], root: Path) -> None:
        self.layout = layout
        self.root = root
        self.modules: dict[str, str] = dict(layout["external_imports"])
        self.written: list[Path] = []

    def imports(self, code: str, own: str) -> str:
        names = sorted(_used_names(code) & set(self.modules))
        return "".join(
            f"from {self.modules[name]} import {name}\n"
            for name in names
            if name != own
        )

    def write(self, module: str, text: str) -> None:
        path = self.root / self.layout["source_root"] / f"{module.replace('.', '/')}.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        self.written.append(path)


def _class_text(node: ast.ClassDef, source: str, defaults: dict[str, str]) -> str:
    text = _segment(source, node)
    for name, value in defaults.items():
        text = re.sub(rf"(?m)^(    {name}: [^=\n]+)$", rf"\1 = {value}", text)
    return text


def _handler_properties(record: ast.ClassDef) -> str:
    """Render the frame's metadata as properties, without emitting a model file."""
    properties = []
    for field in record.body:
        if not isinstance(field, ast.AnnAssign):
            continue
        assert isinstance(field.target, ast.Name)
        assert isinstance(field.value, ast.Constant)
        enum, member = field.value.value.split(".")
        assert enum.isidentifier() and member.isidentifier()
        properties.append(
            "\n    @property\n"
            f"    def {field.target.id}(self) -> {enum}:\n"
            f"        return {enum}.{member}\n"
        )
    return "".join(properties)


def assemble(
    frame_path: Path,
    layout_path: Path,
    root: Path,
    handler_path: Path,
    model_paths: list[Path],
) -> list[Path]:
    """Write every file and return the paths, formatted by the pinned tools."""
    frame = json.loads(frame_path.read_text(encoding="utf-8"))
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    files = {f["relative_path"]: f["content"] for f in frame["files"]}
    models_source = files[frame["models_path"]]
    handler_source = files[frame["handler_path"]]
    old_handler = handler_path.read_text(encoding="utf-8")
    old_models = [path.read_text(encoding="utf-8") for path in model_paths]
    out = _Writer(layout, root)

    classes = {
        node.name: node
        for node in ast.parse(models_source).body
        if isinstance(node, ast.ClassDef) and node.name not in out.modules
    }
    properties = _handler_properties(classes.pop("ModelHandlerProperties"))
    for name, node in classes.items():
        is_enum = any(ast.unparse(base) == "StrEnum" for base in node.bases)
        package = layout["enum_package" if is_enum else "model_package"]
        out.modules[name] = f"{package}.{_snake(name)}"

    frame_handler = {
        node.name: node
        for node in ast.parse(handler_source).body
        if isinstance(node, ast.FunctionDef | ast.ClassDef)
    }
    facts_records: dict[str, str] = layout["facts_records"]
    for decision, record in facts_records.items():
        out.modules[record] = f"{layout['model_package']}.{_snake(record)}"

    validators = [
        _segment(source, item)
        for source in old_models
        for node in ast.parse(source).body
        if isinstance(node, ast.ClassDef) and node.name == frame["request_model"]
        for item in node.body
        if isinstance(item, ast.FunctionDef)
    ]

    for name, node in classes.items():
        is_enum = any(ast.unparse(base) == "StrEnum" for base in node.bases)
        defaults = layout["request_defaults"] if name == frame["request_model"] else {}
        text = _class_text(node, models_source, defaults)
        if name == frame["request_model"]:
            text = text + "\n" + "".join(validators)
        stdlib = "from enum import StrEnum\n" if is_enum else ""
        pydantic = ""
        if not is_enum:
            extra = ", model_validator" if "@model_validator" in text else ""
            pydantic = f"from pydantic import BaseModel, ConfigDict{extra}\n"
        out.write(
            out.modules[name],
            f'{_HEADER}"""{name} (OMN-28648)."""\n\n'
            "from __future__ import annotations\n\n"
            f"{stdlib}{pydantic}{out.imports(text, name)}\n\n{text}",
        )

    for decision, record in facts_records.items():
        function = frame_handler[decision]
        assert isinstance(function, ast.FunctionDef)
        fields = "".join(
            f"    {arg.arg}: {ast.unparse(arg.annotation)}\n"
            for arg in function.args.args
            if arg.annotation is not None
        )
        text = (
            f"class {record}(BaseModel):\n"
            f'    """The facts {decision} reads."""\n\n'
            '    model_config = ConfigDict(frozen=True, extra="forbid")\n\n'
            f"{fields}"
        )
        out.write(
            out.modules[record],
            f'{_HEADER}"""{record} (OMN-28648)."""\n\n'
            "from __future__ import annotations\n\n"
            "from pydantic import BaseModel, ConfigDict\n"
            f"{out.imports(text, record)}\n\n{text}",
        )

    handler_class = frame_handler[f"Handler{frame['request_model'][5:-7]}"]
    class_text = _segment(handler_source, handler_class)
    for call in ast.walk(handler_class):
        if (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id in facts_records
        ):
            record = facts_records[call.func.id]
            old = ast.get_source_segment(handler_source, call)
            assert old is not None
            keywords = ", ".join(
                f"{k.arg}={ast.unparse(k.value)}" for k in call.keywords
            )
            class_text = class_text.replace(
                old, f"{call.func.id}(facts={record}({keywords}))"
            )
    old_tree = ast.parse(old_handler)
    old_functions = {
        node.name: node for node in old_tree.body if isinstance(node, ast.FunctionDef)
    }
    decisions: list[str] = []
    for name, function in frame_handler.items():
        if not isinstance(function, ast.FunctionDef):
            continue
        arguments = function.args.args
        facts: frozenset[str] = frozenset()
        if name in facts_records:
            facts = frozenset(arg.arg for arg in arguments)
            signature = f"facts: {facts_records[name]}"
        else:
            signature = ", ".join(
                f"{arg.arg}: {ast.unparse(arg.annotation)}"
                for arg in arguments
                if arg.annotation is not None
            )
            signature += ","
        assert function.returns is not None
        if name in layout.get("open_decisions", []):
            lines = handler_source.splitlines(keepends=True)
            last = function.end_lineno
            body = "".join(lines[function.body[0].lineno - 1 : last])
        else:
            body = _renamed_body(
                old_handler,
                old_functions[name],
                facts,
                layout["attribute_renames"].get(name, {}),
            )
        decisions.append(
            f"def {name}({signature}) -> {ast.unparse(function.returns)}:\n{body}"
        )

    code = "\n\n".join((class_text + properties, *decisions))
    out.write(
        layout["handler_module"],
        f'{_HEADER}"""Handler of node_consumer_attach_verdict_compute."""\n\n'
        "from __future__ import annotations\n\n"
        f"{out.imports(code, '')}\n\n{code}\n\n"
        f'__all__ = ["{handler_class.name}"]\n',
    )
    for command in (["check", "--select", "I", "--fix"], ["format"]):
        subprocess.run(
            ["ruff", *command, "--quiet", *map(str, out.written)], check=True
        )
    return out.written


if __name__ == "__main__":
    arguments = [Path(value) for value in sys.argv[1:]]
    for written in assemble(
        arguments[0], arguments[1], arguments[2], arguments[3], arguments[4:]
    ):
        sys.stdout.write(f"{written}\n")
