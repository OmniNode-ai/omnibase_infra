# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The deploy agent's way in to the member command fence handler (OMN-27442).

The agent runs from its own checkout beside a published ``omnibase_infra`` that does not carry
this handler, so it loads the handler and its models by path (the way
``build_repository_ref.agent_entry`` does). ``MemberCommandFence`` reads this machine's
host label and returns the handler's decision for a command's member key.
"""

from __future__ import annotations

import importlib.util
import platform
import sys
from pathlib import Path
from types import ModuleType

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
_MODULES = (
    "models/model_member_key.py",
    "models/model_member_command_fence_request.py",
    "models/model_member_command_fence_decision.py",
    "handlers/member_command_fence/handler_member_command_fence.py",
)


def _load() -> tuple[ModuleType, ModuleType]:
    for relative in _MODULES:
        name = "omnibase_infra." + relative.removesuffix(".py").replace("/", ".")
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                name, _PACKAGE_ROOT / relative
            )
            assert spec is not None and spec.loader is not None
            sys.modules[name] = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(sys.modules[name])
    return (
        sys.modules["omnibase_infra.models.model_member_command_fence_request"],
        sys.modules[
            "omnibase_infra.handlers.member_command_fence.handler_member_command_fence"
        ],
    )


class MemberCommandFence:
    """Whether a member command names a host other than this machine."""

    def __call__(self, member: str) -> object:
        request_module, handler_module = _load()
        handler = handler_module.HandlerMemberCommandFence()
        return handler.handle(
            request_module.ModelMemberCommandFenceRequest(
                member=member,
                agent_host=platform.node().strip().lower().split(".")[0],
            )
        )
