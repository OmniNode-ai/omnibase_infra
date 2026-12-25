# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The CPU and IO pressure bars a caller judges the pool's hosts by (OMN-18893)."""

from __future__ import annotations

import argparse

from pydantic import BaseModel, ConfigDict, model_validator

RESOURCES = ("cpu", "io")


class ModelPreprPoolPressureBars(BaseModel):
    """Percent of ``some`` avg60 over which a host takes no proof; both or neither.

    No default is held here: a caller that passes none leaves the pool table's load
    bar to decide.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    cpu: float | None = None
    io: float | None = None

    @model_validator(mode="after")
    def _both_or_neither(self) -> ModelPreprPoolPressureBars:
        if (self.cpu is None) != (self.io is None):
            raise ValueError("--max-cpu-pressure and --max-io-pressure go together")
        return self

    @staticmethod
    def add_arguments(parser: argparse.ArgumentParser) -> None:
        for name in RESOURCES:
            parser.add_argument(
                f"--max-{name}-pressure",
                type=float,
                metavar="PERCENT",
                help=(
                    f"refuse a host whose {name} pressure (some avg60) is over this; "
                    "with both pressure bars given they replace the pool table's load "
                    "bar on a host that reports pressure"
                ),
            )

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> ModelPreprPoolPressureBars:
        return cls(cpu=args.max_cpu_pressure, io=args.max_io_pressure)


__all__ = ["ModelPreprPoolPressureBars"]
