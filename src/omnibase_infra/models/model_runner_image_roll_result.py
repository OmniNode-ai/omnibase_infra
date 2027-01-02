# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Observed result of a secondary runner pool image roll."""

from pydantic import BaseModel, ConfigDict


class ModelRunnerImageRollResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    success: bool
    image: str = ""
    planned: tuple[str, ...] = ()
    # OMN-19998: repo-relative files the roll syncs to the host before it reads the host's Compose (dry run: would sync).
    synced: tuple[str, ...] = ()
    recreated: tuple[str, ...] = ()
    # OMN-26105: ``drift_report`` readback. ``drifted`` is ``<runner>=<label>,<label>`` per runner whose image identity
    # differs from the lock (``image``) or whose mounts or declared env differ from the synced Compose (a stopped runner reads ``<runner>=stopped``); ``observed`` holds one
    # ``<runner>=in-sync`` or ``<runner>=<labels>`` per runner read.
    drifted: tuple[str, ...] = ()
    observed: tuple[str, ...] = ()
    # OMN-28167: ``<runner>=<label>,<label>``, the declared labels GitHub does not list for a runner whose registration
    # was kept across a change of its label set (``<runner>=unread`` when the registry row carries no labels).
    labels_unlisted: tuple[str, ...] = ()
    error_message: str | None = None
