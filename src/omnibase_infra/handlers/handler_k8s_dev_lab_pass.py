# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Publish the k8s-dev lab-pass receipt for a build the lab dev lane proved (OMN-18145).

The lab rollout records a build only after its sign-in and answer check passed. This
handler reads that record, reads the ``omnibase_infra`` revision the build's image
carries, and dispatches the hosted workflow that writes the receipt artifact. A
missing record, an unreadable image or a refused dispatch publishes nothing, so
the delivery gate keeps refusing.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import httpx

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.models.model_k8s_dev_lab_pass_request import (
    ModelK8sDevLabPassRequest,
)
from omnibase_infra.models.model_k8s_dev_lab_pass_result import (
    ModelK8sDevLabPassResult,
)

_SHA = re.compile(r"[0-9a-f]{40}")
_TAG = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_MANIFEST_TYPES = (
    "application/vnd.oci.image.manifest.v1+json,"
    "application/vnd.docker.distribution.manifest.v2+json"
)
_REVISION_LABEL = "org.opencontainers.image.revision"


def _fetch_json(url: str, timeout: float) -> dict[str, object]:
    response = httpx.get(url, headers={"Accept": _MANIFEST_TYPES}, timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("the registry answered something other than an object")
    return payload


def _run_command(argv: Sequence[str], timeout: float) -> tuple[int, str]:
    done = subprocess.run(
        list(argv), capture_output=True, text=True, check=False, timeout=timeout
    )
    return done.returncode, done.stderr.strip()[-400:]


def _mapping(value: object) -> dict[str, object]:
    return value if isinstance(value, dict) else {}


class HandlerK8sDevLabPass:
    """Dispatch one receipt for the proven build, or refuse with the reason."""

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.EFFECT

    async def handle(
        self, request: ModelK8sDevLabPassRequest
    ) -> ModelK8sDevLabPassResult:
        try:
            record = json.loads(
                Path(request.proven_build_path).read_text(encoding="utf-8")
            )
            namespace = str(record["namespace"])
            tag = str(record["tag"])
            proven_at = datetime.fromisoformat(str(record["proven_at"]))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return self._refused(f"no proven build is readable: {exc}")
        if namespace != request.namespace:
            return self._refused(
                f"the proven build is for {namespace}, not {request.namespace}"
            )
        if not _TAG.fullmatch(tag) or proven_at.tzinfo is None:
            return self._refused("the proven build record carries an unusable value")
        base = f"{request.registry_url.rstrip('/')}/v2/{request.registry_repository}"
        try:
            manifest = _fetch_json(f"{base}/manifests/{tag}", request.timeout_seconds)
            digest = str(_mapping(manifest.get("config"))["digest"])
            image = _fetch_json(f"{base}/blobs/{digest}", request.timeout_seconds)
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            return self._refused(f"the image of {tag} is unreadable: {exc}", tag=tag)
        labels = _mapping(_mapping(image.get("config")).get("Labels"))
        sha = str(labels.get(_REVISION_LABEL, ""))
        if not _SHA.fullmatch(sha):
            return self._refused(f"the image of {tag} names no revision", tag=tag)
        argv = [
            request.onex_command,
            "scm",
            "workflow-run",
            request.repo,
            "--workflow",
            request.workflow,
            "--ref",
            request.ref,
            "--input",
            f"sha={sha}",
            "--input",
            f"tag={tag}",
            "--input",
            f"proven_at={proven_at.isoformat()}",
            "--lane",
            request.writer_lane,
            "--bus-lane",
            "dev",
        ]
        try:
            code, stderr = _run_command(argv, request.timeout_seconds)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return self._refused(f"the dispatch did not finish: {exc}", sha, tag)
        if code != 0:
            return self._refused(f"the dispatch exited {code}: {stderr}", sha, tag)
        return ModelK8sDevLabPassResult(
            success=True, outcome="dispatched", sha=sha, tag=tag
        )

    @staticmethod
    def _refused(
        message: str, sha: str = "", tag: str = ""
    ) -> ModelK8sDevLabPassResult:
        return ModelK8sDevLabPassResult(
            success=False, outcome="refused", sha=sha, tag=tag, error_message=message
        )
