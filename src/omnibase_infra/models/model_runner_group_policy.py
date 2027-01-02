# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28190: the runner group a runner registers in must admit no public repository."""

import json
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict

from omnibase_infra.models.model_runner_tmp_compose import ModelRunnerTmpCompose


class ModelRunnerGroupPolicy(BaseModel):
    """Which groups a rendered Compose file registers in, and whether each may be used."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # docker/runners/entrypoint.sh: an unset RUNNER_GROUP is this group, an empty one is repository-scoped.
    default_group: str = "omnibase-ci"

    def group_document(self, compose_text: str) -> str:
        """A Compose document holding only what decides each registration's group.

        Rendering the whole file would need every other variable it requires
        (the signing key, the clone tree, the operator env file), which a
        preparation step does not hold. Compose still interpolates these lines
        itself, from the host's environment. Raises ValueError when the text is
        not a Compose document that registers a runner.
        """
        try:
            document = yaml.safe_load(compose_text)
        except yaml.YAMLError as exc:
            raise ValueError("Compose file is not valid YAML") from exc
        services = document.get("services") if isinstance(document, dict) else None
        if not isinstance(services, dict):
            raise ValueError("Compose file has no services mapping")
        kept: dict[str, object] = {}
        for name, service in services.items():
            env = service.get("environment") if isinstance(service, dict) else None
            if env is None:
                continue
            if not isinstance(env, dict):
                raise ValueError("service environment is not a mapping")
            if "RUNNER_TOKEN" not in env and "RUNNER_GROUP" not in env:
                continue
            lines = {
                key: env[key]
                for key in ("RUNNER_GROUP", "GITHUB_ORG_URL")
                if key in env
            }
            if "RUNNER_TOKEN" in env:
                lines["RUNNER_TOKEN"] = "preflight"
            kept[name] = {"image": "preflight", "environment": lines}
        if not kept:
            raise ValueError("Compose file registers no runner")
        return json.dumps({"services": kept})

    def targets(
        self, rendered: ModelRunnerTmpCompose, default_org: str
    ) -> tuple[tuple[str, str], ...]:
        """The distinct (org, group) pairs of the services that register a runner."""
        pairs: set[tuple[str, str]] = set()
        for service in rendered.services.values():
            env = service.environment
            if "RUNNER_TOKEN" not in env and "RUNNER_GROUP" not in env:
                continue
            group = env.get("RUNNER_GROUP", self.default_group)
            if not group:
                continue
            path = urlsplit(env.get("GITHUB_ORG_URL") or "").path.strip("/")
            pairs.add((path.split("/")[0] or default_org, group))
        return tuple(sorted(pairs))

    def refusal(self, org: str, group: str, listing: object) -> str | None:
        """Judge the pages of ``gh api --paginate /orgs/<org>/actions/runner-groups``.

        None means the group exists and admits no public repository. Raises
        ValueError on any other shape, which the caller reports as unread.
        """
        if not isinstance(listing, list) or not listing:
            raise ValueError("runner group listing is not a list of pages")
        for page in listing:
            if not isinstance(page, dict) or not isinstance(
                page.get("runner_groups"), list
            ):
                raise ValueError("runner group page has no runner_groups list")
            for row in page["runner_groups"]:
                if not isinstance(row, dict) or row.get("name") != group:
                    continue
                public = row.get("allows_public_repositories")
                if public is False:
                    return None
                if public is True:
                    return f"RUNNER-GROUP-PUBLIC org={org} group={group}: it admits public repositories."
                raise ValueError("runner group setting is not a boolean")
        return f"RUNNER-GROUP-MISSING org={org} group={group}: the organisation has no such group."
