# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Give the job-started hook tests a private repository's event payload.

The hook refuses a public repository's job (OMN-28212) and reads that from the
payload GitHub writes. A test that runs the hook inherits the environment of the
CI job running the tests, so without this it would be judged by that job's
repository and branch rather than by what the test sets up.
"""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def private_repository_event(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    if not Path(request.node.path).name.startswith("test_runner_job_started"):
        return
    event = tmp_path_factory.mktemp("job-event") / "event.json"
    event.write_text('{"repository": {"private": true}}', encoding="utf-8")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
