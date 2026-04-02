# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Unit tests for pattern ingestion orchestrator models."""

from __future__ import annotations

import pytest

from omnibase_infra.nodes.node_pattern_ingestion_orchestrator.models.model_pattern_ingestion_command import (
    ModelPatternIngestionCommand,
    ModelPRReference,
)
from omnibase_infra.nodes.node_pattern_ingestion_orchestrator.models.model_pattern_ingestion_status import (
    ModelPatternIngestionStatus,
)


@pytest.mark.unit
class TestModelPatternIngestionCommand:
    """Tests for ModelPatternIngestionCommand."""

    def test_repository_ingestion(self) -> None:
        cmd = ModelPatternIngestionCommand(
            operation="ingestion.ingest_repositories",
            repositories=("/path/to/repo1", "/path/to/repo2"),
            min_quality=0.7,
            batch_size=100,
        )
        assert len(cmd.repositories) == 2
        assert cmd.min_quality == 0.7
        assert cmd.batch_size == 100
        assert cmd.recursive is True

    def test_pr_analysis(self) -> None:
        cmd = ModelPatternIngestionCommand(
            operation="ingestion.analyze_prs",
            prs=(
                ModelPRReference(repository="OmniNode-ai/omnibase_infra", pr_number=42),
                ModelPRReference(repository="OmniNode-ai/omnibase_core", pr_number=10),
            ),
            min_confidence=0.8,
        )
        assert len(cmd.prs) == 2
        assert cmd.prs[0].pr_number == 42
        assert cmd.min_confidence == 0.8

    def test_combined(self) -> None:
        cmd = ModelPatternIngestionCommand(
            operation="ingestion.ingest_combined",
            repositories=("/path/to/repo",),
            prs=(ModelPRReference(repository="owner/repo", pr_number=1),),
        )
        assert len(cmd.repositories) == 1
        assert len(cmd.prs) == 1

    def test_defaults(self) -> None:
        cmd = ModelPatternIngestionCommand(
            operation="ingestion.ingest_repositories",
        )
        assert cmd.repositories == ()
        assert cmd.min_quality == 0.6
        assert cmd.min_confidence == 0.5
        assert cmd.max_concurrent == 4
        assert cmd.file_pattern == "*.py"


@pytest.mark.unit
class TestModelPatternIngestionStatus:
    """Tests for ModelPatternIngestionStatus."""

    def test_success_status(self) -> None:
        status = ModelPatternIngestionStatus(
            status="success",
            message="Ingestion complete",
            repos_processed=3,
            files_processed=150,
            patterns_found=42,
            patterns_inserted=40,
            patterns_updated=2,
            processing_time_ms=5000.0,
        )
        assert status.repos_processed == 3
        assert status.patterns_found == 42
        assert status.patterns_inserted == 40

    def test_defaults(self) -> None:
        status = ModelPatternIngestionStatus(status="success")
        assert status.repos_processed == 0
        assert status.prs_analyzed == 0
        assert status.total_errors == 0
        assert status.events == ()
