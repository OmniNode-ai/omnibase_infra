# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Runner health monitoring for GitHub Actions self-hosted runners.

Collects health status from GitHub API and SSH Docker inspection,
emits snapshots to Kafka, and routes alerts through Slack.

Ticket: OMN-6011
"""
