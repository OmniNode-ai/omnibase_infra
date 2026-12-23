-- SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
-- SPDX-License-Identifier: MIT
-- Rollback of migration 119 (OMN-28185). Manual. Revoke the node grants first.
REVOKE CONNECT ON DATABASE omnidash_analytics FROM tenant_projection_reader;
DROP ROLE IF EXISTS tenant_projection_reader;
