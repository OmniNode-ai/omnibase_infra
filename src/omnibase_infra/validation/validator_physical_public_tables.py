# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Logical schemas whose declared tables physically live in ``public``.

Deployable SQL must target the physical relation, while ownership manifests
declare the logical schema. This maps each logical schema to the tables of it
that still resolve in ``public``.

OMN-26151: ``plan_tiers`` and ``plan_entitlements`` are declared at the logical
``platform_catalog`` schema, but the dev ``omninode_cloud`` database has no
``platform_catalog`` schema and holds them in ``public``. The gateway_runtime
grants seam therefore names ``public.<name>``.

OMN-26121: ``tenant_event_outbox`` is declared at the logical ``omninode_internal``
schema, and the cloud database (the warm dev volume and the cloud migration alike)
holds it in ``public``. The tenant identity seam therefore names
``public.tenant_event_outbox``. The OMN-15359 set is not widened: that set also
drives the physical grant mapping, and this table has no grant to remap.
"""

from __future__ import annotations

from omnibase_infra.topology.physical_schema_mapping import (
    INTERNAL_TABLES_PHYSICALLY_IN_PUBLIC_UNTIL_OMN15359,
)

PLATFORM_CATALOG_TABLES_PHYSICALLY_IN_PUBLIC: frozenset[str] = frozenset(
    {"plan_entitlements", "plan_tiers"}
)

# OMN-26044: node_schema_migrations is the deploy-time Job's node-migration
# ledger, declared `omninode_internal` in the k8s ownership manifest and created
# bare in `public`; the OMN-26044 reconciliation migrations read it there.
INTERNAL_CLOUD_TABLES_PHYSICALLY_IN_PUBLIC: frozenset[str] = frozenset(
    {"tenant_event_outbox", "node_schema_migrations"}
)

PHYSICALLY_PUBLIC_TABLES: dict[str, frozenset[str]] = {
    "omninode_internal": INTERNAL_TABLES_PHYSICALLY_IN_PUBLIC_UNTIL_OMN15359.union(
        INTERNAL_CLOUD_TABLES_PHYSICALLY_IN_PUBLIC
    ),
    "platform_catalog": PLATFORM_CATALOG_TABLES_PHYSICALLY_IN_PUBLIC,
}
