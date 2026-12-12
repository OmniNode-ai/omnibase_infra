-- OMN-27016: restates 0004's end state so any database reaches it.
--
-- Cloud dev's migrate job stopped at 0004 on 2026-12-10: the provider column
-- was already on delegation_routing_tenant_overlay but dev's ledger had no
-- 0004 row, so every retry ran ADD COLUMN provider again and 0005 to 0007
-- never ran. The record drifted, not the migration, so 0004 keeps the bytes
-- staging and prod recorded, and dev's missing 0004 row is added by hand.
--
-- This file makes sure every database ends with one provider column and one
-- provider check constraint, however 0004 reached it. Both statements are
-- idempotent: the column add is guarded, and the constraint is dropped before
-- it is added, as 0007 does.

ALTER TABLE delegation_routing_tenant_overlay
    ADD COLUMN IF NOT EXISTS provider TEXT;

ALTER TABLE delegation_routing_tenant_overlay
    DROP CONSTRAINT IF EXISTS delegation_routing_tenant_overlay_provider_token;
ALTER TABLE delegation_routing_tenant_overlay
    ADD CONSTRAINT delegation_routing_tenant_overlay_provider_token
        CHECK (provider IS NULL OR provider ~ '^[a-z][a-z0-9_-]{0,63}$');
