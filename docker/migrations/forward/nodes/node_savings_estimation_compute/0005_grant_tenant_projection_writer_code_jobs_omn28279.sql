-- OMN-28279: tenant_projection_writer holds every privilege the topology
-- declares on delegation_capability_code_jobs. The contract declares the table
-- read_write, so the runtime requires SELECT, INSERT and UPDATE; the vendored
-- create (node_projection_delegation_capability_map/0003) grants SELECT and
-- INSERT only and stays byte for byte with its omnimarket source.
-- Target DB: omnidash_analytics (NODE_POSTGRES_DB)
-- Node: node_savings_estimation_compute (infra-owned; sorts after every
-- node_projection_* stream, so the table and the role already exist).
-- Idempotency: GRANT is idempotent.

GRANT SELECT, INSERT, UPDATE ON public.delegation_capability_code_jobs TO tenant_projection_writer;
