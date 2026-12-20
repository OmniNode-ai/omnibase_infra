-- OMN-27960: the analytics role reads every FORCE row level security table.
-- Target DB: omnidash_analytics (NODE_POSTGRES_DB)
-- Node: node_savings_estimation_compute (an infra-owned stream that sorts after
-- every node_projection_* stream, so each table below already exists when this
-- file applies on a fresh lane)
--
-- The C19 tenant-attribution chain (the m3-tenant-attribution-chain workflow,
-- cloud dev run 50553362081) reads each FORCE row level security relation of
-- omnidash_analytics as role_omnidash, once bound to a tenant and once unbound,
-- to score CROSS_TENANT_READ and UNSCOPED_READ. role_omnidash held SELECT on
-- none of them, so no relation showed a row to either leg and both read
-- CONTROL_FAILED. The probe picks the relation from the live catalogue, so the
-- grant covers the whole set: the tables whose last FORCE / NO FORCE statement
-- in the node migration stream is FORCE.
--
-- SELECT only: no INSERT, UPDATE, DELETE or TRUNCATE. FORCE row level security
-- still applies to the grantee, so SELECT shows a session only its bound
-- tenant's rows; an unbound session still sees none.
--
-- The principal is resolved like node_projection_pr_state/0003 (OMN-27246):
-- role_omnidash where it exists, otherwise the role this migration connects as.
-- Static GRANTs on both branches (the application database SQL gate refuses
-- EXECUTE). A table absent on a lane is skipped; the assertion reads back every
-- table that is present.
-- Idempotency: GRANT is idempotent.

DO $$
DECLARE
  target_role text;
  missing text;
BEGIN
  SELECT rolname INTO target_role FROM pg_catalog.pg_roles WHERE rolname = 'role_omnidash';
  IF target_role IS NULL THEN
    target_role := current_user;
    RAISE NOTICE 'role_omnidash is not a role on this cluster; granting to %', target_role;
  END IF;

  IF target_role = 'role_omnidash' THEN
    GRANT USAGE ON SCHEMA public TO role_omnidash;
    IF to_regclass('public.agent_routing_decisions') IS NOT NULL THEN GRANT SELECT ON public.agent_routing_decisions TO role_omnidash; END IF;
    IF to_regclass('public.capability_scores') IS NOT NULL THEN GRANT SELECT ON public.capability_scores TO role_omnidash; END IF;
    IF to_regclass('public.context_roi_scores') IS NOT NULL THEN GRANT SELECT ON public.context_roi_scores TO role_omnidash; END IF;
    IF to_regclass('public.delegation_budget_applied_events') IS NOT NULL THEN GRANT SELECT ON public.delegation_budget_applied_events TO role_omnidash; END IF;
    IF to_regclass('public.delegation_budget_state') IS NOT NULL THEN GRANT SELECT ON public.delegation_budget_state TO role_omnidash; END IF;
    IF to_regclass('public.delegation_capability_cells') IS NOT NULL THEN GRANT SELECT ON public.delegation_capability_cells TO role_omnidash; END IF;
    IF to_regclass('public.delegation_dispositions') IS NOT NULL THEN GRANT SELECT ON public.delegation_dispositions TO role_omnidash; END IF;
    IF to_regclass('public.delegation_eval_item_verdicts') IS NOT NULL THEN GRANT SELECT ON public.delegation_eval_item_verdicts TO role_omnidash; END IF;
    IF to_regclass('public.delegation_eval_items') IS NOT NULL THEN GRANT SELECT ON public.delegation_eval_items TO role_omnidash; END IF;
    IF to_regclass('public.delegation_eval_results') IS NOT NULL THEN GRANT SELECT ON public.delegation_eval_results TO role_omnidash; END IF;
    IF to_regclass('public.delegation_events') IS NOT NULL THEN GRANT SELECT ON public.delegation_events TO role_omnidash; END IF;
    IF to_regclass('public.delegation_judge_verdict_events') IS NOT NULL THEN GRANT SELECT ON public.delegation_judge_verdict_events TO role_omnidash; END IF;
    IF to_regclass('public.delegation_shadow_comparisons') IS NOT NULL THEN GRANT SELECT ON public.delegation_shadow_comparisons TO role_omnidash; END IF;
    IF to_regclass('public.dep_health_findings') IS NOT NULL THEN GRANT SELECT ON public.dep_health_findings TO role_omnidash; END IF;
    IF to_regclass('public.eval_item_scores') IS NOT NULL THEN GRANT SELECT ON public.eval_item_scores TO role_omnidash; END IF;
    IF to_regclass('public.eval_item_traces') IS NOT NULL THEN GRANT SELECT ON public.eval_item_traces TO role_omnidash; END IF;
    IF to_regclass('public.eval_run_closes') IS NOT NULL THEN GRANT SELECT ON public.eval_run_closes TO role_omnidash; END IF;
    IF to_regclass('public.eval_run_rates') IS NOT NULL THEN GRANT SELECT ON public.eval_run_rates TO role_omnidash; END IF;
    IF to_regclass('public.experiment_arm_results') IS NOT NULL THEN GRANT SELECT ON public.experiment_arm_results TO role_omnidash; END IF;
    IF to_regclass('public.hook_events') IS NOT NULL THEN GRANT SELECT ON public.hook_events TO role_omnidash; END IF;
    IF to_regclass('public.instruction_eval_aggregate_snapshots') IS NOT NULL THEN GRANT SELECT ON public.instruction_eval_aggregate_snapshots TO role_omnidash; END IF;
    IF to_regclass('public.llm_cost_aggregates') IS NOT NULL THEN GRANT SELECT ON public.llm_cost_aggregates TO role_omnidash; END IF;
    IF to_regclass('public.local_alerts') IS NOT NULL THEN GRANT SELECT ON public.local_alerts TO role_omnidash; END IF;
    IF to_regclass('public.local_environment') IS NOT NULL THEN GRANT SELECT ON public.local_environment TO role_omnidash; END IF;
    IF to_regclass('public.local_identity') IS NOT NULL THEN GRANT SELECT ON public.local_identity TO role_omnidash; END IF;
    IF to_regclass('public.pattern_learning_artifacts') IS NOT NULL THEN GRANT SELECT ON public.pattern_learning_artifacts TO role_omnidash; END IF;
    IF to_regclass('public.projection_delegation_inference_response_text') IS NOT NULL THEN GRANT SELECT ON public.projection_delegation_inference_response_text TO role_omnidash; END IF;
    IF to_regclass('public.provider_quota_state') IS NOT NULL THEN GRANT SELECT ON public.provider_quota_state TO role_omnidash; END IF;
    IF to_regclass('public.run_trace') IS NOT NULL THEN GRANT SELECT ON public.run_trace TO role_omnidash; END IF;
    IF to_regclass('public.savings_estimates') IS NOT NULL THEN GRANT SELECT ON public.savings_estimates TO role_omnidash; END IF;
    IF to_regclass('public.skill_execution_snapshots') IS NOT NULL THEN GRANT SELECT ON public.skill_execution_snapshots TO role_omnidash; END IF;
    IF to_regclass('public.skill_executions') IS NOT NULL THEN GRANT SELECT ON public.skill_executions TO role_omnidash; END IF;
    IF to_regclass('public.usage_by_model_day') IS NOT NULL THEN GRANT SELECT ON public.usage_by_model_day TO role_omnidash; END IF;
    IF to_regclass('public.usage_by_model_day_calls') IS NOT NULL THEN GRANT SELECT ON public.usage_by_model_day_calls TO role_omnidash; END IF;
  ELSE
    GRANT USAGE ON SCHEMA public TO CURRENT_USER;
    IF to_regclass('public.agent_routing_decisions') IS NOT NULL THEN GRANT SELECT ON public.agent_routing_decisions TO CURRENT_USER; END IF;
    IF to_regclass('public.capability_scores') IS NOT NULL THEN GRANT SELECT ON public.capability_scores TO CURRENT_USER; END IF;
    IF to_regclass('public.context_roi_scores') IS NOT NULL THEN GRANT SELECT ON public.context_roi_scores TO CURRENT_USER; END IF;
    IF to_regclass('public.delegation_budget_applied_events') IS NOT NULL THEN GRANT SELECT ON public.delegation_budget_applied_events TO CURRENT_USER; END IF;
    IF to_regclass('public.delegation_budget_state') IS NOT NULL THEN GRANT SELECT ON public.delegation_budget_state TO CURRENT_USER; END IF;
    IF to_regclass('public.delegation_capability_cells') IS NOT NULL THEN GRANT SELECT ON public.delegation_capability_cells TO CURRENT_USER; END IF;
    IF to_regclass('public.delegation_dispositions') IS NOT NULL THEN GRANT SELECT ON public.delegation_dispositions TO CURRENT_USER; END IF;
    IF to_regclass('public.delegation_eval_item_verdicts') IS NOT NULL THEN GRANT SELECT ON public.delegation_eval_item_verdicts TO CURRENT_USER; END IF;
    IF to_regclass('public.delegation_eval_items') IS NOT NULL THEN GRANT SELECT ON public.delegation_eval_items TO CURRENT_USER; END IF;
    IF to_regclass('public.delegation_eval_results') IS NOT NULL THEN GRANT SELECT ON public.delegation_eval_results TO CURRENT_USER; END IF;
    IF to_regclass('public.delegation_events') IS NOT NULL THEN GRANT SELECT ON public.delegation_events TO CURRENT_USER; END IF;
    IF to_regclass('public.delegation_judge_verdict_events') IS NOT NULL THEN GRANT SELECT ON public.delegation_judge_verdict_events TO CURRENT_USER; END IF;
    IF to_regclass('public.delegation_shadow_comparisons') IS NOT NULL THEN GRANT SELECT ON public.delegation_shadow_comparisons TO CURRENT_USER; END IF;
    IF to_regclass('public.dep_health_findings') IS NOT NULL THEN GRANT SELECT ON public.dep_health_findings TO CURRENT_USER; END IF;
    IF to_regclass('public.eval_item_scores') IS NOT NULL THEN GRANT SELECT ON public.eval_item_scores TO CURRENT_USER; END IF;
    IF to_regclass('public.eval_item_traces') IS NOT NULL THEN GRANT SELECT ON public.eval_item_traces TO CURRENT_USER; END IF;
    IF to_regclass('public.eval_run_closes') IS NOT NULL THEN GRANT SELECT ON public.eval_run_closes TO CURRENT_USER; END IF;
    IF to_regclass('public.eval_run_rates') IS NOT NULL THEN GRANT SELECT ON public.eval_run_rates TO CURRENT_USER; END IF;
    IF to_regclass('public.experiment_arm_results') IS NOT NULL THEN GRANT SELECT ON public.experiment_arm_results TO CURRENT_USER; END IF;
    IF to_regclass('public.hook_events') IS NOT NULL THEN GRANT SELECT ON public.hook_events TO CURRENT_USER; END IF;
    IF to_regclass('public.instruction_eval_aggregate_snapshots') IS NOT NULL THEN GRANT SELECT ON public.instruction_eval_aggregate_snapshots TO CURRENT_USER; END IF;
    IF to_regclass('public.llm_cost_aggregates') IS NOT NULL THEN GRANT SELECT ON public.llm_cost_aggregates TO CURRENT_USER; END IF;
    IF to_regclass('public.local_alerts') IS NOT NULL THEN GRANT SELECT ON public.local_alerts TO CURRENT_USER; END IF;
    IF to_regclass('public.local_environment') IS NOT NULL THEN GRANT SELECT ON public.local_environment TO CURRENT_USER; END IF;
    IF to_regclass('public.local_identity') IS NOT NULL THEN GRANT SELECT ON public.local_identity TO CURRENT_USER; END IF;
    IF to_regclass('public.pattern_learning_artifacts') IS NOT NULL THEN GRANT SELECT ON public.pattern_learning_artifacts TO CURRENT_USER; END IF;
    IF to_regclass('public.projection_delegation_inference_response_text') IS NOT NULL THEN GRANT SELECT ON public.projection_delegation_inference_response_text TO CURRENT_USER; END IF;
    IF to_regclass('public.provider_quota_state') IS NOT NULL THEN GRANT SELECT ON public.provider_quota_state TO CURRENT_USER; END IF;
    IF to_regclass('public.run_trace') IS NOT NULL THEN GRANT SELECT ON public.run_trace TO CURRENT_USER; END IF;
    IF to_regclass('public.savings_estimates') IS NOT NULL THEN GRANT SELECT ON public.savings_estimates TO CURRENT_USER; END IF;
    IF to_regclass('public.skill_execution_snapshots') IS NOT NULL THEN GRANT SELECT ON public.skill_execution_snapshots TO CURRENT_USER; END IF;
    IF to_regclass('public.skill_executions') IS NOT NULL THEN GRANT SELECT ON public.skill_executions TO CURRENT_USER; END IF;
    IF to_regclass('public.usage_by_model_day') IS NOT NULL THEN GRANT SELECT ON public.usage_by_model_day TO CURRENT_USER; END IF;
    IF to_regclass('public.usage_by_model_day_calls') IS NOT NULL THEN GRANT SELECT ON public.usage_by_model_day_calls TO CURRENT_USER; END IF;
  END IF;

  SELECT string_agg(t.name, ', ' ORDER BY t.name) INTO missing
  FROM unnest(ARRAY[
      'agent_routing_decisions',
      'capability_scores',
      'context_roi_scores',
      'delegation_budget_applied_events',
      'delegation_budget_state',
      'delegation_capability_cells',
      'delegation_dispositions',
      'delegation_eval_item_verdicts',
      'delegation_eval_items',
      'delegation_eval_results',
      'delegation_events',
      'delegation_judge_verdict_events',
      'delegation_shadow_comparisons',
      'dep_health_findings',
      'eval_item_scores',
      'eval_item_traces',
      'eval_run_closes',
      'eval_run_rates',
      'experiment_arm_results',
      'hook_events',
      'instruction_eval_aggregate_snapshots',
      'llm_cost_aggregates',
      'local_alerts',
      'local_environment',
      'local_identity',
      'pattern_learning_artifacts',
      'projection_delegation_inference_response_text',
      'provider_quota_state',
      'run_trace',
      'savings_estimates',
      'skill_execution_snapshots',
      'skill_executions',
      'usage_by_model_day',
      'usage_by_model_day_calls'
  ]) AS t(name)
  WHERE to_regclass('public.' || t.name) IS NOT NULL
    AND NOT EXISTS (
      SELECT 1 FROM information_schema.role_table_grants
      WHERE table_schema = 'public'
        AND table_name = t.name
        AND grantee = target_role
        AND privilege_type = 'SELECT'
    );
  IF missing IS NOT NULL THEN
    RAISE EXCEPTION
      'SELECT did not take for % on: %', target_role, missing;
  END IF;
END
$$;
