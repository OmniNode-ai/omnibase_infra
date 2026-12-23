-- OMN-28185: the tenant read login gets SELECT, and only SELECT.
-- Target DB: omnidash_analytics (NODE_POSTGRES_DB)
-- Node: node_wiring_report_ratchet_compute (an infra-owned stream that sorts
-- after every stream creating a relation below, node_view_seam_reading_reducer
-- included, so each already exists on a fresh lane)
--
-- The relations are the ones the topology declares for tenant_projection_reader:
-- every tenant relation a contract declares, so the base tables of the
-- security_invoker views are among them. FORCE row
-- level security still applies to the grantee. No INSERT, UPDATE, DELETE or
-- TRUNCATE. Flat migration 119 creates the role.
-- Idempotency: GRANT is idempotent.

DO $require_tenant_projection_reader$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_catalog.pg_roles WHERE rolname = 'tenant_projection_reader'
    ) THEN
        RAISE EXCEPTION
            'tenant_projection_reader role missing; apply flat migration 119 before node migrations';
    END IF;
END
$require_tenant_projection_reader$;

GRANT USAGE ON SCHEMA public TO tenant_projection_reader;
GRANT SELECT ON public.agent_actions TO tenant_projection_reader;
GRANT SELECT ON public.agent_detection_failures TO tenant_projection_reader;
GRANT SELECT ON public.agent_execution_logs TO tenant_projection_reader;
GRANT SELECT ON public.agent_message_board TO tenant_projection_reader;
GRANT SELECT ON public.agent_messages TO tenant_projection_reader;
GRANT SELECT ON public.agent_routing_decisions TO tenant_projection_reader;
GRANT SELECT ON public.agent_status_events TO tenant_projection_reader;
GRANT SELECT ON public.agent_transformation_events TO tenant_projection_reader;
GRANT SELECT ON public.capability_scores TO tenant_projection_reader;
GRANT SELECT ON public.context_audit_events TO tenant_projection_reader;
GRANT SELECT ON public.context_roi_scores TO tenant_projection_reader;
GRANT SELECT ON public.delegation_budget_applied_events TO tenant_projection_reader;
GRANT SELECT ON public.delegation_budget_state TO tenant_projection_reader;
GRANT SELECT ON public.delegation_capability_cells TO tenant_projection_reader;
GRANT SELECT ON public.delegation_dispositions TO tenant_projection_reader;
GRANT SELECT ON public.delegation_eval_item_verdicts TO tenant_projection_reader;
GRANT SELECT ON public.delegation_eval_items TO tenant_projection_reader;
GRANT SELECT ON public.delegation_eval_results TO tenant_projection_reader;
GRANT SELECT ON public.delegation_events TO tenant_projection_reader;
GRANT SELECT ON public.delegation_judge_verdict_events TO tenant_projection_reader;
GRANT SELECT ON public.delegation_routing_feedback TO tenant_projection_reader;
GRANT SELECT ON public.delegation_routing_tenant_overlay TO tenant_projection_reader;
GRANT SELECT ON public.delegation_shadow_comparisons TO tenant_projection_reader;
GRANT SELECT ON public.dep_health_findings TO tenant_projection_reader;
GRANT SELECT ON public.eval_item_scores TO tenant_projection_reader;
GRANT SELECT ON public.eval_item_traces TO tenant_projection_reader;
GRANT SELECT ON public.eval_run_closes TO tenant_projection_reader;
GRANT SELECT ON public.eval_run_rates TO tenant_projection_reader;
GRANT SELECT ON public.experiment_arm_results TO tenant_projection_reader;
GRANT SELECT ON public.hook_events TO tenant_projection_reader;
GRANT SELECT ON public.instruction_eval_aggregate_snapshots TO tenant_projection_reader;
GRANT SELECT ON public.llm_cost_aggregates TO tenant_projection_reader;
GRANT SELECT ON public.local_alerts TO tenant_projection_reader;
GRANT SELECT ON public.local_environment TO tenant_projection_reader;
GRANT SELECT ON public.local_identity TO tenant_projection_reader;
GRANT SELECT ON public.metering_summary TO tenant_projection_reader;
GRANT SELECT ON public.pattern_learning_artifacts TO tenant_projection_reader;
GRANT SELECT ON public.projection_cost_savings_overview TO tenant_projection_reader;
GRANT SELECT ON public.projection_delegation_daily TO tenant_projection_reader;
GRANT SELECT ON public.projection_delegation_inference_response_text TO tenant_projection_reader;
GRANT SELECT ON public.projection_delegation_model_routing TO tenant_projection_reader;
GRANT SELECT ON public.projection_delegation_quality_gate TO tenant_projection_reader;
GRANT SELECT ON public.projection_delegation_quality_weekly TO tenant_projection_reader;
GRANT SELECT ON public.projection_delegation_savings TO tenant_projection_reader;
GRANT SELECT ON public.projection_delegation_summary TO tenant_projection_reader;
GRANT SELECT ON public.projection_delegation_token_usage TO tenant_projection_reader;
GRANT SELECT ON public.provider_quota_state TO tenant_projection_reader;
GRANT SELECT ON public.router_performance_metrics TO tenant_projection_reader;
GRANT SELECT ON public.run_trace TO tenant_projection_reader;
GRANT SELECT ON public.savings_estimates TO tenant_projection_reader;
GRANT SELECT ON public.savings_priced_models TO tenant_projection_reader;
GRANT SELECT ON public.skill_execution_snapshots TO tenant_projection_reader;
GRANT SELECT ON public.skill_executions TO tenant_projection_reader;
GRANT SELECT ON public.tenant_inference_credentials TO tenant_projection_reader;
GRANT SELECT ON public.usage_by_model_day TO tenant_projection_reader;
GRANT SELECT ON public.usage_by_model_day_calls TO tenant_projection_reader;
GRANT SELECT ON public.view_seam_readings TO tenant_projection_reader;

-- Post-condition: a GRANT by a role without the grant option only warns, so read
-- every privilege back.
SELECT 1 / (count(*) = 0)::int AS tenant_projection_reader_select_assertion
FROM unnest(ARRAY[
      'public.agent_actions',
      'public.agent_detection_failures',
      'public.agent_execution_logs',
      'public.agent_message_board',
      'public.agent_messages',
      'public.agent_routing_decisions',
      'public.agent_status_events',
      'public.agent_transformation_events',
      'public.capability_scores',
      'public.context_audit_events',
      'public.context_roi_scores',
      'public.delegation_budget_applied_events',
      'public.delegation_budget_state',
      'public.delegation_capability_cells',
      'public.delegation_dispositions',
      'public.delegation_eval_item_verdicts',
      'public.delegation_eval_items',
      'public.delegation_eval_results',
      'public.delegation_events',
      'public.delegation_judge_verdict_events',
      'public.delegation_routing_feedback',
      'public.delegation_routing_tenant_overlay',
      'public.delegation_shadow_comparisons',
      'public.dep_health_findings',
      'public.eval_item_scores',
      'public.eval_item_traces',
      'public.eval_run_closes',
      'public.eval_run_rates',
      'public.experiment_arm_results',
      'public.hook_events',
      'public.instruction_eval_aggregate_snapshots',
      'public.llm_cost_aggregates',
      'public.local_alerts',
      'public.local_environment',
      'public.local_identity',
      'public.metering_summary',
      'public.pattern_learning_artifacts',
      'public.projection_cost_savings_overview',
      'public.projection_delegation_daily',
      'public.projection_delegation_inference_response_text',
      'public.projection_delegation_model_routing',
      'public.projection_delegation_quality_gate',
      'public.projection_delegation_quality_weekly',
      'public.projection_delegation_savings',
      'public.projection_delegation_summary',
      'public.projection_delegation_token_usage',
      'public.provider_quota_state',
      'public.router_performance_metrics',
      'public.run_trace',
      'public.savings_estimates',
      'public.savings_priced_models',
      'public.skill_execution_snapshots',
      'public.skill_executions',
      'public.tenant_inference_credentials',
      'public.usage_by_model_day',
      'public.usage_by_model_day_calls',
      'public.view_seam_readings'
]) AS t(name)
WHERE NOT has_table_privilege('tenant_projection_reader', t.name, 'SELECT');
