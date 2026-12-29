# Signatures of the consumer attach verdict

Records: module `tests.helpers.consumer_attach_verdict_records`.

```text
async def grade(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict
```

## EnumAttachReading

```text
ANSWERED = 'answered'
NOT_AVAILABLE = 'not_available'
FAILED = 'failed'
```

## EnumReadingSource

```text
SYNC = 'sync'
DEADLINE = 'deadline'
LIVE = 'live'
```

## EnumAttachGrade

```text
HEALTHY = 'HEALTHY'
DEGRADED = 'DEGRADED'
CRITICAL = 'CRITICAL'
```

## ModelAttachReadFailure

```text
error_type: str  (required)
error_text: str  (required)
```

## ModelMalformedEntry

```text
source: EnumReadingSource  (required)
index: int  (required)
identity: str | None  (required)
detail: str  (required)
```

## ModelExpectedGroup

```text
contract_name: str  (required)
topic: str  (required)
base_group_id: str  (required)
effective_group_id: str  (required)
```

## ModelBrokerGroup

```text
group_id: str  (required)
state: str  (required)
```

## ModelAttachContractFacts

```text
name: str  (required)
subscribe_topics: tuple[str, ...]  (required)
plugin_managed: bool  (default False)
has_handler_routing: bool  (default True)
```

## ModelAttachAttempt

```text
results: tuple[ModelContractAttachResult, ...]  (required)
```

## ModelAttachGradingRequest

```text
sync_reading: EnumAttachReading  (default EnumAttachReading.ANSWERED)
sync_groups: tuple[ModelConsumerSyncStatus, ...]  (default ())
sync_failure: ModelAttachReadFailure | None  (default None)
deadline_reading: EnumAttachReading  (default EnumAttachReading.NOT_AVAILABLE)
deadline_status: ModelDispatchDeadlineStatus | None  (default None)
deadline_failure: ModelAttachReadFailure | None  (default None)
broker_reading: EnumAttachReading  (default EnumAttachReading.ANSWERED)
broker_groups: tuple[ModelBrokerGroup, ...]  (default ())
broker_failure: ModelAttachReadFailure | None  (default None)
broker_client_missing: bool  (default False)
live_reading: EnumAttachReading  (default EnumAttachReading.ANSWERED)
live_groups: tuple[ModelExpectedGroup, ...]  (default ())
live_failure: ModelAttachReadFailure | None  (default None)
expected_groups: tuple[ModelExpectedGroup, ...]  (default ())
projections: tuple[ModelProjectionContractRef, ...]  (default ())
idle_topics: tuple[str, ...]  (default ())
awaiting_first_request: tuple[str, ...]  (default ())
contracts: tuple[ModelAttachContractFacts, ...]  (default ())
exclusions: tuple[ModelContractAttachExclusion, ...]  (default ())
attempts: tuple[ModelAttachAttempt, ...]  (default ())
malformed: tuple[ModelMalformedEntry, ...]  (default ())
```

## ModelAttachGradingVerdict

```text
grade: EnumAttachGrade  (required)
dimensions: tuple[ModelRuntimeHealthDimension, ...]  (required)
gate: ModelContractAttachGateStatus  (required)
```

## Records of the running code

### ModelConsumerSyncStatus

Module `omnibase_infra.models.health.model_consumer_sync_status`.

```text
topic: str  (required)
consumer_group: str  (required)
evaluated: bool  (required)
reason: EnumConsumerStallReason  (required)
backlog_records: int  (required)
seconds_since_last_record: float  (required)
stalled_seconds: float  (required)
assigned_partitions: int  (required)
broker_reachable: bool  (required)
rejoin_count: int  (required)
last_rejoin_failed: bool  (required)
unready_after_seconds: float  (required)
stalled -> bool  (read-only property)
ready -> bool  (read-only property)
```

### ModelDispatchDeadlineStatus

Module `omnibase_infra.models.health.model_dispatch_deadline_status`.

```text
deadline_seconds: float  (required)
orphan_limit: int  (required)
orphaned_dispatches: int  (required)
degrading_orphans: int  (required)
deadline_expiries_total: int  (required)
oldest_orphan_age_seconds: float  (required)
orphans: tuple[str, ...]  (required)
status -> Literal['healthy', 'degraded', 'unhealthy']  (read-only property)
```

### ModelProjectionContractRef

Module `omnibase_infra.models.health.model_projection_contract_ref`.

```text
name: str  (required)
subscribe_topics: tuple[str, ...]  (required)
attributable_subscribe_topics: tuple[str, ...]  (default tuple())
```

### ModelContractAttachResult

Module `omnibase_infra.event_bus.model_contract_attach_result`.

```text
contract_name: str  (required)
status: EnumContractAttachStatus  (required)
dispatcher_ids: tuple[str, ...]  (default tuple())
topics_subscribed: tuple[str, ...]  (default tuple())
readiness: ModelTopicSetReadiness | None  (default None)
detail: str  (default '')
needs_reattach -> bool  (read-only property)
```

### ModelContractAttachExclusion

Module `omnibase_infra.event_bus.model_contract_attach_exclusion`.

```text
contract_name: str  (required)
reason: EnumContractAttachExclusionReason  (required)
detail: str  (default '')
```

### ModelRuntimeHealthDimension

Module `omnibase_infra.models.health.model_runtime_health_dimension`.
Built as `ModelRuntimeHealthDimension(name=..., status=..., detail=...)`.

```text
name: str  (required)
status: Literal['HEALTHY', 'DEGRADED', 'CRITICAL']  (required)
detail: str  (default '')
```

### ModelContractAttachGateStatus

Module `omnibase_infra.runtime.models.model_contract_attach_gate_status`.
Built as `ModelContractAttachGateStatus(phase=..., ready=..., required_contracts=..., attached_contracts=..., not_ready_contracts=..., failed_contracts=..., pending_contracts=..., excluded_contracts=..., failure=...)`.

```text
phase: EnumContractAttachGatePhase  (required)
ready: bool  (required)
required_contracts: tuple[str, ...]  (default tuple())
attached_contracts: tuple[str, ...]  (default tuple())
not_ready_contracts: tuple[str, ...]  (default tuple())
failed_contracts: tuple[str, ...]  (default tuple())
pending_contracts: tuple[str, ...]  (default tuple())
excluded_contracts: tuple[ModelContractAttachExclusion, ...]  (default tuple())
failure: str | None  (default None)
```

## Order of the gate status tuples

- required_contracts: sorted by contract name
- attached_contracts: sorted by contract name
- not_ready_contracts: sorted by contract name
- failed_contracts: sorted by contract name
- pending_contracts: sorted by contract name
- excluded_contracts: sorted by contract name

## Enums of the running code

### EnumConsumerStallReason

Module `omnibase_infra.models.health.enum_consumer_stall_reason`.

```text
NOT_STALLED_PROGRESSING = 'not_stalled_progressing'
NOT_STALLED_IDLE = 'not_stalled_idle'
NOT_STALLED_BROKER_UNREACHABLE = 'not_stalled_broker_unreachable'
NOT_STALLED_WITHIN_COOLDOWN = 'not_stalled_within_cooldown'
STALLED_BACKLOG_NOT_DRAINING = 'stalled_backlog_not_draining'
STALLED_NO_ASSIGNMENT = 'stalled_no_assignment'
STALLED_CONSUMER_FAILED = 'stalled_consumer_failed'
STALLED_COORDINATOR_UNAVAILABLE = 'stalled_coordinator_unavailable'
CONSUME_TASK_DEAD = 'consume_task_dead'
CONSUME_TASK_PARKED = 'consume_task_parked'
```

### EnumContractAttachStatus

Module `omnibase_infra.event_bus.enum_contract_attach_status`.

```text
ATTACHED = 'attached'
NOT_READY = 'not_ready'
FAILED = 'failed'
```

### EnumContractAttachExclusionReason

Module `omnibase_infra.event_bus.enum_contract_attach_exclusion_reason`.

```text
NOT_WIRED = 'not_wired'
ABSENT_FROM_MANIFEST = 'absent_from_manifest'
NO_DISPATCHERS_REGISTERED = 'no_dispatchers_registered'
RAW_EVENT_PROJECTION_WITHOUT_APPLIER = 'raw_event_projection_without_applier'
PLUGIN_MANAGED = 'plugin_managed'
NO_LIVE_DISPATCHER = 'no_live_dispatcher'
DEMAND_DEFERRED = 'demand_deferred'
```

### EnumContractAttachGatePhase

Module `omnibase_infra.runtime.enums.enum_contract_attach_gate_phase`.

```text
WIRING_IN_PROGRESS = 'wiring_in_progress'
BLOCKED = 'blocked'
ATTACHED = 'attached'
```

## Dimension names and detail strings

### consumer_sync

```text
not_available: 'consumer-group sync reporting is not available on this transport'
read_failed: 'consumer-group sync could not be read: {error_text}'
no_groups: 'no consumer groups attached yet'
in_sync: '{count} consumer group(s) in sync; max lag {max_lag} record(s), last advance {min_advance}s ago{held}'
out_of_sync: '{out} of {count} consumer group(s) out of sync: {groups}{held}'
```

### dispatch_deadline

```text
not_available: 'per-dispatch deadline reporting is not available on this transport'
read_failed: 'abandoned dispatches could not be read: {error_text}'
answered: '{orphaned} abandoned dispatch(es) still running (limit {limit}, deadline {deadline}s, {expired} expired since start){orphans}'
```

### consumer_coverage

```text
no_address: 'No bootstrap_servers configured — consumer checks skipped'
no_client: 'confluent-kafka not installed — consumer checks skipped'
read_failed: 'Admin client error: {error_type}'
```

### empty_consumer_groups

```text
some_empty: '{empty}/{listed} consumer groups are Empty'
none_empty: 'All {listed} consumer groups active'
```

### topic_coverage

```text
uncovered: '{count} subscribe topic(s) have no active consumer group: {items}'
covered: 'All {count} expected consumer group(s) covered'
```

### projection_attachment

```text
no_registry: 'no live subscription registry available — projection attachment UNKNOWN (not asserted healthy)'
read_failed: '{detail} ({failed_reads})'
unattached: '{unattached}/{total} declared projection(s) have no attached consumer and persist nothing: {names}{dormant}'
all_attached: 'All {total} declared projection(s) attached{dormant}'
attached_beside_dormant: '{attached} of {total} declared projection(s) attached{dormant}'
```

## Parts of the detail strings

```text
consumer_sync group: '{consumer_group} lag={backlog} stalled={stalled}s of {window}s window last_advance={advance}s reason={reason}{rejoin}'
consumer_sync rejoin: ' rejoin_failed(attempts={rejoin_count})'
consumer_sync held: '; {count} group(s) carrying a stall held inside the window: {groups}'
consumer_sync groups: "joined by '; ', 5 named, then '+{more} more'"
dispatch_deadline orphans: ": {names}, joined by '; ', 3 named, then '+{more} more'"
topic_coverage item: '{topic} ({name}: {effective_group_id}), where name is the contract name of a derived group and the base group id of a live one'
topic_coverage items: "joined by ', ', 5 named, then ' … +{more} more'"
projection_attachment names: "sorted, joined by ', ', then ', +{more} more' past the monitor's cap on named projections"
projection_attachment dormant: '; {count} dormant by lazy start, attached on their first request (OMN-26316): {names}'
```

## How the text is written

- dimension status: a dimension's status is the text value of an EnumAttachGrade member
- dimension order: the tuple keeps this order, a dimension that is not given is left out: consumer_coverage, empty_consumer_groups, topic_coverage, projection_attachment, consumer_sync, dispatch_deadline
- seconds: {deadline}, {stalled}, {window}, {advance} and {min_advance} are written with the format spec .0f (whole seconds, a half goes to the even number); each source field is required, so there is no missing form
- dispatch_deadline fields: {orphaned}=orphaned_dispatches, {limit}=orphan_limit, {deadline}=deadline_seconds, {expired}=deadline_expiries_total, {names}=orphans
- consumer_sync fields: {backlog}=backlog_records, {stalled}=stalled_seconds, {window}=unready_after_seconds, {advance}=seconds_since_last_record, {reason}=reason.value, {rejoin_count}=rejoin_count, {rejoin} only when last_rejoin_failed; {max_lag}=largest backlog_records, {min_advance}=smallest seconds_since_last_record
- failures: {error_text}=the failure's error_text, {error_type}=its error_type
- consumer_sync order: groups keep the order of sync_groups; the first 5 are named; the held list takes the first 5 and has no '+{more} more'
- dispatch_deadline order: orphans keep their order; the first 3 are named
- topic_coverage order: live groups keep the order of live_groups; the groups of expected_groups are grouped by contract_name, contracts in order of first appearance, topics in their own order; the first 5 are named
- projection_attachment order: unattached names and dormant names are values of projections.name (awaiting_first_request holds the dormant ones); each is sorted, and each is cut after the first 8
- empty parts: {orphans}, {held}, {dormant} and {rejoin} are each the empty string when they have nothing to show
- what the request refuses: a source's failure is set exactly when its reading is FAILED; a source carries data or a malformed entry only when its reading is ANSWERED; an ANSWERED deadline reading without deadline_status carries a malformed entry of source DEADLINE
- attempts order: attempts stand in time order: the boot's first, the newest last
- broker address: broker_reading NOT_AVAILABLE with broker_client_missing False means no address was given; broker_client_missing True means the client library is not installed
- broker source: EnumReadingSource has no member for the broker reading, so no malformed entry can name it
- counts of consumer_sync: {count} is a number of entries of sync_groups; in the held part, of those of them that are held
- counts of topic_coverage: {count} is a number of entries of expected_groups and live_groups; in the uncovered detail, of those with no active group
- counts of the broker listing: {listed} is the number of entries of broker_groups; {empty} is counted from broker_groups (group_id and state) and expected_groups (effective_group_id)
- counts of projection_attachment: {total} is counted from projections and idle_topics; {attached}, and {count} of the dormant part, from projections, idle_topics and awaiting_first_request
- attach result readiness: the grading does not read ModelContractAttachResult.readiness, so the types it holds are not listed
