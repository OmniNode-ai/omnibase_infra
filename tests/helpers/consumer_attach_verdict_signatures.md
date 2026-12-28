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
error_type: str
error_text: str
```

## ModelMalformedEntry

```text
source: EnumReadingSource
index: int
identity: str | None
detail: str
```

## ModelExpectedGroup

```text
contract_name: str
topic: str
base_group_id: str
effective_group_id: str
```

## ModelBrokerGroup

```text
group_id: str
state: str
```

## ModelAttachContractFacts

```text
name: str
subscribe_topics: tuple[str, ...]
plugin_managed: bool
has_handler_routing: bool
```

## ModelAttachAttempt

```text
results: tuple[ModelContractAttachResult, ...]
```

## ModelAttachGradingRequest

```text
sync_reading: EnumAttachReading
sync_groups: tuple[ModelConsumerSyncStatus, ...]
sync_failure: ModelAttachReadFailure | None
deadline_reading: EnumAttachReading
deadline_status: ModelDispatchDeadlineStatus | None
deadline_failure: ModelAttachReadFailure | None
broker_reading: EnumAttachReading
broker_groups: tuple[ModelBrokerGroup, ...]
broker_failure: ModelAttachReadFailure | None
broker_client_missing: bool
live_reading: EnumAttachReading
live_groups: tuple[ModelExpectedGroup, ...]
live_failure: ModelAttachReadFailure | None
expected_groups: tuple[ModelExpectedGroup, ...]
projections: tuple[ModelProjectionContractRef, ...]
idle_topics: tuple[str, ...]
awaiting_first_request: tuple[str, ...]
contracts: tuple[ModelAttachContractFacts, ...]
exclusions: tuple[ModelContractAttachExclusion, ...]
attempts: tuple[ModelAttachAttempt, ...]
malformed: tuple[ModelMalformedEntry, ...]
```

## ModelAttachGradingVerdict

```text
grade: EnumAttachGrade
dimensions: tuple[ModelRuntimeHealthDimension, ...]
gate: ModelContractAttachGateStatus
```

`ModelAttachGradingVerdict.dimension(name: str) -> ModelRuntimeHealthDimension | None`

## Gate phase values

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
