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
