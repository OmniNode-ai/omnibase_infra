# Connect from any computer, call any of your other machines (OMN-27548)

## Registration

A machine is one attached gateway session. `node_gateway_attach_effect`
(`gateway.attach`) validates the machine's token and stores a
`ModelGatewaySession` carrying `tenant_id` (the user), `edge_instance_id` (the
machine id) and `status`. The tenant comes from the validated token claims, never
from the caller's declared machine id. Heartbeats keep the session ACTIVE;
detach, revocation, expiry and quarantine end it. The store gains
`list_by_tenant(tenant_id)`, so all of one user's machines are readable together.

## Route

A call names the caller's own session and a `target_machine_id`
(`ModelMachineRouteRequest`). `HandlerMachineRoute` reads the caller's session,
requires it ACTIVE and unexpired, lists that tenant's sessions only, and picks
the ACTIVE, unexpired session whose `edge_instance_id` equals the target (latest
`attached_at` if several). The answer is `ROUTED` with the target session id.
The user boundary is the tenant filter: a machine of another user is never in the
candidate list.

## Offline failure

When the target is offline the route fails loudly with `TARGET_UNAVAILABLE`: the
target is DETACHED, REVOKED, EXPIRED or QUARANTINED, or past `expires_at` while
still marked ACTIVE, or it never attached. The same outcome and the same reason
is returned when the machine belongs to another user, so a refusal never
confirms that another user's machine exists. A caller with no active session gets
`CALLER_NOT_ATTACHED`. There is no queueing and no fallback to another machine.

## Not in this change

The route handler, its contract binding and kernel wiring, the runtime
inference-node hop and the cloud dev install follow separately. A new handler
must be bound by a node contract and take only the container, so the session
store and a clock are registered in the container by the kernel first.
