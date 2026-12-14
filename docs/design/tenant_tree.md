# Tenant tree for cloud dev (OMN-27547)

Design for the ruling that cloud dev combines every connected machine's runs, and the operator's own, under one tenant.

## Tree

- One root: the OmniNode tenant (`kind="tenant"`, `tenant_id`, no parent).
- One subtenant per teammate and one for the operator (`kind="subtenant"`).
- Every connected machine reports its runs under the subtenant of its user.

## Parent link

The key that holds the link is `parent_tenant_id` on `ModelTenantTreeNode` (`src/omnibase_infra/models/tenant_tree/`). A subtenant's `parent_tenant_id` names the OmniNode tenant; the root's is empty. `ModelTenantTree` refuses a tree with no single root, a subtenant with a missing or wrong `parent_tenant_id`, or duplicate ids. A projection table that stores tenant rows carries the same `parent_tenant_id` column.

## Visibility

`HandlerTenantVisibleRuns` (`nodes/node_tenant_visibility_compute`): the OmniNode tenant reads the runs of every subtenant; a subtenant reads only its own; an unknown viewer reads nothing; a run naming an unknown subtenant is rejected.

## Copy-back

Copying cloud data back to a local runtime is off unless the user opts in (`ModelCopyBackSetting.opt_in`, default false); `HandlerTenantCopyBack` copies nothing otherwise.

## Not in this change

Persisting the tree in a database table, and the cloud dev install (AC4), are not delivered here.
