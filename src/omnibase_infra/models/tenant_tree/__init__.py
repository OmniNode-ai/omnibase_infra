# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Tenant tree for cloud dev (OMN-27547).

Design for the ruling that cloud dev combines every connected machine's runs,
and the operator's own, under one OmniNode tenant.

Tree: one root OmniNode tenant (``kind="tenant"``, no parent), one subtenant
per teammate and one for the operator (``kind="subtenant"``). Every connected
machine reports its runs under the subtenant of its user.

Parent link: the key is ``parent_tenant_id`` on ``ModelTenantTreeNode``. A
subtenant's ``parent_tenant_id`` names the OmniNode tenant; the root has none.
``ModelTenantTree`` refuses a tree with no single root, a subtenant with a
missing or wrong ``parent_tenant_id``, or duplicate ids. A projection table
that stores tenant rows carries the same ``parent_tenant_id`` column.

Visibility: ``HandlerTenantVisibleRuns`` lets the OmniNode tenant read the runs
of every subtenant and a subtenant read only its own; an unknown viewer reads
nothing and a run naming an unknown subtenant is rejected.

Copy-back: copying cloud data back to a local runtime is off unless the user
opts in (``ModelCopyBackSetting.opt_in``, default false);
``HandlerTenantCopyBack`` copies nothing otherwise.

Not delivered here: persisting the tree in a database table, and the cloud dev
install (AC4).
"""
