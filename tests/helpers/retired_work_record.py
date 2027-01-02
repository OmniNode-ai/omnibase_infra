# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The names of the retired work record file and its path variable (OMN-28617).

The one place in the test tree that knows them: the refusal test and the tests that assert a
script or a stack never uses the retired file import them from here. Spelled in parts so that
this module is not itself a use.
"""

RECORD_NAME = "ROLLING_WORK_" + "LEDGER"
PATH_VARIABLE = "ONEX_LEDGER_" + "PATH"
