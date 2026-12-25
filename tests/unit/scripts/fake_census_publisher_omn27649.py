# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""A ``LANE_CENSUS_PYTHON`` that records the census publisher's calls (OMN-27649).

It stands in for the bus: ``publish_lab_fact_event.py`` is recorded and not run,
and every other script runs under the real interpreter.
"""

from __future__ import annotations

import stat
import sys
from pathlib import Path


def write_interpreter(directory: Path, *, calls: Path, produced: Path) -> str:
    """Write the shim; ``STUB_PRODUCE_RC`` in its environment is the publish result."""
    shim = directory / "census-python"
    shim.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$1" == */publish_lab_fact_event.py ]]; then\n'
        f'  echo "$* sasl_user=${{KAFKA_SASL_USERNAME:-}}" >> "{calls}"\n'
        '  while [[ $# -gt 1 && "$1" != --event ]]; do shift; done\n'
        f'  cat "$2" >> "{produced}"\n'
        '  exit "${STUB_PRODUCE_RC:-0}"\n'
        "fi\n"
        f'exec "{sys.executable}" "$@"\n'
    )
    shim.chmod(shim.stat().st_mode | stat.S_IEXEC)
    return str(shim)
