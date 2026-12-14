# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Run TLC on the ledger bus append model and compare each outcome (OMN-20537).

Runs every ``formal/ledger_bus_append/cfg/*.cfg`` (or the stems named on the
command line), writes ``results/<stem>.out`` with the digest of the spec
(``model_sha256=``), the digest of the configuration (``cfg_sha256=``) and the
TLC exit code (``rc=``) at its end, and compares the outcome with
``expected_results.txt``. Exits 1 on any mismatch.

    TLA2TOOLS_JAR=/path/tla2tools.jar python3 -I tests/unit/formal/run_ledger_bus_append_model.py [stem ...]

Needs java; run it on a lab host. A finished run with nothing left to do is
not a deadlock, hence -deadlock.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[3] / "formal" / "ledger_bus_append"
INVARIANT = re.compile(r"^Error: Invariant (.*) is violated\.$", re.MULTILINE)
PROPERTY = re.compile(r"^Error: Temporal property (.*) was violated\.$", re.MULTILINE)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def outcome_of(out: str) -> str:
    """Classify a TLC output as pass, violated:<name> or error."""
    if "No error has been found" in out:
        return "pass"
    if "Temporal properties were violated" in out:
        return "violated:temporal"
    for pattern in (INVARIANT, PROPERTY):
        match = pattern.search(out)
        if match:
            return f"violated:{match.group(1)}"
    return "error"


def run_cfg(jar: str, cfg: Path) -> str:
    results = MODEL_DIR / "results"
    results.mkdir(exist_ok=True)
    meta = tempfile.mkdtemp()
    try:
        done = subprocess.run(
            [
                "java", "-XX:+UseParallelGC", "-cp", jar, "tlc2.TLC",
                "-config", f"cfg/{cfg.name}",
                "-workers", os.environ.get("TLC_WORKERS", "4"),
                "-deadlock", "-metadir", meta, "LedgerBusAppend.tla",
            ],
            cwd=MODEL_DIR, capture_output=True, text=True, timeout=3000, check=False,
        )  # fmt: skip
    finally:
        shutil.rmtree(meta, ignore_errors=True)
        for trace in MODEL_DIR.glob("LedgerBusAppend_TTrace_*"):
            trace.unlink()
    # TLC names the module files it unpacked under a temporary directory; those lines carry host paths.
    out = "".join(
        line
        for line in (done.stdout + done.stderr).splitlines(keepends=True)
        if not line.startswith("Parsing file ")
    )
    footer = (
        f"model_sha256={_sha(MODEL_DIR / 'LedgerBusAppend.tla')}\n"
        f"cfg_sha256={_sha(cfg)}\nrc={done.returncode}\n"
    )
    (results / f"{cfg.stem}.out").write_text(out + footer)
    return outcome_of(out)


def main(argv: list[str]) -> int:
    jar = os.environ.get("TLA2TOOLS_JAR")
    if not jar:
        sys.stderr.write("set TLA2TOOLS_JAR to tla2tools.jar\n")
        return 2
    expected = dict(
        line.split()
        for line in (MODEL_DIR / "expected_results.txt").read_text().splitlines()
        if line.strip()
    )
    cfgs = sorted((MODEL_DIR / "cfg").glob("*.cfg"))
    if argv:
        cfgs = [c for c in cfgs if c.stem in argv]
    status = 0
    for cfg in cfgs:
        got = run_cfg(jar, cfg)
        want = expected.get(cfg.stem, "none")
        verdict = "AS-EXPECTED" if got == want else "MISMATCH"
        status |= got != want
        sys.stdout.write(f"{cfg.stem} got={got} want={want} {verdict}\n")
    return status


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
