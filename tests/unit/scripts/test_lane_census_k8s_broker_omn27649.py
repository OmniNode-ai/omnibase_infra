# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""The lane census publishes to the declared Kubernetes bus lane (OMN-27649 AC21)."""

from __future__ import annotations

from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[3]
_SCRIPT = _REPO / "scripts" / "lane-census-check.sh"
_INSTALLER = _REPO / "deploy" / "lane-census" / "install-lane-census.sh"


@pytest.mark.parametrize("path", [_SCRIPT, _INSTALLER], ids=lambda p: p.name)
def test_census_names_no_docker_broker(path: Path) -> None:
    body = path.read_text()
    assert "omnibase-infra-redpanda" not in body
    assert "LANE_MEMORY_BROKER" not in body
    assert "docker exec" not in body


def test_required_delivery_fails_when_nothing_can_be_published(
    tmp_path: Path,
) -> None:
    import subprocess
    import sys

    event = tmp_path / "event.json"
    event.write_text('{"findings": []}')
    base = [
        sys.executable,
        str(_REPO / "scripts" / "ci" / "publish_lab_fact_event.py"),
        "--event",
        str(event),
        "--topic",
        "t",
        "--bus-overlay",
        str(tmp_path / "absent.yaml"),
    ]
    lenient = subprocess.run(base, capture_output=True, check=False, timeout=60)
    strict = subprocess.run(
        [*base, "--require-delivery"], capture_output=True, check=False, timeout=60
    )
    assert (lenient.returncode, strict.returncode) == (0, 1)


def test_a_refused_message_is_not_delivered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """flush() returns 0 for a refused message; the delivery report must count."""
    import importlib.util

    import confluent_kafka

    spec = importlib.util.spec_from_file_location(
        "omn27649_publisher",
        _REPO / "scripts" / "ci" / "publish_lab_fact_event.py",
    )
    assert spec is not None and spec.loader is not None
    publisher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(publisher)

    class _Refusing:
        def __init__(self, _config: object) -> None:
            self._report = None

        def produce(self, _topic: str, **kwargs: object) -> None:
            self._report = kwargs["on_delivery"]

        def flush(self, timeout: float) -> int:
            assert self._report is not None
            self._report("TOPIC_AUTHORIZATION_FAILED", None)
            return 0

    monkeypatch.setattr(confluent_kafka, "Producer", _Refusing)
    monkeypatch.delenv("KAFKA_BOOTSTRAP_SERVERS", raising=False)
    monkeypatch.delenv("KAFKA_SASL_USERNAME", raising=False)
    monkeypatch.delenv("KAFKA_SASL_PASSWORD", raising=False)
    event = tmp_path / "event.json"
    event.write_text('{"findings": []}')
    overlay = tmp_path / "lanes.yaml"
    overlay.write_text(
        "default: inmemory\nlanes:\n  dev:\n    broker: broker.invalid:19092\n"
        "    security_protocol: PLAINTEXT\n"
    )
    argv = ["--event", str(event), "--topic", "t", "--bus-overlay", str(overlay)]
    assert publisher.main([*argv, "--require-delivery"]) == 1
