# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Offline grading tests for the C12 provider-catalogue producer (OMN-19195).

``tests/fixtures/omn19195/lane_healthy.json`` is the observer's output as
recorded by running the observer in the dev-201 onex-api container (omnimarket
0.4.312, the catalogue with the customer-only openai and anthropic rows) on
2026-10-13. Every other case here is that recording with ONE observation
broken, so each test says which property of the deployed subject the verdict turns on.

Beta criterion C12 no longer says "no Claude entry": operator ruling
2026-10-11T15:05:50Z lifted it (OMN-17353), so ``anthropic`` is an allowed
customer-only provider and nothing here asks for its absence.
Nothing here touches docker, the network or a lane.
"""

from __future__ import annotations

import copy
import json
import stat
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts.ci import c12_provider_catalogue_observe as observer
from scripts.ci import c12_provider_catalogue_probe as probe

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "omn19195"
REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = (
    REPO_ROOT / ".github" / "workflows" / "chain-canary-c12-provider-catalogue.yml"
)


def _healthy() -> dict[str, Any]:
    payload = json.loads((FIXTURES / "lane_healthy.json").read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    return payload


def _failed(record: probe.Record) -> set[str]:
    return {c.name for c in record.checks if not c.ok}


@pytest.mark.unit
def test_the_recorded_lab_reading_grades_pass() -> None:
    record = probe.grade(_healthy())
    assert record.verdict == "pass", record.failures
    assert record.exit_code == probe.EXIT_OK
    clauses = {c.clause for c in record.checks}
    assert clauses == {"parity", "no_house", "surface", "negative"}


@pytest.mark.unit
def test_the_recorded_catalogue_offers_anthropic_and_grades_it_like_openai() -> None:
    obs = _healthy()
    assert "anthropic" in obs["shipped"]["offered"]
    assert "anthropic" in obs["shipped"]["customer_only"]
    assert "anthropic" in probe.CUSTOMER_ONLY_PROVIDERS
    record = probe.grade(obs)
    names = {c.name for c in record.checks}
    assert "intake_accepts_anthropic" in names
    assert record.verdict == "pass", record.failures


def _with_openai_compatible(obs: dict[str, Any]) -> dict[str, Any]:
    """The recording, reshaped to the catalogue dev-201 shipped in image
    omnicloud-core:7f90d7f4-20261102T071628Z: omnimarket#4632 added the
    customer-only ``openai_compatible`` row (``mirrors_house_rung: false``), so
    it is offered, customer-only, accepted by the intake route, and backed by
    no house rung (OMN-21981)."""
    obs = copy.deepcopy(obs)
    shipped = obs["shipped"]
    shipped["offered"] = sorted({*shipped["offered"], "openai_compatible"})
    shipped["customer_only"] = sorted({*shipped["customer_only"], "openai_compatible"})
    obs["intake"]["openai_compatible"] = {"accepted": True}
    return obs


@pytest.mark.unit
def test_the_deployed_openai_compatible_row_is_a_declared_customer_only_provider() -> (
    None
):
    """Board publish run 41409937453 read c12 not ok on exactly this shape (its
    probe reading came from scheduled C12 run 41406642460):
    customer_only=['anthropic', 'openai', 'openai_compatible'] against a grader
    that declared only anthropic and openai (OMN-21981)."""
    record = probe.grade(_with_openai_compatible(_healthy()))
    assert record.verdict == "pass", record.failures
    assert record.exit_code == probe.EXIT_OK
    assert "intake_accepts_openai_compatible" in {c.name for c in record.checks}
    assert "openai_compatible" in probe.CUSTOMER_ONLY_PROVIDERS


@pytest.mark.unit
def test_the_pre_fix_declared_list_reproduces_the_board_red(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cause, pinned: graded with the list the probe declared before
    OMN-21981, the deployed shape fails on exactly the line C12 run 41406642460
    printed on dev-201."""
    monkeypatch.setattr(probe, "CUSTOMER_ONLY_PROVIDERS", ("anthropic", "openai"))
    record = probe.grade(_with_openai_compatible(_healthy()))
    assert record.verdict == "fail"
    assert _failed(record) == {"customer_only_exemptions_are_declared_here"}
    assert (
        "parity/customer_only_exemptions_are_declared_here: "
        "customer_only=['anthropic', 'openai', 'openai_compatible'] "
        "declared=['anthropic', 'openai']"
    ) in record.failures


@pytest.mark.unit
def test_openai_compatible_refused_by_the_intake_route_grades_fail() -> None:
    """The generated intake check really grades the row: an intake that does not
    accept openai_compatible fails the probe."""
    obs = _with_openai_compatible(_healthy())
    obs["intake"]["openai_compatible"] = {"accepted": False, "errors": []}
    record = probe.grade(obs)
    assert record.verdict == "fail"
    assert "intake_accepts_openai_compatible" in _failed(record)


@pytest.mark.unit
def test_openai_compatible_backed_by_a_house_rung_still_grades_fail() -> None:
    """Declaring it customer-only does not let a house rung back it."""
    obs = _with_openai_compatible(_healthy())
    obs["shipped"]["house_keyed_slugs"] = sorted(
        {*obs["shipped"]["house_keyed_slugs"], "openai_compatible"}
    )
    record = probe.grade(obs)
    assert record.verdict == "fail"
    assert "customer_only_has_no_house_rung" in _failed(record)


@pytest.mark.unit
@pytest.mark.live_contact("tests/ci/fixtures/omn17353_c12_dev201_observation.json")
def test_the_recorded_dev201_container_reading_grades_pass(
    recorded_response: dict[str, object],
) -> None:
    """The observer's output as the dev-201 onex-api container printed it
    (omnimarket 0.4.312, anthropic offered), graded by the probe."""
    observed = recorded_response["response"]
    assert isinstance(observed, dict)
    assert "anthropic" in observed["shipped"]["offered"]
    record = probe.grade(observed)
    assert record.verdict == "pass", record.failures
    assert record.exit_code == probe.EXIT_OK


@pytest.mark.unit
def test_neither_script_names_the_removed_claude_pattern() -> None:
    """The deployed catalogue module no longer exports FORBIDDEN_PROVIDER_PATTERN
    (omnimarket#3777); importing it is what made C12 exit 2 on 2026-10-12."""
    for path in (Path(observer.__file__), Path(probe.__file__)):
        text = path.read_text(encoding="utf-8")
        assert "FORBIDDEN_PROVIDER_PATTERN" not in text, path.name
        assert "forbidden_pattern" not in text, path.name


@pytest.mark.unit
def test_an_empty_observation_cannot_pass() -> None:
    """Every check reads ABSENT as a failure, never as a vacuous pass."""
    record = probe.grade({})
    assert record.verdict == "fail"
    assert record.exit_code == probe.EXIT_FINDINGS
    # No offered provider means no per-provider intake check is generated, but
    # every fixed check still exists and fails.
    assert all(not c.ok for c in record.checks)


def _set(path: tuple[str, ...], value: Any) -> Callable[[dict[str, Any]], None]:
    def mutate(obs: dict[str, Any]) -> None:
        cur = obs
        for key in path[:-1]:
            cur = cur[key]
        cur[path[-1]] = value

    return mutate


def _drop(path: tuple[str, ...]) -> Callable[[dict[str, Any]], None]:
    def mutate(obs: dict[str, Any]) -> None:
        cur = obs
        for key in path[:-1]:
            cur = cur[key]
        del cur[path[-1]]

    return mutate


BROKEN: list[tuple[str, Callable[[dict[str, Any]], None], str]] = [
    # parity
    ("empty catalogue", _set(("shipped", "offered"), []), "catalogue_non_empty"),
    (
        "no handler-backed rungs",
        _set(("shipped", "house_keyed_slugs"), []),
        "handler_backed_set_non_empty",
    ),
    (
        "unbacked row shipped",
        _set(
            ("shipped", "offered"),
            ["anthropic", "gemini", "glm", "mistral", "openai", "openrouter"],
        ),
        "declared_equals_handler_backed",
    ),
    (
        "a required provider missing from the offered set",
        _set(("shipped", "offered"), ["anthropic", "glm", "openai", "openrouter"]),
        "declared_equals_handler_backed",
    ),
    (
        "a malformed offered entry",
        _set(
            ("shipped", "offered"), ["anthropic", "gemini", 7, "openai", "openrouter"]
        ),
        "declared_equals_handler_backed",
    ),
    (
        "customer-only observation is not a list",
        _set(("shipped", "customer_only"), "anthropic"),
        "customer_only_exemptions_are_declared_here",
    ),
    (
        "a self-declared customer-only exemption the grader does not list",
        _set(("shipped", "customer_only"), ["anthropic", "mistral", "openai"]),
        "customer_only_exemptions_are_declared_here",
    ),
    (
        "a customer-only provider a house rung backs",
        _set(
            ("shipped", "house_keyed_slugs"),
            ["gemini", "glm", "openai", "openrouter", "vertex"],
        ),
        "customer_only_has_no_house_rung",
    ),
    (
        "anthropic backed by a house rung",
        _set(
            ("shipped", "house_keyed_slugs"),
            ["anthropic", "gemini", "glm", "openrouter", "typesafe", "vertex"],
        ),
        "customer_only_has_no_house_rung",
    ),
    (
        "the self-exemption derivation stopped biting",
        _set(
            ("negative", "customer_only_self_exemption", "customer_only"),
            ["anthropic", "openai"],
        ),
        "customer_only_self_exemption_detected",
    ),
    (
        "handler-backed provider missing",
        _set(("shipped", "not_offered"), ["gemini"]),
        "declared_equals_handler_backed",
    ),
    (
        "offered and declined at once",
        _set(("shipped", "not_offered"), ["gemini", "glm", "vertex"]),
        "offered_and_not_offered_disjoint",
    ),
    (
        "deployed parity function disagrees",
        _set(("shipped", "parity_gap", "missing_from_catalogue"), ["vertex"]),
        "deployed_parity_gap_clean",
    ),
    # no house entry
    (
        "a house finding",
        _set(
            ("shipped", "house_entry"),
            {"findings": [{"provider": "glm", "finding_class": "declared_house_ref"}]},
        ),
        "house_validator_zero_findings",
    ),
    (
        "the validator raised",
        _set(
            ("shipped", "house_entry"),
            {"raised": {"type": "HouseCatalogueError", "message": "x"}},
        ),
        "house_validator_zero_findings",
    ),
    # surface
    (
        "route bound to another model",
        _set(("route", "bound_to_catalogue_model"), False),
        "route_body_is_catalogue_model",
    ),
    (
        "the wrong route was read",
        _set(("route", "prefix"), "/v1/whoami"),
        "route_is_the_intake_route",
    ),
    (
        "intake refuses anthropic",
        _set(("intake", "anthropic"), {"accepted": False, "errors": []}),
        "intake_accepts_anthropic",
    ),
    (
        "intake refuses an offered provider",
        _set(("intake", "glm"), {"accepted": False, "errors": []}),
        "intake_accepts_glm",
    ),
    (
        "intake admits a declined provider",
        _set(("intake", "vertex"), {"accepted": True}),
        "intake_refuses_vertex",
    ),
    (
        "intake admits an unbacked provider",
        _set(("intake", "mistral"), {"accepted": True}),
        "intake_refuses_mistral",
    ),
    (
        "intake observation missing",
        _drop(("intake", "openrouter")),
        "intake_accepts_openrouter",
    ),
    # negative test: a checker that stopped biting
    (
        "parity check stops seeing an unbacked row",
        _set(("negative", "parity_unbacked", "unbacked_in_catalogue"), []),
        "unbacked_row_detected",
    ),
    (
        "parity check stops seeing a dropped row",
        _set(("negative", "parity_missing", "missing_from_catalogue"), []),
        "dropped_row_detected",
    ),
    (
        "laundered house ref passes",
        _set(("negative", "house_declared_ref", "findings"), []),
        "house_declared_ref_detected",
    ),
    (
        "house ref injection not constructible",
        _set(("negative", "house_declared_ref"), {"not_constructible": True}),
        "house_declared_ref_detected",
    ),
    (
        "rung collision passes",
        _set(("negative", "house_rung_collision", "findings"), []),
        "house_rung_collision_detected",
    ),
    (
        "un-registerable provider passes",
        _set(("negative", "no_registerable_key", "findings"), []),
        "no_registerable_key_detected",
    ),
    (
        "renamed finding class",
        _set(
            ("negative", "no_registerable_key", "findings"),
            [{"provider": "c12probe", "finding_class": "something_else"}],
        ),
        "no_registerable_key_detected",
    ),
    (
        "empty rung set passes vacuously",
        _set(("negative", "empty_rungs_fail_closed"), {"findings": []}),
        "empty_rungs_fail_closed",
    ),
]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("label", "mutate", "check"), BROKEN, ids=[b[0] for b in BROKEN]
)
def test_each_broken_observation_grades_fail_naming_its_check(
    label: str, mutate: Callable[[dict[str, Any]], None], check: str
) -> None:
    obs = copy.deepcopy(_healthy())
    mutate(obs)
    record = probe.grade(obs)
    assert record.verdict == "fail", label
    assert record.exit_code == probe.EXIT_FINDINGS
    assert check in _failed(record), (label, record.failures)


@pytest.mark.unit
def test_the_finding_classes_are_declared_in_the_grader_not_read_back() -> None:
    """A renamed class in the deployed validator must red, not grade itself."""
    obs = copy.deepcopy(_healthy())
    obs["finding_classes"] = dict.fromkeys(obs["finding_classes"], "renamed")
    for key in ("house_declared_ref", "house_rung_collision", "no_registerable_key"):
        for finding in obs["negative"][key]["findings"]:
            finding["finding_class"] = "renamed"
    record = probe.grade(obs)
    assert {
        "house_declared_ref_detected",
        "house_rung_collision_detected",
        "no_registerable_key_detected",
    } <= _failed(record)


@pytest.mark.unit
def test_grader_and_observer_constants_agree() -> None:
    assert probe.UNBACKED_PROVIDER == observer.UNBACKED_PROVIDER
    assert probe.SYNTHETIC_TOKEN_PROVIDER == observer.SYNTHETIC_TOKEN_PROVIDER
    assert probe.ROUTE_PREFIX == observer.ROUTE_PREFIX
    assert Path(observer.__file__).resolve() == probe.OBSERVER


@pytest.mark.unit
def test_an_observer_error_is_could_not_run_not_a_verdict() -> None:
    with pytest.raises(probe.ProbeInputError):
        probe.parse_observer_output(
            '{"error": {"type": "ImportError", "message": "x"}}\n'
        )
    with pytest.raises(probe.ProbeInputError):
        probe.parse_observer_output("")
    with pytest.raises(probe.ProbeInputError):
        probe.parse_observer_output("Traceback (most recent call last):\n")


def _fake_docker(tmp_path: Path, body: str) -> str:
    script = tmp_path / "docker"
    script.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return str(script)


@pytest.mark.unit
def test_an_unreachable_container_cannot_produce_a_pass(tmp_path: Path) -> None:
    docker = _fake_docker(
        tmp_path, 'echo "error: no such object: omninode-runtime" >&2; exit 1'
    )
    record_path = tmp_path / "c12.json"
    rc = probe.main(["--docker-bin", docker, "--record", str(record_path)])
    assert rc == probe.EXIT_INPUT
    assert not record_path.exists()


@pytest.mark.unit
def test_a_stopped_container_cannot_produce_a_pass(tmp_path: Path) -> None:
    docker = _fake_docker(tmp_path, 'echo "img|exited|2026-09-22T00:00:00Z"')
    assert probe.main(["--docker-bin", docker]) == probe.EXIT_INPUT


@pytest.mark.unit
def test_the_live_path_grades_what_the_container_printed(tmp_path: Path) -> None:
    """The docker argv is pinned and the exec's stdout is what gets graded."""
    healthy = json.dumps(_healthy())
    argv_log = tmp_path / "argv.log"
    docker = _fake_docker(
        tmp_path,
        f'echo "$@" >> "{argv_log}"\n'
        'if [ "$1" = inspect ]; then echo "onex-lab/omnicloud-core:x|running|t"; exit 0; fi\n'
        "cat > /dev/null\n"
        f"cat <<'JSON'\n{healthy}\nJSON",
    )
    record_path = tmp_path / "c12.json"
    rc = probe.main(["--docker-bin", docker, "--record", str(record_path)])
    assert rc == probe.EXIT_OK
    calls = argv_log.read_text(encoding="utf-8").splitlines()
    assert calls[1] == "exec -i -u omniinfra omninode-runtime python - /app"
    written = json.loads(record_path.read_text(encoding="utf-8"))
    assert written["criterion"] == "C12"
    assert written["verdict"] == "pass"
    assert written["target"]["image"] == "onex-lab/omnicloud-core:x"
    assert written["as_of"].endswith("Z")


@pytest.mark.unit
def test_replay_round_trips_through_main(tmp_path: Path) -> None:
    record_path = tmp_path / "c12.json"
    summary_path = tmp_path / "summary.md"
    rc = probe.main(
        [
            "--replay",
            str(FIXTURES / "lane_healthy.json"),
            "--record",
            str(record_path),
            "--summary",
            str(summary_path),
        ]
    )
    assert rc == probe.EXIT_OK
    assert "**Verdict: `pass`**" in summary_path.read_text(encoding="utf-8")


@pytest.mark.unit
def test_the_workflow_cannot_soften_its_verdict() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "continue-on-error" not in text
    assert "|| true" not in text
    # OMN-19894: beside the resolved lane's docker daemon, as that lane's
    # overlay entry declares it; never a host label written here.
    assert "fromJSON(needs.resolve-lane.outputs.docker_runs_on)" in text
    assert "host-201" not in text
    # No pull_request trigger: a path-scoped PR job sits in neither required
    # surface and the advisory-job gate refuses it (the C11 finding).
    triggers = yaml.safe_load(text)[True]  # PyYAML reads the bare `on` key as True
    assert set(triggers) == {"schedule", "workflow_dispatch"}
    assert "scripts/ci/c12_provider_catalogue_probe.py" in text
    assert 'exit "${status}"' in text


@pytest.mark.unit
def test_the_observer_is_standard_library_plus_the_subject() -> None:
    """The observer runs in a foreign interpreter; it may import only the
    standard library and the deployed subject it is reading."""
    import ast

    tree = ast.parse(Path(observer.__file__).read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
    # ``yaml`` is the subject's own dependency: the deployed runtime carries it.
    allowed_subject = {"omnimarket", "yaml"}
    stdlib = set(getattr(__import__("sys"), "stdlib_module_names", ()))
    assert roots - stdlib - allowed_subject == set(), roots


@pytest.mark.unit
def test_the_probe_is_standard_library_only() -> None:
    import ast

    tree = ast.parse(Path(probe.__file__).read_text(encoding="utf-8"))
    stdlib = set(getattr(__import__("sys"), "stdlib_module_names", ()))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                assert a.name.split(".")[0] in stdlib, a.name
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            assert node.module.split(".")[0] in stdlib | {"__future__"}, node.module


def _with_reflection(obs: dict[str, Any]) -> dict[str, Any]:
    """The recording reshaped to the catalogue omnimarket now ships: a
    customer-only ``reflection`` row (``mirrors_house_rung: false``) the
    operator added on 2026-11-13, accepted by intake, backed by no house rung."""
    obs = copy.deepcopy(obs)
    shipped = obs["shipped"]
    shipped["offered"] = sorted({*shipped["offered"], "reflection"})
    shipped["customer_only"] = sorted({*shipped["customer_only"], "reflection"})
    obs["intake"]["reflection"] = {"accepted": True}
    return obs


@pytest.mark.unit
def test_the_reflection_row_is_a_declared_customer_only_provider() -> None:
    record = probe.grade(_with_reflection(_healthy()))
    assert record.verdict == "pass", record.failures
    assert "intake_accepts_reflection" in {c.name for c in record.checks}
    assert "reflection" in probe.CUSTOMER_ONLY_PROVIDERS


@pytest.mark.unit
def test_an_undeclared_reflection_exemption_still_grades_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Negative control: without the declaration the same reading is RED on the
    exemption clause, so declaring the provider is what turns it green."""
    monkeypatch.setattr(
        probe, "CUSTOMER_ONLY_PROVIDERS", ("anthropic", "openai", "openai_compatible")
    )
    record = probe.grade(_with_reflection(_healthy()))
    assert record.verdict == "fail"
    assert _failed(record) == {"customer_only_exemptions_are_declared_here"}


@pytest.mark.unit
def test_a_house_rung_behind_reflection_still_grades_fail() -> None:
    obs = _with_reflection(_healthy())
    obs["shipped"]["house_keyed_slugs"] = sorted(
        {*obs["shipped"]["house_keyed_slugs"], "reflection"}
    )
    record = probe.grade(obs)
    assert record.verdict == "fail"
    assert "customer_only_has_no_house_rung" in _failed(record)


@pytest.mark.unit
def test_an_undeclared_customer_only_provider_still_grades_fail() -> None:
    """The declared list is not a wildcard: a customer-only row the grader does
    not name is RED."""
    obs = _with_reflection(_healthy())
    obs["shipped"]["offered"] = sorted({*obs["shipped"]["offered"], "zzz-unlisted"})
    obs["shipped"]["customer_only"] = sorted(
        {*obs["shipped"]["customer_only"], "zzz-unlisted"}
    )
    obs["intake"]["zzz-unlisted"] = {"accepted": True}
    record = probe.grade(obs)
    assert record.verdict == "fail"
    assert "customer_only_exemptions_are_declared_here" in _failed(record)


_CONTRACT = """\
http_routes:
  - {operation: create, method: POST, path: "%s"}
  - {operation: list, method: GET, path: "%s"}
"""
_HANDLER = """\
from c12_fake_models import %s as Body


def create(raw):
    return Body.model_validate_json(raw)
"""


def _mount_package(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    route: str,
    body_model: str,
) -> Path:
    """A package directory shaped like the deployed omnimarket's runtime mount:
    the node's contract and create handler, plus the models the handler imports."""
    pkg = tmp_path / "omnimarket"
    node = pkg / "nodes" / "node_inference_credentials"
    (node / "handlers").mkdir(parents=True)
    (node / "contract.yaml").write_text(_CONTRACT % (route, route), encoding="utf-8")
    (node / "handlers" / "handler_inference_credentials.py").write_text(
        _HANDLER % body_model, encoding="utf-8"
    )
    models = tmp_path / "mods"
    models.mkdir()
    (models / "c12_fake_models.py").write_text(
        "class CatalogueModel: ...\n\nclass OtherModel: ...\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(models))
    return pkg


@pytest.mark.unit
def test_the_observer_reads_the_runtime_mount_route_and_its_body_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg = _mount_package(
        tmp_path,
        monkeypatch,
        route=observer.ROUTE_PREFIX,
        body_model="CatalogueModel",
    )
    path, models = observer._create_route_and_models(pkg)
    assert path == observer.ROUTE_PREFIX
    assert [m.__name__ for m in models] == ["CatalogueModel"]


@pytest.mark.unit
def test_a_handler_validating_another_model_is_not_bound_to_the_catalogue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Negative control for ``route_body_is_catalogue_model``: the observer's
    reading of a handler that validates a different class reports that class,
    and the grader fails the clause on it."""
    pkg = _mount_package(
        tmp_path, monkeypatch, route=observer.ROUTE_PREFIX, body_model="OtherModel"
    )
    _, models = observer._create_route_and_models(pkg)
    assert [m.__name__ for m in models] == ["OtherModel"]
    obs = _healthy()
    obs["route"]["bound_to_catalogue_model"] = False
    assert "route_body_is_catalogue_model" in _failed(probe.grade(obs))


@pytest.mark.unit
def test_a_mount_declaring_another_create_path_fails_the_route_clause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg = _mount_package(
        tmp_path, monkeypatch, route="/v1/elsewhere", body_model="CatalogueModel"
    )
    path, _ = observer._create_route_and_models(pkg)
    assert path == "/v1/elsewhere"
    obs = _healthy()
    obs["route"]["prefix"] = path
    assert "route_is_the_intake_route" in _failed(probe.grade(obs))


@pytest.mark.unit
def test_the_workflow_resolves_a_lane_by_the_runtime_not_the_removed_gateway() -> None:
    text = (
        Path(__file__).resolve().parents[2]
        / ".github/workflows/chain-canary-c12-provider-catalogue.yml"
    ).read_text(encoding="utf-8")
    assert "require: ingress_url docker_runs_on" in text
    assert "gateway_url" not in text.replace("port 8090", "")
    assert "default: 'omninode-runtime'" in text
    assert probe.DEFAULT_CONTAINER == "omninode-runtime"


def _with_listed_growth(obs: dict[str, Any], names: list[str]) -> dict[str, Any]:
    """The recording reshaped to a catalogue that grew by rows the shipped
    models.dev list generates (omnimarket 1cf685fcdb): each is offered,
    customer-only, accepted by intake, and backed by no house rung."""
    obs = copy.deepcopy(obs)
    shipped = obs["shipped"]
    shipped["offered"] = sorted({*shipped["offered"], *names})
    shipped["customer_only"] = sorted({*shipped["customer_only"], *names})
    for name in names:
        obs["intake"][name] = {"accepted": True}
    return obs


@pytest.mark.unit
def test_catalogue_growth_from_the_shipped_list_grades_pass() -> None:
    """OMN-19195: the exemption for a row the shipped catalogue module's own
    list generates is derived from that list, not hand-declared here."""
    names = ["zzz-listed-a", "zzz-listed-b"]
    obs = _with_listed_growth(_healthy(), names)
    obs["shipped"]["catalogue_list"] = sorted(names)
    record = probe.grade(obs)
    assert record.verdict == "pass", record.failures


@pytest.mark.unit
def test_catalogue_growth_the_list_does_not_name_grades_fail() -> None:
    """A row that exempts itself with ``mirrors_house_rung: false`` while the
    shipped list does not name it stays RED: the row's own claim is no authority."""
    obs = _with_listed_growth(_healthy(), ["zzz-listed-a", "zzz-self-exempt"])
    obs["shipped"]["catalogue_list"] = ["zzz-listed-a"]
    record = probe.grade(obs)
    assert record.verdict == "fail"
    assert _failed(record) == {"customer_only_exemptions_are_declared_here"}


@pytest.mark.unit
def test_growth_with_no_catalogue_list_reading_grades_fail() -> None:
    obs = _with_listed_growth(_healthy(), ["zzz-listed-a"])
    obs["shipped"].pop("catalogue_list", None)
    record = probe.grade(obs)
    assert record.verdict == "fail"
    assert "customer_only_exemptions_are_declared_here" in _failed(record)


@pytest.mark.unit
def test_the_observer_reports_the_shipped_list_independent_of_row_claims() -> None:
    src = Path(observer.__file__).read_text(encoding="utf-8")
    assert "load_byok_catalog_providers" in src
    assert '"catalogue_list"' in src


def _with_turned_off_row(obs: dict[str, Any], name: str) -> dict[str, Any]:
    """The recording reshaped to a catalogue holding a provider the shipped feature
    flags keep off (hopscotch, OMN-26688): its backends row declares
    ``mirrors_house_rung: false`` so it reads customer-only, but the catalogue
    neither lists nor offers it and intake refuses it."""
    obs = copy.deepcopy(obs)
    shipped = obs["shipped"]
    shipped["customer_only"] = sorted({*shipped["customer_only"], name})
    shipped["turned_off"] = [name]
    obs["intake"][name] = {"accepted": False}
    return obs


@pytest.mark.unit
def test_a_customer_only_row_the_shipped_flags_keep_off_grades_pass() -> None:
    """OMN-21981: scheduled C12 run 49301521547 failed
    parity/customer_only_exemptions_are_declared_here on hopscotch, a customer-only
    row the deployed feature flags keep off (neither listed nor offered). The set
    of turned-off providers is read from the shipped flags in code, never from a
    row's own claim."""
    record = probe.grade(_with_turned_off_row(_healthy(), "zzz-flagged-off"))
    assert record.verdict == "pass", record.failures


@pytest.mark.unit
def test_a_customer_only_row_that_is_not_turned_off_still_grades_fail() -> None:
    """A row that is customer-only, unlisted, not offered and not turned off by the
    shipped flags stays RED: its own ``mirrors_house_rung`` claim is no authority."""
    obs = _with_turned_off_row(_healthy(), "zzz-flagged-off")
    obs["shipped"]["turned_off"] = []
    record = probe.grade(obs)
    assert record.verdict == "fail"
    assert _failed(record) == {"customer_only_exemptions_are_declared_here"}


@pytest.mark.unit
def test_a_turned_off_provider_backed_by_a_house_rung_still_grades_fail() -> None:
    obs = _with_turned_off_row(_healthy(), "zzz-flagged-off")
    obs["shipped"]["house_keyed_slugs"] = sorted(
        {*obs["shipped"]["house_keyed_slugs"], "zzz-flagged-off"}
    )
    record = probe.grade(obs)
    assert "customer_only_has_no_house_rung" in _failed(record)


@pytest.mark.unit
def test_the_observer_reports_the_providers_the_shipped_flags_turn_off() -> None:
    src = Path(observer.__file__).read_text(encoding="utf-8")
    assert '"turned_off"' in src
    assert "byok.provider_turned_off" in src
