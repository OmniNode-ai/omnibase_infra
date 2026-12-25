# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Write a release block where the target repository's docs policy accepts it.

OMN-17427: the release train wrote ``CHANGELOG.md`` for every repository.
omnibase_core deleted its root changelog under the README-only documentation
policy, so every core release PR was born red on ``kb-doc-gate``, the
``Root README only documentation gate`` hook and ``CI Summary``.

The owner of "does this repo take a changelog" is the repo's own
``.readme-only-docs.yaml``, the file the ``readme-only-docs`` validator reads. A
repo that lists ``CHANGELOG.md`` under ``exceptions``, or that has no policy file
and still carries a root ``CHANGELOG.md``, keeps the historical ``CHANGELOG.md``
prepend. A repo with no policy file and no root ``CHANGELOG.md`` deleted its
changelog under a prose-removal rule that has no policy file to read (omnimarket
and omniclaude, OMN-25958: the 0.4.324 cut re-created ``CHANGELOG.md`` on dev and
the prose-removal test refused it), so nothing is written to the tree: the block
travels in the result, for the release pull request's body. One exception: a repo
whose own release-cut gate admits a cut only with ``CHANGELOG.md`` in its diff
(omnimarket's ticket-contract prerequisite, OMN-26500) gets the entry staged in
``CHANGELOG.md``, because a cut without it is an empty diff that the gate refuses;
that repo's post-release bump removes the file again. A README-only repo gets the block in root
``README.md`` above its newest release section, a root ``CHANGELOG.md`` removed,
and, where it carries its release-cut contract and identity test (omnibase_core),
the pinned test and ``dod_evidence`` item every accepted README-shaped cut has
carried: the DoD release-cut exemption reads a root ``CHANGELOG.md`` diff, so a
README-shaped cut is judged as an ordinary change and needs its own evidence.

The handler refuses, rather than guessing, on an unparseable policy file, a missing
README, a block in another shape, or a contract that does not end in its
``dod_evidence`` list.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Final

import yaml

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.models.model_parsed_release_entry import (
    ModelParsedReleaseEntry,
)
from omnibase_infra.models.model_release_notes_apply_request import (
    ModelReleaseNotesApplyRequest,
)
from omnibase_infra.models.model_release_notes_apply_result import (
    ModelReleaseNotesApplyResult,
)

README_ONLY_DOCS_FILE: Final = ".readme-only-docs.yaml"
_CHANGELOG_PATH: Final = "CHANGELOG.md"
RELEASE_PR_BODY_TARGET: Final = "release-pr-body"
_README_PATH: Final = "README.md"
_RELEASE_CONTRACT_PATH: Final = "contracts/OMN-18595.yaml"
_RELEASE_IDENTITY_TEST_PATH: Final = "tests/ci/test_release_cut_identity_omn18595.py"
# The repo's own release-cut gate decides whether a cut must carry CHANGELOG.md, so the
# train reads that gate from the checkout and keeps no key of its own (OMN-26500).
_RELEASE_CUT_GATE_PATH: Final = (
    "src/omnimarket/nodes/node_ticket_contract_prerequisite_effect/handlers/"
    "handler_ticket_contract_prerequisite.py"
)
_RELEASE_CUT_PATHS_NAME: Final = "_RELEASE_CUT_PATHS"
# A repo declares itself changelog-free by listing CHANGELOG.md in the REMOVED_PROSE
# tuple of its removed-prose test (OMN-17427, OMN-25958).
_REMOVED_PROSE_TEST_PATH: Final = "tests/ci/test_repository_prose_removed_omn17427.py"
_REMOVED_PROSE_NAME: Final = "REMOVED_PROSE"
_ENTRY_HEADING: Final[re.Pattern[str]] = re.compile(
    r"^## v(\d+\.\d+\.\d+) \((\d{4}-\d{2}-\d{2})\)$"
)
_INCLUDED_SINCE: Final = "### Included Since "
_ENTRY_SINCE: Final[re.Pattern[str]] = re.compile(rf"^{_INCLUDED_SINCE}(.+)$")
_REPOSITORY_NAME: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_.-]+")
_ENTRY_PR_NUMBER: Final[re.Pattern[str]] = re.compile(r"\(#\d+\)$")
_FENCE: Final[re.Pattern[str]] = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_PY_LINE_LIMIT: Final = 88


def _filter_public_release_subjects(entry: str, vocabulary_file: str | None) -> str:
    """Omit private slugs and lab host names from new public subjects.

    ``private_repo_names`` are literals; ``host_nicknames`` are regex fragments, as
    the hygiene gate reads them (OMN-18595).
    """
    if not vocabulary_file:
        msg = "public release notes require a hygiene vocabulary file"
        raise ValueError(msg)
    try:
        vocabulary = yaml.safe_load(Path(vocabulary_file).read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        msg = "release hygiene vocabulary is not valid YAML"
        raise ValueError(msg) from exc
    names = (
        vocabulary.get("private_repo_names") if isinstance(vocabulary, dict) else None
    )
    if (
        not isinstance(names, list)
        or not names
        or not all(
            isinstance(name, str) and _REPOSITORY_NAME.fullmatch(name) for name in names
        )
    ):
        msg = "release hygiene vocabulary requires a nonempty private_repo_names list"
        raise ValueError(msg)

    host_nicknames = (
        vocabulary.get("host_nicknames") if isinstance(vocabulary, dict) else None
    )
    if (
        not isinstance(host_nicknames, list)
        or not host_nicknames
        or not all(isinstance(nick, str) and nick.strip() for nick in host_nicknames)
    ):
        msg = "release hygiene vocabulary requires a nonempty host_nicknames list"
        raise ValueError(msg)
    try:
        compiled_nicks = [re.compile(nick, re.I) for nick in host_nicknames]
    except re.error as exc:
        msg = "release hygiene vocabulary host_nicknames contain invalid regex"
        raise ValueError(msg) from exc

    # Keep the same token boundaries as the hygiene check. A longer name that
    # shares a prefix must be substituted before a shorter matching name.
    alternatives = "|".join(
        re.escape(name) for name in sorted(names, key=len, reverse=True)
    )
    pattern = re.compile(rf"(?<![a-z0-9_-])(?:{alternatives})(?![a-z0-9_-])", re.I)
    header, marker, included = entry.partition(f"\n{_INCLUDED_SINCE}")
    since, newline, subjects = included.partition("\n")
    subjects = pattern.sub("…", subjects)
    for nick_pattern in compiled_nicks:
        subjects = nick_pattern.sub("…", subjects)
    return header + marker + since + newline + subjects


def release_cut_gate_needs_changelog(clone: Path) -> bool:
    """Whether the repo's release-cut gate lists ``CHANGELOG.md`` among its cut paths.

    The gate admits a release cut only while ``CHANGELOG.md`` is in the cut's diff
    and the diff stays inside the listed paths. A checkout with no gate file, a gate
    that does not parse, or a gate that does not list ``CHANGELOG.md`` answers
    ``False``: the repo has no such gate.
    """
    gate = clone / _RELEASE_CUT_GATE_PATH
    try:
        tree = ast.parse(gate.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeError):
        return False
    return any(
        isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == _RELEASE_CUT_PATHS_NAME
            for target in node.targets
        )
        and any(
            isinstance(leaf, ast.Constant) and leaf.value == _CHANGELOG_PATH
            for leaf in ast.walk(node.value)
        )
        for node in ast.walk(tree)
    )


def repo_is_changelog_free(clone: Path) -> bool:
    """Whether the repo's removed-prose test lists ``CHANGELOG.md`` as removed prose.

    That list is the repo's declared policy (OMN-25958): the file must not exist on
    its default branch, so no cut writes it, whatever the release-cut gate lists and
    whether or not a stale copy is present. A missing or unparseable test answers
    ``False``.
    """
    try:
        tree = ast.parse((clone / _REMOVED_PROSE_TEST_PATH).read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeError):
        return False
    return any(
        isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == _REMOVED_PROSE_NAME
            for target in node.targets
        )
        and any(
            isinstance(leaf, ast.Constant) and leaf.value == _CHANGELOG_PATH
            for leaf in ast.walk(node.value)
        )
        for node in ast.walk(tree)
    )


def release_notes_target(clone: Path) -> str:
    """Where this repo's release notes live: ``CHANGELOG.md``, ``README.md`` or the PR.

    A repo that carries ``.readme-only-docs.yaml`` and does not list
    ``CHANGELOG.md`` among its ``exceptions`` refuses a root changelog, so its
    notes go in the root README. A repo with no policy file keeps the changelog
    only while it still has one: no root ``CHANGELOG.md`` means the repo removed
    it, and a cut must not bring it back onto the default branch, so the notes
    go in the release pull request's body (``RELEASE_PR_BODY_TARGET``), unless the
    repo's own release-cut gate needs ``CHANGELOG.md`` in the cut
    (``release_cut_gate_needs_changelog``): then the cut carries it and the repo's
    post-release bump removes it. A repo whose removed-prose test lists
    ``CHANGELOG.md`` (``repo_is_changelog_free``) never gets one: that outranks the
    gate and a stale file (OMN-25958). No train-side key: a second copy of the answer
    would drift from the gate that actually decides.
    """
    config = clone / README_ONLY_DOCS_FILE
    changelog_free = repo_is_changelog_free(clone)
    if not config.is_file():
        if changelog_free:
            return RELEASE_PR_BODY_TARGET
        if (clone / _CHANGELOG_PATH).is_file() or release_cut_gate_needs_changelog(
            clone
        ):
            return _CHANGELOG_PATH
        return RELEASE_PR_BODY_TARGET
    try:
        loaded = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        msg = f"{README_ONLY_DOCS_FILE} does not parse: {exc}"
        raise ValueError(msg) from exc
    exceptions = loaded.get("exceptions", []) if isinstance(loaded, dict) else []
    allowed = {
        item.get("path")
        for item in exceptions
        if isinstance(item, dict) and isinstance(item.get("path"), str)
    }
    if _CHANGELOG_PATH in allowed and not changelog_free:
        return _CHANGELOG_PATH
    return _README_PATH


def parse_release_entry(entry: str) -> ModelParsedReleaseEntry:
    """Read the block ``render_changelog_entry`` wrote; refuse any other shape."""
    lines = entry.strip("\n").splitlines()
    heading = _ENTRY_HEADING.fullmatch(lines[0]) if lines else None
    if heading is None:
        msg = "release entry must start with '## v<version> (<date>)'"
        raise ValueError(msg)
    since = ""
    subjects: list[str] = []
    in_included = False
    for line in lines[1:]:
        found = _ENTRY_SINCE.fullmatch(line)
        if found is not None:
            since, in_included = found.group(1), True
        elif in_included and line.startswith("- "):
            subjects.append(line[2:])
    if not since:
        msg = "release entry has no '### Included Since' section"
        raise ValueError(msg)
    return ModelParsedReleaseEntry(
        version=heading.group(1),
        date=heading.group(2),
        since=since,
        subjects=tuple(subjects),
    )


def _release_sections(text: str) -> list[tuple[tuple[int, ...], int]]:
    """Read release headings outside Markdown fences, retaining character offsets."""
    sections: list[tuple[tuple[int, ...], int]] = []
    fence = ""
    offset = 0
    for line in text.splitlines(keepends=True):
        stripped = line.rstrip("\r\n")
        marker = _FENCE.fullmatch(stripped)
        if marker is not None:
            run, suffix = marker.groups()
            if not fence:
                fence = run
            elif run[0] == fence[0] and len(run) >= len(fence) and not suffix.strip():
                fence = ""
        elif not fence and (heading := _ENTRY_HEADING.fullmatch(stripped)):
            sections.append((tuple(map(int, heading.group(1).split("."))), offset))
        offset += len(line)
    return sections


def _insert_entry_in_readme(readme: str, entry: str) -> str:
    """Put the block above the newest existing release section, else at the end."""
    block = entry.rstrip("\n") + "\n"
    sections = _release_sections(readme)
    if not sections:
        return readme.rstrip("\n") + "\n\n" + block
    _, offset = max(sections, key=lambda section: section[0])
    return readme[:offset] + block + "\n" + readme[offset:]


def _refuse_duplicate_release(text: str, parsed: ModelParsedReleaseEntry) -> None:
    version = tuple(map(int, parsed.version.split(".")))
    if any(existing == version for existing, _ in _release_sections(text)):
        msg = f"release {parsed.version} already has notes"
        raise ValueError(msg)


def _validate_companions(
    contract_text: str, test_text: str, parsed: ModelParsedReleaseEntry
) -> None:
    """Validate YAML structure and duplicate identities before any file is changed."""
    try:
        contract = yaml.compose(contract_text, Loader=yaml.SafeLoader)
        explicit_end = any(
            isinstance(event, yaml.DocumentEndEvent) and event.explicit
            for event in yaml.parse(contract_text, Loader=yaml.SafeLoader)
        )
    except yaml.YAMLError as exc:
        msg = f"{_RELEASE_CONTRACT_PATH} does not parse: {exc}"
        raise ValueError(msg) from exc
    if explicit_end or not isinstance(contract, yaml.MappingNode) or not contract.value:
        msg = f"{_RELEASE_CONTRACT_PATH} does not end with its dod_evidence list"
        raise ValueError(msg)
    key, value = contract.value[-1]
    if not (
        isinstance(key, yaml.ScalarNode)
        and key.value == "dod_evidence"
        and isinstance(value, yaml.SequenceNode)
        and not value.flow_style
        and value.start_mark.column == 2
    ):
        msg = f"{_RELEASE_CONTRACT_PATH} does not end with its dod_evidence list"
        raise ValueError(msg)
    item_id = f"dod-omn18595-ac1-release-{parsed.version.replace('.', '-')}-notes"
    for item in value.value:
        if isinstance(item, yaml.MappingNode) and any(
            isinstance(k, yaml.ScalarNode)
            and k.value == "id"
            and isinstance(v, yaml.ScalarNode)
            and v.value == item_id
            for k, v in item.value
        ):
            msg = f"release {parsed.version} already has dod_evidence"
            raise ValueError(msg)
    function = f"test_release_changelog_retains_version_{parsed.version.replace('.', '_')}_in_root_readme"
    if re.search(rf"^def {re.escape(function)}\(", test_text, flags=re.MULTILINE):
        msg = f"release {parsed.version} already has an identity test"
        raise ValueError(msg)


def _identity_test_source(parsed: ModelParsedReleaseEntry) -> str:
    slug = parsed.version.replace(".", "_")
    lines = [
        "",
        "",
        f"def test_release_changelog_retains_version_{slug}_in_root_readme() -> None:",
        f'    """Keep the {parsed.version} cut\'s public notes in root README, not a changelog."""',
        '    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")',
        f'    assert "## v{parsed.version} ({parsed.date})" in readme',
        f'    assert "### Included Since {parsed.since}" in readme',
    ]
    if parsed.subjects:
        literal = json.dumps(f"- {parsed.subjects[0]}", ensure_ascii=False)
        single = f"    assert {literal} in readme"
        inner = f"        {literal} in readme"
        if len(single) <= _PY_LINE_LIMIT:
            lines.append(single)
        elif len(inner) <= _PY_LINE_LIMIT:
            lines += ["    assert (", inner, "    )"]
        else:
            lines += [
                "    assert (",
                f"        {literal}",
                "        in readme",
                "    )",
            ]
    lines.append('    assert not (REPO_ROOT / "CHANGELOG.md").exists()')
    return "\n".join(lines) + "\n"


def _fold_command(command: str, width: int = 90) -> list[str]:
    """Fold a one-line command the way the repository yamlfmt hook folds a ``>-``
    block scalar (google/yamlfmt, ``max_line_length: 100``, content at indent 10):
    a row keeps taking words while the row already built is at most ``width``
    characters (OMN-25638). Any other fold is re-folded by the hook and leaves the
    release pull request red."""
    rows: list[str] = []
    for word in command.split(" "):
        if rows and len(rows[-1]) <= width:
            rows[-1] += " " + word
        else:
            rows.append(word)
    return rows


def _contract_item_source(parsed: ModelParsedReleaseEntry, repo_name: str) -> str:
    slug = parsed.version.replace(".", "-")
    checks = [
        f'assert "## v{parsed.version} ({parsed.date})" in notes',
        f'assert "### Included Since {parsed.since}" in notes',
    ]
    pins = [
        f'"{found.group(0)}" in notes'
        for subject in (parsed.subjects[:1] + parsed.subjects[-1:])
        if (found := _ENTRY_PR_NUMBER.search(subject)) is not None
    ]
    if pins:
        checks.append("assert " + " and ".join(dict.fromkeys(pins)))
    body = "; ".join(
        ["from pathlib import Path", 'notes = Path("README.md").read_text()']
        + ['assert not Path("CHANGELOG.md").exists()']
        + checks
    )
    return (
        f"  - id: dod-omn18595-ac1-release-{slug}-notes\n"
        "    description: The release tree passes the documentation policy and retains this release's notes in\n"
        "      root README.\n"
        "    source: manual\n"
        "    binds_ac: [AC1]\n"
        "    checks:\n"
        "      - check_type: test_passes\n"
        f"        check_value: uv run pytest {_RELEASE_IDENTITY_TEST_PATH} -q -k changelog\n"
        f"        cwd: ${{OMNI_HOME}}/{repo_name}\n"
        "      - check_type: command\n"
        "        check_value: >-\n"
        + "".join(
            f"          {row}\n"
            for row in _fold_command(f"uv run --locked python -c '{body}'")
        )
        + f"        cwd: ${{OMNI_HOME}}/{repo_name}\n"
    )


def apply_release_notes(
    clone: Path, entry: str, *, repo_name: str | None = None
) -> tuple[str, list[str]]:
    """Write the release block into ``clone``; return the target and paths to stage.

    The ``release-pr-body`` target writes nothing and stages nothing.
    """
    parsed = parse_release_entry(entry)
    target = release_notes_target(clone)
    if target == RELEASE_PR_BODY_TARGET:
        return target, []
    if target == _CHANGELOG_PATH:
        changelog = clone / _CHANGELOG_PATH
        existing = changelog.read_text(encoding="utf-8") if changelog.exists() else ""
        _refuse_duplicate_release(existing, parsed)
        changelog.write_text(entry.rstrip("\n") + "\n\n" + existing, encoding="utf-8")
        return target, [_CHANGELOG_PATH]

    readme = clone / _README_PATH
    if not readme.is_file():
        msg = f"{README_ONLY_DOCS_FILE} routes release notes to README.md, which is absent"
        raise ValueError(msg)
    contract = clone / _RELEASE_CONTRACT_PATH
    test = clone / _RELEASE_IDENTITY_TEST_PATH
    companions = contract.is_file() and test.is_file()
    contract_text = contract.read_text(encoding="utf-8") if companions else ""
    test_text = test.read_text(encoding="utf-8") if companions else ""
    if companions:
        _validate_companions(contract_text, test_text, parsed)
    readme_text = readme.read_text(encoding="utf-8")
    _refuse_duplicate_release(readme_text, parsed)

    readme.write_text(
        _insert_entry_in_readme(readme_text, entry),
        encoding="utf-8",
    )
    staged = [_README_PATH]
    stale = clone / _CHANGELOG_PATH
    if stale.exists():
        stale.unlink()
        staged.append(_CHANGELOG_PATH)
    if companions:
        item = _contract_item_source(parsed, repo_name or clone.resolve().name)
        contract.write_text(contract_text.rstrip("\n") + "\n" + item, encoding="utf-8")
        test.write_text(
            test_text.rstrip("\n") + "\n" + _identity_test_source(parsed),
            encoding="utf-8",
        )
        staged += [_RELEASE_CONTRACT_PATH, _RELEASE_IDENTITY_TEST_PATH]
    return target, staged


class HandlerReleaseNotesApply:
    """Place a rendered release block under the target repo's documentation policy."""

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.EFFECT

    async def handle(
        self, request: ModelReleaseNotesApplyRequest
    ) -> ModelReleaseNotesApplyResult:
        try:
            entry = Path(request.entry_file).read_text(encoding="utf-8")
            if request.repository_visibility == "public":
                entry = _filter_public_release_subjects(
                    entry, request.hygiene_vocabulary_file
                )
            target, staged = apply_release_notes(
                Path(request.clone_path), entry, repo_name=request.repo_name
            )
        except (OSError, ValueError) as exc:
            return ModelReleaseNotesApplyResult(success=False, error_message=str(exc))
        return ModelReleaseNotesApplyResult(
            success=True,
            target=target,
            staged=tuple(staged),
            notes=entry.rstrip("\n") if target == RELEASE_PR_BODY_TARGET else "",
        )
