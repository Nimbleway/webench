"""Suites span several pinned prompt files."""

import hashlib
import json
import shutil
from pathlib import Path

import pytest

import webench.storage  # noqa: F401  webench.datasets and webench.storage import each other: storage first
from tests.v2_root import ROWS_PER_SPLIT, V2_ROOT, v2_rows
from webench.datasets import Suite, labelled_ids, load_labels, load_prompts, load_suite
from webench.errors import (
    DuplicatePrompt,
    InvalidLabels,
    InvalidPrompt,
    MissingSuiteFile,
    PinnedFileChanged,
    PromptWithoutSplit,
    UnknownLabel,
)
from webench.models import Prompt


def _manifest(root: Path, name: str, rows: list[dict[str, object]]) -> None:
    body = "".join(json.dumps(r) + "\n" for r in rows).encode()
    (root / "t").mkdir(parents=True, exist_ok=True)
    (root / "t" / f"{name}.questions.jsonl").write_bytes(body)
    sha = hashlib.sha256(body).hexdigest()
    (root / "t" / f"{name}.toml").write_text(
        f'name = "{name}"\nsource = "{name}.questions.jsonl"\nsha256 = "{sha}"\ntools = ["research"]\n'
    )


def _suite(root: Path, manifests: list[str], ids: str | None = None) -> str:
    (root / "suites").mkdir(parents=True, exist_ok=True)
    lines = ['name = "s"', f"manifests = {json.dumps([f't/{m}.toml' for m in manifests])}"]
    if ids:
        lines.append(f'ids = "{ids}"')
    (root / "suites" / "s.toml").write_text("\n".join(lines) + "\n")
    return "s"


def _row(id_: str, split: str | None = "test") -> dict[str, object]:
    row: dict[str, object] = {"id": id_, "tool": "research", "query": f"q {id_}"}
    if split:
        row["split"] = split
    return row


V2_DATA = V2_ROOT / "data_sets"


def test_suite_spans_files_and_checks_sha() -> None:
    suite = load_suite("v2-research", data_sets=V2_DATA)
    assert suite.name == "v2-research"
    assert [(f.path, f.tools) for f in suite.files] == [
        ("webrouter-v2/scale_r21.questions.jsonl", ["research"]),
        ("webrouter-v2/scale_r22.questions.jsonl", ["research"]),
    ]
    assert all(f.sha256 == hashlib.sha256((V2_DATA / f.path).read_bytes()).hexdigest() for f in suite.files)
    assert suite.ids_file is None
    prompts = load_prompts(suite, data_sets=V2_DATA)
    assert len(prompts) == 4 * ROWS_PER_SPLIT
    assert [p.id for p in prompts[:2]] == [row["id"] for row in v2_rows("scale_r21")[:2]]
    assert prompts[2 * ROWS_PER_SPLIT].id == v2_rows("scale_r22")[0]["id"]


def test_a_changed_byte_in_a_pinned_file_is_refused(tmp_path: Path) -> None:
    data = tmp_path / "data_sets"
    shutil.copytree(V2_DATA, data)
    jsonl = data / "webrouter-v2" / "scale_r22.questions.jsonl"
    jsonl.write_bytes(jsonl.read_bytes().replace(b"research", b"Research", 1))
    with pytest.raises(PinnedFileChanged):
        load_suite("v2-research", data_sets=data)


def test_suite_split_and_ids_filter() -> None:
    suite = load_suite("v2-research", data_sets=V2_DATA)
    tests = load_prompts(suite, split="test", data_sets=V2_DATA)
    assert len(tests) == 2 * ROWS_PER_SPLIT
    assert {p.split for p in tests} == {"test"}
    assert len(load_prompts(suite, split="pick", data_sets=V2_DATA)) == 2 * ROWS_PER_SPLIT
    first, third = v2_rows("scale_r21")[0]["id"], v2_rows("scale_r22")[0]["id"]
    picked = load_prompts(suite, ids={third, first}, data_sets=V2_DATA)
    assert [p.id for p in picked] == [first, third]
    assert load_prompts(suite, vertical="search", data_sets=V2_DATA) == []


def test_suite_ids_file_is_pinned(tmp_path: Path) -> None:
    _manifest(tmp_path, "a", [_row("a1"), _row("a2")])
    (tmp_path / "t" / "ids.csv").write_text("id\na2\n")
    suite = load_suite(_suite(tmp_path, ["a"], ids="t/ids.csv"), data_sets=tmp_path)
    assert suite.ids_file is not None
    assert suite.ids_file.path == "t/ids.csv"
    assert suite.ids_file.sha256 == hashlib.sha256(b"id\na2\n").hexdigest()


def test_duplicate_prompt_across_files(tmp_path: Path) -> None:
    _manifest(tmp_path, "a", [_row("a1"), _row("dup")])
    _manifest(tmp_path, "b", [_row("dup"), _row("b2")])
    with pytest.raises(DuplicatePrompt):
        load_prompts(load_suite(_suite(tmp_path, ["a", "b"]), data_sets=tmp_path), data_sets=tmp_path)


def test_missing_split_rejected(tmp_path: Path) -> None:
    _manifest(tmp_path, "a", [_row("a1"), _row("a2", split=None)])
    with pytest.raises(PromptWithoutSplit):
        load_prompts(load_suite(_suite(tmp_path, ["a"]), data_sets=tmp_path), data_sets=tmp_path)


def _manifest_of(root: Path, name: str, body: bytes) -> None:
    """A manifest over a prompt file with exactly these bytes."""
    (root / "t").mkdir(parents=True, exist_ok=True)
    (root / "t" / f"{name}.questions.jsonl").write_bytes(body)
    sha = hashlib.sha256(body).hexdigest()
    (root / "t" / f"{name}.toml").write_text(
        f'source = "{name}.questions.jsonl"\nsha256 = "{sha}"\ntools = ["research"]\n'
    )


def test_a_line_separator_inside_a_prompt_stays_in_its_prompt(tmp_path: Path) -> None:
    text = "before\u2028after\x85end"
    row = json.dumps({**_row("a1"), "query": text}, ensure_ascii=False)
    _manifest_of(tmp_path, "a", f"{row}\n".encode())
    prompts = load_prompts(load_suite(_suite(tmp_path, ["a"]), data_sets=tmp_path), data_sets=tmp_path)
    assert [prompt.text for prompt in prompts] == [text]


@pytest.mark.parametrize("line", ["[]", '"a prompt"', "7"], ids=["list", "text", "number"])
def test_a_line_that_isnt_a_json_object_is_an_invalid_prompt(tmp_path: Path, line: str) -> None:
    _manifest_of(tmp_path, "a", f"{line}\n".encode())
    with pytest.raises(InvalidPrompt, match=r"a\.questions\.jsonl:1"):
        load_prompts(load_suite(_suite(tmp_path, ["a"]), data_sets=tmp_path), data_sets=tmp_path)


# --- labels ----------------------------------------------------------------------------------------------------------


def _ids(suite: Suite, labels: list[str], prompts: list[Prompt]) -> set[str]:
    """The union of ``labels``' ids, as ``run --labels`` selects them."""
    return set().union(*labelled_ids(suite.name, suite.labels, labels, prompts).values())


def _labelled_suite(root: Path, labels: str) -> str:
    _manifest(root, "a", [_row("a1"), _row("a2"), _row("a3")])
    _suite(root, ["a"])
    (root / "t" / "labels.toml").write_text(labels)
    with (root / "suites" / "s.toml").open("a") as suite:
        suite.write('labels = "t/labels.toml"\n')
    return "s"


def test_labels_are_many_to_many_and_select_their_union(tmp_path: Path) -> None:
    name = _labelled_suite(tmp_path, 'x = ["a1", "a2"]\ny = ["a2", "a3"]\nz = ["a3"]\n')
    suite = load_suite(name, data_sets=tmp_path)
    assert suite.labels == {"x": {"a1", "a2"}, "y": {"a2", "a3"}, "z": {"a3"}}
    prompts = load_prompts(suite, data_sets=tmp_path)
    assert _ids(suite, ["x"], prompts) == {"a1", "a2"}
    assert _ids(suite, ["x", "z"], prompts) == {"a1", "a2", "a3"}


def test_a_label_naming_an_id_the_suite_lacks_fails_only_when_asked_for(tmp_path: Path) -> None:
    suite = load_suite(_labelled_suite(tmp_path, 'x = ["a1", "nope"]\ny = ["a2"]\n'), data_sets=tmp_path)
    prompts = load_prompts(suite, data_sets=tmp_path)  # a stale label stops no run that doesn't use it
    assert _ids(suite, ["y"], prompts) == {"a2"}
    with pytest.raises(InvalidLabels, match="label x names ids it doesn't have: nope"):
        _ids(suite, ["x"], prompts)


def test_a_label_that_is_not_a_list_of_ids_fails(tmp_path: Path) -> None:
    with pytest.raises(InvalidLabels, match="x must be a list of prompt ids"):
        load_suite(_labelled_suite(tmp_path, 'x = "a1"\n'), data_sets=tmp_path)


def test_an_unknown_label_names_the_known_ones(tmp_path: Path) -> None:
    suite = load_suite(_labelled_suite(tmp_path, 'x = ["a1"]\n'), data_sets=tmp_path)
    with pytest.raises(UnknownLabel, match="no label nope; its labels: x"):
        _ids(suite, ["x", "nope"], [])
    _manifest(tmp_path / "plain", "a", [_row("a1")])
    _suite(tmp_path / "plain", ["a"])
    with pytest.raises(UnknownLabel, match="no labels file"):
        _ids(load_suite("s", data_sets=tmp_path / "plain"), ["x"], [])


def test_labels_load_without_the_prompt_files(tmp_path: Path) -> None:
    """An old run is labelled from its own prompts.jsonl, so a since-changed prompt file must not stop it."""
    _labelled_suite(tmp_path, 'x = ["a1"]\n')
    (tmp_path / "t" / "a.questions.jsonl").write_text("changed\n")
    assert load_labels("s", data_sets=tmp_path) == {"x": {"a1"}}


def test_labelled_ids_keeps_each_label_apart(tmp_path: Path) -> None:
    suite = load_suite(_labelled_suite(tmp_path, 'x = ["a1", "a2"]\ny = ["a2"]\n'), data_sets=tmp_path)
    prompts = load_prompts(suite, data_sets=tmp_path)
    assert labelled_ids(suite.name, suite.labels, ["y", "x", "y"], prompts) == {"y": {"a2"}, "x": {"a1", "a2"}}


def test_a_missing_labels_file_fails(tmp_path: Path) -> None:
    _labelled_suite(tmp_path, "")
    (tmp_path / "t" / "labels.toml").unlink()
    with pytest.raises(MissingSuiteFile, match="labels file"):
        load_suite("s", data_sets=tmp_path)


def test_public_use_cases_suite_loads_with_its_labels() -> None:
    suite = load_suite("public-use-cases")
    prompts = load_prompts(suite)
    assert len(prompts) == 50 and {(p.split, p.vertical) for p in prompts} == {("test", "research")}
    assert all(p.output_schema for p in prompts)
    every_label = _ids(suite, list(suite.labels), prompts)  # also checks every label names only suite ids
    assert every_label == _ids(suite, ["finance", "gtm"], prompts) == {p.id for p in prompts}
    assert len(_ids(suite, ["finance"], prompts)) == 40
    assert _ids(suite, ["hedge_funds"], prompts) == {f"uc:fin_hf_company_research:{n}" for n in range(1, 6)}
    assert _ids(suite, ["due_diligence"], prompts) == {p.id for p in prompts if p.category == "fin_due_diligence"}


def test_a_suite_in_data_sets_records_its_path_relative_to_it() -> None:
    """run.json's suite_path stays valid when runs/ or the repo moves."""
    assert load_suite("public-use-cases").path == "suites/public-use-cases.toml"
