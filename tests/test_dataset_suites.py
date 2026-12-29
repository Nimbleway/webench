"""A ``--suite`` that is a dataset location (a folder with a manifest.toml) works in every command."""

import hashlib
import json
import shutil
from pathlib import Path

import pytest

import webench.storage  # noqa: F401  webench.datasets and webench.storage import each other: storage first
from tests.test_api_commands import SECRETS, fake_runtime, root  # noqa: F401  (root is a fixture)
from tests.v2_root import ROWS_PER_SPLIT, V2_ROOT, v2_rows
from webench import api
from webench.api import RunRequest
from webench.api.one_arm import plan_one_arm
from webench.datasets import is_dataset_location, load_labels, load_prompts, load_suite, run_suite_ref
from webench.errors import DatasetChanged, InvalidPairTools
from webench.models import RunManifest
from webench.store import RunFolder

V2_FOLDER = V2_ROOT / "data_sets" / "webrouter-v2"


def _dataset(folder: Path, runs: tuple[str, ...] = ("scale_r21", "scale_r22")) -> Path:
    folder.mkdir(parents=True)
    entries = []
    for run in runs:
        name = f"{run}.questions.jsonl"
        shutil.copy(V2_FOLDER / name, folder / name)
        sha = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        entries.append(
            f'[[files]]\nname = "{name}"\nsha256 = "{sha}"\nsource = "fixture"\nlicense = "Apache-2.0"\n'
            f'split = "test"\ntools = ["research"]\n'
        )
    (folder / "manifest.toml").write_text("\n".join(entries))
    return folder


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    return _dataset(tmp_path / "datasets" / "v2-research")


def test_a_dataset_folder_is_a_suite_named_for_its_last_part(dataset: Path) -> None:
    suite = load_suite(str(dataset))
    assert suite.name == "v2-research"
    assert [f.path for f in suite.files] == ["scale_r21.questions.jsonl", "scale_r22.questions.jsonl"]
    assert suite.dataset_manifest_sha256 == hashlib.sha256((dataset / "manifest.toml").read_bytes()).hexdigest()
    assert len(load_prompts(suite)) == 4 * ROWS_PER_SPLIT
    assert [p.id for p in load_prompts(suite)][:2] == [row["id"] for row in v2_rows("scale_r21")[:2]]


def test_a_suite_name_and_a_suite_file_are_not_dataset_locations(dataset: Path) -> None:
    assert not is_dataset_location("v2-research")
    assert not is_dataset_location(str(V2_ROOT / "data_sets" / "suites" / "v2-research.toml"))
    assert is_dataset_location(str(dataset))
    assert is_dataset_location("s3://a-bucket/a/prefix")


def test_a_dataset_suite_has_no_labels(dataset: Path) -> None:
    assert load_labels(str(dataset)) == {}


def test_a_changed_question_file_is_refused_before_any_run(dataset: Path) -> None:
    (dataset / "scale_r21.questions.jsonl").write_bytes(b'{"id": "x"}\n')
    with pytest.raises(Exception, match="sha256"):
        load_prompts(load_suite(str(dataset)))


def test_run_records_the_manifest_sha_and_resumes_by_the_dataset_location(root: Path, dataset: Path) -> None:  # noqa: F811
    request = RunRequest(tool="research", suite=str(dataset), limit=1, vendor_configs=["parallel.research@low"])
    first = api.run(root, request, SECRETS, fake_runtime())
    manifest = RunManifest.model_validate_json(RunFolder(first.run_dir).manifest.read_text())
    assert manifest.dataset_manifest_sha256 == hashlib.sha256((dataset / "manifest.toml").read_bytes()).hexdigest()
    assert manifest.suite_path == str(dataset)
    assert run_suite_ref(manifest, root / "data_sets") == str(dataset)
    resumed = api.run(root, request.model_copy(update={"suite": None, "run": first.run_dir}), SECRETS, fake_runtime())
    assert resumed.run_dir == first.run_dir


def test_resume_is_refused_when_the_datasets_manifest_changed(root: Path, dataset: Path) -> None:  # noqa: F811
    request = RunRequest(tool="research", suite=str(dataset), limit=1, vendor_configs=["parallel.research@low"])
    first = api.run(root, request, SECRETS, fake_runtime())
    (dataset / "manifest.toml").write_text((dataset / "manifest.toml").read_text().replace("fixture", "edited"))
    with pytest.raises(DatasetChanged, match="start a new run"):
        api.run(root, request.model_copy(update={"suite": None, "run": first.run_dir}), SECRETS, fake_runtime())


def test_a_local_suite_run_records_no_dataset_manifest(root: Path) -> None:  # noqa: F811
    request = RunRequest(tool="research", suite="v2-research", limit=1, vendor_configs=["parallel.research@low"])
    first = api.run(root, request, SECRETS, fake_runtime())
    assert json.loads(RunFolder(first.run_dir).manifest.read_text())["dataset_manifest_sha256"] is None


def test_judge_and_board_read_a_dataset_suites_run(root: Path, dataset: Path) -> None:  # noqa: F811
    request = RunRequest(tool="research", suite=str(dataset), limit=2, vendor_configs=["parallel.research@low"])
    first = api.run(root, request, SECRETS, fake_runtime())
    judged = api.judge(first.run_dir, SECRETS, workers=1, runtime=fake_runtime())
    assert judged.unscored == 0
    assert api.board(first.run_dir).board_json.is_file()


def test_the_one_arm_plan_reads_a_dataset_suites_questions(root: Path, dataset: Path) -> None:  # noqa: F811
    shutil.copy(V2_ROOT / "agent_configs.toml", root / "agent_configs.toml")
    plan = plan_one_arm(root, model="claude-sonnet-5-5", arm="alone", suite=str(dataset), limit=2)
    assert [p.id for p in plan.prompts] == [row["id"] for row in v2_rows("scale_r21") if row["split"] == "test"]


PAIRS = '[pair_tools]\nsearch = "nimble.search@base"\nresearch = "nimble.research@medium"\n\n'


def _paired(folder: Path, table: str = PAIRS) -> Path:
    _dataset(folder, ("scale_r21", "scale_s21"))
    manifest = folder / "manifest.toml"
    manifest.write_text(table + manifest.read_text().replace('tools = ["research"]', 'tools = ["search"]', 1))
    return folder


def test_a_dataset_manifest_may_pair_one_search_and_one_research_config(tmp_path: Path) -> None:
    suite = load_suite(str(_paired(tmp_path / "router-e2e")))
    assert suite.pair_tools == {"search": "nimble.search@base", "research": "nimble.research@medium"}


def test_a_dataset_without_pair_tools_has_none(dataset: Path) -> None:
    assert load_suite(str(dataset)).pair_tools == {}


def test_a_malformed_pairing_in_a_manifest_is_refused(tmp_path: Path) -> None:
    folder = _paired(tmp_path / "router-e2e", '[pair_tools]\nsearch = "nimble.search@base"\n\n')
    with pytest.raises(InvalidPairTools, match="one search and one research"):
        load_suite(str(folder))


def test_a_paired_dataset_asks_every_test_question_of_each_tools_paired_config(root: Path, tmp_path: Path) -> None:  # noqa: F811
    folder = _paired(tmp_path / "router-e2e")
    for tool, config in (("search", "nimble.search@base"), ("research", "nimble.research@medium")):
        plan = api.plan(root, RunRequest(tool=tool, suite=str(folder)))
        assert {row.vendor_config: row.calls for row in plan.rows} == {config: 2 * ROWS_PER_SPLIT}


def test_a_set_the_question_generator_wrote_is_a_suite_as_it_is() -> None:
    """`question-generation merge` writes these two files byte for byte (its own test holds it to that)."""
    prompts = load_prompts(load_suite(str(Path(__file__).parent / "data/generated_set")))
    assert [(p.vertical, p.split) for p in prompts] == [("search", "test"), ("research", "test")]
    assert all(p.text.startswith("Invented") for p in prompts)
