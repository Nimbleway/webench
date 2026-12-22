"""A suite's ``[pair_tools]``: every question, whatever tool it was written for, asked of one Search config and one
Research config of the same vendor, so a router can be scored end to end on one run (``webench router e2e``)."""

import shutil
from pathlib import Path

import pytest

from tests.fixtures import FakeClock
from tests.v2_root import ROWS_PER_SPLIT, V2_ROOT
from webench import api
from webench.api.setup import RunSetup, run_setup
from webench.errors import InvalidPairTools
from webench.models import RunManifest
from webench.store import RunFolder
from webench.store.folder import open_run

ROOT = V2_ROOT
SEARCH, RESEARCH = "nimble.search@base", "nimble.research@medium"
SUITE = """
name = "pairs"
manifests = ["webrouter-v2/scale_r21.toml", "webrouter-v2/scale_s21.toml"]

[pair_tools]
search = "{search}"
research = "{research}"
"""


@pytest.fixture
def root(tmp_path: Path) -> Path:
    data_sets = tmp_path / "data_sets"
    (data_sets / "suites").mkdir(parents=True)
    (data_sets / "webrouter-v2").symlink_to(ROOT / "data_sets" / "webrouter-v2")
    shutil.copy(ROOT / "vendor_configs.toml", tmp_path / "vendor_configs.toml")
    return tmp_path


def suite(root: Path, search: str = SEARCH, research: str = RESEARCH) -> str:
    (root / "data_sets" / "suites" / "pairs.toml").write_text(SUITE.format(search=search, research=research))
    return "pairs"


def calls(root: Path, tool: str, **over: object) -> dict[str, int]:
    plan = api.plan(root, api.RunRequest(tool=tool, suite=suite(root), **over))
    return {row.vendor_config: row.calls for row in plan.rows}


def test_each_tool_asks_every_test_question_on_its_one_paired_config(root: Path) -> None:
    every_test_question = 2 * ROWS_PER_SPLIT  # scale_r21 and scale_s21's test splits
    assert calls(root, "search") == {SEARCH: every_test_question}
    assert calls(root, "research") == {RESEARCH: every_test_question}


def test_naming_another_config_is_refused(root: Path) -> None:
    with pytest.raises(InvalidPairTools):
        calls(root, "search", vendor_configs=["exa.search@high"])


@pytest.mark.parametrize(
    ("search", "research"),
    [(SEARCH, "exa.research@low"), (SEARCH, "nimble.search@low"), ("nimble.search@nope", RESEARCH)],
)
def test_a_pair_of_two_vendors_or_not_a_search_and_a_research_config_is_refused(
    root: Path, search: str, research: str
) -> None:
    suite(root, search, research)
    with pytest.raises(InvalidPairTools):
        api.plan(root, api.RunRequest(tool="search", suite="pairs"))


def test_only_search_and_research_are_paired(root: Path) -> None:
    (root / "data_sets" / "suites" / "pairs.toml").write_text(
        SUITE.format(search=SEARCH, research=RESEARCH) + "extract = 'x'\n"
    )
    with pytest.raises(InvalidPairTools):
        api.plan(root, api.RunRequest(tool="search", suite="pairs"))


def _open(setup: RunSetup, pair_tools: dict[str, str]) -> None:
    open_run(
        setup.run_dir,
        setup.suite,
        prompts=setup.prompts,
        answer_writer=setup.configs.answer_writer,
        configs=setup.selected,
        versions={"webench": "test"},
        clock=FakeClock(),
        pair_tools=pair_tools,
    )


def test_run_json_records_the_pair(root: Path) -> None:
    setup = run_setup(root, api.RunRequest(tool="search", suite=suite(root)))
    _open(setup, setup.selection.pair_tools)
    recorded = RunManifest.model_validate_json(RunFolder(setup.run_dir).manifest.read_text())
    assert recorded.pair_tools == {"search": SEARCH, "research": RESEARCH}


def test_an_ids_file_with_a_tool_column_asks_the_same_questions_of_both_tools(root: Path) -> None:
    setup = run_setup(root, api.RunRequest(tool="search", suite=suite(root)))
    written_for = {
        tool: next(p.id for p in setup.prompts if p.vertical == tool and p.split == "test")
        for tool in ("search", "research")
    }
    ids = root / "ids.csv"
    ids.write_text("id,tool\n" + "".join(f"{prompt_id},{tool}\n" for tool, prompt_id in written_for.items()))
    assert calls(root, "search", ids=ids) == {SEARCH: 2}
    assert calls(root, "research", ids=ids) == {RESEARCH: 2}


def test_a_folder_made_without_the_pair_is_never_run_with_it(root: Path) -> None:
    setup = run_setup(root, api.RunRequest(tool="search", suite=suite(root)))
    _open(setup, {})
    with pytest.raises(InvalidPairTools):
        _open(setup, setup.selection.pair_tools)


def _change_the_search_config(root: Path) -> None:
    toml = root / "vendor_configs.toml"
    base = 'vendor = "nimble"\ntool = "search"\ntier = "base"\nparams = { max_results = 10,'
    assert base in toml.read_text()
    toml.write_text(toml.read_text().replace(base, base.replace("max_results = 10", "max_results = 20")))


def test_a_paired_config_changed_since_it_was_asked_is_refused_before_any_call(root: Path) -> None:
    setup = run_setup(root, api.RunRequest(tool="search", suite=suite(root)))
    _open(setup, setup.selection.pair_tools)
    _change_the_search_config(root)
    with pytest.raises(InvalidPairTools, match="nimble.search@base changed"):
        run_setup(root, api.RunRequest(tool="search", suite="pairs"))
    with pytest.raises(InvalidPairTools, match="nimble.search@base changed"):
        api.plan(root, api.RunRequest(tool="search", suite="pairs"))
    run_setup(root, api.RunRequest(tool="research", suite="pairs"))


def test_open_run_never_adds_a_second_version_of_a_paired_config(root: Path) -> None:
    setup = run_setup(root, api.RunRequest(tool="search", suite=suite(root)))
    _open(setup, setup.selection.pair_tools)
    before = RunFolder(setup.run_dir).manifest.read_bytes()
    (changed,) = setup.selected
    edited = changed.model_copy(update={"params": {**changed.params, "max_results": 20}})
    with pytest.raises(InvalidPairTools):
        open_run(
            setup.run_dir,
            setup.suite,
            prompts=setup.prompts,
            answer_writer=setup.configs.answer_writer,
            configs=[edited],
            versions={"webench": "test"},
            clock=FakeClock(),
            pair_tools=setup.selection.pair_tools,
        )
    assert RunFolder(setup.run_dir).manifest.read_bytes() == before


def test_an_unpaired_folder_still_takes_a_changed_config(root: Path) -> None:
    (root / "data_sets" / "suites" / "plain.toml").write_text(
        'name = "plain"\nmanifests = ["webrouter-v2/scale_s21.toml"]\n'
    )
    request = api.RunRequest(tool="search", suite="plain", vendor_configs=[SEARCH])
    setup = run_setup(root, request)
    _open(setup, {})
    _change_the_search_config(root)
    again = run_setup(root, request)
    assert again.run_dir == setup.run_dir
    _open(again, {})
    recorded = RunManifest.model_validate_json(RunFolder(setup.run_dir).manifest.read_text())
    assert [entry.name for entry in recorded.vendor_configs.values()] == [SEARCH, SEARCH]


@pytest.mark.parametrize("tool", ["search", "research"])
def test_an_existing_pair_with_two_versions_is_refused_before_more_work(root: Path, tool: str) -> None:
    setup = run_setup(root, api.RunRequest(tool="search", suite=suite(root)))
    _open(setup, setup.selection.pair_tools)
    manifest_path = RunFolder(setup.run_dir).manifest
    manifest = RunManifest.model_validate_json(manifest_path.read_text())
    (config,) = manifest.vendor_configs.values()
    manifest.vendor_configs["old-hash"] = config.model_copy(update={"params": {"max_results": 5}})
    manifest_path.write_text(manifest.model_dump_json())
    with pytest.raises(InvalidPairTools, match="nimble.search@base"):
        api.plan(root, api.RunRequest(tool=tool, suite="pairs"))
