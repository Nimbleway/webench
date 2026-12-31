"""The API's commands, with no network and no keys.

``plan``, ``checks`` and ``suites`` read the repo's own ``vendor_configs.toml`` and ``data_sets/suites/`` (piece 2);
``run`` and ``judge`` use a fake ``Runtime`` (fake tool, fake judge) in a temporary root that
links to the repo's ``data_sets/``, so nothing is written to the repo.
"""

import asyncio
import json
import re
import shutil
from collections import defaultdict
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import SCORER, FakeClock, FakeSleeper, manifest, prompt, response, verdict
from tests.judge_fakes import FakeJudge, scorer
from tests.runner_fakes import FakePrices, FakeTool, FakeVendor, out_of_credit
from tests.v2_root import V2_ROOT
from webench import api
from webench.api import RunRequest, Runtime
from webench.errors import VendorKeysMissing
from webench.hashing import sha256_hex
from webench.models import Response, Vertical
from webench.report.board import LabelBoard as LabelBoardModel
from webench.scoring.policy import DEFAULT_POLICY, EvidencePolicy
from webench.store import RunFolder, read_jsonl
from webench.tools import ToolAdapter
from webench.vendors.errors import VendorFailure
from webench.vendors.models import VendorOutput

ROOT = V2_ROOT
SECRETS = {
    "EXA_API_KEY": "exa-secret-value-123456",
    "PARALLEL_API_KEY": "parallel-secret-value-123456",
    "VALAR_API_KEY": "valar-secret-value-123456",
}


def test_dry_run_plans_without_running() -> None:
    plan = api.plan(ROOT, RunRequest(tool="research", suite="v2-research", limit=1))
    assert plan.run_dir.parent == ROOT / "runs" / "v3"
    assert plan.run_dir.name.startswith("v2-research-")
    assert plan.rows and all(row.calls == 1 for row in plan.rows)  # one prompt per vendor config
    assert all(".research@" in row.vendor_config for row in plan.rows)


def test_plan_narrows_to_named_vendor_configs() -> None:
    req = RunRequest(tool="search", suite="v2-search", limit=2, vendor_configs=["exa.search@high"])
    assert [(r.vendor_config, r.calls) for r in api.plan(ROOT, req).rows] == [("exa.search@high", 2)]


def test_checks_name_every_check() -> None:
    names = {c.name for c in api.checks(ROOT, RunRequest(tool="search", suite="v2-search"), SECRETS)}
    assert {"vendor keys", "answer writer", "judge", "judge keys", "suite"} <= names


def test_checks_ask_for_the_answer_writer_only_when_a_selected_config_uses_it() -> None:
    def names(request: RunRequest) -> set[str]:
        return {check.name for check in api.checks(ROOT, request, SECRETS)}

    assert "answer writer" not in names(
        RunRequest(tool="research", suite="v2-research", vendor_configs=["parallel.research@low"])
    )
    assert "answer writer" in names(
        RunRequest(tool="research", suite="v2-research", vendor_configs=["exa.research@low.reader"])
    )


def test_checks_refuse_a_writer_temperature_its_model_refuses(root: Path) -> None:
    def writer_check() -> api.Check:
        request = RunRequest(tool="search", suite="v2-search")
        env = {**SECRETS, "ANTHROPIC_API_KEY": "anthropic-secret-value-123456"}
        return next(check for check in api.checks(root, request, env) if check.name == "answer writer")

    assert writer_check().ok
    configs = root / "vendor_configs.toml"
    text, count = re.subn(r"(?m)^temperature = 1\b", "temperature = 0", configs.read_text())
    assert count == 1
    configs.write_text(text)
    refused = writer_check()
    assert not refused.ok
    assert "does not support temperature=0" in refused.detail


def test_checks_never_echo_key_values() -> None:
    for check in api.checks(ROOT, RunRequest(tool="research", suite="v2-research"), SECRETS):
        assert all(value not in check.detail for value in SECRETS.values())


def test_suites_lists_the_data_sets() -> None:
    names = {s.name for s in api.suites(ROOT)}
    assert {"v2-search", "v2-research"} <= names


def _golden(root: Path) -> RunFolder:
    """A finished one-prompt run: two vendor configs, both scored by two scorer versions."""
    folder = RunFolder(root)
    folder.manifest.write_text(manifest(run_hash="0123abcd").model_dump_json())
    folder.prompts.write_text(prompt("q1").model_dump_json(by_alias=True) + "\n")
    r = response("q1")
    folder.responses.write_text(r.model_dump_json() + "\n")
    for version in (SCORER, "web-evals-v1.1@1.1.0"):
        path = folder.verdicts(version)
        path.parent.mkdir(exist_ok=True)
        path.write_text(verdict(r, version=version).model_dump_json() + "\n")
    return folder


def test_board_writes_board_json_and_summary(tmp_path: Path) -> None:
    _golden(tmp_path)
    out = api.board(tmp_path, scorer_version=SCORER)
    assert out.scorer_version == SCORER and out.board_json.exists() and out.summary_md.exists()


def test_board_needs_a_scorer_version_when_several(tmp_path: Path) -> None:
    from webench.errors import ScorerVersionRequired

    _golden(tmp_path)
    with pytest.raises(ScorerVersionRequired, match=r"web-evals-v1\.0@1\.0\.0.*web-evals-v1\.1@1\.1\.0"):
        api.board(tmp_path)


def test_summary_is_board(tmp_path: Path) -> None:
    folder = _golden(tmp_path)
    shutil.rmtree(folder.root / "verdicts")  # no verdicts: one board, with no quality metrics
    assert api.summary(tmp_path) == api.board(tmp_path)


def _write_questions(data_sets: Path, ids: Sequence[str]) -> bytes:
    """Suite ``s``'s question file of prompts ``ids``, and its manifest pinning it; returns the file's bytes."""
    body = "".join(prompt(q).model_dump_json(by_alias=True) + "\n" for q in ids).encode()
    (data_sets / "s.questions.jsonl").write_bytes(body)
    sha = sha256_hex(body)
    (data_sets / "s.toml").write_text(f'source = "s.questions.jsonl"\nsha256 = "{sha}"\ntools = ["research"]\n')
    return body


def _labelled_run(root: Path, labels: str, suite_path: str | None = None) -> RunFolder:
    """A run of suite ``s`` (q1..q3, labels from ``labels``) by two vendor configs, where ``low`` never ran q3."""
    data_sets = root / "data_sets"
    (data_sets / "suites").mkdir(parents=True)
    body = _write_questions(data_sets, ["q1", "q2", "q3"])
    (data_sets / "labels.toml").write_text(labels)
    (data_sets / "suites" / "s.toml").write_text('name = "s"\nmanifests = ["s.toml"]\nlabels = "labels.toml"\n')
    folder = RunFolder(root / "run")
    folder.root.mkdir()
    low, high = "exa.research@low", "exa.research@high"
    folder.manifest.write_text(manifest(low, high).model_copy(update={"suite_path": suite_path}).model_dump_json())
    folder.prompts.write_bytes(body)
    responses = [response(q, low) for q in ("q1", "q2")] + [response(q, high) for q in ("q1", "q2", "q3")]
    folder.responses.write_text("".join(r.model_dump_json() + "\n" for r in responses))
    folder.verdicts(SCORER).parent.mkdir()
    folder.verdicts(SCORER).write_text(
        "".join(verdict(r, coverage=2.0 if r.prompt_id == "q1" else 8.0).model_dump_json() + "\n" for r in responses)
    )
    return folder


def test_board_labels_write_a_board_and_summary_per_label(tmp_path: Path) -> None:
    from webench.report.board import Board, LabelBoard

    folder = _labelled_run(tmp_path, 'x = ["q1"]\ny = ["q2", "q3"]\n')
    whole_before = api.board(folder.root).board_json.read_text()
    out = api.board(folder.root, labels=["x", "y"], data_sets=tmp_path / "data_sets")
    assert [path.name for path in out.label_files] == ["board-x.json", "summary-x.md", "board-y.json", "summary-y.md"]
    whole = json.loads(out.board_json.read_text())  # the whole run's board doesn't change shape
    assert "label" not in whole and whole.keys() == json.loads(whole_before).keys()
    assert {r.vendor_config: r.n_answered for r in Board.model_validate(whole).tools["research"]} == {
        "exa.research@low": 2,
        "exa.research@high": 3,
    }

    x = LabelBoard.model_validate_json(folder.label_board("x").read_text())
    assert x.schema_version == whole["schema_version"] == 4
    assert (whole["scope"], x.scope) == ("full_split", "subset")
    assert (x.label, x.prompt_ids) == ("x", ["q1"])
    assert {r.vendor_config: (r.n_answered, r.coverage.mean if r.coverage else None) for r in x.tools["research"]} == {
        "exa.research@low": (1, 0.2),
        "exa.research@high": (1, 0.2),
    }
    y = LabelBoard.model_validate_json(folder.label_board("y").read_text())
    assert {r.vendor_config: r.n_answered for r in y.tools["research"]} == {
        "exa.research@low": 1,
        "exa.research@high": 2,
    }
    summary_y = folder.label_summary("y").read_text()
    assert "- Label: y (2 prompts in the test split)" in summary_y
    assert "Not run for this label (the board covers only what was run): exa.research@low (1 of 2)" in summary_y
    assert "Not run for this label (the board covers only what was run): none" in folder.label_summary("x").read_text()
    assert "Label:" not in folder.summary.read_text()
    assert "- Spend: $0.0200 reported" in folder.label_summary("x").read_text()  # q1's 2 calls, not the run's 5
    assert "- Spend: $0.0500 reported" in folder.summary.read_text()


def test_board_tiers_its_configs_and_groups_the_summary_and_each_label_summary_by_tier(tmp_path: Path) -> None:
    folder = _labelled_run(tmp_path, 'x = ["q1"]\ny = ["q2", "q3"]\n')
    out = api.board(folder.root, labels=["x"], data_sets=tmp_path / "data_sets")

    whole = json.loads(out.board_json.read_text())
    assert whole["schema_version"] == 4
    assert {r["vendor_config"]: r["tier"] for r in whole["tools"]["research"]} == {
        "exa.research@high": 1,
        "exa.research@low": 1,
    }
    for summary in (folder.summary, folder.label_summary("x")):
        assert "#### Tier 1" in summary.read_text() and "Order inside a tier is not a rank." in summary.read_text()


def test_board_labels_an_old_run_after_its_prompt_file_changed(tmp_path: Path) -> None:
    """The run keeps its own prompts.jsonl: a since-edited prompt file in data_sets mustn't stop labelling it."""
    folder = _labelled_run(tmp_path, 'x = ["q1"]\n')
    (tmp_path / "data_sets" / "s.questions.jsonl").write_text("edited since the run\n")
    out = api.board(folder.root, labels=["x"], data_sets=tmp_path / "data_sets")
    assert folder.label_board("x") in out.label_files


def test_board_labels_an_old_run_after_its_label_gained_prompts(tmp_path: Path) -> None:
    """A label tagged with a prompt added since the run boards what the run has, and says what it left out."""
    folder = _labelled_run(tmp_path, 'x = ["q1", "q9"]\n')
    _write_questions(tmp_path / "data_sets", ["q1", "q2", "q3", "q9"])
    api.board(folder.root, labels=["x"], data_sets=tmp_path / "data_sets")
    assert LabelBoardModel.model_validate_json(folder.label_board("x").read_text()).prompt_ids == ["q1"]
    assert "- Not in this run's prompts (added to the label since): 1, left out of this board" in (
        folder.label_summary("x").read_text()
    )


def test_board_refuses_a_label_id_the_suite_doesnt_have(tmp_path: Path) -> None:
    """An id in neither the run nor the suite as it is now is a typo, not a prompt added since."""
    from webench.errors import InvalidLabels

    folder = _labelled_run(tmp_path, 'x = ["q1", "q8"]\n')
    with pytest.raises(InvalidLabels, match="label x names ids it doesn't have: q8"):
        api.board(folder.root, labels=["x"], data_sets=tmp_path / "data_sets")
    assert not folder.label_board("x").exists()


def test_board_labels_a_run_whose_suite_was_given_by_path(tmp_path: Path) -> None:
    """run.json's suite_path, not the suite's name, finds the labels of a suite whose file isn't suites/<name>.toml."""
    folder = _labelled_run(tmp_path, 'x = ["q1"]\n', suite_path="elsewhere.toml")
    data_sets = tmp_path / "data_sets"
    (data_sets / "suites" / "s.toml").rename(data_sets / "elsewhere.toml")
    api.board(folder.root, labels=["x"], data_sets=data_sets)
    assert LabelBoardModel.model_validate_json(folder.label_board("x").read_text()).prompt_ids == ["q1"]


def test_the_dry_run_finds_a_resumed_runs_suite_by_its_recorded_path(tmp_path: Path) -> None:
    """`run --run <folder>` of a suite given by path: the suite and run-folder checks load it from run.json's
    suite_path, as the run does, not from suites/<name>.toml, so the run isn't refused."""
    folder = _labelled_run(tmp_path, 'x = ["q1"]\n', suite_path="elsewhere.toml")
    data_sets = tmp_path / "data_sets"
    (data_sets / "suites" / "s.toml").rename(data_sets / "elsewhere.toml")
    found = {check.name: check for check in api.checks(tmp_path, RunRequest(tool="research", run=folder.root), {})}
    assert found["suite"].ok and found["run folder"].ok, (found["suite"].detail, found["run folder"].detail)


def test_board_with_labels_given_but_empty_is_refused(tmp_path: Path) -> None:
    from webench.errors import UnknownLabel

    folder = _labelled_run(tmp_path, 'x = ["q1"]\n')
    with pytest.raises(UnknownLabel, match="names no label"):
        api.board(folder.root, labels=[], data_sets=tmp_path / "data_sets")


def test_a_label_summary_counts_only_a_configs_own_tool(tmp_path: Path) -> None:
    """A label spanning search and research prompts: a research config isn't 'missing' the search ones."""
    from webench.report.summary import render_summary

    names = ("exa.research@high",)
    prompts = [prompt("r1"), prompt("s1", vertical="search")]
    text = render_summary(manifest(*names), prompts, [response("r1", names[0])], None, redact=str, label="x")
    assert "- Label: x (2 prompts in the test split)" in text
    assert "Not run for this label (the board covers only what was run): none" in text


def test_board_with_an_unknown_label_writes_nothing(tmp_path: Path) -> None:
    from webench.errors import UnknownLabel

    folder = _labelled_run(tmp_path, 'x = ["q1"]\n')
    with pytest.raises(UnknownLabel, match="no label nope; its labels: x"):
        api.board(folder.root, labels=["x", "nope"], data_sets=tmp_path / "data_sets")
    assert sorted(path.name for path in folder.root.iterdir()) == [
        "prompts.jsonl",
        "responses.jsonl",
        "run.json",
        "verdicts",
    ]


# --- run and judge, through a fake runtime ---------------------------------------------------------------------------


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / "data_sets").symlink_to(ROOT / "data_sets")
    shutil.copy(ROOT / "vendor_configs.toml", tmp_path / "vendor_configs.toml")
    return tmp_path


def fake_runtime() -> Runtime:
    @asynccontextmanager
    async def tools(env: Mapping[str, str], configs: object) -> AsyncIterator[Mapping[Vertical, ToolAdapter]]:
        yield {"research": FakeTool("research", defaultdict(FakeVendor))}

    return Runtime(
        tools=tools,
        scorer=lambda env, policy: scorer(FakeJudge(), policy=policy),
        clock=FakeClock(),
        sleeper=FakeSleeper(),
        versions=lambda: {"webench": "test"},
    )


def test_run_then_resume_then_judge_then_board(root: Path) -> None:
    req = RunRequest(tool="research", suite="v2-research", limit=1, vendor_configs=["parallel.research@low"])
    first = api.run(root, req, SECRETS, fake_runtime())
    assert first.run_dir.parent == root / "runs" / "v3"
    assert (first.counts.ok, api.exit_code_for_run(first)) == (1, 0)
    assert (first.run_dir / "run.json").exists() and (first.run_dir / "summary.md").exists()

    again = api.run(root, req.model_copy(update={"suite": None, "run": first.run_dir}), SECRETS, fake_runtime())
    assert again.run_dir == first.run_dir and again.counts == first.counts  # nothing re-run

    judged = api.judge(first.run_dir, SECRETS, workers=1, runtime=fake_runtime())
    assert (judged.scored, judged.unscored, api.exit_code_for_judge(judged)) == (1, 0, 0)

    board = api.board(first.run_dir)
    assert board.scorer_version == judged.scorer_version and board.board_json.exists()


def test_board_summary_survives_an_idle_resume_until_new_answers_arrive(root: Path) -> None:
    req = RunRequest(tool="research", suite="v2-research", limit=1, vendor_configs=["parallel.research@low"])
    first = api.run(root, req, SECRETS, fake_runtime())
    api.judge(first.run_dir, SECRETS, workers=1, runtime=fake_runtime())
    summary = api.board(first.run_dir).summary_md
    tiered = summary.read_text()
    assert "#### Tier 1" in tiered

    resume = req.model_copy(update={"suite": None, "run": first.run_dir})
    api.run(root, resume, SECRETS, fake_runtime())
    assert summary.read_text() == tiered

    more = api.run(root, resume.model_copy(update={"limit": 2}), SECRETS, fake_runtime())
    assert more.counts.ok == 2
    assert "#### Tier 1" not in summary.read_text()


def test_judge_noise_section_survives_an_idle_resume_and_board_writes_it_back_after_new_answers(root: Path) -> None:
    req = RunRequest(tool="research", suite="v2-research", limit=2, vendor_configs=["parallel.research@low"])
    first = api.run(root, req, SECRETS, fake_runtime())
    api.judge(first.run_dir, SECRETS, workers=1, runtime=fake_runtime())
    api.judge(first.run_dir, SECRETS, workers=1, repeat=api.Repeat(size=2, seed=0), runtime=fake_runtime())
    board = api.board(first.run_dir)
    noisy = board.summary_md.read_text()
    assert "## Judge noise" in noisy and board.judge_noise is not None

    resume = req.model_copy(update={"suite": None, "run": first.run_dir})
    api.run(root, resume, SECRETS, fake_runtime())
    assert board.summary_md.read_text() == noisy

    api.run(root, resume.model_copy(update={"limit": 3}), SECRETS, fake_runtime())
    assert "## Judge noise" not in board.summary_md.read_text() and board.judge_noise.exists()
    assert "## Judge noise" in api.board(first.run_dir).summary_md.read_text()


def test_a_run_stops_before_any_call_when_a_selected_vendor_config_has_no_key(root: Path) -> None:
    """Every selected config needs its key: one error names each config without one and the env name it needs, and
    nothing is written. The dry run still shows the whole plan; its vendor keys check says NO with the same names."""
    env = {"PARALLEL_API_KEY": "parallel-secret-value-1"}
    req = RunRequest(tool="research", suite="v2-research", limit=1)
    with pytest.raises(VendorKeysMissing) as refused:
        api.run(root, req, env, fake_runtime())
    message = str(refused.value)
    assert "LINKUP_API_KEY for linkup.research@low, linkup.research@medium, linkup.research@high" in message
    assert "NIMBLE_API_KEY for nimble.research@low" in message
    assert "parallel" not in message.lower() and "--vendor-configs" in message
    assert not (root / "runs").exists()
    planned = {row.vendor_config for row in api.plan(root, req, env).rows}
    assert {"linkup.research@high", "parallel.research@low"} <= planned  # keyed or not
    (keys,) = [c for c in api.checks(root, req, env) if c.name == "vendor keys"]
    assert not keys.ok and "NIMBLE_API_KEY for nimble.research@low" in keys.detail
    assert "parallel" not in keys.detail.lower() and "--vendor-configs" in keys.detail


def test_a_run_narrowed_to_the_keyed_vendor_configs_runs(root: Path) -> None:
    env = {"PARALLEL_API_KEY": "parallel-secret-value-1"}
    names = ["parallel.research@low", "parallel.research@high"]
    req = RunRequest(tool="research", suite="v2-research", limit=1, vendor_configs=names)
    (keys,) = [c for c in api.checks(root, req, env) if c.name == "vendor keys"]
    assert keys.ok and keys.detail == ", ".join(names)
    done = api.run(root, req, env, fake_runtime())
    assert [row.vendor_config for row in done.rows] == names
    assert "parallel-secret-value-1" not in (done.run_dir / "summary.md").read_text()
    with pytest.raises(
        VendorKeysMissing, match=r"PARALLEL_API_KEY for parallel\.research@low, parallel\.research@high"
    ):
        api.run(root, req, {}, fake_runtime())  # named configs need their keys too


def test_board_counts_the_run(root: Path) -> None:
    req = RunRequest(tool="research", suite="v2-research", limit=1, vendor_configs=["parallel.research@low"])
    done = api.run(root, req, SECRETS, fake_runtime())
    api.judge(done.run_dir, SECRETS, workers=1, runtime=fake_runtime())
    board = json.loads(api.board(done.run_dir).board_json.read_text())
    assert [row["n_answered"] for row in board["tools"]["research"]] == [1]


def test_dry_run_prices_from_past_runs_then_list_prices(root: Path) -> None:
    env = {"PARALLEL_API_KEY": "parallel-secret-value-1"}
    low = RunRequest(tool="research", suite="v2-research", limit=1, vendor_configs=["parallel.research@low"])
    api.run(root, low, env, fake_runtime())  # a past run: parallel.research@low cost 0.1 a call
    prices = FakePrices({("parallel", "research", "high"): 0.1})
    names = ["parallel.research@low", "parallel.research@high", "parallel.research@medium"]
    req = RunRequest(tool="research", suite="v2-research", limit=2, name="next", vendor_configs=names)
    planned = api.plan(root, req, env, prices=prices)
    rows = {r.vendor_config: r for r in planned.rows}
    # --name next resumes the past run's folder (same run hash), as `run` would: its first prompt is done
    assert planned.run_dir.name.startswith("v2-research-") and not planned.run_dir.name.endswith("-next")
    assert (rows["parallel.research@low"].estimated_cost_source, rows["parallel.research@low"].calls) == (
        "past runs",
        1,
    )
    assert rows["parallel.research@low"].estimated_cost_usd == pytest.approx(0.1)
    high = rows["parallel.research@high"]
    assert high.estimated_cost_source == "webrouter prices"
    assert high.estimated_cost_usd == pytest.approx(0.2)
    medium = rows["parallel.research@medium"]
    assert (medium.estimated_cost_source, medium.estimated_cost_usd) == ("none", None)
    assert planned.total_estimated_cost_usd == pytest.approx(0.3)
    assert (planned.answer_writer, planned.answer_writer_calls) == (None, 0)


def test_dry_run_prices_the_answer_writer_for_search(root: Path) -> None:
    req = RunRequest(tool="search", suite="v2-search", limit=2, vendor_configs=["exa.search@high"])
    planned = api.plan(root, req, {"EXA_API_KEY": "exa-secret-value-123456"}, prices=FakePrices(answer_writer=0.03))
    assert (planned.answer_writer, planned.answer_writer_calls) == ("anthropic/claude-sonnet-5-5", 2)
    assert planned.answer_writer_estimated_cost_source == "litellm token prices"
    assert planned.answer_writer_estimated_cost_usd == pytest.approx(0.06)


@pytest.mark.parametrize(
    ("tool", "list_prices", "key_names"),
    [
        (
            "search",
            {
                "linkup.search@low": 0.005,
                "linkup.search@high": 0.005,
                "perplexity.search@low": 0.001,  # sent as search_type fast, listed as perplexity-fast
                "perplexity.search@high": 0.005,
                "firecrawl.search@base": 0.01,
            },
            ["LINKUP_API_KEY", "PERPLEXITY_API_KEY", "FIRECRAWL_API_KEY"],
        ),
        (
            "research",
            {
                "linkup.research@low": 0.25,
                "linkup.research@medium": 0.5,
                "linkup.research@high": 1.5,
                "perplexity.research@low": 0.03,
                "perplexity.research@medium": 0.09,
                "perplexity.research@high": 0.95,
            },
            ["LINKUP_API_KEY", "PERPLEXITY_API_KEY"],
        ),
    ],
)
def test_dry_run_lists_linkup_perplexity_and_firecrawl_at_webrouter_or_their_own_prices(
    root: Path, tool: Vertical, list_prices: dict[str, float | None], key_names: list[str]
) -> None:
    req = RunRequest(tool=tool, suite=f"v2-{tool}", limit=1, vendor_configs=list(list_prices))
    assert {row.vendor_config: row.estimated_cost_usd for row in api.plan(root, req, {}).rows} == pytest.approx(
        list_prices
    )
    (keys,) = [c for c in api.checks(root, req, {}) if c.name == "vendor keys"]
    assert not keys.ok
    assert all(name in keys.detail for name in key_names)


def test_resume_writes_into_the_folder_given_even_when_renamed(root: Path) -> None:
    req = RunRequest(tool="research", suite="v2-research", limit=1, vendor_configs=["parallel.research@low"])
    first = api.run(root, req, SECRETS, fake_runtime())
    renamed = first.run_dir.with_name("my-copy")
    first.run_dir.rename(renamed)
    resumed = req.model_copy(update={"suite": None, "run": renamed, "limit": 2})
    assert api.plan(root, resumed, SECRETS).run_dir == renamed
    again = api.run(root, resumed, SECRETS, fake_runtime())
    assert again.run_dir == renamed
    assert sorted(path.name for path in renamed.parent.iterdir()) == ["my-copy"]
    assert again.counts.ok == 2  # the first prompt's answer was kept, not paid for again


def test_dry_run_plans_the_folder_run_resumes(root: Path) -> None:
    named = RunRequest(
        tool="research", suite="v2-research", limit=1, vendor_configs=["parallel.research@low"], name="a"
    )
    first = api.run(root, named, SECRETS, fake_runtime())
    unnamed = named.model_copy(update={"name": None})
    planned = api.plan(root, unnamed, SECRETS)
    again = api.run(root, unnamed, SECRETS, fake_runtime())
    assert planned.run_dir == again.run_dir == first.run_dir
    assert sum(row.calls for row in planned.rows) == 0


def test_exit_code_counts_only_what_was_asked(root: Path) -> None:
    def runtime(failing: str | None = None) -> Runtime:
        @asynccontextmanager
        async def tools(env: Mapping[str, str], configs: object) -> AsyncIterator[Mapping[Vertical, ToolAdapter]]:
            vendors: defaultdict[str, FakeVendor] = defaultdict(FakeVendor)
            if failing:
                vendors[failing] = FakeVendor(then=out_of_credit())
            yield {"research": FakeTool("research", vendors)}

        return Runtime(
            tools=tools,
            scorer=lambda env, policy: scorer(FakeJudge(), policy=policy),
            clock=FakeClock(),
            sleeper=FakeSleeper(),
        )

    low = RunRequest(tool="research", suite="v2-research", limit=1, vendor_configs=["parallel.research@low"])
    failed = api.run(root, low, SECRETS, runtime(failing="parallel.research@low"))
    assert (failed.counts.our_error, api.exit_code_for_run(failed)) == (1, 1)
    high = api.run(root, low.model_copy(update={"vendor_configs": ["parallel.research@high"]}), SECRETS, runtime())
    assert high.run_dir == failed.run_dir
    assert (high.counts.ok, high.counts.our_error, api.exit_code_for_run(high)) == (1, 0, 0)
    assert [(row.vendor_config, row.counts.ok) for row in high.rows] == [("parallel.research@high", 1)]
    planned = api.plan(root, low.model_copy(update={"vendor_configs": ["parallel.research@high"]}), SECRETS)
    assert (planned.already_done.ok, planned.already_done.our_error) == (1, 0)


def test_a_run_gives_each_failing_configs_first_our_error_without_key_values(root: Path) -> None:
    key = SECRETS["PARALLEL_API_KEY"]
    refused = VendorFailure("ours", "auth", status_code=401, message=f"HTTP 401: invalid API key {key}")
    vendors = defaultdict(FakeVendor, {"parallel.research@low": FakeVendor([refused], then=out_of_credit())})

    @asynccontextmanager
    async def tools(env: Mapping[str, str], configs: object) -> AsyncIterator[Mapping[Vertical, ToolAdapter]]:
        yield {"research": FakeTool("research", vendors)}

    runtime = Runtime(tools=tools, clock=FakeClock(), sleeper=FakeSleeper())
    names = ["parallel.research@low", "parallel.research@high"]
    req = RunRequest(tool="research", suite="v2-research", limit=2, vendor_configs=names)
    assert {row.vendor_config: row.first_our_error for row in api.run(root, req, SECRETS, runtime).rows} == {
        "parallel.research@low": "auth: HTTP 401: invalid API key ***",
        "parallel.research@high": None,
    }


def test_a_blank_answer_is_named_as_the_answer_writers_and_needs_retry_failed(root: Path) -> None:
    req = RunRequest(tool="research", suite="v2-research", limit=1, vendor_configs=["parallel.research@low"])
    folder = RunFolder(api.run(root, req, SECRETS, fake_runtime()).run_dir)
    *_, answered = read_jsonl(folder.responses, Response)
    failed = {"status": "our_error", "text": None, "failed_step": "answer_writer", "error_kind": "empty"}
    error = f"blank {SECRETS['PARALLEL_API_KEY']}"  # a stored key value is masked on its way out too
    folder.responses.write_text(answered.model_copy(update={**failed, "error": error}).model_dump_json() + "\n")
    resumed = api.run(root, req, SECRETS, fake_runtime())
    assert resumed.rows[0].first_our_error == "answer writer, empty: blank ***"
    assert (resumed.counts.our_error, resumed.needs_retry_failed) == (1, 1)

    retried = api.run(root, req.model_copy(update={"retry_failed": True}), SECRETS, fake_runtime())
    assert (retried.counts.ok, retried.needs_retry_failed) == (1, 0)


def test_a_run_and_its_dry_run_say_when_name_resumes_an_earlier_folder(root: Path) -> None:
    req = RunRequest(tool="research", suite="v2-research", limit=1, vendor_configs=["parallel.research@low"])
    first = api.run(root, req.model_copy(update={"name": "a"}), SECRETS, fake_runtime())
    assert first.named_folder is None

    other = req.model_copy(update={"name": "b"})
    asked_for = first.run_dir.name.removesuffix("-a") + "-b"
    planned, again = api.plan(root, other, SECRETS), api.run(root, other, SECRETS, fake_runtime())
    assert planned.run_dir == again.run_dir == first.run_dir
    assert planned.named_folder == again.named_folder == asked_for

    for unnamed in (req, req.model_copy(update={"name": "b", "run": first.run_dir})):
        assert api.plan(root, unnamed, SECRETS).named_folder is None


def _judged_with_exas_key_refused(
    root: Path,
    *,
    evidence: EvidencePolicy = DEFAULT_POLICY,
    repeat: api.Repeat | None = None,
    vendor_configs: Sequence[str] = ("parallel.research@low",),
) -> api.JudgeOutcome:
    """A run of two answers per vendor config, judged with Exa's key refused."""
    req = RunRequest(tool="research", suite="v2-research", limit=2, vendor_configs=list(vendor_configs))
    env = {**SECRETS, "LINKUP_API_KEY": "linkup-secret-value-123456"}
    folder = RunFolder(api.run(root, req, env, fake_runtime()).run_dir)
    judge = FakeJudge()
    judge.providers = [vendor for vendor in judge.providers if vendor not in evidence.exclude]
    refusal = "exa rejected the request (401): invalid API key"
    judge.fatal = {answer.text: refusal for answer in read_jsonl(folder.responses, Response) if answer.text}
    runtime = Runtime(scorer=lambda env, policy: scorer(judge, policy=policy), clock=FakeClock())
    return api.judge(folder.root, SECRETS, workers=1, evidence=evidence, repeat=repeat, runtime=runtime)


def test_judge_says_which_evidence_vendors_to_leave_out_when_one_refuses_its_key(root: Path) -> None:
    refused = _judged_with_exas_key_refused(root)
    assert refused.unscored == 2
    assert refused.without_refused == api.JudgeWithout(exclude_evidence=["exa"], answers=2)

    kept = _judged_with_exas_key_refused(root, evidence=EvidencePolicy(exclude=("parallel",)))
    assert kept.without_refused == api.JudgeWithout(exclude_evidence=["exa", "parallel"], answers=2)


def test_judging_without_a_vendor_counts_the_scored_answers_it_judges_again(root: Path) -> None:
    one = RunRequest(tool="research", suite="v2-research", limit=1, vendor_configs=["parallel.research@low"])
    judged = api.judge(api.run(root, one, SECRETS, fake_runtime()).run_dir, SECRETS, runtime=fake_runtime())
    refused = _judged_with_exas_key_refused(root)
    assert (refused.scored, refused.unscored) == (1, 1)
    assert refused.without_refused == api.JudgeWithout(
        exclude_evidence=["exa"], answers=2, scored_again=1, other_scorer_versions=[judged.scorer_version]
    )


def test_judging_without_a_vendor_goes_on_in_that_policys_own_verdict_file(root: Path) -> None:
    """The one verdict file there is the suggested command's own, so a board needs no --scorer-version."""
    one = RunRequest(tool="research", suite="v2-research", limit=1, vendor_configs=["parallel.research@low"])
    folder = api.run(root, one, SECRETS, fake_runtime()).run_dir
    api.judge(folder, SECRETS, evidence=EvidencePolicy(exclude=("exa",)), runtime=fake_runtime())
    refused = _judged_with_exas_key_refused(root)
    assert refused.without_refused == api.JudgeWithout(exclude_evidence=["exa"], answers=1)


def test_judging_without_a_vendor_counts_the_answers_the_one_left_wrote(root: Path) -> None:
    no_nimble = EvidencePolicy(exclude=("nimble",))
    both = ("parallel.research@low", "linkup.research@low")
    refused = _judged_with_exas_key_refused(root, evidence=no_nimble, vendor_configs=both)
    assert refused.without_refused == api.JudgeWithout(exclude_evidence=["exa", "nimble"], answers=2, no_neutral=2)

    own = no_nimble.model_copy(update={"allow_own": True})
    allowed = _judged_with_exas_key_refused(root, evidence=own, vendor_configs=both).without_refused
    assert allowed is not None and (allowed.answers, allowed.no_neutral) == (4, 0)


def test_judge_names_no_vendor_to_leave_out_when_that_would_not_help(root: Path) -> None:
    for left in (("nimble", "parallel"), ("nimble",)):  # no vendor would be left, or only the one that answered
        refused = _judged_with_exas_key_refused(root, evidence=EvidencePolicy(exclude=left))
        assert (refused.unscored, refused.without_refused) == (2, None)

    api.judge(refused.run_dir, SECRETS, workers=1, runtime=fake_runtime())
    # A repeat pass judges answers its own scorer version has scored, and another policy's has none.
    repeated = _judged_with_exas_key_refused(root, repeat=api.Repeat(size=2, seed=0))
    assert (repeated.unscored, repeated.without_refused) == (2, None)


def test_a_cancelled_run_exits_1_for_the_calls_it_never_made(root: Path) -> None:
    """Ctrl-C leaves no record of the calls it cut short: nothing failed, yet the run isn't done."""

    class Interrupted(FakeTool):
        async def call(self, config: object, prompt: object) -> VendorOutput:
            raise asyncio.CancelledError

    @asynccontextmanager
    async def tools(env: Mapping[str, str], configs: object) -> AsyncIterator[Mapping[Vertical, ToolAdapter]]:
        yield {"research": Interrupted("research", defaultdict(FakeVendor))}

    runtime = Runtime(
        tools=tools,
        scorer=lambda env, policy: scorer(FakeJudge(), policy=policy),
        clock=FakeClock(),
        sleeper=FakeSleeper(),
    )
    req = RunRequest(tool="research", suite="v2-research", limit=2, vendor_configs=["parallel.research@low"])
    cut_short = api.run(root, req, SECRETS, runtime)
    assert (cut_short.counts.ok, cut_short.counts.our_error, cut_short.counts.pending) == (0, 0, 0)
    assert (cut_short.not_run, api.exit_code_for_run(cut_short)) == (2, 1)
    resumed = api.run(root, req, SECRETS, fake_runtime())
    assert (resumed.counts.ok, resumed.not_run, api.exit_code_for_run(resumed)) == (2, 0, 0)


@pytest.mark.parametrize(
    ("policy", "suffix"), [(None, ""), (EvidencePolicy(exclude=("exa",), allow_own=True), "+no-exa+own-evidence")]
)
def test_judge_scores_under_the_policy_it_is_given_into_a_file_named_for_it(
    tmp_path: Path, policy: EvidencePolicy | None, suffix: str
) -> None:
    seen: list[EvidencePolicy] = []

    def build(env: Any, given: EvidencePolicy) -> Any:
        seen.append(given)
        return scorer(FakeJudge(), policy=given)

    folder = RunFolder(tmp_path)
    folder.prompts.write_text(prompt("p1").model_dump_json(by_alias=True) + "\n")
    folder.responses.write_text(response("p1", "exa.research@high").model_dump_json() + "\n")
    folder.manifest.write_text(manifest("exa.research@high").model_dump_json())
    runtime = Runtime(scorer=build, clock=FakeClock())
    out = (
        api.judge(tmp_path, {}, runtime=runtime)
        if policy is None
        else api.judge(tmp_path, {}, evidence=policy, runtime=runtime)
    )
    assert seen == [policy or EvidencePolicy()] and out.scorer_version == SCORER + suffix
    assert folder.scorer_versions() == [out.scorer_version]
