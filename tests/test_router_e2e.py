"""`webench router e2e` on invented pairs: each policy scored offline from one run's judged Search and Research
answers, the random split at a router's own research share, and the command around them."""

import json
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import SCORER, T0, manifest, prompt, response, verdict
from tests.router_fakes import (
    BENCHMARK_ROWS,
    RELEASE_TOML,
    row,
    write_datasets,
    write_jsonl,
    write_manifest,
    write_release,
)
from webench.api.router_build import BuildToolTableRequest, build_stage2, build_tool_table
from webench.cli import __main__ as cli
from webench.errors import NotAPairedRun, ThresholdSweepUnavailable
from webench.hashing import sha256_hex
from webench.models import Prompt, Response, RunManifest, Verdict
from webench.report.board import RunData
from webench.router import e2e
from webench.router.e2e import (
    ROUTER_E2E_FILE,
    Answer,
    Pair,
    RouterE2ERequest,
    Side,
    paired_answers,
    random_split,
    router_e2e,
    score_policies,
)
from webench.rules import final_responses, fully_correct
from webench.store import RunFolder, append_jsonl
from webench.store.folder import write_prompts

SEARCH, RESEARCH = "nimble.search@base", "nimble.research@medium"
ROUTER_E2E = """
[router_eval]
benchmark_test = "test.jsonl"

[router_e2e]
seed = 0
resamples = 200
"""

STAGE2 = """
[stage2]
version = "0.2.0"
inputs = ["train.jsonl", "train_synthetic.jsonl"]
labels = ["search", "extract", "research", "browse"]
benchmark_slice = "benchmark"
extra_sources = ["synthetic"]
excluded_sources = ["licensed_out"]
question_runs = ["first", "second"]
test_question_runs = ["held"]
features = ["answer_type", "constraints"]
research_label = "research"
question_weight = 0.3
min_term_rows = 2
regularization_c = 4.0
max_iterations = 4000
tolerance = 0.0001
threshold = 0.5
"""


def answer(quality: float, *, cost: float | None, latency: float, correct: bool = False) -> Answer:
    return Answer(quality=quality, fully_correct=correct, cost_usd=cost, latency_s=latency)


def pair(prompt_id: str, search: float, research: float, *, correct: tuple[bool, bool] = (False, False)) -> Pair:
    return Pair(
        prompt_id=prompt_id,
        query=f"question {prompt_id}",
        search=answer(search, cost=0.02, latency=5.0, correct=correct[0]),
        research=answer(research, cost=0.10, latency=100.0, correct=correct[1]),
    )


FOUR = [
    pair("q1", 0.6, 0.9, correct=(False, True)),
    pair("q2", 0.8, 0.7, correct=(True, False)),
    pair("q3", 0.5, 0.5),
    pair("q4", 1.0, 0.6, correct=(True, False)),
]
FIXED: dict[str, Side] = {"q1": "research", "q2": "search", "q3": "research", "q4": "search"}


def _by_name(pairs: list[Pair], routed: dict[str, dict[str, Side]]) -> dict[str, Any]:
    return {p.name: p for p in score_policies(pairs, routed, seed=0, resamples=200)}


def test_policies_give_the_hand_computed_means_costs_and_research_shares() -> None:
    policies = _by_name(FOUR, {"fixed": FIXED})
    assert list(policies) == ["always_search", "fixed", "always_research", "best"]
    expected = {
        "always_search": (0.725, 0.5, 0.0, 0.02, 5.0),
        "fixed": (0.8, 0.75, 0.5, 0.06, 52.5),
        "always_research": (0.675, 0.25, 1.0, 0.10, 100.0),
        "best": (0.8, 0.75, 0.25, 0.04, 5.0),
    }
    for name, (quality, correct, share, cost, p50) in expected.items():
        p = policies[name]
        assert p.n == 4
        assert p.quality == pytest.approx(quality)
        assert p.fully_correct == pytest.approx(correct)
        assert p.research_share == pytest.approx(share)
        assert p.cost_per_question_usd == pytest.approx(cost)
        assert p.p50_latency_s == pytest.approx(p50)
    assert policies["always_search"].vs_search is None
    assert policies["fixed"].vs_search.mean_diff == pytest.approx(0.075)
    assert policies["always_research"].vs_search.mean_diff == pytest.approx(-0.05)


def test_best_per_question_keeps_search_on_a_tie() -> None:
    assert _by_name(FOUR, {})["best"].research_share == pytest.approx(0.25)


def _without_search_cost(p: Pair) -> Pair:
    return p.model_copy(update={"search": p.search.model_copy(update={"cost_usd": None})})


def test_every_policy_costs_the_same_questions_those_with_both_costs_known() -> None:
    q1_search_cost_unknown = [_without_search_cost(FOUR[0]), *FOUR[1:]]
    policies = _by_name(q1_search_cost_unknown, {"fixed": FIXED})
    assert {p.costed for p in policies.values()} == {3}
    assert policies["always_search"].cost_per_question_usd == pytest.approx(0.02)
    assert policies["always_research"].cost_per_question_usd == pytest.approx(0.10)
    assert policies["fixed"].cost_per_question_usd == pytest.approx((0.02 + 0.10 + 0.02) / 3)


def test_no_question_with_both_costs_known_is_no_cost_for_any_policy() -> None:
    policies = _by_name([_without_search_cost(p) for p in FOUR], {"fixed": FIXED})
    assert {(p.cost_per_question_usd, p.costed) for p in policies.values()} == {(None, 0)}


def test_random_split_at_half_the_questions_averages_to_the_expected_value() -> None:
    pairs = [pair(f"q{i}", 0.5, 0.9) for i in range(10)]
    picks: dict[str, Side] = {p.prompt_id: ("research" if i < 5 else "search") for i, p in enumerate(pairs)}
    split = random_split(pairs, picks, router="fixed", seed=0, resamples=200)
    assert split.research_share == pytest.approx(0.5)
    assert split.random_quality == pytest.approx(0.7, abs=0.005)
    assert split.vs_random.mean_diff == pytest.approx(0.0, abs=1e-12)
    assert split.vs_random.ci95 == pytest.approx((0.0, 0.0), abs=1e-12)


def test_random_split_is_seeded_and_finds_signal_in_good_picks() -> None:
    pairs = [pair(f"q{i}", 0.4 + 0.05 * i, 0.9 - 0.05 * i) for i in range(12)]
    good: dict[str, Side] = {
        p.prompt_id: ("research" if p.research.quality > p.search.quality else "search") for p in pairs
    }
    first = random_split(pairs, good, router="fixed", seed=3, resamples=300)
    assert first == random_split(pairs, good, router="fixed", seed=3, resamples=300)
    assert first.vs_random.mean_diff > 0 and first.vs_random.significant
    assert first.vs_random.ci95 != random_split(pairs, good, router="fixed", seed=4, resamples=300).vs_random.ci95


def test_random_split_is_the_average_one_so_its_range_holds_no_luck_of_a_single_split() -> None:
    """A redraw holds one question twice, and the router then equals any split, or each question once: research there
    adds 0.5 a question to the router's pick and 0.25 to the average split that sends half of them."""
    pairs = [pair("gains", 0.0, 1.0), pair("same", 0.0, 0.0)]
    picks: dict[str, Side] = {"gains": "research", "same": "search"}
    split = random_split(pairs, picks, router="fixed", seed=0, resamples=400)
    assert split.random_quality == pytest.approx(0.25)
    assert split.vs_random.mean_diff == pytest.approx(0.25)
    assert split.vs_random.ci95 == pytest.approx((0.0, 0.25))


def test_fully_correct_is_each_of_the_three_dims_at_nine() -> None:
    ok = response("q1", SEARCH)
    assert fully_correct(verdict(ok, factual_accuracy=9.0, coverage=9.0, hallucination=9.0))
    assert not fully_correct(verdict(ok, factual_accuracy=9.0, coverage=8.9, hallucination=9.0))
    assert not fully_correct(verdict(ok, factual_accuracy=10.0, coverage=10.0))


def _run(prompts: list[Prompt], responses: list[Response], verdicts: list[Verdict]) -> RunData:
    finals = final_responses(responses)
    return RunData(manifest(SEARCH, RESEARCH), prompts, finals, SCORER, {v.response_id: v for v in verdicts})


def test_a_question_missing_an_answer_or_a_score_is_left_out_and_counted() -> None:
    prompts = [prompt(f"q{i}", "search") for i in range(1, 5)]
    responses = [
        s1 := response("q1", SEARCH, writer_s=2.0, writer_cost=0.001),
        r1 := response("q1", RESEARCH, cost=0.1, vendor_s=90.0),
        response("q2", SEARCH),
        s3 := response("q3", SEARCH),
        response("q3", RESEARCH, status="vendor_error"),
        s4 := response("q4", SEARCH),
        response("q4", RESEARCH),
    ]
    verdicts = [
        verdict(s1, factual_accuracy=9.0, coverage=9.0, hallucination=9.0),
        verdict(r1, coverage=5.0),
        verdict(s3),
        verdict(s4),
    ]
    pairs, left_out = paired_answers(_run(prompts, responses, verdicts), SEARCH, RESEARCH)
    assert [p.prompt_id for p in pairs] == ["q1"]
    assert left_out == {"no_research_answer": 2, "unscored": 1}
    (only,) = pairs
    assert only.search == Answer(quality=0.9, fully_correct=True, cost_usd=0.011, latency_s=3.0)
    assert only.research == Answer(quality=0.5, fully_correct=False, cost_usd=0.1, latency_s=90.0)


@pytest.mark.parametrize(
    ("text", "expected_queries"),
    [("News on {today}?", []), ("Who discovered penicillin?", ["Who discovered penicillin?"])],
)
def test_answers_from_different_days_pair_only_when_the_rendered_question_matches(
    text: str, expected_queries: list[str]
) -> None:
    search = response("q1", SEARCH)
    research = response("q1", RESEARCH).model_copy(update={"started_at": T0 + timedelta(days=1)})
    run = _run([prompt("q1", text=text)], [search, research], [verdict(search), verdict(research)])
    pairs, left_out = paired_answers(run, SEARCH, RESEARCH)
    assert [p.query for p in pairs] == expected_queries
    assert left_out == ({} if expected_queries else {"different_questions": 1})


@pytest.mark.parametrize(
    ("vendor", "instructions", "task", "schema", "expected_count"),
    [
        ("nimble", "Check as of {today}", "List companies", {}, 0),
        ("nimble", "Check filings", "List companies on {today}", {}, 0),
        ("parallel", "Check as of {today}", "List companies", {}, 0),
        ("nimble", "Check filings", "List companies", {}, 1),
        ("nimble", "Check as of {today}", "List companies", None, 1),
        ("exa", "Check as of {today}", "List companies", {}, 1),
    ],
)
def test_cross_day_pairs_follow_the_research_vendors_request(
    vendor: str, instructions: str, task: str, schema: dict[str, Any] | None, expected_count: int
) -> None:
    search, research = f"{vendor}.search@base", f"{vendor}.research@medium"
    question = prompt("q1", text="Company list", instructions=instructions, task=task, output_schema=schema)
    first = response("q1", search)
    second = response("q1", research).model_copy(update={"started_at": T0 + timedelta(days=1)})
    run = RunData(
        manifest(search, research),
        [question],
        final_responses([first, second]),
        SCORER,
        {r.response_id: verdict(r) for r in (first, second)},
    )
    pairs, left_out = paired_answers(run, search, research)
    assert len(pairs) == expected_count
    assert left_out == ({} if expected_count else {"different_questions": 1})


def test_a_partly_priced_answer_has_no_comparable_cost() -> None:
    search = response("q1", SEARCH, writer_s=2.0, writer_cost=0.001)
    search = search.model_copy(
        update={"steps": [search.steps[0], search.steps[1].model_copy(update={"cost_usd": None})]}
    )
    research = response("q1", RESEARCH, cost=0.1)
    run = _run([prompt("q1", "search")], [search, research], [verdict(search), verdict(research)])
    [pair], _ = paired_answers(run, SEARCH, RESEARCH)
    assert pair.search.cost_usd is None
    assert pair.research.cost_usd == 0.1


def test_a_question_still_pending_for_one_config_and_never_asked_of_the_other_is_counted() -> None:
    prompts = [prompt("q1", "search"), prompt("q2", "search"), prompt("never-asked", "search")]
    responses = [
        s1 := response("q1", SEARCH),
        r1 := response("q1", RESEARCH),
        response("q2", RESEARCH, status="pending"),
    ]
    run = _run(prompts, responses, [verdict(s1), verdict(r1)])
    pairs, left_out = paired_answers(run, SEARCH, RESEARCH)
    assert [p.prompt_id for p in pairs] == ["q1"]
    assert left_out == {"no_search_answer": 1}


def test_a_routed_extract_or_browse_falls_back_to_search() -> None:
    assert e2e.side("extract") == "search" and e2e.side("browse") == "search"
    assert e2e.side("research") == "research" and e2e.side("search") == "search"


# --- the command ------------------------------------------------------------------------------------------------------


def write_run(folder: Path, configs: tuple[str, ...] = (SEARCH, RESEARCH)) -> Path:
    run = RunFolder(folder)
    folder.mkdir(parents=True)
    run.manifest.write_text(manifest(*configs).model_dump_json())
    questions = [
        prompt("q1", "search", text="What happened on {today}?"),
        prompt("q2", "research", text="Write a report comparing the top 5 phone makers"),
        prompt("q3", "search", text="What is the capital of France?"),
    ]
    write_prompts(run, questions, clock=_Clock())
    run.verdicts(SCORER).parent.mkdir(parents=True)
    for q in questions:
        for name, quality in zip(configs, (6.0, 9.0), strict=False):
            answered = response(q.id, name)
            if name == SEARCH and q.id == "q1":
                answered = answered.model_copy(update={"asked_at": T0, "started_at": T0 + timedelta(days=1)})
            append_jsonl(run.responses, answered)
            append_jsonl(run.verdicts(SCORER), verdict(answered, coverage=quality))
    return folder


class _Clock:
    def now(self) -> Any:
        return T0


def build_candidate(
    tmp_path: Path, settings: str = ROUTER_E2E, extra_rows: Sequence[dict[str, Any]] = (), *, depth: bool = False
) -> tuple[Path, Path]:
    text = RELEASE_TOML.replace("min_count = 2", "min_count = 1") + (STAGE2 if depth else "") + settings
    release = write_release(tmp_path / "release.toml", text)
    datasets = write_datasets(tmp_path / "data")
    write_jsonl(datasets / "train.jsonl", [*BENCHMARK_ROWS, *extra_rows])
    if depth:
        datasets = _add_depth_inputs(datasets)
    else:
        write_manifest(datasets)
    request = BuildToolTableRequest(
        datasets=str(datasets),
        cache=tmp_path / "cache",
        out=tmp_path / "candidate",
        release=release,
        trained_at=date(2026, 12, 1),
    )
    build_tool_table(tmp_path, request)
    if depth:
        build_stage2(tmp_path, request)
    return tmp_path / "candidate", release


def _add_depth_inputs(datasets: Path) -> Path:
    questions = {
        "first": [
            {"query": "Compare electric cars", "tool": "research"},
            {"query": "Held out question?", "tool": "search"},
        ],
        "second": [
            {"query": "compare ELECTRIC cars!", "tool": "research"},
            {"query": "What is the capital of France?", "tool": "search"},
        ],
        "held": [{"query": "held-out QUESTION", "tool": "search"}],
    }
    names = ["train.jsonl", "train_synthetic.jsonl"]
    for run, rows in questions.items():
        name = f"v2/{run}/kept.jsonl"
        (datasets / name).parent.mkdir(parents=True)
        write_jsonl(datasets / name, rows)
        names.append(name)
    return write_manifest(datasets, names)


def test_the_command_scores_every_policy_and_writes_router_e2e_json(tmp_path: Path) -> None:
    candidate, release = build_candidate(tmp_path)
    run = write_run(tmp_path / "run")
    outcome = router_e2e(RouterE2ERequest(run=run, candidate=candidate, release=release))
    assert outcome.file == run / ROUTER_E2E_FILE
    data = json.loads(outcome.file.read_bytes())
    assert (data["search_config"], data["research_config"], data["n"]) == (SEARCH, RESEARCH, 3)
    assert [p["name"] for p in data["policies"]] == ["always_search", "table", "always_research", "best"]
    assert [s["router"] for s in data["random_splits"]] == ["table"]
    assert data["candidate_files"] and data["scorer_version"] == SCORER
    assert (data["seed"], data["resamples"]) == (0, 200)


def test_a_question_the_table_ranks_browse_first_for_gets_its_next_tool(tmp_path: Path) -> None:
    """WebRouter runs with browse held back unless its caller turns it on, so the row's next tool is what runs."""
    browse_first = [row("alpha", "browse", f"Write a report comparing the top {n} tablets") for n in (6, 7)]
    candidate, release = build_candidate(tmp_path, extra_rows=browse_first)
    result = router_e2e(RouterE2ERequest(run=write_run(tmp_path / "run"), candidate=candidate, release=release)).result
    table = next(p for p in result.policies if p.name == "table")
    assert table.research_share == pytest.approx(1 / 3)


def test_threshold_sweep_scores_depth_thresholds_without_changing_the_candidate(tmp_path: Path) -> None:
    candidate, release = build_candidate(tmp_path, depth=True)
    before = (candidate / "stage2.json").read_bytes()
    run = write_run(tmp_path / "run")
    request = RouterE2ERequest(run=run, candidate=candidate, release=release, threshold_sweep=(0.01, 0.99))
    result = router_e2e(request).result
    assert (candidate / "stage2.json").read_bytes() == before
    assert [row.threshold for row in result.threshold_sweep] == [0.01, 0.99]
    assert [row.policy.name for row in result.threshold_sweep] == ["two_stage@0.01", "two_stage@0.99"]
    assert {row.random_split.router for row in result.threshold_sweep} == {"two_stage@0.01", "two_stage@0.99"}
    assert all(row.policy.n == result.n for row in result.threshold_sweep)
    assert result.threshold_sweep[0].policy.research_share > result.threshold_sweep[1].policy.research_share


def test_threshold_sweep_needs_a_depth_model(tmp_path: Path) -> None:
    candidate, release = build_candidate(tmp_path)
    request = RouterE2ERequest(
        run=write_run(tmp_path / "run"), candidate=candidate, release=release, threshold_sweep=(0.7,)
    )
    with pytest.raises(ThresholdSweepUnavailable, match="stage2"):
        router_e2e(request)


def test_threshold_sweep_rejects_values_outside_probability_range(tmp_path: Path) -> None:
    candidate, release = build_candidate(tmp_path, depth=True)
    request = RouterE2ERequest(
        run=write_run(tmp_path / "run"), candidate=candidate, release=release, threshold_sweep=(0.0, 1.0)
    )
    with pytest.raises(ThresholdSweepUnavailable, match="0 < threshold < 1"):
        router_e2e(request)


def test_out_in_a_folder_that_is_not_there_yet_is_written(tmp_path: Path) -> None:
    candidate, release = build_candidate(tmp_path)
    out = tmp_path / "reports" / "new" / ROUTER_E2E_FILE
    request = RouterE2ERequest(run=write_run(tmp_path / "run"), candidate=candidate, release=release, out=out)
    assert router_e2e(request).file == out
    assert json.loads(out.read_bytes())["n"] == 3
    assert router_e2e(request).file == out


@pytest.mark.parametrize(
    "input_name",
    [
        "run/run.json",
        "run/prompts.jsonl",
        "run/responses.jsonl",
        f"run/verdicts/{SCORER}.jsonl",
        "candidate/candidate.json",
        "candidate/tool_table.json",
        "release.toml",
    ],
)
def test_cli_refuses_to_replace_a_scoring_input(
    tmp_path: Path, input_name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    candidate, release = build_candidate(tmp_path)
    run = write_run(tmp_path / "run")
    out = tmp_path / input_name
    before = out.read_bytes()
    args = ["router", "e2e", "--run", str(run), "--candidate", str(candidate), "--release", str(release)]
    status = cli.run([*args, "--out", str(out)], root=tmp_path)
    assert out.read_bytes() == before
    assert status == 2 and "--out" in capsys.readouterr().err


@pytest.mark.parametrize("output", ["other_verdicts", "evaluation"])
def test_cli_preserves_other_scorers_and_candidate_evaluations(tmp_path: Path, output: str) -> None:
    candidate, release = build_candidate(tmp_path)
    run = write_run(tmp_path / "run")
    folder = RunFolder(run)
    if output == "other_verdicts":
        path = folder.verdicts("other")
        path.write_bytes(folder.verdicts(SCORER).read_bytes())
    else:
        path = candidate / "router_eval.json"
        path.write_bytes(b'{"result": 1}')
        manifest = candidate / "candidate.json"
        recorded = json.loads(manifest.read_bytes())
        recorded["evaluations"] = {path.name: sha256_hex(path.read_bytes())}
        manifest.write_text(json.dumps(recorded))
    before = path.read_bytes()
    args = ["router", "e2e", "--run", str(run), "--candidate", str(candidate), "--release", str(release)]
    assert cli.run([*args, "--scorer-version", SCORER, "--out", str(path)], root=tmp_path) == 2
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "relative_path,existing",
    [
        ("run/raw/vendor.jsonl", True),
        ("run/locks/responses.jsonl.lock", True),
        ("run/locks/responses.jsonl.lock.takeover", True),
        ("run/verdicts/locks/scorer.jsonl.lock", True),
        ("run/verdicts/future.jsonl", False),
        ("candidate/router_eval.json", False),
        ("candidate/ROUTER_EVAL.JSON", False),
    ],
)
def test_report_preserves_reserved_run_and_candidate_paths(
    tmp_path: Path, relative_path: str, existing: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    candidate, release = build_candidate(tmp_path)
    run = write_run(tmp_path / "run")
    out = tmp_path / relative_path
    if existing:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"saved data")
    args = ["router", "e2e", "--run", str(run), "--candidate", str(candidate), "--release", str(release)]
    assert cli.run([*args, "--out", str(out)], root=tmp_path) == 2
    assert "--out" in capsys.readouterr().err
    if existing:
        assert out.read_bytes() == b"saved data"
    else:
        assert not out.exists()


def test_report_refuses_symlinked_verdict_directory(tmp_path: Path) -> None:
    candidate, release = build_candidate(tmp_path)
    run = write_run(tmp_path / "run")
    alias = tmp_path / "verdict-alias"
    alias.symlink_to(run / "verdicts", target_is_directory=True)
    out = alias / "future.jsonl"
    args = ["router", "e2e", "--run", str(run), "--candidate", str(candidate), "--release", str(release)]
    assert cli.run([*args, "--out", str(out)], root=tmp_path) == 2
    assert not out.exists()


def test_report_preserves_hardlinked_raw_data(tmp_path: Path) -> None:
    candidate, release = build_candidate(tmp_path)
    run = write_run(tmp_path / "run")
    raw = RunFolder(run).raw("vendor")
    raw.parent.mkdir()
    raw.write_bytes(b"saved data")
    out = tmp_path / "raw-alias"
    out.hardlink_to(raw)
    args = ["router", "e2e", "--run", str(run), "--candidate", str(candidate), "--release", str(release)]
    assert cli.run([*args, "--out", str(out)], root=tmp_path) == 2
    assert raw.read_bytes() == b"saved data" and out.samefile(raw)


@pytest.mark.parametrize("alias", ["symlink", "directory_symlink", "case", "hardlink"])
def test_report_refuses_aliases_of_an_input(tmp_path: Path, alias: str) -> None:
    candidate, release = build_candidate(tmp_path)
    run = write_run(tmp_path / "run")
    original = RunFolder(run).responses
    out = tmp_path / "alias"
    if alias == "symlink":
        out.symlink_to(original)
    elif alias == "directory_symlink":
        out.symlink_to(run, target_is_directory=True)
        out = out / original.name
    elif alias == "hardlink":
        out.hardlink_to(original)
    else:
        out = original.with_name(original.name.upper())
        if not out.exists():
            pytest.skip("case-sensitive filesystem")
    before = original.read_bytes()
    args = ["router", "e2e", "--run", str(run), "--candidate", str(candidate), "--release", str(release)]
    status = cli.run([*args, "--out", str(out)], root=tmp_path)
    assert original.read_bytes() == before and out.samefile(original)
    assert status == 2


def test_a_release_that_names_no_label_evaluation_still_scores(tmp_path: Path) -> None:
    candidate, release = build_candidate(tmp_path, settings="")
    result = router_e2e(RouterE2ERequest(run=write_run(tmp_path / "run"), candidate=candidate, release=release)).result
    assert [p.name for p in result.policies] == ["always_search", "table", "always_research", "best"]
    assert (result.seed, result.resamples) == (0, 2000)


def test_a_config_asked_under_two_versions_is_refused_as_changed_not_as_unnamed(tmp_path: Path) -> None:
    candidate, release = build_candidate(tmp_path)
    run = write_run(tmp_path / "run")
    recorded = RunManifest.model_validate_json(RunFolder(run).manifest.read_text())
    again = next(entry for entry in recorded.vendor_configs.values() if entry.name == SEARCH)
    changed = recorded.model_copy(update={"vendor_configs": {**recorded.vendor_configs, "another-hash": again}})
    RunFolder(run).manifest.write_text(changed.model_dump_json())
    with pytest.raises(NotAPairedRun, match="changed between runs"):
        router_e2e(RouterE2ERequest(run=run, candidate=candidate, release=release, search_config=SEARCH))


class SpyRouters:
    def __init__(self) -> None:
        self.asked: list[str] = []

    def route(self, query: str) -> dict[str, str]:
        self.asked.append(query)
        return {"table": "research", "two_stage": "search"}


def test_the_router_is_loaded_once_and_asked_once_per_question(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    candidate, release = build_candidate(tmp_path)
    run = write_run(tmp_path / "run")
    spy, loads = SpyRouters(), []

    def load(folder: Path, release: Any, path: Path) -> tuple[SpyRouters, dict[str, str]]:
        loads.append((folder, path))
        return spy, {}

    monkeypatch.setattr(e2e, "load_routers", load)
    result = router_e2e(RouterE2ERequest(run=run, candidate=candidate, release=release)).result
    assert loads == [(candidate, release)]
    assert spy.asked == [
        "What happened on 2026-11-24?",
        "Write a report comparing the top 5 phone makers",
        "What is the capital of France?",
    ]
    names = [p.name for p in result.policies]
    assert names == ["always_search", "table", "two_stage", "always_research", "best"]
    table = next(p for p in result.policies if p.name == "table")
    assert table.research_share == 1.0


def test_the_report_cites_the_release_and_candidate_read_not_ones_written_since(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    candidate, release = build_candidate(tmp_path)
    read = release.read_bytes()

    def load(folder: Path, parsed: Any, path: Path) -> tuple[SpyRouters, dict[str, str]]:
        path.write_bytes(read + b"\n# edited while scoring\n")
        return SpyRouters(), {"tool_table.json": "the-sha256-checked"}

    monkeypatch.setattr(e2e, "load_routers", load)
    result = router_e2e(RouterE2ERequest(run=write_run(tmp_path / "run"), candidate=candidate, release=release)).result
    assert result.release_sha256 == sha256_hex(read)
    assert result.candidate_files == {"tool_table.json": "the-sha256-checked"}


def test_the_candidate_files_cited_are_the_ones_its_candidate_json_records(tmp_path: Path) -> None:
    candidate, release = build_candidate(tmp_path)
    result = router_e2e(RouterE2ERequest(run=write_run(tmp_path / "run"), candidate=candidate, release=release)).result
    recorded = json.loads((candidate / "candidate.json").read_bytes())["files"]
    assert result.candidate_files == recorded
    assert result.candidate_files["tool_table.json"] == sha256_hex((candidate / "tool_table.json").read_bytes())


def test_a_run_without_one_search_and_one_research_config_of_one_vendor_is_refused(tmp_path: Path) -> None:
    candidate, release = build_candidate(tmp_path)
    for i, configs in enumerate([(SEARCH,), (SEARCH, "exa.research@low"), (SEARCH, "exa.search@low", RESEARCH)]):
        run = write_run(tmp_path / f"run{i}", configs)
        with pytest.raises(NotAPairedRun):
            router_e2e(RouterE2ERequest(run=run, candidate=candidate, release=release))


def test_naming_the_pair_picks_it_from_a_run_with_more_configs(tmp_path: Path) -> None:
    candidate, release = build_candidate(tmp_path)
    run = write_run(tmp_path / "run", (SEARCH, RESEARCH, "nimble.search@low"))
    request = RouterE2ERequest(run=run, candidate=candidate, release=release, search_config=SEARCH)
    assert router_e2e(request).result.search_config == SEARCH


def test_cli_prints_the_policy_table(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    candidate, release = build_candidate(tmp_path)
    run = write_run(tmp_path / "run")
    argv = ["router", "e2e", "--run", str(run), "--candidate", str(candidate), "--release", str(release)]
    assert cli.run(argv, root=tmp_path) == 0
    output = capsys.readouterr().out
    assert "always_search" in output and "vs random" in output
    assert "both costs known" not in output  # every answer here has a cost
    assert f"wrote {run / ROUTER_E2E_FILE}" in output


def test_cli_prints_threshold_sweep(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    candidate, release = build_candidate(tmp_path, depth=True)
    run = write_run(tmp_path / "run")
    argv = [
        "router",
        "e2e",
        "--run",
        str(run),
        "--candidate",
        str(candidate),
        "--release",
        str(release),
        "--threshold-sweep",
        "0.5",
        "0.7",
    ]
    assert cli.run(argv, root=tmp_path) == 0
    output = capsys.readouterr().out
    assert "threshold sweep" in output
    assert "0.70" in output
