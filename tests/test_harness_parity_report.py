"""The paired report's numbers for parity with the earlier research harness's report and breakdown,
on the 0-1 quality scale: per run the answered and judged counts, quality with unjudged answers as 0, web and model
cost per 1K tasks, budget refusals, the flagged share of web spend, median latency over every answer, the failed
answers, the five judge dimensions, method and provider shares of web calls, web calls per task and time budget
bands; per later run against the first the cost and latency change, the quality difference with its label, the gap
by question tool and win/tie/loss counts; and the lines ``webench check --rules`` prints for them."""

import re
from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic_settings import get_subcommand

from tests.fixtures import FakeClock, agent_response, model_turn, verdict, web_call
from tests.harness_fakes import TIMEOUT_ERROR, add_verdict, harness_answer, run_of, server_config, told_time
from tests.validation_fakes import data_sets
from webench import api
from webench.cli.commands import Commands
from webench.cli.settings import Check, Webench
from webench.harness.arms import QuestionBudget
from webench.harness.budgets import BUDGETS_FILE, BudgetsFile, Typical
from webench.harness.report import HarnessReport, paired_report
from webench.harness.run import HarnessAnswer, HarnessRun, RunPair, load_run
from webench.models import AgentConfig, Prompt, Step
from webench.store import RunFolder, append_jsonl
from webench.validation.manifest import open_validation

ROWS = [
    {"id": "s1", "tool": "search", "query": "Which river is longest?", "split": "test"},
    {"id": "s2", "tool": "search", "query": "Who wrote the 2026 report?", "split": "test"},
    {"id": "r1", "tool": "research", "query": "Compare the two largest moons.", "split": "test"},
    {"id": "r2", "tool": "research", "query": "Summarise the 2026 rail strikes.", "split": "test"},
    {"id": "e1", "tool": "extract", "query": "What does https://example.com say?", "split": "test"},
    {"id": "b1", "tool": "browse", "query": "Find the cheapest fare on https://air.example.", "split": "test"},
]
DIMS = ("factual_accuracy", "coverage", "result_quality", "sources_cited", "hallucination")
REFUSED = "refused: over the web budget"
TIME_BUDGETS = {"s1": 10.0, "s2": 25.0, "r1": 40.0, "r2": 50.0, "e1": 100.0, "b1": 150.0}


def six_folder(tmp_path: Path, name: str, agent: AgentConfig) -> Path:
    """A harness run folder of ROWS (two search, two research, one extract, one browse question), no answers."""
    path = tmp_path / name
    _, loaded = data_sets(tmp_path / f"{name}-data", ROWS)
    open_validation(
        path,
        loaded,
        prompts=[Prompt.model_validate(row) for row in ROWS],
        configs=[agent],
        requirements=[],
        versions={"webench": "0.1.0"},
        clock=FakeClock(),
    )
    return path


def write_time_budgets(path: Path) -> None:
    stored = BudgetsFile(
        source="/reference",
        cost_seed=1,
        time_seed=2,
        typical=Typical(cost_usd=0.5, time_s=60.0, answers=2),
        budgets={pid: QuestionBudget(cost_usd=0.5, time_s=time_s) for pid, time_s in TIME_BUDGETS.items()},
    )
    (path / BUDGETS_FILE).write_text(stored.model_dump_json())


def flagged(step: Step) -> Step:
    return step.model_copy(update={"flagged": True})


def all_dims(score: float) -> dict[str, float]:
    return dict.fromkeys(DIMS, score)


def first_folder(tmp_path: Path, agent: AgentConfig) -> Path:
    """The Nimble MCP run, per question: status, model cost, latency, web calls (method, cost, provider), dims.

    s1 ok      0.10  10 s  search 0.02 nimble, search 0.02 nimble          all 8
    s2 ok      0.10  20 s  extract 0.04 nimble (flagged stand-in price)    all 6
    r1 ok      0.20  40 s  search 0.02 nimble, search refused (no vendor)  5 each, sources_cited missing
    r2 ok      0.20  50 s  extract 0.04 nimble                             not judged
    e1 timeout 0.10 600 s  extract 0.04 nimble                             -
    b1 ok      0.10  30 s  extract 0.04 nimble                             all 7
    """
    path = six_folder(tmp_path, "first", agent)
    folder = RunFolder(path)
    responses = {
        "s1": agent_response(
            "s1",
            agent,
            steps=[
                model_turn(0.10, latency_s=10.0),
                web_call("search", 0.02, served_by="nimble"),
                web_call("search", 0.02, served_by="nimble"),
            ],
        ),
        "s2": agent_response(
            "s2",
            agent,
            steps=[model_turn(0.10, latency_s=20.0), flagged(web_call("extract", 0.04, served_by="nimble"))],
        ),
        "r1": agent_response(
            "r1",
            agent,
            steps=[
                model_turn(0.20, latency_s=40.0),
                web_call("search", 0.02, served_by="nimble"),
                web_call("search", None, served_by=None, error=REFUSED),
            ],
        ),
        "r2": agent_response(
            "r2", agent, steps=[model_turn(0.20, latency_s=50.0), web_call("extract", 0.04, served_by="nimble")]
        ),
        "e1": agent_response(
            "e1",
            agent,
            status="vendor_error",
            steps=[model_turn(0.10, latency_s=600.0), web_call("extract", 0.04, served_by="nimble")],
        ).model_copy(update={"error": TIMEOUT_ERROR}),
        "b1": agent_response(
            "b1", agent, steps=[model_turn(0.10, latency_s=30.0), web_call("extract", 0.04, served_by="nimble")]
        ),
    }
    dims = {
        "s1": all_dims(8.0),
        "s2": all_dims(6.0),
        "r1": {"factual_accuracy": 5.0, "coverage": 5.0, "result_quality": 5.0, "hallucination": 5.0},
        "b1": all_dims(7.0),
    }
    for prompt_id, response in responses.items():
        append_jsonl(folder.responses, response)
        if prompt_id in dims:
            add_verdict(path, verdict(response).model_copy(update={"dims": dims[prompt_id]}))
    return path


def later_folder(tmp_path: Path, agent: AgentConfig) -> Path:
    """The WebRouter run, per question: status, model cost, latency, web calls (method, cost, provider), dims.

    s1 ok           0.05  8 s  search 0.01 exa                                      all 9
    s2 ok           0.05 12 s  search 0.01 nimble                                   all 6
    r1 ok           0.10 30 s  research 0.05 parallel, extract 0.01 nimble          all 8
    r2 ok           0.10 40 s  research 0.05 parallel                               all 6
    e1 ok           0.05 20 s  extract 0.01 nimble                                  all 5
    b1 vendor_error 0.05 25 s  browse 0.02 browserbase                              -
    """
    path = six_folder(tmp_path, "later", agent)
    folder = RunFolder(path)
    responses = {
        "s1": agent_response(
            "s1", agent, steps=[model_turn(0.05, latency_s=8.0), web_call("search", 0.01, served_by="exa")]
        ),
        "s2": agent_response(
            "s2", agent, steps=[model_turn(0.05, latency_s=12.0), web_call("search", 0.01, served_by="nimble")]
        ),
        "r1": agent_response(
            "r1",
            agent,
            steps=[
                model_turn(0.10, latency_s=30.0),
                web_call("research", 0.05, served_by="parallel"),
                web_call("extract", 0.01, served_by="nimble"),
            ],
        ),
        "r2": agent_response(
            "r2", agent, steps=[model_turn(0.10, latency_s=40.0), web_call("research", 0.05, served_by="parallel")]
        ),
        "e1": agent_response(
            "e1", agent, steps=[model_turn(0.05, latency_s=20.0), web_call("extract", 0.01, served_by="nimble")]
        ),
        "b1": agent_response(
            "b1",
            agent,
            status="vendor_error",
            steps=[model_turn(0.05, latency_s=25.0), web_call("browse", 0.02, served_by="browserbase")],
        ),
    }
    dims = {"s1": 9.0, "s2": 6.0, "r1": 8.0, "r2": 6.0, "e1": 5.0}
    for prompt_id, response in responses.items():
        append_jsonl(folder.responses, response)
        if prompt_id in dims:
            add_verdict(path, verdict(response).model_copy(update={"dims": all_dims(dims[prompt_id])}))
    return path


def report_of(runs: Sequence[HarnessRun]) -> HarnessReport:
    """The paired report with each later run against the first."""
    pairs = [RunPair(first=runs[0], later=run) for run in runs[1:]]
    return paired_report(runs, pairs)


def study_report(tmp_path: Path) -> tuple[HarnessReport, str, str]:
    nimble, webrouter = server_config("nimble-mcp"), server_config("webrouter-mcp")
    first = load_run(first_folder(tmp_path, nimble))
    later = load_run(later_folder(tmp_path, webrouter))
    return report_of([first, later]), nimble.name, webrouter.name


def test_each_run_gives_counts_quality_with_unjudged_as_zero_costs_per_1k_and_failures(tmp_path: Path) -> None:
    report, nimble, webrouter = study_report(tmp_path)
    first, later = report.runs
    assert (first.config, later.config) == (nimble, webrouter)

    assert (first.asked, first.answered, first.judged) == (6, 5, 4)
    assert first.quality == pytest.approx(0.52)  # (0.8 + 0.6 + 0.5 + 0 + 0.7) / 5, r2 unjudged left out
    assert first.quality_unjudged_zero == pytest.approx(2.6 / 6)  # r2 counts 0
    assert first.web_per_1k_usd == pytest.approx(1000 * 0.22 / 6)
    assert first.model_per_1k_usd == pytest.approx(1000 * 0.8 / 6)
    assert first.refusals == 1
    assert first.flagged_share == pytest.approx(0.04 / 0.22)
    assert first.latency_p50_s == pytest.approx(30.0)  # ok answers only, unchanged
    assert first.latency_p50_all_s == pytest.approx(35.0)  # 10 20 30 40 50 600
    assert first.failed == {"e1": TIMEOUT_ERROR}
    assert first.web_calls_per_task == pytest.approx(8 / 6)  # the refused call counts

    assert (later.asked, later.answered, later.judged) == (6, 5, 5)
    assert later.quality == pytest.approx(3.4 / 6)
    assert later.quality_unjudged_zero == pytest.approx(3.4 / 6)
    assert later.web_per_1k_usd == pytest.approx(1000 * 0.16 / 6)
    assert later.model_per_1k_usd == pytest.approx(1000 * 0.4 / 6)
    assert later.refusals == 0
    assert later.flagged_share == pytest.approx(0.0)
    assert later.latency_p50_all_s == pytest.approx(22.5)  # 8 12 20 25 30 40
    assert later.failed == {"b1": "vendor_error: boom"}
    assert later.web_calls_per_task == pytest.approx(7 / 6)


def test_model_cost_per_1k_counts_only_answers_with_a_known_model_cost(tmp_path: Path) -> None:
    known = harness_answer("p0", model_cost_usd=0.3, web_cost_usd=0.1, latency_s=4.0)
    unknown = harness_answer("p1", model_cost_usd=None, web_cost_usd=0.3, latency_s=6.0)
    codex = run_of(
        tmp_path, "codex", server_config("nimble-mcp", harness="codex", model="gpt-6.2-sol"), [known, unknown]
    )
    nobody = run_of(tmp_path, "nobody", server_config("nimble-mcp", tag=".none"), [unknown.model_copy()])

    report = report_of([codex])
    only = report.runs[0]
    assert only.model_per_1k_usd == pytest.approx(300.0)
    assert only.web_per_1k_usd == pytest.approx(200.0)  # web cost is known for every answer
    assert only.latency_p50_all_s == pytest.approx(5.0)
    assert report_of([nobody]).runs[0].model_per_1k_usd is None


def test_each_later_run_gives_cost_and_p50_change_and_the_quality_difference_with_unjudged_as_zero(
    tmp_path: Path,
) -> None:
    report, _, _ = study_report(tmp_path)

    assert list(report.vs_first) == ["later"]
    pair = report.vs_first["later"]
    # total per 1K: 1000 x (0.8 + 0.22) / 6 = 170 then 1000 x (0.4 + 0.16) / 6 = 93.33: -45%
    assert pair.cost_change == "-45%"
    assert pair.p50_change == "-36%"  # 35 s then 22.5 s, over all answers
    # unjudged as 0 over all six: +0.1, 0, +0.3, +0.6, +0.5, -0.7
    assert pair.quality.n == 6
    assert pair.quality.mean_diff == pytest.approx(0.8 / 6)
    low, high = pair.quality.ci95
    assert low < 0 < high
    assert pair.label == "tie"
    # the existing comparison still leaves r2 (unjudged in the first run) out
    assert report.quality_vs_first["later"].n == 5
    assert report.quality_vs_first["later"].mean_diff == pytest.approx(0.04)


def test_cost_change_compares_total_cost_over_the_answers_with_a_known_model_cost(tmp_path: Path) -> None:
    first = run_of(
        tmp_path,
        "first",
        server_config("nimble-mcp", harness="codex", model="gpt-6.2-sol"),
        [
            harness_answer("p0", model_cost_usd=0.1, web_cost_usd=0.1),
            harness_answer("p1", model_cost_usd=None, web_cost_usd=1.0),
        ],
    )
    later = run_of(
        tmp_path,
        "later",
        server_config("webrouter-mcp", harness="codex", model="gpt-6.2-sol"),
        [harness_answer(p, model_cost_usd=0.1, web_cost_usd=0.1) for p in ("p0", "p1")],
    )

    pair = report_of([first, later]).vs_first["later"]

    # 0.2 per answer in both: p1's web cost has no model cost beside it, so it isn't half of a total
    assert pair.cost_change == "+0%"


def test_the_label_says_better_worse_or_tie_from_the_interval_and_n_a_under_five_pairs(tmp_path: Path) -> None:
    def judged(qualities: list[float]) -> list[HarnessAnswer]:
        return [harness_answer(f"p{i}", quality=q, judged=True, latency_s=10.0) for i, q in enumerate(qualities)]

    first = run_of(tmp_path, "first", server_config("nimble-mcp"), judged([0.5] * 5))
    better = run_of(tmp_path, "better", server_config("webrouter-mcp"), judged([0.6] * 5))
    worse = run_of(tmp_path, "worse", server_config("webrouter-mcp", tag=".worse"), judged([0.4] * 5))
    few = run_of(tmp_path, "few", server_config("webrouter-mcp", tag=".few"), judged([0.9] * 4))
    runs: list[HarnessRun] = [first, better, worse, few]

    report = report_of(runs)

    labels = {name: pair.label for name, pair in report.vs_first.items()}
    assert labels == {"better": "better", "worse": "worse", "few": "n/a"}
    assert report.vs_first["better"].quality.ci95 == pytest.approx((0.1, 0.1))
    assert report.vs_first["worse"].quality.mean_diff == pytest.approx(-0.1)
    # the first run's cost per 1K is 0 (no known model cost, no web cost): no change to give
    assert {pair.cost_change for pair in report.vs_first.values()} == {"n/a"}
    assert {pair.p50_change for pair in report.vs_first.values()} == {"+0%"}


def test_p50_change_is_n_a_when_the_first_run_median_is_zero(tmp_path: Path) -> None:
    first = run_of(
        tmp_path, "first", server_config("nimble-mcp"), [harness_answer(f"p{i}", quality=0.5) for i in range(5)]
    )
    later = run_of(
        tmp_path,
        "later",
        server_config("webrouter-mcp"),
        [harness_answer(f"p{i}", quality=0.5, latency_s=3.0, model_cost_usd=0.1) for i in range(5)],
    )

    pair = report_of([first, later]).vs_first["later"]

    assert (pair.p50_change, pair.cost_change, pair.label) == ("n/a", "n/a", "tie")


def test_each_run_gives_the_mean_of_each_judge_dimension_with_failed_as_zero(tmp_path: Path) -> None:
    report, _, _ = study_report(tmp_path)
    first, later = report.runs

    # s1 8, s2 6, r1 5 (sources_cited missing: 0), e1 failed: 0, b1 7; r2 unjudged left out; on 0-1
    assert first.dims == pytest.approx(
        {
            "factual_accuracy": 0.52,
            "coverage": 0.52,
            "result_quality": 0.52,
            "sources_cited": 0.42,
            "hallucination": 0.52,
        }
    )
    assert later.dims == pytest.approx(dict.fromkeys(DIMS, 3.4 / 6))  # 9 6 8 6 5 and b1 failed: 0


def test_each_later_run_gives_the_gap_by_question_tool_and_win_tie_loss(tmp_path: Path) -> None:
    report, _, _ = study_report(tmp_path)
    pair = report.vs_first["later"]

    # pairs with a quality on both sides (r2 left out): s1 +0.1, s2 0, r1 +0.3, e1 +0.5, b1 -0.7; total +0.2
    expected = {
        "search": (2, 0.7, 0.75, 0.05, 0.5),
        "research": (1, 0.5, 0.8, 0.3, 1.5),
        "extract": (1, 0.0, 0.5, 0.5, 2.5),
        "browse": (1, 0.7, 0.0, -0.7, -3.5),
    }
    assert sorted(pair.by_vertical) == sorted(expected)
    for vertical, (n, before, after, delta, share) in expected.items():
        gap = pair.by_vertical[vertical]
        assert gap.n == n, vertical
        assert (gap.first, gap.later, gap.delta, gap.share_of_gap) == pytest.approx((before, after, delta, share))
    assert (pair.win, pair.tie, pair.loss) == (3, 1, 1)


def test_win_tie_loss_counts_five_points_as_a_win_or_loss(tmp_path: Path) -> None:
    first = run_of(
        tmp_path,
        "first",
        server_config("nimble-mcp"),
        [harness_answer(f"p{i}", quality=q) for i, q in enumerate([0.5, 0.5, 0.55, 0.5, 0.5])],
    )
    later = run_of(
        tmp_path,
        "later",
        server_config("webrouter-mcp"),
        [harness_answer(f"p{i}", quality=q) for i, q in enumerate([0.55, 0.54, 0.5, 0.5, 0.9])],
    )

    pair = report_of([first, later]).vs_first["later"]

    assert (pair.win, pair.tie, pair.loss) == (2, 2, 1)  # +0.05 and +0.4 win, -0.05 loses
    assert list(pair.by_vertical) == ["search"]
    assert pair.by_vertical["search"].n == 5
    assert pair.by_vertical["search"].share_of_gap == pytest.approx(1.0)


def test_each_run_gives_method_and_provider_shares_of_web_calls_and_the_nimble_share(tmp_path: Path) -> None:
    report, _, _ = study_report(tmp_path)
    first, later = report.runs

    # over the calls a vendor served: the refused call has none
    assert first.method_shares == pytest.approx({"search": 3 / 7, "extract": 4 / 7})
    assert first.provider_shares == pytest.approx({"nimble": 1.0})
    assert first.nimble_share == pytest.approx(1.0)
    assert later.method_shares == pytest.approx({"search": 2 / 7, "research": 2 / 7, "extract": 2 / 7, "browse": 1 / 7})
    assert later.provider_shares == pytest.approx(
        {"exa": 1 / 7, "nimble": 3 / 7, "parallel": 2 / 7, "browserbase": 1 / 7}
    )
    assert later.nimble_share == pytest.approx(3 / 7)


def time_told_runs(tmp_path: Path) -> tuple[Path, Path, AgentConfig, AgentConfig]:
    nimble = told_time("nimble-mcp", time_budget="told")
    webrouter = told_time("webrouter-mcp", time_budget="told")
    first, later = first_folder(tmp_path, nimble), later_folder(tmp_path, webrouter)
    for path in (first, later):
        write_time_budgets(path)
    return first, later, nimble, webrouter


def bands_of(report: HarnessReport, index: int) -> list[tuple[str, int, float]]:
    return [(band.band, band.answers, band.stopped_share) for band in report.runs[index].time_bands]


def test_a_time_told_run_gives_time_budget_bands_with_counts_and_stopped_shares(tmp_path: Path) -> None:
    first, later, _, _ = time_told_runs(tmp_path)

    report = report_of([load_run(first), load_run(later)])

    # budgets 10, 25, 40, 50, 100, 150 s; a band holds its lower bound; e1 (100 s) stopped in the first run
    assert bands_of(report, 0) == [
        ("0-25s", 1, 0.0),
        ("25-50s", 2, 0.0),
        ("50-100s", 1, 0.0),
        ("100s and over", 2, 0.5),
    ]
    assert bands_of(report, 1) == [
        ("0-25s", 1, 0.0),
        ("25-50s", 2, 0.0),
        ("50-100s", 1, 0.0),
        ("100s and over", 2, 0.0),
    ]
    untold, _, _ = study_report(tmp_path / "untold")
    assert [run.time_bands for run in untold.runs] == [[], []]


def test_check_rules_prints_the_label_line_and_the_time_band_lines(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first, later, _, _ = time_told_runs(tmp_path / "runs")
    root = tmp_path / "repo"
    root.mkdir()
    (root / "harness_rules.toml").write_text(
        '[[rule_set]]\nname = "report-only"\ndescription = "no gate"\n'
        'rules = [{ kind = "answered_share", min = 0.0 }]\n'
    )
    args = ["check", "--rules", "report-only", "--run", str(first), "--run", str(later)]
    command = get_subcommand(Webench(_cli_parse_args=args), is_required=True)
    assert isinstance(command, Check)

    code = Commands(api, root, {}).check(command)

    out = capsys.readouterr().out
    lines = out.splitlines()
    assert code == 0, out
    label = [line for line in lines if line.startswith("later vs first:") and "tie" in line]
    assert label, out
    assert "-45%" in label[0] and "-36%" in label[0], label[0]
    for name, stopped in ((first.name, "50%"), (later.name, "0%")):
        band = [line for line in lines if line.startswith(f"{name} ") and "100s and over" in line]
        assert len(band) == 1, out
        assert re.search(r"\b2\b", band[0]) and re.search(rf"(?<!\d){stopped}", band[0]), band[0]
        assert any(line.startswith(f"{name} ") and "0-25s" in line for line in lines), out


@pytest.mark.parametrize(("min_share", "code"), [(0.8, 0), (1.0, 1)])
def test_check_rules_exits_1_when_a_rule_fails_and_0_when_every_rule_passes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], min_share: float, code: int
) -> None:
    first = first_folder(tmp_path / "runs", server_config("nimble-mcp"))  # 5 of 6 answered
    later = later_folder(tmp_path / "runs", server_config("webrouter-mcp"))  # 5 of 6 answered
    root = tmp_path / "repo"
    root.mkdir()
    (root / "harness_rules.toml").write_text(
        f'[[rule_set]]\nname = "gate"\ndescription = "answered share"\n'
        f'rules = [{{ kind = "answered_share", min = {min_share} }}]\n'
    )
    args = ["check", "--rules", "gate", "--run", str(first), "--run", str(later)]
    command = get_subcommand(Webench(_cli_parse_args=args), is_required=True)
    assert isinstance(command, Check)

    found = Commands(api, root, {}).check(command)

    out = capsys.readouterr().out
    assert found == code, out
    verdict = "PASS" if code == 0 else "FAIL"
    assert f"answered_share first: {verdict}" in out, out
    assert f"answered_share later: {verdict}" in out, out
