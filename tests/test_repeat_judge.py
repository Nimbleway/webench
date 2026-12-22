"""The repeat judge pass: a seeded sample of scored answers judged again, apart from the first pass, and the judge's
per-answer noise from the two passes. Offline: the fake judge, invented rows."""

import json
import math
import shutil
import threading
from collections import Counter
from decimal import localcontext
from pathlib import Path
from typing import Any

import pytest
import web_evals

from tests.fixtures import SCORER, FakeClock, manifest, prompt, response, verdict
from tests.judge_fakes import FakeEvidence, FakeJudge, dims, scorer, vendor_of, write_run
from webench import api
from webench.api import Runtime
from webench.errors import RepeatSampleChanged, ScoringStopped
from webench.models import Response, Verdict, Vertical
from webench.report.board import load_run
from webench.report.noise import render_noise
from webench.rules import response_quality
from webench.scoring import run as scoring_run
from webench.scoring.judge_shapes import JudgeInput, Usage
from webench.scoring.protocol import EvidenceRecord, ScoreItem
from webench.scoring.repeat import NoiseTool, Repeat, judge_noise_by_tool, pick_sample, score_repeat
from webench.scoring.run import score_run
from webench.scoring.store import JudgePass, first_pass, repeat_pass, repeat_sample_path, write_evidence
from webench.spend import SpendMeter
from webench.stats import JudgeNoise, judge_noise
from webench.store import RunFolder, read_jsonl

CONFIGS = ("exa.research@high", "nimble.research@high", "parallel.research@high")


def answer(pid: str, cfg: str, status: Any = "ok") -> Response:
    made = response(pid, cfg, status=status, response_id=f"r-{pid}-{cfg.split('.')[0]}")
    return made.model_copy(update={"text": f"answer {pid} {cfg}"}) if status == "ok" else made


def scored_run(tmp_path: Path, per_config: int = 4) -> tuple[RunFolder, list[Response]]:
    """``per_config`` scored answers per vendor config, plus a vendor_error, an unscored ok answer and an ok answer
    whose only verdict is an error: the three must never be sampled."""
    scored = [answer(f"p{i}", cfg) for cfg in CONFIGS for i in range(1, per_config + 1)]
    unscored = answer("p90", CONFIGS[0])
    errored = answer("p91", CONFIGS[1])
    failed = answer("p92", CONFIGS[2], status="vendor_error")
    responses = [*scored, unscored, errored, failed]
    folder = write_run(tmp_path, [prompt(p) for p in sorted({r.prompt_id for r in responses})], responses)
    folder.manifest.write_text(manifest(*CONFIGS).model_dump_json())
    lines = [verdict(r, coverage=8.0).model_copy(update={"cost_usd": 0.25}) for r in scored]
    lines.append(verdict(errored, status="error"))
    first_pass(folder, SCORER).verdict_file.parent.mkdir(parents=True, exist_ok=True)
    first_pass(folder, SCORER).verdict_file.write_text("".join(v.model_dump_json() + "\n" for v in lines))
    return folder, scored


def test_sample_is_seeded_and_spread_over_vendor_configs(tmp_path: Path) -> None:
    folder, scored = scored_run(tmp_path)
    one = pick_sample(folder, SCORER, Repeat(size=6, seed=1))
    assert one == pick_sample(folder, SCORER, Repeat(size=6, seed=1))
    assert one != pick_sample(folder, SCORER, Repeat(size=6, seed=2))
    assert len(one) == 6 and set(one) <= {r.response_id for r in scored}
    by_config = Counter(r.vendor_config_hash for r in scored if r.response_id in one)
    assert sorted(by_config.values()) == [2, 2, 2]


def test_sample_never_takes_unscored_failed_or_error_verdict_answers(tmp_path: Path) -> None:
    folder, scored = scored_run(tmp_path)
    everything = pick_sample(folder, SCORER, Repeat(size=100, seed=0))
    assert sorted(everything) == sorted(r.response_id for r in scored)


def test_repeat_verdicts_land_in_their_own_file_and_the_board_never_counts_them(tmp_path: Path) -> None:
    folder, _ = scored_run(tmp_path)
    before = first_pass(folder, SCORER).verdict_file.read_bytes()
    summary = score_repeat(folder, scorer(FakeJudge()), Repeat(size=3, seed=0), vendor_of=vendor_of, clock=FakeClock())
    assert summary.scored == 3
    assert first_pass(folder, SCORER).verdict_file.read_bytes() == before
    repeated = read_jsonl(repeat_pass(folder, SCORER).verdict_file, Verdict)
    assert len(repeated) == 3
    assert folder.scorer_versions() == [SCORER]
    board_verdicts = load_run(folder).verdicts
    assert all(board_verdicts[v.response_id].dims == {"coverage": 8.0} for v in repeated)


def test_repeat_gathers_its_own_evidence(tmp_path: Path) -> None:
    folder, _ = scored_run(tmp_path)
    judge = FakeJudge()
    score_run(folder, scorer(judge), vendor_of=vendor_of)  # the two answers without a counted verdict
    gathered_first = len(judge.gathered)
    score_repeat(folder, scorer(judge), Repeat(size=3, seed=0), vendor_of=vendor_of, clock=FakeClock())
    assert len(judge.gathered) == gathered_first + 3
    assert repeat_pass(folder, SCORER).evidence_dir != first_pass(folder, SCORER).evidence_dir


def test_resume_judges_only_what_is_missing(tmp_path: Path) -> None:
    folder, _ = scored_run(tmp_path)
    judge = FakeJudge()
    repeat = Repeat(size=4, seed=5)
    score_repeat(folder, scorer(judge), repeat, vendor_of=vendor_of, clock=FakeClock())
    judge.scored.clear()
    again = score_repeat(folder, scorer(judge), repeat, vendor_of=vendor_of, clock=FakeClock())
    assert judge.scored == [] and again.scored == 0


def test_sample_is_fixed_before_any_second_verdict_and_kept(tmp_path: Path) -> None:
    folder, _ = scored_run(tmp_path)
    judge = FakeJudge()
    judge.raises.update({f"answer p{i} {cfg}": "HTTP 402 Payment Required" for i in range(1, 5) for cfg in CONFIGS})
    with pytest.raises(ScoringStopped):
        score_repeat(folder, scorer(judge), Repeat(size=4, seed=5), vendor_of=vendor_of, clock=FakeClock())
    fixed = repeat_sample_path(folder, SCORER).read_text()
    assert not repeat_pass(folder, SCORER).verdict_file.exists() or not read_jsonl(
        repeat_pass(folder, SCORER).verdict_file, Verdict
    )
    judge.raises.clear()
    score_repeat(folder, scorer(judge), Repeat(size=4, seed=5), vendor_of=vendor_of, clock=FakeClock())
    assert repeat_sample_path(folder, SCORER).read_text() == fixed


def test_another_seed_or_size_on_a_fixed_sample_is_refused(tmp_path: Path) -> None:
    folder, _ = scored_run(tmp_path)
    score_repeat(folder, scorer(FakeJudge()), Repeat(size=2, seed=0), vendor_of=vendor_of, clock=FakeClock())
    for other in (Repeat(size=2, seed=1), Repeat(size=3, seed=0)):
        with pytest.raises(RepeatSampleChanged, match="seed 0"):
            score_repeat(folder, scorer(FakeJudge()), other, vendor_of=vendor_of, clock=FakeClock())


def test_judge_noise_matches_the_hand_computed_numbers() -> None:
    first = {"a": 0.8, "b": 0.6, "c": 0.5, "d": 0.9, "only-first": 0.1}
    second = {"a": 0.7, "b": 0.7, "c": 0.3, "d": 0.9, "only-second": 0.2}
    noise = judge_noise(first, second)
    diffs = [0.1, -0.1, 0.2, 0.0]
    mean = sum(diffs) / 4
    hand_sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / 3) / math.sqrt(2)
    assert noise.n == 4
    assert noise.sd == pytest.approx(hand_sd, abs=1e-12)
    assert noise.sd == pytest.approx(0.0912870929, abs=1e-9)
    assert noise.mean_abs_diff == pytest.approx(0.1, abs=1e-12)


def test_judge_noise_has_no_sd_from_one_pair() -> None:
    noise = judge_noise({"a": 0.5}, {"a": 0.7})
    assert (noise.n, noise.sd) == (1, None)
    assert noise.mean_abs_diff == pytest.approx(0.2)


def test_noise_by_tool_pairs_each_repeat_with_its_first_verdict(tmp_path: Path) -> None:
    folder, _ = scored_run(tmp_path)
    judge = FakeJudge()
    judge.judgements.update({f"answer p{i} {cfg}": dims(6) for i in range(1, 5) for cfg in CONFIGS})
    score_repeat(folder, scorer(judge), Repeat(size=4, seed=0), vendor_of=vendor_of, clock=FakeClock())
    noise = judge_noise_by_tool(folder, SCORER)
    assert set(noise) == {"research"}
    assert noise["research"].n == 4
    assert noise["research"].mean_abs_diff == pytest.approx(2 / 9)
    assert noise["research"].sd == pytest.approx(0.0, abs=1e-12)


def test_no_repeat_pass_means_no_noise(tmp_path: Path) -> None:
    folder, _ = scored_run(tmp_path)
    assert judge_noise_by_tool(folder, SCORER) == {}


def priced_scorer(judge: FakeJudge, usd_per_row: float) -> Any:
    return scorer(judge, price=lambda model, *tokens: usd_per_row)


def test_spend_cap_stops_starting_repeat_items(tmp_path: Path) -> None:
    folder, _ = scored_run(tmp_path)
    judge = FakeJudge()
    with pytest.raises(ScoringStopped, match="cap"):
        score_repeat(
            folder,
            priced_scorer(judge, 0.5),  # a verifier row and a judge row: $1.00 a verdict
            Repeat(size=6, seed=0),
            vendor_of=vendor_of,
            clock=FakeClock(),
            workers=1,
            max_usd=2.0,
        )
    assert len(read_jsonl(repeat_pass(folder, SCORER).verdict_file, Verdict)) == 2


def test_spend_cap_counts_the_evidence_of_an_answer_whose_scoring_failed(tmp_path: Path) -> None:
    folder, scored = scored_run(tmp_path)
    judge = FakeJudge()
    judge.raises.update({r.text or "": f"judge model failed on {r.response_id}" for r in scored})
    with pytest.raises(ScoringStopped, match="cap"):
        score_repeat(
            folder,
            priced_scorer(judge, 0.5),  # each failed answer still paid $0.50 for its evidence
            Repeat(size=6, seed=0),
            vendor_of=vendor_of,
            clock=FakeClock(),
            workers=1,
            max_usd=1.0,
        )
    assert len(read_jsonl(repeat_pass(folder, SCORER).verdict_file, Verdict)) == 2


def test_an_empty_sample_is_not_fixed(tmp_path: Path) -> None:
    folder, _ = scored_run(tmp_path)
    verdict_file = first_pass(folder, SCORER).verdict_file
    first_verdicts = verdict_file.read_bytes()
    verdict_file.unlink()
    repeat = Repeat(size=3, seed=0)
    nothing = score_repeat(folder, scorer(FakeJudge()), repeat, vendor_of=vendor_of, clock=FakeClock())
    assert nothing.scored == 0 and not repeat_sample_path(folder, SCORER).exists()
    verdict_file.write_bytes(first_verdicts)
    later = score_repeat(folder, scorer(FakeJudge()), repeat, vendor_of=vendor_of, clock=FakeClock())
    assert later.scored == 3 and repeat_sample_path(folder, SCORER).exists()


@pytest.mark.parametrize("cap", [math.nan, math.inf, 0.0])
def test_a_refused_spend_cap_fixes_no_sample(tmp_path: Path, cap: float) -> None:
    folder, _ = scored_run(tmp_path)
    with pytest.raises(ValueError, match="spend cap"):
        score_repeat(
            folder, scorer(FakeJudge()), Repeat(size=3, seed=0), vendor_of=vendor_of, clock=FakeClock(), max_usd=cap
        )
    assert not repeat_sample_path(folder, SCORER).exists()
    other = score_repeat(folder, scorer(FakeJudge()), Repeat(size=2, seed=7), vendor_of=vendor_of, clock=FakeClock())
    assert other.scored == 2


def runtime_for(judge: FakeJudge) -> Runtime:
    return Runtime(scorer=lambda env, policy: scorer(judge, policy=policy), clock=FakeClock())


class FirstPassLandsMidJudge(FakeJudge):
    """A first pass writing its verdicts while the repeat judge runs: they land when the repeat pass checks its
    scorer, after it drew its sample."""

    def __init__(self, verdict_file: Path, verdicts: bytes) -> None:
        super().__init__()
        self.verdict_file = verdict_file
        self.verdicts = verdicts

    def check(self) -> None:
        self.verdict_file.write_bytes(self.verdicts)


def test_an_empty_repeat_reports_nothing_unscored_when_the_first_pass_scores_meanwhile(tmp_path: Path) -> None:
    folder, _ = scored_run(tmp_path)
    verdict_file = first_pass(folder, SCORER).verdict_file
    judge = FirstPassLandsMidJudge(verdict_file, verdict_file.read_bytes())
    verdict_file.unlink()
    out = api.judge(tmp_path, {}, repeat=Repeat(size=3, seed=0), runtime=runtime_for(judge))
    assert (out.scored, out.unscored, out.first_error) == (0, 0, None)
    assert api.exit_code_for_judge(out) == 0
    assert judge.scored == [] and not repeat_sample_path(folder, SCORER).exists()


def test_dry_run_lists_the_repeat_calls_and_their_cost_and_writes_nothing(tmp_path: Path) -> None:
    folder, _ = scored_run(tmp_path)
    judge = FakeJudge()
    plan = api.plan_judge(tmp_path, {}, repeat=Repeat(size=4, seed=0), runtime=runtime_for(judge))
    assert (plan.judge_pass, plan.calls, plan.scorer_version) == ("repeat", 4, SCORER)
    assert plan.estimated_cost_usd == pytest.approx(1.0)  # each sampled answer's first verdict cost $0.25
    assert judge.scored == [] and not repeat_sample_path(folder, SCORER).exists()
    api.judge(tmp_path, {}, repeat=Repeat(size=4, seed=0), runtime=runtime_for(judge))
    resumed = api.plan_judge(tmp_path, {}, repeat=Repeat(size=4, seed=0), runtime=runtime_for(judge))
    assert (resumed.calls, resumed.estimated_cost_usd) == (0, 0.0)


def test_dry_run_of_the_first_pass_counts_what_is_unscored(tmp_path: Path) -> None:
    scored_run(tmp_path)
    plan = api.plan_judge(tmp_path, {}, runtime=runtime_for(FakeJudge()))
    assert (plan.judge_pass, plan.calls) == ("first", 2)
    assert plan.estimated_cost_usd == pytest.approx(0.5)  # at the mean known cost of the verdicts so far


def test_judge_repeat_through_the_api_then_board_reports_the_noise(tmp_path: Path) -> None:
    folder, _ = scored_run(tmp_path)
    judge = FakeJudge()
    judge.judgements.update({f"answer p{i} {cfg}": dims(7) for i in range(1, 5) for cfg in CONFIGS})
    out = api.judge(tmp_path, {}, repeat=Repeat(size=3, seed=0), runtime=runtime_for(judge))
    assert (out.judge_pass, out.scored, out.unscored) == ("repeat", 3, 0)
    board = api.board(tmp_path)
    assert board.judge_noise is not None and board.judge_noise.exists()
    summary = Path(board.summary_md).read_text()
    assert "Judge noise" in summary and "research" in summary
    first = {v.response_id: response_quality(v) for v in read_jsonl(first_pass(folder, SCORER).verdict_file, Verdict)}
    assert first and all(q == pytest.approx(0.8) for q in first.values() if q is not None)


def test_board_without_a_repeat_pass_writes_no_noise(tmp_path: Path) -> None:
    scored_run(tmp_path)
    board = api.board(tmp_path)
    assert board.judge_noise is None
    assert "Judge noise" not in Path(board.summary_md).read_text()


def test_board_noise_uses_only_its_test_split_and_removes_stale_noise(tmp_path: Path) -> None:
    folder, _ = scored_run(tmp_path, per_config=2)
    score_repeat(folder, scorer(FakeJudge()), Repeat(size=6), vendor_of=vendor_of, clock=FakeClock())
    folder.prompts.write_text("".join(p.model_dump_json() + "\n" for p in (prompt("p1"), prompt("p2", split="pick"))))
    board = api.board(tmp_path)
    assert board.judge_noise is not None
    assert json.loads(board.judge_noise.read_text())["research"]["n"] == 3
    assert "| research |" in board.summary_md.read_text()

    folder.prompts.write_text(prompt("p1", split="pick").model_dump_json() + "\n")
    assert api.board(tmp_path).judge_noise is None
    assert not board.judge_noise.exists()
    assert "Judge noise" not in board.summary_md.read_text()


def test_board_drops_the_noise_file_once_the_repeat_pass_is_gone(tmp_path: Path) -> None:
    folder, _ = scored_run(tmp_path)
    api.judge(tmp_path, {}, repeat=Repeat(size=3, seed=0), runtime=runtime_for(FakeJudge()))
    written = api.board(tmp_path).judge_noise
    assert written is not None and written.exists()
    shutil.rmtree(folder.root / "repeat")
    assert api.board(tmp_path).judge_noise is None
    assert not written.exists()


@pytest.mark.parametrize(("tool", "expected_change"), [("search", 0.0), ("research", 1.0 / 5)])
def test_noise_uses_the_reference_dimensions_and_scale_for_both_passes(
    tmp_path: Path, tool: Vertical, expected_change: float
) -> None:
    cfg = f"exa.{tool}@high"
    rows = [answer("p1", cfg), answer("p2", cfg)]
    folder = write_run(tmp_path, [], rows)
    folder.manifest.write_text(manifest(cfg).model_dump_json())
    for dest, result_quality in [(first_pass(folder, SCORER), 1.0), (repeat_pass(folder, SCORER), 10.0)]:
        dest.verdict_file.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            verdict(row, factual_accuracy=5, coverage=5, sources_cited=5, hallucination=5, result_quality=quality)
            for row, quality in zip(rows, (result_quality, 5.0), strict=True)
        ]
        dest.verdict_file.write_text("".join(v.model_dump_json() + "\n" for v in lines))
    noise = judge_noise_by_tool(folder, SCORER)[tool]
    assert noise.n == 2
    assert noise.mean_abs_diff == pytest.approx(expected_change / 2)
    assert noise.sd == pytest.approx(expected_change / 2)


@pytest.mark.parametrize("repeat", [None, Repeat(size=4)], ids=["first", "repeat"])
@pytest.mark.parametrize("mixed_judge", [False, True], ids=["unknown-verifier", "mixed-judge-usage"])
def test_public_judge_stops_after_known_judge_usage(tmp_path: Path, repeat: Repeat | None, mixed_judge: bool) -> None:
    folder, _ = scored_run(tmp_path)
    if repeat is None:
        first_pass(folder, SCORER).verdict_file.unlink()
    judge = FakeJudge()
    if mixed_judge:
        judge.judge_usage.insert(0, Usage(role="judge", model="unknown", calls=1, input_tokens=2, output_tokens=1))
    runtime = Runtime(
        scorer=lambda env, policy: scorer(judge, price=lambda model, *tokens: 0.5 if model == "valar:judge" else None)
    )
    out = api.judge(tmp_path, {}, workers=1, max_usd=0.5, repeat=repeat, runtime=runtime)

    assert len(judge.scored) == len(judge.gathered) == 1
    assert out.first_error and "spent $0.50 of the $0.50 cap" in out.first_error
    dest = first_pass(folder, SCORER) if repeat is None else repeat_pass(folder, SCORER)
    assert [v.cost_usd for v in read_jsonl(dest.verdict_file, Verdict)] == [None]

    dest.verdict_file.unlink()
    again = api.judge(tmp_path, {}, workers=1, max_usd=0.5, repeat=repeat, runtime=runtime)
    assert again.first_error and "spent $0.50 of the $0.50 cap" in again.first_error
    assert (len(judge.scored), len(judge.gathered)) == (2, 1)
    assert [v.cost_usd for v in read_jsonl(dest.verdict_file, Verdict)] == [None if mixed_judge else 0.5]


@pytest.mark.parametrize(
    ("tool", "expected"),
    [
        ("extract", "factual accuracy, coverage, hallucination"),
        ("search", "factual accuracy, coverage, hallucination, sources cited"),
        ("research", "factual accuracy, coverage, hallucination, sources cited, result quality"),
    ],
)
def test_noise_report_lists_the_dimensions_for_each_tool(tool: NoiseTool, expected: str) -> None:
    report = render_noise({tool: JudgeNoise(n=3, sd=0.1, mean_abs_diff=0.2)}, SCORER)
    assert f"| {expected} |" in report
    if tool == "extract":
        assert "sources cited" not in report


@pytest.mark.parametrize("repeat", [None, Repeat(size=4)], ids=["first", "repeat"])
def test_three_35_cent_answers_reach_a_105_cent_cap(tmp_path: Path, repeat: Repeat | None) -> None:
    folder, _ = scored_run(tmp_path)
    if repeat is None:
        first_pass(folder, SCORER).verdict_file.unlink()
    judge = FakeJudge()
    runtime = Runtime(
        scorer=lambda env, policy: scorer(judge, price=lambda model, *args: 0.35 if model == "valar:judge" else 0.0)
    )
    result = api.judge(tmp_path, {}, workers=1, max_usd=1.05, repeat=repeat, runtime=runtime)
    assert len(judge.scored) == 3
    assert result.first_error and "$1.05" in result.first_error


@pytest.mark.parametrize("repeat", [None, Repeat(size=4)], ids=["first", "repeat"])
def test_evidence_billing_error_survives_a_simultaneous_cap_stop(
    tmp_path: Path, repeat: Repeat | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder, _ = scored_run(tmp_path)
    if repeat is None:
        first_pass(folder, SCORER).verdict_file.unlink()

    class CreditRefusal(FakeJudge):
        def gather_evidence(self, item: JudgeInput, tools: Any = None) -> FakeEvidence:
            gathered = super().gather_evidence(item, tools)
            return gathered.model_copy(update={"report": None, "error": "provider HTTP 402: out of credits"})

    judge = CreditRefusal()
    cap_seen = threading.Event()
    reached = SpendMeter.reached

    def observe_cap(meter: SpendMeter) -> str | None:
        reason = reached(meter)
        if reason:
            cap_seen.set()
        return reason

    def persist_after_cap(judge_pass: JudgePass, evidence: EvidenceRecord) -> None:
        assert cap_seen.wait(5)
        write_evidence(judge_pass, evidence)

    monkeypatch.setattr(SpendMeter, "reached", observe_cap)
    monkeypatch.setattr("webench.scoring.run.write_evidence", persist_after_cap)
    runtime = Runtime(scorer=lambda env, policy: scorer(judge, price=lambda model, *args: 0.5))
    result = api.judge(tmp_path, {}, workers=1, max_usd=0.5, repeat=repeat, runtime=runtime)
    assert len(judge.gathered) == 1 and not judge.scored
    assert result.first_error and "402" in result.first_error


@pytest.mark.parametrize("repeat", [None, Repeat(size=4)], ids=["first", "repeat"])
@pytest.mark.parametrize("just_above", [False, True], ids=["exact", "just-above"])
def test_public_judge_caps_at_the_shipped_token_price(tmp_path: Path, repeat: Repeat | None, just_above: bool) -> None:
    scored_run(tmp_path)
    judge = FakeJudge()
    judge.verifier_usage = []
    judge.judge_usage = [
        Usage(role="judge", model="valar:zai-org/GLM-5.3", calls=1, input_tokens=2150, output_tokens=27725)
    ]
    runtime = Runtime(scorer=lambda env, policy: scorer(judge, price=web_evals.token_cost_usd))
    cap = math.nextafter(0.05, math.inf) if just_above else 0.05
    api.judge(tmp_path, {}, workers=1, max_usd=cap, repeat=repeat, runtime=runtime)
    assert len(judge.scored) == (2 if just_above else 1)


@pytest.mark.parametrize("repeat", [None, Repeat(size=4)], ids=["first", "repeat"])
def test_public_judge_cap_ignores_callers_decimal_precision(tmp_path: Path, repeat: Repeat | None) -> None:
    scored_run(tmp_path)
    judge = FakeJudge()
    judge.verifier_usage = []
    judge.judge_usage = [
        Usage(role="judge", model="valar:zai-org/GLM-5.3", calls=1, input_tokens=2152, output_tokens=27725)
    ]
    runtime = Runtime(scorer=lambda env, policy: scorer(judge, price=web_evals.token_cost_usd))
    with localcontext() as context:
        context.prec = 6
        api.judge(tmp_path, {}, workers=1, max_usd=0.05000112, repeat=repeat, runtime=runtime)
    assert len(judge.scored) == 1


@pytest.mark.parametrize("repeat", [None, Repeat(size=4)], ids=["first", "repeat"])
def test_aggregate_cost_ignores_worker_decimal_precision(
    tmp_path: Path, repeat: Repeat | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    scored_run(tmp_path)
    judge = FakeJudge()
    adapter = scorer(judge, price=lambda model, *tokens: 0.00000001)
    score = adapter.score
    gather_and_score = scoring_run._gather_and_score

    def aggregate_score(item: ScoreItem, evidence: EvidenceRecord, *, reused: bool = False) -> Verdict:
        return score(item, evidence, reused=reused).model_copy(
            update={"cost_usd": 0.12345612, "judge_usage_costs": None}
        )

    def low_precision(*args: Any, **kwargs: Any) -> None:
        with localcontext() as context:
            context.prec = 6
            gather_and_score(*args, **kwargs)

    monkeypatch.setattr(adapter, "score", aggregate_score)
    monkeypatch.setattr(scoring_run, "_gather_and_score", low_precision)
    api.judge(
        tmp_path, {}, workers=1, max_usd=0.12345612, repeat=repeat, runtime=Runtime(scorer=lambda env, policy: adapter)
    )
    assert len(judge.scored) == 1


@pytest.mark.parametrize("repeat", [None, Repeat(size=4)], ids=["first", "repeat"])
def test_public_judge_caps_at_the_aggregate_verdict_cost(
    tmp_path: Path, repeat: Repeat | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    scored_run(tmp_path)
    judge = FakeJudge()
    adapter = scorer(judge, price=lambda model, *tokens: 0.10)
    score = adapter.score

    def aggregate_score(item: ScoreItem, evidence: EvidenceRecord, *, reused: bool = False) -> Verdict:
        return score(item, evidence, reused=reused).model_copy(update={"cost_usd": 0.35, "judge_usage_costs": None})

    monkeypatch.setattr(adapter, "score", aggregate_score)
    api.judge(tmp_path, {}, workers=1, max_usd=0.35, repeat=repeat, runtime=Runtime(scorer=lambda env, policy: adapter))
    assert len(judge.scored) == 1
