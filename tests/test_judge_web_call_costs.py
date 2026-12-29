"""What a fact-check's web calls cost: in the saved evidence, the verdict, the run's spend, its cap and the dry run's
estimates. Offline: the fake judge, invented prices."""

import json
import math
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import SCORER, FakeClock, config_hash, manifest, prompt, response
from tests.judge_fakes import FakeEvidence, FakeJudge, scorer, vendor_of, write_run
from webench import api
from webench.api import Runtime
from webench.errors import ScoringStopped
from webench.models import Verdict
from webench.scoring.judge_shapes import JudgeInput, Usage
from webench.scoring.protocol import EvidenceRecord, ScoreItem
from webench.scoring.repeat import Repeat
from webench.scoring.run import score_run
from webench.scoring.store import JudgePass, evidence_path, first_pass, repeat_pass
from webench.scoring.web_evals import WebEvalsScorer, web_evals_scorer
from webench.store import RunFolder, read_jsonl

SEARCH = 'web_search:{"query": "a"}'
PAGE = 'fetch_page:{"url": "https://a.example"}'
NIMBLE, EXA = "nimble.research@high", "exa.research@high"
PICKS_EXA, PICKS_PARALLEL = "00000001" + "a" * 24, "00000002" + "a" * 24  # question keys, by the vendor they pick

Gather = tuple[list[str], bool]  # the web calls one fact-check makes, and whether it comes back with a report


class ScriptedGathers(FakeJudge):
    """Each fact-check of an answer is the next of that answer's ``script``."""

    def __init__(self, script: dict[str, list[Gather]]) -> None:
        super().__init__()
        self.script = {text: list(gathers) for text, gathers in script.items()}

    def gather_evidence(self, item: JudgeInput, tools: Any = None) -> FakeEvidence:
        self.web_calls[item.answer], reported = self.script[item.answer].pop(0)
        (self.gather_fails.discard if reported else self.gather_fails.add)(item.answer)
        return super().gather_evidence(item, tools)


def judge_making(calls: list[str], *texts: str) -> FakeJudge:
    judge = FakeJudge()
    judge.web_calls = dict.fromkeys(texts, calls)
    return judge


def priced(judge: FakeJudge, verifier: float | None = 0.25, scoring: float | None = 0.50) -> WebEvalsScorer:
    """Every web call costs $0.05; the verifier's tokens cost ``verifier``, the judge's ``scoring``."""
    return scorer(
        judge,
        price=lambda model, *tokens: verifier if model == "valar:verifier" else scoring,
        web_price=lambda calls, vendor: len(calls) / 20,
    )


def answered(tmp_path: Path, *texts: str) -> RunFolder:
    """A run with one nimble answer per text, to prompts p1, p2, ..."""
    pids = [f"p{n}" for n in range(1, len(texts) + 1)]
    rows = [
        response(pid, NIMBLE, response_id=f"r-{pid}").model_copy(update={"text": text})
        for pid, text in zip(pids, texts, strict=True)
    ]
    folder = write_run(tmp_path, [prompt(pid) for pid in pids], rows)
    folder.manifest.write_text(manifest(NIMBLE).model_dump_json())
    return folder


def verdict_costs(folder: RunFolder, judge_pass: JudgePass | None = None) -> list[float | None]:
    verdict_file = (judge_pass or first_pass(folder, SCORER)).verdict_file
    return [verdict.cost_usd for verdict in read_jsonl(verdict_file, Verdict)]


def evidence_costs(folder: RunFolder) -> list[float | None]:
    files = first_pass(folder, SCORER).evidence_dir.glob("*.json")
    return [EvidenceRecord.model_validate_json(path.read_text()).cost_usd for path in files]


def runtime_for(judge: FakeJudge, *token_usd: float) -> Runtime:
    return Runtime(scorer=lambda env, policy: priced(judge, *token_usd), clock=FakeClock())


@pytest.mark.parametrize(
    ("calls", "token_usd", "evidence", "verdict"),
    [([SEARCH, PAGE], (0.25, 0.50), 0.35, 0.85), ([SEARCH, PAGE, SEARCH], (0.02, 0.07), 0.17, 0.24)],
)
def test_a_fresh_fact_checks_web_calls_count_in_its_evidence_its_verdict_and_the_spend(
    tmp_path: Path, calls: list[str], token_usd: tuple[float, float], evidence: float, verdict: float
) -> None:
    folder = answered(tmp_path, "one")
    judge = judge_making(calls, "one")
    judge.question_keys["prompt p1"] = PICKS_EXA
    cents = {"exa": 5}  # only the vendor that fact-checked: nimble, which answered, is dearer
    adapter = scorer(
        judge,
        price=lambda model, *tokens: token_usd[model == "valar:judge"],
        web_price=lambda made, vendor: len(made) * cents.get(vendor or "", 90) / 100,
    )
    summary = score_run(folder, adapter, vendor_of=vendor_of)
    assert judge.gathered == [("one", "exa")]
    assert evidence_costs(folder) == [pytest.approx(evidence)]
    assert verdict_costs(folder) == [pytest.approx(verdict)]
    assert summary.known_usd == pytest.approx(verdict)


def test_only_the_answer_that_gathered_shared_evidence_pays_its_web_calls(tmp_path: Path) -> None:
    rows = [response("p1", cfg, response_id=f"r-{cfg}").model_copy(update={"text": "same"}) for cfg in (NIMBLE, EXA)]
    folder = write_run(tmp_path, [prompt("p1")], rows)
    judge = judge_making([SEARCH, PAGE], "same")
    judge.question_keys["prompt p1"] = PICKS_PARALLEL
    summary = score_run(folder, priced(judge), vendor_of=vendor_of, workers=1)
    assert (judge.gathered, summary.reused_evidence) == ([("same", "parallel")], 1)
    assert verdict_costs(folder) == [pytest.approx(0.85), pytest.approx(0.50)]
    assert summary.known_usd == pytest.approx(1.35)


@pytest.mark.parametrize(
    "gathers",
    [[([SEARCH, PAGE], True)], [([SEARCH, PAGE], False), ([SEARCH, PAGE], True)]],
    ids=["gathered-once", "gathered-after-a-failure"],
)
def test_a_later_run_on_saved_evidence_costs_only_the_judges_tokens(tmp_path: Path, gathers: list[Gather]) -> None:
    folder = answered(tmp_path, "one")
    judge = ScriptedGathers({"one": gathers})
    adapter = priced(judge)
    score_run(folder, adapter, vendor_of=vendor_of)
    folder.verdicts(SCORER).unlink()
    judge.gathered.clear()
    later = score_run(folder, adapter, vendor_of=vendor_of)
    assert (judge.gathered, later.reused_evidence) == ([], 1)
    assert (verdict_costs(folder), later.known_usd) == ([0.50], 0.50)


def test_evidence_saved_before_web_calls_were_priced_loads_and_costs_only_the_judges_tokens(tmp_path: Path) -> None:
    folder = answered(tmp_path, "one")
    judge = FakeJudge()
    judge.keys["one"] = judge.question_keys["prompt p1"] = PICKS_EXA
    saved = evidence_path(first_pass(folder, SCORER), PICKS_EXA, "exa")
    saved.parent.mkdir(parents=True)
    usage = {"role": "verifier", "model": "valar:verifier", "calls": 1, "input_tokens": 100, "output_tokens": 10}
    record = {
        "schema_version": 1,
        "scorer_version": SCORER,
        "evidence_key": PICKS_EXA,
        "evidence_vendor": "exa",
        "web_evals": {
            "key": PICKS_EXA,
            "report": {"facts": ["checked"], "tool_calls": [SEARCH, PAGE]},
            "error": None,
            "evidence_provider": "exa",
            "usage": [usage],
        },
        "ok": True,
        "error": None,
        "tokens_in": 100,
        "tokens_out": 10,
        "cost_usd": 0.25,
        "gathered_at": "2026-11-24T12:00:00Z",
    }
    saved.write_text(json.dumps(record))
    unpriced_web = scorer(judge, price=lambda model, *tokens: 0.25 if model == "valar:verifier" else 0.50)
    summary = score_run(folder, unpriced_web, vendor_of=vendor_of)
    assert (judge.gathered, summary.scored, summary.reused_evidence) == ([], 1, 1)
    assert (verdict_costs(folder), summary.known_usd) == ([0.50], 0.50)


@pytest.mark.parametrize("second_reports", [True, False], ids=["then-a-good-one", "twice"])
@pytest.mark.parametrize(
    ("first_calls", "second_calls", "evidence", "verdict"),
    [([SEARCH, PAGE], [SEARCH, PAGE], 0.35, 1.20), ([SEARCH], [SEARCH, SEARCH, PAGE, PAGE], 0.45, 1.25)],
)
def test_a_failed_fact_check_costs_the_verdict_and_the_run_its_tokens_and_web_calls(
    tmp_path: Path,
    first_calls: list[str],
    second_calls: list[str],
    evidence: float,
    verdict: float,
    second_reports: bool,
) -> None:
    folder = answered(tmp_path, "one")
    judge = ScriptedGathers({"one": [(first_calls, False), (second_calls, second_reports)]})
    summary = score_run(folder, priced(judge), vendor_of=vendor_of)
    assert len(judge.gathered) == 2
    assert evidence_costs(folder) == [pytest.approx(evidence)]  # the last fact-check's own
    assert verdict_costs(folder) == [pytest.approx(verdict)]
    assert summary.known_usd == pytest.approx(verdict)


def test_a_failed_fact_check_is_charged_to_its_own_answer_only(tmp_path: Path) -> None:
    folder = answered(tmp_path, "retried", "once")
    calls = [SEARCH, PAGE]
    judge = ScriptedGathers({"retried": [(calls, False), (calls, True)], "once": [(calls, True)]})
    summary = score_run(folder, priced(judge), vendor_of=vendor_of, workers=1)
    assert verdict_costs(folder) == [pytest.approx(1.20), pytest.approx(0.85)]
    assert summary.known_usd == pytest.approx(2.05)


@pytest.mark.parametrize(
    ("gathers", "evidence"),
    [([([PAGE], False), ([SEARCH], True)], 0.35), ([([SEARCH], False), ([PAGE], True)], None)],
    ids=["the-failed-one", "the-good-one"],
)
def test_one_fact_check_of_unknown_price_makes_the_verdicts_cost_unknown_and_the_rest_reach_the_cap(
    tmp_path: Path, gathers: list[Gather], evidence: float | None
) -> None:
    folder = answered(tmp_path, "one", "next")
    adapter = scorer(
        ScriptedGathers({"one": gathers}),
        price=lambda model, *tokens: 0.25 if model == "valar:verifier" else 0.50,
        web_price=lambda calls, vendor: None if PAGE in calls else 0.10,
    )
    # Known: two fact-checks' tokens, the search and the judge's tokens.
    with pytest.raises(ScoringStopped, match=r"spent \$1\.10 of the \$1\.10 cap") as stopped:
        score_run(folder, adapter, vendor_of=vendor_of, workers=1, max_usd=1.10)
    assert evidence_costs(folder) == [None if evidence is None else pytest.approx(evidence)]
    assert verdict_costs(folder) == [None]
    assert stopped.value.summary.known_usd == pytest.approx(1.10)


@pytest.mark.parametrize(("cap", "started"), [(0.75, 1), (math.nextafter(0.75, math.inf), 2)], ids=["at", "under"])
def test_web_calls_of_unknown_price_leave_the_cost_unknown_and_the_tokens_reach_the_cap(
    tmp_path: Path, cap: float, started: int
) -> None:
    texts = ("one", "two", "three")
    folder = answered(tmp_path, *texts)
    judge = judge_making([SEARCH, PAGE], *texts)
    unpriced_web = scorer(judge, price=lambda model, *tokens: 0.25 if model == "valar:verifier" else 0.50)
    with pytest.raises(ScoringStopped, match="cap") as stopped:
        score_run(folder, unpriced_web, vendor_of=vendor_of, workers=1, max_usd=cap)
    assert len(judge.gathered) == started
    assert evidence_costs(folder) == [None] * started
    assert verdict_costs(folder) == [None] * started
    assert stopped.value.summary.known_usd == pytest.approx(0.75 * started)


@pytest.mark.parametrize(("cap", "started"), [(0.20, 2), (math.nextafter(0.20, math.inf), 3)], ids=["at", "under"])
def test_web_calls_reach_the_cap_when_no_token_price_is_known(tmp_path: Path, cap: float, started: int) -> None:
    texts = ("one", "two", "three", "four")
    folder = answered(tmp_path, *texts)
    judge = judge_making([SEARCH, PAGE], *texts)
    with pytest.raises(ScoringStopped, match="cap") as stopped:
        score_run(folder, priced(judge, None, None), vendor_of=vendor_of, workers=1, max_usd=cap)
    assert len(judge.gathered) == started
    assert evidence_costs(folder) == [None] * started
    assert verdict_costs(folder) == [None] * started
    assert stopped.value.summary.known_usd == pytest.approx(0.10 * started)


@pytest.mark.parametrize(
    ("token_usd", "cap", "started"),
    [
        (0.0, 0.20, 2),
        (0.0, math.nextafter(0.20, math.inf), 3),
        (0.05, 0.40, 2),
        (0.05, math.nextafter(0.40, math.inf), 3),
    ],
    ids=["free-tokens-at", "free-tokens-under", "with-tokens-at", "with-tokens-under"],
)
def test_no_answer_starts_once_tokens_and_web_calls_reach_the_cap(
    tmp_path: Path, token_usd: float, cap: float, started: int
) -> None:
    texts = ("one", "two", "three", "four")
    folder = answered(tmp_path, *texts)
    judge = judge_making([SEARCH, PAGE], *texts)  # $0.10 an answer, and two token rows
    with pytest.raises(ScoringStopped, match="cap"):
        score_run(folder, priced(judge, token_usd, token_usd), vendor_of=vendor_of, workers=1, max_usd=cap)
    assert len(judge.scored) == len(judge.gathered) == started


def test_the_web_calls_of_answers_whose_scoring_failed_reach_the_cap(tmp_path: Path) -> None:
    texts = ("one", "two", "three", "four")
    folder = answered(tmp_path, *texts)
    judge = judge_making([SEARCH, PAGE], *texts)
    judge.raises = {text: f"judge model failed on {text}" for text in texts}
    with pytest.raises(ScoringStopped, match=r"spent \$0\.20 of the \$0\.20 cap"):
        score_run(folder, priced(judge, 0.0, 0.0), vendor_of=vendor_of, workers=1, max_usd=0.20)
    assert len(judge.gathered) == 2


def test_a_repeat_pass_pays_its_own_web_calls_as_its_dry_run_estimates(tmp_path: Path) -> None:
    texts = ("one", "two", "three")
    folder = answered(tmp_path, *texts)
    judge = judge_making([SEARCH, PAGE], *texts)
    runtime = runtime_for(judge)
    assert api.judge(tmp_path, {}, runtime=runtime).spent_usd == pytest.approx(2.55)
    repeat = Repeat(size=2, seed=0)
    plan = api.plan_judge(tmp_path, {}, repeat=repeat, runtime=runtime)
    assert plan.calls == 2
    assert plan.estimated_cost_usd == pytest.approx(1.70)
    judge.gathered.clear()
    out = api.judge(tmp_path, {}, repeat=repeat, runtime=runtime)
    assert len(judge.gathered) == 2
    assert out.spent_usd == pytest.approx(1.70)
    assert verdict_costs(folder, repeat_pass(folder, SCORER)) == [pytest.approx(0.85)] * 2


def test_a_first_pass_dry_run_estimates_the_rest_at_the_verdicts_mean_with_web_calls(tmp_path: Path) -> None:
    texts = ("one", "two", "three")
    answered(tmp_path, *texts)
    judge = judge_making([SEARCH, PAGE], *texts)
    runtime = runtime_for(judge)
    api.judge(tmp_path, {}, workers=1, max_usd=0.85, runtime=runtime)
    plan = api.plan_judge(tmp_path, {}, runtime=runtime)
    assert plan.calls == 2
    assert plan.estimated_cost_usd == pytest.approx(1.70)


@pytest.mark.parametrize("repeat", [None, Repeat(size=4)], ids=["first", "repeat"])
def test_judges_max_usd_counts_web_calls_in_either_pass(tmp_path: Path, repeat: Repeat | None) -> None:
    texts = ("one", "two", "three", "four")
    answered(tmp_path, *texts)
    judge = judge_making([SEARCH, PAGE], *texts)
    runtime = runtime_for(judge, 0.0, 0.0)
    if repeat is not None:
        api.judge(tmp_path, {}, runtime=runtime)
        judge.scored.clear()
    out = api.judge(tmp_path, {}, workers=1, max_usd=0.20, repeat=repeat, runtime=runtime)
    assert len(judge.scored) == 2
    assert out.spent_usd == pytest.approx(0.20)
    assert out.first_error and "spent $0.20 of the $0.20 cap" in out.first_error


class NamedToolsJudge(FakeJudge):
    """A judge given web-evals' own tools: like the real one, it records the provider they name."""

    def gather_evidence(self, item: JudgeInput, tools: Any = None) -> FakeEvidence:
        return super().gather_evidence(item, tools.provider)


@pytest.mark.parametrize(("vendor", "expected"), [("nimble", 0.063), ("exa", 0.087), ("parallel", 0.055)])
def test_the_production_scorer_prices_web_calls_as_web_evals_does(
    monkeypatch: pytest.MonkeyPatch, vendor: str, expected: float
) -> None:
    monkeypatch.setenv(f"{vendor.upper()}_API_KEY", "placeholder")
    judge = NamedToolsJudge()
    # $0.05 of tokens at the shipped price.
    judge.verifier_usage = [
        Usage(role="verifier", model="valar:zai-org/GLM-5.3", calls=1, input_tokens=2150, output_tokens=27725)
    ]
    answer = response("p1", "you.research@high")
    judge.web_calls[answer.text or ""] = [SEARCH, SEARCH, PAGE, PAGE, PAGE]
    record = web_evals_scorer(judge).gather_evidence(
        ScoreItem(prompt=prompt("p1"), response=answer, vendor="you"), vendor
    )
    assert record.cost_usd == pytest.approx(expected)


def test_pricing_web_calls_changes_no_other_saved_field(tmp_path: Path) -> None:
    folder = answered(tmp_path, "one")
    judge = ScriptedGathers({"one": [([SEARCH], False), ([SEARCH, PAGE], True)]})
    judge.keys["one"] = judge.question_keys["prompt p1"] = PICKS_EXA
    adapter = priced(judge)
    score_run(folder, adapter, vendor_of=vendor_of)
    evidence = json.loads(evidence_path(first_pass(folder, SCORER), PICKS_EXA, "exa").read_text())
    [line] = folder.verdicts(SCORER).read_text().splitlines()
    verdict = json.loads(line)
    assert adapter.scorer_version == SCORER
    del evidence["web_evals"], evidence["cost_usd"], evidence["gathered_at"]
    assert evidence == {
        "schema_version": 1,
        "scorer_version": SCORER,
        "evidence_key": PICKS_EXA,
        "evidence_vendor": "exa",
        "ok": True,
        "error": None,
        "tokens_in": 100,
        "tokens_out": 10,
    }
    del verdict["cost_usd"], verdict["rationale"], verdict["scored_at"]
    assert verdict == {
        "schema_version": 1,
        "response_id": "r-p1",
        "prompt_id": "p1",
        "vendor_config_hash": config_hash(NIMBLE),
        "scorer_version": SCORER,
        "evidence_key": PICKS_EXA,
        "evidence_vendor": "exa",
        "status": "ok",
        "dims": {
            "factual_accuracy": 8,
            "coverage": 6,
            "result_quality": 7,
            "sources_cited": 9,
            "hallucination": 10,
            "schema_compliance": None,
        },
        "tokens_in": 120,  # the last fact-check's and the judge's
        "tokens_out": 15,
        "error": None,
    }


def test_a_verdict_saved_before_web_calls_were_priced_still_counts(tmp_path: Path) -> None:
    folder = answered(tmp_path, "one", "two")
    old = {
        "schema_version": 1,
        "response_id": "r-p1",
        "prompt_id": "p1",
        "vendor_config_hash": config_hash(NIMBLE),
        "scorer_version": SCORER,
        "evidence_key": PICKS_EXA,
        "evidence_vendor": "exa",
        "status": "ok",
        "dims": {"coverage": 8.0},
        "rationale": "coverage: scored 8",
        "tokens_in": 120,
        "tokens_out": 15,
        "cost_usd": 0.75,
        "error": None,
        "scored_at": "2026-11-24T12:00:00Z",
    }
    folder.verdicts(SCORER).parent.mkdir(parents=True, exist_ok=True)
    folder.verdicts(SCORER).write_text(json.dumps(old) + "\n")
    judge = judge_making([SEARCH, PAGE], "one", "two")
    runtime = runtime_for(judge)
    plan = api.plan_judge(tmp_path, {}, runtime=runtime)
    assert (plan.calls, plan.estimated_cost_usd) == (1, 0.75)
    api.judge(tmp_path, {}, runtime=runtime)
    assert judge.scored == ["two"]
    assert verdict_costs(folder)[0] == 0.75
