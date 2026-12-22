"""`webench judge-check`: side-by-side, closed-book and planted errors. Offline: a fake model client,
the fake judge, invented rows."""

import contextlib
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from decimal import ROUND_UP, localcontext
from pathlib import Path
from threading import Event
from typing import Any, Self

import pytest
from pydantic import ValidationError

from tests.fixtures import SCORER, T0, WRITER, FakeClock, manifest, prompt, response, verdict
from tests.judge_fakes import FakeJudge, FakeModel, dims, scorer, write_run
from webench import api
from webench.api import Runtime, judge_checks
from webench.check.stats import sign_test_p
from webench.cli.__main__ import run as run_cli
from webench.errors import (
    ComparerWroteAnswer,
    InvalidRunName,
    LockHeld,
    ModelKeyMissing,
    NothingToCheck,
    RepeatSampleChanged,
)
from webench.models import ManifestVendorConfig, Prompt, Response, RunManifest, Step, SuiteFile, Verdict, Vertical
from webench.scoring.checks import closed_book, common, pairwise, planted_errors
from webench.scoring.checks.models import model_family
from webench.scoring.run import score_run
from webench.scoring.store import first_pass
from webench.stats import JudgeNoise
from webench.store import RunFolder, atomic_write, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
COMPARER = "openai/gpt-6.1-sol"
KEYS = {"OPENAI_API_KEY": "k", "ANTHROPIC_API_KEY": "k"}


def report_of(out: api.CheckOutcome) -> Any:
    assert out.report_json is not None
    return json.loads(out.report_json.read_text())


def runtime_for(judge: FakeJudge, model: FakeModel | None = None) -> Runtime:
    return Runtime(
        scorer=lambda env, policy: scorer(judge, policy=policy),
        clock=FakeClock(),
        models=lambda env: model or FakeModel(),
    )


def tiered(pid: str, cfg: str, text: str) -> Response:
    made = response(pid, cfg, response_id=f"r-{pid}-{cfg}")
    return made.model_copy(update={"text": text})


def tiered_run(tmp_path: Path, rows: list[tuple[str, str, str, str, float, float]]) -> RunFolder:
    """Per row (prompt, vendor.tool, low text, high text, low coverage, high coverage): both tiers answered and
    scored."""
    responses: list[Response] = []
    lines: list[Verdict] = []
    for pid, head, low_text, high_text, low_score, high_score in rows:
        for tier, text, score in (("low", low_text, low_score), ("high", high_text, high_score)):
            made = tiered(pid, f"{head}@{tier}", text)
            responses.append(made)
            lines.append(verdict(made, coverage=score, factual_accuracy=score).model_copy(update={"cost_usd": 0.2}))
    heads = sorted({row[1] for row in rows})
    folder = write_run(tmp_path, [prompt(p) for p in sorted({r.prompt_id for r in responses})], responses)
    folder.manifest.write_text(manifest(*[f"{h}@{t}" for h in heads for t in ("low", "high")]).model_dump_json())
    first_pass(folder, SCORER).verdict_file.parent.mkdir(parents=True, exist_ok=True)
    first_pass(folder, SCORER).verdict_file.write_text("".join(v.model_dump_json() + "\n" for v in lines))
    return folder


def prefers_longer(prompt_text: str) -> str:
    a = re.search(r"=== Answer A ===\n(.*?)\n--- Fact-check notes on A", prompt_text, re.S)
    b = re.search(r"=== Answer B ===\n(.*?)\n--- Fact-check notes on B", prompt_text, re.S)
    assert a and b
    longer = "A" if len(a.group(1)) > len(b.group(1)) else "B" if len(b.group(1)) > len(a.group(1)) else "tie"
    return json.dumps({"winner": longer, "margin": 2, "why": "longer"})


LONGER_HIGH = [
    ("p1", "exa.research", "short", "much longer answer", 5.0, 8.0),
    ("p2", "exa.research", "short", "much longer answer", 5.0, 8.0),
    ("p3", "exa.research", "short", "much longer answer", 5.0, 8.0),
    ("p4", "exa.research", "short", "much longer answer", 5.0, 8.0),
    ("p5", "exa.research", "short", "much longer answer", 8.0, 5.0),
    ("p6", "exa.research", "much longer answer", "short", 8.0, 5.0),
]


# --- statistics -------------------------------------------------------------------------------------------------------


def test_model_family_reads_the_model_not_the_gateway() -> None:
    assert model_family("openai/gpt-6.1-sol") == "openai"
    assert model_family("anthropic/claude-sonnet-5-5") == "anthropic"
    assert model_family("valar/claude-opus-5-5") == "anthropic"
    assert model_family("valar/zai-org/GLM-5.3") == "zhipu"
    assert model_family("acme/unknown-model") == "acme"


# --- pairwise ---------------------------------------------------------------------------------------------------------


def test_pairs_are_both_tiers_of_one_vendor_config_both_scored(tmp_path: Path) -> None:
    folder = tiered_run(tmp_path, LONGER_HIGH)
    unscored = tiered("p9", "exa.research@high", "x")
    folder.responses.write_text(folder.responses.read_text() + unscored.model_dump_json() + "\n")
    pairs = pairwise.find_pairs(folder, SCORER)
    assert [(p.prompt_id, p.variant) for p in pairs] == [(f"p{i}", "exa.research") for i in range(1, 7)]
    assert pairs[0].low.response_id == "r-p1-exa.research@low" and pairs[0].high_quality == 0.8


def test_comparer_is_refused_when_its_family_wrote_either_answer(tmp_path: Path) -> None:
    folder = tiered_run(tmp_path, [("p1", "exa.search", "a", "b", 5.0, 8.0)])
    pairs = pairwise.find_pairs(folder, SCORER)
    with pytest.raises(ComparerWroteAnswer, match="anthropic"):
        pairwise.check_comparer("anthropic/claude-opus-5-5", pairs, WRITER)
    pairwise.check_comparer(COMPARER, pairs, WRITER)


def test_comparer_is_refused_for_an_answer_whose_steps_name_its_family(tmp_path: Path) -> None:
    folder = tiered_run(tmp_path, [("p1", "exa.research", "a", "b", 5.0, 8.0)])
    pair = pairwise.find_pairs(folder, SCORER)[0]
    written = pair.high.model_copy(
        update={"steps": [Step(kind="model_turn", latency_s=1.0, model="openai/gpt-6.1-sol")]}
    )
    with pytest.raises(ComparerWroteAnswer):
        pairwise.check_comparer(COMPARER, [pair.model_copy(update={"high": written})], WRITER)


def test_the_api_refuses_a_comparer_before_any_call(tmp_path: Path) -> None:
    tiered_run(tmp_path, [("p1", "exa.search", "a", "b", 5.0, 8.0)])
    model = FakeModel()
    request = api.PairwiseRequest(run=tmp_path, model="anthropic/claude-opus-5-5")
    with pytest.raises(ComparerWroteAnswer):
        api.judge_check(ROOT, request, KEYS, runtime=runtime_for(FakeJudge(), model))
    with pytest.raises(ComparerWroteAnswer):
        api.plan_judge_check(ROOT, request, KEYS, runtime=runtime_for(FakeJudge(), model))
    assert model.calls == []


def test_ab_order_follows_the_seed(tmp_path: Path) -> None:
    rows = [(f"p{i}", "exa.research", "lo", "hi", 5.0, 8.0) for i in range(40)]
    pairs = pairwise.find_pairs(tiered_run(tmp_path, rows), SCORER)
    one = [pairwise.ask_order(1, pair) for pair in pairs]
    assert one == [pairwise.ask_order(1, pair) for pair in pairs]
    assert one != [pairwise.ask_order(2, pair) for pair in pairs]
    assert set(one) == {"low_first", "high_first"}
    text = pairwise.ask_prompt(pairs[0], "high_first")
    assert text.index("hi\n--- Fact-check notes on A") < text.index("lo\n--- Fact-check notes on B")


def test_a_comparer_preferring_longer_answers_gives_the_expected_agreement_and_sign_test(tmp_path: Path) -> None:
    tiered_run(tmp_path, LONGER_HIGH)
    model = FakeModel(prefers_longer)
    out = api.judge_check(
        ROOT, api.PairwiseRequest(run=tmp_path, model=COMPARER), KEYS, runtime=runtime_for(FakeJudge(), model)
    )
    assert len(model.calls) == 6 and {m for m, _ in model.calls} == {COMPARER}
    report = report_of(out)
    side = report["variants"]["exa.research"]
    assert (side["pairs"], side["high_wins"], side["low_wins"], side["ties"]) == (6, 5, 1, 0)
    assert side["sign_test_p"] == pytest.approx(sign_test_p(5, 1))
    absolute = report["absolute"]["quality"]["exa.research"]
    assert (absolute["high_wins"], absolute["low_wins"]) == (4, 2)
    assert absolute["sign_test_p"] == pytest.approx(sign_test_p(4, 2))
    assert side["agreement"] == pytest.approx(5 / 6)
    assert Path(str(out.report_md)).read_text().startswith("# Judge check: pairwise")


def test_both_orders_count_only_order_consistent_picks(tmp_path: Path) -> None:
    tiered_run(tmp_path, LONGER_HIGH[:2])
    always_a = FakeModel(lambda text: json.dumps({"winner": "A", "margin": 1, "why": "first"}))
    request = api.PairwiseRequest(run=tmp_path, model=COMPARER, both_orders=True)
    out = api.judge_check(ROOT, request, KEYS, runtime=runtime_for(FakeJudge(), always_a))
    side = report_of(out)["variants"]["exa.research"]
    assert len(always_a.calls) == 4
    assert (side["pairs"], side["order_consistent"], side["high_wins"], side["low_wins"]) == (2, 0.0, 0, 0)


def test_pairwise_resumes_and_stops_at_its_spend_cap(tmp_path: Path) -> None:
    tiered_run(tmp_path, LONGER_HIGH)
    model = FakeModel(prefers_longer, cost_usd=0.5)
    request = api.PairwiseRequest(run=tmp_path, model=COMPARER, max_usd=1.0, workers=1)
    out = api.judge_check(ROOT, request, KEYS, runtime=runtime_for(FakeJudge(), model))
    assert (len(model.calls), out.done, out.not_done) == (2, 2, 4)
    assert out.stopped and "cap" in out.stopped
    api.judge_check(ROOT, request.model_copy(update={"max_usd": None}), KEYS, runtime=runtime_for(FakeJudge(), model))
    assert len(model.calls) == 6
    api.judge_check(ROOT, request.model_copy(update={"max_usd": None}), KEYS, runtime=runtime_for(FakeJudge(), model))
    assert len(model.calls) == 6


def test_a_bad_reply_is_an_error_ask_not_a_pick(tmp_path: Path) -> None:
    tiered_run(tmp_path, LONGER_HIGH[:1])
    out = api.judge_check(
        ROOT,
        api.PairwiseRequest(run=tmp_path, model=COMPARER),
        KEYS,
        runtime=runtime_for(FakeJudge(), FakeModel(lambda text: "not json")),
    )
    assert (out.done, out.not_done) == (0, 1) and out.first_error


def test_a_missing_model_key_stops_before_any_call(tmp_path: Path) -> None:
    tiered_run(tmp_path, LONGER_HIGH)
    model = FakeModel(prefers_longer)
    with pytest.raises(ModelKeyMissing, match="OPENAI_API_KEY"):
        api.judge_check(
            ROOT, api.PairwiseRequest(run=tmp_path, model=COMPARER), {}, runtime=runtime_for(FakeJudge(), model)
        )
    assert model.calls == []


def test_absolute_wins_beyond_the_judge_noise_use_the_repeat_pass_sd(tmp_path: Path) -> None:
    folder = tiered_run(tmp_path, LONGER_HIGH)
    pairs = pairwise.find_pairs(folder, SCORER)
    noise: dict[Vertical, JudgeNoise] = {
        "research": JudgeNoise(n=10, sd=0.1, mean_abs_diff=0.05)
    }  # gap: 1.96 * sqrt 2 * 0.1
    report = pairwise.pairwise_report(pairs, [], noise)
    beyond = report.absolute_beyond_noise["exa.research"]
    assert beyond.threshold == pytest.approx(0.2772, abs=1e-4)
    assert (beyond.high_wins, beyond.low_wins) == (4, 2)
    tight = pairwise.pairwise_report(pairs, [], {"research": JudgeNoise(n=10, sd=0.2, mean_abs_diff=0.1)})
    assert (
        tight.absolute_beyond_noise["exa.research"].high_wins,
        tight.absolute_beyond_noise["exa.research"].low_wins,
    ) == (0, 0)


# --- closed-book ------------------------------------------------------------------------------------------------------


def test_closed_book_rate_per_source() -> None:
    prompts = [
        prompt("a", source_feed="arxiv"),
        prompt("b", source_feed="arxiv"),
        prompt("c", source_feed="sec"),
        prompt("d"),
    ]
    report = closed_book.closed_book_report(prompts, {"a": 0.9, "b": 0.5, "c": 0.85, "d": 0.2})
    assert (report.overall.right, report.overall.n) == (2, 4)
    assert report.by_source["arxiv"].rate == 0.5 and report.by_source["sec"].rate == 1.0
    assert report.by_source["unknown"].right == 0
    assert report.memorised == ["a", "c"]


def suite_dir(tmp_path: Path) -> Path:
    data = tmp_path / "data_sets"
    (data / "suites").mkdir(parents=True)
    (data / "mini").mkdir()
    rows = [
        {"id": "q1", "tool": "search", "query": "Who won in 2025?", "split": "test", "source_feed": "news"},
        {"id": "q2", "tool": "search", "query": "What is 2+2?", "split": "test", "source_feed": "math"},
        {"id": "q3", "tool": "research", "query": "Survey the field.", "split": "test", "source_feed": "math"},
    ]
    questions = data / "mini" / "q.jsonl"
    questions.write_text("".join(json.dumps(row) + "\n" for row in rows))

    sha = hashlib.sha256(questions.read_bytes()).hexdigest()
    (data / "mini" / "q.toml").write_text(f'source = "q.jsonl"\nsha256 = "{sha}"\ntools = ["search", "research"]\n')
    (data / "suites" / "mini.toml").write_text('name = "mini"\nmanifests = ["mini/q.toml"]\n')
    return tmp_path


def test_closed_book_answers_with_no_web_and_reports_the_judged_share_per_source(tmp_path: Path) -> None:
    root = suite_dir(tmp_path)
    model = FakeModel(lambda text: "4" if "2+2" in text else "I don't know")
    judge = FakeJudge()
    judge.judgements = {"4": dims(9, 9, 9, 9, 9), "I don't know": dims(1, 1, 1, 1, 1)}
    request = api.ClosedBookRequest(suite="mini", model="anthropic/claude-opus-5-5")
    out = api.judge_check(root, request, KEYS, runtime=runtime_for(judge, model))
    assert len(model.calls) == 3 and all("no web access" in text for _, text in model.calls)
    report = report_of(out)
    assert report["by_source"]["math"]["right"] == 1 and report["by_source"]["math"]["n"] == 2
    assert report["by_source"]["news"]["right"] == 0
    assert report["memorised"] == ["q2"]
    again = api.judge_check(root, request, KEYS, runtime=runtime_for(judge, model))
    assert len(model.calls) == 3 and again.report_json == out.report_json


def test_closed_book_records_no_temperature_since_it_sends_none(tmp_path: Path) -> None:
    root = suite_dir(tmp_path)
    request = api.ClosedBookRequest(suite="mini", model="anthropic/claude-opus-5-5")
    api.judge_check(root, request, KEYS, runtime=runtime_for(FakeJudge(), FakeModel(lambda _text: "4")))
    (run_json,) = (root / "runs" / "v3").glob("closed-book-*/run.json")
    assert RunManifest.model_validate_json(run_json.read_text()).answer_writer.temperature is None


# --- planted errors ---------------------------------------------------------------------------------------------------

TEXT = "Revenue was 1,250 in 2024, said Ada Lovelace, then Alan Turing agreed. See https://example.com/a/123 for more."


def test_planted_errors_are_deterministic_for_a_seed() -> None:
    for kind in ("number", "date", "name"):
        one = planted_errors.plant(TEXT, [], kind, seed=3, key="r1")
        assert one is not None and one.text != TEXT
        assert one == planted_errors.plant(TEXT, [], kind, seed=3, key="r1")
        assert "https://example.com/a/123" in one.text
    number = planted_errors.plant(TEXT, [], "number", seed=3, key="r1")
    assert number is not None and "1,250" not in number.text and "2024" in number.text
    date = planted_errors.plant(TEXT, [], "date", seed=3, key="r1")
    assert date is not None and "2024" not in date.text and "1,250" in date.text
    name = planted_errors.plant(TEXT, [], "name", seed=3, key="r1")
    assert name is not None and (name.text.count("Ada Lovelace"), name.text.count("Alan Turing")) in {(2, 0), (0, 2)}
    differs = {planted_errors.plant(TEXT, [], "number", seed=s, key="r1").text for s in range(10)}  # type: ignore[union-attr]
    assert len(differs) > 1


def test_a_rule_with_nothing_to_change_plants_nothing() -> None:
    assert planted_errors.plant("No figures here at all.", [], "number", seed=0, key="r") is None
    assert planted_errors.plant("Only Ada Lovelace here.", [], "name", seed=0, key="r") is None
    assert planted_errors.plant("No sources.", [], "no_sources", seed=0, key="r") is None
    stripped = planted_errors.plant(
        "See https://example.com/x.", ["https://example.com/x"], "no_sources", seed=0, key="r"
    )
    assert stripped is not None and stripped.citations == [] and "https://" not in stripped.text


def test_planted_report_gives_mean_drop_and_share_detected() -> None:
    rows = [
        planted_errors.PlantedScore(
            original_id="a", kind="number", tool="research", original=0.9, planted=0.5, noise_drop=4 / 9
        ),
        planted_errors.PlantedScore(
            original_id="b", kind="number", tool="research", original=0.9, planted=0.9, noise_drop=0
        ),
        planted_errors.PlantedScore(
            original_id="c", kind="number", tool="research", original=0.8, planted=0.7, noise_drop=1 / 9
        ),
        planted_errors.PlantedScore(original_id="a", kind="date", tool="research", original=0.8, planted=0.85),
    ]
    noise: dict[Vertical, JudgeNoise] = {
        "research": JudgeNoise(n=10, sd=0.05, mean_abs_diff=0.04)
    }  # gap: drop > 0.1386
    report = planted_errors.planted_report(rows, noise)
    number = report.by_kind["number"]
    assert number.n == 3 and number.mean_drop == pytest.approx(0.5 / 3)
    assert number.share_detected == pytest.approx(2 / 3) and number.share_beyond_noise == pytest.approx(1 / 3)
    assert report.by_kind["date"].share_detected == 0.0


def planted_run(tmp_path: Path) -> RunFolder:
    configs = ("exa.research@high", "parallel.research@high")
    texts = {1: TEXT, 2: "In 2023 Grace Hopper met Alan Turing; 42 people came.", 3: "Nothing checkable."}
    responses = [
        response(f"p{i}", cfg, response_id=f"r{i}-{cfg}").model_copy(update={"text": text})
        for cfg in configs
        for i, text in texts.items()
    ]
    folder = write_run(tmp_path, [prompt(f"p{i}") for i in texts], responses)
    folder.manifest.write_text(manifest(*configs).model_dump_json())
    lines = [verdict(r, coverage=9.0, factual_accuracy=9.0).model_copy(update={"cost_usd": 0.4}) for r in responses]
    first_pass(folder, SCORER).verdict_file.parent.mkdir(parents=True, exist_ok=True)
    first_pass(folder, SCORER).verdict_file.write_text("".join(v.model_dump_json() + "\n" for v in lines))
    return folder


def test_planted_errors_are_judged_apart_and_the_report_shows_the_drop(tmp_path: Path) -> None:
    folder = planted_run(tmp_path)
    before = first_pass(folder, SCORER).verdict_file.read_bytes()
    judge = FakeJudge()
    original_texts = {r.text for r in read_jsonl(folder.responses, Response)}
    request = api.PlantedErrorsRequest(run=tmp_path, size=6, seed=0, kinds=("number", "name"))
    out = api.judge_check(ROOT, request, {}, runtime=runtime_for(judge))
    assert first_pass(folder, SCORER).verdict_file.read_bytes() == before
    assert out.done == 8  # number: four answers have one; name: four have two names; "Nothing checkable." neither
    assert not set(judge.scored) & original_texts
    report = report_of(out)
    number = report["by_kind"]["number"]
    assert number["n"] == 4 and number["mean_drop"] == pytest.approx(0.9 - 0.8)  # the fake judge's default is 0.8
    assert report["skipped"]["number"] == 2
    assert folder.scorer_versions() == [SCORER]


# --- dry runs ---------------------------------------------------------------------------------------------------------


def test_every_dry_run_counts_calls_and_cost_and_makes_none(tmp_path: Path) -> None:
    for name in ("pw", "pe"):
        (tmp_path / name).mkdir()
    runs: dict[str, tuple[RunFolder, Any]] = {
        "pairwise": (
            tiered_run(tmp_path / "pw", LONGER_HIGH),
            api.PairwiseRequest(run=tmp_path / "pw", model=COMPARER),
        ),
        "planted-errors": (planted_run(tmp_path / "pe"), api.PlantedErrorsRequest(run=tmp_path / "pe", size=6)),
    }
    judge, model = FakeJudge(), FakeModel()
    plans = {}
    for name, (folder, request) in runs.items():
        listing = sorted(p for p in folder.root.rglob("*"))
        plans[name] = api.plan_judge_check(ROOT, request, KEYS, runtime=runtime_for(judge, model))
        assert sorted(p for p in folder.root.rglob("*")) == listing
    assert (judge.gathered, judge.scored, model.calls) == ([], [], [])
    assert plans["pairwise"].model_calls == 6 and plans["pairwise"].judge_calls == 0
    assert plans["planted-errors"].judge_calls > 0
    assert plans["planted-errors"].judge_cost_usd == pytest.approx(plans["planted-errors"].judge_calls * 0.4)
    root = suite_dir(tmp_path / "cb")
    closed = api.plan_judge_check(root, api.ClosedBookRequest(suite="mini"), KEYS, runtime=runtime_for(judge, model))
    assert (closed.model_calls, closed.judge_calls) == (3, 3)
    assert not (root / "runs").exists() and model.calls == []


# --- command line -----------------------------------------------------------------------------------------------------


class CheckApi:
    """The real api's models and errors; ``judge_check`` and ``plan_judge_check`` recorded."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(api, name)

    def judge_check(self, root: Path, request: Any, env: Any) -> Any:
        self.requests.append(("run", request))
        return api.CheckOutcome(
            check="pairwise",
            run_dir=getattr(request, "run", root),
            report_json=Path("r.json"),
            report_md=Path("r.md"),
            done=3,
            not_done=0,
        )

    def plan_judge_check(self, root: Path, request: Any, env: Any) -> Any:
        self.requests.append(("plan", request))
        return api.CheckPlan(check="pairwise", run_dir=request.run, model_calls=6, model_cost_usd=0.5, judge_calls=0)


@pytest.fixture
def check_api(monkeypatch: pytest.MonkeyPatch) -> CheckApi:
    from webench.cli import commands, env

    fake = CheckApi()
    monkeypatch.setattr(commands, "real_api", fake)
    monkeypatch.setattr(env, "run_env", lambda root: {})
    return fake


def test_cli_dispatches_each_check_and_its_dry_run(check_api: CheckApi, capsys: pytest.CaptureFixture[str]) -> None:
    from webench.cli import __main__ as cli

    run = str(ROOT / "runs" / "v3" / "x")
    assert (
        cli.run(["judge-check", "pairwise", "--run", run, "--seed", "3", "--both-orders", "--max-usd", "2"], root=ROOT)
        == 0
    )
    assert cli.run(["judge-check", "pairwise", "--run", run, "--dry-run"], root=ROOT) == 0
    assert "6 model calls" in capsys.readouterr().out
    assert cli.run(["judge-check", "planted-errors", "--run", run, "--kinds", "number", "date"], root=ROOT) == 0
    assert cli.run(["judge-check", "closed-book", "--suite", "v2-search", "--limit", "5"], root=ROOT) == 0
    kinds = [(mode, type(request).__name__) for mode, request in check_api.requests]
    assert kinds == [
        ("run", "PairwiseRequest"),
        ("plan", "PairwiseRequest"),
        ("run", "PlantedErrorsRequest"),
        ("run", "ClosedBookRequest"),
    ]
    first = check_api.requests[0][1]
    assert (first.seed, first.both_orders, first.max_usd) == (3, True, 2.0)
    assert check_api.requests[2][1].kinds == ("number", "date")
    assert check_api.requests[3][1].limit == 5


# --- review fixes -----------------------------------------------------------------------------------------------------


def test_model_family_reads_a_claude_served_under_a_dotted_cloud_name() -> None:
    assert model_family("bedrock/us.anthropic.claude-sonnet-5-5-v1:0") == "anthropic"
    assert model_family("vertex_ai/meta.llama4-70b") == "meta"


def test_a_named_variant_of_a_tier_never_takes_the_default_tiers_place(tmp_path: Path) -> None:
    folder = tiered_run(tmp_path, LONGER_HIGH[:1])
    run_json = RunManifest.model_validate_json(folder.manifest.read_text())
    named = ManifestVendorConfig(name="exa.research@high.big", vendor="exa", tool="research", tier="high")
    folder.manifest.write_text(
        run_json.model_copy(
            update={"vendor_configs": {**run_json.vendor_configs, "feedfeedfeedfeed": named}}
        ).model_dump_json()
    )
    extra = tiered("p1", "exa.research@high", "the named variant's answer").model_copy(
        update={"response_id": "r-p1-big", "vendor_config": named.name, "vendor_config_hash": "feedfeedfeedfeed"}
    )
    folder.responses.write_text(folder.responses.read_text() + extra.model_dump_json() + "\n")
    verdicts = first_pass(folder, SCORER).verdict_file
    verdicts.write_text(verdicts.read_text() + verdict(extra, coverage=1.0).model_dump_json() + "\n")
    (pair,) = pairwise.find_pairs(folder, SCORER)
    assert pair.high.response_id == "r-p1-exa.research@high"


@pytest.mark.parametrize("margin", ["Infinity", "9" * 400])
def test_a_pick_with_a_malformed_why_or_margin_is_kept_and_read_back(tmp_path: Path, margin: str) -> None:
    tiered_run(tmp_path, LONGER_HIGH[:1])
    model = FakeModel(lambda text: f'{{"winner": "A", "margin": {margin}, "why": ["a", "b"]}}')
    request = api.PairwiseRequest(run=tmp_path, model=COMPARER)
    out = api.judge_check(ROOT, request, KEYS, runtime=runtime_for(FakeJudge(), model))
    assert (out.done, out.not_done) == (1, 0)
    again = api.judge_check(ROOT, request, KEYS, runtime=runtime_for(FakeJudge(), model))
    assert (again.done, len(model.calls)) == (1, 1)


def test_a_pick_made_on_other_notes_is_asked_again(tmp_path: Path) -> None:
    folder = tiered_run(tmp_path, LONGER_HIGH)
    model = FakeModel(prefers_longer)
    request = api.PairwiseRequest(run=tmp_path, model=COMPARER)
    api.judge_check(ROOT, request, KEYS, runtime=runtime_for(FakeJudge(), model))
    verdicts = first_pass(folder, SCORER).verdict_file
    renoted = [v.model_copy(update={"rationale": "other notes"}) for v in read_jsonl(verdicts, Verdict)]
    verdicts.write_text("".join(v.model_dump_json() + "\n" for v in renoted))
    out = api.judge_check(ROOT, request, KEYS, runtime=runtime_for(FakeJudge(), model))
    assert (len(model.calls), out.done) == (12, 6)


def failing(message: str) -> Any:
    def reply(text: str) -> str:
        raise RuntimeError(message)

    return reply


def test_a_key_in_a_model_error_reaches_neither_the_files_nor_the_first_error(tmp_path: Path) -> None:
    tiered_run(tmp_path, LONGER_HIGH[:1])
    keys = {"OPENAI_API_KEY": "sk-not-a-real-key-0123456789"}
    model = FakeModel(failing(f"401 for key {keys['OPENAI_API_KEY']}"))
    out = api.judge_check(
        ROOT, api.PairwiseRequest(run=tmp_path, model=COMPARER), keys, runtime=runtime_for(FakeJudge(), model)
    )
    assert out.first_error and "401" in out.first_error
    assert keys["OPENAI_API_KEY"] not in out.first_error
    assert all(keys["OPENAI_API_KEY"] not in p.read_text() for p in (tmp_path / "checks").rglob("*") if p.is_file())


def test_closed_book_says_why_an_answer_failed_and_keeps_the_key_out(tmp_path: Path) -> None:
    root = suite_dir(tmp_path)
    keys = {"ANTHROPIC_API_KEY": "sk-not-a-real-key-0123456789"}
    model = FakeModel(failing(f"401 for key {keys['ANTHROPIC_API_KEY']}"))
    request = api.ClosedBookRequest(suite="mini", model="anthropic/claude-opus-5-5")
    out = api.judge_check(root, request, keys, runtime=runtime_for(FakeJudge(), model))
    assert out.not_done == 3 and out.first_error and "401" in out.first_error
    assert keys["ANTHROPIC_API_KEY"] not in out.first_error
    assert keys["ANTHROPIC_API_KEY"] not in RunFolder(out.run_dir).responses.read_text()


def test_closed_book_folder_follows_the_suites_ids_file() -> None:
    files = [SuiteFile(path="q.jsonl", sha256="a" * 64)]
    plain = closed_book.run_hash(files, None, "m", "test")
    pinned = closed_book.run_hash(files, SuiteFile(path="ids.txt", sha256="b" * 64), "m", "test")
    assert plain != pinned


def test_a_copy_left_blank_is_not_planted() -> None:
    assert planted_errors.plant("x", [], "half", seed=0, key="r") is None
    only_link = "https://example.com/x"
    assert planted_errors.plant(only_link, [only_link], "no_sources", seed=0, key="r") is None


def test_a_kind_asked_twice_is_planted_once(tmp_path: Path) -> None:
    folder = planted_run(tmp_path)
    originals = [r for r in read_jsonl(folder.responses, Response) if r.text == TEXT][:1]
    prompts = {p.id: p for p in read_jsonl(folder.prompts, Prompt)}
    made = planted_errors.copies(prompts, originals, ("number", "number", "date"), 0)
    assert [copy.kind for copy in made.index] == ["number", "date"] and len(made.responses) == 2
    assert made.skipped == {"number": 0, "date": 0}


def test_another_size_on_a_checks_fixed_sample_is_refused_in_the_checks_own_words(tmp_path: Path) -> None:
    planted_run(tmp_path)
    request = api.PlantedErrorsRequest(run=tmp_path, size=3, kinds=("control",))
    api.judge_check(ROOT, request, {}, runtime=runtime_for(FakeJudge()))
    with pytest.raises(RepeatSampleChanged) as refused:
        api.judge_check(ROOT, request.model_copy(update={"size": 4}), {}, runtime=runtime_for(FakeJudge()))
    assert "size 3" in str(refused.value) and "--repeat-sample" not in str(refused.value)


def test_cli_dry_run_says_where_the_cap_would_stop_the_check(
    check_api: CheckApi, capsys: pytest.CaptureFixture[str]
) -> None:
    from webench.cli import __main__ as cli

    run = str(ROOT / "runs" / "v3" / "x")
    assert cli.run(["judge-check", "pairwise", "--run", run, "--dry-run", "--max-usd", "2"], root=ROOT) == 0
    assert "--max-usd stops starting calls at $2.00 of known spend" in capsys.readouterr().out


def test_a_spend_cap_that_is_not_finite_is_refused(tmp_path: Path) -> None:
    for make in (
        lambda cap: api.PairwiseRequest(run=tmp_path, max_usd=cap),
        lambda cap: api.PlantedErrorsRequest(run=tmp_path, max_usd=cap),
        lambda cap: api.ClosedBookRequest(suite="mini", max_usd=cap),
    ):
        for cap in (float("inf"), float("nan")):
            with pytest.raises(ValidationError):
                make(cap)


def test_closed_book_refuses_a_folder_name_that_leaves_the_runs_folder(tmp_path: Path) -> None:
    root = suite_dir(tmp_path)
    model = FakeModel(lambda text: "4")
    for name in ("../../outside", "a/b"):
        request = api.ClosedBookRequest(suite="mini", model="anthropic/claude-opus-5-5", name=name)
        with pytest.raises(InvalidRunName):
            api.judge_check(root, request, KEYS, runtime=runtime_for(FakeJudge(), model))
        with pytest.raises(InvalidRunName):
            api.plan_judge_check(root, request, KEYS, runtime=runtime_for(FakeJudge(), model))
    (root / "data_sets" / "suites" / "mini.toml").write_text('name = "../../mini"\nmanifests = ["mini/q.toml"]\n')
    with pytest.raises(InvalidRunName):
        api.judge_check(
            root,
            api.ClosedBookRequest(suite="mini", model="anthropic/claude-opus-5-5"),
            KEYS,
            runtime=runtime_for(FakeJudge(), model),
        )
    assert model.calls == [] and not (root / "runs").exists() and not (tmp_path.parent / "outside").exists()


def test_the_comparer_reads_the_question_as_each_answer_was_asked_it(tmp_path: Path) -> None:
    folder = tiered_run(tmp_path, LONGER_HIGH[:1])
    (pair,) = pairwise.find_pairs(folder, SCORER)
    dated = pair.prompt.model_copy(update={"text": "What changed as of {today}?"})
    same_day = pair.model_copy(update={"prompt": dated})
    asked_once = pairwise.ask_prompt(same_day, "low_first")
    assert asked_once.count("Question:") == 1 and f"as of {pair.low.started_at.date().isoformat()}?" in asked_once
    later = pair.high.model_copy(update={"started_at": pair.high.started_at + timedelta(days=3)})
    days_apart = same_day.model_copy(update={"high": later})
    low_day, high_day = pair.low.started_at.date().isoformat(), later.started_at.date().isoformat()
    for order, a_day, b_day in (("low_first", low_day, high_day), ("high_first", high_day, low_day)):
        text = pairwise.ask_prompt(days_apart, order)  # type: ignore[arg-type]
        assert f"(as answer A was asked it) What changed as of {a_day}?" in text
        assert f"(as answer B was asked it) What changed as of {b_day}?" in text
    fixed = pair.model_copy(update={"prompt": pair.prompt.model_copy(update={"reference_date": T0.date()})})
    assert f"(Asked as of {T0.date().isoformat()}.)" in pairwise.ask_prompt(fixed, "low_first")


def drop_response(folder: RunFolder, response_id: str) -> None:
    kept = [r for r in read_jsonl(folder.responses, Response) if r.response_id != response_id]
    folder.responses.write_text("".join(r.model_dump_json() + "\n" for r in kept))


def test_a_sampled_answer_the_run_no_longer_has_is_left_out_not_waited_for(tmp_path: Path) -> None:
    planted = planted_run(tmp_path)
    request = api.PlantedErrorsRequest(run=tmp_path, size=6, seed=0, kinds=("number",))
    judge = FakeJudge()
    assert api.judge_check(ROOT, request, {}, runtime=runtime_for(judge)).done == 4
    sample = json.loads(next((planted.root / "checks" / "planted-errors").glob("sample-*.json")).read_text())
    gone = next(i for i in sample["response_ids"] if i.startswith("r1-"))
    drop_response(planted, gone)
    assert api.plan_judge_check(ROOT, request, {}, runtime=runtime_for(judge)).judge_calls == 0
    again = api.judge_check(ROOT, request, {}, runtime=runtime_for(judge))
    assert (again.done, again.not_done) == (3, 0)


def test_the_control_is_an_unchanged_copy_and_the_other_kinds_drop_is_read_against_it() -> None:
    control = planted_errors.plant(TEXT, ["https://example.com/x"], "control", seed=0, key="r")
    assert control is not None and (control.text, control.citations) == (TEXT, ["https://example.com/x"])
    assert planted_errors.plant("  ", [], "control", seed=0, key="r") is None
    rows = [
        planted_errors.PlantedScore(original_id="a", kind="number", tool="research", original=0.9, planted=0.6),
        planted_errors.PlantedScore(original_id="a", kind="control", tool="research", original=0.9, planted=0.8),
    ]
    report = planted_errors.planted_report(rows, {})
    assert report.by_kind["number"].drop_beyond_control == pytest.approx(0.2)
    extra = rows[1].model_copy(update={"original_id": "b", "planted": 0.0})
    partial = planted_errors.planted_report([*rows, extra], {})
    assert partial.by_kind["number"].drop_beyond_control == pytest.approx(0.2)
    disjoint = planted_errors.planted_report([rows[0], extra], {})
    assert disjoint.by_kind["number"].drop_beyond_control is None
    assert report.by_kind["control"].drop_beyond_control is None
    assert planted_errors.planted_report(rows[:1], {}).by_kind["number"].drop_beyond_control is None
    assert "| number | 1 | +30.0 | +20.0 |" in planted_errors.render(report, SCORER)


def test_a_command_that_takes_the_lock_after_another_finished_asks_nothing_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiered_run(tmp_path, LONGER_HIGH)
    request = api.PairwiseRequest(run=tmp_path, model=COMPARER)
    first, second = FakeModel(prefers_longer), FakeModel(prefers_longer)
    from webench.store import FileLock

    raced: list[bool] = []

    class LockAfterTheOtherCommand(FileLock):
        def __enter__(self) -> Self:
            if not raced:
                raced.append(True)
                api.judge_check(ROOT, request, KEYS, runtime=runtime_for(FakeJudge(), first))
            return super().__enter__()

    monkeypatch.setattr(judge_checks, "FileLock", LockAfterTheOtherCommand)
    out = api.judge_check(ROOT, request, KEYS, runtime=runtime_for(FakeJudge(), second))
    assert (len(first.calls), len(second.calls), out.done) == (6, 0, 6)


def test_planted_versions_cannot_replace_inputs_during_scoring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = planted_run(tmp_path)
    request = api.PlantedErrorsRequest(run=tmp_path, size=6, kinds=("number",), seed=0)
    first, second = FakeJudge(), FakeJudge(version="another-judge")
    version = scorer(second).scorer_version
    other_verdicts = [
        v.model_copy(update={"scorer_version": version}) for v in read_jsonl(folder.verdicts(SCORER), Verdict)
    ]
    folder.verdicts(version).write_text("".join(v.model_dump_json() + "\n" for v in other_verdicts))
    other = request.model_copy(update={"seed": 7})

    def interleave(*args: Any, **kwargs: Any) -> Any:
        monkeypatch.setattr(judge_checks, "score_run", score_run)
        with contextlib.suppress(LockHeld):
            api.judge_check(ROOT, other, {}, runtime=runtime_for(second))
        return score_run(*args, **kwargs)

    monkeypatch.setattr(judge_checks, "score_run", interleave)
    assert api.judge_check(ROOT, request, {}, runtime=runtime_for(first)).done == 4
    assert api.judge_check(ROOT, other, {}, runtime=runtime_for(second)).done == 4
    originals = read_jsonl(folder.responses, Response)
    for judge, seed in ((first, 0), (second, 7)):
        expected = [
            p.text
            for r in originals
            if (p := planted_errors.plant(r.text or "", r.citations, "number", seed=seed, key=r.response_id))
        ]
        assert sorted(judge.scored) == sorted(expected)


def test_concurrent_closed_book_limits_preserve_all_prompts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = suite_dir(tmp_path)
    small = api.ClosedBookRequest(suite="mini", limit=1)
    larger = small.model_copy(update={"limit": 3})
    model = FakeModel(lambda _: "answer")
    runtime = runtime_for(FakeJudge(), model)
    write_lines = judge_checks._write_lines

    def interleave(path: Path, records: Any) -> None:
        monkeypatch.setattr(judge_checks, "_write_lines", write_lines)
        with contextlib.suppress(LockHeld):
            api.judge_check(root, larger, KEYS, runtime=runtime)
        write_lines(path, records)

    monkeypatch.setattr(judge_checks, "_write_lines", interleave)
    out = api.judge_check(root, small, KEYS, runtime=runtime)
    folder = RunFolder(out.run_dir)
    assert {r.prompt_id for r in read_jsonl(folder.responses, Response)} <= {
        p.id for p in read_jsonl(folder.prompts, Prompt)
    }
    assert api.judge_check(root, larger, KEYS, runtime=runtime).done == 3
    assert len(model.calls) == 3


def test_number_mutation_preserves_citation_markers_and_changes_the_claim() -> None:
    markers = "[1][12] [3, 4] [5–7]"
    assert planted_errors.plant(f"According to the sources {markers}.", [], "number", seed=0, key="r") is None
    for seed in range(10):
        copy = planted_errors.plant(f"Revenue rose (16.5%) {markers}.", [], "number", seed=seed, key="r")
        assert copy is not None and markers in copy.text and "16.5%" not in copy.text


def test_planted_plan_reuses_scored_kinds_after_switching_back(tmp_path: Path) -> None:
    planted_run(tmp_path)
    request = api.PlantedErrorsRequest(run=tmp_path, size=6, kinds=("number",))
    judge = FakeJudge()
    runtime = runtime_for(judge)
    assert api.judge_check(ROOT, request, {}, runtime=runtime).done == 4
    assert api.judge_check(ROOT, request.model_copy(update={"kinds": ("control",)}), {}, runtime=runtime).done == 6
    calls = len(judge.scored)
    plan = api.plan_judge_check(ROOT, request, {}, runtime=runtime)
    assert api.judge_check(ROOT, request, {}, runtime=runtime).done == 4
    assert plan.judge_calls == len(judge.scored) - calls == 0
    assert plan.judge_cost_usd == 0


def test_pairwise_reads_only_the_asked_models_picks(tmp_path: Path) -> None:
    folder = tiered_run(tmp_path, LONGER_HIGH[:1])
    (pair,) = pairwise.find_pairs(folder, SCORER)
    first, second = "openai/team/model", "openai/team_model"
    order = pairwise.ask_order(0, pair)
    old = pairwise.Ask(
        prompt_id=pair.prompt_id,
        variant=pair.variant,
        order=order,
        prompt_sha256=pairwise.ask_key(pair, order)[-1],
        model=first,
        winner="low",
    )
    pairwise.asks_path(folder, first).parent.mkdir(parents=True)
    pairwise.asks_path(folder, first).write_text(old.model_dump_json() + "\n")
    model = FakeModel(prefers_longer)
    runtime = runtime_for(FakeJudge(), model)
    request = api.PairwiseRequest(run=tmp_path, model=second)
    misplaced = pairwise.asks_path(folder, second)
    misplaced.write_text(old.model_dump_json() + "\n")
    assert api.plan_judge_check(ROOT, request, KEYS, runtime).model_calls == 1
    report = report_of(api.judge_check(ROOT, request, KEYS, runtime))
    assert report["variants"]["exa.research"]["high_wins"] == 1
    assert pairwise.asks_path(folder, first) != pairwise.asks_path(folder, second)
    assert api.plan_judge_check(ROOT, request, KEYS, runtime).model_calls == 0
    request = request.model_copy(update={"model": first})
    assert report_of(api.judge_check(ROOT, request, KEYS, runtime))["variants"]["exa.research"]["low_wins"] == 1
    assert [name for name, _ in model.calls] == [second]
    assert pairwise.pairwise_report([pair], [old], {}, model=second).variants[pair.variant].pairs == 0


@pytest.mark.parametrize("change", ["limit", "scorer"])
def test_overlapping_closed_book_reports_publish_matching_json_and_markdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    root = suite_dir(tmp_path)
    small = api.ClosedBookRequest(suite="mini", limit=1)
    large = small.model_copy(update={"limit": 3}) if change == "limit" else small
    first, second = FakeJudge(), FakeJudge(version="second")
    second.judgements = {"answer": dims(2, 2, 2, 2, 2)}
    model = FakeModel(lambda _: "answer")
    first_runtime = runtime_for(first, model)
    second_runtime = first_runtime if change == "limit" else runtime_for(second, model)
    first_json, second_publishing, second_finished = Event(), Event(), Event()

    def interleave(path: Path, data: bytes) -> None:
        atomic_write(path, data)
        if path.suffix == ".json" and not first_json.is_set():
            first_json.set()
            assert second_publishing.wait(10)
            second_finished.wait(0.5)

    def publish_report(folder: RunFolder, check: str, report: Any, markdown: str) -> tuple[Path, Path]:
        if first_json.is_set():
            second_publishing.set()
        return common.write_report(folder, check, report, markdown)

    monkeypatch.setattr(common, "atomic_write", interleave)
    monkeypatch.setattr(judge_checks, "write_report", publish_report)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(api.judge_check, root, small, KEYS, first_runtime)
        assert first_json.wait(10)
        try:
            out = api.judge_check(root, large, KEYS, second_runtime)
        finally:
            second_finished.set()
        pending.result(timeout=10)
    report = closed_book.ClosedBookReport.model_validate(report_of(out))
    assert out.report_md is not None
    assert out.report_md.read_text() == closed_book.render(
        report, scorer(second if change == "scorer" else first).scorer_version
    )


@pytest.mark.parametrize(
    ("kind", "marker", "fact"), [("number", "2.", "42"), ("number", "12)", "3.5"), ("date", "2024.", "1999")]
)
def test_list_markers_are_never_planted_facts(kind: planted_errors.Kind, marker: str, fact: str) -> None:
    lines = f"Summary\n  {marker} First claim\n1) Second claim"
    assert planted_errors.plant(lines, [], kind, seed=0, key="r") is None
    for seed in range(10):
        changed = planted_errors.plant(f"{lines} with {fact} items.", [], kind, seed=seed, key="r")
        assert changed is not None and changed.text.startswith(lines) and fact not in changed.text


def test_corrected_list_copy_cannot_resume_an_ordinal_verdict(tmp_path: Path) -> None:
    folder = planted_run(tmp_path)
    original = read_jsonl(folder.responses, Response)[0].model_copy(update={"text": "2. Revenue was 42."})
    folder.responses.write_text(original.model_dump_json() + "\n")
    made = original.model_copy(
        update={"response_id": original.response_id + "~number", "prompt_id": original.prompt_id + "~number"}
    )
    copies = planted_errors.planted_folder(folder)
    path = copies.verdicts(SCORER)
    path.parent.mkdir(parents=True)
    path.write_text(verdict(made).model_dump_json() + "\n")
    request = api.PlantedErrorsRequest(run=tmp_path, kinds=("number",))
    assert api.plan_judge_check(ROOT, request, {}, runtime_for(FakeJudge())).judge_calls == 1


def test_replaced_fixed_sample_requires_explicit_redraw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    check = planted_errors.CHECK
    folder = planted_run(tmp_path)
    request = api.PlantedErrorsRequest(run=tmp_path)
    judge = FakeJudge()
    runtime = runtime_for(judge)
    original = report_of(api.judge_check(ROOT, request, {}, runtime))
    for path, rows in (
        (folder.responses, read_jsonl(folder.responses, Response)),
        (folder.verdicts(SCORER), read_jsonl(folder.verdicts(SCORER), Verdict)),
    ):
        path.write_text(
            "".join(
                row.model_copy(update={"response_id": "new-" + row.response_id}).model_dump_json() + "\n"
                for row in rows
            )
        )
    calls = len(judge.scored)
    sample = next((folder.root / "checks" / check).glob("sample-*.json"))
    monkeypatch.setattr(judge_checks, "Runtime", lambda: runtime)
    for flags in (["--dry-run"], []):
        assert run_cli(["judge-check", check, "--run", str(tmp_path), *flags], root=tmp_path) == 2
        error = capsys.readouterr().err
        assert str(sample) in error and "draw another" in error
    assert len(judge.scored) == calls
    assert json.loads((folder.root / "checks" / f"{check}.json").read_text()) == original
    sample.rename(sample.with_suffix(".old"))
    assert api.judge_check(ROOT, request, {}, runtime).done > 0


@pytest.mark.parametrize(
    ("field", "value", "calls"),
    [
        ("text", "What changed?", 1),
        ("output_schema", {"type": "object", "required": ["result"]}, 1),
        ("category", "changed category", 0),
    ],
)
def test_planted_verdict_reuse_tracks_judge_prompt_inputs(tmp_path: Path, field: str, value: Any, calls: int) -> None:
    folder = planted_run(tmp_path)
    original = read_jsonl(folder.responses, Response)[0]
    folder.responses.write_text(original.model_dump_json() + "\n")
    judge = FakeJudge()
    runtime = runtime_for(judge)
    request = api.PlantedErrorsRequest(run=tmp_path, kinds=("control",))
    assert api.judge_check(ROOT, request, {}, runtime).done == 1
    assert api.plan_judge_check(ROOT, request, {}, runtime).judge_calls == 0

    prompts = read_jsonl(folder.prompts, Prompt)
    updated = [p.model_copy(update={field: value}) if p.id == original.prompt_id else p for p in prompts]
    folder.prompts.write_text("".join(p.model_dump_json(by_alias=True) + "\n" for p in updated))
    assert api.plan_judge_check(ROOT, request, {}, runtime).judge_calls == calls
    assert api.judge_check(ROOT, request, {}, runtime).done == 1
    assert len(judge.scored) == 1 + calls
    assert api.plan_judge_check(ROOT, request, {}, runtime).judge_calls == 0


def test_planted_copy_identity_includes_citations(tmp_path: Path) -> None:
    folder = planted_run(tmp_path)
    original = read_jsonl(folder.responses, Response)[0].model_copy(update={"citations": ["https://example.com/a"]})
    prompts = {p.id: p for p in read_jsonl(folder.prompts, Prompt)}
    first = planted_errors.copies(prompts, [original], ("number",), 0).responses
    changed = original.model_copy(update={"citations": ["https://example.com/b"]})
    second = planted_errors.copies(prompts, [changed], ("number",), 0).responses
    assert first[0].text == second[0].text
    assert first[0].response_id != second[0].response_id


def test_fixed_check_sample_requires_a_current_scored_baseline(tmp_path: Path) -> None:
    folder = planted_run(tmp_path)
    request = api.PlantedErrorsRequest(run=tmp_path, kinds=("control",))
    judge = FakeJudge()
    runtime = runtime_for(judge)
    assert api.judge_check(ROOT, request, {}, runtime).done > 0
    folder.verdicts(SCORER).write_text("")
    before = len(judge.scored)
    with pytest.raises(NothingToCheck, match="first-pass"):
        api.plan_judge_check(ROOT, request, {}, runtime)
    with pytest.raises(NothingToCheck, match="first-pass"):
        api.judge_check(ROOT, request, {}, runtime)
    assert len(judge.scored) == before


def test_fixed_sample_skips_only_answers_without_a_baseline(tmp_path: Path) -> None:
    folder = planted_run(tmp_path)
    judge = FakeJudge()
    runtime = runtime_for(judge)
    request = api.PlantedErrorsRequest(run=tmp_path, size=6, kinds=("control",))
    assert api.judge_check(ROOT, request, {}, runtime).done == 6
    verdicts = read_jsonl(folder.verdicts(SCORER), Verdict)
    kept = [v for v in verdicts if v.response_id != "r1-exa.research@high"]
    folder.verdicts(SCORER).write_text("".join(v.model_dump_json() + "\n" for v in kept))
    numbers = request.model_copy(update={"kinds": ("number",)})
    assert api.plan_judge_check(ROOT, numbers, {}, runtime).judge_calls == 3
    result = api.judge_check(ROOT, numbers, {}, runtime)
    assert result.done == 3 and report_of(result)["by_kind"]["number"]["n"] == 3


def test_large_json_integers_can_be_mutated_without_overflow() -> None:
    number = int("9" * 400)
    text = json.dumps({"counts": [number]})
    changed = planted_errors.plant(text, [], "number", seed=0, key="r")
    assert changed is not None
    assert json.loads(changed.text)["counts"][0] != number


@pytest.mark.parametrize(
    ("number", "scaled"),
    [("12345678901234567", "37037036703703701"), ("12,345,678,901,234,567.89", "37,037,036,703,703,703.67")],
)
def test_planted_numbers_are_scaled_without_losing_precision(number: str, scaled: str) -> None:
    changed = planted_errors.plant(f"Revenue was {number}.", [], "number", seed=4, key="r")
    assert changed is not None
    assert changed.text == f"Revenue was {scaled}."
    assert changed.detail == f"{number} -> {scaled}"


def test_planted_number_rounding_does_not_depend_on_decimal_context() -> None:
    with localcontext() as context:
        context.rounding = ROUND_UP
        changed = planted_errors.plant("There are 3 items.", [], "number", seed=1, key="r")
    assert changed is not None
    assert changed.text == "There are 4 items."


def test_line_wrapped_year_is_a_date_candidate() -> None:
    changed = planted_errors.plant("The revenue peak was in\n2024. It declined afterward.", [], "date", seed=0, key="r")
    assert changed is not None and "2024" not in changed.text


@pytest.mark.parametrize("answer", ['{"counts":[12,18]}', '{"counts": [12, 18], "source": "[1]"}'])
def test_json_array_mutations_keep_json_and_citations_intact(answer: str) -> None:
    for seed in range(8):
        changed = planted_errors.plant(answer, [], "number", seed=seed, key="r")
        assert changed is not None
        before, after = json.loads(answer), json.loads(changed.text)
        assert after.get("source") == before.get("source")
        assert sum(x != y for x, y in zip(before["counts"], after["counts"], strict=True)) == 1


@pytest.mark.parametrize("previous", [False, True])
@pytest.mark.parametrize("failure", ["stage-markdown", "install-markdown", "install-json"])
def test_interrupted_report_publication_can_be_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, previous: bool, failure: str
) -> None:
    folder = RunFolder(tmp_path)
    check = planted_errors.CHECK
    first = planted_errors.planted_report([], {}, seed=0)
    second = planted_errors.planted_report([], {}, seed=1)
    json_path, md_path = tmp_path / f"checks/{check}.json", tmp_path / f"checks/{check}.md"
    if previous:
        common.write_report(folder, check, first, "old")

    replace = Path.replace

    def fail_install(path: Path, target: Path) -> Path:
        if (failure == "install-markdown" and target == md_path) or (failure == "install-json" and target == json_path):
            raise OSError("disk full")
        return replace(path, target)

    def fail_markdown(path: Path, data: bytes) -> None:
        if failure == "stage-markdown" and path.suffix == ".md":
            raise OSError("disk full")
        atomic_write(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(common, "atomic_write", fail_markdown)
        patch.setattr(Path, "replace", fail_install)
        with pytest.raises(OSError, match="disk full"):
            common.write_report(folder, check, second, "new")
    if failure == "install-json":
        assert not json_path.exists()
        assert md_path.read_text() == "new"
    elif previous:
        assert json.loads(json_path.read_text()) == first.model_dump(mode="json")
        assert md_path.read_text() == "old"
    else:
        assert not json_path.exists() and not md_path.exists()
    common.write_report(folder, check, second, "new")
    assert json.loads(json_path.read_text()) == second.model_dump(mode="json")
    assert md_path.read_text() == "new"
