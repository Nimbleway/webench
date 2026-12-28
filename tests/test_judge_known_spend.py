"""What a judging is known to have cost, when some of its costs aren't known: ``api.judge`` reports it, and the vendor
benchmark takes it off the cap its tools share. Offline: a fake judge, fake vendors, made-up prices."""

import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import pytest

from tests.fixtures import SCORER, FakeClock, FakeSleeper, manifest, prompt, response
from tests.judge_fakes import FakeEvidence, FakeJudge, FakeJudgeNotConfigured, scorer, vendor_of, write_run
from tests.v2_root import install_v2
from tests.vendor_fakes import (
    JINA_BODY,
    FakeCompletion,
    FakeHttp,
    FakeHttpResponse,
    FakeRouter,
    research_response,
    search_response,
)
from webench import api
from webench.answer_writer import AnswerWriter
from webench.api.release_benchmark import BenchmarkOutcome
from webench.config import VendorConfigs
from webench.models import Verdict, Vertical
from webench.scoring.judge_shapes import EvidenceLike, JudgeInput, Judgement, Usage
from webench.scoring.repeat import Repeat
from webench.scoring.run import score_run
from webench.store import RunFolder, read_jsonl
from webench.tools import CallContext, ToolAdapter, build_tools

REPO = Path(__file__).resolve().parents[1]
CONFIG = "nimble.research@high"
# An answer costs $0.25 to check on the web and $0.50 to judge. Sums of these are exact, so a cap can be hit exactly.
PRICES: Mapping[str, float] = {"valar:verifier": 0.25, "valar:judge": 0.5}
UNPRICED_WEB = Usage(role="verifier", model="valar:unlisted", calls=1, input_tokens=100, output_tokens=10)
UNPRICED_JUDGE = Usage(role="judge", model="valar:unlisted", calls=6, input_tokens=20, output_tokens=5)

PassName = Literal["first", "repeat"]
Trouble = Literal[
    "scoring raises",
    "scoring raises after a failed web check",
    "scoring times out",
    "judge has no price",
    "a second judge model has no price",
    "web check has no price",
    "evidence key refused",
    "out of credit",
]


class TroubledJudge(FakeJudge):
    """``trouble`` says what happens to the nth answer it is given, counted from 1. As web-evals does, it raises only
    for a refusal (its own ``provider_fatal``)."""

    def __init__(self, trouble: Mapping[int, Trouble] | None = None, hang: Callable[[], None] | None = None) -> None:
        super().__init__()
        self.trouble = dict(trouble or {})
        self.hang = hang
        self.given: list[str] = []  # question texts, in the order their answers came

    def nth(self, item: JudgeInput) -> int:
        with self._lock:
            if item.question not in self.given:
                self.given.append(item.question)
            return self.given.index(item.question) + 1

    def gather_evidence(self, item: JudgeInput, tools: Any = None) -> FakeEvidence:
        trouble = self.trouble.get(self.nth(item))
        if trouble == "evidence key refused":
            raise FakeJudgeNotConfigured("exa rejected the request (401): invalid API key")
        gathered = super().gather_evidence(item, tools)
        if trouble == "web check has no price":
            return gathered.model_copy(update={"usage": [UNPRICED_WEB]})
        if trouble == "scoring raises after a failed web check":
            return gathered.model_copy(update={"report": None, "error": "exa search failed: HTTP 503"})
        return gathered

    def score(self, item: JudgeInput, evidence: EvidenceLike) -> Judgement:
        trouble = self.trouble.get(self.nth(item))
        judgement = super().score(item, evidence)
        if trouble in ("scoring raises", "scoring raises after a failed web check"):
            raise FakeJudgeNotConfigured("Valar HTTP 400: prompt is too long: 6191596 tokens > 200000 maximum")
        if trouble == "out of credit":
            raise FakeJudgeNotConfigured("Valar HTTP 402: billing_error: out of credits")
        if trouble == "scoring times out" and self.hang is not None:
            self.hang()
        if trouble == "judge has no price":
            return replace(judgement, usage=[*evidence.usage, UNPRICED_JUDGE])
        if trouble == "a second judge model has no price":
            return replace(judgement, usage=[*judgement.usage, UNPRICED_JUDGE])
        return judgement


@pytest.fixture
def hang(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[], None]]:
    """Holds its caller until the test ends and puts the clock an hour ahead, past the judge's half-hour limit: the
    answer times out after its web check however slow the machine is."""
    real, ahead, over = time.monotonic, [0.0], threading.Event()
    monkeypatch.setattr(time, "monotonic", lambda: real() + sum(ahead))

    def hold() -> None:
        ahead.append(3600.0)
        over.wait()

    yield hold
    over.set()


def judging(judge: FakeJudge, prices: Mapping[str, float] = PRICES) -> api.Runtime:
    return api.Runtime(
        scorer=lambda env, policy: scorer(judge, policy=policy, price=lambda model, *tokens: prices.get(model)),
        clock=FakeClock(),
    )


def answered_run(root: Path, answers: int) -> RunFolder:
    """A run folder with ``answers`` ok answers, none judged."""
    ids = [f"p{n}" for n in range(1, answers + 1)]
    folder = write_run(root, [prompt(pid) for pid in ids], [response(pid, CONFIG, response_id=pid) for pid in ids])
    folder.manifest.write_text(manifest(CONFIG).model_dump_json())
    return folder


def judge_run(
    root: Path,
    judge: FakeJudge,
    which: PassName,
    *,
    max_usd: float | None = None,
    workers: int = 1,
    prices: Mapping[str, float] = PRICES,
) -> api.JudgeOutcome:
    """Judge the run's answers in the pass ``which``: for the repeat pass, all of them again, after a first pass that
    met no trouble."""
    runtime = judging(judge, prices)
    if which == "first":
        return api.judge(root, {}, runtime=runtime, max_usd=max_usd, workers=workers)
    api.judge(root, {}, runtime=judging(TroubledJudge()), workers=1)
    return api.judge(root, {}, repeat=Repeat(size=100, seed=0), runtime=runtime, max_usd=max_usd, workers=workers)


def verdicts(folder: RunFolder) -> list[Verdict]:
    return read_jsonl(folder.verdicts(SCORER), Verdict)


@pytest.mark.parametrize("which", ["first", "repeat"])
@pytest.mark.parametrize(
    ("trouble", "known_usd"),
    [
        ("scoring raises", 1.75),
        ("scoring raises after a failed web check", 2.0),  # checked twice, and both checks were paid
        ("scoring times out", 1.75),
        ("judge has no price", 1.75),
        ("a second judge model has no price", 2.25),
        ("web check has no price", 2.0),
    ],
)
def test_the_known_spend_is_reported_when_one_answers_cost_is_not(
    tmp_path: Path, hang: Callable[[], None], which: PassName, trouble: Trouble, known_usd: float
) -> None:
    answered_run(tmp_path, 3)
    out = judge_run(tmp_path, TroubledJudge({2: trouble}, hang), which)
    assert (out.judge_pass, out.spent_usd) == (which, known_usd)


@pytest.mark.parametrize("which", ["first", "repeat"])
@pytest.mark.parametrize(("cap", "judged", "known_usd"), [(0.5, 2, 0.5), (0.51, 3, 0.75)])
def test_a_judging_stopped_at_its_cap_reports_its_known_spend(
    tmp_path: Path, which: PassName, cap: float, judged: int, known_usd: float
) -> None:
    answered_run(tmp_path, 5)
    judge = TroubledJudge({n: "judge has no price" for n in range(1, 6)})
    out = judge_run(tmp_path, judge, which, max_usd=cap)
    assert (len(judge.scored), out.spent_usd) == (judged, known_usd)


@pytest.mark.parametrize("which", ["first", "repeat"])
@pytest.mark.parametrize(("refusal", "known_usd"), [("out of credit", 1.75), ("evidence key refused", 1.5)])
def test_a_judging_the_account_stops_reports_its_known_spend(
    tmp_path: Path, which: PassName, refusal: Trouble, known_usd: float
) -> None:
    answered_run(tmp_path, 5)
    judge = TroubledJudge({3: refusal})
    out = judge_run(tmp_path, judge, which)
    assert len(judge.given) == 3
    assert out.spent_usd == known_usd


class OutOfCreditMidway(TroubledJudge):
    """Two answers judged at once: the second is refused for credit while the first is still being judged."""

    def __init__(self) -> None:
        super().__init__({2: "out of credit"})
        self.both = threading.Barrier(2, timeout=30)
        self.refused = threading.Event()

    def score(self, item: JudgeInput, evidence: EvidenceLike) -> Judgement:
        self.both.wait()
        if self.nth(item) == 2:
            self.refused.set()
        else:
            self.refused.wait(timeout=30)
            # Nothing tells when the refusal was read. The spend is the same without this; it only makes a figure
            # taken at the stop miss this answer.
            time.sleep(0.2)
        return super().score(item, evidence)


def test_the_known_spend_holds_the_answer_still_being_judged_when_the_account_ran_out(tmp_path: Path) -> None:
    answered_run(tmp_path, 2)
    out = judge_run(tmp_path, OutOfCreditMidway(), "first", workers=2)
    assert (out.scored, out.spent_usd) == (1, 1.0)


def test_an_earlier_judgings_spend_is_not_in_the_known_spend(tmp_path: Path) -> None:
    """The second call judges the one answer the first left, on the web check the first paid for."""
    answered_run(tmp_path, 3)
    judge_run(tmp_path, TroubledJudge({2: "scoring raises"}), "first")
    again = TroubledJudge({1: "a second judge model has no price"})
    out = judge_run(tmp_path, again, "first")
    assert (again.given, again.gathered) == (["prompt p2"], [])
    assert out.spent_usd == 0.5


@pytest.mark.parametrize("which", ["first", "repeat"])
def test_a_judging_with_no_known_cost_reports_zero(tmp_path: Path, which: PassName) -> None:
    answered_run(tmp_path, 3)
    judge = TroubledJudge()
    out = judge_run(tmp_path, judge, which, prices={})
    assert (len(judge.scored), out.spent_usd) == (3, 0)


def test_a_judging_with_nothing_left_to_judge_reports_zero(tmp_path: Path) -> None:
    answered_run(tmp_path, 3)
    assert judge_run(tmp_path, TroubledJudge(), "first").spent_usd == 2.25
    judge = TroubledJudge()
    out = judge_run(tmp_path, judge, "first")
    assert (judge.scored, out.scored, out.spent_usd) == ([], 3, 0)


@pytest.mark.parametrize("which", ["first", "repeat"])
def test_a_judging_whose_costs_are_all_known_reports_their_sum(tmp_path: Path, which: PassName) -> None:
    answered_run(tmp_path, 3)
    assert judge_run(tmp_path, TroubledJudge(), which).spent_usd == 2.25


@pytest.mark.parametrize(
    ("trouble", "known_usd"),
    [
        ("scoring raises", 1.75),
        ("scoring times out", 1.75),
        ("judge has no price", 1.75),
        ("a second judge model has no price", 2.25),
        ("web check has no price", 2.0),
    ],
)
def test_an_unknown_cost_stays_unknown_in_the_summary_and_in_its_verdict(
    tmp_path: Path, hang: Callable[[], None], trouble: Trouble, known_usd: float
) -> None:
    folder = answered_run(tmp_path, 3)
    priced = scorer(TroubledJudge({2: trouble}, hang), price=lambda model, *tokens: PRICES.get(model))
    summary = score_run(folder, priced, vendor_of=vendor_of, workers=1)
    assert summary.cost_usd is None
    assert summary.known_usd == known_usd
    assert [verdict.cost_usd for verdict in verdicts(folder)] == [0.75, None, 0.75]


def test_known_costs_stay_in_the_summary_and_in_their_verdicts(tmp_path: Path) -> None:
    folder = answered_run(tmp_path, 3)
    priced = scorer(TroubledJudge(), price=lambda model, *tokens: PRICES.get(model))
    summary = score_run(folder, priced, vendor_of=vendor_of, workers=1)
    assert (summary.cost_usd, summary.known_usd) == (2.25, 2.25)
    assert [verdict.cost_usd for verdict in verdicts(folder)] == [0.75, 0.75, 0.75]


ENV = {
    name: f"{name.lower()}-made-up-value"
    for name in ("EXA_API_KEY", "ANTHROPIC_API_KEY", "VALAR_API_KEY", "NIMBLE_API_KEY", "PARALLEL_API_KEY")
}


@pytest.fixture
def two_tools(tmp_path: Path) -> Path:
    """A repo root whose benchmark asks 6 search questions of one vendor config, then 6 research questions of one."""
    install_v2(tmp_path / "data_sets", rows=3)
    head, *blocks = (REPO / "vendor_configs.toml").read_text().split("[[vendor_config]]")
    wanted = [('vendor = "exa"', 'tool = "search"'), ('vendor = "parallel"', 'tool = "research"')]
    kept = [b for b in blocks for vendor, tool in wanted if vendor in b and tool in b and 'tier = "low"' in b]
    assert len(kept) == 2
    (tmp_path / "vendor_configs.toml").write_text("[[vendor_config]]".join([head, *kept]))
    (tmp_path / "release.toml").write_text(
        '[benchmark]\nsuites = { search = "v2-search", research = "v2-research" }\njudge_estimate_usd = 0.01\n'
    )
    return tmp_path


def run_benchmark(root: Path, judge: FakeJudge, max_usd: float) -> BenchmarkOutcome:
    """The benchmark with 1 judge worker. Its 12 answers cost $1.50 to ask: $0.125 each, the search ones half for the
    vendor and half for the answer writer."""
    searched, researched = search_response(), research_response()
    searched.cost_usd, researched.cost_usd = 0.0625, 0.125
    router = FakeRouter(search_returns=searched, research_returns=researched)

    @asynccontextmanager
    async def tools(env: Mapping[str, str], configs: VendorConfigs) -> AsyncIterator[Mapping[Vertical, ToolAdapter]]:
        writer = AnswerWriter(configs.answer_writer, completion=FakeCompletion(), cost=lambda _: 0.0625)
        http = FakeHttp(FakeHttpResponse(200, JINA_BODY))
        yield build_tools(CallContext(router=router, http=http, answer_writer=writer, price_for=lambda _: None))

    runtime = replace(judging(judge), tools=tools, sleeper=FakeSleeper(), versions=lambda: {"webench": "test"})
    request = api.BenchmarkRequest(out=Path("bench"), max_usd=max_usd, release=Path("release.toml"), workers=1)
    return api.benchmark(root, request, ENV, runtime)


def judged_per_tool(out: BenchmarkOutcome) -> tuple[int, int]:
    """How many search and how many research answers have a verdict in the benchmark's folder."""
    search, research = (out.out / out.cost.tools[tool].run for tool in ("search", "research"))
    return len(verdicts(RunFolder(search))), len(verdicts(RunFolder(research)))


@pytest.mark.parametrize(
    ("cap", "research_judged", "spent_usd"), [(5.5, 0, 5.5), (5.75, 1, 6.25), (7.0, 2, 7.0), (7.25, 3, 7.75)]
)
def test_the_second_tools_judging_gets_only_what_the_firsts_known_spend_leaves(
    two_tools: Path, cap: float, research_judged: int, spent_usd: float
) -> None:
    """$1.50 of answers and $4.00 known of the first judging: past the cap by at most the one answer in flight."""
    out = run_benchmark(two_tools, TroubledJudge({1: "scoring raises"}), max_usd=cap)
    assert judged_per_tool(out) == (6, research_judged)
    assert out.spent_usd == spent_usd


@pytest.mark.parametrize("trouble", ["scoring times out", "judge has no price"])
def test_the_shared_cap_holds_whatever_hid_a_cost_of_the_first_judging(
    two_tools: Path, hang: Callable[[], None], trouble: Trouble
) -> None:
    out = run_benchmark(two_tools, TroubledJudge({1: trouble}, hang), max_usd=7.0)
    assert judged_per_tool(out) == (6, 2)
    assert out.spent_usd == 7.0


def test_a_cap_the_first_judging_used_up_leaves_the_second_none(two_tools: Path) -> None:
    out = run_benchmark(two_tools, TroubledJudge({1: "scoring raises"}), max_usd=4.0)
    assert judged_per_tool(out) == (4, 0)
    assert out.spent_usd == 4.0


def test_the_benchmarks_spend_holds_every_judgings_known_spend(two_tools: Path) -> None:
    out = run_benchmark(two_tools, TroubledJudge({1: "scoring raises", 12: "scoring raises"}), max_usd=100)
    assert judged_per_tool(out) == (6, 6)
    assert out.spent_usd == 9.5


def test_a_benchmark_whose_costs_are_all_known_keeps_to_its_cap_as_before(two_tools: Path) -> None:
    out = run_benchmark(two_tools, TroubledJudge(), max_usd=7.5)
    assert judged_per_tool(out) == (6, 2)
    assert out.spent_usd == 7.5
