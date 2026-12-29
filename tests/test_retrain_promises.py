"""Three promises of `webench router retrain providers` on a made-up repo: the judge keeps to the spend cap, a rival
whose first look can't be read stays in, and a run goes on when its rule and table have moved. Every question, score,
price, time and row here is invented."""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pytest
from web_router.types import SearchResponse

from tests.judge_fakes import dims, scorer
from tests.retrain_fakes import (
    CONFIG_OF,
    ENV,
    HIGH,
    LOW,
    TAVILY,
    FakeSent,
    Made,
    MadeOutside,
    MadeRouter,
    RetrainRepo,
    made_answer,
    make_repo,
    question,
    question_number,
    rows,
)
from tests.vendor_fakes import FakeProviderError
from webench import api
from webench.api.router_retrain import (
    RetrainOutcome,
    RetrainProvidersRequest,
    RetrainResult,
    exit_code_for_retrain,
    retrain_providers,
)
from webench.errors import RetrainNotReady

TODAYS = Made(points=60)
FAR_ABOVE, FAR_BELOW = Made(points=80, luck=3), Made(points=40, luck=3)
FIRST_LOOK = [0, 2, 9, 11, 12, 14, 17, 19, 21, 24]  # the lowest ten of question(0) to question(39) by sha256
ALL = list(range(40))
OUR_FAILURE = FakeProviderError("too many calls", kind="rate_limit", status_code=429)
THEIR_FAILURE = FakeProviderError("the provider broke", kind="upstream", status_code=500)


@pytest.fixture
def repo(tmp_path: Path) -> RetrainRepo:
    """Its suite holds just the 40 planned questions."""
    made_up = make_repo(tmp_path)
    made_up.suite("forty", rows([question(n) for n in ALL], label="test"))
    return made_up


def _retrain(
    repo: RetrainRepo, settings: Path, outside: MadeOutside, *, max_usd: float = 100.0, workers: int = 16
) -> RetrainOutcome:
    request = RetrainProvidersRequest(settings=settings, out=repo.out, max_usd=max_usd, workers=workers)
    return retrain_providers(repo.root, request, ENV, outside.runtime(), sent=FakeSent())


def _result(outcome: RetrainOutcome) -> RetrainResult:
    assert outcome.result is not None, outcome.stopped
    return outcome.result


def _words(outcome: RetrainOutcome) -> dict[str, str]:
    return {verdict.rival: verdict.word for verdict in _result(outcome).rivals}


def _replace(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert text.count(old) == 1, (path, old)
    path.write_text(text.replace(old, new))


@dataclass
class DearJudge(MadeOutside):
    """Its judge really charges ``judge_usd`` for an answer, in two calls."""

    judge_usd: float = 0.30

    def runtime(self) -> api.Runtime:
        return replace(
            super().runtime(),
            scorer=lambda env, policy: scorer(self.judge, policy=policy, price=lambda *_: self.judge_usd / 2),
        )


@dataclass
class FailingRouter(MadeRouter):
    """Fails the calls in ``fails``, which go by config and question number."""

    fails: Mapping[tuple[str, int], Exception] = field(default_factory=dict)

    async def search(self, query: str, *, provider: str, **params: Any) -> SearchResponse:
        found = await super().search(query, provider=provider, **params)
        failure = self.fails.get((CONFIG_OF["search", provider, params.get("effort")], question_number(query)))
        if failure is not None:
            raise failure
        return found


def _failing(made: Mapping[str, Made], fails: Mapping[tuple[str, int], Exception]) -> MadeOutside:
    outside = MadeOutside(made=made)
    outside.router = FailingRouter(made=made, fails=fails)
    return outside


def test_the_judge_keeps_to_the_cap_over_every_attempt_and_scores_no_answer_twice(repo: RetrainRepo) -> None:
    """An answer really costs $0.151 to ask and write and $0.30 to judge, six times what the settings expect. So $7
    end in the first look, with 13 or 14 of its 20 answers scored, and $24 among the 60 answers after it. The answers
    alone never reach a cap."""
    repo.vendor_configs({LOW: 0.001, HIGH: 0.001})
    settings = repo.settings(suite="forty", rivals=[HIGH], judge_usd_per_answer=0.05)
    attempts: list[MadeOutside] = []

    def attempt(max_usd: float) -> RetrainOutcome:
        attempts.append(DearJudge(made={LOW: Made(points=60, usd=0.15), HIGH: Made(points=80, luck=3, usd=0.15)}))
        return _retrain(repo, settings, attempts[-1], max_usd=max_usd, workers=1)

    def asked(name: str) -> list[int]:
        return sorted(number for outside in attempts for number in outside.asked(name))

    def judged(name: str) -> list[int]:
        return sorted(number for outside in attempts for number in outside.judged(name))

    for max_usd, answers, answers_usd in ((7.0, 20, 3.02), (24.0, 80, 12.08)):
        stopped = attempt(max_usd)

        scored = len(judged(LOW)) + len(judged(HIGH))
        assert len(asked(LOW)) + len(asked(HIGH)) == answers
        assert (stopped.result, exit_code_for_retrain(stopped)) == (None, 1)
        assert stopped.stopped is not None and re.search(rf"max-usd|\${max_usd:.2f}", stopped.stopped)
        assert (stopped.missing_answers, stopped.missing_scores) == (0, answers - scored)
        assert stopped.missing_scores > 0
        assert stopped.spent_usd == pytest.approx(answers_usd + scored * 0.30)
        assert max_usd - 0.30 < stopped.spent_usd < max_usd + 0.30

        with pytest.raises(RetrainNotReady, match="max-usd"):
            attempt(max_usd)
        assert attempts[-1].calls() == 0

    finished = attempt(100.0)

    assert (finished.stopped, finished.missing_scores, exit_code_for_retrain(finished)) == (None, 0, 0)
    assert (_result(finished).result, _words(finished)) == ("candidate", {HIGH: "TEST"})
    assert [asked(LOW), asked(HIGH)] == [ALL, ALL]
    assert [judged(LOW), judged(HIGH)] == [ALL, ALL]
    assert finished.spent_usd == pytest.approx(36.08)


@pytest.mark.parametrize(
    ("max_failed_share", "failed", "asked", "word", "ends"),
    [
        (0.1, FIRST_LOOK[:1], FIRST_LOOK, "OUT", "keep today's"),
        (0.1, FIRST_LOOK[:2], ALL, "TEST", "candidate"),
        (0.2, FIRST_LOOK[:2], FIRST_LOOK, "OUT", "keep today's"),
    ],
    ids=["as many failed as the rule allows", "one more failed", "a rule that allows one more"],
)
def test_a_rival_whose_first_look_cannot_be_read_is_asked_the_rest_and_a_clear_loser_is_not(
    repo: RetrainRepo, max_failed_share: float, failed: list[int], asked: list[int], word: str, ends: str
) -> None:
    """HIGH is as far behind as TAVILY where its first look was answered, and far ahead on every later question."""
    settings = repo.settings(suite="forty", rivals=[TAVILY, HIGH])
    _replace(repo.table.with_name("rule.toml"), "max_failed_share = 0.1", f"max_failed_share = {max_failed_share}")
    made = {LOW: TODAYS, TAVILY: FAR_BELOW, HIGH: FAR_BELOW}
    outside = _failing(made, {(HIGH, number): THEIR_FAILURE for number in failed})
    for number in set(ALL) - set(FIRST_LOOK):
        outside.judge.judgements[made_answer(HIGH, number)] = dims(*[9.5] * 5)

    outcome = _retrain(repo, settings, outside)

    assert sorted(set(outside.asked(HIGH))) == asked
    assert outside.asked(LOW) == asked
    assert outside.asked(TAVILY) == FIRST_LOOK
    assert _words(outcome) == {TAVILY: "OUT", HIGH: word}
    assert _result(outcome).result == ends


def test_a_run_goes_on_when_its_rule_and_its_table_have_moved(repo: RetrainRepo) -> None:
    settings = repo.settings(suite="forty", rivals=[TAVILY, HIGH])
    made = {LOW: TODAYS, TAVILY: FAR_BELOW, HIGH: FAR_ABOVE}
    first = _failing(made, {(LOW, 20): OUR_FAILURE, (HIGH, 29): OUR_FAILURE, (HIGH, 33): OUR_FAILURE})
    second = MadeOutside(made=made)
    stopped = _retrain(repo, settings, first)
    assert (stopped.result, stopped.missing_answers) == (None, 3)

    elsewhere = repo.root / "elsewhere"
    elsewhere.mkdir()
    repo.table.with_name("rule.toml").rename(elsewhere / "bars.toml")
    repo.table.rename(elsewhere / "todays.json")
    _replace(settings, '"rule.toml"', '"../elsewhere/bars.toml"')
    _replace(settings, '"method_table.json"', '"../elsewhere/todays.json"')

    finished = _retrain(repo, settings, second)

    assert {name: second.asked(name) for name in made} == {LOW: [20], TAVILY: [], HIGH: [29, 33]}
    assert {name: second.judged(name) for name in made} == {LOW: [20], TAVILY: [], HIGH: [29, 33]}
    assert (_result(finished).result, _words(finished)) == ("candidate", {HIGH: "TEST", TAVILY: "OUT"})
    assert len(list(repo.out.glob("*/run.json"))) == 1
