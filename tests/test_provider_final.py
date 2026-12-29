"""`webench router compare-providers --final`: two judges read one rival against today's choice, on questions from the
sources the rule named before the run. Every question, source, judge, score, price and time here is made up."""

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import T0, FakeClock, prompt, response, verdict
from tests.test_compare_providers import BETWEEN, HIGH, LOW, RULE, SERVER_WRITER, _candidate, _config, _row, _table
from webench import api
from webench.cli import __main__ as cli
from webench.errors import InvalidProviderRule, NoProviderVerdict, ProvidersAlreadyRead
from webench.hashing import vendor_config_hash
from webench.models import Prompt, ResponseStatus, RunManifest
from webench.router.provider_rule import load_provider_rule
from webench.store import RunFolder, append_jsonl
from webench.store.folder import manifest_entries, write_prompts

FIRST, SECOND = "made-up-first-judge@1.0.0", "made-up-second-judge@1.0.0"
TODAYS_POINTS = {FIRST: 60.0, SECOND: 50.0}
TODAYS_USD, TODAYS_SECONDS = 0.01, 2.0
BARS = RULE.replace("lead = 0.95", "lead = 0.6")  # neither bar of [final], so that using it for one of them shows
FINAL = {
    "deciding": '["alpha", "beta"]',
    "questions": "60",
    "second_judge": f'"{SECOND}"',
    "lead_average": "0.95",
    "lead_each": "0.8",
}
SOURCES: dict[
    str, dict[str, Any]
] = {  # what the data file says: a source_feed counts before a source, and that before the category
    "alpha": {"source_feed": "alpha", "source": "not this", "category": "nor this"},
    "beta": {"source": "beta", "category": "not this"},
    "gamma": {"category": "gamma"},
    "delta": {"source_feed": "delta", "category": "not this"},
    "stray": {"category": "stray"},
}


@dataclass(frozen=True)
class Group:
    """``n`` questions of one source, and the rival's answers to them. A pair of values goes to the questions by turns,
    so with an even ``n`` the means are as written."""

    source: str
    n: int
    first: float = 6.0  # the rival's points less those of today's choice, with the first judge
    second: float = 4.0
    wobble: tuple[float, float] = (3.0, 3.0)  # each judge's give or take; of opposite signs, they never agree on where
    listed: tuple[float, ...] = (0.0,)  # one for each time a question is listed: what the rival's points differ by
    usd: tuple[float, float] = (TODAYS_USD, TODAYS_USD)
    seconds: tuple[float, float] = (TODAYS_SECONDS, TODAYS_SECONDS)


@dataclass(frozen=True)
class Made:
    """A made-up judged run, and the ``[final]`` it is read by. Answers are numbered over all groups, from 0."""

    groups: tuple[Group, ...] = (Group("alpha", 40), Group("beta", 20))
    names: tuple[str, ...] = (LOW, HIGH)
    judges: tuple[str, ...] = (FIRST, SECOND)
    unscored: Mapping[tuple[str, str], Collection[int]] = field(default_factory=dict)  # by judge and vendor config
    unpriced: Mapping[str, Collection[int]] = field(default_factory=dict)
    ended: Mapping[str, tuple[ResponseStatus, ...]] = field(default_factory=dict)  # each call for an answer, in order
    ended_on: int = 6  # ... for this many answers, the first ones
    final: Mapping[str, str] | None = field(default_factory=dict)  # what differs from FINAL; None leaves [final] out


@dataclass(frozen=True)
class Listing:
    asked: Prompt
    group: Group
    turn: int  # 0 or 1
    differs: float


def _listings(groups: Sequence[Group]) -> list[Listing]:
    return [
        Listing(
            asked=prompt(f"{group.source}-{q}-{k}", "search", text=f"{group.source} {q}?", **SOURCES[group.source]),
            group=group,
            turn=q % 2,
            differs=differs,
        )
        for group in groups
        for q in range(group.n)
        for k, differs in enumerate(group.listed)
    ]


def _points(listing: Listing, name: str, judge: str) -> float:
    if name == LOW:
        return TODAYS_POINTS[judge]
    group, which = listing.group, 0 if judge == FIRST else 1
    wobble = group.wobble[which] * (1 if listing.turn else -1)
    return TODAYS_POINTS[judge] + (group.first, group.second)[which] + wobble + listing.differs


def _write_answers(run: RunFolder, made: Made, name: str) -> None:
    config_hash = vendor_config_hash(_config(name), SERVER_WRITER)
    for number, listing in enumerate(_listings(made.groups)):
        usd = TODAYS_USD if name == LOW else listing.group.usd[listing.turn]
        seconds = TODAYS_SECONDS if name == LOW else listing.group.seconds[listing.turn]
        cost = None if number in made.unpriced.get(name, ()) else usd
        for status in made.ended.get(name, ("ok",)) if number < made.ended_on else ("ok",):
            answer = response(listing.asked.id, name, status=status, cost=cost, vendor_s=seconds, writer_s=5.0)
            answer = answer.model_copy(update={"vendor_config_hash": config_hash})
            append_jsonl(run.responses, answer)
            for judge in made.judges if status == "ok" else ():
                if number not in made.unscored.get((judge, name), ()):
                    scored = verdict(answer, version=judge, coverage=_points(listing, name, judge) / 10)
                    append_jsonl(run.verdicts(judge), scored)


def _judged_run(folder: Path, made: Made) -> Path:
    run = RunFolder(folder)
    run.verdicts(FIRST).parent.mkdir(parents=True)
    manifest = RunManifest(
        run_hash="0123456789abcdef",
        suite="s",
        files=[],
        answer_writer=SERVER_WRITER,
        vendor_configs=manifest_entries([_config(name) for name in made.names], SERVER_WRITER),
        versions={},
        created_at=T0,
    )
    run.manifest.write_text(manifest.model_dump_json())
    write_prompts(run, [listing.asked for listing in _listings(made.groups)], FakeClock())
    for name in made.names:
        _write_answers(run, made, name)
    return folder


def _rule(path: Path, final: Mapping[str, str] | None) -> Path:
    lines = [] if final is None else ["[final]", *(f"{key} = {value}" for key, value in {**FINAL, **final}.items())]
    path.write_text("\n".join([BARS, *lines, ""]))
    return path


def _request(folder: Path, made: Made) -> api.ProviderFinalRequest:
    folder.mkdir(exist_ok=True)
    return api.ProviderFinalRequest(
        tool="search",
        run=_judged_run(folder / "run", made),
        rule=_rule(folder / "rule.toml", made.final),
        previous=_table(folder / "previous.json", _row(LOW, 0.60, 0.005, 0.4), _row(HIGH, 0.63, 0.010, 0.9)),
        scorer_version=FIRST,
    )


def _read(folder: Path, made: Made) -> api.ProviderFinal:
    return api.read_provider_final(_request(folder, made))


def test_a_gain_both_judges_see_is_confirmed_and_kept_in_the_run_folder(tmp_path: Path) -> None:
    """The sources gain by different amounts and hold different numbers of questions: each question counts the same."""
    groups = (Group("alpha", 40, first=8, second=5), Group("beta", 20, first=2, second=2))
    request = _request(tmp_path, Made(groups=groups))
    final = api.read_provider_final(request)
    assert (final.result, final.today, final.rival, final.questions) == ("confirmed", LOW, HIGH, 60)
    assert (final.first_scorer_version, final.second_scorer_version) == (FIRST, SECOND)
    leads = (final.first_judge, final.second_judge, final.average)
    assert [lead.change.mean_diff for lead in leads] == pytest.approx([6.0, 4.0, 5.0])
    assert [lead.leads for lead in leads] == [1.0, 1.0, 1.0]
    apart = {group.name: group for group in final.groups}
    assert {name: group.questions for name, group in apart.items()} == {"alpha": 40, "beta": 20}
    assert [apart["alpha"].first_judge.mean_diff, apart["alpha"].second_judge.mean_diff] == pytest.approx([8.0, 5.0])
    assert [apart["beta"].first_judge.mean_diff, apart["beta"].second_judge.mean_diff] == pytest.approx([2.0, 2.0])
    assert apart["beta"].first_judge.ci95[0] < 1.5 and apart["beta"].first_judge.ci95[1] > 2.5
    assert api.ProviderFinal.model_validate_json((request.run / "provider_final.json").read_text()) == final


@pytest.mark.parametrize(
    ("first", "second", "wobble", "result", "leads", "said"),
    [
        (3, 3, (20, 20), "not shown", (0.88, 0.88, 0.88), ("average",)),
        (3, 3, (20, -20), "confirmed", (1.0, 0.88, 0.88), ()),
        (2, 20, (24, 0), "not shown", (1.0, 0.74, 1.0), ("only the second judge", "first")),
        (3, 20, (20, 0), "confirmed", (1.0, 0.88, 1.0), ()),
        (20, 2, (0, 24), "not shown", (1.0, 1.0, 0.74), ("only the first judge", "second")),
        (20, 3, (0, 20), "confirmed", (1.0, 1.0, 0.88), ()),
    ],
    ids=[
        "the average is short when both doubt the same questions",
        "the average passes when each doubts the questions the other is sure of",
        "the first judge is short",
        "the first judge passes its own bar and not that of the average",
        "the second judge is short",
        "the second judge passes its own bar and not that of the average",
    ],
)
def test_the_average_and_each_judge_have_a_bar_of_their_own(
    tmp_path: Path,
    first: float,
    second: float,
    wobble: tuple[float, float],
    result: str,
    leads: tuple[float, float, float],
    said: tuple[str, ...],
) -> None:
    """The bars are 0.95 for the average and 0.8 for each judge. Every share of redraws is far from its bar."""
    groups = tuple(Group(source, n, first, second, wobble) for source, n in (("alpha", 40), ("beta", 20)))
    final = _read(tmp_path, Made(groups=groups))
    read = (final.average.leads, final.first_judge.leads, final.second_judge.leads)
    assert read == pytest.approx(leads, abs=0.04)
    assert final.result == result
    assert [words for words in said if words not in final.why.lower()] == []


@pytest.mark.parametrize(
    ("gain", "beside", "result"),
    [
        (0, Group("gamma", 30, first=30, second=30), "not shown"),
        (6, Group("gamma", 30, first=-30, second=-30), "confirmed"),
        (6, Group("gamma", 30, first=-30, second=-30, usd=(0.09, 0.09), seconds=(40, 40)), "confirmed"),
    ],
    ids=["a gain beside", "a loss beside", "a loss beside, dearer and slower too"],
)
def test_the_questions_beside_are_shown_and_never_decide(
    tmp_path: Path, gain: float, beside: Group, result: str
) -> None:
    decide = (Group("alpha", 40, gain, gain), Group("beta", 20, gain, gain))
    groups = (*decide, beside, replace(beside, source="delta"))
    final = _read(tmp_path, Made(groups=groups, final={"beside": '["gamma", "delta"]'}))
    assert final.result == result
    assert not [who for who in ("first", "second") if f"only the {who} judge" in final.why.lower()]
    assert final.questions == 60
    leads = (final.first_judge, final.second_judge, final.average)
    assert [lead.change.mean_diff for lead in leads] == pytest.approx([gain, gain, gain])
    assert [final.answer_cost.mean_diff, final.answer_time.mean_diff] == pytest.approx([0, 0])
    apart = {group.name: (group.questions, group.first_judge.mean_diff) for group in final.groups}
    shown = {"alpha": (40, gain), "beta": (20, gain), "beside": (60, beside.first)}
    assert {name: pytest.approx(numbers) for name, numbers in shown.items()} == apart


@pytest.mark.parametrize(
    ("usd", "seconds", "added", "result", "said"),
    [
        ((0.0145, 0.0145), (2.0, 2.0), (9.0, 0.0), "confirmed", ""),
        ((0.0155, 0.0155), (2.0, 2.0), (11.0, 0.0), "not shown", "cost"),
        ((0.0065, 0.0185), (2.0, 2.0), (5.0, 0.0), "confirmed", ""),
        ((0.008, 0.020), (2.0, 2.0), (8.0, 0.0), "not shown", "cost"),
        ((0.01, 0.01), (3.9, 3.9), (0.0, 9.5), "confirmed", ""),
        ((0.01, 0.01), (4.1, 4.1), (0.0, 10.5), "not shown", "time"),
        ((0.01, 0.01), (0.4, 5.6), (0.0, 5.0), "confirmed", ""),
        ((0.01, 0.01), (1.0, 6.2), (0.0, 8.0), "not shown", "time"),
        ((0.002, 0.002), (0.5, 0.5), (-16.0, -7.5), "confirmed", ""),
    ],
    ids=[
        "cost inside",
        "cost over",
        "cost that varies, inside at its far end",
        "cost inside on average and over at its far end",
        "time inside",
        "time over",
        "time that varies, inside at its far end",
        "time inside on average and over at its far end",
        "much cheaper and faster",
    ],
)
def test_a_rival_that_could_add_more_than_the_rule_allows_is_not_shown(
    tmp_path: Path,
    usd: tuple[float, float],
    seconds: tuple[float, float],
    added: tuple[float, float],
    result: str,
    said: str,
) -> None:
    """The rule allows 10% of a whole answer that makes 2 calls, costs 0.10 and takes 40 seconds."""
    groups = tuple(Group(source, n, usd=usd, seconds=seconds) for source, n in (("alpha", 40), ("beta", 20)))
    final = _read(tmp_path, Made(groups=groups))
    assert (final.answer_cost.mean_diff, final.answer_time.mean_diff) == pytest.approx(added)
    assert final.result == result
    assert said in final.why.lower()


TWO_SOURCES = (Group("alpha", 40), Group("beta", 20))
AND_TEN_BESIDE = (*TWO_SOURCES, Group("gamma", 10))
AND_FORTY_BESIDE = (*TWO_SOURCES, Group("gamma", 40))
LISTED_TWICE = (Group("alpha", 20, listed=(0, 0)), Group("beta", 10, listed=(0, 0)))
GAMMA_BESIDE = {"beside": '["gamma"]'}


@pytest.mark.parametrize(
    ("missing", "enough", "said"),
    [
        (Made(names=(LOW,)), Made(), "rival|no other"),
        (Made(names=(LOW, HIGH, BETWEEN)), Made(), "rival"),
        (
            Made(groups=(Group("alpha", 40), Group("beta", 19), Group("gamma", 40)), final=GAMMA_BESIDE),
            Made(groups=AND_FORTY_BESIDE, final=GAMMA_BESIDE),
            "59",
        ),
        (
            Made(groups=LISTED_TWICE, final={"questions": "31"}),
            Made(groups=LISTED_TWICE, final={"questions": "30"}),
            "30",
        ),
        (Made(groups=(Group("alpha", 60),)), Made(groups=(Group("alpha", 59), Group("beta", 1))), "beta"),
        (
            Made(groups=(*TWO_SOURCES, Group("stray", 1))),
            Made(groups=(*TWO_SOURCES, Group("stray", 1)), final={"beside": '["stray"]'}),
            "stray",
        ),
        (Made(judges=(FIRST,)), Made(), "second"),
        (
            Made(groups=AND_FORTY_BESIDE, final=GAMMA_BESIDE, unscored={(FIRST, HIGH): range(7)}),
            Made(unscored={(FIRST, HIGH): range(6)}),
            r"\b(53|7)\b",
        ),
        (
            Made(groups=AND_FORTY_BESIDE, final=GAMMA_BESIDE, unscored={(SECOND, LOW): range(7)}),
            Made(groups=AND_TEN_BESIDE, final=GAMMA_BESIDE, unscored={(SECOND, LOW): {*range(6), *range(60, 65)}}),
            r"\b(53|7)\b",
        ),
        (
            Made(unscored={(FIRST, HIGH): range(4), (SECOND, LOW): range(4, 7)}),
            Made(unscored={(FIRST, HIGH): range(3), (SECOND, LOW): range(3, 6)}),
            r"\b(53|7)\b",
        ),
        (
            Made(ended={HIGH: ("vendor_error",)}, ended_on=7),
            Made(ended={HIGH: ("vendor_error",)}, ended_on=6),
            f"(?s){HIGH}.*fail|fail.*{HIGH}",
        ),
        (
            Made(ended={LOW: ("vendor_error",)}, ended_on=7),
            Made(ended={LOW: ("vendor_error",)}, ended_on=6),
            f"(?s){LOW}.*fail|fail.*{LOW}",
        ),
        (Made(unpriced={HIGH: (59,)}), Made(), "price"),
        (Made(unpriced={LOW: (0,)}), Made(), "price"),
        (Made(final=None), Made(), "final"),
        (Made(final={"second_judge": f'"{FIRST}"'}), Made(), "judge"),
    ],
    ids=[
        "no rival",
        "two rivals",
        "one deciding question short, with forty beside",
        "one question short, each listed twice",
        "a deciding source without a question",
        "a question of a source in neither list",
        "the second judge never read the run",
        "too many answers without the first judge's score",
        "too many answers without the second judge's score",
        "each judge misses other answers, together too many",
        "the rival failed too often",
        "today's choice failed too often",
        "an answer of the rival without a price",
        "an answer of today's choice without a price",
        "no [final]",
        "the first judge named as the second",
    ],
)
def test_a_run_that_cannot_carry_the_final_test_is_refused_and_leaves_no_result(
    tmp_path: Path, missing: Made, enough: Made, said: str
) -> None:
    """``enough`` is the same run with just what was missing, and has a result."""
    request = _request(tmp_path / "missing", missing)
    with pytest.raises(NoProviderVerdict, match=said):
        api.read_provider_final(request)
    assert [path.name for path in request.run.glob("*.json")] == ["run.json"]
    assert _read(tmp_path / "enough", enough).result in {"confirmed", "not shown"}


def test_a_question_listed_several_times_is_one_draw(tmp_path: Path) -> None:
    """32 questions in 64 listings: taken one by one, those would give a gain of 3.5 and an interval of 3 each way."""
    listed_three_times = Group("alpha", 16, first=2, second=2, wobble=(12, 12), listed=(6, 0, -6))
    groups = (listed_three_times, Group("beta", 16, first=8, second=8, wobble=(12, 12)))
    final = _read(tmp_path, Made(groups=groups, final={"questions": "32"}))
    assert final.questions == 32
    assert {group.name: group.questions for group in final.groups} == {"alpha": 16, "beta": 16}
    changes = [lead.change for lead in (final.first_judge, final.second_judge, final.average)]
    assert [change.n for change in changes] == [32, 32, 32]
    assert [change.mean_diff for change in changes] == pytest.approx([5.0, 5.0, 5.0])
    assert [change.ci95[0] for change in changes] == pytest.approx([0.7, 0.7, 0.7], abs=0.6)
    assert [change.ci95[1] for change in changes] == pytest.approx([9.3, 9.3, 9.3], abs=0.6)


@pytest.mark.parametrize(
    ("ended", "gains"),
    [
        ({HIGH: ("vendor_error",)}, [12.0, 13.0, 12.5]),
        ({LOW: ("vendor_error",)}, [26.0, 25.0, 25.5]),
        ({HIGH: ("vendor_error", "ok")}, [12.0, 13.0, 12.5]),
        ({HIGH: ("our_error", "ok")}, [20.0, 20.0, 20.0]),
    ],
    ids=["the rival", "today's choice", "the rival, then asked again", "our own error, then asked again"],
)
def test_a_providers_own_failure_counts_as_zero_with_both_judges(
    tmp_path: Path, ended: dict[str, tuple[ResponseStatus, ...]], gains: list[float]
) -> None:
    """6 of 60 calls. Today's choice has 60 points with the first judge and 50 with the second, the rival 20 more."""
    groups = (Group("alpha", 40, 20, 20, wobble=(0, 0)), Group("beta", 20, 20, 20, wobble=(0, 0)))
    final = _read(tmp_path, Made(groups=groups, ended=ended))
    assert final.questions == 60
    leads = (final.first_judge, final.second_judge, final.average)
    assert [lead.change.mean_diff for lead in leads] == pytest.approx(gains)


def _edit(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new, 1))


def _with_another_bar(request: api.ProviderFinalRequest) -> api.ProviderFinalRequest:
    _edit(request.rule, "lead_each = 0.8", "lead_each = 0.7")
    return request


def _with_another_score_of(judge: str) -> Callable[[api.ProviderFinalRequest], api.ProviderFinalRequest]:
    def change(request: api.ProviderFinalRequest) -> api.ProviderFinalRequest:
        points = TODAYS_POINTS[judge] / 10
        _edit(RunFolder(request.run).verdicts(judge), f'"coverage":{points}', f'"coverage":{points + 0.5}')
        return request

    return change


def _with_another_answer(request: api.ProviderFinalRequest) -> api.ProviderFinalRequest:
    _edit(RunFolder(request.run).responses, '"latency_s":2.0', '"latency_s":2.5')
    return request


def _with_another_choice_of_today(request: api.ProviderFinalRequest) -> api.ProviderFinalRequest:
    return request.model_copy(update={"today": HIGH})


@pytest.mark.parametrize(
    "change",
    [
        _with_another_bar,
        _with_another_score_of(FIRST),
        _with_another_score_of(SECOND),
        _with_another_answer,
        _with_another_choice_of_today,
    ],
    ids=["rule", "first judge's score", "second judge's score", "answer", "today's choice"],
)
def test_the_questions_are_read_once(
    tmp_path: Path, change: Callable[[api.ProviderFinalRequest], api.ProviderFinalRequest]
) -> None:
    request = _request(tmp_path, Made())
    first = api.read_provider_final(request)
    assert api.read_provider_final(request) == first
    folder = RunFolder(request.run)
    inputs = [request.rule, folder.responses, folder.verdicts(FIRST), folder.verdicts(SECOND)]
    before = {path: path.read_bytes() for path in inputs}
    with pytest.raises(ProvidersAlreadyRead):
        api.read_provider_final(change(request))
    for path, content in before.items():
        path.write_bytes(content)
    assert api.read_provider_final(request) == first


@pytest.mark.parametrize(
    ("allowed", "refused"),
    [
        ({"deciding": '["alpha", "beta"]'}, {"deciding": '["alpha"]'}),
        ({"deciding": '["alpha", "beta"]'}, {"deciding": '["alpha", "alpha"]'}),
        ({"beside": '["gamma"]'}, {"beside": '["gamma", "beta"]'}),
        ({"lead_average": "0.51"}, {"lead_average": "0.5"}),
        ({"lead_average": "0.98"}, {"lead_average": "1.0"}),
        ({"lead_each": "0.51"}, {"lead_each": "0.5"}),
        ({"lead_each": "0.98"}, {"lead_each": "1.0"}),
    ],
    ids=[
        "one deciding source",
        "one deciding source, named twice",
        "a source in both lists",
        "a bar for the average that chance alone would pass",
        "a bar for the average that asks for every redraw",
        "a bar for each judge that chance alone would pass",
        "a bar for each judge that asks for every redraw",
    ],
)
def test_a_final_table_that_cannot_be_followed_is_refused(
    tmp_path: Path, allowed: dict[str, str], refused: dict[str, str]
) -> None:
    assert load_provider_rule(_rule(tmp_path / "allowed.toml", allowed)).final is not None
    with pytest.raises(InvalidProviderRule):
        load_provider_rule(_rule(tmp_path / "refused.toml", refused))


# Every number of these two differs from the others, so that each one printed is found.
SEEN_BY_BOTH = (Group("alpha", 40, 8.2, 5.4), Group("beta", 20, 3.1, 2.7), Group("gamma", 10, -12.3, -9.6))
SEEN_BY_THE_FIRST = (Group("alpha", 40, 8.2, -5.4), Group("beta", 20, 3.1, -2.7), Group("gamma", 10, -12.3, -9.6))
NUMBERS_OF_BOTH = ("6.5", "4.5", "5.5", "8.2", "5.4", "3.1", "2.7", "12.3", "9.6")
NAMES = ("first judge", "second judge", "alpha", "beta", "beside", LOW, HIGH)


@pytest.mark.parametrize(
    ("groups", "with_candidate", "code", "out", "err"),
    [
        (SEEN_BY_BOTH, False, 0, ("confirmed", *NAMES, *NUMBERS_OF_BOTH), ()),
        (SEEN_BY_THE_FIRST, False, 1, ("not shown", "only the first judge", *NAMES, "6.5", "4.5", "8.2", "5.4"), ()),
        ((*SEEN_BY_BOTH, Group("stray", 1)), False, 2, (), ("stray",)),
        (SEEN_BY_BOTH, True, 2, (), ("--final", "--candidate")),
    ],
    ids=["confirmed", "not shown", "refused", "with --candidate"],
)
def test_the_command_prints_the_final_test_and_exits_by_its_result(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    groups: tuple[Group, ...],
    with_candidate: bool,
    code: int,
    out: tuple[str, ...],
    err: tuple[str, ...],
) -> None:
    request = _request(tmp_path, Made(groups=groups, final=GAMMA_BESIDE))
    flags = ["--run", str(request.run), "--rule", str(request.rule), "--previous", str(request.previous)]
    table = _candidate(tmp_path / "candidate", _row(LOW, 0.50, 0.005, 0.4), _row(HIGH, 0.63, 0.010, 0.9))
    more = ["--candidate", str(table)] if with_candidate else []
    ended = cli.run(["router", "compare-providers", "search", *flags, "--scorer-version", FIRST, "--final", *more])
    said = capsys.readouterr()
    assert ended == code
    printed = said.out.replace("-", " ")  # so that a judge can be named by its scorer version too
    assert [words for words in out if words not in printed] == []
    assert [words for words in err if words not in said.err] == []
    assert (request.run / "provider_final.json").exists() is (code != 2)
