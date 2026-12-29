"""``webench try <experiment.toml>`` with a ``[stop]``, once it is paid for: whether it ends after its first questions,
what it says then, and that a trial which was broken off comes to the same end."""

import re
from collections import Counter
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from tests.harness_fakes import fake_version
from tests.trial_asking_fakes import Asker, Asking, change, numbered, project
from tests.trial_command_fakes import ALL_KEYS, amounts, everything_in, trial_project
from tests.trial_fakes import TODAY, Effect, rule
from tests.trial_run_fakes import (
    AGAIN,
    Made,
    Paid,
    folder_of,
    headings,
    named_after,
    named_before,
    numbers,
    parts,
    run_paid,
    said,
    where,
    words_in,
)
from tests.trial_stop_fakes import ASH, write_trial
from webench.change.verdict import Word
from webench.errors import TrialChanged
from webench.trial.plan import plan_trial
from webench.trial.reading import TrialReport

SAME = Effect()
BIRCH = change("birch", 22, best_gain={"latency_s": -0.5})
QUICK = rule(alpha=0.1, swaps=6_000, floor_chance=0.1, resamples=1_000)
WHAT_IT_SAYS = {"report.json", "change.json", "explain.md"}


def answers(changes: Mapping[str, Effect]) -> Callable[[Asking], Made]:
    """Today's version takes 40 s and $0.10 for an answer of quality 0.5, and each change does the same to all of
    them."""

    def made(asking: Asking) -> Made:
        effect = changes.get(asking.side, SAME)
        return Made(0.5 + effect.quality, 40 * effect.time, 0.08 * effect.cost, 0.02 * effect.cost)

    return made


def read_report(folder: Path) -> TrialReport:
    return TrialReport.model_validate_json((folder / "report.json").read_text())


def verdict_words(report: TrialReport) -> dict[str, Word]:
    return {one.contrast.removesuffix(f" vs {TODAY}"): one.word for one in report.verdicts}


def without_figures(text: str) -> str:
    """The lines that don't give a change with its range. Every question gained the same here, so that is one number
    three times over."""
    figure = r"([-+\N{MINUS SIGN}]?\d+(?:\.\d+)?)%?\W+\1%?\W+(?:to\W+)?\1"
    return "\n".join(line for line in text.splitlines() if not re.search(figure, line))


def places_of(text: str, percent: int) -> list[int]:
    """Where ``text`` says ``3%`` or ``0.03``."""
    share = rf"(?<![\d.$]){percent}(?:\.0+)?\s?%|(?<![\d.$])0\.{percent:02d}0*(?!\d)"
    return [match.start() for match in re.finditer(share, text)]


def assert_printed_again(first: str, again: str) -> None:
    """Only what isn't of the reading may differ: how far the run got, what it spent, and where its files are."""
    printed, reprinted = said(first), said(again)
    assert [line for line in reprinted if line in printed] == [line for line in printed if line in reprinted]
    for line in {*printed} ^ {*reprinted}:
        assert not words_in(line), line
        assert "%" not in line
        assert "$" in line or ".json" in line or ".md" in line or not numbers(line), line


def test_a_trial_without_hope_asks_only_the_first_questions_and_says_why_it_stopped(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = trial_project(tmp_path, numbered(12), bars=QUICK)
    stop = "after = 7\nunless = { total_cost_usd = -0.07, latency_s = -0.13 }"
    path = write_trial(root, stop=stop, changes=[ASH, BIRCH], at_once=4, repeats=2)
    made = answers({"ash": Effect(0.04, time=0.92, cost=0.97), "birch": Effect(0.05, time=0.89, cost=0.98)})
    paid = Paid(made)

    ran = run_paid(paid, root, ALL_KEYS, capsys, str(path))

    first = {f"q{n}" for n in range(1, 8)}
    assert Counter((one.side, one.question) for one in paid.asked) == {
        (side, question): 2 for side in (TODAY, "ash", "birch") for question in first
    }
    text = ran.after
    assert ran.code == 1, text
    assert AGAIN not in text.lower()
    names = ["ash", "birch"]
    assert {name: word for name, (word, _) in headings(text, names).items()} == dict.fromkeys(names, "NOT SHOWN")
    by_name = parts(text, names)
    for name, figures in (("ash", (0.04, -0.03, -0.08)), ("birch", (0.05, -0.02, -0.11))):
        for figure in figures:
            assert where(by_name[name], (figure,) * 3) >= 0

    reason = without_figures(text)
    stopped, seven = r"\b(?:stop(?:s|ped)|end(?:s|ed))\b", r"\b7\b[^\n.]{0,30}\bquestions\b"
    assert re.search(rf"(?is){stopped}.{{0,80}}?{seven}|{seven}.{{0,80}}?{stopped}", reason), text
    assert places_of(reason, 7) and places_of(reason, 13), text
    for name, gained in (("ash", (3, 8)), ("birch", (2, 11))):
        for percent in gained:
            said_of = [
                {named_before(reason, at, *names), named_after(reason[at:].partition("\n")[0], 0, *names)}
                for at in places_of(reason, percent)
            ]
            assert any(name in both for both in said_of), text

    folder = folder_of(root, path)
    report = read_report(folder)
    assert verdict_words(report) == dict.fromkeys(names, "NOT SHOWN")
    assert report.look is not None
    assert (report.look.questions, report.look.goes_on) == (7, False)
    assert report.look.gained["ash"] == pytest.approx({"total_cost_usd": -0.03, "latency_s": -0.08})
    assert report.look.gained["birch"] == pytest.approx({"total_cost_usd": -0.02, "latency_s": -0.11})
    held = everything_in(folder)
    assert {folder / "explain.md", folder / "pass-1" / "change.json", folder / "pass-2" / "change.json"} <= {*held}

    second = Paid(made)
    again = run_paid(second, root, {}, capsys, str(path))
    assert again.code == 1, again.after
    assert_printed_again(text, again.after)
    assert (second.starts, second.builds.installed, second.judge.scored) == ([], [], [])
    assert everything_in(folder) == held


def test_a_trial_that_was_stopped_keeps_and_drops_nothing_whatever_its_answers_say(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``ash`` is worse in everything, and ``birch`` better in what ``unless`` doesn't ask for: a trial of only these
    twelve questions drops the one and keeps the other."""
    made = answers({"ash": Effect(-0.1, time=1.5, cost=1.3), "birch": Effect(0.2)})

    def tried(name: str, **fields: Any) -> tuple[int, str, Path, int]:
        """The exit code, what was printed once it asked, the trial's folder, and how many questions were asked."""
        (tmp_path / name).mkdir()
        root = trial_project(tmp_path / name, numbered(14), bars=QUICK)
        path = write_trial(root, changes=[ASH, BIRCH], at_once=12, **fields)
        paid = Paid(made)
        ran = run_paid(paid, root, ALL_KEYS, capsys, str(path))
        again = run_paid(Paid(made), root, {}, capsys, str(path))
        assert again.code == ran.code
        return ran.code, ran.during + ran.after + again.after, folder_of(root, path), len(paid.asked)

    _, _, folder, asked = tried("only-the-first", limit=12)
    assert (verdict_words(read_report(folder)), asked) == ({"ash": "DROP", "birch": "KEEP"}, 36)

    stop = "after = 12\nunless = { total_cost_usd = -0.05, latency_s = -0.05 }"
    code, text, folder, asked = tried("stopped", stop=stop)

    assert (code, asked) == (1, 36)
    assert {*words_in(text)} == {"NOT SHOWN"}, text
    assert verdict_words(read_report(folder)) == {"ash": "NOT SHOWN", "birch": "NOT SHOWN"}
    assert {*words_in((folder / "pass-1" / "change.json").read_text())} == {"NOT SHOWN"}


TELLTALE = ("better", "worse", "faster", "slower", "cheaper", "dearer", "quality", "score", "%")


def test_a_trial_that_goes_on_says_so_and_nothing_of_its_answers_until_all_of_them_are_in(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Six blocks of two questions on three sides, three of them in the first set. A block costs $0.84 with judging.
    ``birch`` gains nothing and is asked to the end all the same. Six questions are too few for a KEEP."""
    root = trial_project(tmp_path, numbered(12), bars=QUICK)
    path = write_trial(root, stop="after = 6\nunless = { latency_s = -0.05 }", changes=[ASH, BIRCH], at_once=2)
    paid = Paid(answers({"ash": Effect(0.1, time=0.6)}))

    ran = run_paid(paid, root, ALL_KEYS, capsys, str(path))

    assert Counter((one.side, one.question) for one in paid.asked) == {
        (side, f"q{n}"): 1 for side in (TODAY, "ash", "birch") for n in range(1, 13)
    }
    report_begins = min(at for _, at in headings(ran.after, ["ash", "birch"]).values())
    until_then = [*said(ran.during), *said(ran.after[:report_begins])]
    blocks = [line for line in until_then if amounts(line)]
    says_so = [line for line in until_then if re.search(r"(?i)\bfirst\b.*\bstops?\b|\bstops?\b.*\bfirst\b", line)]
    assert (len(blocks), len(says_so)) == (6, 1), until_then
    third, goes_on, fourth = (until_then.index(line) for line in (blocks[2], says_so[0], blocks[3]))
    assert third <= goes_on < fourth, until_then
    for done, line in enumerate(blocks, start=1):
        # Beside the blocks and the money, only the stop price and numbers of questions and answers may stand there.
        assert numbers(line) >= {done, 6}, line
        assert numbers(line) <= {done, 6, round(0.84 * done, 2), 50, 6 * done, 36, 12}, line
    assert numbers(says_so[0]) <= numbers(blocks[2]) | {6, 12, 18, 36}, says_so
    for line in until_then:
        assert not words_in(line)
        assert not [word for word in TELLTALE if word in line.lower()], line

    assert ran.code == 1, ran.after
    kept: dict[str, Word] = {"ash": "KEEP", "birch": "NOT SHOWN"}
    assert {name: word for name, (word, _) in headings(ran.after, [*kept]).items()} == kept
    report = read_report(folder_of(root, path))
    assert verdict_words(report) == kept
    assert [one.questions for one in report.verdicts] == [12, 12]
    assert [one.questions for one in report.sets] == [6, 6]


def unpriced(changes: Mapping[str, Effect], questions: Mapping[str, Collection[int]]) -> Callable[[Asking], Made]:
    """As :func:`answers`, and by side the questions with a web call whose price nobody knows."""
    known = answers(changes)

    def made(asking: Asking) -> Made:
        is_known = int(asking.question.removeprefix("q")) not in questions.get(asking.side, ())
        return known(asking) if is_known else replace(known(asking), web_usd=None)

    return made


@pytest.mark.parametrize(
    ("made", "why", "not_why"),
    [
        pytest.param(answers({"ash": Effect(time=0.6)}), [r"\bash\b.*\blatency_s\b"], r"cost|birch|known", id="a gain"),
        pytest.param(
            unpriced({"birch": Effect(time=0.6)}, {"ash": {2}}),
            [r"\bbirch\b.*\blatency_s\b", r"\bash\b.*\btotal_cost_usd\b.*\bwithout 1 question\b"],
            r"can't be told",
            id="a gain, and one question's price isn't known",
        ),
        pytest.param(
            unpriced({}, {"ash": {1, 2, 3, 4}}),
            [r"\bash\b.*\btotal_cost_usd\b.*can't be told.*\b4 of 6 questions\b"],
            r"latency_s|birch",
            id="no gain, and a cost that can't be told",
        ),
    ],
)
def test_a_trial_that_goes_on_says_which_measure_keeps_it_going_and_no_figure_of_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], made: Callable[[Asking], Made], why: list[str], not_why: str
) -> None:
    root = trial_project(tmp_path, numbered(12), bars=QUICK)
    stop = "after = 6\nunless = { total_cost_usd = -0.05, latency_s = -0.05 }"
    path = write_trial(root, stop=stop, changes=[ASH, BIRCH], at_once=6)
    paid = Paid(made)

    ran = run_paid(paid, root, ALL_KEYS, capsys, str(path))

    assert len(paid.asked) == 36
    lines = said(ran.during + ran.after)
    at = next(n for n, line in enumerate(lines) if "don't stop it" in line)
    until = next(n for n, line in enumerate(lines) if n > at and "blocks are done" in line)
    reasons = lines[at + 1 : until]
    for one in why:
        assert any(re.search(one, line) for line in reasons), reasons
    for line in reasons:
        assert not re.search(not_why, line), reasons
        assert not [word for word in TELLTALE if word in line.lower()], line


def test_a_trial_without_hope_ends_after_its_first_questions_though_one_price_isnt_known(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = trial_project(tmp_path, numbered(12), bars=QUICK)
    path = write_trial(root, stop="after = 6\nunless = { total_cost_usd = -0.05 }", at_once=6)
    paid = Paid(unpriced({"ash": Effect(cost=0.97)}, {"ash": {2}}))

    ran = run_paid(paid, root, ALL_KEYS, capsys, str(path))

    assert (ran.code, len(paid.asked)) == (1, 12), ran.after
    assert re.search(r"ash: .*-3\.00%.*\bwithout 1 question\b", ran.after), ran.after


@dataclass(frozen=True)
class BrokenOff:
    """A trial of four blocks of three questions, the first two of them its first set, and what broke it off. Blocks
    count from 1."""

    hope: bool
    asked: tuple[int, ...]  # the blocks that were asked before it broke off
    then: tuple[int, ...] | None  # and those of the next call; None: it came to its end at once
    lost: int | None = None  # the block in which an answer is lost
    no_credit: int | None = None  # the block that the judge has no credit for
    answer_usd: float = 0.10  # the estimate; the stop price is $0.04 above that of the whole trial, $3.36

    def made(self, side: str, block: int) -> Made:
        """Without hope the change takes 4% less time than today's 40 s. With it, it takes 10% less on the first set,
        75% more in the third block, which leaves no hope for all three together, and 7.5% less on the second set. It
        is also better then, and kept for that."""
        plain = Made(quality=0.5, seconds=40.0, model_usd=self.answer_usd - 0.02, web_usd=0.02)
        if side == TODAY:
            return plain
        if not self.hope:
            return replace(plain, seconds=38.4)
        return replace(plain, quality=0.7, seconds={1: 36.0, 2: 36.0, 3: 70.0, 4: 4.0}[block])


@pytest.mark.parametrize(
    "trial",
    [
        pytest.param(BrokenOff(hope=False, asked=(1, 2), then=(2,), lost=2), id="before the look, by a lost answer"),
        # A block's six answers and their judging are $2.64, and the next one is expected to cost $0.84.
        pytest.param(BrokenOff(hope=False, asked=(1,), then=(2,), answer_usd=0.40), id="before the look, by its money"),
        pytest.param(BrokenOff(hope=False, asked=(1, 2), then=(), no_credit=2), id="at the look"),
        # Two blocks are $3.36, and there is no money for a third.
        pytest.param(BrokenOff(hope=False, asked=(1, 2), then=None, answer_usd=0.24), id="its money lasts to the look"),
        pytest.param(BrokenOff(hope=True, asked=(1, 2, 3), then=(3, 4), lost=3), id="right after the look"),
        pytest.param(BrokenOff(hope=True, asked=(1, 2, 3, 4), then=(4,), lost=4), id="later, with no hope so far"),
    ],
)
def test_a_trial_that_was_broken_off_comes_to_the_same_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], trial: BrokenOff
) -> None:
    root = trial_project(tmp_path, numbered(12), bars=QUICK)

    def written(max_usd: float) -> Path:
        stop = "after = 6\nunless = { latency_s = -0.05 }"
        return write_trial(root, stop=stop, at_once=3, max_usd=max_usd)

    path = written(3.40)
    plan = plan_trial(root, path, version=fake_version)
    block_of = {prompt.id: n for n, block in enumerate(plan.blocks, start=1) for prompt in block}
    assert {question for question, block in block_of.items() if block <= 2} == {f"q{n}" for n in range(1, 7)}

    def made(asking: Asking) -> Made:
        return trial.made(asking.side, block_of[asking.question])

    def made_or_lost(asking: Asking) -> Made:
        lost = asking.side == "ash" and block_of[asking.question] == trial.lost
        return replace(made(asking), breaks=RuntimeError("can't start new thread") if lost else None)

    def asked(blocks: tuple[int, ...]) -> Counter[tuple[str, str]]:
        return Counter((side, q) for side in (TODAY, "ash") for q, block in block_of.items() if block in blocks)

    paid = Paid(made_or_lost)
    paid.judge.no_credit_for = {question for question, block in block_of.items() if block == trial.no_credit}
    ran = run_paid(paid, root, ALL_KEYS, capsys, str(path))
    assert Counter((one.side, one.question) for one in paid.asked) == asked(trial.asked)

    if trial.then is not None:
        assert ran.code == 2, ran.after
        assert AGAIN in ran.after.lower()
        assert not words_in(ran.during + ran.after)
        assert not WHAT_IT_SAYS & {one.name for one in everything_in(root / "runs" / "try")}
        paid = Paid(made)
        ran = run_paid(paid, root, ALL_KEYS, capsys, str(written(20.0)))
        assert Counter((one.side, one.question) for one in paid.asked) == asked(trial.then)

    assert AGAIN not in ran.after.lower()
    report = read_report(plan.folder)
    (verdict,), (lines,) = report.verdicts, report.lines
    assert lines.time is not None
    if trial.hope:
        assert (ran.code, verdict.word, verdict.questions) == (0, "KEEP", 12), ran.after
        assert lines.time.total.change == pytest.approx(-0.0875)
        assert [one.questions for one in report.sets] == [6, 6]
    else:
        assert (ran.code, verdict.word, verdict.questions) == (1, "NOT SHOWN", 6), ran.after
        assert lines.time.total.change == pytest.approx(-0.04)
        assert report.look is not None
        assert (report.look.questions, report.look.goes_on) == (6, False)
        assert report.look.gained["ash"] == pytest.approx({"latency_s": -0.04})


TWO = "after = 2\nunless = { latency_s = -0.05 }"
ONE = "after = 1\nunless = { latency_s = -0.05 }"
MORE_TIME = "after = 2\nunless = { latency_s = -0.06 }"
OR_QUALITY = "after = 2\nunless = { latency_s = -0.05, quality = 0.02 }"
STOP, JUDGE_WEB = r"\bstop\b(?! price)", r"\bjudge_web_usd\b"


@pytest.mark.parametrize(
    ("begun", "now", "named", "unnamed"),
    [
        pytest.param({}, {"stop": TWO}, STOP, JUDGE_WEB, id="a stop added"),
        pytest.param({"stop": TWO}, {}, STOP, JUDGE_WEB, id="the stop removed"),
        pytest.param({"stop": TWO}, {"stop": ONE}, r"\bafter\b", rf"\bunless\b|{JUDGE_WEB}", id="after"),
        pytest.param({"stop": TWO}, {"stop": MORE_TIME}, r"\bunless\b", rf"\bafter\b|{JUDGE_WEB}", id="unless"),
        pytest.param(
            {"stop": TWO}, {"stop": OR_QUALITY}, r"\bunless\b", rf"\bafter\b|{JUDGE_WEB}", id="one more in unless"
        ),
        pytest.param({}, {"judge_web_usd": 0.03}, JUDGE_WEB, STOP, id="the judge's web calls given a price"),
        pytest.param({"judge_web_usd": 0.03}, {"judge_web_usd": 0.04}, JUDGE_WEB, STOP, id="and another one"),
        pytest.param(
            {"stop": TWO, "judge_web_usd": 0.03}, {"stop": TWO, "judge_web_usd": 0.03}, None, "", id="nothing"
        ),
    ],
)
def test_a_trial_that_began_takes_no_other_stop_and_no_other_price_of_the_judges_web_calls(
    tmp_path: Path, begun: dict[str, Any], now: dict[str, Any], named: str | None, unnamed: str
) -> None:
    """Three blocks of one question, and money for the first one."""
    root = project(tmp_path, numbered(3))
    fields: dict[str, Any] = {"at_once": 1, "max_usd": 0.40}
    asked = Asker().ask(plan_trial(root, write_trial(root, **fields, **begun), version=fake_version))
    assert (asked.done, asked.finished) == (1, False)

    path = write_trial(root, **fields, **now)
    if named is None:
        assert plan_trial(root, path, version=fake_version).experiment.stop is not None
        return
    with pytest.raises(TrialChanged, match=named) as error:
        plan_trial(root, path, version=fake_version)
    assert not re.search(unnamed, str(error.value).replace(str(root), ""))
