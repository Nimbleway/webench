"""What ``webench try <experiment.toml>`` prints of a trial that was read: every trial here is over, and its report is
made up, so that every figure is known."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

from tests.trial_command_fakes import ALL_KEYS
from tests.trial_fakes import OPUS, SONNET, TODAY, rule
from tests.trial_run_fakes import (
    Changed,
    Figures,
    Paid,
    Range,
    Reading,
    finished_trial,
    headings,
    named_after,
    named_before,
    parts,
    run_paid,
    spot,
    where,
)
from webench.change.verdict import Word
from webench.trial.reading import SideAnswers, SlowAnswer

SLIM = Changed(
    "slim",
    "KEEP",
    Figures(
        quality=(0.21, 0.14, 0.29),
        cost=(-0.31, -0.37, -0.24),
        cost_total=(-0.12, -0.18, -0.05),
        time=(-0.43, -0.48, -0.39),
        time_total=(-0.08, -0.66, 0.57),
    ),
    better=("latency_s", "total_cost_usd"),
)
TERSE = Changed(
    "terse",
    "NOT SHOWN",
    Figures(
        quality=(0.04, -0.03, 0.11),
        cost=(0.16, -0.09, 0.44),
        cost_total=(0.22, -0.13, 0.62),
        time=(-0.07, -0.19, 0.06),
        time_total=(0.33, -0.26, 0.91),
    ),
)
WINNER = Figures(
    quality=(0.17, 0.02, 0.32),
    cost=(-0.28, -0.35, -0.21),
    cost_total=(-0.11, -0.23, 0.01),
    time=(-0.41, -0.52, -0.27),
    time_total=(-0.15, -0.71, 0.45),
)
SLOWEST = {
    TODAY: [
        SlowAnswer(question="q31", model=SONNET, pass_number=2, seconds=611.0),
        SlowAnswer(question="q8", model=OPUS, pass_number=1, seconds=583.0),
    ],
    "slim": [
        SlowAnswer(question="q8", model=OPUS, pass_number=2, seconds=742.0),
        SlowAnswer(question="q17", model=SONNET, pass_number=1, seconds=697.0),
    ],
    "terse": [SlowAnswer(question="q4", model=OPUS, pass_number=3, seconds=839.0)],
}
ENDED = {
    TODAY: SideAnswers(answers=240, failed=103, timed_out=107),
    "slim": SideAnswers(answers=240, failed=109, timed_out=113),
    "terse": SideAnswers(answers=240, failed=127, timed_out=131),
}
TOO_GOOD = "made up: the cost of slim fell by more than anybody thought possible"
BOTH = Reading((SLIM, TERSE), winner=WINNER, sides=ENDED, slowest=SLOWEST, too_good=(TOO_GOOD,))
FASTER_OR_CHEAPER = r"(?i)\b(?:faster|slower|cheaper|dearer)\b"


def assert_lines(text: str, figures: Figures, *, cost: bool = True) -> None:
    """``text`` gives quality, then cost, then time, each with its range, and says which figure is the typical answer's
    and which the total's: before the figures, or after them on their line."""
    quality = where(text, figures.quality)
    shares: dict[tuple[str, str], Range] = {
        ("cost", "typical"): figures.cost,
        ("cost", "total"): figures.cost_total,
        ("time", "typical"): figures.time,
        ("time", "total"): figures.time_total,
    }
    at = {key: where(text, share) for key, share in shares.items() if cost or key[0] == "time"}
    assert named_before(text, quality, "quality", "cost", "time") == "quality"
    assert [named_before(text, place, "quality", "cost", "time") for place in at.values()] == [key[0] for key in at]
    assert quality < min(at.values())
    if cost:
        assert max(at["cost", "typical"], at["cost", "total"]) < min(at["time", "typical"], at["time", "total"])
    labels = [key[1] for key in at]
    before = [named_before(text, place, "typical", "total") for place in at.values()]
    after = [named_after(text[place:].partition("\n")[0], 0, "typical", "total") for place in at.values()]
    assert labels in (before, after), text


def assert_ended(text: str, sides: Sequence[str]) -> None:
    """``text`` says of each side how many answers failed and how many timed out. The words stand before the numbers, or
    after them, or above them in a table."""
    ways = ("failed", "timed out")
    for side in sides:
        spots = [spot(text, count) for count in (ENDED[side].failed, ENDED[side].timed_out)]
        before, after = [], []
        for line, at, _ in spots:
            assert side in (named_before(line, at, *sides), named_after(line, at, *sides)), text
            before.append(named_before(line, at, *ways))
            after.append(named_after(line, at, *ways))
        in_a_table = {*before, *after} == {None} and spots[0].in_line < spots[1].in_line
        assert [*ways] in (before, after) or (in_a_table and re.search("(?i)failed.*timed out", text)), text


def assert_slowest(text: str, sides: Sequence[str]) -> None:
    for side in sides:
        assert SLOWEST[side]
        for slow in SLOWEST[side]:
            line, at, in_text = spot(text, int(slow.seconds))
            assert side in (named_before(text, in_text, *sides), named_after(line, at, *sides)), text
            assert re.search(rf"\b{slow.question}\b", line), line
            assert slow.model in line
            assert re.search(rf"(?i)pass\W?{slow.pass_number}\b", line), line


@dataclass(frozen=True)
class Report:
    """What a trial that was read says, by which setting of the rule, and the exit code."""

    reading: Reading
    setting: str
    code: int


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(Report(BOTH, "typical", 1), id="two changes, by the typical answer"),
        pytest.param(Report(BOTH, "total", 1), id="two changes, by the total"),
        pytest.param(
            Report(Reading((SLIM,), sides=ENDED, slowest=SLOWEST, unpriced={"slim": 7}), "typical", 0),
            id="one change, with calls of unknown price",
        ),
    ],
)
def test_the_report_gives_each_change_its_word_and_every_figure_with_its_range(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], case: Report
) -> None:
    reading = case.reading
    names = [one.name for one in reading.changed]
    root, path = finished_trial(tmp_path, reading, rule(time_and_cost=case.setting))

    ran = run_paid(Paid(), root, ALL_KEYS, capsys, str(path))

    text = ran.after
    assert ran.code == case.code, text
    assert "95%" in text
    assert {name: word for name, (word, _) in headings(text, names).items()} == {
        one.name: one.word for one in reading.changed
    }
    by_name = parts(text, names)
    for one in reading.changed:
        assert_lines(by_name[one.name], one.figures, cost=not reading.unpriced)
    settings = re.findall(r"(?i)\bdecided\b[^\n.;:]*? on the (typical|total)\b", text)
    assert {setting.lower() for setting in settings} == {case.setting}
    if case.setting == "typical":
        assert "the typical answer is faster" in by_name["slim"].lower()
    for match in re.finditer(FASTER_OR_CHEAPER, text):
        assert re.search(r"(?i)typical answer|total", text[: match.start()].rpartition("\n")[2][-40:]), text

    assert_ended(text, [TODAY, *names])
    assert_slowest(text, [TODAY, *names])

    if reading.unpriced:
        assert re.search(r"(?i)\bcost\b[^\n]{0,60}\bnot shown\b", text)
        for unknown in (SLIM.figures.cost, SLIM.figures.cost_total):
            with pytest.raises(AssertionError, match="no line gives"):
                where(text, unknown)
        assert "price" in text.lower()
        assert "winner" not in text.lower()
    else:
        _, winner, rest = text[headings(text, names)["terse"][1] :].lower().partition("winner")
        assert_lines(winner + rest, WINNER)
        assert re.search(r"decides? nothing", winner + rest)
        assert TOO_GOOD in text


@pytest.mark.parametrize(
    ("words", "code"),
    [
        pytest.param(("KEEP", "DROP", "NOT SHOWN"), 1, id="kept first"),
        pytest.param(("DROP", "NOT SHOWN", "KEEP"), 1, id="kept last"),
        pytest.param(("DROP", "NOT SHOWN"), 1, id="none kept"),
        pytest.param(("KEEP", "KEEP"), 0, id="both kept"),
    ],
)
def test_only_a_kept_change_goes_into_the_next_build_where_the_release_check_has_the_last_word(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], words: tuple[Word, ...], code: int
) -> None:
    figures = {"KEEP": SLIM, "DROP": TERSE, "NOT SHOWN": TERSE}
    names = ["slim", "terse", "plain"][: len(words)]
    changed = [
        Changed(name, word, figures[word].figures, figures[word].better)
        for name, word in zip(names, words, strict=True)
    ]
    root, path = finished_trial(tmp_path, Reading(tuple(changed), winner=WINNER), rule())

    ran = run_paid(Paid(), root, ALL_KEYS, capsys, str(path))

    assert ran.code == code, ran.after
    by_name = parts(ran.after, names)
    assert len(by_name) == len(words)
    for name, word in zip(names, words, strict=True):
        told = [line.lower() for line in by_name[name].splitlines() if re.search(r"(?i)next build|release check", line)]
        assert len(told) == (1 if word == "KEEP" else 0), ran.after
        for line in told:
            assert [part for part in ("next build", "release check", "last word") if part not in line] == []
