"""``webench try <experiment.toml>`` once it is paid for: what it prints while it asks, when it stops, what it leaves in
the trial's folder, and that a trial is read once."""

import re
import shutil
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from tests.harness_fakes import fake_version
from tests.trial_asking_fakes import Asking, change, numbered, write_experiment, write_rule
from tests.trial_command_fakes import ALL_KEYS, amounts, everything_in, run_try, trial_project
from tests.trial_fakes import SONNET, TODAY, number, rule
from tests.trial_run_fakes import (
    AGAIN,
    Checked,
    Made,
    Paid,
    PaidApi,
    folder_of,
    headings,
    numbers,
    run_paid,
    said,
    words_in,
)
from webench.change.verdict import Word
from webench.harness.providers import ProviderResult
from webench.trial.plan import plan_trial
from webench.trial.reading import TrialReport

SPEED = {"latency_s": -0.5}
ASH, BIRCH, CEDAR = (change(name, 21 + n, best_gain=SPEED) for n, name in enumerate(("ash", "birch", "cedar")))


def takes(**times: float) -> Callable[[Asking], Made]:
    """Every answer is as good and as dear as the others. A side takes ``times`` as long as today's version."""

    def made(asking: Asking) -> Made:
        longer = 20.0 + 5 * (number(asking.question) % 4)
        return Made(seconds=longer * times.get(asking.side, 1.0))

    return made


def test_a_faster_change_is_kept_a_slower_one_dropped_and_an_equal_one_not_shown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = trial_project(tmp_path, numbered(12), bars=rule())
    path = write_experiment(root, changes=[ASH, BIRCH, CEDAR], at_once=4, max_usd=50.0)
    clear = takes(ash=1.5, cedar=0.6)

    def made(asking: Asking) -> Made:
        """``birch`` takes a tenth longer on one question and a tenth less on the next."""
        if asking.side != "birch":
            return clear(asking)
        return Made(seconds=clear(asking).seconds * (1.1 if number(asking.question) % 2 else 0.9))

    paid = Paid(made)
    ran = run_paid(paid, root, ALL_KEYS, capsys, str(path))

    assert ran.code == 1, ran.after
    assert "1 times" not in ran.before
    words: dict[str, Word] = {"ash": "DROP", "birch": "NOT SHOWN", "cedar": "KEEP"}
    assert {name: word for name, (word, _) in headings(ran.after, [*words]).items()} == words
    assert not [value for value in ALL_KEYS.values() if value in ran.before + ran.during + ran.after]
    questions = {f"q{n}" for n in range(1, 13)}
    assert len(paid.asked) == 48
    assert {(one.side, one.question) for one in paid.asked} == {
        (side, q) for side in (TODAY, *words) for q in questions
    }

    folder = folder_of(root, path)
    report = TrialReport.model_validate_json((folder / "report.json").read_text())
    assert {one.contrast.removesuffix(" vs today"): one.word for one in report.verdicts} == words
    explained = (folder / "explain.md").read_text()
    assert [name for name in (TODAY, *words) if not re.search(rf"\b{name}\b", explained)] == []


@pytest.mark.parametrize(
    ("before", "after"),
    [
        pytest.param(Made(seconds=60.0), Made(seconds=36.0), id="faster"),
        pytest.param(Made(model_usd=0.10), Made(model_usd=0.04), id="cheaper"),
        pytest.param(Made(quality=0.5), Made(quality=0.8), id="better"),
    ],
)
def test_a_trial_whose_only_change_is_better_succeeds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], before: Made, after: Made
) -> None:
    root = trial_project(tmp_path, numbered(12), bars=rule(swaps=12_000))
    path = write_experiment(root, changes=[ASH], at_once=6, max_usd=50.0)
    ran = run_paid(Paid(lambda asking: before if asking.side == TODAY else after), root, ALL_KEYS, capsys, str(path))
    assert ran.code == 0, ran.after
    assert headings(ran.after, ["ash"])["ash"][0] == "KEEP"


TELLTALE = ("better", "worse", "faster", "slower", "cheaper", "dearer", "quality", "score")


def test_the_line_after_each_block_tells_how_far_it_is_and_what_it_cost_and_nothing_of_the_answers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Three blocks of two questions on two sides. An answer costs $0.25, and $0.05 for judging it: a block, $1.20."""
    root = trial_project(tmp_path, numbered(6), judge_usd=0.05, bars=rule(swaps=12_000))
    path = write_experiment(root, changes=[ASH], at_once=2, max_usd=25.0, min_keep_chance=0.0)
    made = {TODAY: Made(0.83, 47.0, 0.21, 0.04), "ash": Made(0.77, 23.0, 0.21, 0.04)}

    ran = run_paid(Paid(lambda asking: made[asking.side]), root, ALL_KEYS, capsys, str(path))

    assert ran.code in (0, 1), ran.after
    lines = [*said(ran.during), said(ran.after)[0]]
    assert len(lines) == 3
    for done, line in enumerate(lines, start=1):
        assert numbers(line) >= {done, 3}, line
        assert round(1.20 * done, 2) in amounts(line), line
        # Beside those, only the stop price and the number of answers may stand there.
        assert numbers(line) <= {done, 3, round(1.20 * done, 2), 25, 4 * done, 12}, line
        assert not words_in(line)
        assert not [word for word in TELLTALE if word in line.lower()]


@pytest.mark.parametrize(("times", "code"), [(0.6, 0), (1.5, 1)], ids=["kept", "dropped"])
def test_a_trial_that_was_read_is_printed_again_and_never_read_by_another_rule(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], times: float, code: int
) -> None:
    root = trial_project(tmp_path, numbered(12), bars=rule(swaps=12_000, floors={"quality": -0.5}))
    path = write_experiment(root, changes=[ASH], at_once=6, repeats=2, max_usd=50.0)
    evenly = takes(ash=times)

    def made(asking: Asking) -> Made:
        """One answer of today's version fails and another runs out of time."""
        plain = evenly(asking)
        spoiled = {
            (TODAY, "q3", 1): replace(plain, ended="failed"),
            (TODAY, "q5", 2): replace(plain, ended="timed out"),
        }
        return spoiled.get((asking.side, asking.question, asking.time), plain)

    first = run_paid(Paid(made), root, ALL_KEYS, capsys, str(path))
    assert first.code == code, first.after
    assert "twice" in first.before
    folder = folder_of(root, path)
    passes = [folder / "pass-1", folder / "pass-2"]
    held = everything_in(folder)
    assert folder / "report.json" in held

    second = Paid(made)
    again = run_paid(second, root, {}, capsys, str(path))
    assert again.code == code, again.after
    printed, reprinted = said(first.after), said(again.after)
    report = [line for line in printed if line in reprinted]
    assert [line for line in reprinted if line in printed] == report
    assert words_in("\n".join(report)), again.after
    # Only what isn't of the reading may differ: how far the run got, what it spent, and where its files are.
    for line in {*printed, *reprinted} - {*report}:
        assert not words_in(line), line
        assert "%" not in line
        assert "$" in line or ".json" in line or ".md" in line or not numbers(line), line
    assert (second.builds.installed, second.builds.key_name_reads, second.builds.checks) == ([], [], [])
    assert (second.starts, second.judge.gathered, second.judge.scored) == ([], [], [])
    assert everything_in(folder) == held

    other = write_rule(root / "other.toml", rule(alpha=0.2, floors={"quality": -0.5}, swaps=12_000))
    for one in passes:
        by_another = ("--reference", TODAY, "--rule", str(other))
        refused = run_try(PaidApi(second), root, ALL_KEYS, capsys, "--run", str(one), *by_another)
        assert refused.code == 2
        assert "another rule" in refused.text
        assert not words_in(refused.text)
        # Only its having been read stands in the way.
        unread = tmp_path / f"unread-{one.name}"
        shutil.copytree(one, unread, ignore=shutil.ignore_patterns("change.json"))
        allowed = run_try(PaidApi(second), root, ALL_KEYS, capsys, "--run", str(unread), *by_another)
        assert allowed.code == code, allowed.text


@dataclass(frozen=True)
class Stop:
    """What stops a trial of two blocks after its first one, what is printed about it, and what lets it go on."""

    says: tuple[str, ...]
    usd: tuple[float, ...] = ()
    answer_usd: float = 0.08
    max_usd: float = 20.0
    breaks: Exception | None = None  # what becomes of one question of the second block
    no_credit: bool = False  # to judge the second block
    asked: int = 24
    asked_again: int = 0


@pytest.mark.parametrize(
    "stop",
    [
        pytest.param(
            # 24 answers at $0.10 and their judging are $3.36. A block of twelve comes to $4.08.
            Stop(says=(), usd=(4.08, 3.40), answer_usd=0.28, max_usd=3.40, asked=12, asked_again=12),
            id="its money",
        ),
        pytest.param(
            Stop(says=("can't start new thread",), breaks=RuntimeError("can't start new thread"), asked_again=12),
            id="a lost answer",
        ),
        pytest.param(
            Stop(says=("the judge's credit is used up",), no_credit=True), id="nobody to judge what was asked last"
        ),
    ],
)
def test_a_trial_that_was_stopped_says_why_and_is_read_only_after_the_next_call_finished_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], stop: Stop
) -> None:
    root = trial_project(tmp_path, numbered(12), bars=rule(swaps=12_000))
    path = write_experiment(root, changes=[ASH], at_once=6, max_usd=stop.max_usd)
    first, second = ([prompt.id for prompt in block] for block in plan_trial(root, path, version=fake_version).blocks)
    never = Asking("ash", SONNET, second[2], 1)

    def made(asking: Asking) -> Made:
        return Made(seconds=60.0 if asking.side == TODAY else 36.0, model_usd=stop.answer_usd)

    paid = Paid(lambda asking: replace(made(asking), breaks=stop.breaks if asking == never else None))
    paid.judge.no_credit_for = set(second) if stop.no_credit else set()
    ran = run_paid(paid, root, ALL_KEYS, capsys, str(path))

    assert ran.code == 2, ran.after
    assert AGAIN in ran.after.lower()
    assert [reason for reason in stop.says if reason not in ran.after] == []
    assert amounts(ran.after) >= set(stop.usd)
    assert not words_in(ran.during + ran.after)
    assert not {"report.json", "change.json", "explain.md"} & {one.name for one in everything_in(root / "runs" / "try")}
    assert len(paid.asked) == stop.asked

    paid = Paid(made)
    write_experiment(root, changes=[ASH], at_once=6, max_usd=20.0)
    ran = run_paid(paid, root, ALL_KEYS, capsys, str(path))
    assert ran.code == 0, ran.after
    assert headings(ran.after, ["ash"])["ash"][0] == "KEEP"
    assert AGAIN not in ran.after.lower()
    assert (folder_of(root, path) / "report.json").is_file()
    assert len(paid.asked) == stop.asked_again
    assert not {one.question for one in paid.asked} & set(first)


FOUND = [
    ProviderResult(method="research", provider="parallel", ok=True, note="", seconds=0.2, list_price_usd=0.25),
    ProviderResult(
        method="browse", provider="browserbase", ok=False, note="", seconds=0.2, known=True, list_price_usd=0.10
    ),
    ProviderResult(method="search", provider="exa", ok=True, note="", seconds=0.1),
    ProviderResult(method="browse", provider="nimble", ok=None, note="", seconds=0.0, list_price_usd=9.0),  # never sent
]


@pytest.mark.parametrize(
    ("flags", "checks", "spent"),
    [
        # A check sends calls of $0.35. A block's four answers and their judging are $0.56.
        pytest.param((), 3, (1.61, 3.78), id="checked"),
        pytest.param(("--skip-provider-check",), 0, (0.56, 1.68), id="skipped"),
    ],
)
def test_each_build_and_server_is_checked_once_whenever_a_question_is_left_to_ask(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], flags: tuple[str, ...], checks: int, spent: tuple[float, float]
) -> None:
    """Four blocks of one question. The judge has no credit for the second one at first, and then for the last one."""
    root = trial_project(tmp_path, numbered(4), bars=rule())
    changes = [
        change("setup", 20, server_setup="planned-methods", best_gain=SPEED),
        change("build", 21, best_gain=SPEED),
        change("server", 21, server="webrouter-nimble-only", best_gain=SPEED),
    ]
    path = write_experiment(root, changes=changes, at_once=1, max_usd=50.0, min_keep_chance=0.0)
    blocks = [block[0].id for block in plan_trial(root, path, version=fake_version).blocks]

    builds = Checked(FOUND)
    paid = Paid(builds=builds, side_of=lambda server: server.build)

    def tried() -> tuple[int, list[set[float]], int]:
        """The exit code, the money in every line of a block, and how many questions were asked."""
        paid.asked.clear()
        ran = run_paid(paid, root, ALL_KEYS, capsys, str(path), *flags)
        lines = [line for line in said(ran.during + ran.after) if AGAIN not in line.lower()]
        return ran.code, [amounts(line) for line in lines if amounts(line)], len(paid.asked)

    paid.judge.no_credit_for = {blocks[1]}
    code, money, asked = tried()
    assert (code, asked) == (2, 8)
    assert any(spent[0] in line for line in money), money
    each = [("webrouter[all]==0.20.0", None), ("webrouter[all]==0.21.0", None), ("webrouter[all]==0.21.0", "nimble")]
    assert Counter(builds.checked) == Counter(each[:checks])
    for check in builds.checks:
        assert not {"ANTHROPIC_API_KEY", "VALAR_API_KEY"} & set(check.keys)

    # Two questions are left: checked again, and the first check still counts as spent.
    paid.judge.no_credit_for = {blocks[3]}
    code, money, asked = tried()
    assert (code, asked) == (2, 8)
    assert any(spent[1] in line for line in money), money
    assert Counter(builds.checked) == Counter(2 * each[:checks])

    # Only the last block's verdicts are left.
    paid.judge.no_credit_for = set()
    code, _, asked = tried()
    assert (code, asked) == (1, 0)
    assert len(builds.checked) == 2 * checks

    kept = [content.decode() for content in everything_in(folder_of(root, path)).values() if content is not None]
    assert [note for note in builds.notes if not any(note in content for content in kept)] == []
