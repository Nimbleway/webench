"""Fakes and builders for the paid run of ``webench try <experiment.toml>`` and for its report: an assistant that
answers as told, builds whose provider check is known, what the command printed before, during and after the run, and
made-up reports whose every figure is known."""

import json
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, NamedTuple

import pytest

from tests.fixtures import FakeClock
from tests.harness_fakes import claude_stream, fake_version, process_result
from tests.judge_fakes import FakeJudge, dims
from tests.trial_asking_fakes import Asking, numbered, write_experiment
from tests.trial_command_fakes import Assistant, Builds, Server, Start, TrialApi, run_try, trial_project
from tests.trial_fakes import SONNET, TODAY
from webench import api
from webench.api.runtime import Runtime
from webench.change.rule import ChangeRule
from webench.change.verdict import ContrastVerdict, FloorVerdict, MeasureVerdict, Shown, Word
from webench.harness.answer import ProcessResult
from webench.harness.calls import CallRecord
from webench.harness.providers import ProviderResult
from webench.scoring.judge_shapes import EvidenceLike, JudgeInput, Judgement
from webench.stats import PairedDiff
from webench.trial.plan import TrialPlan, plan_trial
from webench.trial.reading import Lines, SideAnswers, SlowAnswer, TrialReport, Winner
from webench.validation import changes

AGAIN = "run the same command again"

# --- an assistant that answers as told ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Made:
    """What becomes of a question in the paid run. ``web_usd``: of its one web call, None when nobody knows it."""

    quality: float = 0.7
    seconds: float = 40.0
    model_usd: float = 0.08
    web_usd: float | None = 0.02
    ended: Literal["ok", "failed", "timed out"] = "ok"
    breaks: Exception | None = None  # the program can't be run to its end, and there is no answer


BY_BUILD: Mapping[str, str] = {
    f"webrouter[all]==0.{20 + n}.0": name for n, name in enumerate((TODAY, "ash", "birch", "cedar"))
}


def side_by_build(server: Server) -> str:
    """Today's version on 0.20.0, and the changes ``ash``, ``birch`` and ``cedar`` on the three after it."""
    return BY_BUILD[server.build]


class Paid(Assistant):
    """The assistant's program: free against the stand-in, and in the paid run each question ends as ``made`` says. It
    tells ``judge`` how good each answer is. ``asked`` holds the paid questions in the order they came."""

    def __init__(
        self,
        made: Callable[[Asking], Made] = lambda asking: Made(),
        *,
        builds: Builds | None = None,
        side_of: Callable[[Server], str] = side_by_build,
    ) -> None:
        super().__init__(builds or Builds())
        self.made, self.side_of = made, side_of
        self.asked: list[Asking] = []
        self.judge = Judge()
        self.before_each: Callable[[], None] = lambda: None

    async def __call__(
        self, argv: Sequence[str], *, env: Mapping[str, str], stdin: str, cwd: Path, timeout_s: float
    ) -> ProcessResult:
        start = Start(tuple(argv), dict(env), stdin, cwd, timeout_s)
        if start.meets_a_stand_in():
            return await super().__call__(argv, env=env, stdin=stdin, cwd=cwd, timeout_s=timeout_s)
        self.before_each()
        await super().__call__(argv, env=env, stdin=stdin, cwd=cwd, timeout_s=timeout_s)
        command, settings = self._server(start)
        asking = self._asking(Server(self.builds.run_from(command), frozenset(settings)), start)
        made = self.made(asking)
        if made.breaks is not None:
            raise made.breaks
        self.judge.judgements[asking.answer()] = dims(*[10 * made.quality] * 5)
        call = CallRecord(
            tool="web_run",
            args={"prompt": "find it"},
            price_usd=made.web_usd,
            provider="exa",
            method="search",
            seconds=1.0,
        )
        Path(command[command.index("--log") + 1]).write_text(call.model_dump_json() + "\n")
        return process_result(
            self._printed(start, asking, made),
            seconds=made.seconds,
            timed_out=made.ended == "timed out",
            exit_code=1 if made.ended == "failed" else 0,
        )

    def _asking(self, server: Server, start: Start) -> Asking:
        found = re.search(r"What is (\S+)\?", start.stdin)
        assert found is not None
        who = (self.side_of(server), start.model, found[1])
        asking = Asking(*who, 1 + sum((one.side, one.model, one.question) == who for one in self.asked))
        self.asked.append(asking)
        return asking

    def _printed(self, start: Start, asking: Asking, made: Made) -> tuple[str, ...]:
        config = json.loads(Path(start.argv[start.argv.index("--mcp-config") + 1]).read_text())
        (server,) = config["mcpServers"]
        *events, last = claude_stream(server, asking.answer())
        return (*events, json.dumps({**json.loads(last), "total_cost_usd": made.model_usd}))


class Judge(FakeJudge):
    """Scores as the assistant told it. ``no_credit_for``: the questions it has no credit left to judge."""

    def __init__(self) -> None:
        super().__init__()
        self.no_credit_for: set[str] = set()
        self.after_each: Callable[[], None] = lambda: None

    def score(self, item: JudgeInput, evidence: EvidenceLike) -> Judgement:
        if item.question.removeprefix("What is ").removesuffix("?") in self.no_credit_for:
            self.fatal[item.answer] = "the judge's credit is used up"
        else:
            self.fatal.pop(item.answer, None)
        try:
            return super().score(item, evidence)
        finally:
            self.after_each()


class Checked(Builds):
    """Builds whose provider check finds ``finds``, each time with a note of its own. ``checked`` holds the build and
    the one provider of each check, ``notes`` what was noted."""

    def __init__(self, finds: Sequence[ProviderResult]) -> None:
        super().__init__()
        self.finds = finds
        self.checked: list[tuple[str, str | None]] = []
        self.notes: list[str] = []

    def check_providers(
        self, environment: Path, keys: Mapping[str, str], only: str | None, out: Path
    ) -> list[ProviderResult]:
        self.checked.append((self.at[environment], only))
        self.notes.append(f"what check {len(self.checked)} found")
        self.results = [found.model_copy(update={"note": self.notes[-1]}) for found in self.finds]
        return super().check_providers(environment, keys, only, out)


# --- the command's paid run -----------------------------------------------------------------------------------------


class PaidApi(TrialApi):
    """``webench.api`` for a trial that is paid for: everything outside is ``paid``, its builds and its judge."""

    def __init__(self, paid: Paid) -> None:
        super().__init__(paid)
        self.judge = paid.judge
        self.clock = FakeClock()

    def run_trial(self, *args: Any, **kwargs: Any) -> Any:
        ports = {"environment": self.assistant.builds, "run": self.assistant, "runtime": Runtime(clock=self.clock)}
        return api.run_trial(*args, **{**kwargs, **ports})


@dataclass(frozen=True)
class Ran:
    """One ``webench try``: its exit code, and what it printed before the first question went out, from there until
    the last answer was judged, and afterwards."""

    code: int
    before: str
    during: str
    after: str


def run_paid(paid: Paid, root: Path, env: dict[str, str], capsys: pytest.CaptureFixture[str], *args: str) -> Ran:
    heard: list[str] = []
    lock = threading.Lock()  # answers are judged side by side

    def listen() -> None:
        with lock:
            printed = capsys.readouterr()
            heard.append(printed.out + printed.err)

    paid.before_each = paid.judge.after_each = listen
    ended = run_try(PaidApi(paid), root, env, capsys, *args)
    before, *during = heard or [""]
    return Ran(ended.code, before, "".join(during), ended.text)


def said(text: str) -> list[str]:
    """The lines that say something."""
    return [line.strip() for line in text.splitlines() if line.strip()]


def numbers(text: str) -> set[float]:
    return {float(number) for number in re.findall(r"\d+(?:\.\d+)?", text)}


def words_in(text: str) -> list[str]:
    return re.findall(r"\b(?:KEEP|DROP|NOT SHOWN)\b", text)


def folder_of(root: Path, path: Path) -> Path:
    return plan_trial(root, path, version=fake_version).folder


# --- made-up reports ------------------------------------------------------------------------------------------------

Range = tuple[float, float, float]
"""A change and the ends of its range."""


@dataclass(frozen=True)
class Figures:
    """What a line says of quality (0 to 1), and by which share cost and time changed."""

    quality: Range
    cost: Range  # the typical answer
    cost_total: Range
    time: Range
    time_total: Range

    def lines(self, name: str) -> Lines:
        change, low, high = self.quality
        return Lines(
            name=name,
            quality_today=0.5,
            quality_changed=0.5 + change,
            quality=_diff(change, low, high),
            cost=_changed(0.16, self.cost, self.cost_total),
            time=_changed(80.0, self.time, self.time_total),
        )


def _diff(change: float, low: float, high: float) -> PairedDiff:
    return PairedDiff(n=40, mean_diff=change, ci95=(low, high), significant=low * high > 0, seed=0, resamples=4000)


def _changed(today: float, typical: Range, total: Range) -> changes.Change:
    shares = [changes.Share(change=change, ci95=(low, high)) for change, low, high in (typical, total)]
    return changes.Change(
        questions=40, pairs=40, base=today, candidate=today * (1 + total[0]), typical=shares[0], total=shares[1]
    )


@dataclass(frozen=True)
class Changed:
    """One change of a made-up report. ``better`` names its measures that are surely better."""

    name: str
    word: Word
    figures: Figures
    better: tuple[str, ...] = ()

    def verdict(self, by: ChangeRule, *, cost_is_known: bool) -> ContrastVerdict:
        figures = self.figures
        measures = {
            "quality": ("Quality", 0.5, figures.quality, figures.quality),
            "latency_s": ("Response time", 80.0, figures.time, figures.time_total),
            "total_cost_usd": ("Total cost", 0.16, figures.cost, figures.cost_total),
        }
        if not cost_is_known:
            del measures["total_cost_usd"]
        change, low, _ = figures.quality
        floor = FloorVerdict(
            metric="quality",
            label="Quality",
            floor=-0.02,
            change=change,
            chance_below=0.0 if low > -0.02 else 0.2,
            holds=low > -0.02,
            worse=False,
            close=False,
        )
        return ContrastVerdict(
            contrast=f"{self.name} vs {TODAY}",
            word=self.word,
            questions=40,
            pairs=40,
            measures=[self._measure(by, name, *said_of) for name, said_of in measures.items()],
            floors=[floor],
            unfinished={},
            doubtful_prices={},
            also_differs=[],
        )

    def _measure(self, by: ChangeRule, name: str, label: str, today: float, typical: Range, total: Range) -> Any:
        shown: Shown = "better" if name in self.better else "not shown"
        unit = 1.0 if name == "quality" else today
        change, low, high = (unit * share for share in total)
        return MeasureVerdict(
            measure=name,
            label=label,
            reference_mean=today,
            later_mean=today + change,
            reference_median=today,
            later_median=today + change,
            reference_highest=1.0,
            later_highest=1.0,
            change=_diff(change, low, high),
            typical=_diff(*typical) if by.on_typical(name) else None,
            p=0.0001 if shown == "better" else 0.4,
            shown=shown,
            close=False,
        )


@dataclass(frozen=True)
class Reading:
    """What a finished trial of ``changed`` says, one answer to each of 40 questions on every side."""

    changed: tuple[Changed, ...]
    winner: Figures | None = None
    sides: Mapping[str, SideAnswers] = field(default_factory=dict)
    slowest: Mapping[str, list[SlowAnswer]] = field(default_factory=dict)
    unpriced: Mapping[str, int] = field(default_factory=dict)
    too_good: tuple[str, ...] = ()

    def report(self, plan: TrialPlan) -> TrialReport:
        names = [TODAY, *(one.name for one in self.changed)]
        nothing_failed = SideAnswers(answers=40, failed=0, timed_out=0)
        slow = [SlowAnswer(question="q1", model=SONNET, pass_number=1, seconds=95.0)]
        winner = None
        if self.winner is not None:
            chosen = {self.changed[0].name: 4, self.changed[1].name: 1}
            winner = Winner(chosen=chosen, lines=self.winner.lines("winner"))
        return TrialReport(
            experiment=plan.experiment,
            rule=plan.rule,
            verdicts=[one.verdict(plan.rule, cost_is_known=not self.unpriced) for one in self.changed],
            lines=[one.figures.lines(one.name) for one in self.changed],
            winner=winner,
            sides={name: self.sides.get(name, nothing_failed) for name in names},
            slowest={name: list(self.slowest.get(name, slow)) for name in names},
            unpriced=dict(self.unpriced),
            too_good=list(self.too_good),
        )


def finished_trial(tmp_path: Path, reading: Reading, by: ChangeRule) -> tuple[Path, Path]:
    """A project folder and the file of its one trial, that was read already and said ``reading``."""
    root = trial_project(tmp_path, numbered(40), bars=by)
    tried = [
        {
            "name": one.name,
            "webrouter": f"webrouter[all]==0.{21 + n}.0",
            "release": f"0.{21 + n}.0",
            "best_gain": {"latency_s": -0.5},
            "best_gain_source": "made up",
        }
        for n, one in enumerate(reading.changed)
    ]
    path = write_experiment(root, changes=tried, max_usd=100.0)
    plan = plan_trial(root, path, version=fake_version)
    plan.folder.mkdir(parents=True)
    (plan.folder / "report.json").write_text(reading.report(plan).model_dump_json())
    return root, path


# --- reading what was printed ---------------------------------------------------------------------------------------


def headings(text: str, names: Sequence[str]) -> dict[str, tuple[str, int]]:
    """For each of ``names`` the word that first stands beside it, and where that line begins."""
    found = {}
    for name in names:
        word = r"\b(KEEP|DROP|NOT SHOWN)\b"
        first_the_word = rf"{word}[^\w,;\n]+(?:[a-z]+[^\w,;\n]+){{0,2}}?{name}\b"
        first_the_name = rf"\b{name}\b[^\w,;]+(?:[a-z]+[^\w,;]+){{0,2}}?{word}"
        beside = rf"^.*?(?:{first_the_word}|{first_the_name})"
        first = re.search(beside, text, re.MULTILINE)
        assert first is not None, f"no word beside {name} in:\n{text}"
        found[name] = (first[1] or first[2], first.start())
    return found


def parts(text: str, names: Sequence[str]) -> dict[str, str]:
    """What ``text`` says of each of ``names``: from the line with its word to the line with the next one's."""
    starts = sorted(at for _, at in headings(text, names).values())
    return {
        name: text[at : min((other for other in starts if other > at), default=len(text))]
        for name, (_, at) in headings(text, names).items()
    }


def where(text: str, figures: Range) -> int:
    """Where a line gives a change and then the ends of its range, as ``-31%`` or as ``-0.31``."""
    change, low, high = figures
    begins = 0
    for line in text.replace("95%", "   ").splitlines(keepends=True):
        found = re.finditer(r"[-+\N{MINUS SIGN}]?\d+(?:\.\d+)?", line)
        given = [(match.start(), float(match[0].replace("\N{MINUS SIGN}", "-"))) for match in found]
        for n in range(1, len(given) - 1):
            if _is(given[n][1], low) and _is(given[n + 1][1], high):
                changes_before = [at for at, number in given[:n] if _is(number, change)]
                if changes_before:
                    return begins + changes_before[-1]
        begins += len(line)
    raise AssertionError(f"no line gives {figures} in:\n{text}")


def _is(number: float, share: float) -> bool:
    return number in (pytest.approx(share, abs=0.0005), pytest.approx(100 * share, abs=0.05))


def named_before(text: str, at: int, *names: str) -> str | None:
    """The last of ``names`` that ``text`` says before ``at``."""
    last = [(match.start(), name) for name in names for match in re.finditer(rf"(?i)\b{name}\b", text[:at])]
    return max(last)[1] if last else None


def named_after(text: str, at: int, *names: str) -> str | None:
    """The first of ``names`` that ``text`` says from ``at`` on."""
    first = [(match.start(), name) for name in names for match in re.finditer(rf"(?i)\b{name}\b", text[at:])]
    return min(first)[1] if first else None


class Spot(NamedTuple):
    """Where a number stands."""

    line: str
    in_line: int
    in_text: int


def spot(text: str, number: int) -> Spot:
    """The first place where ``text`` says ``number``, or ``<number>.0``."""
    found = re.search(rf"(?<![\d.]){number}(?:\.0+)?(?![\d.]*\d)", text)
    assert found is not None, f"no {number} in:\n{text}"
    begins = text.rfind("\n", 0, found.start()) + 1
    return Spot(text[begins:].partition("\n")[0], found.start() - begins, found.start())
