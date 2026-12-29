"""`webench router retrain providers` as a command: what it prints and the code it exits with, on a made-up repo. The
real `webench.api` runs over made-up vendors, answer writer, judge and clock. Every question, score, price, time and
key here is invented."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pytest

from tests.retrain_fakes import (
    ENV,
    HIGH,
    HIGH_IS_TODAYS,
    LOW,
    LOW_IS_TODAYS,
    NIMBLE_RESEARCH,
    RESEARCH_TODAY,
    TAVILY,
    YOU_RESEARCH,
    FakeSent,
    Made,
    MadeOutside,
    Numbers,
    Outside,
    RetrainRepo,
    made_answer,
    make_repo,
    question,
    rows,
)
from tests.test_retrain_resume import OUR_FAILURE, FailingRouter
from webench import api as real_api
from webench.cli import __main__ as cli
from webench.cli import commands, env
from webench.models import Vertical

COMMAND = ("router", "retrain", "providers")
FOLDERS = ("--settings", "settings/retrain.toml", "--out", "retrain-out")  # relative, as someone at the root types them
TODAYS = Made(points=60)
FAR_ABOVE, FAR_BELOW = Made(points=80, luck=3), Made(points=40, luck=3)
CANDIDATE, KEEP_TODAYS, NOT_SHOWN = "candidate", "keep today's", "not shown"
RESULTS = (CANDIDATE, KEEP_TODAYS, NOT_SHOWN)
A_WORD = re.compile(r"\b(TEST|NO|STILL IN|OUT)\b")
A_CHECK = re.compile(
    r"^\s*(ok|NO)\s+(vendor keys|answer writer|judge keys|judge|suite|questions|text|request|prices|max-usd)\s+(\S.*)$",
    re.MULTILINE,
)
"""A check as `webench run --dry-run` prints it."""
A_SHARE = re.compile(r"(\d+(?:\.\d+)?)\s?%")


class MadeUpApi:
    """`webench.api` with the vendors, writer, judge and clock of ``outside``, and a made-up check of the requests."""

    def __init__(self) -> None:
        self.outside = Outside()
        self.sent_requests = FakeSent()

    def __getattr__(self, name: str) -> Any:
        return getattr(real_api, name)

    def plan_retrain_providers(self, root: Path, request: Any, env: Any, **given: Any) -> Any:
        return real_api.plan_retrain_providers(root, request, env, self.outside.runtime(), **given)

    def retrain_providers(self, root: Path, request: Any, env: Any, **given: Any) -> Any:
        return real_api.retrain_providers(root, request, env, self.outside.runtime(), **given)


@pytest.fixture
def made_up(monkeypatch: pytest.MonkeyPatch) -> MadeUpApi:
    api = MadeUpApi()
    monkeypatch.setattr(commands, "real_api", api)
    monkeypatch.setattr(env, "run_env", lambda root: dict(ENV))  # never the developer's own key files
    return api


@pytest.fixture
def repo(tmp_path: Path) -> RetrainRepo:
    """Its suites `forty` and `forty-research` hold just the 40 planned questions, half of them odd."""
    made = make_repo(tmp_path)
    tools: Mapping[str, Vertical] = {"forty": "search", "forty-research": "research"}
    for name, tool in tools.items():
        made.suite(name, rows([question(n) for n in range(40)], label=name, tool=tool))
    return made


def _retrain(repo: RetrainRepo, *flags: str) -> int:
    return cli.run([*COMMAND, *FOLDERS, *flags], root=repo.root)


def _files(folder: Path) -> dict[Path, bytes | None]:
    return {path: path.read_bytes() if path.is_file() else None for path in folder.rglob("*")}


def _number(number: int) -> str:
    return rf"(?<![\d.$]){number}(?!\.?\d)"


def _usd(amount: str) -> str:
    return rf"\${re.escape(amount)}(?!\d)"


def _assert_in_order(text: str, *patterns: str) -> None:
    at = 0
    for pattern in patterns:
        found = re.compile(pattern, re.IGNORECASE).search(text, at)
        assert found is not None, f"no {pattern!r} after:\n{text[:at]}\nin what comes next:\n{text[at:]}"
        at = found.end()


def _before_the_checks(said: str) -> str:
    first = A_CHECK.search(said)
    assert first is not None, said
    return said[: first.start()]


def _checks(said: str) -> dict[str, tuple[str, str]]:
    """Each check by name, with its mark and its detail."""
    found = {name: (mark, detail) for mark, name, detail in A_CHECK.findall(said)}
    assert found, said
    return found


@pytest.mark.parametrize(
    ("started", "first_look", "at_most", "spent", "can_cost"),
    [(False, (20, "8.50"), (80, "34.00"), "0.00", "34.00"), (True, (0, "0.05"), (60, "25.55"), "8.09", "33.64")],
    ids=["a new folder", "a folder that holds the first look's answers"],
)
def test_the_dry_run_prints_who_is_asked_the_cost_and_each_check_and_neither_asks_nor_writes(
    made_up: MadeUpApi,
    repo: RetrainRepo,
    capsys: pytest.CaptureFixture[str],
    started: bool,
    first_look: tuple[int, str],
    at_most: tuple[int, str],
    spent: str,
    can_cost: str,
) -> None:
    """Today's choice costs 25 cents a call and the rival 50, and judging is put at 5 cents an answer. The run before
    got the first look's 20 answers for $7.50 and 19 scores for 57 cents: one the judge failed on."""
    usd = {RESEARCH_TODAY: 0.25, NIMBLE_RESEARCH: 0.50, YOU_RESEARCH: 0.40}
    repo.vendor_configs(usd)
    repo.settings("research", suite="forty-research", without_key=("you",))
    if started:
        before = MadeOutside(made={name: Made(points=60, usd=one) for name, one in usd.items()})
        before.judge.raises[made_answer(RESEARCH_TODAY, 12)] = "the judge broke"
        made_up.outside = before
        assert _retrain(repo, "--max-usd", "45.25") == 1
        capsys.readouterr()
    made_up.outside = Outside()
    files = _files(repo.root)

    code = _retrain(repo, "--max-usd", "45.25", "--dry-run")

    said = capsys.readouterr().out
    head, checks = _before_the_checks(said), _checks(said)
    assert code == 0
    _assert_in_order(
        head,
        *(re.escape(name) for name in (RESEARCH_TODAY, NIMBLE_RESEARCH, YOU_RESEARCH)),
        "no key",
        *("first look", _number(10), _number(first_look[0]), _usd(first_look[1])),
        *("at most", _number(40), _number(at_most[0]), _usd(at_most[1])),
        *(_usd(spent), _usd("45.25")),
    )
    assert head.index(YOU_RESEARCH) > head.index(NIMBLE_RESEARCH)  # the settings name them the other way round
    names = ["vendor keys", "judge", "judge keys", "suite", "questions", "text", "request", "prices", "max-usd"]
    assert {name: mark for name, (mark, _) in checks.items()} == dict.fromkeys(names, "ok")
    details = {"vendor keys": NIMBLE_RESEARCH, "judge keys": "VALAR_API_KEY", "suite": "forty-research"}
    details |= {"questions": "40", "max-usd": f"${can_cost}"}
    assert [name for name, part in details.items() if part not in checks[name][1]] == []
    assert made_up.outside.calls() == 0
    assert _files(repo.root) == files


@dataclass(frozen=True)
class Refused:
    """A dry run with a check that says NO, and what its detail has to name."""

    check: str
    names: Sequence[str]
    tool: Vertical = "search"
    settings: Mapping[str, Any] = field(default_factory=dict)
    prices: Mapping[str, float | None] = field(default_factory=dict)
    no_key: str | None = None
    differs: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    max_usd: str = "100"


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(Refused("judge keys", ["VALAR_API_KEY"], no_key="VALAR_API_KEY"), id="one a run could start with"),
        pytest.param(Refused("request", ["max_results"], differs={LOW: ("max_results",)}), id="today's request"),
        pytest.param(
            Refused("request", [TAVILY, "no key"], settings={"rivals": [TAVILY], "without_key": ("tavily",)}),
            id="no rival left, so no odds",
        ),
        pytest.param(
            Refused("prices", [YOU_RESEARCH], tool="research", prices={YOU_RESEARCH: None}), id="a cost nobody knows"
        ),
        pytest.param(Refused("max-usd", ["$7.20", "$7.19"], tool="research", max_usd="7.19"), id="a cent too little"),
        pytest.param(Refused("suite", ["no-such-suite"], settings={"suite": "no-such-suite"}), id="no such suite"),
    ],
)
def test_a_dry_run_with_a_check_that_says_no_prints_its_detail_and_exits_1(
    made_up: MadeUpApi,
    repo: RetrainRepo,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case: Refused,
) -> None:
    """120 answers at one cent for the vendor and five for the judge make $7.20."""
    repo.vendor_configs(case.prices)
    repo.settings(case.tool, **case.settings)
    made_up.sent_requests = FakeSent(differs=case.differs)
    monkeypatch.setattr(env, "run_env", lambda root: {name: key for name, key in ENV.items() if name != case.no_key})

    code = _retrain(repo, "--max-usd", case.max_usd, "--dry-run")

    said = capsys.readouterr().out
    checks = _checks(said)
    mark, detail = checks[case.check]
    assert (code, mark) == (1, "NO")
    assert [name for name in case.names if name not in detail] == []
    assert (checks["judge"][0], checks["text"][0]) == ("ok", "ok")
    assert "None" not in said


FIELDS = ("max_results", "search_depth")


@pytest.mark.parametrize(
    ("config", "without_key", "code_when_stopped"),
    [(TAVILY, (), 0), (TAVILY, ("tavily",), 0), (LOW, (), 1)],
    ids=["a rival", "a rival that is left out anyway", "today's choice"],
)
def test_a_request_that_differs_is_shown_with_its_fields_and_what_that_does(
    made_up: MadeUpApi,
    repo: RetrainRepo,
    capsys: pytest.CaptureFixture[str],
    config: str,
    without_key: tuple[str, ...],
    code_when_stopped: int,
) -> None:
    """The same config and fields each time, so only what it does can make two of them read differently. It is printed
    after the cap and before the odds."""

    def dry_run(sent: FakeSent, *may_differ: str) -> tuple[int, list[str]]:
        repo.settings(may_differ=list(may_differ), without_key=without_key)
        made_up.sent_requests = sent
        code = _retrain(repo, "--max-usd", "45.25", "--dry-run")
        head = _before_the_checks(capsys.readouterr().out)
        _, cap, after_the_cap = head.partition("$45.25")
        assert cap, head
        return code, A_SHARE.split(after_the_cap)[0].splitlines()

    _, alike = dry_run(FakeSent())
    runs = {
        "stops it": dry_run(FakeSent(differs={config: FIELDS})),
        "allowed": dry_run(FakeSent(differs={config: FIELDS}), *FIELDS),
        "only the direct tool": dry_run(FakeSent(direct_differs={config: FIELDS})),
        "one of two allowed": dry_run(FakeSent(differs={config: FIELDS}), FIELDS[0]),
    }

    shown = {name: "\n".join(line for line in lines if line not in alike) for name, (_, lines) in runs.items()}
    assert [part for name in shown for part in (config, *FIELDS) if part not in shown[name]] == []
    assert len({shown[name] for name in ("stops it", "allowed", "only the direct tool")}) == 3, shown
    assert shown["one of two allowed"] not in (shown["allowed"], shown["only the direct tool"])
    codes = {name: code for name, (code, _) in runs.items()}
    stopped = {"stops it": code_when_stopped, "one of two allowed": code_when_stopped}
    assert codes == {**stopped, "allowed": 0, "only the direct tool": 0}


@pytest.mark.parametrize(
    ("score_spread", "most_likely", "at_least"),
    [
        (0.5, [KEEP_TODAYS, CANDIDATE, CANDIDATE, KEEP_TODAYS], [93, 99, 99, 99]),
        (30.0, [NOT_SHOWN, NOT_SHOWN, NOT_SHOWN, NOT_SHOWN], [70, 70, 70, 70]),
    ],
    ids=["scores that hardly spread", "scores that hide a gain"],
)
def test_the_odds_are_one_line_per_case_in_percent(
    made_up: MadeUpApi,
    repo: RetrainRepo,
    capsys: pytest.CaptureFixture[str],
    score_spread: float,
    most_likely: list[str],
    at_least: list[float],
) -> None:
    """A point on a whole answer is worth a test, and half the answers use the tool: 2 points a call, and twice that
    is 4."""
    repo.settings(score_spread=score_spread)

    assert _retrain(repo, "--max-usd", "100", "--dry-run") == 0

    lines = _before_the_checks(capsys.readouterr().out).splitlines()
    odds = [(line, [float(share) for share in A_SHARE.findall(line)]) for line in lines if A_SHARE.search(line)]
    assert [len(shares) for _, shares in odds] == [3, 3, 3, 3], lines
    named = next((line for line in lines if all(result in line for result in RESULTS)), None)  # the odds, or a heading
    assert named is not None, lines
    columns = sorted(RESULTS, key=named.index)
    for (line, shares), result, least in zip(odds, most_likely, at_least, strict=True):
        assert sum(shares) == pytest.approx(100, abs=1.5), line
        assert max(shares) >= least and columns[shares.index(max(shares))] == result, line
    assert 0 < odds[0][1][columns.index(CANDIDATE)] <= 7  # equal providers: about 1 - lead, or less
    cases = [("equal",), ("2 points", "better"), ("4 points", "better"), ("4 points", "worse")]
    for (line, _), case in zip(odds, cases, strict=True):
        assert [part for part in case if part not in line] == [], line


@dataclass(frozen=True)
class Ends:
    """How a run ends on these answers, and what it has to say."""

    result: str
    made: Mapping[str, Made]
    words: Mapping[str, str]
    says: Sequence[str]
    spent: str
    table: Mapping[str, Numbers] = field(default_factory=lambda: LOW_IS_TODAYS)
    without_key: tuple[str, ...] = ()


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            Ends(
                CANDIDATE,
                made={
                    LOW: Made(points=60, usd=0.006, seconds=0.6),
                    TAVILY: Made(points=40, luck=3, usd=0.008),
                    HIGH: Made(points=80, luck=3, usd=0.008, seconds=1.1),
                },
                words={HIGH: "TEST", TAVILY: "OUT"},
                says=["+20.0 points a call", "-20.0 points a call", "PASSES"],
                spent="3.52",
            ),
            id="candidate",
        ),
        pytest.param(
            Ends(
                KEEP_TODAYS,
                made={LOW: TODAYS, HIGH: FAR_BELOW},
                words={HIGH: "OUT", TAVILY: "NO"},
                says=["-20.0 points a call", "no key"],
                spent="0.72",
                without_key=("tavily",),
            ),
            id="keep today's, with a rival that wasn't asked",
        ),
        pytest.param(
            Ends(
                NOT_SHOWN,
                made={LOW: TODAYS, HIGH: Made(points=60.5, luck=15)},
                words={HIGH: "NO"},
                says=["+0.5 points a call"],
                spent="2.88",
            ),
            id="not shown",
        ),
        pytest.param(
            Ends(
                NOT_SHOWN,
                made={HIGH: Made(points=60, usd=0.010, seconds=0.9), TAVILY: Made(80, luck=3, usd=0.006, seconds=1.2)},
                words={TAVILY: "TEST"},
                says=["+20.0 points a call", "FAILS"],
                spent="3.12",
                table=HIGH_IS_TODAYS,
            ),
            id="not shown, as the winner's table fails",
        ),
    ],
)
def test_a_finished_run_prints_its_result_first_then_every_rivals_word_and_exits_0(
    made_up: MadeUpApi, repo: RetrainRepo, capsys: pytest.CaptureFixture[str], case: Ends
) -> None:
    """Writing an answer costs 0.1 cent and judging it 3. For the candidate every fourth question costs 0.4 cents and
    takes 8 seconds more, so its new costs are means and its times medians, and the day changes after the first look."""
    ends_in_a_candidate = case.result == CANDIDATE
    repo.settings(suite="forty", table=case.table, rivals=list(case.words), without_key=case.without_key)
    made_up.outside = MadeOutside(made=case.made)
    if ends_in_a_candidate:
        made_up.outside = MadeOutside(made=case.made, rare_usd=0.004, rare_seconds=8.0, next_day_after=30)

    code = _retrain(repo, "--max-usd", "100")

    said = capsys.readouterr().out
    assert code == 0
    assert said.startswith(case.result), said
    for rival, word in case.words.items():
        assert re.search(rf"^\s*{word}: {re.escape(rival)}\b", said, re.MULTILINE), (rival, said)
    assert [part for part in case.says if part not in said] == []
    assert "web-evals-v1.0@1.0.0" in said and re.search(_usd(case.spent), said), said
    assert ("retrain-out/candidate" in said) == ends_in_a_candidate
    if ends_in_a_candidate:
        for name, usd, seconds in ((LOW, "0.007", "0.6"), (HIGH, "0.009", "1.1")):
            measured = [
                line for line in said.splitlines() if name in line and "2026-11-24" in line and "2026-11-25" in line
            ]
            assert len(measured) == 1, (name, said)
            assert re.search(rf"\${re.escape(usd)}0*(?!\d)", measured[0]), measured
            assert re.search(rf"(?<![\d.]){re.escape(seconds)}0* ?s", measured[0]), measured


def _missing(number: int, what: str) -> str:
    """Finds "3 answers", "3 planned answers" and "answers missing: 3"."""
    return rf"\b{number}( [a-z]+)? {what}s?\b|\b{what}s?\b[a-z ]*: {number}\b"


@dataclass(frozen=True)
class Unfinished:
    """What goes wrong in a run, and what it has to say of it."""

    says: Sequence[str]
    rivals: Sequence[str] = (TAVILY, HIGH)
    vendor_usd: float = 0.005
    max_usd: str = "100"
    not_answered: Sequence[tuple[str, int]] = ()  # by config and question number
    not_scored: Sequence[tuple[str, int]] = ()


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            Unfinished(["stopped:", "max-usd"], rivals=[HIGH], vendor_usd=0.30, max_usd="5"),
            id="its cap stopped it in the first look",
        ),
        pytest.param(
            Unfinished([_missing(2, "score")], not_scored=[(LOW, 12), (HIGH, 24)]), id="two scores of the first look"
        ),
        pytest.param(
            Unfinished(
                [_missing(3, "answer"), _missing(1, "score")],
                not_answered=[(LOW, 33), (HIGH, 33), (HIGH, 29)],
                not_scored=[(LOW, 20)],
            ),
            id="three answers and a score after a rival was dropped",
        ),
    ],
)
def test_an_unfinished_run_prints_why_and_how_to_go_on_and_no_word_and_exits_1(
    made_up: MadeUpApi, repo: RetrainRepo, capsys: pytest.CaptureFixture[str], case: Unfinished
) -> None:
    """On the first look TAVILY is far behind and HIGH far ahead. A call's price on paper is a tenth of a cent, so the
    cap of $5 is above the estimate and below what the calls really cost."""
    repo.vendor_configs(dict.fromkeys((LOW, TAVILY, HIGH), 0.001))
    repo.settings(suite="forty", judge_usd_per_answer=0.03, rivals=list(case.rivals))
    points = {LOW: TODAYS, TAVILY: FAR_BELOW, HIGH: FAR_ABOVE}
    outside = MadeOutside(made={name: replace(one, usd=case.vendor_usd) for name, one in points.items()})
    outside.router = FailingRouter(made=outside.made, fails=dict.fromkeys(case.not_answered, OUR_FAILURE))
    outside.judge.raises.update({made_answer(name, number): "the judge broke" for name, number in case.not_scored})
    made_up.outside = outside

    code = _retrain(repo, "--max-usd", case.max_usd)

    printed = capsys.readouterr()
    assert code == 1
    assert outside.asked(LOW)
    assert [part for part in [*case.says, "same command"] if not re.search(part, printed.out, re.IGNORECASE)] == []
    assert A_WORD.search(printed.out + printed.err) is None
    assert [line for line in printed.out.splitlines() if line.startswith(RESULTS)] == []


def test_settings_that_cannot_be_read_and_a_missing_cap_exit_2_and_say_so_on_stderr(
    made_up: MadeUpApi, repo: RetrainRepo, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = repo.settings().parent
    good = (folder / "retrain.toml").read_text()
    (folder / "not-toml.toml").write_text(good + "tool = \n")
    (folder / "unknown-field.toml").write_text(good + 'colour = "blue"\n')
    (folder / "no-rule.toml").write_text(good.replace('"rule.toml"', '"gone.toml"'))
    cap = ("--max-usd", "100")
    refused = {
        "nowhere.toml": (["--settings", "settings/nowhere.toml", *cap], ["nowhere.toml"]),
        "not TOML": (["--settings", "settings/not-toml.toml", *cap], ["not-toml.toml"]),
        "an unknown field": (["--settings", "settings/unknown-field.toml", *cap], ["unknown-field.toml", "colour"]),
        "no rule": (["--settings", "settings/no-rule.toml", *cap], ["gone.toml"]),
        "no cap": (["--settings", "settings/retrain.toml"], ["max-usd"]),
    }

    for what, (flags, named) in refused.items():
        for mode in ([], ["--dry-run"]):
            code = cli.run([*COMMAND, "--out", "retrain-out", *flags, *mode], root=repo.root)
            said = capsys.readouterr().err
            assert code == 2, (what, mode)
            assert [name for name in named if name not in said] == [], (what, mode, said)
    assert made_up.outside.calls() == 0


@pytest.mark.parametrize(
    ("flags", "suite", "judge_fails", "code", "shown"),
    [
        (["--dry-run"], "forty", False, 0, r"ok\s+suite"),
        (["--dry-run"], "misnamed", False, 1, r"NO\s+suite"),
        ([], "forty", False, 0, "^candidate"),
        ([], "forty", True, 1, "same command"),
    ],
    ids=[
        "a dry run",
        "a dry run of a suite with a question under a wrong field name",
        "a run",
        "a run whose judge quotes the answer and a key as it fails",
    ],
)
def test_no_key_no_question_and_no_answer_is_printed(
    made_up: MadeUpApi,
    repo: RetrainRepo,
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
    suite: str,
    judge_fails: bool,
    code: int,
    shown: str,
) -> None:
    *sound, last = rows([question(n) for n in range(40)], label="misnamed")
    last["question"] = last.pop("query")
    repo.suite("misnamed", [*sound, last])
    outside, answer = MadeOutside(made={LOW: TODAYS, TAVILY: FAR_BELOW, HIGH: FAR_ABOVE}), made_answer(LOW, 12)
    if judge_fails:
        outside.judge.raises[answer] = f"401 for key {ENV['VALAR_API_KEY']} on {answer}"
    repo.settings(suite=suite)
    made_up.outside = outside

    ended = _retrain(repo, "--max-usd", "100", *flags)

    printed = capsys.readouterr()
    assert ended == code
    assert re.search(shown, printed.out, re.MULTILINE | re.IGNORECASE), printed.out
    everything = printed.out + printed.err
    assert [name for name, key in ENV.items() if key in everything] == []
    assert [text for text in ("made-up question", "https://e.com/1") if text in everything] == []
