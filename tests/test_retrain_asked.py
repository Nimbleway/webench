"""Who `webench router retrain providers` asks on a made-up repo, which checks stop it before a call, and what it says
of the new costs and of its winner. Every question, job, score, price, time and row here is invented."""

import json
import re
import shutil
from collections.abc import Callable, Collection, Mapping
from pathlib import Path
from typing import Any

import pytest
import webrouter_data_driven

from tests.retrain_fakes import (
    ENV,
    HIGH,
    HIGH_IS_TODAYS,
    LOW,
    LOW_IS_TODAYS,
    NIMBLE,
    NIMBLE_RESEARCH,
    NOT_IN_THE_TABLE,
    RESEARCH_TABLE,
    RESEARCH_TODAY,
    TAVILY,
    YOU_RESEARCH,
    FakeSent,
    Made,
    MadeOutside,
    Numbers,
    Outside,
    RetrainRepo,
    make_repo,
    name_first,
    question,
    rows,
)
from tests.test_retrain_cli import FOLDERS, MadeUpApi, _assert_in_order, _checks, _number
from tests.test_retrain_cli import _retrain as _command
from tests.test_retrain_folder import (
    ALL,
    TODAYS_IS_TAVILY,
    OtherEvidence,
    _busy,
    _files,
    _files_but_locks,
    _params_of,
    _replace,
    _result,
    _words,
)
from tests.test_sent_requests import _config, _row, _table
from webench import api
from webench.api.router_retrain import finished_retrain, plan_retrain_providers, retrain_providers
from webench.cli import __main__ as cli
from webench.cli import commands
from webench.cli import env as cli_env
from webench.errors import NotARunFolder, RequestCheckFailed, RetrainNotReady
from webench.models import Vertical
from webench.router.pick_grid import WholeLine

TODAYS, TIE = Made(points=60), Made(points=60.5, luck=15)
FAR_ABOVE, ABOVE, FAR_BELOW = Made(points=80, luck=3), Made(points=75, luck=3), Made(points=40, luck=3)
YOU_MEDIUM = "you.research@medium"
JUDGE_KEYS = {"VALAR_API_KEY", "NIMBLE_API_KEY", "EXA_API_KEY", "PARALLEL_API_KEY"}


@pytest.fixture
def repo(tmp_path: Path) -> RetrainRepo:
    """Its suite `forty` holds just the 40 planned questions, half of them odd."""
    made_up = make_repo(tmp_path)
    made_up.suite("forty", rows([question(n) for n in ALL], label="test"))
    return made_up


def _request(repo: RetrainRepo, settings: Path) -> api.RetrainProvidersRequest:
    return api.RetrainProvidersRequest(settings=settings, out=repo.out, max_usd=100.0)


def _plan(
    repo: RetrainRepo,
    settings: Path,
    *,
    sent: FakeSent | None = None,
    env: Mapping[str, str] = ENV,
    outside: Outside | None = None,
) -> api.RetrainPlan:
    runtime = (outside or OtherEvidence()).runtime()
    return plan_retrain_providers(repo.root, _request(repo, settings), env, runtime, sent=sent or FakeSent())


def _retrain(
    repo: RetrainRepo, settings: Path, outside: Outside, *, sent: FakeSent | None = None, env: Mapping[str, str] = ENV
) -> api.RetrainOutcome:
    return retrain_providers(repo.root, _request(repo, settings), env, outside.runtime(), sent=sent or FakeSent())


def _no(plan: api.RetrainPlan) -> dict[str, str]:
    """The detail of each check that says NO."""
    assert plan.checks
    return {check.name: check.detail for check in plan.checks if not check.ok}


def _named(text: str, *names: str) -> set[str]:
    return {name for name in names if name in text}


def _why(outcome: api.RetrainOutcome, rival: str) -> str:
    """What the result says of ``rival``."""
    (one,) = [verdict for verdict in _result(outcome).rivals if verdict.rival == rival]
    return one.why


# Job-shaped questions. Parallel and Nimble take a question with instructions, a task and a schema as a job; You.com
# doesn't.

YOU_IS_TODAYS: Mapping[str, Numbers] = {
    YOU_RESEARCH: (0.62, 0.005, 20.0),
    RESEARCH_TODAY: (0.50, 0.012, 25.0),
    NIMBLE_RESEARCH: (0.51, 0.025, 30.0),
    YOU_MEDIUM: (0.52, 0.050, 40.0),
}
FORTIETH, FORTY_FIRST = 29, 33  # the last two of question(0) to question(40) by sha256, which is the asking order


def _with_jobs(repo: RetrainRepo, questions: int, jobs: Collection[int]) -> str:
    """A research suite of question(0) to question(``questions`` - 1), those numbered in ``jobs`` shaped as jobs."""
    asked: list[dict[str, Any]] = [*rows([question(n) for n in range(questions)], label="work", tool="research")]
    for number in jobs:
        asked[number] |= {
            "instructions": "Made-up instructions.",
            "task": "A made-up task.",
            "output_schema": {"type": "object", "properties": {"name": {"type": "string"}}},
        }
    return repo.suite("work", asked)


@pytest.mark.parametrize(
    ("table", "rivals", "questions", "jobs", "how_many", "takers"),
    [
        (RESEARCH_TABLE, [YOU_RESEARCH], 41, [FORTIETH], 1, {RESEARCH_TODAY}),
        (YOU_IS_TODAYS, [YOU_MEDIUM, NIMBLE_RESEARCH], 40, [12, 20, FORTIETH], 3, {NIMBLE_RESEARCH}),
        (RESEARCH_TABLE, [YOU_RESEARCH, NIMBLE_RESEARCH], 40, [2, 9], 2, {RESEARCH_TODAY, NIMBLE_RESEARCH}),
    ],
    ids=["today's choice, on the last planned question", "a rival", "both"],
)
def test_questions_that_would_go_to_an_asked_config_as_a_job_stop_the_run_before_any_call(
    repo: RetrainRepo,
    table: Mapping[str, Numbers],
    rivals: list[str],
    questions: int,
    jobs: list[int],
    how_many: int,
    takers: set[str],
) -> None:
    settings = repo.settings("research", table=table, rivals=rivals, suite=_with_jobs(repo, questions, jobs))
    outside = MadeOutside(made=dict.fromkeys(table, TODAYS))

    refusals = _no(_plan(repo, settings))

    assert set(refusals) == {"questions"}
    assert re.search(_number(how_many), refusals["questions"]), refusals
    assert _named(refusals["questions"], *table) == takers
    with pytest.raises(RetrainNotReady, match="questions"):
        _retrain(repo, settings, outside)
    assert outside.calls() == 0


@pytest.mark.parametrize(
    ("table", "rivals", "without_key", "differs", "questions", "jobs"),
    [
        (YOU_IS_TODAYS, [YOU_MEDIUM], (), {}, 40, [12, 20]),
        (YOU_IS_TODAYS, [YOU_MEDIUM, NIMBLE_RESEARCH], ("nimble",), {}, 40, [12, 20]),
        (YOU_IS_TODAYS, [YOU_MEDIUM, NIMBLE_RESEARCH], (), {NIMBLE_RESEARCH: ("effort",)}, 40, [12, 20]),
        (RESEARCH_TABLE, [YOU_RESEARCH, NIMBLE_RESEARCH], (), {}, 41, [FORTY_FIRST]),
    ],
    ids=[
        "no asked vendor takes jobs",
        "only a rival without a key does",
        "only a rival with another request does",
        "a question beyond the planned ones",
    ],
)
def test_a_job_that_is_sent_to_nobody_as_a_job_stops_nothing(
    repo: RetrainRepo,
    table: Mapping[str, Numbers],
    rivals: list[str],
    without_key: tuple[str, ...],
    differs: Mapping[str, tuple[str, ...]],
    questions: int,
    jobs: list[int],
) -> None:
    suite = _with_jobs(repo, questions, jobs)
    settings = repo.settings("research", table=table, rivals=rivals, without_key=without_key, suite=suite)

    plan = _plan(repo, settings, sent=FakeSent(differs=differs))

    assert (_no(plan), plan.questions) == ({}, 40)


# Who checks the facts, and with which keys. The judge's evidence vendors are Nimble, Exa and Parallel.


@pytest.mark.parametrize(
    ("tool", "changes"),
    [
        ("search", {"rivals": [TAVILY], "exclude_evidence": ["nimble", "parallel"]}),
        ("search", {"rivals": [TAVILY, HIGH], "exclude_evidence": ["parallel", "nimble"]}),
        ("search", {"table": TODAYS_IS_TAVILY, "rivals": [HIGH], "exclude_evidence": ["nimble", "parallel"]}),
        ("research", {"exclude_evidence": ["exa", "parallel"]}),
    ],
    ids=["today's choice", "today's choice and a rival", "a rival", "a rival, in research"],
)
def test_a_config_that_only_its_own_vendor_could_check_stops_the_run_before_any_call(
    repo: RetrainRepo, tool: Vertical, changes: Mapping[str, Any]
) -> None:
    settings = repo.settings(tool, **changes)
    outside = OtherEvidence(made=dict.fromkeys([*LOW_IS_TODAYS, *RESEARCH_TABLE], TODAYS))

    refusals = _no(_plan(repo, settings))

    assert set(refusals) == {"evidence"}
    with pytest.raises(RetrainNotReady, match="evidence"):
        _retrain(repo, settings, outside)
    assert outside.calls() == 0


BRAVE_BESIDE: Mapping[str, Numbers] = {**TODAYS_IS_TAVILY, NOT_IN_THE_TABLE: (0.58, 0.007, 0.7)}


@pytest.mark.parametrize(
    "changes",
    [
        {"rivals": [TAVILY], "exclude_evidence": ["nimble"]},
        {"rivals": [TAVILY], "exclude_evidence": ["parallel"]},
        {
            "table": BRAVE_BESIDE,
            "rivals": [HIGH, NOT_IN_THE_TABLE],
            "without_key": ("exa",),
            "exclude_evidence": ["nimble", "parallel"],
        },
    ],
    ids=["Parallel is left", "Nimble is left", "the only config of the last vendor isn't asked"],
)
def test_one_vendor_that_can_check_every_asked_config_is_enough(repo: RetrainRepo, changes: Mapping[str, Any]) -> None:
    assert _no(_plan(repo, repo.settings(**changes))) == {}


@pytest.mark.parametrize(
    ("excluded", "unset", "missing"),
    [
        (["nimble"], {"NIMBLE_API_KEY"}, set()),
        (["nimble", "parallel"], {"NIMBLE_API_KEY", "PARALLEL_API_KEY"}, set()),
        (["nimble"], {"NIMBLE_API_KEY", "PARALLEL_API_KEY"}, {"PARALLEL_API_KEY"}),
        (["nimble", "parallel"], {"NIMBLE_API_KEY", "EXA_API_KEY"}, {"EXA_API_KEY"}),
        (["nimble"], {"VALAR_API_KEY"}, {"VALAR_API_KEY"}),
        ([], {"NIMBLE_API_KEY"}, {"NIMBLE_API_KEY"}),
    ],
    ids=[
        "an excluded vendor's",
        "two excluded vendors'",
        "one excluded and one that is left",
        "the only vendor that is left",
        "the judge's own",
        "nobody is excluded",
    ],
)
def test_only_the_judges_own_key_and_those_of_the_evidence_vendors_left_are_needed(
    repo: RetrainRepo, excluded: list[str], unset: set[str], missing: set[str]
) -> None:
    """Neither Tavily nor Brave is one of the judge's vendors, so nothing else here needs the judge's keys."""
    table = {TAVILY: LOW_IS_TODAYS[LOW], NOT_IN_THE_TABLE: LOW_IS_TODAYS[TAVILY]}
    settings = repo.settings(table=table, rivals=[NOT_IN_THE_TABLE], exclude_evidence=excluded)

    refusals = _no(_plan(repo, settings, env={name: key for name, key in ENV.items() if name not in unset}))

    assert set(refusals) == ({"judge keys"} if missing else set())
    assert _named(refusals.get("judge keys", ""), *unset) == missing


def test_a_run_needs_no_key_of_an_excluded_vendor(repo: RetrainRepo) -> None:
    settings = repo.settings(suite="forty", rivals=[TAVILY], exclude_evidence=["nimble"])
    outside = OtherEvidence(made={LOW: TODAYS, TAVILY: FAR_BELOW})

    outcome = _retrain(repo, settings, outside, env={name: key for name, key in ENV.items() if "NIMBLE" not in name})

    assert _words(outcome) == {TAVILY: "OUT"}


class FinishedApi(MadeUpApi):
    """Its dry run first asks for the recorded result, with the same made-up judge."""

    def finished_retrain(self, root: Path, request: Any, env: Any, **given: Any) -> Any:
        return api.finished_retrain(root, request, env, self.outside.runtime(), **given)


@pytest.fixture
def made_up(monkeypatch: pytest.MonkeyPatch) -> FinishedApi:
    made = FinishedApi()
    monkeypatch.setattr(commands, "real_api", made)
    monkeypatch.setattr(cli_env, "run_env", lambda root: dict(ENV))  # never the developer's own key files
    return made


@pytest.mark.parametrize("key", sorted(JUDGE_KEYS))
def test_the_dry_run_of_webench_run_still_asks_for_every_judge_key(
    made_up: FinishedApi,
    repo: RetrainRepo,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    key: str,
) -> None:
    repo.settings(exclude_evidence=["nimble"])
    command = ["run", "search", "--suite", "forty", "--vendor-configs", TAVILY, "--dry-run"]
    monkeypatch.setattr(cli_env, "run_env", lambda root: {name: value for name, value in ENV.items() if name != key})

    cli.run(command, root=repo.root)

    mark, detail = _checks(capsys.readouterr().out)["judge keys"]
    assert (mark, _named(detail, *JUDGE_KEYS)) == ("NO", {key})


# An --out that is a file.

BY_HAND = b'{"made": "by hand"}\n'
Start = Callable[[Path, api.RetrainProvidersRequest, Mapping[str, str], api.Runtime], object]


@pytest.mark.parametrize(
    "start", [plan_retrain_providers, finished_retrain, retrain_providers], ids=["the plan", "the result", "the run"]
)
def test_an_out_that_is_a_file_is_refused_before_anything_is_written_or_asked(repo: RetrainRepo, start: Start) -> None:
    settings, outside = repo.settings(suite="forty"), MadeOutside(made=dict.fromkeys((LOW, TAVILY, HIGH), TODAYS))
    repo.out.write_bytes(BY_HAND)
    before = _files(repo.root)

    with pytest.raises(NotARunFolder, match=re.escape(repo.out.name)):
        start(repo.root, _request(repo, settings), ENV, outside.runtime())

    assert outside.calls() == 0
    assert _files(repo.root) == before


@pytest.mark.parametrize("mode", [["--dry-run"], []], ids=["a dry run", "a run"])
def test_the_command_exits_2_on_an_out_that_is_a_file(
    made_up: FinishedApi, repo: RetrainRepo, capsys: pytest.CaptureFixture[str], mode: list[str]
) -> None:
    repo.settings(suite="forty")
    made_up.outside = MadeOutside(made=dict.fromkeys((LOW, TAVILY, HIGH), TODAYS))
    repo.out.write_bytes(BY_HAND)
    before = _files(repo.root)

    code = _command(repo, "--max-usd", "100", *mode)

    said = capsys.readouterr().err
    assert code == 2
    assert FOLDERS[-1] in said and "Traceback" not in said
    assert made_up.outside.calls() == 0
    assert _files(repo.root) == before


# The request check, on a WebRouter of another make: its process reads the package from the folder it is started in.


def _other_router(folder: Path, monkeypatch: pytest.MonkeyPatch, file: str, more: str) -> None:
    """From now on the check runs a copy of the installed router with ``more`` at the end of its ``file``."""
    package = folder / "webrouter_data_driven"
    shutil.copytree(Path(webrouter_data_driven.__file__).parent, package, ignore=shutil.ignore_patterns("__pycache__"))
    with (package / file).open("a") as code:
        code.write(more)
    monkeypatch.chdir(folder)


IGNORES_THE_NAME = """

_that_follows_it = tier_rows


def tier_rows(req, rows, prefer, first=None):
    return _that_follows_it(req, rows, prefer)
"""
RESEARCH_CONFIGS = ("nimble.research@medium", "parallel.research@medium", "perplexity.research@low")


@pytest.mark.parametrize("own_pick", RESEARCH_CONFIGS[1:])
def test_a_router_that_ignores_the_named_first_choice_shows_in_url_for_all_but_the_tables_own_pick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, own_pick: str
) -> None:
    """One table and the same configs for both routers. The better of its rows is what either picks when none is
    named."""
    measured = [
        _row(name, effort=name.split("@")[1], quality=0.9 if name == own_pick else 0.4) for name in RESEARCH_CONFIGS
    ]
    table = _table(tmp_path / "table.json", *measured)
    configs = [_config(name) for name in RESEARCH_CONFIGS]

    follows = api.sent_requests(configs, table, "research")
    _other_router(tmp_path / "ignores", monkeypatch, "lines.py", IGNORES_THE_NAME)
    ignores = api.sent_requests(configs, table, "research")

    assert [(one.vendor_config, one.differs) for one in follows] == [(name, ()) for name in RESEARCH_CONFIGS]
    assert [one.vendor_config for one in ignores] == list(RESEARCH_CONFIGS)
    assert {one.vendor_config for one in ignores if "url" in one.differs} == set(RESEARCH_CONFIGS) - {own_pick}
    assert [one.differs for one in ignores if one.vendor_config == own_pick] == [()]


def test_the_installed_table_is_read_whole_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Five providers, and a router that ignores the name reaches one of them at most."""
    names = [f"{vendor}.research@medium" for vendor in ("nimble", "parallel", "perplexity", "you", "linkup")]
    _other_router(tmp_path / "ignores", monkeypatch, "lines.py", IGNORES_THE_NAME)

    sent = api.sent_requests([_config(name) for name in names], None, "research")

    assert [one.vendor_config for one in sent] == names
    assert len([one for one in sent if "url" in one.differs]) >= 4


def test_a_request_check_that_takes_longer_than_its_limit_is_a_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The router takes 8 seconds to load and is the installed one otherwise, so without a limit the check would end
    well."""
    _other_router(tmp_path / "slow", monkeypatch, "__init__.py", "\n\nimport time\n\ntime.sleep(8)\n")
    monkeypatch.setattr("webench.router.sent_requests.TIMEOUT_S", 1.0)

    with pytest.raises(RequestCheckFailed):
        api.sent_requests([_config("parallel.research@medium")], None, "research")


# Who is asked.


def _more_effort(repo: RetrainRepo, _: MadeOutside) -> None:
    """Asks TAVILY for an effort, which its backend doesn't have."""
    path = repo.root / "vendor_configs.toml"
    head, found, rest = path.read_text().partition('vendor = "tavily"\ntool = "search"\n')
    assert found and 'search_depth = "fast"' in rest
    path.write_text(head + found + rest.replace('search_depth = "fast"', 'search_depth = "fast", effort = "high"', 1))


@pytest.mark.parametrize(
    ("change", "reason"),
    [(_params_of(TAVILY), "max_results"), (_more_effort, "mode")],
    ids=["another number of results", "an effort its backend doesn't have"],
)
def test_a_rival_whose_params_no_mode_sends_is_left_out_before_any_call_and_the_others_are_asked(
    repo: RetrainRepo, change: Callable[[RetrainRepo, MadeOutside], None], reason: str
) -> None:
    """The request check finds no difference, and the rival's vendor has a backend and a key. It would win if it were
    asked."""
    settings = repo.settings(suite="forty", rivals=[TAVILY, HIGH])
    outside = MadeOutside(made={LOW: TODAYS, TAVILY: FAR_ABOVE, HIGH: ABOVE})
    change(repo, outside)

    plan = _plan(repo, settings)

    assert (plan.today, plan.rivals, set(plan.left_out), _no(plan)) == (LOW, (HIGH,), {TAVILY}, {})
    assert reason in plan.left_out[TAVILY]
    assert (plan.calls_first_look, plan.calls_at_most) == (20, 80)

    outcome = _retrain(repo, settings, outside)

    assert {params["provider"] for _, _, params in outside.router.calls} == {"exa"}
    assert (outside.asked(LOW), outside.asked(HIGH)) == (ALL, ALL)
    assert (_result(outcome).result, _result(outcome).first) == ("candidate", HIGH)
    assert _words(outcome) == {HIGH: "TEST", TAVILY: "NO"}
    assert reason in _why(outcome, TAVILY)


ANOTHER_NUMBER = FakeSent(differs={TAVILY: ("max_results",)})


@pytest.mark.parametrize(
    ("at_start", "now", "reason"),
    [
        (ANOTHER_NUMBER, FakeSent(), "max_results"),
        (ANOTHER_NUMBER, FakeSent(differs={TAVILY: ("search_depth",)}), "max_results"),
        (None, FakeSent(), "mode"),
    ],
    ids=["its request is fine now", "its request differs in another field now", "a mode sends its params now"],
)
def test_a_rival_left_out_at_the_start_stays_left_out_with_the_reason_it_had(
    repo: RetrainRepo, at_start: FakeSent | None, now: FakeSent, reason: str
) -> None:
    """The rival would win if it were asked, and the other one ties: that alone is what makes it `not shown`."""
    settings = repo.settings(suite="forty", rivals=[TAVILY, HIGH])
    made = {LOW: TODAYS, TAVILY: FAR_ABOVE, HIGH: TIE}
    first, second = _busy(made, [(LOW, 20)]), MadeOutside(made=made)
    configs = repo.root / "vendor_configs.toml"
    sendable = configs.read_text()
    if at_start is None:
        _more_effort(repo, first)
    started = _plan(repo, settings, sent=at_start)
    assert set(started.left_out) == {TAVILY} and reason in started.left_out[TAVILY]
    assert _retrain(repo, settings, first, sent=at_start).missing_answers == 1
    configs.write_text(sendable)

    plan = _plan(repo, settings, sent=now)

    assert (plan.rivals, plan.left_out, _no(plan)) == ((HIGH,), started.left_out, {})
    assert (plan.calls_first_look, plan.calls_at_most) == (0, 1)

    outcome = _retrain(repo, settings, second, sent=now)

    assert {name: second.asked(name) for name in made} == {LOW: [20], TAVILY: [], HIGH: []}
    assert _result(outcome).result == "not shown"
    assert _words(outcome) == {HIGH: "NO", TAVILY: "NO"}
    assert started.left_out[TAVILY] in _why(outcome, TAVILY)


@pytest.mark.parametrize(
    ("differs", "may_differ", "names"),
    [
        (HIGH, (), HIGH),
        (TAVILY, ("search_depth",), TAVILY),
        (LOW, (), "max_results"),
        (HIGH, ("max_results",), None),
        (LOW, ("max_results",), None),
    ],
    ids=[
        "a rival",
        "a rival, with another field allowed",
        "today's choice",
        "a rival, in a field that may differ",
        "today's choice, in a field that may differ",
    ],
)
def test_a_request_that_differs_only_on_resume_stops_the_run_unless_the_field_may_differ(
    repo: RetrainRepo, differs: str, may_differ: tuple[str, ...], names: str | None
) -> None:
    """Both rivals are far ahead, so both are asked everything. The installed WebRouter changed between the attempts."""
    settings = repo.settings(suite="forty", rivals=[TAVILY, HIGH], may_differ=list(may_differ))
    made = {LOW: TODAYS, TAVILY: ABOVE, HIGH: FAR_ABOVE}
    first, second = _busy(made, [(LOW, 20)]), MadeOutside(made=made)
    assert _retrain(repo, settings, first).missing_answers == 1
    now, before = FakeSent(differs={differs: ("max_results",)}), _files_but_locks(repo.out)

    plan = _plan(repo, settings, sent=now)

    assert (plan.rivals, plan.left_out) == ((TAVILY, HIGH), {})
    if names is None:
        assert _no(plan) == {}
        assert _words(_retrain(repo, settings, second, sent=now)) == {HIGH: "TEST", TAVILY: "TEST"}
        assert {name: second.asked(name) for name in made} == {LOW: [20], TAVILY: [], HIGH: []}
        return
    refusals = _no(plan)
    assert set(refusals) == {"request"}
    assert names in refusals["request"]
    assert _named(refusals["request"], TAVILY, HIGH) == {differs} - {LOW}
    with pytest.raises(RetrainNotReady, match="request"):
        _retrain(repo, settings, second, sent=now)
    assert second.calls() == 0
    assert _files_but_locks(repo.out) == before


def test_the_folder_records_each_rival_that_was_left_out_with_its_reason(repo: RetrainRepo) -> None:
    settings = repo.settings(suite="forty", rivals=[TAVILY, HIGH, NIMBLE], without_key=("nimble",))
    made = {LOW: TODAYS, HIGH: FAR_ABOVE}
    started = _plan(repo, settings, sent=ANOTHER_NUMBER)
    record = repo.out / "retrain.json"

    assert _retrain(repo, settings, _busy(made, [(LOW, 20)]), sent=ANOTHER_NUMBER).missing_answers == 1
    at_start = record.read_bytes()
    recorded = json.loads(at_start)["left_out"]

    assert recorded == started.left_out
    assert set(recorded) == {TAVILY, NIMBLE}
    assert "max_results" in recorded[TAVILY] and "key" in recorded[NIMBLE]

    assert _result(_retrain(repo, settings, MadeOutside(made=made))).result == "candidate"
    assert record.read_bytes() == at_start


@pytest.mark.parametrize(
    ("at_start", "words"),
    [(ANOTHER_NUMBER, {HIGH: "TEST", TAVILY: "NO"}), (FakeSent(), {HIGH: "NO", TAVILY: "OUT"})],
    ids=["one of two was left out", "one of two was dropped at the first look"],
)
def test_the_bar_for_a_lead_stays_that_of_the_rivals_the_run_was_started_with(
    repo: RetrainRepo, at_start: FakeSent, words: Mapping[str, str]
) -> None:
    """HIGH leads by 3 points give or take 13: in about 93% of the redraws. A lead needs 90% beside no other rival and
    95% beside one. On resume no request differs."""
    settings = repo.settings(suite="forty", rivals=[TAVILY, HIGH])
    _replace(repo.table.with_name("rule.toml"), "lead = 0.95", "lead = 0.90")
    made = {LOW: TODAYS, TAVILY: FAR_BELOW, HIGH: Made(points=63, luck=13)}
    first, second = _busy(made, [(LOW, 20)]), MadeOutside(made=made)
    assert _retrain(repo, settings, first, sent=at_start).missing_answers == 1

    outcome = _retrain(repo, settings, second)

    (leads,) = [one.size.leads for one in _result(outcome).rivals if one.rival == HIGH and one.size is not None]
    assert 0.90 < leads < 0.95
    assert _words(outcome) == words
    assert second.asked(TAVILY) == []


# What the new costs do. In every table below LOW or HIGH is today's choice and the other one, or TAVILY, wins.

Cell = tuple[str | None, float | None, float | None]  # a preference, a cost cap and a time limit
PLAIN: Cell = (None, None, None)
CHEAP: Cell = ("cheap", None, None)
UNDER_HALF_A_SECOND: Cell = (None, None, 0.5)


def _changed(line: WholeLine | None) -> dict[Cell, tuple[str, str]]:
    """What today's table and the new one pick, wherever that differs."""
    assert line is not None
    return {(one.prefer, one.cap_usd, one.limit_s): (one.old, one.new) for one in line.changed}


def _candidate_line(repo: RetrainRepo) -> WholeLine:
    """What `compare-providers` says of the saved table against today's."""
    (run,) = repo.out.glob("*/run.json")
    choice = api.compare_providers(
        api.CompareProvidersRequest(
            tool="search",
            run=run.parent,
            rule=repo.table.with_name("rule.toml"),
            previous=repo.table,
            candidate=repo.out / "candidate",
        )
    )
    assert choice.table is not None
    return choice.table.line


NEW_COSTS_TURN_THE_CHEAPEST: dict[str, Any] = {
    "table": {LOW: (0.63, 0.007, 0.9), HIGH: (0.50, 0.005, 0.4)},
    "made": {LOW: Made(points=60, usd=0.005, seconds=0.4), HIGH: Made(points=80, luck=3, usd=0.006, seconds=0.4)},
}
"""Today a caller who wants it cheap gets HIGH, and with the costs measured now LOW, which is 20 points worse."""


def test_the_line_from_today_includes_what_the_new_costs_alone_move_and_never_decides(repo: RetrainRepo) -> None:
    settings = repo.settings(suite="forty", table=NEW_COSTS_TURN_THE_CHEAPEST["table"], rivals=[HIGH])

    result = _result(_retrain(repo, settings, MadeOutside(made=NEW_COSTS_TURN_THE_CHEAPEST["made"])))

    assert (result.result, result.first) == ("candidate", HIGH)
    assert result.line is not None and result.line.word == "PASSES"
    assert _changed(result.line)[PLAIN] == (LOW, HIGH) and CHEAP not in _changed(result.line)
    assert result.line_from_today is not None and result.line_from_today.word == "FAILS"
    assert _changed(result.line_from_today)[PLAIN] == (LOW, HIGH)
    assert _changed(result.line_from_today)[CHEAP] == (HIGH, LOW)
    assert result.line_from_today == _candidate_line(repo)


@pytest.mark.parametrize(
    ("table", "first", "word", "under_half_a_second"),
    [
        (
            {HIGH: (0.63, 0.007, 0.9), LOW: (0.60, 0.005, 0.4), NIMBLE: (0.56, 0.004, 0.4)},
            {},
            "NO VERDICT",
            (LOW, NIMBLE),
        ),
        ({HIGH: (0.63, 0.007, 0.9), LOW: (0.50, 0.005, 0.4)}, {"search": LOW}, "PASSES", None),
    ],
    ids=["today's table names no first choice", "today's table names one it wouldn't pick by itself"],
)
def test_the_line_from_today_starts_from_the_choice_todays_table_names_if_any(
    repo: RetrainRepo,
    table: Mapping[str, Numbers],
    first: dict[str, str],
    word: str,
    under_half_a_second: tuple[str, str] | None,
) -> None:
    """The run measures the costs and times the table has. In the first table NIMBLE is what a caller without a name
    gets under half a second, before and after, and naming LOW there would change that."""
    settings = repo.settings(suite="forty", table=table, rivals=[HIGH])
    if first:
        name_first(repo, **first)
    made = {LOW: Made(points=60), HIGH: Made(points=80, luck=3, usd=0.007, seconds=0.9)}

    result = _result(_retrain(repo, settings, MadeOutside(made=made)))

    assert (result.today, result.result, result.first) == (LOW, "candidate", HIGH)
    assert result.line is not None and result.line.word == word
    assert _changed(result.line).get(UNDER_HALF_A_SECOND) == under_half_a_second
    assert result.line_from_today is not None and result.line_from_today.word == "PASSES"
    assert _changed(result.line_from_today)[PLAIN] == (LOW, HIGH)
    assert UNDER_HALF_A_SECOND not in _changed(result.line_from_today)
    assert result.line_from_today == _candidate_line(repo)


A_LIMIT_COSTS_MORE: dict[str, Any] = {
    "table": {HIGH: (0.63, 0.007, 0.9), TAVILY: (0.50, 0.008, 0.8)},
    "made": {HIGH: Made(points=60, usd=0.010, seconds=0.9), TAVILY: Made(points=80, luck=3, usd=0.006, seconds=1.2)},
}
"""TAVILY wins, but is slower than a second: a caller with that limit would then pay more than one with none."""


def test_the_line_from_today_is_there_when_the_deciding_line_fails(repo: RetrainRepo) -> None:
    settings = repo.settings(suite="forty", table=A_LIMIT_COSTS_MORE["table"], rivals=[TAVILY])

    result = _result(_retrain(repo, settings, MadeOutside(made=A_LIMIT_COSTS_MORE["made"])))

    assert (result.result, _changed(result.line)) == ("not shown", {PLAIN: (HIGH, TAVILY)})
    assert result.line is not None and result.line.word == "FAILS"
    assert _changed(result.line_from_today)[PLAIN] == (HIGH, TAVILY)
    assert _changed(result.line_from_today)[CHEAP] == (HIGH, TAVILY)


@pytest.mark.parametrize(("rival", "ends"), [(FAR_BELOW, "keep today's"), (TIE, "not shown")])
def test_there_is_no_line_from_today_when_no_rival_earned_a_table(repo: RetrainRepo, rival: Made, ends: str) -> None:
    settings = repo.settings(suite="forty", rivals=[HIGH])

    result = _result(_retrain(repo, settings, MadeOutside(made={LOW: TODAYS, HIGH: rival})))

    assert (result.result, result.line, result.line_from_today) == (ends, None, None)


MEASURED_NOW = r"\bcosts?\b.{0,40}\btimes?\b.{0,40}\bnow\b"
"""How the screen heads the line from today's table."""


def _said(made_up: FinishedApi, repo: RetrainRepo, capsys: pytest.CaptureFixture[str], case: Mapping[str, Any]) -> str:
    """What a finished run prints, with every line break and indent a single space."""
    (rival,) = [name for name in case["made"] if name != case.get("today", LOW)]
    repo.settings(suite="forty", table=case.get("table", LOW_IS_TODAYS), rivals=[rival])
    made_up.outside = MadeOutside(made=case["made"])
    assert _command(repo, "--max-usd", "100") == 0
    return " ".join(capsys.readouterr().out.split())


def test_the_screen_prints_the_line_from_today_after_the_deciding_one(
    made_up: FinishedApi, repo: RetrainRepo, capsys: pytest.CaptureFixture[str]
) -> None:
    said = _said(made_up, repo, capsys, NEW_COSTS_TURN_THE_CHEAPEST)

    assert said.startswith("candidate")
    _assert_in_order(said, r"\bPASSES\b", MEASURED_NOW, r"\bFAILS\b", re.escape(f"{HIGH} -> {LOW}"))


@pytest.mark.parametrize(
    ("case", "starts", "printed"),
    [
        ({**A_LIMIT_COSTS_MORE, "today": HIGH}, "not shown", True),
        ({"made": {LOW: TODAYS, HIGH: FAR_BELOW}}, "keep today's", False),
    ],
    ids=["the deciding line fails", "no rival earned a table"],
)
def test_the_screen_has_a_line_from_today_only_beside_a_deciding_one(
    made_up: FinishedApi,
    repo: RetrainRepo,
    capsys: pytest.CaptureFixture[str],
    case: Mapping[str, Any],
    starts: str,
    printed: bool,
) -> None:
    said = _said(made_up, repo, capsys, case)

    assert said.startswith(starts)
    assert (re.search(MEASURED_NOW, said, re.IGNORECASE) is not None) == printed, said


@pytest.mark.parametrize(
    ("case", "starts"),
    [
        ({"made": {LOW: TODAYS, HIGH: FAR_ABOVE}}, "candidate"),
        ({"made": {LOW: TODAYS, HIGH: FAR_BELOW}}, "keep today's"),
        ({"made": {LOW: TODAYS, HIGH: TIE}}, "not shown"),
        ({**A_LIMIT_COSTS_MORE, "today": HIGH}, "not shown"),
    ],
    ids=["candidate", "keep today's", "not shown", "not shown, with a winner whose table fails"],
)
def test_only_a_candidate_says_that_these_questions_picked_the_winner(
    made_up: FinishedApi, repo: RetrainRepo, capsys: pytest.CaptureFixture[str], case: Mapping[str, Any], starts: str
) -> None:
    said = _said(made_up, repo, capsys, case)

    assert said.startswith(starts)
    warns = [part in said for part in ("questions picked the winner", "questions nobody has seen")]
    assert warns == [starts == "candidate"] * 2, said


@pytest.mark.parametrize(
    ("table", "made", "word", "ends"),
    [
        (
            {HIGH: (0.63, 0.007, 0.9), LOW: (0.60, 0.005, 0.4), NIMBLE: (0.56, 0.004, 0.4)},
            {LOW: Made(points=60), HIGH: Made(points=80, luck=3, usd=0.007, seconds=0.9)},
            "NO VERDICT",
            "candidate",
        ),
        (HIGH_IS_TODAYS, A_LIMIT_COSTS_MORE["made"], "FAILS", "not shown"),
    ],
    ids=["no verdict, as the run doesn't hold a pick", "fails"],
)
def test_only_a_deciding_line_that_fails_stops_a_candidate(
    repo: RetrainRepo, table: Mapping[str, Numbers], made: Mapping[str, Made], word: str, ends: str
) -> None:
    (rival,) = made.keys() - {HIGH if table is HIGH_IS_TODAYS else LOW}
    settings = repo.settings(suite="forty", table=table, rivals=[rival])

    result = _result(_retrain(repo, settings, MadeOutside(made=made)))

    assert [(one.rival, one.word) for one in result.rivals] == [(rival, "TEST")]
    assert result.line is not None and (result.line.word, result.result) == (word, ends)
    saved = repo.out / "candidate" / "method_table.json"
    assert saved.exists() == (ends == "candidate")
    assert ends != "candidate" or json.loads(saved.read_text())["first"] == {"search": rival}
