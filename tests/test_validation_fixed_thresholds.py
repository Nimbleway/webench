"""The gate's thresholds are fixed for a candidate by its first run past the pilot: a limit moved after a result is
known is refused, so it can't turn a failed release into a passed one."""

import json
import re
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import T0, FakeClock
from tests.judge_fakes import FakeJudge
from tests.test_validation_commands import CAPS, SETTINGS, request, runtime_of
from tests.test_validation_release import with_gate
from tests.validation_fakes import FakeWorker, Workers, checkout, data_sets, git
from webench.agent.wire import Job
from webench.api import ValidateOutcome, ValidatePlan, plan_validation, validate
from webench.errors import (
    CorruptRecord,
    GateThresholdsChanged,
    ModelKeyMissing,
    ScorerNotConfigured,
    UnknownSchemaVersion,
    WebenchError,
)
from webench.models import AgentConfig
from webench.validation.commands import ValidationRuntime
from webench.validation.fixed_thresholds import FIXED_FILE, FixedThresholds, FixedThresholdsFile
from webench.validation.gate import GateResult
from webench.validation.thresholds import Thresholds

ONE_MODEL = ["gpt-6.1-sol"]  # three agent configs: base, candidate and alone
PAST_HALF = 15  # search questions: the pilot asks 2 of them, half 13, full all
NAMES = (
    "min_answered",
    "min_judged",
    "max_web_spend_of_budget",
    "pilot_min_diff",
    "min_lift",
    "max_quality_loss",
    "max_cost_rise",
    "max_time_rise",
    "min_questions",
    "min_group_questions",
)


def make_repo(path: Path, questions: int = PAST_HALF) -> Path:
    """A repo root with ``questions`` search questions, the agent settings, a release file with no gate table, and a
    WebRouter checkout for the candidate."""
    rows = [
        {"id": f"s{n}", "tool": "search", "query": f"who is {n}?", "split": "test"} for n in range(1, questions + 1)
    ]
    data_sets(path, rows)
    (path / "agent_configs.toml").write_text(SETTINGS)
    set_gate(path, None)
    checkout(path / "webrouter")
    return path


def set_gate(root: Path, table: str | None) -> None:
    """Rewrites the release file with ``table`` as its ``[validation.gate]``; None leaves the table out."""
    (root / "release.toml").write_text(CAPS if table is None else with_gate(table))


def run(root: Path, stage: str, runtime: ValidationRuntime | None = None, **over: Any) -> ValidateOutcome:
    return validate(root, request(root, stage, models=ONE_MODEL, **over), {}, runtime or runtime_of())


def plan(root: Path, stage: str) -> ValidatePlan:
    return plan_validation(root, request(root, stage, models=ONE_MODEL), runtime_of())


def candidate_of(root: Path) -> str:
    """The checkout's build, as the candidate side's agent config names it."""
    return "git:" + git(root / "webrouter", "rev-parse", "HEAD")[:12]


def next_candidate(root: Path) -> str:
    git(root / "webrouter", "commit", "-q", "--allow-empty", "-m", "next")
    return candidate_of(root)


def fixed_in(folder: Path) -> dict[str, FixedThresholds]:
    """What the validation folder's file fixed, by candidate."""
    path = folder / FIXED_FILE
    assert path.is_file(), "no thresholds were fixed"
    entries = FixedThresholdsFile.model_validate_json(path.read_bytes()).candidates
    by_candidate = {entry.candidate: entry for entry in entries}
    assert len(by_candidate) == len(entries), "a candidate has more than one entry"
    return by_candidate


def refusal(root: Path, stage: str) -> str:
    """The message ``stage`` is refused with, having asked and judged nothing."""
    workers, judge = Workers(), FakeJudge()
    with pytest.raises(GateThresholdsChanged) as refused:
        run(root, stage, runtime_of(workers, judge))
    assert (workers.asked(), judge.gathered, judge.scored) == (set(), [], [])
    return str(refused.value)


def says(message: str, word: str) -> bool:
    """Whether ``word`` stands on its own in ``message``: 0.02 isn't said by 0.021, nor ``half`` by a longer word."""
    return re.search(rf"(?<![\w.-]){re.escape(word)}(?!\w|\.\d)", message) is not None


def named(message: str) -> set[str]:
    return {name for name in NAMES if says(message, name)}


@pytest.mark.parametrize(
    ("stage", "questions", "earlier", "over"),
    [
        ("half", PAST_HALF, [], {}),
        ("full", PAST_HALF, [], {}),
        ("half", 2, ["pilot"], {}),
        ("half", 2, [], {"judge": False}),
    ],
    ids=["half", "full with no half before it", "half with nothing left to ask", "half that only answers"],
)
def test_the_first_run_past_the_pilot_fixes_the_thresholds_it_ran_with(
    tmp_path: Path, stage: str, questions: int, earlier: list[str], over: dict[str, Any]
) -> None:
    root = make_repo(tmp_path, questions)
    set_gate(root, "max_quality_loss = 0.02\nmin_answered = 0.9\n")
    for before in earlier:
        run(root, before)
    folder = run(root, stage, **over).run_dir
    fixed = fixed_in(folder)
    assert list(fixed) == [candidate_of(root)]
    entry = fixed[candidate_of(root)]
    assert entry.stage == stage
    assert entry.thresholds == Thresholds(max_quality_loss=0.02, min_answered=0.9)
    assert T0 < entry.fixed_at < T0 + timedelta(hours=1)  # the run's clock, not this machine's
    assert json.loads((folder / FIXED_FILE).read_bytes())["schema_version"] == 1


def test_a_pilot_fixes_nothing_and_half_may_run_with_other_thresholds(tmp_path: Path) -> None:
    root = make_repo(tmp_path, 3)
    set_gate(root, "max_cost_rise = 0.1\n")
    folder = run(root, "pilot").run_dir
    assert not (folder / FIXED_FILE).exists()
    set_gate(root, "max_cost_rise = 0.2\n")
    run(root, "half")
    entry = fixed_in(folder)[candidate_of(root)]
    assert (entry.stage, entry.thresholds) == ("half", Thresholds(max_cost_rise=0.2))


def test_a_dry_run_never_writes_the_thresholds(tmp_path: Path) -> None:
    root = make_repo(tmp_path, 3)
    set_gate(root, "max_cost_rise = 0.1\n")
    folder = run(root, "pilot").run_dir
    for stage in ("half", "full"):
        plan(root, stage)
        assert not (folder / FIXED_FILE).exists()
    set_gate(root, "max_cost_rise = 0.2\n")
    run(root, "half")
    assert fixed_in(folder)[candidate_of(root)].thresholds == Thresholds(max_cost_rise=0.2)
    written = (folder / FIXED_FILE).read_bytes()
    plan(root, "full")
    next_candidate(root)
    plan(root, "full")
    assert (folder / FIXED_FILE).read_bytes() == written


@pytest.mark.parametrize("stage", ["full", "half"])
def test_a_threshold_moved_after_a_result_is_refused_until_it_is_put_back(tmp_path: Path, stage: str) -> None:
    """The first run leaves its answers unjudged, so a refusal that comes too late has something to judge at half and
    something to ask at full."""
    root = make_repo(tmp_path)
    fixed = "max_quality_loss = 0.02\nmax_cost_rise = 0.1\nmin_group_questions = 25\n"
    set_gate(root, fixed)
    folder = run(root, "half", judge=False).run_dir
    gate = (folder / "stages" / "half" / "gate.json").read_bytes()

    set_gate(root, "max_quality_loss = 0.05\nmax_cost_rise = 0.1\nmin_group_questions = 35\n")
    message = refusal(root, stage)
    assert named(message) == {"max_quality_loss", "min_group_questions"}
    assert all(says(message, value) for value in ("0.02", "0.05", "25", "35"))
    assert says(message, "half") and "--out" in message
    assert (folder / "stages" / "half" / "gate.json").read_bytes() == gate
    assert not (folder / "stages" / "full").exists()

    set_gate(root, fixed)
    workers, judge = Workers(), FakeJudge()
    run(root, stage, runtime_of(workers, judge))
    assert workers.asked() == ({"s14", "s15"} if stage == "full" else set()) and judge.scored
    assert fixed_in(folder)[candidate_of(root)].thresholds == Thresholds(
        max_quality_loss=0.02, max_cost_rise=0.1, min_group_questions=25
    )


@pytest.mark.parametrize(
    ("name", "then", "now"),
    [
        ("min_answered", "0.9", "0.8"),
        ("min_judged", "0.9", "0.89"),
        ("max_web_spend_of_budget", "1.25", "1.5"),
        ("pilot_min_diff", "-0.04", "-0.06"),
        ("min_lift", "0.01", "-0.01"),
        ("max_quality_loss", "0.02", "0.0201"),
        ("max_cost_rise", "0.1", "0.15"),
        ("max_time_rise", "0.3", "0.1"),
        ("min_questions", "40", "41"),
        ("min_group_questions", "30", "29"),
    ],
)
def test_every_threshold_is_held_whichever_way_and_however_little_it_moves(
    tmp_path: Path, name: str, then: str, now: str
) -> None:
    root = make_repo(tmp_path, 1)
    set_gate(root, f"{name} = {then}\n")
    run(root, "half")
    set_gate(root, f"{name} = {now}\n")
    message = refusal(root, "full")
    assert named(message) == {name}
    assert says(message, then) and says(message, now)


def test_a_new_out_folder_takes_other_thresholds_for_the_same_candidate(tmp_path: Path) -> None:
    root = make_repo(tmp_path, 1)
    set_gate(root, "max_cost_rise = 0.1\n")
    first = run(root, "half").run_dir
    set_gate(root, "max_cost_rise = 0.2\n")
    second = run(root, "half", out=root / "elsewhere").run_dir
    assert second == root / "elsewhere"
    assert fixed_in(first)[candidate_of(root)].thresholds == Thresholds(max_cost_rise=0.1)
    assert fixed_in(second)[candidate_of(root)].thresholds == Thresholds(max_cost_rise=0.2)


@pytest.mark.parametrize(("fixed_by", "not_by"), [("half", "full"), ("full", "half")])
def test_a_pilot_run_again_is_refused_naming_the_stage_that_fixed_them(
    tmp_path: Path, fixed_by: str, not_by: str
) -> None:
    root = make_repo(tmp_path, 3)
    set_gate(root, "max_cost_rise = 0.1\n")
    run(root, fixed_by, judge=False)
    set_gate(root, "max_cost_rise = 0.2\n")
    message = refusal(root, "pilot")
    assert named(message) == {"max_cost_rise"} and says(message, "0.1") and says(message, "0.2")
    assert says(message, fixed_by) and not says(message, not_by)


@pytest.mark.parametrize("stage", ["pilot", "half", "full"])
def test_a_dry_run_is_refused_as_the_run_would_be(tmp_path: Path, stage: str) -> None:
    root = make_repo(tmp_path, 3)
    set_gate(root, "max_time_rise = 0.1\nmax_cost_rise = 0.3\n")
    run(root, "half")
    set_gate(root, "max_time_rise = 0.2\nmax_cost_rise = 0.3\n")
    with pytest.raises(GateThresholdsChanged) as refused:
        plan(root, stage)
    message = str(refused.value)
    assert named(message) == {"max_time_rise"} and says(message, "0.1") and says(message, "0.2")
    assert says(message, "half") and "--out" in message


@pytest.mark.parametrize("direction", ["set", "unset"])
@pytest.mark.parametrize("name", ["min_lift", "max_quality_loss", "max_cost_rise", "max_time_rise"])
def test_setting_an_unset_threshold_and_unsetting_a_set_one_are_changes(
    tmp_path: Path, name: str, direction: str
) -> None:
    root = make_repo(tmp_path, 1)
    tables = [None, f"{name} = 0.01\n"] if direction == "set" else [f"{name} = 0.01\n", None]
    set_gate(root, tables[0])
    run(root, "half")
    set_gate(root, tables[1])
    message = refusal(root, "full")
    assert named(message) == {name} and says(message, "0.01")
    assert re.search(r"\b(none|unset|not set)\b", message, re.IGNORECASE)


DEFAULTS = """min_answered = 0.95
min_judged = 0.95
max_web_spend_of_budget = 1.1
pilot_min_diff = -0.05
min_questions = 2
min_group_questions = 20
"""


@pytest.mark.parametrize(
    ("then", "now", "held_to"),
    [
        (None, "min_answered = 0.95\n", Thresholds()),
        (None, DEFAULTS, Thresholds()),
        (DEFAULTS, None, Thresholds()),
        ("max_time_rise = 0.10\n", "max_time_rise = 0.1\n", Thresholds(max_time_rise=0.1)),
        ("max_cost_rise = 1\n", "max_cost_rise = 1.0\n", Thresholds(max_cost_rise=1.0)),
        (
            "max_cost_rise = 0.2\nmax_time_rise = 0.1\n",
            "max_time_rise = 1e-1\nmax_cost_rise = 0.2\n",
            Thresholds(max_cost_rise=0.2, max_time_rise=0.1),
        ),
    ],
    ids=["one default written", "defaults written", "defaults left out", "0.10 and 0.1", "1 and 1.0", "another order"],
)
def test_the_same_thresholds_written_another_way_are_no_change(
    tmp_path: Path, then: str | None, now: str | None, held_to: Thresholds
) -> None:
    root = make_repo(tmp_path, 1)
    set_gate(root, then)
    run(root, "half")
    set_gate(root, now)
    outcome = run(root, "full")
    assert outcome.stage == "full" and outcome.gate.thresholds == held_to
    entry = fixed_in(outcome.run_dir)[candidate_of(root)]
    assert (entry.stage, entry.thresholds) == ("half", held_to)


def test_the_spend_caps_and_the_judges_price_may_change_after_the_thresholds_are_fixed(tmp_path: Path) -> None:
    root = make_repo(tmp_path)
    set_gate(root, "max_time_rise = 0.10\n")
    run(root, "half")
    (root / "release.toml").write_text(
        "[validation]\njudge_usd_per_answer = 0.07\n[validation.max_usd]\npilot = 5.0\nhalf = 50.0\nfull = 200.0\n"
        "[validation.gate]\nmax_time_rise = 0.1\n"
    )
    outcome = run(root, "full")
    assert (outcome.max_usd, outcome.answered) == (200.0, 6)  # the two questions past half, of three agent configs
    entry = fixed_in(outcome.run_dir)[candidate_of(root)]
    assert (entry.stage, entry.thresholds) == ("half", Thresholds(max_time_rise=0.1))


def test_another_candidate_in_the_folder_has_thresholds_of_its_own(tmp_path: Path) -> None:
    root = make_repo(tmp_path, 1)
    first, first_commit = candidate_of(root), git(root / "webrouter", "rev-parse", "HEAD")
    set_gate(root, "max_cost_rise = 0.1\n")
    folder = run(root, "half").run_dir
    first_entry = fixed_in(folder)[first]

    second = next_candidate(root)
    set_gate(root, "max_cost_rise = 0.2\n")
    assert run(root, "full").run_dir == folder
    fixed = fixed_in(folder)
    assert set(fixed) == {first, second} and fixed[first] == first_entry
    assert (fixed[second].stage, fixed[second].thresholds) == ("full", Thresholds(max_cost_rise=0.2))

    git(root / "webrouter", "checkout", "-q", first_commit)
    message = refusal(root, "full")
    assert says(message, "0.1") and says(message, "0.2") and says(message, "half")
    set_gate(root, "max_cost_rise = 0.1\n")
    assert run(root, "full").stage == "full"
    assert fixed_in(folder) == fixed


@pytest.mark.parametrize("again", ["half", "full"])
def test_a_later_run_of_the_candidate_leaves_its_entry_as_it_was(tmp_path: Path, again: str) -> None:
    root = make_repo(tmp_path, 3)
    set_gate(root, "max_cost_rise = 0.1\n")
    folder = run(root, "half").run_dir
    entry = fixed_in(folder)[candidate_of(root)]
    assert entry.stage == "half"
    run(root, again, runtime_of(clock=FakeClock(T0 + timedelta(days=1))))
    assert fixed_in(folder) == {candidate_of(root): entry}


class InterruptedWorker(FakeWorker):
    """Ctrl-C at its first question; ``fixed_when_asked`` says whether ``fixed`` was there by then."""

    def __init__(self, fixed: Path, fixed_when_asked: list[bool]) -> None:
        super().__init__()
        self.fixed, self.fixed_when_asked = fixed, fixed_when_asked

    async def send(self, job: Job) -> None:
        self.fixed_when_asked.append(self.fixed.is_file())
        raise KeyboardInterrupt


class InterruptedWorkers(Workers):
    def __init__(self, fixed: Path) -> None:
        super().__init__()
        self.fixed = fixed
        self.fixed_when_asked: list[bool] = []

    async def __call__(self, config: AgentConfig) -> FakeWorker:
        return InterruptedWorker(self.fixed, self.fixed_when_asked)


def test_a_run_that_crashes_while_asking_has_fixed_its_thresholds(tmp_path: Path) -> None:
    root = make_repo(tmp_path, 3)
    set_gate(root, "max_cost_rise = 0.1\n")
    folder = plan(root, "half").run_dir
    workers = InterruptedWorkers(folder / FIXED_FILE)
    with pytest.raises(KeyboardInterrupt):
        run(root, "half", runtime_of(workers))
    assert workers.fixed_when_asked and all(workers.fixed_when_asked)
    entry = fixed_in(folder)[candidate_of(root)]
    assert (entry.stage, entry.thresholds) == ("half", Thresholds(max_cost_rise=0.1))
    set_gate(root, "max_cost_rise = 0.2\n")
    assert says(refusal(root, "half"), "max_cost_rise")


def test_a_run_whose_cap_lets_it_ask_nothing_has_fixed_its_thresholds(tmp_path: Path) -> None:
    """The base and alone answers are shared, so an earlier candidate's half already spent more than this cap."""
    root = make_repo(tmp_path, 3)
    run(root, "half")
    candidate = next_candidate(root)
    set_gate(root, "max_cost_rise = 0.1\n")
    workers = Workers()
    outcome = run(root, "half", runtime_of(workers), max_usd=0.01)
    assert workers.asked() == set() and outcome.not_asked == 3
    entry = fixed_in(outcome.run_dir)[candidate]
    assert (entry.stage, entry.thresholds) == ("half", Thresholds(max_cost_rise=0.1))
    set_gate(root, "max_cost_rise = 0.2\n")
    assert says(refusal(root, "half"), "max_cost_rise")


@pytest.mark.parametrize("missing", ["model key", "judge key"])
def test_a_run_refused_for_a_missing_key_fixes_nothing(tmp_path: Path, missing: str) -> None:
    root = make_repo(tmp_path, 3)
    set_gate(root, "max_cost_rise = 0.1\n")
    judge = FakeJudge()
    if missing == "model key":
        runtime = runtime_of(missing_model_keys=lambda models, env: ("OPENAI_API_KEY",))
    else:
        judge.not_configured = "VALAR_API_KEY is not set"
        runtime = runtime_of(judging=judge)
    with pytest.raises((ModelKeyMissing, ScorerNotConfigured)):
        run(root, "half", runtime)
    assert not (plan(root, "half").run_dir / FIXED_FILE).exists()
    set_gate(root, "max_cost_rise = 0.2\n")
    outcome = run(root, "half")
    assert fixed_in(outcome.run_dir)[candidate_of(root)].thresholds == Thresholds(max_cost_rise=0.2)


@pytest.mark.parametrize(
    ("broken", "error"),
    [
        (b'{"schema_version": 1, "candidates": [', CorruptRecord),
        (b"", CorruptRecord),
        (b'{"schema_version": 2, "candidates": []}', UnknownSchemaVersion),
        (b"\xff\xfe\x00", CorruptRecord),
        (b'{"schema_version": 1, "candidates": [{}]}', CorruptRecord),
    ],
    ids=["cut short", "empty", "a version this one can't read", "not text", "not its model's"],
)
def test_a_broken_file_stops_every_stage_before_it_asks_or_judges(
    tmp_path: Path, broken: bytes, error: type[WebenchError]
) -> None:
    root = make_repo(tmp_path)
    folder = run(root, "half", judge=False).run_dir
    (folder / FIXED_FILE).write_bytes(broken)
    for stage in ("pilot", "full"):
        workers, judge = Workers(), FakeJudge()
        with pytest.raises(error, match="fixed_thresholds.json"):
            run(root, stage, runtime_of(workers, judge))
        assert (workers.asked(), judge.gathered, judge.scored) == (set(), [], [])
        with pytest.raises(error, match="fixed_thresholds.json"):
            plan(root, stage)
    assert (folder / FIXED_FILE).read_bytes() == broken


@pytest.mark.parametrize("answers", [True, False], ids=["passed", "failed"])
@pytest.mark.parametrize("stage", ["pilot", "half", "full"])
def test_a_gate_file_is_version_2_and_one_without_the_field_loads_as_1(
    tmp_path: Path, stage: str, answers: bool
) -> None:
    root = make_repo(tmp_path, 1)
    outcome = run(root, stage, runtime_of(Workers(ok=answers)))
    gate = json.loads((outcome.run_dir / "stages" / stage / "gate.json").read_bytes())
    assert (gate.pop("schema_version", None), gate["passed"]) == (2, answers)
    assert GateResult.model_validate(gate).schema_version == 1
