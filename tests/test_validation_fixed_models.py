"""The agent configs a candidate is checked with are fixed by its first run past the pilot, as its gate thresholds are:
a release that failed on one model can't pass on another, or with other agent settings, in the same folder."""

import json
import re
from collections.abc import Iterable
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import T0, FakeClock
from tests.judge_fakes import FakeJudge
from tests.test_validation_commands import SETTINGS, request, runtime_of
from tests.test_validation_fixed_thresholds import candidate_of, make_repo, next_candidate, says
from tests.validation_fakes import Workers, git
from webench.api import ValidateOutcome, ValidatePlan, plan_validation, validate
from webench.errors import CheckedModelsChanged, CorruptRecord, WebenchError
from webench.validation.commands import ValidationRuntime
from webench.validation.fixed_thresholds import FIXED_FILE

CLAUDE, SOL = "claude-sonnet-5-5", "gpt-6.1-sol"  # the two models of SETTINGS
CLAUDES = {"claude-sonnet-5-5@base", "claude-sonnet-5-5@candidate", "claude-sonnet-5-5@alone"}
SOLS = {"gpt-6.1-sol@base", "gpt-6.1-sol@candidate", "gpt-6.1-sol@alone"}
STAGES = ("pilot", "half", "full")
SAID = re.compile(r"(?P<config>[\w.-]+@(?:base|candidate|alone))\b|\b(?P<what>left out|added|changed)\b", re.IGNORECASE)


def run(root: Path, stage: str, runtime: ValidationRuntime | None = None, **over: Any) -> ValidateOutcome:
    """``stage`` on both models, unless ``models`` names some."""
    return validate(root, request(root, stage, **over), {}, runtime or runtime_of())


def plan(root: Path, stage: str, **over: Any) -> ValidatePlan:
    return plan_validation(root, request(root, stage, **over), runtime_of())


def next_day(workers: Workers | None = None, judge: FakeJudge | None = None) -> ValidationRuntime:
    """A runtime whose clock would show in an entry written again."""
    return runtime_of(workers, judge, clock=FakeClock(T0 + timedelta(days=1)))


def entries(folder: Path) -> dict[str, dict[str, Any]]:
    """The entries of the validation folder's file, by candidate."""
    path = folder / FIXED_FILE
    assert path.is_file(), "nothing was fixed"
    listed: list[dict[str, Any]] = json.loads(path.read_bytes())["candidates"]
    by_candidate = {entry["candidate"]: entry for entry in listed}
    assert len(by_candidate) == len(listed), "a candidate has more than one entry"
    return by_candidate


def configs_of(entry: dict[str, Any]) -> dict[str, str]:
    """The hash of each agent config the entry holds, by the config's name."""
    assert "agent_configs" in entry, "the entry holds no agent configs"
    configs: dict[str, str] = entry["agent_configs"]
    return configs


def set_up_with(folder: Path) -> dict[str, str]:
    """The hash of every agent config the folder was ever set up with, by name, from its validation.json."""
    recorded = json.loads((folder / "validation.json").read_bytes())["agent_configs"]
    by_name = {config["name"]: config_hash for config_hash, config in recorded.items()}
    assert len(by_name) == len(recorded), "two of the folder's agent configs share a name"
    return by_name


def refusal(root: Path, stage: str, runtime: ValidationRuntime | None = None, **over: Any) -> str:
    """The message ``stage`` is refused with, having asked and judged nothing."""
    workers, judge = Workers(), FakeJudge()
    with pytest.raises(CheckedModelsChanged) as refused:
        run(root, stage, runtime or runtime_of(workers, judge), **over)
    assert (workers.asked(), judge.gathered, judge.scored) == (set(), [], [])
    return str(refused.value)


def readings(message: str) -> list[dict[str, str]]:
    """What the message says happened to each agent config it names: once taking the word before the names ("left out:
    a, b") and once the word after them ("a and b were left out")."""

    def read(found: Iterable[re.Match[str]]) -> dict[str, str]:
        said: dict[str, str] = {}
        what = "nothing"
        for match in found:
            if match["what"]:
                what = match["what"].lower()
            else:
                said[match["config"]] = what
        return said

    found = list(SAID.finditer(message))
    return [read(found), read(reversed(found))]


def every(names: set[str], what: str) -> dict[str, str]:
    return dict.fromkeys(names, what)


@pytest.mark.parametrize(
    ("stage", "questions", "earlier", "models", "names"),
    [
        ("half", 15, [], None, CLAUDES | SOLS),
        ("full", 15, [], None, CLAUDES | SOLS),
        ("half", 2, ["pilot"], None, CLAUDES | SOLS),
        ("half", 1, [], [SOL], SOLS),
    ],
    ids=["half", "full with no half before it", "half with nothing left to ask", "half on one model"],
)
def test_the_first_run_past_the_pilot_fixes_every_agent_config_it_was_set_up_with(
    tmp_path: Path, stage: str, questions: int, earlier: list[str], models: list[str] | None, names: set[str]
) -> None:
    root = make_repo(tmp_path, questions)
    for before in earlier:
        run(root, before)
    folder = run(root, stage, models=models).run_dir
    fixed = entries(folder)
    assert list(fixed) == [candidate_of(root)] and fixed[candidate_of(root)]["stage"] == stage
    configs = configs_of(fixed[candidate_of(root)])
    assert set(configs) == names
    assert configs == set_up_with(folder)


@pytest.mark.parametrize(
    ("fixed_by", "stage", "kept", "left_out"),
    [
        ("half", "half", [SOL], CLAUDES),
        ("half", "full", [SOL], CLAUDES),
        ("half", "full", [CLAUDE], SOLS),
        ("half", "pilot", [CLAUDE], SOLS),
        ("full", "pilot", [SOL], CLAUDES),
        ("full", "half", [SOL], CLAUDES),
    ],
)
def test_a_model_left_out_is_refused_until_it_is_back(
    tmp_path: Path, fixed_by: str, stage: str, kept: list[str], left_out: set[str]
) -> None:
    """The first run leaves its answers unjudged, so a refusal that comes too late has something to judge at every
    stage, and something to ask at full after half."""
    root = make_repo(tmp_path)
    folder = run(root, fixed_by, judge=False).run_dir
    fixed = entries(folder)

    message = refusal(root, stage, models=kept)
    assert every(left_out, "left out") in readings(message)
    assert says(message, fixed_by) and says(message, "same") and "--out" in message
    other = "full" if fixed_by == "half" else "half"
    assert stage == other or not says(message, other)
    assert entries(folder) == fixed

    workers, judge = Workers(), FakeJudge()
    assert run(root, stage, next_day(workers, judge)).stage == stage
    assert workers.asked() == ({"s14", "s15"} if (fixed_by, stage) == ("half", "full") else set()) and judge.scored
    assert entries(folder) == fixed


@pytest.mark.parametrize("stage", ["half", "full"])
def test_a_model_left_out_is_refused_when_another_process_fixed_the_models_after_the_run_was_set_up(
    tmp_path: Path, stage: str
) -> None:
    root = make_repo(tmp_path)

    def meanwhile() -> dict[str, str]:
        run(root, "half", judge=False)
        return {"webench": "0.1.0"}

    workers, judge = Workers(), FakeJudge()
    message = refusal(root, stage, runtime_of(workers, judge, versions=meanwhile), models=[SOL])
    assert every(CLAUDES, "left out") in readings(message)
    assert (workers.asked(), judge.gathered, judge.scored) == (set(), [], [])
    assert set(configs_of(entries(plan(root, "half").run_dir)[candidate_of(root)])) == CLAUDES | SOLS


@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize(
    ("models", "said"),
    [(None, every(CLAUDES, "added")), ([CLAUDE], every(CLAUDES, "added") | every(SOLS, "left out"))],
    ids=["added", "added in place of another"],
)
def test_a_model_added_is_refused(tmp_path: Path, stage: str, models: list[str] | None, said: dict[str, str]) -> None:
    root = make_repo(tmp_path, 3)
    folder = run(root, "half", models=[SOL]).run_dir
    fixed = entries(folder)
    message = refusal(root, stage, models=models)
    assert said in readings(message)
    assert says(message, "half") and "--out" in message
    assert entries(folder) == fixed


def edited(old: str, new: str) -> str:
    """SETTINGS with its one ``old`` replaced."""
    assert SETTINGS.count(old) == 1
    return SETTINGS.replace(old, new)


@pytest.mark.parametrize(
    ("settings", "models", "said"),
    [
        pytest.param(edited("= 0.36\n", "= 0.3601\n"), None, every(CLAUDES, "changed"), id="one model's budget"),
        pytest.param(
            edited("= 0.083\nprice_in_per_m = 2.0\n", "= 0.083\nprice_in_per_m = 2.01\n"),
            None,
            every(SOLS, "changed"),
            id="one model's token price",
        ),
        pytest.param(f"max_turns = 13\n{SETTINGS}", None, every(CLAUDES | SOLS, "changed"), id="a limit for all"),
        pytest.param(
            f'router = "static"\n{SETTINGS}',
            None,
            every((CLAUDES | SOLS) - {"claude-sonnet-5-5@alone", "gpt-6.1-sol@alone"}, "changed"),
            id="the router, which alone doesn't have",
        ),
        pytest.param(
            edited("= 0.36\n", "= 0.3601\n"),
            [CLAUDE],
            every(CLAUDES, "changed") | every(SOLS, "left out"),
            id="one model's budget and the other left out",
        ),
    ],
)
def test_a_changed_agent_setting_is_refused_naming_only_the_configs_it_changes(
    tmp_path: Path, settings: str, models: list[str] | None, said: dict[str, str]
) -> None:
    root = make_repo(tmp_path, 1)
    folder = run(root, "half").run_dir
    fixed = entries(folder)
    (root / "agent_configs.toml").write_text(settings)
    message = refusal(root, "full", models=models)
    assert said in readings(message)
    assert says(message, "half") and "--out" in message
    assert entries(folder) == fixed


@pytest.mark.parametrize(
    ("over", "said"),
    [
        ({"baseline": "0.17.0"}, {"claude-sonnet-5-5@base": "changed", "gpt-6.1-sol@base": "changed"}),
        (
            {"candidate_release": "0.2.1"},
            {"claude-sonnet-5-5@candidate": "changed", "gpt-6.1-sol@candidate": "changed"},
        ),
    ],
    ids=["another baseline", "another release of the same checkout"],
)
def test_the_same_checkout_against_another_build_is_refused_naming_only_that_side(
    tmp_path: Path, over: dict[str, Any], said: dict[str, str]
) -> None:
    root = make_repo(tmp_path, 1)
    folder = run(root, "half").run_dir
    fixed = entries(folder)
    message = refusal(root, "full", **over)
    assert said in readings(message)
    assert says(message, "half") and "--out" in message
    assert entries(folder) == fixed


@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize(
    ("settings", "models", "said"),
    [
        (SETTINGS, [SOL], every(CLAUDES, "left out")),
        (edited("= 0.36\n", "= 0.3601\n"), None, every(CLAUDES, "changed")),
    ],
    ids=["left out", "changed"],
)
def test_the_dry_run_is_refused_as_the_run_would_be(
    tmp_path: Path, stage: str, settings: str, models: list[str] | None, said: dict[str, str]
) -> None:
    root = make_repo(tmp_path, 3)
    folder = run(root, "half").run_dir
    written = (folder / FIXED_FILE).read_bytes()
    (root / "agent_configs.toml").write_text(settings)
    with pytest.raises(CheckedModelsChanged) as refused:
        plan(root, stage, models=models)
    message = str(refused.value)
    assert said in readings(message)
    assert says(message, "half") and "--out" in message
    (root / "agent_configs.toml").write_text(SETTINGS)
    assert set(plan(root, stage).agent_configs) == CLAUDES | SOLS
    assert (folder / FIXED_FILE).read_bytes() == written


HEAD, FIRST_MODEL, SECOND_MODEL = SETTINGS.split("[[model]]\n")


@pytest.mark.parametrize(
    ("settings", "models"),
    [
        (SETTINGS, [SOL, CLAUDE]),
        (f"{HEAD}[[model]]\n{SECOND_MODEL}\n[[model]]\n{FIRST_MODEL}", [CLAUDE, SOL]),
        (edited("= 0.36\n", "= 0.36\nsearch_fee_usd = 0.02\n"), [CLAUDE, SOL]),
    ],
    ids=["the request's order", "the settings file's order", "the fee of a search tool no side has"],
)
def test_what_changes_no_agent_config_is_no_change(tmp_path: Path, settings: str, models: list[str]) -> None:
    root = make_repo(tmp_path, 3)
    folder = run(root, "half", models=[CLAUDE, SOL]).run_dir
    fixed = entries(folder)
    assert set(configs_of(fixed[candidate_of(root)])) == CLAUDES | SOLS
    (root / "agent_configs.toml").write_text(settings)
    for stage in STAGES:
        assert run(root, stage, next_day(), models=models).stage == stage
    assert entries(folder) == fixed


@pytest.mark.parametrize(
    ("piloted", "then", "names", "said"),
    [([SOL], None, CLAUDES | SOLS, every(CLAUDES, "left out")), (None, [SOL], SOLS, every(CLAUDES, "added"))],
    ids=["fewer models", "more models"],
)
def test_a_pilot_on_other_models_fixes_nothing(
    tmp_path: Path, piloted: list[str] | None, then: list[str] | None, names: set[str], said: dict[str, str]
) -> None:
    root = make_repo(tmp_path, 3)
    folder = run(root, "pilot", models=piloted).run_dir
    assert not (folder / FIXED_FILE).exists()
    assert run(root, "half", models=then).run_dir == folder
    configs = configs_of(entries(folder)[candidate_of(root)])
    assert set(configs) == names
    assert configs.items() <= set_up_with(folder).items()
    assert said in readings(refusal(root, "pilot", models=piloted))


def test_another_candidate_in_the_folder_has_agent_configs_of_its_own(tmp_path: Path) -> None:
    root = make_repo(tmp_path, 1)
    first, first_commit = candidate_of(root), git(root / "webrouter", "rev-parse", "HEAD")
    folder = run(root, "half").run_dir
    first_entry = entries(folder)[first]

    second = next_candidate(root)
    assert run(root, "full", models=[SOL]).run_dir == folder
    fixed = entries(folder)
    assert set(fixed) == {first, second} and fixed[first] == first_entry
    firsts, seconds = configs_of(first_entry), configs_of(fixed[second])
    assert (set(firsts), set(seconds)) == (CLAUDES | SOLS, SOLS)
    assert {name for name in SOLS if firsts[name] != seconds[name]} == {"gpt-6.1-sol@candidate"}
    message = refusal(root, "full")
    assert every(CLAUDES, "added") in readings(message) and says(message, "full")

    git(root / "webrouter", "checkout", "-q", first_commit)
    message = refusal(root, "full", models=[SOL])
    assert every(CLAUDES, "left out") in readings(message) and says(message, "half")
    assert run(root, "full", next_day()).stage == "full"
    assert entries(folder) == fixed


def without_configs(entry: dict[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in entry.items() if name != "agent_configs"}


@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize(
    "broken",
    [
        "no field",
        "no candidates",
        "empty candidates",
        "no configs",
        "empty configs",
        "no configs for another candidate",
    ],
)
def test_a_file_that_says_nothing_stops_every_stage_before_it_asks_or_judges(
    tmp_path: Path, stage: str, broken: str
) -> None:
    """After an unjudged half every stage has something to judge or ask, and the file it wrote is valid until broken."""
    root = make_repo(tmp_path)
    path = run(root, "half", models=[SOL], judge=False).run_dir / FIXED_FILE
    written = json.loads(path.read_bytes())
    (entry,) = written["candidates"]
    said: dict[str, dict[str, Any]] = {
        "no field": {},
        "no candidates": {"schema_version": 1},
        "empty candidates": {"schema_version": 1, "candidates": []},
        "no configs": {**written, "candidates": [without_configs(entry)]},
        "empty configs": {**written, "candidates": [{**entry, "agent_configs": {}}]},
        "no configs for another candidate": {
            **written,
            "candidates": [entry, {**without_configs(entry), "candidate": "git:0123456789ab"}],
        },
    }
    path.write_text(json.dumps(said[broken]))
    before = path.read_bytes()
    workers, judge = Workers(), FakeJudge()
    with pytest.raises(CorruptRecord, match=re.escape(FIXED_FILE)):
        run(root, stage, runtime_of(workers, judge), models=[SOL])
    assert (workers.asked(), judge.gathered, judge.scored) == (set(), [], [])
    assert path.read_bytes() == before


@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize("kind", ["directory", "symlink to nothing"])
def test_a_path_that_cant_be_read_as_a_file_stops_every_stage_before_it_asks_or_judges(
    tmp_path: Path, stage: str, kind: str
) -> None:
    root = make_repo(tmp_path)
    path = run(root, "pilot", models=[SOL], judge=False).run_dir / FIXED_FILE
    if kind == "directory":
        path.mkdir()
    else:
        path.symlink_to(root / "nowhere.json")
    workers, judge = Workers(), FakeJudge()
    with pytest.raises((WebenchError, OSError), match=re.escape(FIXED_FILE)):
        run(root, stage, runtime_of(workers, judge), models=[SOL])
    assert (workers.asked(), judge.gathered, judge.scored) == (set(), [], [])
    assert path.is_dir() if kind == "directory" else path.is_symlink()
    assert not (root / "nowhere.json").exists()
