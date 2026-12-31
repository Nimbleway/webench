"""`webench judge-check calibrate`: whose fault a refused judge call is, which judge version files are refused and why,
and what a dry run prints. Offline: one fake judge per version, invented answers."""

import json
import re
import socket
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, NoReturn

import pytest

from tests.fixtures import FakeClock
from tests.judge_fakes import dims
from tests.test_judge_calibrate import A, B, World, tree
from tests.test_judge_calibrate_decided_and_protected import right_answers, saved
from tests.test_judge_calibrate_max_tries import compare
from tests.test_judge_calibrate_no_dead_end import KEYS, MADE, SHIPPED, ship
from tests.test_judge_calibrate_planted_and_cli import CliApi
from tests.test_judge_check import CheckApi
from webench import api
from webench.api import CalibrateRequest, CheckPlan, Runtime
from webench.cli import commands, env
from webench.cli.__main__ import run as run_cli
from webench.errors import InvalidCalibration

Change = Callable[[dict[str, Any]], object]
KEY_LACKS_PERMISSION = "HTTP 403: permission_error: Your API key does not have permission to use the specified resource"


# --- whose fault a refusal is -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("partly", [False, True], ids=["no verdict", "scored partly"])
@pytest.mark.parametrize(
    ("text", "used"),
    [
        ("HTTP 403: Forbidden", 1),
        ("HTTP 403", 1),
        ("403 Client Error: Forbidden for url: https://api.example.com/v1/chat/completions", 1),
        ("Valar HTTP 403: your input was flagged by moderation", 1),
        ("HTTP 403: the answer's key claims were flagged by moderation", 1),  # a key, but not ours
        ("HTTP 400: additional properties are forbidden", 1),
        (KEY_LACKS_PERMISSION, 0),
        ("HTTP 403: Forbidden: this API key is disabled", 0),
        ("HTTP 403: Your account does not have permission to use this model", 0),
        ("HTTP 400: API key not valid. Please pass a valid API key.", 0),
        ("HTTP 401: Unauthorized", 0),
        ("HTTP 401: authentication_error", 0),
        ("invalid api key", 0),
    ],
)
def test_a_refusal_uses_up_a_try_unless_it_names_our_key_or_its_permission(
    tmp_path: Path, text: str, used: int, partly: bool
) -> None:
    w = compare(tmp_path, rule={"max_tries": 1})
    judge, answer = w.judges[B], "answer number-29-copy"  # the last one: a run it stops has judged all the others
    if partly:
        scores = dims(9, errors=4).items()
        judge.judgements[answer] = {k: replace(d, error=text) if d.status == "error" else d for k, d in scores}
    else:
        judge.raises[answer] = text
    report = saved(w.run(workers=1))
    assert report["missing"] == {A: 0, B: 1}
    assert report["failed_a_try"] == report["out_of_tries"] == {A: 0, B: used}
    assert w.plan().judge_calls == 1 - used


# --- a version file that says another name ----------------------------------------------------------------------------

NAMES_THE_KEY = re.compile(r"""["'`“‘]version["'`”’]|\bversion key\b""")


def names(message: str, version: str) -> bool:
    """The whole name: web-evals-v1.1 is not named by web-evals-v1.10."""
    return re.search(rf"{re.escape(version)}(?!\d)", message) is not None


def key_says(version: str) -> Change:
    return lambda data: data.update(version=version)


@pytest.mark.parametrize("role", ["candidate", "reference"])
@pytest.mark.parametrize(
    ("asked", "change", "named", "about_the_key"),
    [
        pytest.param(MADE, key_says(SHIPPED), [MADE, SHIPPED], True, id="the version it was copied from"),
        pytest.param(MADE, key_says("web-evals-v1.10"), [MADE, "web-evals-v1.10"], True, id="starts with its name"),
        pytest.param(MADE, lambda data: data.pop("version"), [MADE], True, id="no key"),
        pytest.param("web-evals-v1.2", lambda data: None, ["web-evals-v1.2"], False, id="no file"),
    ],
)
def test_a_file_that_does_not_say_its_own_name_is_refused_for_that_and_not_as_unknown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    asked: str,
    change: Change,
    named: list[str],
    about_the_key: bool,
    role: str,
) -> None:
    ship(monkeypatch, tmp_path, change)
    w = World(tmp_path / "world")
    w.kind("number", 20, 20, 30)
    reference, candidate = (SHIPPED, asked) if role == "candidate" else (asked, SHIPPED)
    w.config.update(reference=reference, candidates=[candidate])
    w.write()
    before = tree(tmp_path)
    for start in (api.plan_judge_check, api.judge_check):
        # No key is set: a refusal that came after the judges were made would be about the missing key.
        with pytest.raises(InvalidCalibration) as caught:
            start(w.root, CalibrateRequest(config=w.config_path), {}, runtime=Runtime(clock=FakeClock()))
        message = str(caught.value).replace(str(tmp_path), "")
        assert [version for version in named if not names(message, version)] == []
        assert (NAMES_THE_KEY.search(message) is not None) is about_the_key
        assert ("unknown judge version" in message, "ships" in message) == (not about_the_key, not about_the_key)
        assert tree(tmp_path) == before


# --- an unchanged copy ------------------------------------------------------------------------------------------------

V1_2, V1_3 = "web-evals-v1.2", "web-evals-v1.3"


def unchanged(data: dict[str, Any]) -> None:
    pass


def in_a_prompt(old: str, new: str) -> Change:
    def change(data: dict[str, Any]) -> None:
        metric = data["metrics"]["coverage"]
        assert old in metric["prompt"]
        metric["prompt"] = metric["prompt"].replace(old, new, 1)

    return change


def shorter_answers(data: dict[str, Any]) -> None:
    data["answer_format"]["max_chars"] = 777


def reversed_keys(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: reversed_keys(value[key]) for key in reversed(value)}
    return [reversed_keys(item) for item in value] if isinstance(value, list) else value


def no_network(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every connection is refused at once and listed. Not as an OSError, which is retried for minutes."""
    attempts: list[str] = []

    def connect(*args: Any, **kwargs: Any) -> NoReturn:
        attempts.append(str(args))
        raise RuntimeError("this test allows no connection")

    monkeypatch.setattr(socket, "getaddrinfo", connect)
    monkeypatch.setattr(socket.socket, "connect", connect)
    return attempts


ONE_WORD = in_a_prompt(" the ", " each ")


@pytest.mark.parametrize(
    ("start", "versions", "same"),
    [
        *[
            pytest.param(start, versions, same, id=f"{pair}, {mode}")
            for mode, start in (("dry run", api.plan_judge_check), ("run", api.judge_check))
            for pair, versions, same in (
                ("reference and only candidate", {SHIPPED: unchanged, MADE: unchanged}, [SHIPPED, MADE]),
                (
                    "reference and last candidate",
                    {SHIPPED: unchanged, MADE: ONE_WORD, V1_2: unchanged},
                    [SHIPPED, V1_2],
                ),
                (
                    "first and last candidate",
                    {SHIPPED: unchanged, MADE: ONE_WORD, V1_2: shorter_answers, V1_3: ONE_WORD},
                    [MADE, V1_3],
                ),
            )
        ],
        *[
            pytest.param(api.plan_judge_check, {SHIPPED: unchanged, MADE: change}, [], id=f"{changed}, dry run")
            for changed, change in (
                ("one word", ONE_WORD),
                ("a space inside a prompt", in_a_prompt(" the ", "  the ")),
                ("one number", shorter_answers),
            )
        ],
    ],
)
def test_two_versions_that_differ_only_in_their_name_are_refused_and_one_changed_value_is_enough(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    start: Callable[..., Any],
    versions: dict[str, Change],
    same: Sequence[str],
) -> None:
    ship(monkeypatch, tmp_path, unchanged)
    folder = tmp_path / "versions"
    released = json.loads((folder / f"{SHIPPED}.json").read_text(encoding="utf-8"))
    for n, (version, change) in enumerate(versions.items()):
        data = {**json.loads(json.dumps(released)), "version": version}
        change(data)
        # No two files are laid out alike: spacing and the order of the keys say nothing.
        text = json.dumps(reversed_keys(data) if n % 2 else data, indent=n or None)
        (folder / f"{version}.json").write_text(text, encoding="utf-8")
    w = World(tmp_path / "world")
    w.kind("number", 20, 20, 30)
    w.config.update(reference=SHIPPED, candidates=[version for version in versions if version != SHIPPED])
    w.write()
    attempts, before = no_network(monkeypatch), tree(tmp_path)
    keys, runtime = dict.fromkeys(KEYS, "placeholder"), Runtime(clock=FakeClock())
    if same:
        with pytest.raises(InvalidCalibration) as caught:
            start(w.root, CalibrateRequest(config=w.config_path), keys, runtime=runtime)
        message = str(caught.value).replace(str(tmp_path), "")
        assert [version for version in versions if names(message, version)] == same
    else:
        assert start(w.root, CalibrateRequest(config=w.config_path), keys, runtime=runtime).judge_calls == 80
    assert attempts == [] and tree(tmp_path) == before


# --- the dry run's line -----------------------------------------------------------------------------------------------


class PlanApi(CheckApi):
    """The api behind the command line, with ``plan`` as every check's dry run."""

    def __init__(self, **plan: Any) -> None:
        super().__init__()
        self.plan = CheckPlan(run_dir=Path("x"), **plan)

    def plan_judge_check(self, root: Path, request: Any, env: Any) -> CheckPlan:
        return self.plan


Behind = Callable[[Path], tuple[CliApi | PlanApi, list[str]]]


def calibration(answers: int, judged: bool = False) -> Behind:
    """The real plan of a comparison of two versions at $0.05 an answer."""

    def make(tmp_path: Path) -> tuple[CliApi, list[str]]:
        w = World(tmp_path, target="undamaged")
        w.config["usd_per_answer"] = 0.05
        right_answers(w, answers, [10])
        w.write()
        if judged:
            w.run()
        return CliApi(w), ["calibrate", "--config", str(w.config_path)]

    return make


def planned(check: str, *flags: str, **plan: Any) -> Behind:
    return lambda tmp_path: (PlanApi(check=check, **plan), [check, *flags])


ON_A_RUN = ("--run", "runs/v3/x")


@pytest.mark.parametrize(
    ("behind", "line"),
    [
        pytest.param(
            calibration(30),
            r"calibrate: 60 answers to judge, \$3\.00 \(usd_per_answer in the config\)",
            id="calibrate, 60 answers",
        ),
        pytest.param(
            calibration(41),
            r"calibrate: 82 answers to judge, \$4\.10 \(usd_per_answer in the config\)",
            id="calibrate, 82 answers",
        ),
        pytest.param(calibration(30, judged=True), r"calibrate: 0 answers to judge, [^;]*", id="calibrate, none left"),
        pytest.param(
            planned("planted-errors", *ON_A_RUN, judge_calls=8, judge_cost_usd=3.2, judge_cost_source="past verdicts"),
            r"planted-errors: 8 answers to judge, \$3\.20 \(past verdicts\)",
            id="another check without model calls",
        ),
        pytest.param(
            planned("pairwise", *ON_A_RUN, model_calls=6, model_cost_usd=0.5, model_cost_source="list prices"),
            r"pairwise: 6 model calls, \$0\.50 \(list prices\); 0 answers to judge, .*",
            id="model calls only",
        ),
        pytest.param(
            planned("closed-book", "--suite", "mini", model_calls=3, model_cost_usd=None, judge_calls=3),
            r"closed-book: 3 model calls, .*; 3 answers to judge, .*",
            id="model calls of unknown cost",
        ),
    ],
)
def test_the_dry_run_line_mentions_model_calls_only_when_some_are_planned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], behind: Behind, line: str
) -> None:
    fake, command = behind(tmp_path)
    monkeypatch.setattr(commands, "real_api", fake)
    monkeypatch.setattr(env, "run_env", lambda root: {})
    assert run_cli(["judge-check", *command, "--dry-run"], root=tmp_path / "root") == 0
    printed = [text for text in capsys.readouterr().out.splitlines() if text.startswith(f"{command[0]}: ")]
    assert len(printed) == 1
    assert re.fullmatch(line, printed[0]), printed[0]
