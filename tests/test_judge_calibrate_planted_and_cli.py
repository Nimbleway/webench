"""`webench judge-check calibrate` on copies planted in a run's good answers, and its command line. Offline: one fake
judge per version, invented answers."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import manifest, prompt, response, verdict
from tests.judge_fakes import dims, write_run
from tests.test_judge_calibrate import A, B, WatchedJudge, World, tree
from webench import api
from webench.cli import commands, env
from webench.cli.__main__ import run as run_cli
from webench.errors import CalibrationChanged, InvalidCalibration
from webench.models import Response, Verdict
from webench.scoring.judge_shapes import Dimension, EvidenceLike, JudgeInput, Judgement
from webench.store import read_jsonl

AUTHOR = "exa.research@high"


class PlantedJudge(WatchedJudge):
    """Gives every unchanged answer one judgement and every changed copy another."""

    def __init__(self, version: str, log: list[tuple[str, str]], watched: Path, originals: set[str]) -> None:
        super().__init__(version, log, watched)
        self.originals = originals
        self.unchanged: dict[str, Dimension] = {}
        self.damaged: dict[str, Dimension] = {}

    def score(self, item: JudgeInput, evidence: EvidenceLike) -> Judgement:
        self.judgements[item.answer] = self.unchanged if item.answer in self.originals else self.damaged
        return super().score(item, evidence)


class PlantedWorld(World):
    """A World whose cases are planted in runs/v3/x. The run holds ``good`` answers the reference's scorer gave 80 and
    three it gave 79; the candidate's scorer gave them 20 and 90 there."""

    def __init__(self, tmp_path: Path, good: int, size: int = 30, kinds: Sequence[str] = ("number",)) -> None:
        super().__init__(tmp_path)
        del self.config["cases"]
        self.config["planted"] = {"run": "runs/v3/x", "size": size, "kinds": list(kinds)}
        self.good = [f"good-{i}" for i in range(good)]
        self.near = [f"near-{i}" for i in range(3)]
        made = {name: self.response(name) for name in (*self.good, *self.near)}
        root = self.root / "runs" / "v3" / "x"
        root.mkdir(parents=True)
        self.run_folder = write_run(root, [prompt(name) for name in made], list(made.values()))
        self.run_folder.manifest.write_text(manifest(AUTHOR).model_dump_json())
        for version, good_score, near_score in ((A, 8.0, 7.9), (B, 2.0, 9.0)):
            scorer_version = f"{version}@1.0.0"
            rows = [
                self.verdict(r, scorer_version, good_score if name in self.good else near_score)
                for name, r in made.items()
            ]
            path = self.run_folder.verdicts(scorer_version)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(row.model_dump_json() + "\n" for row in rows))
        self.originals = {str(r.text) for r in made.values()}
        self.planted = {v: PlantedJudge(v, self.log, self.folder / "plan.json", self.originals) for v in self.judges}
        self.judges = dict(self.planted)
        for judge, unchanged, damaged in zip(
            self.planted.values(),
            (dims(9, 9, 9, 9, 9), dims(10, 10, 10, 10, 10)),
            (dims(6, 8, 9, 5, 9), dims(5, 8, 10, 9, 10)),
            strict=True,
        ):
            judge.unchanged, judge.damaged = unchanged, damaged

    @staticmethod
    def response(name: str) -> Response:
        link = f"https://example.com/{name}"
        text = f"Depot {name} shipped 1,250 crates.\n\nSource: {link}"
        return response(name, AUTHOR, response_id=f"r-{name}").model_copy(update={"text": text, "citations": [link]})

    @staticmethod
    def verdict(made: Response, scorer_version: str, score: float) -> Verdict:
        return verdict(
            made,
            version=scorer_version,
            factual_accuracy=score,
            coverage=score,
            result_quality=score,
            sources_cited=score,
            hallucination=score,
        )

    def reword(self, name: str, old: str, new: str) -> None:
        rows = read_jsonl(self.run_folder.responses, Response)
        (row,) = [r for r in rows if r.prompt_id == name]
        assert row.text is not None and old in row.text
        text = row.text.replace(old, new)
        self.originals.add(text)
        changed = [r.model_copy(update={"text": text}) if r is row else r for r in rows]
        self.run_folder.responses.write_text("".join(r.model_dump_json() + "\n" for r in changed))


# --- planted ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("size", "used"), [(30, 24), (22, 22)], ids=["every good answer", "size"])
def test_copies_of_good_answers_are_compared_with_an_unchanged_copy_judged_afresh(
    tmp_path: Path, size: int, used: int
) -> None:
    w = PlantedWorld(tmp_path, good=24, size=size, kinds=("number", "half", "no_sources"))
    out = w.run()
    assert (out.done, out.not_done) == (used * 4 * 2, 0)
    asked = [set(judge.questions) for judge in w.judges.values()]
    assert len(asked[0]) == used and asked[0] == asked[1]
    assert asked[0] <= {f"prompt good-{i}" for i in range(24)}
    for judge in w.judges.values():
        assert len([answer for answer in judge.scored if answer in w.originals]) == used
        assert "exa" not in {vendor for _, vendor in judge.gathered}

    assert out.report_json
    lines = json.loads(out.report_json.read_text())["candidates"][B]["lines"]
    assert {name: line["questions"] for name, line in lines.items()} == dict.fromkeys(
        ("number", "half", "no_sources", "undamaged"), used
    )
    values = {name: [line[f] for f in ("reference", "candidate", "difference")] for name, line in lines.items()}
    assert values["number"] == pytest.approx([30.0, 50.0, 20.0])  # factual_accuracy
    assert values["half"] == pytest.approx([10.0, 20.0, 10.0])  # coverage
    assert values["no_sources"] == pytest.approx([40.0, 10.0, -30.0])  # sources_cited
    assert values["undamaged"] == pytest.approx([90.0, 100.0, 10.0])  # the run saved 80 and 20


def test_the_run_the_copies_come_from_is_left_byte_for_byte_as_it_was(tmp_path: Path) -> None:
    w = PlantedWorld(tmp_path, good=20)
    w.write()
    everything, run = tree(tmp_path), tree(w.run_folder.root)
    assert run
    assert w.plan().judge_calls == 80
    assert tree(tmp_path) == everything
    assert w.run().done == 80
    assert tree(w.run_folder.root) == run


def test_a_planted_calibration_resumes_on_its_saved_answers_when_its_run_has_changed(tmp_path: Path) -> None:
    w = PlantedWorld(tmp_path, good=21)
    assert w.run(max_usd=5).not_done > 0
    judged = {answer for judge in w.judges.values() for answer in judge.scored}
    w.reword("good-7", "crates", "barrels")
    w.run_folder.verdicts(f"{A}@1.0.0").unlink()
    assert w.plan().judge_calls > 0
    out = w.run()
    assert (out.done, out.not_done) == (21 * 2 * 2, 0)
    asked = {answer for judge in w.judges.values() for answer in judge.scored}
    assert judged < asked and not any("barrels" in answer for answer in asked)


@pytest.mark.parametrize("change", ["planted settings", "saved answers"])
def test_a_planted_calibration_refuses_other_settings_or_edited_saved_answers(tmp_path: Path, change: str) -> None:
    w = PlantedWorld(tmp_path, good=21)
    assert w.run(max_usd=5).not_done > 0
    w.forget_calls()
    if change == "planted settings":
        w.config["planted"]["size"] = 20
    else:
        answers = w.folder / "answers.jsonl"
        answers.write_text(answers.read_text().replace("crates", "barrels"))
    before = tree(w.folder)
    for start in (w.plan, w.run):
        with pytest.raises(CalibrationChanged, match="planted" if change == "planted settings" else "answers"):
            start()
    assert w.calls() == [] and tree(w.folder) == before


@pytest.mark.parametrize(
    ("good", "without_number", "enough"),
    [(19, False, False), (20, True, False), (20, False, True)],
    ids=["19 good answers", "20 but one with no number to change", "20 good answers"],
)
def test_a_run_without_20_good_answers_for_the_target_is_refused_before_any_call(
    tmp_path: Path, good: int, without_number: bool, enough: bool
) -> None:
    w = PlantedWorld(tmp_path, good=good)
    if without_number:
        w.reword("good-3", "1,250 crates", "crates")
    w.write()
    before = tree(tmp_path)
    if enough:
        assert w.plan().judge_calls == 80
        return
    for start in (w.plan, w.run):
        with pytest.raises(InvalidCalibration):
            start()
    assert w.calls() == [] and tree(tmp_path) == before


# --- command line -----------------------------------------------------------------------------------------------------


class CliApi:
    """The real api on the world's fake judges; keeps the requests the command line made."""

    def __init__(self, world: World) -> None:
        self.world = world
        self.requests: list[api.CalibrateRequest] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(api, name)

    def judge_check(self, root: Path, request: api.CalibrateRequest, env: Any) -> api.CheckOutcome:
        self.requests.append(request)
        return api.judge_check(root, request, env, runtime=self.world.runtime())

    def plan_judge_check(self, root: Path, request: api.CalibrateRequest, env: Any) -> api.CheckPlan:
        self.requests.append(request)
        return api.plan_judge_check(root, request, env, runtime=self.world.runtime())


@pytest.fixture
def world(tmp_path: Path) -> World:
    """20 questions, each with an original and a copy the candidate drops further: 80 verdicts at $1."""
    w = World(tmp_path)
    w.config["usd_per_answer"] = 0.05
    w.kind("number", 20, 20, 30)
    w.write()
    return w


@pytest.fixture
def cli_api(world: World, monkeypatch: pytest.MonkeyPatch) -> CliApi:
    made = CliApi(world)
    monkeypatch.setattr(commands, "real_api", made)
    monkeypatch.setattr(env, "run_env", lambda root: {})
    return made


def calibrate(world: World, *flags: str) -> int:
    return run_cli(["judge-check", "calibrate", "--config", str(world.config_path), *flags], root=world.root)


def test_the_command_prints_where_it_wrote_what_it_judged_and_what_it_chose(
    world: World, cli_api: CliApi, capsys: pytest.CaptureFixture[str]
) -> None:
    assert calibrate(world, "--max-usd", "1000", "--workers", "3") == 0
    assert cli_api.requests == [api.CalibrateRequest(config=world.config_path, max_usd=1000, workers=3)]
    out = capsys.readouterr().out
    assert str(world.folder) in out.splitlines()
    assert "80 done, 0 not done" in out
    choice = world.choice()
    assert choice["chosen"] == B and choice["reason"] in out
    for name in ("calibrate.json", "calibrate.md"):
        assert str(world.folder / "checks" / name) in out
    assert "stopped:" not in out


def test_the_dry_run_command_prints_the_count_and_the_cost_and_writes_nothing(
    world: World, cli_api: CliApi, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    before = tree(tmp_path)
    assert calibrate(world, "--dry-run") == 0
    out = capsys.readouterr().out
    assert "80 answers to judge" in out and "$4.00" in out
    assert world.calls() == [] and tree(tmp_path) == before


def test_a_command_stopped_by_its_cap_says_it_is_not_finished_and_exits_1(
    world: World, cli_api: CliApi, capsys: pytest.CaptureFixture[str]
) -> None:
    assert calibrate(world, "--max-usd", "10", "--workers", "1") == 1
    out = capsys.readouterr().out
    assert "stopped:" in out and "not finished" in out
    assert "none is better" not in out


def test_a_config_error_exits_2_and_names_the_config(
    world: World, cli_api: CliApi, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    world.config["sede"] = 1
    world.write()
    before = tree(tmp_path)
    for flags in ([], ["--dry-run"]):
        assert calibrate(world, *flags) == 2
        assert "calibrate.toml" in capsys.readouterr().err
    assert world.calls() == [] and tree(tmp_path) == before
