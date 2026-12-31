"""A whole `webench judge-check calibrate`, offline: the example files in docs/examples/calibrate/, two made-up judges
and the real command line, from the dry run to the final choice. No key and no paid call.

    uv run pytest tests/test_calibrate_example.py
"""

import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import FakeClock
from tests.judge_fakes import FakeJudge, dims, scorer
from webench import api
from webench.cli import commands, env
from webench.cli.__main__ import run as webench
from webench.scoring.judge_shapes import EvidenceLike, JudgeInput, Judgement

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = "docs/examples/calibrate"


class MadeUpJudge(FakeJudge):
    """Reads answers such as "6 x 40 = 240 crates." and scores them 9 of 10, or 3 when it notices a wrong total. The
    careful judge checks the whole total; the hasty one only its last digit."""

    def score(self, item: JudgeInput, evidence: EvidenceLike) -> Judgement:
        count, each, total = map(int, re.findall(r"\d+", item.answer))
        error = total - count * each
        noticed = error != 0 if self.version == "careful-judge" else error % 10 != 0
        self.judgements[item.answer] = dims(*[3 if noticed else 9] * 5)
        return super().score(item, evidence)


class OfflineApi:
    """The real api, with the made-up judges in place of the ones that call models."""

    runtime = api.Runtime(
        judges=lambda env, policy, version: scorer(MadeUpJudge(version), policy=policy), clock=FakeClock()
    )

    def __getattr__(self, name: str) -> Any:
        return getattr(api, name)

    def judge_check(self, root: Path, request: api.CalibrateRequest, env: Any) -> api.CheckOutcome:
        return api.judge_check(root, request, env, runtime=self.runtime)

    def plan_judge_check(self, root: Path, request: api.CalibrateRequest, env: Any) -> api.CheckPlan:
        return api.plan_judge_check(root, request, env, runtime=self.runtime)


def test_the_example_chooses_the_judge_that_notices_every_wrong_number(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(commands, "real_api", OfflineApi())
    monkeypatch.setattr(env, "run_env", lambda root: {})
    shutil.copytree(ROOT / EXAMPLE, tmp_path / EXAMPLE)
    command = ["judge-check", "calibrate", "--config", str(tmp_path / EXAMPLE / "calibrate.toml")]
    folder = tmp_path / "runs" / "v3" / "calibrate-example"

    assert webench([*command, "--dry-run"], root=tmp_path) == 0
    assert "100 answers to judge" in capsys.readouterr().out  # 50 answers, two judges
    assert not folder.exists()

    assert webench(command, root=tmp_path) == 0
    assert "100 done, 0 not done" in capsys.readouterr().out
    report = json.loads((folder / "checks" / "calibrate.json").read_text())
    lines = report["candidates"]["careful-judge"]["lines"]
    assert {name: line["verdict"] for name, line in lines.items()} == {
        "number": "better",
        "undamaged": "not shown",
        "right_wrong": "too few questions",
    }
    # every wrong total falls from 90 to 30 for the careful judge, every second one for the hasty judge
    number = [lines["number"][field] for field in ("questions", "reference", "candidate", "difference")]
    assert number == pytest.approx([22, 30.0, 60.0, 30.0])
    choice = json.loads((folder / "choice.json").read_text())
    assert (choice["chosen"], choice["reference"]) == ("careful-judge", "hasty-judge")
    assert (folder / "checks" / "calibrate.md").read_text().startswith("# Judge check: calibrate")


def test_the_readme_names_the_command_that_runs_the_example() -> None:
    assert "pytest tests/test_calibrate_example.py" in (ROOT / "README.md").read_text()
