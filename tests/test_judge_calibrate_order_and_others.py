"""`webench judge-check calibrate`: which answers a rerun judges first and which versions its final message names. And
what a calibration does with refusals and outages, `webench judge`, its repeat pass and the other judge checks don't.
Offline: fake judges, invented answers."""

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import SCORER, manifest, prompt, response, verdict
from tests.judge_fakes import FakeEvidence, FakeJudge, FakeJudgeNotConfigured, dims, scorer, vendor_of, write_run
from tests.test_judge_calibrate import A, B, C
from tests.test_judge_calibrate_decided_and_protected import fail, saved
from tests.test_judge_calibrate_max_tries import NETWORK, assert_final, compare
from tests.test_judge_calibrate_outage import DOWN, down
from tests.test_judge_check import runtime_for
from webench import api
from webench.cli import commands, env
from webench.cli.__main__ import run as run_cli
from webench.errors import ScoringStopped
from webench.scoring.judge_shapes import EvidenceLike, JudgeInput, Judgement
from webench.scoring.run import score_run
from webench.store import RunFolder

FORBIDDEN, NO_QUOTA = "HTTP 403: Forbidden", "Error code: 429 - insufficient_quota"

# --- the order of a rerun ---------------------------------------------------------------------------------------------


def test_answers_one_version_tried_twice_come_after_those_three_versions_tried_once(tmp_path: Path) -> None:
    w = compare(tmp_path, C)
    twice, once = [case["answer"] for case in w.cases[:3]], "answer number-20-copy"
    w.judges[A].raises = dict.fromkeys(twice, "timeout")  # three in a row: they stop each run, B and C get no turn
    assert w.run(workers=1).stopped
    assert w.log == [(A, answer) for answer in twice]
    fail(w, C, "number-20-copy")
    assert w.run(workers=1).stopped
    lines = [(answer, version) for version, answer in w.log]
    assert [version for answer, version in lines if answer == once] == [A, B, C]  # highest 1, sum 3
    for answer in twice:
        assert [version for said, version in lines if said == answer] == [A, A]  # highest 2, sum 2

    w.log.clear()
    w.judges[C].raises.clear()
    w.run(workers=1)
    assert w.log == [(C, once), *[(A, answer) for answer in twice]]


def test_between_answers_with_the_same_highest_count_those_with_fewer_lines_in_all_come_first(tmp_path: Path) -> None:
    w = compare(tmp_path, C)
    batch = [case["answer"] for case in w.cases[:20]]  # A's first turn
    w.judges[B].raises = dict.fromkeys(batch[:3], "timeout")
    assert w.run(workers=1).stopped
    assert w.log == [*[(A, answer) for answer in batch], *[(B, answer) for answer in batch[:3]]]

    w.log.clear()
    w.run(workers=1)
    tried = [answer for _, answer in w.log if answer in batch]
    # All have one line at most from any version: the first three two in all, the other 17 one.
    assert tried == [*batch[3:], *batch[3:], *batch[:3]]


# --- the final message ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("out_of_tries", "named"),
    [
        ({A: 2, B: 3, C: 0}, [B]),
        ({A: 3, B: 0, C: 2}, [A]),
        ({A: 3, B: 2, C: 4}, [A, C]),
        ({A: 3, B: 3, C: 3}, [A, B, C]),
    ],
    ids=["one candidate", "the reference", "two of three", "all"],
)
def test_the_final_message_names_the_versions_out_of_tries_on_too_many_answers_and_no_other(
    tmp_path: Path, out_of_tries: dict[str, int], named: list[str]
) -> None:
    w = compare(tmp_path, C, rule={"max_missing": 0.04, "max_tries": 1})  # 2 of the 60 answers
    for version, count in out_of_tries.items():
        fail(w, version, *[f"number-{i}-copy" for i in range(count)])
    out = w.run()
    assert saved(out)["out_of_tries"] == out_of_tries
    assert_final(w, out, *named)
    assert [version for version in (A, B, C) if version in str(out.result)] == named


def test_the_final_message_does_not_name_a_version_that_lacks_as_many_but_has_tries_left(tmp_path: Path) -> None:
    w = compare(tmp_path, C, rule={"max_missing": 0.04, "max_tries": 1})
    for i in range(3):
        fail(w, B, f"number-{i}-copy")
        w.judges[C].raises[f"answer number-{2 * i}"] = NETWORK  # not three in a row, and no try
    out = w.run()
    assert (saved(out)["missing"], saved(out)["out_of_tries"]) == ({A: 0, B: 3, C: 3}, {A: 0, B: 3, C: 0})
    assert_final(w, out, B)
    assert [version for version in (A, B, C) if version in str(out.result)] == [B]


# --- the other commands stay as they are ------------------------------------------------------------------------------

AUTHOR = "exa.research@high"


class RefusedAtTheThird(FakeJudge):
    """Its host refuses the third answer it is sent, whatever it says: in scoring it or in gathering its evidence."""

    def __init__(self, place: str) -> None:
        super().__init__()
        self.place = place

    def gather_evidence(self, item: JudgeInput, tools: Any = None) -> FakeEvidence:
        evidence = super().gather_evidence(item, tools)
        if self.place == "gathering" and len(self.gathered) == 3:
            raise FakeJudgeNotConfigured(FORBIDDEN)
        return evidence

    def score(self, item: JudgeInput, evidence: EvidenceLike) -> Judgement:
        if self.place == "scoring" and len(self.scored) == 2:
            self.fatal[item.answer] = FORBIDDEN
        return super().score(item, evidence)


class DownJudge(FakeJudge):
    """Its host answers nothing: every judgement comes back without a score and with this error text."""

    def __init__(self, text: str) -> None:
        super().__init__()
        self.text = text

    def score(self, item: JudgeInput, evidence: EvidenceLike) -> Judgement:
        self.judgements[item.answer] = down(self.text)
        return super().score(item, evidence)


class JudgingApi:
    """The real api on one fake judge, behind the command line."""

    def __init__(self, judge: FakeJudge) -> None:
        self.runtime = runtime_for(judge)

    def __getattr__(self, name: str) -> Any:
        return getattr(api, name)

    def judge(self, run_dir: Path, env: Any, **options: Any) -> Any:
        return api.judge(run_dir, env, runtime=self.runtime, **options)

    def judge_check(self, root: Path, request: Any, env: Any) -> Any:
        return api.judge_check(root, request, env, runtime=self.runtime)


def eight_answers(root: Path, judged: bool) -> RunFolder:
    """A run with eight answers of one vendor, each with a number to change; ``judged`` well, or not yet."""
    texts = {f"p{i}": f"Depot p{i} shipped 1,250 crates." for i in range(8)}
    made = [
        response(name, AUTHOR, response_id=f"r-{name}").model_copy(update={"text": text})
        for name, text in texts.items()
    ]
    folder = write_run(root, [prompt(name) for name in texts], made)
    folder.manifest.write_text(manifest(AUTHOR).model_dump_json())
    if judged:
        path = folder.verdicts(SCORER)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(verdict(r, coverage=9.0, factual_accuracy=9.0).model_dump_json() + "\n" for r in made))
    return folder


def verdict_lines(folder: RunFolder) -> list[dict[str, Any]]:
    rows = [json.loads(line) for path in folder.root.rglob("*.jsonl") for line in path.read_text().splitlines()]
    return [row for row in rows if "scorer_version" in row]


COMMANDS = [
    pytest.param(["judge"], False, id="judge"),
    pytest.param(["judge", "--repeat-sample", "8", "--seed", "0"], True, id="repeat pass"),
    pytest.param(["judge-check", "planted-errors", "--size", "8", "--kinds", "number"], True, id="planted-errors"),
]


@pytest.mark.parametrize(("command", "judged"), COMMANDS)
@pytest.mark.parametrize("trouble", ["refused in scoring", "refused in gathering", DOWN, NO_QUOTA])
def test_judge_its_repeat_pass_and_another_check_save_no_refusal_and_go_on_through_an_outage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    trouble: str,
    command: Sequence[str],
    judged: bool,
) -> None:
    folder = eight_answers(tmp_path, judged)
    before = verdict_lines(folder)
    monkeypatch.setattr(env, "run_env", lambda root: {})

    def run_with(judge: FakeJudge) -> tuple[int, str, list[str]]:
        """The exit code, what was printed, and the statuses of all verdicts the command has saved so far."""
        monkeypatch.setattr(commands, "real_api", JudgingApi(judge))
        code = run_cli([*command, "--run", str(folder.root), "--workers", "1"], root=tmp_path)
        lines = verdict_lines(folder)
        assert [row for row in before if row not in lines] == []
        return code, capsys.readouterr().out, [row["status"] for row in lines if row not in before]

    refused = trouble.startswith("refused in ")
    judge = RefusedAtTheThird(trouble.removeprefix("refused in ")) if refused else DownJudge(trouble)
    code, printed, statuses = run_with(judge)
    assert code == 1
    if not refused:
        assert (len(judge.scored), statuses) == (8, ["error"] * 8)
        assert "in a row" not in printed and "stopped:" not in printed
        assert re.search(r"\b0 (scored|done), 8 not (scored|done)", printed)
    else:
        assert (len(judge.gathered), statuses) == (3, ["ok", "ok"])
        assert re.search(rf"(?m)^(first reason|stopped): {FORBIDDEN}$", printed)
        assert re.search(r"\b2 (scored|done), 6 not (scored|done)", printed)

    code, printed, statuses = run_with(FakeJudge())
    assert (code, statuses.count("ok")) == (0, 8)


@pytest.mark.parametrize("place", ["scoring", "gathering"])
def test_scoring_a_run_stops_at_a_refusal_with_no_line_and_no_error_counted(tmp_path: Path, place: str) -> None:
    folder = eight_answers(tmp_path, judged=False)
    with pytest.raises(ScoringStopped) as stopped:
        score_run(folder, scorer(RefusedAtTheThird(place)), vendor_of=vendor_of, workers=1)
    summary = stopped.value.summary
    assert (summary.stopped, summary.scored, summary.errors, summary.partial) == (FORBIDDEN, 2, 0, 0)
    assert [(row["response_id"], row["status"]) for row in verdict_lines(folder)] == [("r-p0", "ok"), ("r-p1", "ok")]


def test_scoring_a_run_goes_on_when_the_judge_returns_one_failure_after_another(tmp_path: Path) -> None:
    folder = eight_answers(tmp_path, judged=False)
    judge = FakeJudge()
    for i in range(1, 7):
        judge.judgements[f"Depot p{i} shipped 1,250 crates."] = down(DOWN) if i != 5 else dims(9, errors=4)
    summary = score_run(folder, scorer(judge), vendor_of=vendor_of, workers=1)
    assert (summary.stopped, summary.scored, summary.errors, summary.partial) == (None, 2, 5, 1)
    assert [row["status"] for row in verdict_lines(folder)] == ["ok", *["error"] * 4, "partial", "error", "ok"]
