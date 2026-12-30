"""``webench questions answers``: saved answers for a count, each with its own log, none to a closed question."""

from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import SCORER, agent_config, agent_response, prompt, response, verdict
from webench.api import questions
from webench.cli import __main__ as cli
from webench.cli import env
from webench.cli.settings import Webench
from webench.models import Prompt, Response, Verdict
from webench.questions.answers import SavedAnswer
from webench.questions.overlap import OverlapReport, overlap_report
from webench.questions.register import Question, QuestionUse, Use, registered
from webench.store import FolderSink, RunFolder, append_jsonl, prompts_bytes, read_jsonl
from webench.vendors.models import VendorOutput

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "exa.research@high"
CLOSED = "How much did the town of Kellmark spend on libraries last year?"
CLOSED_PAGE = "https://example.org/kellmark/budget"


@pytest.fixture(autouse=True)
def _no_key_files(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(env, "run_env", lambda root: {})


@pytest.fixture
def register(tmp_path: Path) -> Path:
    path = tmp_path / "register.jsonl"
    closed = registered(Question(id="closed", query=CLOSED, source_url=CLOSED_PAGE))
    append_jsonl(path, QuestionUse(use="closed", subjects=("final",), on=date(2026, 1, 5), questions=(closed,)))
    return path


def saved_run(root: Path, questions: Sequence[Prompt], responses: Sequence[Response]) -> RunFolder:
    root.mkdir(parents=True)
    folder = RunFolder(root)
    folder.prompts.write_bytes(prompts_bytes(questions))
    for one in responses:
        FolderSink(folder).append_response(one)
    return folder


def save_output(folder: RunFolder, of: Response, said: str) -> None:
    output = VendorOutput(vendor="exa", tool="research", response=said, latency_s=1.0)
    FolderSink(folder).append_raw(of.vendor_config_hash, of.response_id, output.model_dump(mode="json"))


def save_verdict(folder: RunFolder, scored: Verdict) -> None:
    folder.verdicts(SCORER).parent.mkdir(exist_ok=True)
    append_jsonl(folder.verdicts(SCORER), scored)


def answers(register: Path, *runs: Path) -> list[SavedAnswer]:
    out = register.parent / "answers.jsonl"
    argv = ["questions", "answers", "--register", str(register), "--out", str(out)]
    assert cli.run([*argv, *(word for run in runs for word in ("--run", str(run)))], root=ROOT) == 0
    return read_jsonl(out, SavedAnswer)


def test_no_answer_to_a_closed_question_gets_into_a_count_whatever_the_folder_is_called(
    register: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    asked = [
        prompt("free", text="What is a tram?"),
        prompt("closed"),
        prompt("copied", text=CLOSED.upper()),
        prompt("same-page", text="Who chairs the harbour board?", url=CLOSED_PAGE),
    ]
    run = saved_run(tmp_path / "everyday-development", asked, [response(one.id) for one in asked])
    assert [answer.prompt.id for answer in answers(register, run.root)] == ["free"]
    said = capsys.readouterr().out
    assert "compared with: final" in said and "left out: 2 to closed questions, 1 to questions close to one" in said


def test_a_register_that_closes_nothing_is_named_as_such(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "register.jsonl"
    append_jsonl(path, QuestionUse(use="built", subjects=("table",), on=date(2026, 1, 5), none_because="by hand"))
    run = saved_run(tmp_path / "run", [prompt("q1")], [response("q1")])
    assert len(answers(path, run.root)) == 1
    assert "none, so no question counts as closed" in capsys.readouterr().out


def test_a_question_a_check_calls_closed_is_never_in_a_count(tmp_path: Path) -> None:
    def used(use: Use, texts: Sequence[str]) -> QuestionUse:
        questions = tuple(registered(Question(id=text, query=text)) for text in texts)
        return QuestionUse(use=use, subjects=("x",), on=date(2026, 1, 5), questions=questions)

    path = tmp_path / "register.jsonl"
    leads = "What is the name of the person who currently"
    lists = [f"{verb} town{i} harbour cranes, by year built" for verb in ("List", "Count", "Map") for i in range(20)]
    others = [f"{leads} {verb} the organisation in town{i}?" for verb in ("leads", "audits", "owns") for i in range(20)]
    append_jsonl(path, used("closed", [f"{leads} leads the Kellmark Lighthouse Trust?", *lists]))
    append_jsonl(path, used("built", others))
    asked = [prompt("new", text="Kellmark Lighthouse Trust: its chair, please"), prompt("free")]
    run = saved_run(tmp_path / "run", asked, [response("new"), response("free")])
    assert cli.run(["questions", "check", "--register", str(path), "--questions", str(run.root)], root=ROOT) == 1
    assert [answer.prompt.id for answer in answers(path, run.root)] == ["free"]


def test_an_answer_saved_while_the_run_is_read_is_not_counted(
    register: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = saved_run(tmp_path / "run", [prompt("free"), prompt("closed")], [response("free")])

    def meanwhile(*args: Any, **given: Any) -> OverlapReport:
        FolderSink(run).append_response(response("closed"))
        return overlap_report(*args, **given)

    monkeypatch.setattr(questions, "overlap_report", meanwhile)
    assert [answer.prompt.id for answer in answers(register, run.root)] == ["free"]


def test_an_answer_comes_with_its_own_log_and_score_not_its_first_tries(register: Path, tmp_path: Path) -> None:
    first, final = response("q1", status="vendor_error"), response("q1")
    run = saved_run(tmp_path / "run", [prompt("q1")], [first, final])
    save_output(run, first, "the first try")
    save_output(run, final, "the answer that counts")
    save_verdict(run, verdict(first, coverage=1.0))
    (answer,) = answers(register, run.root)
    assert answer.response == final and answer.verdict is None
    assert answer.output is not None and answer.output.response == "the answer that counts"


def test_an_answer_without_a_log_says_so_and_borrows_none(
    register: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first, final = response("q1", status="vendor_error"), response("q1")
    run = saved_run(tmp_path / "run", [prompt("q1")], [first, final])
    save_output(run, first, "the first try")
    (answer,) = answers(register, run.root)
    assert answer.output is None and not answer.logged
    assert "1 has no log" in capsys.readouterr().out


def test_an_agents_log_is_the_steps_it_took(register: Path, tmp_path: Path) -> None:
    run = saved_run(tmp_path / "run", [prompt("q1")], [agent_response("q1", agent_config())])
    (answer,) = answers(register, run.root)
    assert answer.logged and [step.kind for step in answer.response.steps] == ["model_turn", "web_call", "model_turn"]


def test_an_answer_still_pending_is_not_one_yet(register: Path, tmp_path: Path) -> None:
    run = saved_run(tmp_path / "run", [prompt("q1"), prompt("q2")], [response("q1", status="pending"), response("q2")])
    assert [answer.prompt.id for answer in answers(register, run.root)] == ["q2"]


def test_the_same_run_under_another_name_is_not_counted_twice(register: Path, tmp_path: Path) -> None:
    run = saved_run(tmp_path / "run", [prompt("q1")], [response("q1", CONFIG)])
    (tmp_path / "linked").symlink_to(run.root)
    argv = ["questions", "answers", "--register", str(register), "--out", str(tmp_path / "out.jsonl")]
    assert cli.run([*argv, "--run", str(run.root), "--run", str(tmp_path / "linked")], root=ROOT) == 2
    assert not (tmp_path / "out.jsonl").exists()


def test_a_copy_made_before_every_question_was_asked_again_is_refused(register: Path, tmp_path: Path) -> None:
    first = response("q1", status="vendor_error")
    copy = saved_run(tmp_path / "copy", [prompt("q1")], [first])
    run = saved_run(tmp_path / "run", [prompt("q1")], [first, response("q1")])
    argv = ["questions", "answers", "--register", str(register), "--out", str(tmp_path / "out.jsonl")]
    assert cli.run([*argv, "--run", str(copy.root), str(run.root)], root=ROOT) == 2


def test_scores_of_two_scorers_are_not_counted_together(register: Path, tmp_path: Path) -> None:
    runs = []
    for scorer in ("judge-a", "judge-b"):
        scored = response("q1")
        run = saved_run(tmp_path / scorer, [prompt("q1")], [scored])
        run.verdicts(scorer).parent.mkdir()
        append_jsonl(run.verdicts(scorer), verdict(scored, coverage=1.0).model_copy(update={"scorer_version": scorer}))
        runs.append(str(run.root))
    argv = ["questions", "answers", "--register", str(register), "--out", str(tmp_path / "out.jsonl")]
    assert cli.run([*argv, "--run", *runs], root=ROOT) == 2
    assert cli.run([*argv, "--run", runs[0]], root=ROOT) == 0


def test_out_never_replaces_a_run_or_the_register(register: Path, tmp_path: Path) -> None:
    run = saved_run(tmp_path / "run", [prompt("q1")], [response("q1")])
    argv = ["questions", "answers", "--register", str(register), "--run", str(run.root), "--out"]
    for out in (register, run.responses):
        before = out.read_bytes()
        assert cli.run([*argv, str(out)], root=ROOT) == 2
        assert out.read_bytes() == before


def test_an_output_that_cannot_be_read_is_named_without_its_text_and_a_closed_one_is_not_opened(
    register: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    free, closed = response("q1"), response("closed")
    run = saved_run(tmp_path / "run", [prompt("q1"), prompt("closed")], [free, closed])
    FolderSink(run).append_raw(closed.vendor_config_hash, closed.response_id, {"query": CLOSED})
    assert len(answers(register, run.root)) == 1
    FolderSink(run).append_raw(free.vendor_config_hash, free.response_id, {"query": CLOSED})
    argv = ["questions", "answers", "--register", str(register), "--out", str(tmp_path / "out.jsonl")]
    assert cli.run([*argv, "--run", str(run.root)], root=ROOT) == 2
    said = capsys.readouterr().err
    assert free.response_id in said and "Kellmark" not in said


def test_other_commands_still_read_one_run(tmp_path: Path) -> None:
    settings = Webench(_cli_parse_args=cli.join_lists(["run", "--run", "runs/x", "search"]))
    assert settings.run is not None and settings.run.run == Path("runs/x")


def test_runs_are_read_with_a_register_or_not_at_all(register: Path, tmp_path: Path) -> None:
    run = saved_run(tmp_path / "run", [prompt("q1")], [response("q1")])
    argv = ["questions", "answers", "--out", str(tmp_path / "out.jsonl"), "--run"]
    assert cli.run([*argv, str(run.root), "--register", str(tmp_path / "none.jsonl")], root=ROOT) == 2
    assert cli.run([*argv, str(tmp_path / "no-run"), "--register", str(register)], root=ROOT) == 2
    assert not (tmp_path / "out.jsonl").exists()


@pytest.mark.parametrize("flag", ["--register", "--out"])
def test_a_folder_or_an_s3_location_is_no_file_to_read_or_write(
    register: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], flag: str
) -> None:
    run = saved_run(tmp_path / "run", [prompt("q1")], [response("q1")])
    for given in (str(tmp_path), "s3://bucket/file.jsonl"):
        named = {"--register": str(register), "--out": str(tmp_path / "out.jsonl")} | {flag: given}
        argv = [word for item in named.items() for word in item]
        assert cli.run(["questions", "answers", "--run", str(run.root), *argv], root=ROOT) == 2
        assert f"{flag} {given}" in capsys.readouterr().err
