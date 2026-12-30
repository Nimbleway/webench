"""Reading a set against written reasons: what is left out, what is logged, and what a second run asks."""

import asyncio
import json
from pathlib import Path

import pytest

from question_generation import cli, review
from question_generation.records import Json

QUESTIONS = [
    {"id": "q1", "tool": "search", "query": "When did the invented bridge open?"},
    {"id": "q2", "tool": "research", "query": "Write me a poem about bridges"},
]


class ReaderLLM:
    """Replies per family and question text; a missing reply raises, as an API error would."""

    def __init__(self, reasons: dict[tuple[str, str], str]) -> None:
        self.reasons = reasons
        self.asked: list[tuple[str, str]] = []

    async def ask(self, family: str, model: str, prompt: str, stage: str, max_tokens: int = 1500) -> str:
        question = next(q["id"] for q in QUESTIONS if q["query"] in prompt)
        self.asked.append((family, question))
        return json.dumps({"why": "a sentence", "reason": self.reasons[family, question]})


def both(first: str, second: str) -> dict[tuple[str, str], str]:
    """Both families give ``first`` for q1 and ``second`` for q2."""
    return {(f, q): r for f in ("anthropic", "openai") for q, r in (("q1", first), ("q2", second))}


@pytest.fixture
def source(tmp_path: Path) -> Path:
    path = tmp_path / "set" / "questions.jsonl"
    path.parent.mkdir()
    path.write_text("".join(json.dumps(q) + "\n" for q in QUESTIONS))
    return path.parent


def run(llm: ReaderLLM, source: Path, out: Path, rules: review.Rules | None = None) -> Json:
    return asyncio.run(review.review(llm, source, out, rules or review.load_rules(None), today="2026-12-30"))


def kept(out: Path) -> list[str]:
    return [json.loads(line)["id"] for line in (out / "questions.jsonl").read_text().splitlines()]


def test_a_question_a_reader_names_a_reason_for_is_left_out(source: Path, tmp_path: Path) -> None:
    reasons = both("keep", "keep") | {("openai", "q2"): "something_to_make"}
    report = run(ReaderLLM(reasons), source, tmp_path / "out")
    assert kept(tmp_path / "out") == ["q1"]
    assert report["left_out"] == [{"id": "q2", "reasons": {"gpt-6.1-sol": "something_to_make"}}]
    assert (report["reasons"], report["readers_agree"]) == ({"something_to_make": 1}, 0.5)


def test_two_readers_can_be_required(source: Path, tmp_path: Path) -> None:
    file = tmp_path / "rules.toml"
    file.write_text('readers_to_drop = 2\n[reasons]\ntaste = "It asks for an opinion."\n')
    reasons = both("keep", "keep") | {("openai", "q2"): "taste"}
    run(ReaderLLM(reasons), source, tmp_path / "out", review.load_rules(file))
    assert kept(tmp_path / "out") == ["q1", "q2"]


def test_an_unread_question_is_not_kept_and_a_second_run_asks_only_that(source: Path, tmp_path: Path) -> None:
    reasons = both("keep", "keep")
    del reasons["openai", "q2"]
    first = run(ReaderLLM(reasons), source, tmp_path / "out")
    assert (first["unread"], first["failed"], kept(tmp_path / "out")) == (["q2"], {"gpt-6.1-sol: KeyError": 1}, ["q1"])
    again = ReaderLLM(both("keep", "keep"))
    second = run(again, source, tmp_path / "out")
    assert again.asked == [("openai", "q2")]
    assert (second["unread"], kept(tmp_path / "out")) == ([], ["q1", "q2"])


def test_a_reason_nobody_wrote_down_counts_as_unread(source: Path, tmp_path: Path) -> None:
    report = run(ReaderLLM(both("keep", "boring")), source, tmp_path / "out")
    assert report["unread"] == ["q2"]


def test_a_folder_read_by_other_rules_is_refused(source: Path, tmp_path: Path) -> None:
    run(ReaderLLM(both("keep", "keep")), source, tmp_path / "out")
    file = tmp_path / "rules.toml"
    file.write_text('readers_to_drop = 1\n[reasons]\ntaste = "It asks for an opinion."\n')
    with pytest.raises(review.ReviewError, match="other rules"):
        run(ReaderLLM(both("keep", "keep")), source, tmp_path / "out", review.load_rules(file))


def test_a_question_whose_text_changed_is_never_given_its_old_reading(source: Path, tmp_path: Path) -> None:
    run(ReaderLLM(both("keep", "keep")), source, tmp_path / "out")
    edited = [QUESTIONS[0] | {"query": "When did the other bridge open?"}, QUESTIONS[1]]
    (source / "questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in edited))
    with pytest.raises(review.ReviewError, match="other questions"):
        run(ReaderLLM({}), source, tmp_path / "out")


def test_a_question_id_held_twice_is_refused(source: Path, tmp_path: Path) -> None:
    (source / "questions.jsonl").write_text((json.dumps(QUESTIONS[0]) + "\n") * 2)
    with pytest.raises(review.ReviewError, match="twice"):
        run(ReaderLLM({}), source, tmp_path / "out")


def test_a_reading_cut_off_when_a_run_was_stopped_is_asked_again(source: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    run(ReaderLLM(both("keep", "keep")), source, out)
    lines = (out / "readings.jsonl").read_text().splitlines(keepends=True)
    (out / "readings.jsonl").write_text("".join(lines[:3]) + lines[3][:20])
    again = ReaderLLM(both("keep", "keep"))
    assert run(again, source, out)["unread"] == []
    assert len(again.asked) == 1
    assert len([json.loads(line) for line in (out / "readings.jsonl").read_text().splitlines()]) == 4


@pytest.mark.parametrize("folder", [".", "reviewed"])
def test_a_folder_in_the_set_being_read_is_refused(source: Path, folder: str) -> None:
    with pytest.raises(review.ReviewError, match="another folder"):
        run(ReaderLLM({}), source, source / folder)


@pytest.mark.parametrize("text", ["", "readers_to_drop = 3\n[reasons]\na = 'b'\n", "readers_to_drop = 1\n[reasons]\n"])
def test_unusable_rules_are_refused(tmp_path: Path, text: str) -> None:
    file = tmp_path / "rules.toml"
    file.write_text(text)
    with pytest.raises(review.ReviewError, match="readers_to_drop"):
        review.load_rules(file)


def test_broken_toml_is_refused_naming_the_file(tmp_path: Path) -> None:
    file = tmp_path / "rules.toml"
    file.write_text("readers_to_drop = \n")
    with pytest.raises(review.ReviewError, match="rules.toml isn't TOML"):
        review.load_rules(file)


@pytest.mark.parametrize("text", ["{", "[]", '{"q1": "yes"}'])
def test_unusable_labels_are_refused_naming_the_file(tmp_path: Path, text: str) -> None:
    file = tmp_path / "labels.json"
    file.write_text(text)
    with pytest.raises(review.ReviewError, match="labels.json"):
        review.load_labels(file)


@pytest.mark.parametrize(("second", "ends"), [("keep", None), ("boring", "1 questions unread")])
def test_the_command_exits_with_an_error_only_while_a_question_is_unread(
    source: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    second: str,
    ends: str | None,
) -> None:
    labels = tmp_path / "labels.json"
    labels.write_text('{"q1": true}')
    monkeypatch.setattr(cli, "require_keys", lambda: None)
    monkeypatch.setattr(cli, "LLM", lambda spend, concurrency: ReaderLLM(both("needs_no_web", second)))
    flags = ["review", "--questions", str(source), "--out", str(tmp_path / "out"), "--labels", str(labels)]
    args = cli.command(flags)
    if ends:
        with pytest.raises(SystemExit, match=ends):
            cli.run_review(args)
    else:
        cli.run_review(args)
    assert '"caught": 1' in capsys.readouterr().out


def test_labels_count_what_was_caught_and_what_was_wrongly_left_out() -> None:
    report = {"ids": ["a", "b", "c", "d", "e"], "left_out": [{"id": "a"}, {"id": "b"}], "unread": ["e"]}
    dropped = {"a", "c", "e", "not in the set"}
    result = review.against_labels(report, dropped, known={"a", "b", "c", "d", *dropped})
    assert (result["caught"], result["of_dropped"], result["wrongly_left_out"], result["of_kept"]) == (1, 2, 1, 2)
    assert (result["missed_ids"], result["wrongly_left_out_ids"]) == (["c"], ["b"])
