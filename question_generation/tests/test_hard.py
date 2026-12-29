"""The hard filter: a question stays only if two assistants' own searches each leave part of its answer unfound."""

import asyncio
import json
from pathlib import Path

import pytest

from question_generation import cli, hard, merge
from question_generation.assistants import Answer, UnfinishedAnswer
from question_generation.llm import Spend
from question_generation.pages import Fetched
from question_generation.records import Json

PAGE = "The invented widget weighs 4 kg and costs 9 euros. " * 6


class FakeAssistants:
    """Answers with the family's name; a family mapped to an error raises it."""

    def __init__(self, down: str | None = None, error: Exception | None = None) -> None:
        self.down = down
        self.error = error or RuntimeError("API down")
        self.asked: list[tuple[str, str]] = []

    async def answer(self, family: str, model: str, prompt: str) -> Answer:
        self.asked.append((family, prompt))
        if family == self.down:
            raise self.error
        return Answer(f"answer by {family}", 2)


class FakeMarker:
    """Marks each family's answer with the marks it was given."""

    def __init__(self, marks: dict[str, list[str]]) -> None:
        self.marks = marks
        self.families: list[str] = []

    async def ask(self, family: str, model: str, prompt: str, stage: str, max_tokens: int = 1500) -> str:
        self.families.append(family)
        solver = next(f for f in self.marks if f"answer by {f}" in prompt)
        return json.dumps({"items": [{"item": "x", "mark": m} for m in self.marks[solver]]})


def question(rid: str = "v2:search:a", tool: str = "search", url: str = "https://example.com/a") -> Json:
    return {
        "id": rid,
        "tool": tool,
        "category": "shopping",
        "query": "How heavy is the invented widget, and what does it cost?",
        "reference_date": "2026-11-24",
        "source_url": url,
    }


def verdict(claude: list[str], gpt: list[str], page: str = PAGE, down: str | None = None) -> hard.HardRow:
    marker = FakeMarker({"anthropic": claude, "openai": gpt})
    return asyncio.run(hard.judge(FakeAssistants(down), marker, question(), page))


def test_a_question_both_assistants_leave_unfinished_is_hard() -> None:
    row = verdict(["right", "missing"], ["wrong", "missing"])
    assert (row["hard"], row["reason"]) == (True, None)
    assert [t["found_share"] for t in row["tries"]] == [0.5, 0.0]
    assert hard.best(row) == 0.5


def test_the_second_assistant_is_not_paid_for_once_the_first_settles_it() -> None:
    row = verdict(["right"] * 4 + ["missing"], ["missing"])
    assert (row["hard"], row["reason"]) == (False, "found")
    assert [t["family"] for t in row["tries"]] == ["anthropic"]


def test_a_question_only_the_second_assistant_settles_is_not_hard() -> None:
    row = verdict(["missing"], ["right"])
    assert (row["hard"], row["reason"], len(row["tries"])) == (False, "found", 2)


def test_items_the_page_does_not_settle_count_for_nobody() -> None:
    assert hard.found_share([{"mark": "right"}, {"mark": "unclear"}]) == 1.0
    row = verdict(["unclear", "unclear"], ["missing"])
    assert (row["hard"], row["reason"]) == (False, "not_checkable")


def test_a_mark_outside_the_list_is_an_error_not_a_miss() -> None:
    row = verdict(["right", "maybe"], ["missing"])
    assert (row["hard"], row["reason"]) == (False, "error")
    assert "maybe" in row["error"]


def test_a_page_that_no_longer_opens_leaves_the_question_out_unpaid() -> None:
    assistants = FakeAssistants()
    row = asyncio.run(hard.judge(assistants, FakeMarker({}), question(), "gone"))
    assert (row["reason"], assistants.asked) == ("no_page", [])


def test_each_answer_is_marked_by_the_other_family() -> None:
    marker = FakeMarker({"anthropic": ["missing"], "openai": ["missing"]})
    asyncio.run(hard.judge(FakeAssistants(), marker, question(), PAGE))
    assert marker.families == ["openai", "anthropic"]


def test_the_assistant_never_sees_the_page_or_its_address() -> None:
    assistants = FakeAssistants()
    asyncio.run(hard.judge(assistants, FakeMarker({"anthropic": ["missing"], "openai": ["missing"]}), question(), PAGE))
    assert all("4 kg" not in prompt and "example.com" not in prompt for _, prompt in assistants.asked)


def build(folder: Path, rows: list[Json], fit: dict[str, bool] | None = None) -> Path:
    folder.mkdir()
    (folder / "kept.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if fit is not None:
        lines = [json.dumps({"id": rid, "research_fit": ok}) + "\n" for rid, ok in fit.items()]
        (folder / "research_fit.jsonl").write_text("".join(lines))
    return folder


def filter_run(
    run: Path, out: Path, assistants: FakeAssistants, marks: dict[str, list[str]], budget: int = 99, page: str = PAGE
) -> list[hard.HardRow]:
    return asyncio.run(
        hard.filter_run(
            assistants,
            FakeMarker(marks),
            run,
            out,
            {"https://example.com/a": page},
            concurrency=1,
            may_spend=lambda: len(assistants.asked) < budget,
        )
    )


HARD = {"anthropic": ["right", "missing"], "openai": ["missing", "missing"]}


def test_the_output_is_a_run_folder_that_merge_reads(tmp_path: Path) -> None:
    rows = [question("v2:search:a"), question("v2:research:b", "research"), question("v2:research:c", "research")]
    run = build(tmp_path / "run", rows, {"v2:research:b": True, "v2:research:c": False})
    assistants = FakeAssistants()
    filter_run(run, tmp_path / "hard", assistants, HARD)
    assert len(assistants.asked) == 4  # two questions, two assistants: the unfit Research one isn't paid for
    built = merge.load_build(tmp_path / "hard")
    assert [(r["id"], r["found_share"]) for r in built.rows] == [("v2:search:a", 0.5), ("v2:research:b", 0.5)]
    assert len(merge.fit_only(merge.pool([built]))["research"]) == 1


def test_a_stopped_run_goes_on_without_paying_twice(tmp_path: Path) -> None:
    run = build(tmp_path / "run", [question("v2:search:a"), question("v2:search:b"), question("v2:search:c")])
    first = FakeAssistants()
    assert [v["id"] for v in filter_run(run, tmp_path / "hard", first, HARD, budget=1)] == ["v2:search:a"]
    second = FakeAssistants()
    assert len(filter_run(run, tmp_path / "hard", second, HARD)) == 3
    assert len(second.asked) == 4
    assert filter_run(run, tmp_path / "hard", FakeAssistants(down="anthropic"), HARD)[0]["hard"]


def test_a_question_that_ended_in_an_error_is_tried_again(tmp_path: Path) -> None:
    run = build(tmp_path / "run", [question()])
    [row] = filter_run(run, tmp_path / "hard", FakeAssistants(down="openai"), HARD)
    assert (row["reason"], row["error"]) == ("error", "API down")
    [row] = filter_run(run, tmp_path / "hard", FakeAssistants(), HARD)
    assert row["hard"]


def test_a_retry_asks_only_the_assistant_that_has_not_answered(tmp_path: Path) -> None:
    run = build(tmp_path / "run", [question()])
    filter_run(run, tmp_path / "hard", FakeAssistants(down="openai"), HARD)
    again = FakeAssistants()
    [row] = filter_run(run, tmp_path / "hard", again, HARD)
    assert [family for family, _ in again.asked] == ["openai"]
    assert [(t["family"], t["found_share"]) for t in row["tries"]] == [("anthropic", 0.5), ("openai", 0.0)]


def test_a_question_an_assistant_cannot_finish_is_left_out_and_never_paid_for_again(tmp_path: Path) -> None:
    run = build(tmp_path / "run", [question()])
    stuck = FakeAssistants(down="openai", error=UnfinishedAnswer("still searching"))
    [row] = filter_run(run, tmp_path / "hard", stuck, HARD)
    assert (row["hard"], row["reason"]) == (False, "unfinished")
    again = FakeAssistants()
    filter_run(run, tmp_path / "hard", again, HARD)
    assert again.asked == []


def test_a_page_that_did_not_open_is_tried_again(tmp_path: Path) -> None:
    run = build(tmp_path / "run", [question()])
    assert filter_run(run, tmp_path / "hard", FakeAssistants(), HARD, page="")[0]["reason"] == "no_page"
    assert filter_run(run, tmp_path / "hard", FakeAssistants(), HARD)[0]["hard"]


@pytest.mark.parametrize("folder", ["run", "another build"])
def test_a_folder_that_holds_a_build_is_never_written_over(tmp_path: Path, folder: str) -> None:
    run = build(tmp_path / "run", [question("v2:search:a"), question("v2:search:b")])
    out = run if folder == "run" else build(tmp_path / folder, [question("v2:search:c")])
    before, assistants = (out / "kept.jsonl").read_text(), FakeAssistants()
    with pytest.raises(FileExistsError, match="--out"):
        filter_run(run, out, assistants, HARD)
    assert ((out / "kept.jsonl").read_text(), assistants.asked) == (before, [])


def test_a_run_stopped_before_its_first_verdict_goes_on_in_its_folder(tmp_path: Path) -> None:
    run = build(tmp_path / "run", [question()])
    assert filter_run(run, tmp_path / "hard", FakeAssistants(), HARD, budget=0) == []
    assert filter_run(run, tmp_path / "hard", FakeAssistants(), HARD)[0]["hard"]


def test_a_verdict_cut_short_by_a_crash_is_asked_again(tmp_path: Path) -> None:
    run = build(tmp_path / "run", [question("v2:search:a"), question("v2:search:b")])
    filter_run(run, tmp_path / "hard", FakeAssistants(), HARD)
    verdicts = tmp_path / "hard" / hard.HARD_FILE
    verdicts.write_text(verdicts.read_text()[:-20])
    again = FakeAssistants()
    assert [row["hard"] for row in filter_run(run, tmp_path / "hard", again, HARD)] == [True, True]
    assert len(again.asked) == 2
    assert [json.loads(line)["id"] for line in verdicts.read_text().splitlines()] == ["v2:search:a", "v2:search:b"]


def test_the_command_stops_at_its_cap_and_says_what_is_left(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Billed(FakeAssistants):
        def __init__(self, spend: Spend) -> None:
            super().__init__()
            self.spend = spend

        async def answer(self, family: str, model: str, prompt: str) -> Answer:
            self.spend.usd["search"] += 1.0
            return await super().answer(family, model, prompt)

    async def fetch(urls: list[str]) -> Fetched:
        return Fetched(dict.fromkeys(urls, PAGE), frozenset())

    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(name, "unused")
    monkeypatch.setattr(cli, "Assistants", Billed)
    monkeypatch.setattr(cli, "LLM", lambda spend, concurrency: FakeMarker(HARD))
    monkeypatch.setattr(cli, "fetch_pages", fetch)
    run = build(tmp_path / "run", [question("v2:search:a"), question("v2:search:b")])
    (run / "events.jsonl").write_text("")
    argv = ["hard", "--run", str(run), "--out", str(tmp_path / "hard"), "--concurrency", "1", "--max-usd"]
    with pytest.raises(SystemExit, match="1 questions have no verdict yet"):
        cli.run_hard(cli.command([*argv, "1.5"]))
    cli.run_hard(cli.command([*argv, "9"]))
    assert len((tmp_path / "hard" / "kept.jsonl").read_text().splitlines()) == 2


@pytest.mark.parametrize("mark", hard.MARKS)
def test_the_marker_is_told_every_mark(mark: str) -> None:
    assert f"- {mark}:" in hard.MARK_PROMPT
