"""The hard filter: a question stays only if two assistants' own searches each leave part of its answer unfound."""

import asyncio
import json
from pathlib import Path

import pytest

from question_generation import hard, merge
from question_generation.assistants import Answer
from question_generation.records import Json

PAGE = "The invented widget weighs 4 kg and costs 9 euros. " * 6


class FakeAssistants:
    """Answers with the family's name; a family mapped to an error raises it."""

    def __init__(self, down: str | None = None) -> None:
        self.down = down
        self.asked: list[tuple[str, str]] = []

    async def answer(self, family: str, model: str, prompt: str) -> Answer:
        self.asked.append((family, prompt))
        if family == self.down:
            raise RuntimeError("API down")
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
    run: Path, out: Path, assistants: FakeAssistants, marks: dict[str, list[str]], budget: int = 99
) -> list[hard.HardRow]:
    return asyncio.run(
        hard.filter_run(
            assistants,
            FakeMarker(marks),
            run,
            out,
            {"https://example.com/a": PAGE},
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


@pytest.mark.parametrize("mark", hard.MARKS)
def test_the_marker_is_told_every_mark(mark: str) -> None:
    assert f"- {mark}:" in hard.MARK_PROMPT
