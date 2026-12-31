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
LOOK, CLAUDE, GPT = (a.model for a in (hard.FIRST_LOOK, *hard.SOLVERS))


class FakeAssistants:
    """Answers with the model's name; a model in `down` raises its error instead."""

    def __init__(self, down: dict[str, Exception] | None = None) -> None:
        self.down = down or {}
        self.asked: list[tuple[str, str]] = []

    async def answer(self, family: str, model: str, prompt: str) -> Answer:
        self.asked.append((model, prompt))
        if model in self.down:
            raise self.down[model]
        return Answer(f"answer by {model}", 2)


class FakeMarker:
    """Marks each model's answer with the marks it was given."""

    def __init__(self, marks: dict[str, list[str]]) -> None:
        self.marks = marks
        self.families: list[str] = []

    async def ask(self, family: str, model: str, prompt: str, stage: str, max_tokens: int = 1500) -> str:
        self.families.append(family)
        solver = next(m for m in self.marks if f"answer by {m}" in prompt)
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


MISSED = ["missing"]
HARD = {LOOK: MISSED, CLAUDE: ["right", "missing"], GPT: ["missing", "missing"]}


def verdict(marks: dict[str, list[str]], down: dict[str, Exception] | None = None) -> hard.HardRow:
    return asyncio.run(hard.judge(FakeAssistants(down), FakeMarker(marks), question(), PAGE))


def test_a_question_both_assistants_leave_unfinished_is_hard() -> None:
    row = verdict({LOOK: MISSED, CLAUDE: ["right", "missing"], GPT: ["wrong", "missing"]})
    assert (row["hard"], row["reason"]) == (True, None)
    assert [(t["model"], t["found_share"]) for t in row["tries"]] == [(LOOK, 0.0), (CLAUDE, 0.5), (GPT, 0.0)]
    assert hard.best(row) == 0.5


def test_a_question_the_first_look_settles_is_dropped_before_the_full_searches() -> None:
    row = verdict({LOOK: ["right"] * 4 + MISSED})
    assert (row["hard"], row["reason"], [t["model"] for t in row["tries"]]) == (False, "found", [LOOK])


def test_the_second_assistant_is_not_paid_for_once_the_first_settles_it() -> None:
    row = verdict({LOOK: MISSED, CLAUDE: ["right"] * 4 + MISSED})
    assert (row["hard"], row["reason"], [t["model"] for t in row["tries"]]) == (False, "found", [LOOK, CLAUDE])


def test_a_question_only_the_second_assistant_settles_is_not_hard() -> None:
    row = verdict({LOOK: MISSED, CLAUDE: MISSED, GPT: ["right"]})
    assert (row["hard"], row["reason"], len(row["tries"])) == (False, "found", 3)


def test_a_first_look_that_runs_out_decides_nothing() -> None:
    row = verdict(HARD, down={LOOK: UnfinishedAnswer("out of tokens")})
    assert (row["hard"], [t["model"] for t in row["tries"]]) == (True, [CLAUDE, GPT])


def test_a_failed_call_is_an_error_and_a_full_search_that_runs_out_is_final() -> None:
    assert verdict(HARD, {LOOK: RuntimeError("API down")})["reason"] == "error"
    assert verdict(HARD, {CLAUDE: UnfinishedAnswer("out of tokens")})["reason"] == "unfinished"


def test_items_the_page_does_not_settle_count_for_nobody() -> None:
    assert hard.found_share([{"mark": "right"}, {"mark": "unclear"}]) == 1.0
    row = verdict({LOOK: ["unclear", "unclear"]})
    assert (row["hard"], row["reason"]) == (False, "not_checkable")


def test_a_mark_outside_the_list_is_an_error_not_a_miss() -> None:
    row = verdict({LOOK: ["right", "maybe"]})
    assert (row["hard"], row["reason"]) == (False, "error")
    assert "maybe" in row["error"]


def test_a_page_that_no_longer_opens_leaves_the_question_out_unpaid() -> None:
    assistants = FakeAssistants()
    row = asyncio.run(hard.judge(assistants, FakeMarker({}), question(), "gone"))
    assert (row["reason"], assistants.asked) == ("no_page", [])


def test_each_answer_is_marked_by_the_other_family() -> None:
    marker = FakeMarker(HARD)
    asyncio.run(hard.judge(FakeAssistants(), marker, question(), PAGE))
    assert marker.families == ["openai", "openai", "anthropic"]


def test_the_assistant_never_sees_the_page_or_its_address() -> None:
    assistants = FakeAssistants()
    asyncio.run(hard.judge(assistants, FakeMarker(HARD), question(), PAGE))
    assert len(assistants.asked) == 3
    assert all("4 kg" not in prompt and "example.com" not in prompt for _, prompt in assistants.asked)


def build(folder: Path, rows: list[Json], fit: dict[str, bool] | None = None) -> Path:
    folder.mkdir()
    (folder / "kept.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if fit is not None:
        lines = [json.dumps({"id": rid, "research_fit": ok}) + "\n" for rid, ok in fit.items()]
        (folder / "research_fit.jsonl").write_text("".join(lines))
    return folder


def filter_run(
    run: Path, out: Path, assistants: FakeAssistants, budget: int = 99, page: str = PAGE
) -> list[hard.HardRow]:
    return asyncio.run(
        hard.filter_run(
            assistants,
            FakeMarker(HARD),
            run,
            out,
            {"https://example.com/a": page},
            concurrency=1,
            may_spend=lambda: len(assistants.asked) < budget,
        )
    )


def test_the_output_is_a_run_folder_that_merge_reads(tmp_path: Path) -> None:
    rows = [question("v2:search:a"), question("v2:research:b", "research"), question("v2:research:c", "research")]
    run = build(tmp_path / "run", rows, {"v2:research:b": True, "v2:research:c": False})
    assistants = FakeAssistants()
    filter_run(run, tmp_path / "hard", assistants)
    assert len(assistants.asked) == 6  # two questions, three tries: the unfit Research one isn't paid for
    built = merge.load_build(tmp_path / "hard")
    assert [(r["id"], r["found_share"]) for r in built.rows] == [("v2:search:a", 0.5), ("v2:research:b", 0.5)]
    assert len(merge.fit_only(merge.pool([built]))["research"]) == 1


def test_a_stopped_run_goes_on_without_paying_twice(tmp_path: Path) -> None:
    run = build(tmp_path / "run", [question("v2:search:a"), question("v2:search:b"), question("v2:search:c")])
    first = FakeAssistants()
    assert [v["id"] for v in filter_run(run, tmp_path / "hard", first, budget=1)] == ["v2:search:a"]
    second = FakeAssistants()
    assert len(filter_run(run, tmp_path / "hard", second)) == 3
    assert len(second.asked) == 6
    assert filter_run(run, tmp_path / "hard", FakeAssistants({LOOK: RuntimeError("not asked again")}))[0]["hard"]


def test_a_question_that_ended_in_an_error_is_tried_again(tmp_path: Path) -> None:
    run = build(tmp_path / "run", [question()])
    [row] = filter_run(run, tmp_path / "hard", FakeAssistants({GPT: RuntimeError("API down")}))
    assert (row["reason"], row["error"]) == ("error", "API down")
    [row] = filter_run(run, tmp_path / "hard", FakeAssistants())
    assert row["hard"]


def test_a_retry_asks_only_the_assistant_that_has_not_answered(tmp_path: Path) -> None:
    run = build(tmp_path / "run", [question()])
    filter_run(run, tmp_path / "hard", FakeAssistants({GPT: RuntimeError("API down")}))
    again = FakeAssistants()
    [row] = filter_run(run, tmp_path / "hard", again)
    assert [model for model, _ in again.asked] == [GPT]
    assert [(t["model"], t["found_share"]) for t in row["tries"]] == [(LOOK, 0.0), (CLAUDE, 0.5), (GPT, 0.0)]


def test_a_retry_takes_no_second_first_look(tmp_path: Path) -> None:
    run = build(tmp_path / "run", [question()])
    down: dict[str, Exception] = {LOOK: UnfinishedAnswer("out of tokens"), GPT: RuntimeError("API down")}
    filter_run(run, tmp_path / "hard", FakeAssistants(down))
    again = FakeAssistants()
    filter_run(run, tmp_path / "hard", again)
    assert [model for model, _ in again.asked] == [GPT]


def test_a_question_an_assistant_cannot_finish_is_left_out_and_never_paid_for_again(tmp_path: Path) -> None:
    run = build(tmp_path / "run", [question()])
    stuck = FakeAssistants({GPT: UnfinishedAnswer("still searching")})
    [row] = filter_run(run, tmp_path / "hard", stuck)
    assert (row["hard"], row["reason"]) == (False, "unfinished")
    again = FakeAssistants()
    filter_run(run, tmp_path / "hard", again)
    assert again.asked == []


def test_a_page_that_did_not_open_is_tried_again(tmp_path: Path) -> None:
    run = build(tmp_path / "run", [question()])
    assert filter_run(run, tmp_path / "hard", FakeAssistants(), page="")[0]["reason"] == "no_page"
    assert filter_run(run, tmp_path / "hard", FakeAssistants())[0]["hard"]


@pytest.mark.parametrize("folder", ["run", "another build"])
def test_a_folder_that_holds_a_build_is_never_written_over(tmp_path: Path, folder: str) -> None:
    run = build(tmp_path / "run", [question("v2:search:a"), question("v2:search:b")])
    out = run if folder == "run" else build(tmp_path / folder, [question("v2:search:c")])
    before, assistants = (out / "kept.jsonl").read_text(), FakeAssistants()
    with pytest.raises(FileExistsError, match="--out"):
        filter_run(run, out, assistants)
    assert ((out / "kept.jsonl").read_text(), assistants.asked) == (before, [])


def test_a_run_stopped_before_its_first_verdict_goes_on_in_its_folder(tmp_path: Path) -> None:
    run = build(tmp_path / "run", [question()])
    assert filter_run(run, tmp_path / "hard", FakeAssistants(), budget=0) == []
    assert filter_run(run, tmp_path / "hard", FakeAssistants())[0]["hard"]


def test_a_verdict_cut_short_by_a_crash_is_asked_again(tmp_path: Path) -> None:
    run = build(tmp_path / "run", [question("v2:search:a"), question("v2:search:b")])
    filter_run(run, tmp_path / "hard", FakeAssistants())
    verdicts = tmp_path / "hard" / hard.HARD_FILE
    verdicts.write_text(verdicts.read_text()[:-20])
    again = FakeAssistants()
    assert [row["hard"] for row in filter_run(run, tmp_path / "hard", again)] == [True, True]
    assert len(again.asked) == 3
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
