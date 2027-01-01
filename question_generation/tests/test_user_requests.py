"""Questions from people's requests: what is kept, what is dropped, and what a second run asks again."""

import asyncio
import json
import sys
from pathlib import Path

import pytest
from conftest import TODAY, FakeLLM

from question_generation import cli, merge, user_requests
from question_generation.records import Json
from question_generation.user_requests import Request

REQUESTS: list[Request] = [
    {"id": "r1", "query": "parking permits near my flat in Leeds"},
    {"id": "r2", "query": "visa rules for a nurse moving to Oslo"},
]
LABEL = {"usable": True, "facts": 4, "pages": 3, "long": False, "hour": False, "recent": True, "category": "gov/legal"}


def models(label: Json | None = None, written: Json | None = None) -> FakeLLM:
    return FakeLLM(
        {
            "label": json.dumps(LABEL | (label or {})),
            "write": json.dumps(written or {"query": "resident parking permit cost in York", "skip": False}),
        }
    )


def built(llm: FakeLLM, out: Path, *, money: bool = True) -> list[Json]:
    return asyncio.run(user_requests.build(llm, REQUESTS, out, today=TODAY, concurrency=2, may_spend=lambda: money))


def kept(out: Path) -> list[Json]:
    return [json.loads(line) for line in (out / user_requests.KEPT_FILE).read_text().splitlines()]


def test_the_families_take_turns_and_no_file_holds_the_persons_words(tmp_path: Path) -> None:
    built(models(), tmp_path)
    assert [row["writer_model"] for row in kept(tmp_path)] == ["claude-sonnet-5-5", "gpt-6.1-sol"]
    assert [row["request_id"] for row in kept(tmp_path)] == ["r1", "r2"]
    written = "".join(path.read_text() for path in tmp_path.iterdir())
    assert not any(request["query"] in written for request in REQUESTS)


def test_the_label_decides_tool_and_freshness(tmp_path: Path) -> None:
    built(models({"long": True, "recent": False}), tmp_path)
    assert {(row["tool"], row["freshness"]) for row in kept(tmp_path)} == {("research", "evergreen")}


@pytest.mark.parametrize(
    ("label", "reason"),
    [
        ({"usable": False}, "not_usable"),
        ({"category": "cooking"}, "not_usable"),
        ({"hour": True}, "changes_by_the_day"),
        ({"facts": 2}, "too_small"),
        ({"pages": 1}, "too_small"),
    ],
)
def test_an_unfit_request_is_never_sent_to_a_writer(tmp_path: Path, label: Json, reason: str) -> None:
    llm = models(label)
    assert {made["reason"] for made in built(llm, tmp_path)} == {reason}
    assert {stage for _, _, _, stage, _ in llm.calls} == {"label"} and kept(tmp_path) == []


def test_a_request_the_writer_skips_makes_no_question(tmp_path: Path) -> None:
    assert {made["reason"] for made in built(models(written={"skip": True}), tmp_path)} == {"writer_skipped"}


def test_a_second_run_pays_for_nothing_that_has_an_outcome(tmp_path: Path) -> None:
    built(models(), tmp_path)
    first, again = kept(tmp_path), models()
    built(again, tmp_path)
    assert again.calls == [] and kept(tmp_path) == first


def test_a_failed_call_is_tried_again(tmp_path: Path) -> None:
    broken = FakeLLM({"label": "RAISE"})
    assert {made["reason"] for made in built(broken, tmp_path)} == {"error"}
    built(models(), tmp_path)
    assert len(kept(tmp_path)) == len(REQUESTS)


def test_no_request_starts_once_the_money_is_spent(tmp_path: Path) -> None:
    llm = models()
    assert built(llm, tmp_path, money=False) == [] and llm.calls == []


class SlowLLM(FakeLLM):
    """Gives way before it answers, as a real call does."""

    async def ask(self, family: str, model: str, prompt: str, stage: str, max_tokens: int = 1500) -> str:
        await asyncio.sleep(0)
        return await super().ask(family, model, prompt, stage, max_tokens)


def test_the_cap_is_read_again_before_each_request(tmp_path: Path) -> None:
    """Checked for all requests at the start, it would let every one through before any had cost anything."""
    llm = SlowLLM(models({"usable": False}).replies)
    asyncio.run(
        user_requests.build(llm, REQUESTS, tmp_path, today=TODAY, concurrency=1, may_spend=lambda: not llm.calls)
    )
    assert len(llm.calls) == 1


def test_a_reply_that_quotes_the_person_is_not_written_down(tmp_path: Path) -> None:
    built(FakeLLM({"label": f"I can't label {REQUESTS[0]['query']}"}), tmp_path)
    assert REQUESTS[0]["query"] not in (tmp_path / user_requests.OUTCOMES_FILE).read_text()


def test_merge_reads_the_questions(tmp_path: Path) -> None:
    built(models(written={"query": "resident parking permit cost in York"}), tmp_path / "build")
    rows = merge.merge(
        [merge.load_build(tmp_path / "build")], tmp_path / "set", per_tool=1, seed=0, exclude=[], drop_overlap=True
    )
    assert [row["query"] for row in rows] == ["resident parking permit cost in York"]


@pytest.mark.parametrize(
    ("lines", "says"),
    [
        ([{"id": "r1"}], "needs ['query'] as text"),
        ([{"id": "r1", "query": "a"}, {"id": "r1", "query": "b"}], "two requests have the same id"),
    ],
)
def test_an_unusable_file_stops_before_any_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lines: list[Json], says: str
) -> None:
    path = tmp_path / "requests.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    monkeypatch.setattr(
        sys,
        "argv",
        ["question-generation", "requests", "--requests", str(path), "--out", str(tmp_path / "out")]
        + ["--max-usd", "1"],
    )
    with pytest.raises(SystemExit, match=says.replace("[", r"\[").replace("]", r"\]")):
        cli.main()
