"""Recipe files and the `feeds` step: what a file may say, what is refused, and that a build follows it."""

import asyncio
import datetime as dt
import json
import random
import tomllib
from collections import Counter
from pathlib import Path

import pytest
from conftest import FakeLLM, make_event

from question_generation import builds, cli, pipeline, planning
from question_generation.feeds import Feed
from question_generation.pages import Fetched
from question_generation.pipeline import Options
from question_generation.recipes import RecipeError
from question_generation.records import Event

SHIPPED = sorted((Path(__file__).parents[1] / "recipes").glob("*.toml"))
RECIPE = """
tool = "research"
categories = ["gov/legal", "news"]
kept_per_category = 4
designs = ["breadth", "ours"]
styles = ["none", "widesearch"]
difficulties = ["hard", "medium"]
fresh_share = 0.5
[own_designs]
ours = "Ask for a list whose {entries} stand on pages of their own."
"""


def recipe(folder: Path, text: str = RECIPE) -> builds.BuildRecipe:
    path = folder / "wide_lists.toml"
    path.write_text(text)
    return builds.load(path)


def edited(key: str, line: str) -> str:
    """RECIPE with the line of ``key`` replaced."""
    return "\n".join(line if row.startswith(f"{key} =") else row for row in RECIPE.splitlines())


@pytest.mark.parametrize("path", SHIPPED, ids=lambda path: path.stem)
def test_every_shipped_recipe_loads(path: Path) -> None:
    assert builds.load(path).kept_per_category == tomllib.loads(path.read_text())["kept_per_category"]


def test_a_recipe_is_named_for_its_file_and_takes_its_categories_feeds(tmp_path: Path) -> None:
    read = recipe(tmp_path)
    assert (read.name, read.tool, read.styles) == ("wide_lists", "research", (None, "widesearch"))
    assert {feed.name for feed in read.feeds} == {
        "federal_register_rule",
        "federal_register_presdocu",
        "wikipedia_current_events",
        "bbc_world",
    }


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (edited("tool", 'tool = "extract"'), "tool .'extract'. not known"),
        (edited("categories", 'categories = ["law"]'), "categories .'law'. not known"),
        (edited("designs", 'designs = ["theirs"]'), "designs .'theirs'. not known; use any of .*'ours'"),
        (edited("designs", "designs = []"), "designs is empty"),
        (edited("styles", 'styles = ["simpleqa_verified"]'), "styles .'simpleqa_verified'. not known"),
        (edited("kept_per_category", "kept_per_category = 0"), "at least 1"),
        (edited("kept_per_category", "kept_per_category = true"), "must be a int"),
        (edited("fresh_share", "fresh_share = 1.2"), "from 0 to 1"),
        (edited("tool", 'tools = "research"'), "unknown keys .'tools'."),
        (edited("designs", ""), "needs .'designs'."),
        (edited("ours", 'breadth = "x"').replace(', "ours"', ""), "are the package's names"),
        (edited("ours", 'ours = " "'), "must each be the lines"),
        ('feeds = ["bbc_world"]\n' + RECIPE, "no feed for .'gov/legal'."),
        ('feeds = ["bbc_world", "federal_register_rule", "arxiv"]\n' + RECIPE, "no question for .'academic/research'."),
        ("tool =", "can't be read as TOML"),
    ],
)
def test_a_recipe_that_cannot_be_built_is_refused_with_the_reason(tmp_path: Path, text: str, reason: str) -> None:
    with pytest.raises(RecipeError, match=reason):
        recipe(tmp_path, text)


def test_a_plan_draws_each_of_the_recipes_values_evenly(tmp_path: Path) -> None:
    read = recipe(tmp_path)
    events = [make_event(category, f"https://example.com/{category}") for category in read.categories]
    quotas = pipeline.targets(Options(mode="smoke", out=tmp_path, recipe=read))
    assert quotas == {("research", "gov/legal"): 4, ("research", "news"): 4}
    cands = planning.plan(events, quotas, "smoke", random.Random(7), "2026-11-24", read)
    news = [cand for cand in cands if cand["category"] == "news"]
    assert len(news) == 10  # 4 kept, 2.5 written for each
    assert Counter(cand["recipe"] for cand in news) == {"breadth": 5, "ours": 5}
    assert Counter(cand["difficulty"] for cand in news) == {"hard": 5, "medium": 5}
    assert Counter(cand["style_source"] for cand in news) == {None: 5, "widesearch": 5}
    assert Counter(cand["freshness"] for cand in news) == {"fresh": 5, "evergreen": 5}
    assert {cand["round"] for cand in cands} == {"wide_lists"}


def test_the_recipes_designs_win_over_the_one_a_deep_feed_brings(tmp_path: Path) -> None:
    read = recipe(tmp_path)
    paper = make_event("news") | {"recipe": "full_text"}
    cands = planning.plan([paper], {("research", "news"): 4}, "", random.Random(7), "2026-11-24", read)
    assert Counter(cand["recipe"] for cand in cands) == {"breadth": 5, "ours": 5}


def test_the_writer_is_given_the_recipes_own_design(tmp_path: Path) -> None:
    read = recipe(tmp_path)
    [cand, *_] = [
        cand
        for cand in planning.plan([make_event("news")], {("research", "news"): 4}, "", random.Random(7), "d", read)
        if cand["recipe"] == "ours"
    ]
    llm = FakeLLM({"write": '{"skip": true}'})
    asyncio.run(pipeline.build_one(llm, cand, "A long enough page. " * 40, {}, dict(read.own_designs)))
    [(_, _, prompt, *_)] = llm.calls
    assert "Ask for a list whose {entries} stand on pages of their own." in prompt


def ingested_folder(folder: Path, events: list[Event]) -> Path:
    feeds = [Feed(e["category"], e["feed"], lambda *_, e=e: [e]) for e in events]
    pipeline.ingest(folder, feeds, per_feed=10, seed=7)
    return folder


def test_a_build_from_ingested_events_reads_no_feed_and_keeps_its_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"):  # the clients want one; no call is made
        monkeypatch.setenv(name, "unused")
    ours = make_event("news", "https://example.com/a", feed="bbc_world", page_text="too short")
    law = make_event("gov/legal", "https://example.com/b", feed="federal_register_rule", page_text="too short")
    other = make_event("sports", "https://example.com/c", feed="espn", page_text="too short")
    events = ingested_folder(tmp_path / "today", [ours, law, other])
    out = tmp_path / "build"
    report = asyncio.run(pipeline.run(Options(mode="smoke", out=out, recipe=recipe(tmp_path), events=events)))
    assert (out / "recipe.toml").read_text() == RECIPE
    rows = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
    assert [row["feed"] for row in rows] == ["bbc_world", "federal_register_rule"]
    assert set(json.loads((out / "feed_stats.json").read_text())) == {
        "news:bbc_world",
        "gov/legal:federal_register_rule",
    }
    assert report["totals"]["kept"] == 0  # every page is too short, so no model was asked


LONG = "The invented widget weighs 4 kg and costs 9 euros. " * 6


def test_a_question_is_dated_to_the_day_its_text_was_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def fetch(urls: list[str]) -> Fetched:
        return Fetched({url: LONG if url.endswith("opens") else "" for url in urls}, frozenset())

    monkeypatch.setattr(pipeline, "fetch_pages", fetch)
    record = make_event("news", "https://example.com/record", page_text=LONG)
    summary = make_event("news", "https://example.com/closed", summary=LONG)
    page = make_event("news", "https://example.com/opens", summary=LONG)
    folder = ingested_folder(tmp_path / "earlier", [record, summary, page])
    today = dt.date.today().isoformat()
    ingested = (folder / "events.jsonl").read_text()
    assert ingested.count(f'"read_on": "{today}"') == 3
    (folder / "events.jsonl").write_text(ingested.replace(today, "2026-11-20"))
    events, _ = pipeline.ingested(folder, [Feed("news", record["feed"], lambda *_: [])])
    opts = Options(mode="smoke", out=tmp_path, recipe=recipe(tmp_path))
    cands, _ = asyncio.run(pipeline.candidates_and_pages(opts, events, {("research", "news"): 4}, random.Random(7)))
    dates = {cand["event"]["url"].rsplit("/", 1)[-1]: cand["reference_date"] for cand in cands}
    assert dates == {"record": "2026-11-20", "closed": "2026-11-20", "opens": today}


def test_events_that_do_not_say_when_they_were_read_are_refused(tmp_path: Path) -> None:
    folder = ingested_folder(tmp_path / "old", [make_event("news", feed="bbc_world")])
    rows = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
    (folder / "events.jsonl").write_text("".join(json.dumps(row | {"read_on": None}) + "\n" for row in rows))
    with pytest.raises(pipeline.NoEvents, match="read the feeds again"):
        pipeline.ingested(folder, list(builds.every_feed().values()))


def build_of(folder: Path, events: Path, *more: str) -> None:
    recipe(folder)
    argv = ["--recipe-file", str(folder / "wide_lists.toml"), "--events", str(events), "--out", str(folder / "build")]
    cli.run_build(cli.command([*argv, *more]))


@pytest.fixture
def writer(monkeypatch: pytest.MonkeyPatch) -> FakeLLM:
    llm = FakeLLM({"write": '{"skip": true}'})
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(name, "unused")
    monkeypatch.setattr(pipeline, "LLM", lambda spend, concurrency: llm)
    return llm


def test_a_category_of_the_recipe_without_events_stops_the_build_before_any_model_call(
    tmp_path: Path, writer: FakeLLM
) -> None:
    events = ingested_folder(tmp_path / "today", [make_event("news", feed="bbc_world", page_text=LONG)])
    with pytest.raises(SystemExit, match="no events for gov/legal"):
        build_of(tmp_path, events)
    assert writer.calls == []
    build_of(tmp_path, events, "--categories", "news")
    assert len(writer.calls) == 10


def test_the_command_builds_from_the_folder_and_the_recipe_it_is_given(tmp_path: Path, writer: FakeLLM) -> None:
    news = make_event("news", "https://example.com/a", feed="bbc_world", page_text=LONG)
    law = make_event("gov/legal", "https://example.com/b", feed="federal_register_rule", page_text=LONG)
    build_of(tmp_path, ingested_folder(tmp_path / "today", [news, law]))
    prompts = [prompt for _, _, prompt, *_ in writer.calls]
    assert len(prompts) == 20
    assert sum("Ask for a list whose {entries} stand on pages of their own." in prompt for prompt in prompts) == 10


def test_the_command_line_takes_a_mode_or_a_recipe_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    recipe(tmp_path)
    path = str(tmp_path / "wide_lists.toml")
    assert cli.command(["--recipe-file", path, "--out", "x"]).recipe_file.name == "wide_lists"
    with pytest.raises(SystemExit):
        cli.command(["--mode", "pilot", "--recipe-file", path, "--out", "x"])
    (tmp_path / "bad.toml").write_text(edited("tool", 'tool = "extract"'))
    with pytest.raises(SystemExit):
        cli.command(["feeds", "--recipe-file", str(tmp_path / "bad.toml"), "--out", "x"])
    assert "tool ['extract'] not known" in capsys.readouterr().err


def test_feeds_lists_every_feed_without_reading_one(capsys: pytest.CaptureFixture[str]) -> None:
    cli.run_feeds(cli.command(["feeds", "--list"]))
    listed = capsys.readouterr().out.splitlines()
    assert len(listed) == len(builds.every_feed())
    assert any("arxiv_full_text" in line for line in listed)
