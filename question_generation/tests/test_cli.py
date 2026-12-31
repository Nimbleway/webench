"""The command line's key check."""

import json
from pathlib import Path

import pytest
from conftest import make_event

from question_generation import cli
from question_generation.assistants import Answer
from question_generation.cli import command, main, merge_settings, parser, require_keys, run_merge
from question_generation.pages import Fetched
from question_generation.records import Json


def test_missing_keys_name_the_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    with pytest.raises(SystemExit, match="missing ANTHROPIC_API_KEY"):
        require_keys()


def test_out_is_required() -> None:
    with pytest.raises(SystemExit):
        parser().parse_args(["--mode", "smoke"])


def test_fit_and_merge_are_subcommands() -> None:
    fit = command(["fit", "--run", "runs/a"])
    assert (fit.command, str(fit.run)) == ("fit", "runs/a")
    m = command(
        [
            "merge",
            "--runs",
            "runs/a",
            "s3://example-bucket/runs/b",
            "--per-tool",
            "5",
            "--seed",
            "3",
            "--out",
            "runs/m",
            "--exclude",
            "runs/old",
        ]
    )
    assert (m.command, m.runs, m.per_tool, m.seed, m.exclude) == (
        "merge",
        ["runs/a", "s3://example-bucket/runs/b"],
        5,
        3,
        ["runs/old"],
    )


@pytest.mark.parametrize("flag", ["--append-to", "--batch"])
def test_merge_does_not_accept_append_or_batch_flags(flag: str) -> None:
    with pytest.raises(SystemExit) as exit_:
        command(["merge", "--runs", "runs/a", "--out", "runs/m", "--per-tool", "1", flag, "2"])
    assert exit_.value.code == 2


def test_merge_takes_its_settings_from_a_recipe() -> None:
    m = command(["merge", "--runs", "runs/a", "--recipe", "lift_mix", "--out", "runs/m"])
    assert merge_settings(m) == (50, 2025, "lift_test")
    m = command(["merge", "--runs", "runs/a", "--recipe", "lift_mix", "--per-tool", "7", "--out", "runs/m"])
    assert merge_settings(m) == (7, 2025, "lift_test")


def test_merge_without_per_tool_or_recipe_is_refused() -> None:
    with pytest.raises(SystemExit, match="--per-tool"):
        merge_settings(command(["merge", "--runs", "runs/a", "--out", "runs/m"]))


def test_the_build_form_is_unchanged() -> None:
    args = command(["--mode", "smoke", "--out", "runs/x"])
    assert (args.command, args.mode) == ("build", "smoke")


@pytest.mark.parametrize(
    "argv",
    [
        ["merge", "--runs", "runs/a", "--out", "runs/m", "--per-tool", "-1"],
        ["merge", "--runs", "runs/a", "--out", "runs/m", "--per-tool", "0"],
        ["fit", "--run", "runs/a", "--concurrency", "0"],
        ["--mode", "smoke", "--out", "runs/x", "--concurrency", "0"],
    ],
)
def test_counts_below_one_are_refused(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        command(argv)


def test_merge_stops_on_an_exclude_set_without_question_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / "kept.jsonl").write_text('{"id": "s", "tool": "search", "category": "people", "query": "Who?"}\n')
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "test.jsonl").write_text('{"id": "a", "query": "Invented?"}\n')
    argv = ["question-generation", "merge", "--runs", str(tmp_path / "r"), "--per-tool", "1"]
    monkeypatch.setattr("sys.argv", [*argv, "--out", str(tmp_path / "out"), "--exclude", str(tmp_path / "old")])
    with pytest.raises(SystemExit, match="no question rows"):
        main()
    assert not (tmp_path / "out").exists()


def test_merge_counts_only_earlier_rows_it_can_match(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "search").mkdir()
    kept = {"id": "v2:search:000", "tool": "search", "category": "people", "query": "An invented question?"}
    (tmp_path / "search" / "kept.jsonl").write_text(json.dumps(kept) + "\n")
    earlier = [{"id": "old:1", "query": "An earlier invented question?"}, {"note": "no id, text or page"}]
    (tmp_path / "questions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in earlier))
    out = tmp_path / "out"
    argv = ["merge", "--runs", str(tmp_path / "search"), "--per-tool", "1", "--out", str(out)]
    run_merge(command([*argv, "--exclude", str(tmp_path / "questions.jsonl")]))
    assert "checked against 1 earlier rows" in capsys.readouterr().out
    assert json.loads((out / "merge_report.json").read_text())["overlap"]["earlier_rows"] == 1


class OneFamilyDown:
    """A model client whose Claude calls all fail and whose GPT calls all say 4 pages."""

    def __init__(self, spend: object, concurrency: int) -> None:
        pass

    async def ask_once(self, family: str, model: str, prompt: str, stage: str, max_tokens: int = 1500) -> str:
        if family == "anthropic":
            raise RuntimeError("API down")
        return '{"pages": 4, "why": "invented reason"}'


class BothFamiliesUp(OneFamilyDown):
    async def ask_once(self, family: str, model: str, prompt: str, stage: str, max_tokens: int = 1500) -> str:
        return '{"pages": 4, "why": "invented reason"}'


def fit_summary(llm: type, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> str:
    async def no_wait(seconds: float) -> None:
        return None

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(cli, "LLM", llm)
    monkeypatch.setattr("asyncio.sleep", no_wait)
    rows = [
        {"id": f"v2:research:{i}", "tool": "research", "category": "people", "query": f"Invented question {i}?"}
        for i in range(2)
    ]
    (tmp_path / "kept.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    cli.run_fit(cli.command(["fit", "--run", str(tmp_path)]))
    return capsys.readouterr().out


def test_fit_summary_counts_failed_estimates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = fit_summary(OneFamilyDown, tmp_path, monkeypatch, capsys)
    assert "0 of 2 Research questions" in out
    assert "2 estimates failed after 3 calls each and count as 0 pages" in out


def test_fit_summary_says_nothing_of_failures_when_none_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = fit_summary(BothFamiliesUp, tmp_path, monkeypatch, capsys)
    assert "2 of 2 Research questions" in out
    assert "failed" not in out


class NobodyFinds:
    """Assistants and marker in one: every answer misses the only item, and each prompt is kept."""

    prompts: list[str] = []

    def __init__(self, *_: object) -> None:
        self.prompts.clear()

    async def answer(self, family: str, model: str, prompt: str) -> Answer:
        return Answer("nothing found", 4)

    async def ask(self, family: str, model: str, prompt: str, stage: str, max_tokens: int = 1500) -> str:
        self.prompts.append(prompt)
        return '{"items": [{"item": "rate", "mark": "missing"}]}'


def test_a_joined_question_is_marked_against_every_page_it_needs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def fetch(urls: list[str]) -> Fetched:
        return Fetched({url: f"invented rates of {url} " * 20 for url in urls}, frozenset())

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    for name, fake in {"LLM": NobodyFinds, "Assistants": NobodyFinds, "fetch_pages": fetch}.items():
        monkeypatch.setattr(cli, name, fake)
    event = make_event("gov/legal", "https://u/a", recipe="joined")
    event["linked_urls"] = ["https://u/b"]
    row: Json = {"id": "v2:search:a", "tool": "search", "category": "gov/legal", "query": "invented widget duty rates"}
    row |= {"reference_date": "2026-11-24", "source_url": "https://u/a", "linked_urls": ["https://u/b"]}
    (tmp_path / "events.jsonl").write_text(json.dumps(event) + "\n")
    (tmp_path / "kept.jsonl").write_text(json.dumps(row) + "\n")
    cli.run_hard(command(["hard", "--run", str(tmp_path), "--out", str(tmp_path / "hard"), "--max-usd", "1"]))
    assert "1 of 1 questions are hard" in capsys.readouterr().out
    assert all("rates of https://u/a" in p and "rates of https://u/b" in p for p in NobodyFinds.prompts)
