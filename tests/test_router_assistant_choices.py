import json
from pathlib import Path

from pydantic import BaseModel

from tests.fixtures import agent_config, agent_response, model_turn, prompt, web_call
from webench.router.assistant_choices import AssistantChoicesRequest, assistant_choices
from webench.store import RunFolder


def write_jsonl(path: Path, rows: list[BaseModel]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(row.model_dump_json() + "\n" for row in rows))


def test_assistant_choices_extracts_first_web_tool(tmp_path: Path) -> None:
    folder = RunFolder(tmp_path / "run")
    folder.root.mkdir()
    write_jsonl(folder.prompts, [prompt("q1"), prompt("q2"), prompt("q3")])
    config = agent_config("claude-sonnet-5-5")
    write_jsonl(
        folder.responses,
        [
            agent_response("q1", config, steps=[model_turn(), web_call("search"), web_call("research")]),
            agent_response("q2", config, steps=[model_turn(), web_call("fetch_raw")]),
            agent_response("q3", config, steps=[model_turn()]),
        ],
    )

    out = assistant_choices(AssistantChoicesRequest(run=folder.root, out=tmp_path / "choices.jsonl"))

    rows = [json.loads(line) for line in out.choices.read_text().splitlines()]
    assert rows == [{"assistant_tool": "search", "id": "q1"}, {"assistant_tool": "extract", "id": "q2"}]
    assert out.result.by_tool == {"search": 1, "extract": 1}
    assert out.result.left_out == {"no_tool_choice": 1}


def test_assistant_choices_requires_config_when_more_than_one_answer(tmp_path: Path) -> None:
    folder = RunFolder(tmp_path / "run")
    folder.root.mkdir()
    write_jsonl(folder.prompts, [prompt("q1")])
    left = agent_config("claude-sonnet-5-5", name="left")
    right = agent_config("gpt-6.1-codex-max", name="right")
    write_jsonl(folder.responses, [agent_response("q1", left), agent_response("q1", right)])

    all_out = assistant_choices(AssistantChoicesRequest(run=folder.root, out=tmp_path / "all.jsonl"))
    one = assistant_choices(AssistantChoicesRequest(run=folder.root, out=tmp_path / "one.jsonl", config="right"))

    assert all_out.result.left_out == {"multiple_answers": 1}
    assert one.result.rows_written == 1
