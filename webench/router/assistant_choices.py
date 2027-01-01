"""Extract the assistant's own primitive choices from an agent/MCP run."""

import json
from collections import Counter
from pathlib import Path

from webench.models import Prompt, Record, Response
from webench.router.tool_choice import normalize_tool
from webench.rules import final_responses
from webench.store import RunFolder, read_jsonl

__all__ = ["AssistantChoices", "AssistantChoicesOutcome", "AssistantChoicesRequest", "assistant_choices"]

CHOICES_SCHEMA = 1


class AssistantChoicesRequest(Record):
    run: Path
    out: Path
    report: Path | None = None
    config: str | None = None


class AssistantChoices(Record):
    schema_version: int = CHOICES_SCHEMA
    run: str
    config: str | None
    rows_written: int
    left_out: dict[str, int]
    by_tool: dict[str, int]


class AssistantChoicesOutcome(Record):
    choices: Path
    report: Path
    result: AssistantChoices


def _chosen_tool(response: Response) -> str | None:
    for step in response.steps:
        if step.kind == "web_call" and (tool := normalize_tool(step.method)):
            return tool
    return None


def assistant_choices(request: AssistantChoicesRequest) -> AssistantChoicesOutcome:
    """Write one assistant primitive choice per prompt from the final ok response."""
    folder = RunFolder(request.run)
    prompts = read_jsonl(folder.prompts, Prompt)
    responses = read_jsonl(folder.responses, Response)
    finals = final_responses(responses)
    config_hashes = {
        response.vendor_config_hash
        for response in responses
        if request.config is None or response.vendor_config == request.config
    }
    left_out: Counter[str] = Counter()
    by_tool: Counter[str] = Counter()
    rows: list[dict[str, str]] = []
    for prompt in prompts:
        found = [
            finals[(prompt.id, config_hash)] for config_hash in config_hashes if (prompt.id, config_hash) in finals
        ]
        if not found:
            left_out["missing_answer"] += 1
            continue
        if len(found) > 1:
            left_out["multiple_answers"] += 1
            continue
        response = found[0]
        if response.status != "ok":
            left_out["answer_not_ok"] += 1
            continue
        tool = _chosen_tool(response)
        if tool is None:
            left_out["no_tool_choice"] += 1
            continue
        by_tool[tool] += 1
        rows.append({"id": prompt.id, "assistant_tool": tool})

    result = AssistantChoices(
        run=str(folder.root),
        config=request.config,
        rows_written=len(rows),
        left_out=dict(sorted(left_out.items())),
        by_tool=dict(by_tool),
    )
    request.out.parent.mkdir(parents=True, exist_ok=True)
    request.out.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    report = request.report or request.out.with_suffix(".report.json")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(result.model_dump_json(indent=2) + "\n")
    return AssistantChoicesOutcome(choices=request.out, report=report, result=result)
