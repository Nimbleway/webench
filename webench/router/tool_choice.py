"""Score Router 1 against an assistant's own tool choice on clean tool labels.

This is a classification report, not an answer-quality report: each row has one frozen truth label and one assistant
tool choice. The candidate is asked for its Router 1 predictions on the same rows. No vendor answer, judge score or
provider choice is read here, so Router 2 cannot leak into the result.
"""

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from webench.hashing import sha256_hex
from webench.models import Record
from webench.release import parse_release, read_release_bytes
from webench.router.eval import load_routers
from webench.router.metrics import ORDER, SetScore, score

__all__ = [
    "ROUTER_TOOL_CHOICE_FILE",
    "ChoiceRow",
    "ChoiceSource",
    "PolicyResult",
    "RouterToolChoice",
    "RouterToolChoiceOutcome",
    "RouterToolChoiceRequest",
    "normalize_tool",
    "read_rows",
    "router_tool_choice",
    "score_choices",
]

ROUTER_TOOL_CHOICE_FILE = "router_tool_choice.json"
ROUTER_TOOL_CHOICE_SCHEMA = 1
_TOOLS = set(ORDER)

_ALIASES = {
    "web_search": "search",
    "search": "search",
    "search_web": "search",
    "nimble_search": "search",
    "exa_search": "search",
    "parallel_search": "search",
    "brave_search": "search",
    "tavily_search": "search",
    "research": "research",
    "web_research": "research",
    "deep_research": "research",
    "nimble_research": "research",
    "exa_research": "research",
    "parallel_research": "research",
    "extract": "extract",
    "web_extract": "extract",
    "fetch": "extract",
    "fetch_raw": "extract",
    "web_fetch": "extract",
    "browse": "browse",
    "web_browse": "browse",
    "browser": "browse",
}


class ChoiceSource(Record):
    labels_file: str
    labels_sha256: str
    assistant_file: str | None = None
    assistant_sha256: str | None = None


class ChoiceRow(Record):
    id: str
    query: str
    truth: str
    assistant: str


class PolicyResult(Record):
    policy: str
    score: SetScore


class RouterToolChoice(Record):
    schema_version: int = ROUTER_TOOL_CHOICE_SCHEMA
    source: ChoiceSource
    candidate_files: dict[str, str]
    release_sha256: str
    labels: tuple[str, ...]
    rows: int
    left_out: dict[str, int]
    results: tuple[PolicyResult, ...]

    def to_bytes(self) -> bytes:
        return (self.model_dump_json(indent=2) + "\n").encode()


class RouterToolChoiceRequest(Record):
    candidate: Path
    labels: Path
    assistant_choices: Path | None = None
    release: Path
    out: Path | None = None
    seed: int = 0
    resamples: int = 1000


class RouterToolChoiceOutcome(Record):
    file: Path
    result: RouterToolChoice


def normalize_tool(raw: object) -> str | None:
    """Map common MCP/tool names to the primitive labels this test scores."""
    if not isinstance(raw, str):
        return None
    text = raw.strip().lower().replace("-", "_").replace(".", "_")
    if text in _TOOLS:
        return text
    if text in _ALIASES:
        return _ALIASES[text]
    suffixes = (("_search", "search"), ("_research", "research"), ("_extract", "extract"), ("_browse", "browse"))
    for suffix, tool in suffixes:
        if text.endswith(suffix):
            return tool
    return None


def _pick(row: Mapping[str, object], *names: str) -> object:
    for name in names:
        if name in row:
            return row[name]
    return None


def _truth(row: Mapping[str, object]) -> str | None:
    if isinstance(validation := row.get("label_validation"), Mapping) and (
        tool := normalize_tool(validation.get("label"))
    ):
        return tool
    return normalize_tool(_pick(row, "tool", "label", "truth", "expected_tool"))


def _query(row: Mapping[str, object]) -> str | None:
    text = _pick(row, "query", "question", "text", "prompt")
    return text.strip() if isinstance(text, str) and text.strip() else None


def _id(row: Mapping[str, object], fallback: int) -> str:
    got = _pick(row, "id", "prompt_id", "question_id")
    return str(got) if got is not None else str(fallback)


def _assistant(row: Mapping[str, object]) -> str | None:
    if isinstance(choice := row.get("assistant_choice"), Mapping) and (tool := normalize_tool(choice.get("tool"))):
        return tool
    return normalize_tool(_pick(row, "assistant_tool", "assistant", "chosen_tool", "tool_choice"))


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    rows = []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as ex:
            raise ValueError(f"{path}:{number}: invalid JSON") from ex
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{number}: row must be an object")
        rows.append(row)
    return rows


def _assistant_by_id(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    choices = {}
    for number, row in enumerate(_read_jsonl(path), start=1):
        row_id = _id(row, number)
        tool = _assistant(row) or normalize_tool(_pick(row, "tool", "label"))
        if tool is None:
            continue
        choices[row_id] = tool
    return choices


def read_rows(labels: Path, assistant_choices: Path | None = None) -> tuple[list[ChoiceRow], dict[str, int]]:
    """Read labelled rows and assistant choices, leaving out rows that cannot support a fair comparison."""
    choices = _assistant_by_id(assistant_choices)
    rows, left_out = [], Counter[str]()
    for number, row in enumerate(_read_jsonl(labels), start=1):
        row_id = _id(row, number)
        query = _query(row)
        truth = _truth(row)
        assistant = choices.get(row_id) or _assistant(row)
        if query is None:
            left_out["no_query"] += 1
        elif truth is None:
            left_out["no_truth_label"] += 1
        elif assistant is None:
            left_out["no_assistant_choice"] += 1
        else:
            rows.append(ChoiceRow(id=row_id, query=query, truth=truth, assistant=assistant))
    return rows, dict(sorted(left_out.items()))


def score_choices(
    rows: Sequence[ChoiceRow], routed: Mapping[str, Mapping[str, str]], *, seed: int, resamples: int
) -> tuple[PolicyResult, ...]:
    """Score assistant, table and two-stage predictions over the same rows."""
    if not rows:
        raise ValueError("no rows to score")
    labels = tuple(label for label in ORDER if any(row.truth == label or row.assistant == label for row in rows))
    truth = [row.truth for row in rows]
    results = [
        PolicyResult(
            policy="assistant",
            score=score(truth, [row.assistant for row in rows], labels, seed=seed, resamples=resamples),
        )
    ]
    by_id = {row.id: row for row in rows}
    for policy, picks in routed.items():
        predicted = [picks[row_id] for row_id in by_id]
        labels_for_policy = tuple(label for label in ORDER if label in labels or label in predicted)
        results.append(
            PolicyResult(
                policy=policy, score=score(truth, predicted, labels_for_policy, seed=seed, resamples=resamples)
            )
        )
    return tuple(results)


def router_tool_choice(request: RouterToolChoiceRequest) -> RouterToolChoiceOutcome:
    """Write the Router 1 vs assistant tool-choice classification report."""
    release_bytes = read_release_bytes(request.release)
    routers, candidate_files = load_routers(
        request.candidate, parse_release(release_bytes, request.release), request.release
    )
    rows, left_out = read_rows(request.labels, request.assistant_choices)
    routed: dict[str, dict[str, str]] = {"table": {}, "two_stage": {}}
    for row in rows:
        picks = routers.route(row.query)
        routed["table"][row.id] = picks["table"]
        if "two_stage" in picks:
            routed["two_stage"][row.id] = picks["two_stage"]
    if not routed["two_stage"]:
        routed.pop("two_stage")
    result = RouterToolChoice(
        source=ChoiceSource(
            labels_file=str(request.labels),
            labels_sha256=sha256_hex(request.labels.read_bytes()),
            assistant_file=str(request.assistant_choices) if request.assistant_choices is not None else None,
            assistant_sha256=sha256_hex(request.assistant_choices.read_bytes())
            if request.assistant_choices is not None
            else None,
        ),
        candidate_files=candidate_files,
        release_sha256=sha256_hex(release_bytes),
        labels=tuple(ORDER),
        rows=len(rows),
        left_out=left_out,
        results=score_choices(rows, routed, seed=request.seed, resamples=request.resamples),
    )
    out = request.out or request.candidate / ROUTER_TOOL_CHOICE_FILE
    out.write_bytes(result.to_bytes())
    return RouterToolChoiceOutcome(file=out, result=result)
