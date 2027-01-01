"""Score Router 1 against an assistant's own tool choice on clean tool labels.

This is a classification report, not an answer-quality report: each row has one frozen truth label and one assistant
tool choice. The candidate is asked for its Router 1 predictions on the same rows. No vendor answer, judge score or
provider choice is read here, so Router 2 cannot leak into the result.
"""

import json
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from web_router.routing.data_driven.stage2 import checked_stage2
from web_router.routing.data_driven.table import checked_table

from webench.hashing import sha256_hex
from webench.models import Record
from webench.release import parse_release, read_release_bytes
from webench.router.candidate import CANDIDATE_FILE
from webench.router.eval import Routers, load_routers
from webench.router.metrics import ORDER, SetScore, macro_f1, score

__all__ = [
    "ROUTER_TOOL_CHOICE_FILE",
    "ChoiceBottleneck",
    "ChoiceComparison",
    "ChoiceDiagnostics",
    "ChoiceRow",
    "ChoiceSource",
    "PolicyResult",
    "RouterToolChoice",
    "RouterToolChoiceOutcome",
    "RouterToolChoiceRequest",
    "normalize_tool",
    "diagnostics",
    "read_rows",
    "router_tool_choice",
    "score_choices",
]

ROUTER_TOOL_CHOICE_FILE = "router_tool_choice.json"
ROUTER_TOOL_CHOICE_SCHEMA = 3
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


class ChoiceComparison(Record):
    policy: str
    accuracy_delta_vs_assistant: float
    macro_f1_delta_vs_assistant: float
    macro_f1_delta_ci95: tuple[float, float]
    conclusion: str
    next_action: str


class ChoiceBottleneck(Record):
    policy: str
    issue: str
    count: int
    share: float
    next_test: str


class ChoiceDiagnostics(Record):
    truth_counts: dict[str, int]
    policy_counts: dict[str, dict[str, int]]
    policy_errors: dict[str, dict[str, int]]
    bottlenecks: tuple[ChoiceBottleneck, ...]
    retraining_hints: tuple[str, ...]


class RouterToolChoice(Record):
    schema_version: int = ROUTER_TOOL_CHOICE_SCHEMA
    source: ChoiceSource
    candidate_files: dict[str, str]
    release_sha256: str
    labels: tuple[str, ...]
    rows: int
    left_out: dict[str, int]
    results: tuple[PolicyResult, ...]
    comparisons: tuple[ChoiceComparison, ...]
    diagnostics: ChoiceDiagnostics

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


def _macro_f1_delta_ci(
    truth: Sequence[str],
    assistant: Sequence[str],
    predicted: Sequence[str],
    labels: Sequence[str],
    *,
    seed: int,
    resamples: int,
) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(truth)
    values = []
    for _ in range(resamples):
        picks = [rng.randrange(n) for _ in range(n)]
        sampled_truth = [truth[i] for i in picks]
        values.append(
            macro_f1(sampled_truth, [predicted[i] for i in picks], labels)
            - macro_f1(sampled_truth, [assistant[i] for i in picks], labels)
        )
    values.sort()
    low = int(0.025 * (resamples - 1))
    high = int(0.975 * (resamples - 1))
    return values[low], values[high]


def _action_for_policy(policy: str, low: float, high: float) -> tuple[str, str]:
    if low > 0:
        return "beats_assistant", "freeze this comparison and move to the next OKR gate"
    if high < 0:
        return "worse_than_assistant", "read bottlenecks before retraining Router 1"
    if policy == "two_stage":
        return "no_clear_difference", "run the threshold sweep before retraining"
    return "no_clear_difference", "increase clean labelled rows or retrain from bottleneck rows"


def compare_to_assistant(
    rows: Sequence[ChoiceRow], routed: Mapping[str, Mapping[str, str]], *, seed: int, resamples: int
) -> tuple[ChoiceComparison, ...]:
    """Paired Router 1 deltas against the assistant baseline over the same labelled rows."""
    truth = [row.truth for row in rows]
    assistant = [row.assistant for row in rows]
    assistant_accuracy = sum(a == b for a, b in zip(truth, assistant, strict=True)) / len(rows)
    assistant_f1_cache: dict[tuple[str, ...], float] = {}
    comparisons: list[ChoiceComparison] = []
    for policy, picks in routed.items():
        predicted = [picks[row.id] for row in rows]
        labels = tuple(label for label in ORDER if label in truth or label in assistant or label in predicted)
        if labels not in assistant_f1_cache:
            assistant_f1_cache[labels] = macro_f1(truth, assistant, labels)
        policy_accuracy = sum(a == b for a, b in zip(truth, predicted, strict=True)) / len(rows)
        policy_f1 = macro_f1(truth, predicted, labels)
        interval = _macro_f1_delta_ci(truth, assistant, predicted, labels, seed=seed, resamples=resamples)
        conclusion, next_action = _action_for_policy(policy, interval[0], interval[1])
        comparisons.append(
            ChoiceComparison(
                policy=policy,
                accuracy_delta_vs_assistant=policy_accuracy - assistant_accuracy,
                macro_f1_delta_vs_assistant=policy_f1 - assistant_f1_cache[labels],
                macro_f1_delta_ci95=interval,
                conclusion=conclusion,
                next_action=next_action,
            )
        )
    return tuple(comparisons)


def _counts(values: Sequence[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def _share(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


def _bottlenecks(
    truth_counts: Mapping[str, int],
    policy_counts: Mapping[str, Mapping[str, int]],
    errors: Mapping[str, Mapping[str, int]],
) -> tuple[ChoiceBottleneck, ...]:
    """Turn the confusion counts into concrete next experiments."""
    bottlenecks: list[ChoiceBottleneck] = []
    table_research = policy_counts.get("table", {}).get("research", 0)
    for policy, by_pair in errors.items():
        research_under = sum(count for pair, count in by_pair.items() if pair.startswith("research->"))
        if research_under:
            issue = "research_recall"
            next_test = "add hard research positives and re-run frozen-label precision/recall"
            if policy == "two_stage" and policy_counts.get(policy, {}).get("research", 0) < table_research:
                issue = "stage2_threshold_too_conservative"
                next_test = "sweep the search-vs-research threshold on frozen labels before retraining"
            bottlenecks.append(
                ChoiceBottleneck(
                    policy=policy,
                    issue=issue,
                    count=research_under,
                    share=_share(research_under, truth_counts.get("research", 0)),
                    next_test=next_test,
                )
            )
        search_over = by_pair.get("search->research", 0)
        if search_over:
            bottlenecks.append(
                ChoiceBottleneck(
                    policy=policy,
                    issue="research_precision",
                    count=search_over,
                    share=_share(search_over, truth_counts.get("search", 0)),
                    next_test=(
                        "add simple-search negatives and require the threshold sweep not to hurt search precision"
                    ),
                )
            )
        primitive_boundary = sum(
            count
            for pair, count in by_pair.items()
            if pair.startswith(("extract->", "browse->")) or "->extract" in pair or "->browse" in pair
        )
        if primitive_boundary:
            bottlenecks.append(
                ChoiceBottleneck(
                    policy=policy,
                    issue="primitive_boundary",
                    count=primitive_boundary,
                    share=_share(primitive_boundary, sum(truth_counts.values())),
                    next_test="add browse/extract contrast rows with explicit URL and page-action labels",
                )
            )
    return tuple(bottlenecks)


def _retraining_hints(errors: Mapping[str, Mapping[str, int]]) -> tuple[str, ...]:
    hints: list[str] = []
    research_sent_low = sum(
        count for by_pair in errors.values() for pair, count in by_pair.items() if pair.startswith("research->")
    )
    search_sent_research = sum(by_pair.get("search->research", 0) for by_pair in errors.values())
    extract_or_browse = sum(
        count
        for by_pair in errors.values()
        for pair, count in by_pair.items()
        if pair.startswith(("extract->", "browse->")) or "->extract" in pair or "->browse" in pair
    )
    if research_sent_low:
        hints.append("Research recall is the first training target: add/upweight hard research positives.")
    if search_sent_research:
        hints.append(
            "Research precision needs negatives: add single-fact and simple-search rows that must not escalate."
        )
    if extract_or_browse:
        hints.append("Primitive boundary needs work: add browse/extract contrast rows with URL and page-action labels.")
    return tuple(hints)


def diagnostics(rows: Sequence[ChoiceRow], routed: Mapping[str, Mapping[str, str]]) -> ChoiceDiagnostics:
    """Small interpretability layer: where each policy routes, where it misses, and what to train next."""
    predictions = {"assistant": {row.id: row.assistant for row in rows}, **routed}
    errors: dict[str, dict[str, int]] = {}
    counts: dict[str, dict[str, int]] = {}
    truth_counts = _counts([row.truth for row in rows])
    for policy, picks in predictions.items():
        predicted = [picks[row.id] for row in rows]
        counts[policy] = _counts(predicted)
        errors[policy] = _counts([f"{row.truth}->{picks[row.id]}" for row in rows if row.truth != picks[row.id]])
    return ChoiceDiagnostics(
        truth_counts=truth_counts,
        policy_counts=counts,
        policy_errors=errors,
        bottlenecks=_bottlenecks(truth_counts, counts, errors),
        retraining_hints=_retraining_hints(errors),
    )


def _candidate_data_file(folder: Path, name: str) -> Path | None:
    path = folder / name
    if path.is_file():
        return path
    data_path = folder / "data" / name
    return data_path if data_path.is_file() else None


def _load_direct_routers(folder: Path) -> tuple[Routers, dict[str, str]] | None:
    """Read packaged WebRouter data tables when there is no build candidate manifest.

    Local frozen WebRouter candidates sometimes exist as the installed data package, not as a
    ``webench router build`` folder. This path scores the exact packaged bytes and records their
    digests, while keeping the normal candidate-manifest path unchanged.
    """
    if (folder / CANDIDATE_FILE).is_file():
        return None
    table_path = _candidate_data_file(folder, "tool_table.json")
    if table_path is None:
        return None
    table_data = json.loads(table_path.read_bytes())
    table = checked_table(str(table_data.get("version", "")), table_data)
    files = {"tool_table.json": sha256_hex(table_path.read_bytes())}
    stage2_path = _candidate_data_file(folder, "stage2.json")
    if stage2_path is None:
        return Routers(table=table), files
    depth = checked_stage2(json.loads(stage2_path.read_bytes()))
    files["stage2.json"] = sha256_hex(stage2_path.read_bytes())
    return Routers(table=table, depth=depth), files


def router_tool_choice(request: RouterToolChoiceRequest) -> RouterToolChoiceOutcome:
    """Write the Router 1 vs assistant tool-choice classification report."""
    release_bytes = read_release_bytes(request.release)
    loaded = _load_direct_routers(request.candidate)
    routers, candidate_files = (
        loaded
        if loaded is not None
        else load_routers(request.candidate, parse_release(release_bytes, request.release), request.release)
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
        comparisons=compare_to_assistant(rows, routed, seed=request.seed, resamples=request.resamples),
        diagnostics=diagnostics(rows, routed),
    )
    out = request.out or request.candidate / ROUTER_TOOL_CHOICE_FILE
    out.write_bytes(result.to_bytes())
    return RouterToolChoiceOutcome(file=out, result=result)
