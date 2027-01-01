"""Freeze search/research labels from a judged paired run."""

import json
from collections import Counter
from pathlib import Path

from webench.errors import WebenchError
from webench.models import Prompt, Record, Response, Verdict
from webench.rules import counted_verdicts, final_responses, response_quality
from webench.store import RunFolder, read_jsonl, read_manifest

__all__ = ["FrozenLabels", "FreezeLabelsOutcome", "FreezeLabelsRequest", "freeze_labels"]

LABEL_SCHEMA = 1


class FreezeLabelsRequest(Record):
    run: Path
    out: Path
    report: Path | None = None
    scorer_version: str | None = None
    search_config: str | None = None
    research_config: str | None = None
    min_margin: float = 0.02
    seed: int = 0


class FrozenLabels(Record):
    schema_version: int = LABEL_SCHEMA
    run: str
    scorer_version: str
    search_config: str
    research_config: str
    rows_written: int
    left_out: dict[str, int]
    by_label: dict[str, int]


class FreezeLabelsOutcome(Record):
    labels: Path
    report: Path
    result: FrozenLabels


def _config_hashes(folder: RunFolder, search_config: str | None, research_config: str | None) -> tuple[str, str]:
    manifest = read_manifest(folder)
    by_name = {entry.name: config_hash for config_hash, entry in manifest.vendor_configs.items()}
    by_tool: dict[str, list[str]] = {"search": [], "research": []}
    for config_hash, entry in manifest.vendor_configs.items():
        if entry.tool in by_tool:
            by_tool[entry.tool].append(config_hash)

    def choose(tool: str, name: str | None) -> str:
        if name is not None:
            if name not in by_name:
                raise WebenchError(f"{folder.manifest}: no vendor config {name!r}")
            return by_name[name]
        hashes = by_tool.get(tool, [])
        if len(hashes) != 1:
            names = [entry.name for entry in manifest.vendor_configs.values() if entry.tool == tool]
            raise WebenchError(f"{folder.manifest}: name --{tool}-config; found {names or 'none'}")
        return hashes[0]

    return choose("search", search_config), choose("research", research_config)


def _quality(verdict: Verdict) -> float:
    quality = response_quality(verdict)
    if quality is None:
        raise WebenchError(f"response {verdict.response_id}: verdict has no quality dimensions")
    return quality


def _row(
    prompt: Prompt, label: str, margin: float, request: FreezeLabelsRequest, result: FrozenLabels
) -> dict[str, object]:
    split = {"test": "final", "pick": "validation"}.get(prompt.split, prompt.split)
    return {
        "id": prompt.id,
        "text": prompt.text,
        "split": split,
        "label_validation": {
            "label": label,
            "margin": round(margin, 6),
            "judge_version": result.scorer_version,
            "provider_configs": [result.search_config, result.research_config],
            "answer_order_seed": request.seed,
            "arms_hidden": True,
            "same_prompt": True,
            "evidence_independent": True,
            "labels_frozen": True,
        },
    }


def freeze_labels(request: FreezeLabelsRequest) -> FreezeLabelsOutcome:
    """Write audit-ready primitive labels from a judged paired Search/Research run."""
    folder = RunFolder(request.run)
    scorer = folder.chosen_scorer_version(request.scorer_version)
    if scorer is None:
        raise WebenchError(f"{folder.root}: no verdicts; run `webench judge` first")
    search_hash, research_hash = _config_hashes(folder, request.search_config, request.research_config)
    manifest = read_manifest(folder)
    search_config = manifest.vendor_configs[search_hash].name
    research_config = manifest.vendor_configs[research_hash].name
    prompts = read_jsonl(folder.prompts, Prompt)
    finals = final_responses(read_jsonl(folder.responses, Response))
    verdicts = counted_verdicts(read_jsonl(folder.verdicts(scorer), Verdict), finals, scorer)

    left_out: Counter[str] = Counter()
    by_label: Counter[str] = Counter()
    rows: list[dict[str, object]] = []
    result = FrozenLabels(
        run=str(folder.root),
        scorer_version=scorer,
        search_config=search_config,
        research_config=research_config,
        rows_written=0,
        left_out={},
        by_label={},
    )
    for prompt in prompts:
        search = finals.get((prompt.id, search_hash))
        research = finals.get((prompt.id, research_hash))
        if search is None or research is None:
            left_out["missing_answer"] += 1
            continue
        if search.status != "ok" or research.status != "ok":
            left_out["answer_not_ok"] += 1
            continue
        if search.response_id not in verdicts or research.response_id not in verdicts:
            left_out["unscored"] += 1
            continue
        margin = _quality(verdicts[research.response_id]) - _quality(verdicts[search.response_id])
        if abs(margin) < request.min_margin:
            left_out["ambiguous_margin"] += 1
            continue
        label = "research" if margin > 0 else "search"
        by_label[label] += 1
        rows.append(_row(prompt, label, abs(margin), request, result))

    result = result.model_copy(
        update={"rows_written": len(rows), "left_out": dict(sorted(left_out.items())), "by_label": dict(by_label)}
    )
    request.out.parent.mkdir(parents=True, exist_ok=True)
    request.out.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    report = request.report or request.out.with_suffix(".report.json")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(result.model_dump_json(indent=2) + "\n")
    return FreezeLabelsOutcome(labels=request.out, report=report, result=result)
