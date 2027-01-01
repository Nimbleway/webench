import json
from pathlib import Path

from pydantic import BaseModel

from tests.fixtures import SCORER, manifest, prompt, response, verdict
from webench.router.freeze_labels import FreezeLabelsRequest, freeze_labels
from webench.store import RunFolder


def write_jsonl(path: Path, rows: list[BaseModel]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(row.model_dump_json() + "\n" for row in rows))


def test_freeze_labels_writes_clear_search_research_labels(tmp_path: Path) -> None:
    folder = RunFolder(tmp_path / "run")
    folder.root.mkdir()
    folder.manifest.write_text(manifest("exa.search@high", "exa.research@high").model_dump_json())
    write_jsonl(folder.prompts, [prompt("q1", "research", text="one"), prompt("q2", "research", text="two")])
    s1, r1 = response("q1", "exa.search@high"), response("q1", "exa.research@high")
    s2, r2 = response("q2", "exa.search@high"), response("q2", "exa.research@high")
    write_jsonl(folder.responses, [s1, r1, s2, r2])
    write_jsonl(
        folder.verdicts(SCORER),
        [verdict(s1, coverage=6.0), verdict(r1, coverage=9.0), verdict(s2, coverage=8.0), verdict(r2, coverage=5.0)],
    )

    out = freeze_labels(FreezeLabelsRequest(run=folder.root, out=tmp_path / "labels.jsonl", min_margin=0.02))

    rows = [json.loads(line) for line in out.labels.read_text().splitlines()]
    assert out.result.rows_written == 2
    assert out.result.by_label == {"research": 1, "search": 1}
    assert [row["label_validation"]["label"] for row in rows] == ["research", "search"]
    assert rows[0]["split"] == "final"
    assert (
        rows[0]["label_validation"]
        | {"arms_hidden": True, "same_prompt": True, "evidence_independent": True, "labels_frozen": True}
        == rows[0]["label_validation"]
    )


def test_freeze_labels_drops_ambiguous_or_unscored_rows(tmp_path: Path) -> None:
    folder = RunFolder(tmp_path / "run")
    folder.root.mkdir()
    folder.manifest.write_text(manifest("exa.search@high", "exa.research@high").model_dump_json())
    write_jsonl(folder.prompts, [prompt("q1", "research"), prompt("q2", "research")])
    s1, r1 = response("q1", "exa.search@high"), response("q1", "exa.research@high")
    s2, r2 = response("q2", "exa.search@high"), response("q2", "exa.research@high")
    write_jsonl(folder.responses, [s1, r1, s2, r2])
    write_jsonl(folder.verdicts(SCORER), [verdict(s1, coverage=8.0), verdict(r1, coverage=8.1), verdict(s2)])

    out = freeze_labels(FreezeLabelsRequest(run=folder.root, out=tmp_path / "labels.jsonl", min_margin=0.02))

    assert out.labels.read_text() == ""
    assert out.result.left_out == {"ambiguous_margin": 1, "unscored": 1}
