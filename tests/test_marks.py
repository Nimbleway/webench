"""Which marks a quality gap comes from."""

from pathlib import Path

import pytest

from tests.fixtures import SCORER, manifest, prompt, response, verdict
from webench.cli import __main__ as cli
from webench.errors import NoVerdictsFromScorer, UnknownVendorConfig
from webench.models import Split
from webench.report.board import load_run
from webench.report.marks import MarkGaps, MarkReport, mark_report
from webench.store import RunFolder

EXA, YOU, PARALLEL = "exa.research@high", "you.research@high", "parallel.research@low"
MARKS = {
    EXA: {"coverage": 9.0, "sources_cited": 8.0},
    YOU: {"coverage": 5.0, "sources_cited": 8.0},
    PARALLEL: {"coverage": 9.0, "sources_cited": 6.0},
}


def folder(root: Path, marks: dict[str, dict[str, float]] = MARKS, *, split: Split = "test", n: int = 3) -> RunFolder:
    """A run of ``n`` questions, every config's answers scored with its marks."""
    run = RunFolder(root)
    run.manifest.write_text(manifest(EXA, YOU, PARALLEL).model_dump_json())
    ids = [f"q{i}" for i in range(n)]
    run.prompts.write_text("".join(prompt(i, split=split).model_dump_json(by_alias=True) + "\n" for i in ids))
    answers = [(response(i, name), dims) for name, dims in marks.items() for i in ids]
    run.responses.write_text("".join(answer.model_dump_json() + "\n" for answer, _ in answers))
    if marks:
        path = run.verdicts(SCORER)
        path.parent.mkdir()
        verdicts = [verdict(answer).model_copy(update={"dims": dims}) for answer, dims in answers]
        path.write_text("".join(line.model_dump_json() + "\n" for line in verdicts))
    return run


def by_config(report: MarkReport) -> dict[str, MarkGaps]:
    return {gap.vendor_config: gap for gap in report.gaps}


def test_each_config_is_set_against_the_best_and_the_gap_shows_in_the_mark_it_lost(tmp_path: Path) -> None:
    gaps = by_config(mark_report(load_run(folder(tmp_path))))
    assert list(gaps) == [PARALLEL, YOU] and {gap.reference for gap in gaps.values()} == {EXA}
    assert gaps[YOU].quality.mean_diff == pytest.approx(-0.2)
    assert gaps[YOU].marks["coverage"].mean_diff == pytest.approx(-0.4)
    assert gaps[YOU].marks["sources_cited"].mean_diff == 0
    assert gaps[PARALLEL].marks["sources_cited"].mean_diff == pytest.approx(-0.2)


def test_a_named_reference_replaces_the_best(tmp_path: Path) -> None:
    gaps = by_config(mark_report(load_run(folder(tmp_path)), reference=YOU))
    assert gaps.keys() == {EXA, PARALLEL}
    assert gaps[EXA].marks["coverage"].mean_diff == pytest.approx(0.4)


def test_only_questions_both_were_scored_on_count(tmp_path: Path) -> None:
    run = folder(tmp_path)
    lines = run.verdicts(SCORER).read_text().splitlines(keepends=True)
    run.verdicts(SCORER).write_text("".join(lines[1:]))  # Exa's first answer loses its verdict
    assert by_config(mark_report(load_run(run)))[YOU].quality.n == 2


def test_a_reference_the_run_lacks_is_refused(tmp_path: Path) -> None:
    with pytest.raises(UnknownVendorConfig, match="tavily.search@low is not in this run"):
        mark_report(load_run(folder(tmp_path)), reference="tavily.search@low")


def test_a_run_nobody_judged_says_to_judge_it(tmp_path: Path) -> None:
    with pytest.raises(NoVerdictsFromScorer, match="run `webench judge` first"):
        mark_report(load_run(folder(tmp_path, {})))


def test_the_command_reads_the_split_it_is_given_and_writes_both_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = folder(tmp_path, split="pick")
    assert cli.run(["marks", "--run", str(tmp_path), "--split", "pick"]) == 0
    assert f"| {YOU} | 3 | **-20.0 (-20.0 to -20.0)** | **-40.0 (-40.0 to -40.0)** |" in capsys.readouterr().out
    assert MarkReport.model_validate_json((run.root / "marks.json").read_text()).split == "pick"
    assert YOU in (run.root / "marks.md").read_text()
