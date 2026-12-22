"""Board.json."""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import TypeAdapter

from tests.fixtures import SCORER, T0, config_hash, manifest, prompt, response, verdict
from webench.errors import BoardNotUsable, NoVerdictsFromScorer, ScorerVersionRequired
from webench.report.board import (
    Board,
    LegacyBoard,
    LegacyLabelBoard,
    board_of,
    build_board,
    load_run,
    parse_board,
    write_board,
)
from webench.router.measures import read_board
from webench.store import RunFolder


def _folder(tmp_path: Path) -> RunFolder:
    folder = RunFolder(tmp_path)
    folder.manifest.write_text(manifest().model_dump_json())
    folder.prompts.write_text(prompt("q1").model_dump_json(by_alias=True) + "\n")
    r = response("q1")
    folder.responses.write_text(r.model_dump_json() + "\n")
    for version in (SCORER, "other@2"):
        path = folder.verdicts(version)
        path.parent.mkdir(exist_ok=True)
        path.write_text(verdict(r, version=version).model_dump_json() + "\n")
    return folder


def test_build_board_needs_a_scorer_when_several(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    with pytest.raises(ScorerVersionRequired, match="other@2"):
        build_board(folder)
    assert build_board(folder, scorer_version=SCORER).scorer_version == SCORER


def test_build_board_refuses_a_scorer_with_no_verdict_file(tmp_path: Path) -> None:
    """A mistyped --scorer-version isn't a board of zeros under that name."""
    folder = _folder(tmp_path)
    with pytest.raises(NoVerdictsFromScorer, match=f"no verdicts from typo@1; it has: other@2, {SCORER}"):
        build_board(folder, scorer_version="typo@1")
    for path in (folder.root / "verdicts").iterdir():
        path.unlink()
    with pytest.raises(NoVerdictsFromScorer, match="run `webench judge` first"):
        build_board(folder, scorer_version=SCORER)


def test_board_json_round_trips(tmp_path: Path) -> None:
    folder = RunFolder(tmp_path)
    board = Board(
        schema_version=4,
        scope="full_split",
        run_hash="abc",
        scorer_version=SCORER,
        split="test",
        tools={},
        n_prompts={},
        job_requests={},
        comparisons=[],
        created_at=T0,
        seed=0,
    )
    write_board(folder, board)
    assert Board.model_validate_json(folder.board.read_text()) == board
    assert not list(tmp_path.glob("*.tmp"))


def test_build_board_groups_by_tool_and_compares_tiers(tmp_path: Path) -> None:
    folder = RunFolder(tmp_path)
    names = ("exa.research@low", "exa.research@high")
    folder.manifest.write_text(manifest(*names).model_dump_json())
    folder.prompts.write_text("".join(prompt(q).model_dump_json(by_alias=True) + "\n" for q in ("q1", "q2")))
    low = [response(q, names[0]) for q in ("q1", "q2")]
    high = [response(q, names[1]) for q in ("q1", "q2")]
    folder.responses.write_text("".join(r.model_dump_json() + "\n" for r in low + high))

    unscored = build_board(folder)  # no verdict file yet: responses only
    assert unscored.scorer_version is None and unscored.comparisons == []
    assert [(r.n_answered, r.n_unscored, r.quality) for r in unscored.tools["research"]] == [(2, 2, None)] * 2

    path = folder.verdicts(SCORER)
    path.parent.mkdir()
    path.write_text(
        "".join(verdict(r, coverage=4.0).model_dump_json() + "\n" for r in low)
        + "".join(verdict(r, coverage=8.0).model_dump_json() + "\n" for r in high)
    )
    board = build_board(folder)
    assert board.scorer_version == SCORER
    assert [r.vendor_config for r in board.tools["research"]] == [names[1], names[0]]  # best headline first
    assert [(c.a, c.b, c.pairing) for c in board.comparisons] == [
        (config_hash(names[0]), config_hash(names[1]), "all_asked"),
        (config_hash(names[0]), config_hash(names[1]), "both_scored"),
    ]
    assert board.comparisons[0].diff.mean_diff == pytest.approx(-0.4)


def test_board_counts_all_split_questions_even_when_every_arm_missed_them(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    folder.manifest.write_text(manifest("exa.research@high").model_dump_json())
    questions = [prompt("q1"), prompt("q2"), prompt("q3", split="pick"), prompt("q4", vertical="search")]
    folder.prompts.write_text("".join(p.model_dump_json(by_alias=True) + "\n" for p in questions))
    board = build_board(folder, scorer_version=SCORER)
    assert board.n_prompts["research"] == 2
    assert board.tools["research"][0].n_asked == 1


JOB: dict[str, Any] = {"instructions": "Be brief.", "task": "Find X.", "output_schema": {"type": "object"}}


def test_board_counts_the_questions_each_config_is_sent_as_a_job(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    folder.manifest.write_text(manifest("parallel.research@high", "exa.research@high").model_dump_json())
    questions = [prompt("q1", **JOB), prompt("q2"), prompt("q3", split="pick", **JOB)]
    folder.prompts.write_text("".join(p.model_dump_json(by_alias=True) + "\n" for p in questions))
    asked = response("q1", "parallel.research@high")
    folder.responses.write_text(asked.model_dump_json() + "\n")
    board = build_board(folder, scorer_version=SCORER)
    assert board.job_requests == {"parallel.research@high": 1, "exa.research@high": 0}


@pytest.mark.parametrize("schema", [1, 2])
@pytest.mark.parametrize("labelled", [False, True])
def test_earlier_schema_reports_remain_readable_without_inventing_a_denominator(
    tmp_path: Path, labelled: bool, schema: int
) -> None:
    folder = _folder(tmp_path)
    data = build_board(folder, scorer_version=SCORER).model_dump(mode="json")
    data["schema_version"] = schema
    del data["scope"], data["n_prompts"], data["job_requests"]
    if labelled:
        data.update(label="one", prompt_ids=["q1"])
    legacy = parse_board(json.dumps(data).encode())
    assert type(legacy) is (LegacyLabelBoard if labelled else LegacyBoard)
    assert legacy.model_dump(mode="json") == data


@pytest.mark.parametrize("labelled", [False, True])
def test_schema_two_from_the_provider_builder_preserves_prompt_counts(tmp_path: Path, labelled: bool) -> None:
    data = build_board(_folder(tmp_path), scorer_version=SCORER).model_dump(mode="json")
    del data["scope"], data["job_requests"]
    data["schema_version"] = 2
    if labelled:
        data.update(label="one", prompt_ids=["q1"])
    assert parse_board(json.dumps(data).encode()).model_dump(mode="json") == data


@pytest.mark.parametrize("selection", [{}, {"prompt_ids": ["q1"]}, {"prompt_ids": ["q1"], "label": "one"}])
def test_schema_three_reports_preserve_their_recorded_shape(tmp_path: Path, selection: dict[str, Any]) -> None:
    folder = _folder(tmp_path)
    data = build_board(folder, scorer_version=SCORER).model_dump(mode="json")
    del data["scope"]
    data.update(schema_version=3, **selection)
    assert parse_board(json.dumps(data).encode()).model_dump(mode="json") == data


@pytest.mark.parametrize("missing_status", [None, "pending", "our_error"])
def test_job_outside_an_arms_nine_attempts_does_not_change_the_request_shape(
    tmp_path: Path, missing_status: Any
) -> None:
    folder = _folder(tmp_path)
    arm = "parallel.research@high"
    folder.manifest.write_text(manifest(arm).model_dump_json())
    questions = [prompt(str(i)) for i in range(9)] + [prompt("job", **JOB)]
    folder.prompts.write_text("".join(p.model_dump_json(by_alias=True) + "\n" for p in questions))
    attempts = [response(str(i), arm) for i in range(9)]
    if missing_status:
        attempts.append(response("job", arm, status=missing_status))
    folder.responses.write_text("".join(r.model_dump_json() + "\n" for r in attempts))
    board = build_board(folder, scorer_version=SCORER)
    assert board.n_prompts["research"] == 10 and board.tools["research"][0].n_asked == 9
    assert board.job_requests[arm] == 0


def test_job_counts_follow_the_hash_when_a_resumed_run_has_two_versions_of_an_arm(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    arm = "parallel.research@high"
    saved = manifest(arm)
    current = config_hash(arm)
    saved.vendor_configs["earlier"] = saved.vendor_configs[current]
    folder.manifest.write_text(saved.model_dump_json())
    folder.prompts.write_text(prompt("q1", **JOB).model_dump_json(by_alias=True) + "\n")
    failed = response("q1", arm, status="vendor_error").model_copy(update={"vendor_config_hash": "earlier"})
    folder.responses.write_text(failed.model_dump_json() + "\n")
    assert build_board(folder, scorer_version=SCORER).job_requests == {"earlier": 1, current: 0}


@pytest.mark.parametrize("typed", [False, True], ids=["write-board", "typed-board"])
@pytest.mark.parametrize("only", [["q1"], []])
def test_saved_python_subset_is_rejected_as_a_full_split_board(tmp_path: Path, only: list[str], typed: bool) -> None:
    folder = _folder(tmp_path)
    folder.manifest.write_text(manifest("exa.research@high").model_dump_json())
    folder.prompts.write_text("".join(prompt(f"q{i}").model_dump_json(by_alias=True) + "\n" for i in range(1, 11)))
    run = load_run(folder, SCORER)
    board = board_of(run)
    if typed:
        folder.board.write_bytes(TypeAdapter(Board).dump_json(board))
    else:
        write_board(folder, board)
    full = read_board(str(folder.board), None).board
    assert (full.tools["research"][0].n_asked, full.n_prompts["research"]) == (1, 10)
    subset = board_of(run, only=only)
    assert subset.n_prompts["research"] == len(only)
    if typed:
        folder.board.write_bytes(TypeAdapter(Board).dump_json(subset))
    else:
        write_board(folder, subset)
    with pytest.raises(BoardNotUsable, match="subset.*full"):
        read_board(str(folder.board), None)
