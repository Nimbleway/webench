"""A release run's candidate that someone added to or built otherwise by hand, and a judgement that failed in part."""

import json
from dataclasses import replace
from pathlib import Path
from threading import Semaphore
from typing import Any

from tests.judge_fakes import FakeJudge, dims
from tests.release_run_fakes import NEXT_DAY, PAIRS, Outside, attempt, make_root, written
from tests.release_run_targets_fakes import FullBaseline, StoredOutside, boards_of, make_full_root
from webench.api.router_build import BuildToolTableRequest, build_stage2
from webench.api.router_build_providers import BuildMethodTableRequest, build_method_table
from webench.router.eval import RouterEvalRequest, evaluate_router
from webench.scoring.judge_shapes import Judgement


class PartialAtFirst(FakeJudge):
    """A FakeJudge one of whose dimensions fails in its first ``partial`` judgements."""

    def __init__(self, partial: int) -> None:
        super().__init__()
        self.partial = Semaphore(partial)

    def score(self, item: Any, evidence: Any) -> Judgement:
        judged: Judgement = super().score(item, evidence)
        if not self.partial.acquire(blocking=False):  # judgements run in parallel, so each takes its own turn
            return judged
        return replace(judged, dimensions=dims(8, 6, 7, 9, errors=1), scored=4)


def score_by_hand(root: Path) -> None:
    evaluate_router(
        RouterEvalRequest(
            candidate=root / "out" / "candidate",
            release=root / "release.toml",
            datasets=str(root / "data"),
            cache=root / ".cache",
        )
    )


def test_a_router_file_added_by_hand_is_left_out_again(tmp_path: Path) -> None:
    root = make_full_root(tmp_path)
    done = attempt(root, StoredOutside(baseline=FullBaseline(), judge=FakeJudge()), boards=boards_of(root))
    candidate = root / "out" / "candidate"
    files = written(root, "candidate/candidate.json")["files"]
    assert done.result.result == "passed" and "stage2.json" not in files

    build_stage2(
        root,
        BuildToolTableRequest(
            out=candidate,
            release=root / "release.toml",
            datasets=str(root / "data"),
            cache=root / ".cache",
            trained_at=NEXT_DAY.date(),
        ),
    )
    score_by_hand(root)
    assert "stage2.json" in written(root, "candidate/candidate.json")["files"]
    second = StoredOutside(baseline=FullBaseline(), day=NEXT_DAY)
    again = attempt(root, second, boards=boards_of(root))

    assert again.result.result == "passed" and second.asked() == []
    assert written(root, "candidate/candidate.json")["files"] == files
    assert not (candidate / "stage2.json").exists()


def test_a_provider_table_carried_from_another_one_is_made_again_from_the_baselines(tmp_path: Path) -> None:
    root = make_full_root(tmp_path)
    attempt(root, StoredOutside(baseline=FullBaseline()), boards=boards_of(root))
    table = root / "out" / "candidate" / "method_table.json"
    built = table.read_bytes()

    build_method_table(
        root, BuildMethodTableRequest(out=table.parent, release=root / "release.toml", boards=list(boards_of(root)))
    )
    score_by_hand(root)
    assert table.read_bytes() != built
    second = StoredOutside(baseline=FullBaseline(), day=NEXT_DAY)
    assert attempt(root, second, boards=boards_of(root)).result.result == "passed"
    assert table.read_bytes() == built and second.asked() == []


def test_a_file_built_under_another_webrouter_is_made_again(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    attempt(root, Outside())
    path = root / "out" / "candidate" / "candidate.json"
    recorded = json.loads(path.read_bytes())
    ours = recorded["artifacts"]["tool_table"]["web_router_version"]
    recorded["artifacts"]["tool_table"]["web_router_version"] = "0.0.1"
    path.write_text(json.dumps(recorded))

    second = Outside(day=NEXT_DAY)
    assert attempt(root, second).result.result == "passed"
    assert written(root, "candidate/candidate.json")["artifacts"]["tool_table"]["web_router_version"] == ours
    assert second.asked() == []


def test_a_gate_that_fails_for_a_judgement_failed_in_part_leaves_the_run_incomplete(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    first = Outside(judge=PartialAtFirst(1))
    result = attempt(root, first).result
    assert (result.result, result.stopped) == ("incomplete", None) and len(first.asked()) == PAIRS
    assert any("judged" in failure for failure in result.failures)
    second = Outside(day=NEXT_DAY)
    assert attempt(root, second).result.result == "passed" and second.asked() == []
