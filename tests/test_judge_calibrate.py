"""`webench judge-check calibrate`: judge versions compared on answers whose errors are known, and one chosen by a rule
fixed first. Offline: one fake judge per version, invented answers."""

import json
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import FakeClock
from tests.judge_fakes import FakeJudge, dims, scorer
from webench import api
from webench.api import CalibrateRequest, CheckOutcome, CheckPlan, Runtime
from webench.errors import CalibrationChanged, InvalidCalibration, InvalidRunName
from webench.scoring.judge_shapes import Dimension, EvidenceLike, JudgeInput, Judgement, JudgeTokenPrice, Usage

A, B, C = "judge-a", "judge-b", "judge-c"
Score = float | dict[str, Dimension]


class WatchedJudge(FakeJudge):
    """A FakeJudge that also logs its verdicts to a list shared by all versions, notes whether ``watched`` existed when
    it was called, and uses a model without a price for the answers in ``unpriced``."""

    def __init__(self, version: str, log: list[tuple[str, str]], watched: Path) -> None:
        super().__init__(version)
        self.log = log
        self.watched = watched
        self.watched_existed: list[bool] = []
        self.unpriced: set[str] = set()

    def gather_evidence(self, item: JudgeInput, tools: Any = None) -> Any:
        self.watched_existed.append(self.watched.exists())
        return super().gather_evidence(item, tools)

    def score(self, item: JudgeInput, evidence: EvidenceLike) -> Judgement:
        self.log.append((self.version, item.answer))
        judgement = super().score(item, evidence)
        if item.answer not in self.unpriced:
            return judgement
        return replace(judgement, usage=[Usage("judge", "unpriced", calls=1, input_tokens=1, output_tokens=1)])


def toml(table: dict[str, Any], name: str = "") -> str:
    """Tables after plain values; JSON's strings, numbers and lists are TOML's."""
    lines = [f"[{name}]"] if name else []
    lines += [f"{key} = {json.dumps(value)}" for key, value in table.items() if not isinstance(value, dict)]
    nested = [toml(v, f"{name}.{k}" if name else k) for k, v in table.items() if isinstance(v, dict)]
    return "\n".join([*lines, *nested])


def tree(root: Path) -> dict[str, bytes | None]:
    return {str(p.relative_to(root)): p.read_bytes() if p.is_file() else None for p in root.rglob("*")}


class World:
    """A repo root with cases.jsonl, a config outside it, and one scripted judge per version. A verdict costs $1 unless
    ``usd`` says otherwise. Scores given for a case are the versions' in order, the reference's first."""

    def __init__(self, tmp_path: Path, versions: Sequence[str] = (A, B), **rule: Any) -> None:
        self.root, self.config_path = tmp_path / "root", tmp_path / "configs" / "calibrate.toml"
        for made in (self.root, self.config_path.parent):
            made.mkdir(parents=True)
        self.folder = self.root / "runs" / "v3" / "calibrate-first"
        self.log: list[tuple[str, str]] = []
        self.judges = {v: WatchedJudge(v, self.log, self.folder / "plan.json") for v in versions}
        self.usd = dict.fromkeys(versions, 1.0)
        self.rule: dict[str, Any] = {"target": "number", **rule}
        self.config: dict[str, Any] = {
            "name": "first",
            "reference": versions[0],
            "candidates": list(versions[1:]),
            "cases": "cases.jsonl",
        }
        self.config_text: str | None = None
        self.more_lines = ""
        self.cases: list[dict[str, Any]] = []

    def add(self, case_id: str, *scores: Score, **fields: Any) -> None:
        answer = f"answer {case_id}"
        self.cases.append({"id": case_id, "question": f"question {case_id}", "answer": answer, **fields})
        for judge, score in zip(self.judges.values(), scores, strict=True):
            judge.judgements[answer] = score if isinstance(score, dict) else dims(*[score] * 5)

    def pair(self, case_id: str, kind: str, *drops: float, question: str = "", **fields: Any) -> None:
        """An original every version scores 90 and its copy, whose coverage falls by the version's drop in points."""
        shared = {"question": question or f"question {case_id}", **fields}
        self.add(case_id, *[9.0] * len(drops), **shared)
        copies = [dims(9, 9 - drop / 10, 9, 9, 9) for drop in drops]
        self.add(f"{case_id}-copy", *copies, error=kind, original=case_id, dimension="coverage", **shared)

    def kind(self, kind: str, questions: int, *drops: float | Sequence[float], **fields: Any) -> None:
        """One pair per question; a version's drops given as a sequence are cycled through."""
        cycles = [[d] if isinstance(d, int | float) else d for d in drops]
        for i in range(questions):
            self.pair(f"{kind}-{i}", kind, *[c[i % len(c)] for c in cycles], **fields)

    def labelled(self, label: str, count: int, *scores: float) -> None:
        for i in range(count):
            self.add(f"{label}-{i}", *scores, label=label)

    def case(self, case_id: str) -> dict[str, Any]:
        (found,) = [case for case in self.cases if case["id"] == case_id]
        return found

    def drop(self, *case_ids: str) -> None:
        self.cases = [case for case in self.cases if case["id"] not in case_ids]

    def write(self) -> None:
        text = self.config_text
        self.config_path.write_text(toml({**self.config, "rule": self.rule}) if text is None else text)
        rows = "".join(json.dumps(case) + "\n" for case in self.cases)
        (self.root / "cases.jsonl").write_text(rows + self.more_lines)

    def runtime(self) -> Runtime:
        def price(version: str) -> JudgeTokenPrice:
            usd: dict[str, float | None] = {"valar:judge": self.usd[version], "unpriced": None}
            return lambda model, *tokens: usd.get(model, 0.0)

        return Runtime(
            judges=lambda env, policy, version: scorer(self.judges[version], policy=policy, price=price(version)),
            clock=FakeClock(),
        )

    def run(self, max_usd: float | None = None, workers: int = 8) -> CheckOutcome:
        self.write()
        request = CalibrateRequest(config=self.config_path, max_usd=max_usd, workers=workers)
        return api.judge_check(self.root, request, {}, runtime=self.runtime())

    def plan(self) -> CheckPlan:
        self.write()
        return api.plan_judge_check(self.root, CalibrateRequest(config=self.config_path), {}, runtime=self.runtime())

    def report(self, max_usd: float | None = None, workers: int = 8) -> Any:
        out = self.run(max_usd, workers)
        assert out.report_json is not None
        return json.loads(out.report_json.read_text())

    def lines(self, candidate: str = B) -> Any:
        return self.report()["candidates"][candidate]["lines"]

    def calls(self) -> list[str]:
        return [answer for judge in self.judges.values() for answer in [*[a for a, _ in judge.gathered], *judge.scored]]

    def forget_calls(self) -> None:
        for judge in self.judges.values():
            judge.gathered.clear()
            judge.scored.clear()

    def answers(self) -> list[str]:
        return sorted(case["answer"] for case in self.cases)

    def choice(self) -> Any:
        return json.loads((self.folder / "choice.json").read_text())


# --- the lines --------------------------------------------------------------------------------------------------------


def test_a_kind_line_is_the_fall_on_the_named_dimension_or_on_overall_quality_when_none_is_named(
    tmp_path: Path,
) -> None:
    w = World(tmp_path)
    w.kind("number", 20, 40, 60)
    for i in range(20):
        w.add(f"date-{i}", 9.0, 9.0, question=f"date question {i}")
        # overall: (10+10+5+5+5)/5 = 7 for the reference, (10+10+2+2+6)/5 = 6 for the candidate
        copies = dims(10, 10, 5, 5, 5), dims(10, 10, 2, 2, 6)
        w.add(f"date-{i}-copy", *copies, question=f"date question {i}", error="date", original=f"date-{i}")
    lines = w.lines()
    values = {k: [lines[k][f] for f in ("reference", "candidate", "difference")] for k in ("number", "date")}
    assert values["number"] == pytest.approx([40.0, 60.0, 20.0])
    assert values["date"] == pytest.approx([20.0, 30.0, 10.0])
    assert (lines["number"]["questions"], lines["date"]["questions"]) == (20, 20)


def test_undamaged_and_right_wrong_read_the_right_cases_and_a_line_without_cases_is_absent(tmp_path: Path) -> None:
    w = World(tmp_path / "labelled")
    w.kind("number", 20, 20, 30)  # originals: 90
    w.labelled("right", 20, 7.0, 8.0)
    w.labelled("wrong", 20, 2.0, 1.0)
    w.add("neither", 0.0, 0.0)
    lines = w.lines()
    assert set(lines) == {"number", "undamaged", "right_wrong"}
    undamaged, right_wrong = lines["undamaged"], lines["right_wrong"]
    assert undamaged["questions"] == 40
    # (20 * 90 + 20 * 70) / 40 = 80, and with 80 for the right ones 85
    assert [undamaged["reference"], undamaged["candidate"]] == pytest.approx([80.0, 85.0])
    assert [right_wrong["reference"], right_wrong["candidate"]] == pytest.approx([50.0, 70.0])

    only_right = World(tmp_path / "only right")
    only_right.kind("number", 20, 20, 30)
    only_right.labelled("right", 20, 7.0, 8.0)
    assert set(only_right.lines()) == {"number", "undamaged"}

    no_copies = World(tmp_path / "no copies", target="right_wrong")
    no_copies.labelled("right", 20, 7.0, 8.0)
    no_copies.labelled("wrong", 20, 2.0, 1.0)
    assert set(no_copies.lines()) == {"undamaged", "right_wrong"}


def test_several_answers_to_one_question_count_as_one_question_averaged_first(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.kind("number", 20, 20, 30)
    for i in range(30):
        w.pair(f"thrice-{i}", "thrice", 20, 30, question=f"asked thrice {i % 10}")
    for i in range(3):
        w.pair(f"uneven-{i}", "uneven", 60, 80, question="asked often")
    w.pair("uneven-3", "uneven", 20, 20, question="asked once")
    lines = w.lines()
    assert (lines["thrice"]["questions"], lines["thrice"]["verdict"]) == (10, "too few questions")
    assert lines["uneven"]["questions"] == 2
    # per question: (60 + 20) / 2 = 40, (80 + 20) / 2 = 50; per copy it would be 50 and 65
    values = [lines["uneven"][f] for f in ("reference", "candidate", "difference")]
    assert values == pytest.approx([40.0, 50.0, 10.0])


# --- the difference and its range -------------------------------------------------------------------------------------


def test_the_difference_uses_answers_both_have_and_the_same_config_gives_the_same_numbers(tmp_path: Path) -> None:
    def candidates(name: str, workers: int) -> Any:
        w = World(tmp_path / name, max_missing=0.5)
        w.kind("number", 25, [80, 20, 20, 20, 20], [30, 90, 30, 30, 30])
        w.kind("date", 25, 20, [5, 50, 15, 40, 22, 61, 33])
        for i in range(0, 25, 5):
            w.judges[B].raises[f"answer number-{i}-copy"] = "the judge model failed"
            w.judges[A].raises[f"answer number-{i + 1}-copy"] = "the judge model failed"
        return w.report(workers=workers)["candidates"]

    first = candidates("first", workers=8)
    number, date = first[B]["lines"]["number"], first[B]["lines"]["date"]
    # five questions lack the candidate's score, five others the reference's
    assert (number["questions"], number["difference"]) == (15, pytest.approx(10.0))
    assert date["low"] < date["difference"] < date["high"]
    assert candidates("again", workers=1) == first


def test_two_candidates_widen_each_range_to_97_5_percent(tmp_path: Path) -> None:

    def noisy(name: str, *versions: str) -> Any:
        w = World(tmp_path / name, (A, *versions))
        w.kind("number", 42, 20, *[range(20, 41)] * len(versions))
        return w.report()

    alone, both = noisy("alone", B), noisy("both", B, C)
    assert (alone["level"], both["level"]) == (pytest.approx(0.95), pytest.approx(0.975))
    narrow, wide = (report["candidates"][B]["lines"]["number"] for report in (alone, both))
    assert narrow["difference"] == wide["difference"] == pytest.approx(10.0)
    assert 0 < narrow["high"] - narrow["low"] < wide["high"] - wide["low"]


# --- the verdict ------------------------------------------------------------------------------------------------------


def test_a_line_is_better_worse_or_not_shown_and_never_called_no_difference(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.kind("number", 24, 20, [25, 30, 35])
    w.kind("date", 24, 20, [15, 10, 5])
    w.kind("name", 24, 20, [10, 30])
    w.kind("source", 24, 20, 20)
    out = w.run()
    assert out.report_json and out.report_md
    lines = json.loads(out.report_json.read_text())["candidates"][B]["lines"]
    assert {name: line["verdict"] for name, line in lines.items()} == {
        "number": "better",
        "date": "worse",
        "name": "not shown",
        "source": "not shown",
        "undamaged": "not shown",
    }
    assert lines["number"]["low"] > 0 > lines["date"]["high"]
    assert lines["name"]["low"] < 0 < lines["name"]["high"]
    for text in (out.report_json.read_text(), out.report_md.read_text()):
        assert "not shown" in text and "no difference" not in text.lower()


@pytest.mark.parametrize(
    ("line", "counts", "verdict"),
    [
        ("date", (19,), "too few questions"),
        ("date", (20,), "better"),
        ("right_wrong", (25, 19), "too few questions"),
        ("right_wrong", (19, 25), "too few questions"),
        ("right_wrong", (20, 20), "better"),
    ],
)
def test_a_line_under_20_questions_is_too_few_whatever_its_numbers(
    tmp_path: Path, line: str, counts: tuple[int, ...], verdict: str
) -> None:
    w = World(tmp_path)
    w.kind("number", 20, 20, 30)
    if line == "date":
        w.kind("date", counts[0], 20, 30)
    else:
        w.labelled("right", counts[0], 8.0, 9.0)
        w.labelled("wrong", counts[1], 2.0, 1.0)
    assert w.lines()[line]["verdict"] == verdict


def test_a_question_with_a_right_and_a_wrong_answer_is_drawn_whole(tmp_path: Path) -> None:
    """On each question the candidate moves the right and the wrong answer by as much, in opposite directions, so the
    question's gap moves by twice that. Drawing the two sides apart would call this lucky set better."""
    w = World(tmp_path)
    w.kind("number", 20, 20, 30)
    for i in range(20):
        shift = 1.0 if i % 10 < 7 else -1.0
        w.add(f"right-{i}", 5.0, 5.0 + shift, label="right", question=f"asked {i}")
        w.add(f"wrong-{i}", 5.0, 5.0 - shift, label="wrong", question=f"asked {i}")
    line = w.lines()["right_wrong"]
    assert (line["questions"], line["difference"]) == (20, pytest.approx(8.0))
    assert line["verdict"] == "not shown"


# --- the choice -------------------------------------------------------------------------------------------------------


def test_a_candidate_better_on_the_target_and_worse_on_nothing_is_chosen(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.kind("number", 20, 20, [25, 30, 35])
    w.kind("date", 20, 20, 20)
    out = w.run()
    assert out.report_json
    report = json.loads(out.report_json.read_text())
    assert (report["chosen"], report["candidates"][B]["passes"]) == (B, True)
    assert B in report["reason"] and out.result == report["reason"]
    assert w.choice() == {"chosen": B, "reference": A, "reason": report["reason"]}


@pytest.mark.parametrize(
    ("number", "date", "verdicts"),
    [([25, 30, 35], [15, 10, 5], ("better", "worse")), ([10, 32], [20], ("not shown", "not shown"))],
    ids=["worse on another line", "not shown better on the target"],
)
def test_no_candidate_is_chosen_when_none_is_better(
    tmp_path: Path, number: list[float], date: list[float], verdicts: tuple[str, str]
) -> None:
    w = World(tmp_path)
    w.kind("number", 24, 20, number)
    w.kind("date", 24, 20, date)
    report = w.report()
    candidate = report["candidates"][B]
    assert (candidate["lines"]["number"]["verdict"], candidate["lines"]["date"]["verdict"]) == verdicts
    assert (report["chosen"], candidate["passes"]) == (None, False)
    assert "none is better: keep judge-a" in report["reason"]
    assert w.choice() == {"chosen": None, "reference": A, "reason": report["reason"]}


@pytest.mark.parametrize(
    ("questions", "max_loss", "verdict", "passes"),
    [
        # differences of +10 and -10 in turn: the low end is about -1.96 * 10 / sqrt(40) = -3.1
        (40, {"date": 1.0}, "not shown", False),
        (40, {"date": 8.0}, "not shown", True),
        (18, {}, "too few questions", True),
    ],
)
def test_a_max_loss_line_must_be_shown_to_lose_less_than_that(
    tmp_path: Path, questions: int, max_loss: dict[str, float], verdict: str, passes: bool
) -> None:
    w = World(tmp_path, max_loss=max_loss)
    w.kind("number", 20, 20, 30)
    w.kind("date", questions, 20, [30, 10])
    report = w.report()
    candidate = report["candidates"][B]
    assert candidate["lines"]["date"]["verdict"] == verdict
    assert (candidate["passes"], report["chosen"]) == (passes, B if passes else None)


@pytest.mark.parametrize(
    ("versions", "drops", "chosen"),
    [((A, B, C), (20, 30, 40), C), ((A, B, C), (20, 40, 30), B), ((A, C, B), (20, 30, 30), C)],
    ids=["larger gain second", "larger gain first", "tie"],
)
def test_of_two_that_pass_the_larger_target_gain_wins_and_a_tie_goes_to_the_first_listed(
    tmp_path: Path, versions: tuple[str, ...], drops: tuple[float, ...], chosen: str
) -> None:
    w = World(tmp_path, versions)
    w.kind("number", 20, *drops)
    report = w.report()
    assert [report["candidates"][v]["passes"] for v in (B, C)] == [True, True]
    assert (report["chosen"], w.choice()["chosen"]) == (chosen, chosen)


@pytest.mark.parametrize(("version", "missing", "chosen"), [(B, 3, None), (A, 3, None), (B, 2, B), (A, 2, B)], ids=str)
def test_nothing_is_decided_when_a_version_lacks_more_than_max_missing_of_the_scores(
    tmp_path: Path, version: str, missing: int, chosen: str | None
) -> None:
    w = World(tmp_path, max_missing=0.04)  # 2 of the 50 answers
    w.kind("number", 25, 20, 30)
    judge = w.judges[version]
    judge.raises["answer number-0-copy"] = "the judge model failed"
    for i in range(1, missing):
        judge.judgements[f"answer number-{i}-copy"] = dims(9, errors=4)  # no coverage score
    report = w.report()
    assert report["missing"] == {A: 0, B: 0, version: missing}
    assert report["chosen"] == chosen
    assert ("not decided" in report["reason"]) == (chosen is None)
    if chosen is None:
        assert all(part in report["reason"] for part in (A, B, str(missing)))


# --- the same conditions ----------------------------------------------------------------------------------------------


def test_a_vendor_never_checks_an_answer_from_its_own_hosted_server(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.kind("number", 20, 20, 30, vendor="Exa-MCP")
    w.run()
    assert "exa" not in {vendor for judge in w.judges.values() for _, vendor in judge.gathered}


def test_every_version_checks_an_answer_with_the_vendor_the_reference_picks(tmp_path: Path) -> None:
    w = World(tmp_path, (A, B, C))
    w.kind("number", 21, 20, 30, 30)
    w.kind("date", 2, 20, 30, 30, vendor="nimble")
    expected: dict[str, str] = {}
    for i in range(21):
        for shift, judge in enumerate(w.judges.values()):
            judge.question_keys[f"question number-{i}"] = f"{(i + shift) % 3:08x}"
        vendor = ("nimble", "exa", "parallel")[i % 3]
        expected |= {f"answer number-{i}": vendor, f"answer number-{i}-copy": vendor}
    for i in range(2):
        for judge, key in zip(w.judges.values(), ("00000000", "00000001", "00000002"), strict=True):
            judge.question_keys[f"question date-{i}"] = key
        # its author nimble is kept out: the reference picks the first of exa and parallel
        expected |= {f"answer date-{i}": "exa", f"answer date-{i}-copy": "exa"}
    w.run()
    assert {version: dict(judge.gathered) for version, judge in w.judges.items()} == {
        A: expected,
        B: expected,
        C: expected,
    }


def test_a_candidate_without_one_of_the_references_evidence_vendors_is_refused_before_any_call(tmp_path: Path) -> None:
    w = World(tmp_path, (A, B, C))
    w.kind("number", 20, 20, 30, 30)
    w.judges[B].providers = ["tavily", "parallel", "exa", "nimble"]
    w.judges[C].providers = ["nimble", "parallel"]
    for start in (w.plan, w.run):
        with pytest.raises(InvalidCalibration, match=C):
            start()
    assert w.calls() == []
    w.judges[C].providers = ["parallel", "nimble", "exa"]
    assert w.run().not_done == 0


@pytest.mark.parametrize("workers", [1, 8])
def test_every_version_judges_something_before_any_version_judges_the_last_answer(tmp_path: Path, workers: int) -> None:
    w = World(tmp_path, (A, B, C))
    w.kind("number", 30, 20, 30, 30)
    w.run(workers=workers)
    order = [version for version, _ in w.log]
    assert {version: order.count(version) for version in w.judges} == {A: 60, B: 60, C: 60}
    firsts = [order.index(version) for version in w.judges]
    lasts = [len(order) - 1 - order[::-1].index(version) for version in w.judges]
    assert max(firsts) < min(lasts)


@pytest.mark.parametrize("differs", [True, False])
def test_the_report_opens_with_a_warning_only_when_a_version_gathers_evidence_differently(
    tmp_path: Path, differs: bool
) -> None:
    w = World(tmp_path, (A, B, C))
    w.kind("number", 20, 20, 30, 30)
    if differs:
        w.judges[C].evidence_sha256 = "other evidence"
    out = w.run()
    assert out.report_md
    first_line = out.report_md.read_text().splitlines()[0]
    if differs:
        assert C in first_line and B not in first_line and "evidence" in first_line
    else:
        assert first_line == "# Judge check: calibrate"


# --- frozen, resumed, capped ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "named"),
    [
        (lambda w: w.rule.update(max_loss={"undamaged": 3.0}), "rule"),
        (lambda w: w.config.update(seed=1), "seed"),
        (lambda w: setattr(w.judges[B], "version_sha256", "edited"), B),
        (lambda w: w.case("number-7-copy").update(answer="reworded"), "cases|answers"),
        (lambda w: w.config.update(usd_per_answer=0.5), None),
    ],
    ids=["rule", "seed", "version digest", "cases", "usd_per_answer"],
)
def test_what_was_compared_is_saved_before_the_first_call_and_cannot_change_after_it(
    tmp_path: Path, change: Callable[[World], None], named: str | None
) -> None:
    w = World(tmp_path)
    w.config["usd_per_answer"] = 0.05
    w.kind("number", 20, 20, 30)
    assert w.run(max_usd=5).not_done > 0
    existed = [e for judge in w.judges.values() for e in judge.watched_existed]
    assert existed and all(existed)
    saved = (w.folder / "plan.json").read_text()
    assert "sha of judge-a" in saved and "sha of judge-b" in saved
    w.forget_calls()
    change(w)
    if named is None:
        w.plan()
        assert w.run(max_usd=1000, workers=1).not_done == 0
        return
    before = tree(w.folder)
    for start in (w.plan, w.run):
        with pytest.raises(CalibrationChanged, match=f"(?i){named}"):
            start()
    assert w.calls() == [] and tree(w.folder) == before


def test_running_again_judges_only_what_is_missing(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.kind("number", 20, 20, 30)
    w.judges[B].raises["answer number-3-copy"] = "the judge model failed"
    assert w.report()["missing"] == {A: 0, B: 1}
    w.judges[B].raises.clear()
    assert w.plan().judge_calls == 1
    w.forget_calls()
    report = w.report()
    assert (w.judges[A].scored, w.judges[B].scored) == ([], ["answer number-3-copy"])
    assert (report["missing"], report["chosen"]) == ({A: 0, B: 0}, B)
    w.forget_calls()
    assert w.report() == report and w.calls() == []


def test_a_cap_covers_all_versions_and_shows_counts_only_until_a_later_run_finishes(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.kind("number", 20, 20, 30)
    out = w.run(max_usd=70, workers=1)  # of $80: 40 answers, two versions, $1 a verdict
    assert out.report_json and out.report_md and out.stopped and out.result
    assert 70 <= out.done <= 71  # at most one more call was under way in the other version
    assert (out.done, out.done + out.not_done) == (len(w.log), 80)
    report = json.loads(out.report_json.read_text())
    assert (report["candidates"], report["chosen"], report["reason"]) == ({}, None, out.result)
    assert out.result.startswith("not finished")
    shown = out.report_md.read_text().lower()
    assert not [word for word in ("better", "worse", "not shown", "undamaged") if word in shown]
    assert not (w.folder / "choice.json").exists()

    finished = w.run()
    assert (finished.done, finished.not_done, finished.stopped) == (80, 0, None)
    assert w.choice()["chosen"] == B
    assert {version: sorted(judge.scored) for version, judge in w.judges.items()} == {A: w.answers(), B: w.answers()}


# --- files and the dry run --------------------------------------------------------------------------------------------


def test_the_folder_and_the_report_hold_what_was_measured_and_a_bad_name_writes_nothing(tmp_path: Path) -> None:
    w = World(tmp_path / "priced")
    w.kind("number", 20, 20, 30)
    w.usd[B] = 2.0
    out = w.run()
    checks = w.folder / "checks"
    assert (out.run_dir, out.report_json, out.report_md) == (
        w.folder,
        checks / "calibrate.json",
        checks / "calibrate.md",
    )
    assert (out.done, out.not_done, out.stopped) == (80, 0, None)
    report = json.loads((checks / "calibrate.json").read_text())
    lines = report["candidates"][B]["lines"]
    assert [lines[name].pop("verdict") for name in ("number", "undamaged")] == ["better", "not shown"]
    fields = ("questions", "reference", "candidate", "difference", "low", "high")
    assert lines["number"] == pytest.approx(dict(zip(fields, (20, 20, 30, 10, 10, 10), strict=True)))
    assert lines["undamaged"] == pytest.approx(dict(zip(fields, (20, 90, 90, 0, 0, 0), strict=True)))
    assert (report["level"], report["missing"]) == (pytest.approx(0.95), {A: 0, B: 0})
    assert report["cost_usd"] == pytest.approx({A: 40.0, B: 80.0})

    unpriced = World(tmp_path / "unpriced")
    unpriced.kind("number", 20, 20, 30)
    unpriced.judges[B].unpriced = {"answer number-4"}
    assert unpriced.report()["cost_usd"] == {A: pytest.approx(40.0), B: None}

    for i, name in enumerate(("a/b", "..")):
        bad = World(tmp_path / f"bad {i}")
        bad.kind("number", 20, 20, 30)
        bad.config["name"] = name
        bad.write()
        before = tree(tmp_path)
        for start in (bad.plan, bad.run):
            with pytest.raises(InvalidRunName):
                start()
        assert tree(tmp_path) == before and bad.calls() == []


def test_a_dry_run_counts_what_is_missing_and_its_cost_without_a_call_or_a_file(tmp_path: Path) -> None:
    w = World(tmp_path, (A, B, C))
    w.kind("number", 20, 20, 30, 30)
    w.write()
    before = tree(tmp_path)
    unset = w.plan()
    assert (unset.judge_calls, unset.judge_cost_usd) == (120, None)
    assert tree(tmp_path) == before

    w.config["usd_per_answer"] = 0.05
    w.write()
    before = tree(tmp_path)
    planned = w.plan()
    assert (planned.run_dir, planned.judge_calls) == (w.folder, 120)
    assert planned.judge_cost_usd == pytest.approx(6.0)
    assert planned.judge_cost_source == "usd_per_answer in the config"
    assert tree(tmp_path) == before and w.calls() == []

    w.run()
    w.forget_calls()
    before = tree(tmp_path)
    after = w.plan()
    assert (after.judge_calls, after.judge_cost_usd) == (0, 0.0)
    assert tree(tmp_path) == before and w.calls() == []


# --- bad input --------------------------------------------------------------------------------------------------------

CONFIG = r"calibrate\.toml"
COPY = "number-3-copy"
UNSHIPPED = "web-evals-v999.0"


@pytest.mark.parametrize(
    ("spoil", "named"),
    [
        pytest.param(lambda w: setattr(w, "config_text", 'name = "first'), CONFIG, id="config is not TOML"),
        pytest.param(lambda w: w.config.update(sede=1), CONFIG, id="unknown key"),
        pytest.param(lambda w: w.rule.update(max_los={"undamaged": 3.0}), CONFIG, id="unknown rule key"),
        pytest.param(lambda w: w.config.update(planted={"run": "runs/v3/x"}), CONFIG, id="cases and planted"),
        pytest.param(lambda w: w.config.pop("cases"), CONFIG, id="neither cases nor planted"),
        pytest.param(lambda w: w.config.update(candidates=[B, B]), CONFIG, id="repeated candidate"),
        pytest.param(lambda w: w.config.update(candidates=[B, A]), CONFIG, id="candidate is the reference"),
        pytest.param(lambda w: w.config.update(cases="absent.jsonl"), r"absent\.jsonl", id="no cases file"),
        pytest.param(lambda w: setattr(w, "more_lines", "{oops\n"), r"cases\.jsonl", id="row is not JSON"),
        pytest.param(lambda w: w.cases.append(w.case("right-0")), "right-0", id="duplicate id"),
        pytest.param(lambda w: w.case(COPY).pop("original"), COPY, id="error without original"),
        pytest.param(lambda w: w.case(COPY).update(original="absent"), COPY, id="original not in the file"),
        pytest.param(lambda w: w.case(COPY).update(original="twin-copy"), COPY, id="original is a copy"),
        pytest.param(lambda w: w.case(COPY).update(original="number-4"), COPY, id="original of another question"),
        pytest.param(lambda w: w.case(COPY).update(label="wrong"), COPY, id="label on a copy"),
        pytest.param(lambda w: w.case(COPY).update(dimension="charm"), COPY, id="unknown dimension"),
        pytest.param(lambda w: w.case(COPY).update(error="undamaged"), COPY, id="error called undamaged"),
        pytest.param(lambda w: w.case(COPY).update(error="right_wrong"), COPY, id="error called right_wrong"),
        pytest.param(lambda w: w.rule.update(target="date"), CONFIG, id="target is no line"),
        pytest.param(lambda w: w.rule.update(max_loss={"right_wrong": 3.0}), CONFIG, id="max_loss is no line"),
        pytest.param(lambda w: w.rule.update(max_loss={"number": 3.0}), CONFIG, id="max_loss names the target"),
        pytest.param(lambda w: w.rule.update(max_loss={"twin": 50.0}), "twin", id="max_loss under 20 questions"),
        pytest.param(lambda w: w.case("right-0").update(vendor="Exa Labs"), "right-0", id="vendor nobody knows"),
        pytest.param(lambda w: w.case("right-0").update(vendor="exa.search@high"), "right-0", id="vendor config"),
        pytest.param(lambda w: w.drop("number-5-copy", "number-6-copy"), CONFIG, id="target with 19 questions"),
        pytest.param(
            lambda w: w.config.update(reference="web-evals-v1.0", candidates=[UNSHIPPED]),
            UNSHIPPED,
            id="version that does not ship",
        ),
    ],
)
def test_bad_input_is_refused_by_name_before_any_call_with_nothing_written(
    tmp_path: Path, spoil: Callable[[World], object], named: str
) -> None:
    w = World(tmp_path)
    w.kind("number", 21, 20, 30)  # one spoiled copy still leaves the target 20 questions
    w.pair("twin", "twin", 20, 30, question="question number-3")
    w.add("right-0", 8.0, 8.0, label="right")
    spoil(w)
    w.write()
    before = tree(tmp_path)
    request = CalibrateRequest(config=w.config_path)
    runtime = Runtime(clock=FakeClock()) if named == UNSHIPPED else w.runtime()
    for start in (api.plan_judge_check, api.judge_check):
        with pytest.raises(InvalidCalibration, match=named):
            start(w.root, request, {}, runtime=runtime)
    assert w.calls() == [] and tree(tmp_path) == before
