"""`webench router compare-providers` on invented answers: each rival against today's choice, the whole line of picks,
and every way the answers can't carry a verdict."""

import json
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from webrouter_data_driven.methods import MethodRow, checked_rows

from tests.fixtures import SCORER, T0, WRITER, FakeClock, prompt, response, verdict
from webench import api
from webench.cli import __main__ as cli
from webench.config import VendorConfig, load_vendor_configs
from webench.errors import CandidateFolderUnusable, InvalidProviderRule, NoProviderVerdict, ProvidersAlreadyRead
from webench.hashing import sha256_hex, vendor_config_hash
from webench.models import AnswerWriterConfig, RunManifest, Vertical
from webench.router.candidate import Artifact, write_candidate
from webench.router.method_table import METHOD_TABLE_FILE
from webench.router.modes import Tier, tier_of
from webench.router.pick_grid import pick, whole_line, within_reach
from webench.router.provider_answers import Answer, Setting
from webench.router.provider_compare import compare
from webench.router.provider_rule import ProviderRule, load_provider_rule
from webench.store import RunFolder, append_jsonl
from webench.store.folder import manifest_entries, write_prompts

ROOT = Path(__file__).resolve().parents[1]
RULE = """
description = "made-up bars"
lead = 0.95
may_lose_points_per_call = 2.0
may_add_pct = 10.0
least_pct = 1.0
max_failed_share = 0.1
min_complete_share = 0.9
resamples = 2000

[worth_a_test]
points = 1.0
cost_pct = 10.0
time_pct = 10.0

[search]
first_look = 10
verdict = 40
time_limits_s = [0.5, 1.0]
answer = { share_using = 0.5, calls = 2.0, cost_usd = 0.10, seconds = 40.0 }
"""
LOW, HIGH = "exa.search@low", "exa.search@high"
BETWEEN = "tavily.search@base"
NO_BACKEND = "brightdata.search@base"
RESEARCH = ("parallel.research@low", "parallel.research@medium")
SERVER_WRITER = WRITER.model_copy(update={"results_as": "server_reply", "server_reply_sha256": "1" * 64})


@pytest.fixture
def rule_path(tmp_path: Path) -> Path:
    path = tmp_path / "rule.toml"
    path.write_text(RULE)
    return path


@pytest.fixture
def rule(rule_path: Path) -> ProviderRule:
    return load_provider_rule(rule_path)


def _wobble(question: int, size: float) -> float:
    return size * (1 if question % 2 else -1)


def _setting(
    name: str, points: float, *, n: int = 60, wobble: float = 3.0, usd: float | None = 0.01, seconds: float = 2.0
) -> Setting:
    """``n`` questions answered twice, at ``points`` give or take ``wobble`` by question."""
    answers = {
        f"question {q}": {
            f"pass {k}": Answer(points=points + _wobble(q, wobble), failed=False, usd=usd, seconds=seconds)
            for k in (1, 2)
        }
        for q in range(n)
    }
    return Setting(name=name, answers=answers, refused=None)


def _changed(setting: Setting, questions: Sequence[int], which: str = "pass 1", **changes: Any) -> Setting:
    answers = {question: dict(passes) for question, passes in setting.answers.items()}
    for q in questions:
        answers[f"question {q}"][which] = answers[f"question {q}"][which].model_copy(update=changes)
    return setting.model_copy(update={"answers": answers})


def _word(rule: ProviderRule, today: Setting, *rivals: Setting) -> list[tuple[str, str]]:
    return [(one.rival, one.word) for one in compare(today, rivals, rule, "search")]


TODAY = _setting("today", 60, wobble=0)


@pytest.mark.parametrize(
    ("rival", "word"),
    [
        (_setting("clear lead", 65), "TEST"),
        (_setting("clear lead that is under a point on a whole answer", 61.5, wobble=1), "SHARED TEST"),
        (_setting("the same small lead at a price", 61.5, wobble=1, usd=0.011), "NO"),
        (_setting("clear lead over the cost limit", 65, usd=0.02), "NO"),
        (_setting("clear lead over the time limit", 65, seconds=5.0), "NO"),
        (_setting("equal and much cheaper", 60, usd=0.004), "TEST"),
        (_setting("equal and much faster", 60, seconds=0.0), "TEST"),
        (_setting("equal and a little cheaper", 60, usd=0.009), "SHARED TEST"),
        (_setting("equal, a little cheaper, slower", 60, usd=0.009, seconds=3.0), "NO"),
        (_setting("equal, a little cheaper, a hair slower", 60, usd=0.009, seconds=2.01), "SHARED TEST"),
        (_setting("worse and much cheaper", 57, usd=0.004), "NO"),
        (_setting("a little worse and much cheaper", 59, wobble=1, usd=0.004), "TEST"),
        (_setting("a little worse and a little cheaper", 59, wobble=1, usd=0.009), "NO"),
        (_setting("equal in everything", 60), "NO"),
    ],
    ids=lambda value: value.name if isinstance(value, Setting) else value,
)
def test_each_way_a_rival_can_end(rule: ProviderRule, rival: Setting, word: str) -> None:
    assert _word(rule, TODAY, rival) == [(rival.name, word)]


def test_a_rival_is_measured_on_a_whole_answer_and_not_on_one_call(rule: ProviderRule) -> None:
    (one,) = compare(TODAY, [_setting("rival", 65, usd=0.012, seconds=3.0)], rule, "search")
    assert one.size is not None
    assert one.size.change.mean_diff == pytest.approx(5)
    assert one.size.answer_points == pytest.approx(2.5)
    assert one.size.answer_cost.mean_diff == pytest.approx(100 * 2 * 0.002 / 0.10)
    assert one.size.answer_time.mean_diff == pytest.approx(100 * 2 * 1.0 / 40)


def _with_one_slow_question(setting: Setting) -> Setting:
    return _changed(_changed(setting, [0], seconds=400.0), [0], "pass 2", seconds=400.0)


def test_one_slow_answer_of_todays_choice_does_not_make_a_rival_faster(rule: ProviderRule) -> None:
    rivals = [_setting("equal", 60), _setting("a hair faster", 60, seconds=1.98)]
    verdicts = compare(_with_one_slow_question(TODAY), rivals, rule, "search")
    assert all(one.size is not None and one.size.answer_time.mean_diff < -10 for one in verdicts)
    assert {one.word for one in verdicts} == {"NO"}


def test_one_dear_answer_of_todays_choice_does_not_make_a_rival_cheaper(rule: ProviderRule) -> None:
    dear = _changed(_changed(TODAY, [0], usd=1.0), [0], "pass 2", usd=1.0)
    (one,) = compare(dear, [_setting("equal", 60)], rule, "search")
    assert one.size is not None and one.size.answer_cost.mean_diff < -10
    assert one.word == "NO"


def test_a_clear_lead_that_one_slow_answer_may_cancel_is_no_verdict_yet(rule: ProviderRule) -> None:
    (one,) = compare(TODAY, [_with_one_slow_question(_setting("ahead", 65))], rule, "search")
    assert one.word == "NO VERDICT" and "more questions" in one.why
    assert not one.settled


@pytest.mark.parametrize(("others", "bar", "word"), [(0, 0.95, "TEST"), (1, 0.975, "TEST"), (4, 0.99, "NO")])
def test_the_bar_for_a_lead_rises_with_every_rival(rule: ProviderRule, others: int, bar: float, word: str) -> None:
    """The chance of a lead by luck is shared out, so that all rivals together have the one a single rival has."""
    close = _setting("close", 60 + 2.1 * 15 / 60**0.5, wobble=15)
    rivals = [close, *(_setting(f"other {k}", 50) for k in range(others))]
    verdict = {one.rival: one for one in compare(TODAY, rivals, rule, "search")}["close"]
    assert verdict.size is not None and 0.975 <= verdict.size.leads < 0.99
    assert rule.lead_needed(len(rivals)) == pytest.approx(bar)
    assert verdict.word == word


def test_more_rivals_than_the_redraws_can_tell_apart_are_refused(rule: ProviderRule) -> None:
    """0.95 shared by 6 leaves 16 of 2000 redraws beyond the bar: another seed would give another word."""
    with pytest.raises(InvalidProviderRule, match="resamples has to be at least 2,400"):
        compare(TODAY, [_setting(f"rival {k}", 65) for k in range(6)], rule, "search")


def test_the_best_rival_worth_a_test_comes_first(rule: ProviderRule) -> None:
    words = _word(
        rule,
        TODAY,
        _setting("no", 60),
        _setting("cheap", 60, usd=0.004),
        _setting("small", 61.5, wobble=1),
        _setting("better", 65),
        _setting("best", 67),
    )
    assert [name for name, _ in words] == ["best", "better", "cheap", "small", "no"]


def test_under_the_planned_questions_a_first_look_only_drops_rivals(rule: ProviderRule) -> None:
    words = _word(rule, TODAY, _setting("ahead", 65, n=20), _setting("behind", 59, n=20))
    assert dict(words) == {"ahead": "STILL IN", "behind": "OUT"}


def test_a_first_look_keeps_a_much_cheaper_rival_that_is_a_little_behind(rule: ProviderRule) -> None:
    """It can still end as cheaper and no worse; one that is further behind than the rule forgives can't."""
    words = _word(rule, TODAY, _setting("little", 59, n=20, usd=0.004), _setting("far", 57, n=20, usd=0.004))
    assert dict(words) == {"little": "STILL IN", "far": "OUT"}


def test_one_missing_score_does_not_turn_the_planned_questions_into_a_first_look(rule: ProviderRule) -> None:
    (one,) = compare(TODAY, [_changed(_setting("rival", 65, n=40), [0], points=None)], rule, "search")
    assert (one.word, one.questions, one.asked) == ("TEST", 39, 40)


def test_too_few_questions_for_a_first_look_is_no_verdict(rule: ProviderRule) -> None:
    assert _word(rule, TODAY, _setting("rival", 65, n=9)) == [("rival", "NO VERDICT")]


def test_a_failed_answer_counts_as_zero_until_too_many_fail(rule: ProviderRule) -> None:
    rival = _setting("rival", 65)
    failed: dict[str, Any] = {"points": 0.0, "failed": True, "usd": None, "seconds": None}
    (few,) = compare(TODAY, [_changed(rival, range(6), **failed)], rule, "search")
    (many,) = compare(TODAY, [_changed(rival, range(13), **failed)], rule, "search")
    (todays,) = compare(_changed(TODAY, range(13), **failed), [rival], rule, "search")
    assert few.size is not None and few.size.change.mean_diff < 2
    assert few.size.answer_cost.mean_diff == few.size.answer_time.mean_diff == 0
    assert todays.word == "NO VERDICT" and "today" in todays.why
    assert many.word == "NO VERDICT" and "failed" in many.why


def test_answers_without_a_score_or_a_price_are_no_verdict(rule: ProviderRule) -> None:
    rival = _setting("rival", 65)
    (unscored,) = compare(TODAY, [_changed(rival, range(7), points=None)], rule, "search")
    (unpriced,) = compare(TODAY, [_changed(rival, [0], usd=None)], rule, "search")
    assert unscored.word == "NO VERDICT" and "53 of 60" in unscored.why
    assert unpriced.word == "NO VERDICT" and "price" in unpriced.why


def test_a_question_answered_once_by_one_side_and_twice_by_the_other_is_incomplete(rule: ProviderRule) -> None:
    rival = _setting("rival", 65)
    once = {question: {"pass 1": passes["pass 1"]} for question, passes in rival.answers.items()}
    assert _word(rule, TODAY, rival.model_copy(update={"answers": once})) == [("rival", "NO VERDICT")]


def test_a_rival_webrouter_cannot_send_as_measured_is_no(rule: ProviderRule) -> None:
    refused = _setting("rival", 90).model_copy(update={"refused": "no mode sends this request"})
    (one,) = compare(TODAY, [refused], rule, "search")
    assert one.word == "NO" and "no mode sends this request" in one.why


def test_a_rival_your_callers_hold_no_key_for_is_no(rule: ProviderRule) -> None:
    rival = _setting("rival", 90).model_copy(update={"tier": Tier(provider="exa", effort=None, mode=None)})
    (one,) = compare(TODAY, [rival], rule.model_copy(update={"without_key": ("exa",)}), "search")
    assert one.word == "NO" and "key" in one.why
    assert not one.settled


def test_two_answers_to_a_question_are_one_draw(rule: ProviderRule) -> None:
    twice, once = _setting("rival", 65), _setting("rival", 65)
    once = once.model_copy(update={"answers": {q: {"pass 1": p["pass 1"]} for q, p in once.answers.items()}})
    today_once = TODAY.model_copy(update={"answers": {q: {"pass 1": p["pass 1"]} for q, p in TODAY.answers.items()}})
    (two,) = compare(TODAY, [twice], rule, "search")
    (one,) = compare(today_once, [once], rule, "search")
    assert two.size is not None and one.size is not None
    assert (
        (two.size.change.n, two.size.change.ci95)
        == (one.size.change.n, one.size.change.ci95)
        == (60, one.size.change.ci95)
    )


# The whole line. Rows are read by the installed router's own code.


def _row(arm: str, quality: float, cost: float, latency: float) -> dict[str, Any]:
    tier = tier_of(load_vendor_configs(ROOT / "vendor_configs.toml").by_name(arm))
    where = {"method": arm.split("@")[0].split(".")[1], "provider": tier.provider, "effort": tier.effort}
    return {"arm": arm, **where, "mode": tier.mode, "quality": quality, "cost": cost, "latency": latency}


def _rows(*rows: Mapping[str, Any]) -> list[MethodRow]:
    return list(checked_rows(rows))


CHEAP_GOOD_ENOUGH = _rows(_row(LOW, 0.60, 0.005, 0.4), _row(HIGH, 0.63, 0.010, 0.9))
HIGH_IS_FAR_AHEAD = _rows(_row(LOW, 0.50, 0.005, 0.4), _row(HIGH, 0.63, 0.010, 0.9))


def test_picks_follow_the_installed_router() -> None:
    def arm(rows: Any, **asked: Any) -> str | None:
        row = pick(rows, "search", **{"prefer": None, "cap": None, "limit_s": None, **asked})
        return None if row is None else row.point.id

    assert arm(CHEAP_GOOD_ENOUGH) == LOW
    assert arm(HIGH_IS_FAR_AHEAD) == HIGH
    assert arm(HIGH_IS_FAR_AHEAD, prefer="cheap") == LOW
    assert arm(HIGH_IS_FAR_AHEAD, cap=0.005) == LOW
    assert arm(HIGH_IS_FAR_AHEAD, limit_s=0.5) == LOW
    assert arm(HIGH_IS_FAR_AHEAD, cap=0.001) is None


def test_a_provider_without_a_backend_or_a_key_is_out_of_reach(rule: ProviderRule) -> None:
    row = _row(LOW, 0.9, 0.001, 0.1)
    rows = _rows(
        {**row, "arm": "made-up.search@base", "provider": "made-up", "mode": None},
        {**row, "arm": "jina.search@base", "provider": "jina", "mode": None},
        {**row, "arm": "exa.extract@base", "method": "extract", "mode": None},
        _row(HIGH, 0.9, 0.001, 0.1),
    )
    keyless = rule.model_copy(update={"without_key": ("jina",)})
    assert [one.point.id for one in within_reach(rows, keyless, "search")] == [HIGH]


def _line(rule: ProviderRule, low: float, high: float, *, old: Any, new: Any, wobble: float = 3, **sizes: Any) -> Any:
    measured = {LOW: _setting(LOW, low, wobble=0, **sizes), HIGH: _setting(HIGH, high, wobble=wobble, **sizes)}
    return whole_line(old, new, measured, rule, "search")


def test_a_table_that_picks_better_answers_passes(rule: ProviderRule) -> None:
    line = _line(rule, 60, 70, old=CHEAP_GOOD_ENOUGH, new=HIGH_IS_FAR_AHEAD)
    assert line.word == "PASSES"
    assert line.change is not None and line.change.mean_diff > 0
    assert {(one.old, one.new) for one in line.changed} == {(LOW, HIGH)}


def test_a_table_that_loses_points_where_it_picks_anew_fails(rule: ProviderRule) -> None:
    line = _line(rule, 70, 60, old=CHEAP_GOOD_ENOUGH, new=HIGH_IS_FAR_AHEAD)
    assert line.word == "FAILS"
    assert any("surely" in why for why in line.why)


@pytest.mark.parametrize("dearer", [{"usd": 0.03}, {"seconds": 9.0}], ids=["cost", "time"])
def test_a_table_that_picks_much_dearer_or_slower_answers_fails(rule: ProviderRule, dearer: dict[str, Any]) -> None:
    measured = {LOW: _setting(LOW, 60), HIGH: _setting(HIGH, 70, **dearer)}
    line = whole_line(CHEAP_GOOD_ENOUGH, HIGH_IS_FAR_AHEAD, measured, rule, "search")
    assert line.word == "FAILS" and "cost or time" in line.why[0]


def test_a_table_whose_pick_has_no_price_is_no_verdict(rule: ProviderRule) -> None:
    line = _line(rule, 60, 70, old=CHEAP_GOOD_ENOUGH, new=HIGH_IS_FAR_AHEAD, usd=None)
    assert line.word == "NO VERDICT" and "price" in line.why[0]


def test_a_table_that_may_lose_points_for_the_plain_call_fails(rule: ProviderRule) -> None:
    """Few limits change with it, so the average over all of them hides the loss."""
    line = _line(rule, 60, 60, old=CHEAP_GOOD_ENOUGH, new=HIGH_IS_FAR_AHEAD, wobble=15)
    assert line.change is not None and line.change.ci95[0] > -2
    assert (line.word, len(line.why)) == ("FAILS", 1) and "no preference or limit" in line.why[0]


def test_a_table_that_may_lose_points_over_all_limits_fails(rule: ProviderRule) -> None:
    only_low, only_high = _rows(_row(LOW, 0.6, 0.005, 0.4)), _rows(_row(HIGH, 0.6, 0.005, 0.4))
    line = _line(rule, 60, 60, old=only_low, new=only_high, wobble=15)
    assert line.word == "FAILS" and any("over every" in why for why in line.why)


def test_a_table_read_on_too_few_questions_is_no_verdict(rule: ProviderRule) -> None:
    line = _line(rule, 60, 70, old=CHEAP_GOOD_ENOUGH, new=HIGH_IS_FAR_AHEAD, n=20)
    assert line.word == "NO VERDICT" and "20 questions" in line.why[0]


def test_a_table_whose_new_pick_was_not_measured_is_no_verdict(rule: ProviderRule) -> None:
    line = whole_line(CHEAP_GOOD_ENOUGH, HIGH_IS_FAR_AHEAD, {LOW: _setting(LOW, 60)}, rule, "search")
    assert line.word == "NO VERDICT" and HIGH in line.why[0]


def test_a_table_that_changes_no_pick_says_so(rule: ProviderRule) -> None:
    line = _line(rule, 60, 70, old=CHEAP_GOOD_ENOUGH, new=CHEAP_GOOD_ENOUGH)
    assert (line.word, line.changed) == ("NOTHING CHANGES", [])


def test_a_limit_that_leads_to_a_dearer_pick_than_none_fails(rule: ProviderRule) -> None:
    """The released rule takes the best that fits under a money limit, and the cheapest good one without any."""
    low_is_best = _rows(_row(LOW, 0.65, 0.005, 0.4), _row(HIGH, 0.60, 0.010, 0.9))
    line = _line(rule, 60, 60, old=low_is_best, new=CHEAP_GOOD_ENOUGH)
    assert line.word == "FAILS"
    assert any("dearer" in why for why in line.why)


def test_a_limit_that_keeps_a_pick_the_plain_call_no_longer_makes_fails(rule: ProviderRule) -> None:
    """Asking for a limit would then cost more than asking for none, though that pick itself didn't change."""
    line = _line(rule, 60, 60, old=HIGH_IS_FAR_AHEAD, new=CHEAP_GOOD_ENOUGH)
    assert line.word == "FAILS" and any("dearer" in why for why in line.why)


def test_a_limit_that_adds_less_than_it_does_today_passes(rule: ProviderRule) -> None:
    """In both tables a limit leads to a dearer pick than none, in the new one by fewer dollars."""
    old = _rows(_row(LOW, 0.60, 0.005, 0.4), _row(HIGH, 0.63, 0.020, 0.9))
    new = _rows(_row(LOW, 0.60, 0.005, 0.4), _row(BETWEEN, 0.63, 0.010, 0.9))
    measured = {name: _setting(name, points) for name, points in ((LOW, 60), (HIGH, 60), (BETWEEN, 65))}
    line = whole_line(old, new, measured, rule, "search")
    assert (line.word, {one.new for one in line.changed}) == ("PASSES", {BETWEEN})
    dearer = whole_line(new, old, measured, rule, "search")
    assert any("dearer" in why for why in dearer.why)


def test_a_dearer_pick_under_a_limit_is_not_excused_by_another_preference(rule: ProviderRule) -> None:
    """A time limit makes `cheap` dearer in both tables; a limit makes the plain call dearer only in the new one."""
    old = _rows(_row(LOW, 0.50, 0.005, 2.0), _row(HIGH, 0.63, 0.020, 0.4))
    new = _rows(_row(LOW, 0.60, 0.005, 2.0), _row(HIGH, 0.63, 0.020, 0.4))
    line = _line(rule, 60, 60, old=old, new=new)
    assert line.word == "FAILS" and [why for why in line.why if "with no preference" in why]
    assert not [why for why in line.why if "with cheap" in why]


def test_a_table_whose_pick_may_be_much_slower_for_the_plain_call_fails(rule: ProviderRule) -> None:
    measured = {LOW: _setting(LOW, 60), HIGH: _with_one_slow_question(_setting(HIGH, 70))}
    line = whole_line(CHEAP_GOOD_ENOUGH, HIGH_IS_FAR_AHEAD, measured, rule, "search")
    assert line.word == "FAILS" and "could add" in line.why[0]


def test_a_table_with_no_pick_where_the_old_one_had_one_fails(rule: ProviderRule) -> None:
    only_high = _rows(_row(HIGH, 0.63, 0.010, 0.9))
    line = _line(rule, 60, 70, old=HIGH_IS_FAR_AHEAD, new=only_high)
    assert line.word == "FAILS" and any("no pick" in why for why in line.why)


# Whole run folders, through the command.


def _config(name: str) -> VendorConfig:
    return load_vendor_configs(ROOT / "vendor_configs.toml").by_name(name)


def _run(
    folder: Path,
    points: Mapping[str, float],
    *,
    n: int = 60,
    writer: AnswerWriterConfig = SERVER_WRITER,
    scorer: str | None = SCORER,
    texts: Sequence[str] | None = None,
    cost: float | None = 0.01,
    also: Sequence[VendorConfig] = (),
    tool: Vertical = "search",
    job: Mapping[str, Any] | None = None,
    wobble: float = 3,
) -> Path:
    """A judged run: every question asked of each config, scored at its ``points``, HIGH's give or take ``wobble``."""
    configs = [_config(name) for name in points]
    run = RunFolder(folder)
    folder.mkdir(parents=True)
    manifest = RunManifest(
        run_hash="0123456789abcdef",
        suite="s",
        files=[],
        answer_writer=writer,
        vendor_configs=manifest_entries([*configs, *also], writer),
        versions={},
        created_at=T0,
    )
    run.manifest.write_text(manifest.model_dump_json())
    asked = [prompt(f"q{k}", tool, text=texts[k] if texts else "", **(job or {})) for k in range(n)]
    write_prompts(run, asked, FakeClock())
    for config in configs:
        for k, one in enumerate(asked):
            made = response(one.id, config.name, cost=cost, vendor_s=2.0, writer_s=5.0)
            made = made.model_copy(update={"vendor_config_hash": vendor_config_hash(config, writer)})
            append_jsonl(run.responses, made)
            if scorer:
                scored = verdict(
                    made,
                    version=scorer,
                    coverage=(points[config.name] + _wobble(k, wobble if config.name == HIGH else 3)) / 10,
                )
                run.verdicts(scorer).parent.mkdir(exist_ok=True)
                append_jsonl(run.verdicts(scorer), scored)
    return folder


def _table(path: Path, *rows: Mapping[str, Any]) -> Path:
    path.write_text(json.dumps({"measured": "made up", "rows": list(rows)}))
    return path


@pytest.fixture
def previous(tmp_path: Path) -> Path:
    return _table(tmp_path / "previous.json", _row(LOW, 0.60, 0.005, 0.4), _row(HIGH, 0.63, 0.010, 0.9))


def _candidate(folder: Path, *rows: Mapping[str, Any]) -> Path:
    """A candidate folder, as `webench router build plan-providers` leaves it."""
    folder.mkdir(exist_ok=True)
    table = _table(folder / METHOD_TABLE_FILE, *rows)
    built = Artifact(
        file=METHOD_TABLE_FILE,
        version="0.0.1",
        trained_at=date(2026, 11, 24),
        inputs={},
        release_sha256="ef" * 32,
        web_router_version="0.19.0",
        webench_commit=None,
        webench_dirty=None,
    )
    digest = sha256_hex(table.read_bytes())
    write_candidate(folder=folder, previous=None, name="method_table", artifact=built, sha256=digest)
    return folder


@pytest.fixture
def candidate(tmp_path: Path) -> Path:
    return _candidate(tmp_path / "candidate", _row(LOW, 0.50, 0.005, 0.4), _row(HIGH, 0.63, 0.010, 0.9))


def _as_read(before: Path, after: Path) -> None:
    """Gives ``after`` the verdict ``before`` holds, as when one folder's answers change between two readings."""
    name = f"provider_choice-{LOW}.json"
    (after / name).write_bytes((before / name).read_bytes())


def _request(rule: Path, previous: Path, run: Path, **more: Any) -> api.CompareProvidersRequest:
    return api.CompareProvidersRequest(tool="search", run=run, rule=rule, previous=previous, **more)


def test_the_command_reads_today_from_the_table_and_writes_its_verdict(
    tmp_path: Path, rule_path: Path, previous: Path, candidate: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = _run(tmp_path / "run", {LOW: 60, HIGH: 66})
    flags = ["--run", str(run), "--rule", str(rule_path), "--previous", str(previous), "--candidate", str(candidate)]
    code = cli.run(["router", "compare-providers", "search", *flags])
    said = capsys.readouterr().out
    assert code == 0
    assert said.splitlines()[0].startswith(f"TEST: {HIGH}")
    assert f"against today's choice, {LOW}" in said and "PASSES" in said
    saved = json.loads((run / f"provider_choice-{LOW}.json").read_text())
    assert (saved["today"], saved["rivals"][0]["rival"], saved["rivals"][0]["word"]) == (LOW, HIGH, "TEST")


@pytest.fixture
def research(tmp_path: Path, rule_path: Path) -> api.CompareProvidersRequest:
    """Research providers write their own answers, so nothing depends on the text a writer read."""
    rule_path.write_text(RULE.replace("[search]", "[research]"))
    table = _table(tmp_path / "research.json", *(_row(name, 0.6, 0.01, 30.0 + k) for k, name in enumerate(RESEARCH)))
    return _request(rule_path, table, tmp_path / "run").model_copy(update={"tool": "research"})


def test_research_is_compared_without_an_answer_writer(research: api.CompareProvidersRequest) -> None:
    _run(research.run, dict(zip(RESEARCH, (60, 66), strict=True)), tool="research", writer=WRITER)
    report = api.compare_providers(research)
    assert (report.today, [(one.rival, one.word) for one in report.rivals]) == (RESEARCH[0], [(RESEARCH[1], "TEST")])


def test_a_question_sent_as_a_job_is_refused(research: api.CompareProvidersRequest) -> None:
    job = {"instructions": "made up", "task": "made up", "output_schema": {"type": "object", "properties": {}}}
    _run(research.run, dict(zip(RESEARCH, (60, 66), strict=True)), tool="research", job=job)
    with pytest.raises(NoProviderVerdict, match="job"):
        api.compare_providers(research)


def test_a_rival_webrouter_has_no_backend_for_is_no_and_holds_nobody_else_up(
    tmp_path: Path, rule_path: Path, previous: Path
) -> None:
    look = _run(tmp_path / "look", {LOW: 60, HIGH: 66, NO_BACKEND: 90}, n=20)
    words = {one.rival: one.word for one in api.compare_providers(_request(rule_path, previous, look)).rivals}
    assert words == {HIGH: "STILL IN", NO_BACKEND: "NO"}
    rest = _run(tmp_path / "rest", {LOW: 60, HIGH: 66}, n=60)
    _as_read(look, rest)
    assert api.compare_providers(_request(rule_path, previous, rest)).rivals[0].word == "TEST"


def test_a_question_listed_twice_under_two_ids_is_one_question(tmp_path: Path, rule_path: Path, previous: Path) -> None:
    run = _run(tmp_path / "run", {LOW: 60, HIGH: 66}, n=80, texts=[f"question {k // 2}" for k in range(80)])
    assert api.compare_providers(_request(rule_path, previous, run)).rivals[0].questions == 40


@pytest.mark.parametrize(
    ("over", "said"),
    [
        ({"writer": WRITER}, "server_reply"),
        ({"scorer": None}, "webench judge"),
        ({"points": {HIGH: 66}}, LOW),
        ({"points": {LOW: 60}}, "no other"),
    ],
    ids=["another text than assistants read", "unjudged", "today's choice not asked", "no rival"],
)
def test_a_run_that_cannot_answer_the_question_is_refused(
    tmp_path: Path, rule_path: Path, previous: Path, over: dict[str, Any], said: str
) -> None:
    run = _run(tmp_path / "run", **{"points": {LOW: 60, HIGH: 66}, **over})
    with pytest.raises(NoProviderVerdict, match=said):
        api.compare_providers(_request(rule_path, previous, run))


def test_a_provider_without_a_key_is_never_todays_choice(tmp_path: Path, rule_path: Path) -> None:
    cheaper = {**_row(LOW, 0.60, 0.001, 0.4), "arm": "jina.search@base", "provider": "jina", "mode": None}
    table = _table(tmp_path / "cheaper.json", _row(LOW, 0.60, 0.005, 0.4), cheaper)
    run = _run(tmp_path / "run", {LOW: 60, HIGH: 66})
    with pytest.raises(NoProviderVerdict, match="jina"):
        api.compare_providers(_request(rule_path, table, run))
    rule_path.write_text('without_key = ["jina"]\n' + RULE)
    assert api.compare_providers(_request(rule_path, table, run)).today == LOW


def test_another_baseline_can_be_named_and_is_a_reading_of_its_own(
    tmp_path: Path, rule_path: Path, previous: Path
) -> None:
    run = _run(tmp_path / "run", {LOW: 60, HIGH: 66})
    api.compare_providers(_request(rule_path, previous, run))
    report = api.compare_providers(_request(rule_path, previous, run, today=HIGH))
    assert (report.today, [one.rival for one in report.rivals]) == (HIGH, [LOW])
    assert {path.name for path in run.glob("provider_choice-*")} == {f"provider_choice-{n}.json" for n in (LOW, HIGH)}


def test_one_name_for_two_requests_is_refused(tmp_path: Path, rule_path: Path, previous: Path) -> None:
    other = _config(LOW).model_copy(update={"params": {"max_results": 5}})
    run = _run(tmp_path / "run", {LOW: 60, HIGH: 66}, also=[other])
    with pytest.raises(NoProviderVerdict, match="two sets of params"):
        api.compare_providers(_request(rule_path, previous, run))


def test_an_unknown_price_is_not_a_free_answer(tmp_path: Path, rule_path: Path, previous: Path) -> None:
    run = _run(tmp_path / "run", {LOW: 60, HIGH: 66}, cost=None)
    (one,) = api.compare_providers(_request(rule_path, previous, run)).rivals
    assert one.word == "NO VERDICT" and "price" in one.why


def test_a_new_row_that_runs_another_request_than_the_run_measured_is_not_measured(
    tmp_path: Path, rule_path: Path, previous: Path, candidate: Path
) -> None:
    run = _run(tmp_path / "run", {LOW: 60, HIGH: 66})
    _candidate(candidate, _row(LOW, 0.50, 0.005, 0.4), {**_row(HIGH, 0.63, 0.010, 0.9), "mode": None})
    table = api.compare_providers(_request(rule_path, previous, run, candidate=candidate)).table
    assert table is not None and table.line.word == "NO VERDICT" and HIGH in table.line.why[0]


def test_a_table_row_that_runs_another_request_than_the_run_measured_is_refused(
    tmp_path: Path, rule_path: Path
) -> None:
    other = {**_row(LOW, 0.6, 0.005, 0.4), "mode": None}
    table = _table(tmp_path / "other.json", other, _row(HIGH, 0.61, 0.010, 0.9))
    run = _run(tmp_path / "run", {LOW: 60, HIGH: 66})
    with pytest.raises(NoProviderVerdict, match="another request"):
        api.compare_providers(_request(rule_path, table, run))


def test_reading_the_same_answers_again_gives_the_same_words(tmp_path: Path, rule_path: Path, previous: Path) -> None:
    run = _run(tmp_path / "run", {LOW: 60, HIGH: 66})
    first = api.compare_providers(_request(rule_path, previous, run))
    assert api.compare_providers(_request(rule_path, previous, run)) == first


def test_what_no_word_depends_on_may_change_after_a_verdict(tmp_path: Path, rule_path: Path, previous: Path) -> None:
    run = _run(tmp_path / "run", {LOW: 60, HIGH: 66})
    first = api.compare_providers(_request(rule_path, previous, run))
    other_words = RULE.replace("made-up bars", "the same bars").replace("[0.5, 1.0]", "[0.5]")
    more = 'without_key = ["jina"]\n' + other_words + RULE[RULE.index("[search]") :].replace("[search]", "[research]")
    rule_path.write_text(more)
    assert api.compare_providers(_request(rule_path, previous, run)).rivals == first.rivals


@pytest.mark.parametrize("n", [20, 60], ids=["first look", "verdict"])
def test_the_bars_are_fixed_once_answers_were_compared(tmp_path: Path, rule_path: Path, previous: Path, n: int) -> None:
    run = _run(tmp_path / "run", {LOW: 60, HIGH: 66}, n=n)
    api.compare_providers(_request(rule_path, previous, run))
    rule_path.write_text(RULE.replace("verdict = 40", "verdict = 20"))
    with pytest.raises(ProvidersAlreadyRead, match="other bars"):
        api.compare_providers(_request(rule_path, previous, run))


def test_the_bars_can_change_while_nothing_was_compared(tmp_path: Path, rule_path: Path, previous: Path) -> None:
    run = _run(tmp_path / "run", {LOW: 60, HIGH: 66}, n=9)
    assert api.compare_providers(_request(rule_path, previous, run)).rivals[0].word == "NO VERDICT"
    rule_path.write_text(RULE.replace("first_look = 10", "first_look = 5"))
    assert api.compare_providers(_request(rule_path, previous, run)).rivals[0].word == "STILL IN"


def test_a_verdict_stands_whoever_joins_later(tmp_path: Path, rule_path: Path, previous: Path) -> None:
    """More rivals raise the bar for a lead, which would turn a TEST that was read into a NO."""
    points = {LOW: 60, HIGH: 60 + 1.75 * 15 / 60**0.5}
    alone = _run(tmp_path / "alone", points, wobble=18)
    assert api.compare_providers(_request(rule_path, previous, alone)).rivals[0].word == "TEST"
    joined = _run(tmp_path / "joined", {**points, BETWEEN: 50}, wobble=18)
    _as_read(alone, joined)
    with pytest.raises(ProvidersAlreadyRead, match="and it stands"):
        api.compare_providers(_request(rule_path, previous, joined))


def test_every_table_read_on_these_answers_stays_on_record(
    tmp_path: Path, rule_path: Path, previous: Path, candidate: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = _run(tmp_path / "run", {LOW: 70, HIGH: 60})
    same = _candidate(tmp_path / "same", _row(LOW, 0.60, 0.005, 0.4), _row(HIGH, 0.63, 0.010, 0.9))
    failed = api.compare_providers(_request(rule_path, previous, run, candidate=candidate))
    assert failed.table is not None and failed.table.line.word == "FAILS"
    assert api.compare_providers(_request(rule_path, previous, run)).tables_before == [failed.table]
    flags = ["--run", str(run), "--rule", str(rule_path), "--previous", str(previous), "--candidate", str(same)]
    assert cli.run(["router", "compare-providers", "search", *flags]) == 0
    assert "came before this one: FAILS" in capsys.readouterr().out
    again = api.compare_providers(_request(rule_path, previous, run, candidate=same))
    assert again.tables_before == [failed.table]


def test_more_answers_may_follow_a_first_look_but_not_a_verdict(
    tmp_path: Path, rule_path: Path, previous: Path
) -> None:
    look = _run(tmp_path / "look", {LOW: 60, HIGH: 66}, n=20)
    assert api.compare_providers(_request(rule_path, previous, look)).rivals[0].word == "STILL IN"
    grown = _run(tmp_path / "grown", {LOW: 60, HIGH: 66}, n=60)
    _as_read(look, grown)
    assert api.compare_providers(_request(rule_path, previous, grown)).rivals[0].word == "TEST"
    longer = _run(tmp_path / "longer", {LOW: 60, HIGH: 66}, n=80)
    _as_read(grown, longer)
    with pytest.raises(ProvidersAlreadyRead, match="and it stands"):
        api.compare_providers(_request(rule_path, previous, longer))


def test_a_candidate_table_changed_since_it_was_built_is_refused(
    tmp_path: Path, rule_path: Path, previous: Path, candidate: Path
) -> None:
    run = _run(tmp_path / "run", {LOW: 60, HIGH: 66})
    _table(candidate / METHOD_TABLE_FILE, _row(LOW, 0.10, 0.005, 0.4), _row(HIGH, 0.63, 0.010, 0.9))
    with pytest.raises(CandidateFolderUnusable, match="changed"):
        api.compare_providers(_request(rule_path, previous, run, candidate=candidate))


def test_a_failing_table_or_a_missing_verdict_is_exit_1(
    tmp_path: Path, rule_path: Path, previous: Path, candidate: Path
) -> None:
    worse = _run(tmp_path / "worse", {LOW: 70, HIGH: 60})
    few = _run(tmp_path / "few", {LOW: 60, HIGH: 66}, n=5)
    flags = ["--rule", str(rule_path), "--previous", str(previous)]
    assert cli.run(["router", "compare-providers", "search", "--run", str(worse), *flags]) == 0
    assert (
        cli.run(["router", "compare-providers", "search", "--run", str(worse), *flags, "--candidate", str(candidate)])
        == 1
    )
    assert cli.run(["router", "compare-providers", "search", "--run", str(few), *flags]) == 1


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("lead = 0.95", "lead = 0.4"),
        ("first_look = 10", "first_look = 50"),
        ("resamples = 2000", "resamples = 100"),
        ("calls = 2.0", "calls = 0"),
        ('description = "made-up bars"', ""),
        ("time_limits_s = [0.5, 1.0]", "time_limits_s = [0.5]\nunknown = 1"),
        ("lead = 0.95", 'lead = 0.95\nwithout_key = ["nobody"]'),
    ],
)
def test_a_rule_that_cannot_be_followed_is_refused(rule_path: Path, old: str, new: str) -> None:
    rule_path.write_text(RULE.replace(old, new))
    with pytest.raises(InvalidProviderRule):
        load_provider_rule(rule_path)


def test_a_rule_without_the_tool_is_refused(tmp_path: Path, rule_path: Path, previous: Path) -> None:
    rule_path.write_text(RULE.replace("[search]", "[research]"))
    with pytest.raises(InvalidProviderRule, match="search"):
        api.compare_providers(_request(rule_path, previous, _run(tmp_path / "run", {LOW: 60, HIGH: 66})))


def test_the_documented_rule_can_be_followed(tmp_path: Path) -> None:
    section = (ROOT / "AGENTS.md").read_text().split("### Comparing providers", 1)[1]
    path = tmp_path / "documented.toml"
    path.write_text(section.split("```toml\n", 1)[1].split("```", 1)[0])
    assert load_provider_rule(path).search is not None
