"""`webench router compare-providers` read more than once on made-up answers: nothing done between two readings may give
a rival a second chance at luck."""

from collections.abc import Sequence
from pathlib import Path

import pytest

from tests.fixtures import response
from tests.test_compare_providers import (
    BETWEEN,
    HIGH,
    LOW,
    NO_BACKEND,
    RULE,
    SERVER_WRITER,
    TODAY,
    _as_read,
    _config,
    _request,
    _row,
    _run,
    _setting,
    _table,
)
from webench import api
from webench.errors import ProvidersAlreadyRead
from webench.hashing import vendor_config_hash
from webench.models import ResponseStatus
from webench.router.modes import Tier
from webench.router.provider_compare import compare
from webench.router.provider_rule import load_provider_rule
from webench.store import RunFolder

NEAR = 60 + 1.75 * 15 / 60**0.5  # enough of a lead for one rival at a wobble of 18, too little for one of two


@pytest.fixture
def rule_path(tmp_path: Path) -> Path:
    path = tmp_path / "rule.toml"
    path.write_text(RULE)
    return path


@pytest.fixture
def previous(tmp_path: Path) -> Path:
    return _table(tmp_path / "previous.json", _row(LOW, 0.60, 0.005, 0.4), _row(HIGH, 0.63, 0.010, 0.9))


def _first_ended(run: Path, name: str, status: ResponseStatus, questions: Sequence[int]) -> Path:
    """``run`` as if ``name``'s calls for ``questions`` had ended in ``status`` before the answers it holds."""
    config_hash = vendor_config_hash(_config(name), SERVER_WRITER)
    before = [
        response(f"q{k}", name, status=status, error="made up").model_copy(update={"vendor_config_hash": config_hash})
        for k in questions
    ]
    saved = RunFolder(run).responses
    saved.write_text("".join(one.model_dump_json() + "\n" for one in before) + saved.read_text())
    return run


@pytest.mark.parametrize("name", [HIGH, LOW], ids=["the rival", "today's choice"])
def test_a_provider_that_failed_too_often_has_no_verdict_after_its_calls_are_asked_again(
    tmp_path: Path, rule_path: Path, previous: Path, name: str
) -> None:
    run = _first_ended(_run(tmp_path / "run", {LOW: 60, HIGH: 66}), name, "vendor_error", range(9))
    (one,) = api.compare_providers(_request(rule_path, previous, run)).rivals
    assert one.word == "NO VERDICT" and f"9 of 60 answers of {name} failed" in one.why


def test_a_failed_call_that_was_asked_again_still_counts_as_zero(
    tmp_path: Path, rule_path: Path, previous: Path
) -> None:
    run = _first_ended(_run(tmp_path / "run", {LOW: 60, HIGH: 66}, wobble=0), HIGH, "vendor_error", range(6))
    (one,) = api.compare_providers(_request(rule_path, previous, run)).rivals
    assert one.size is not None and one.questions == 60
    assert one.size.change.mean_diff == pytest.approx((54 * 6 - 6 * 60) / 60, abs=0.2)


def test_our_own_error_does_not_count_against_the_provider(tmp_path: Path, rule_path: Path, previous: Path) -> None:
    run = _first_ended(_run(tmp_path / "run", {LOW: 60, HIGH: 66}), HIGH, "our_error", range(9))
    assert api.compare_providers(_request(rule_path, previous, run)).rivals[0].word == "TEST"


def test_a_rival_that_cannot_win_does_not_raise_the_bar(rule_path: Path) -> None:
    rule = load_provider_rule(rule_path).model_copy(update={"without_key": ("exa",)})
    near = _setting("near", NEAR, wobble=15)
    refused = _setting("refused", 90).model_copy(update={"refused": "no mode sends this request"})
    keyless = _setting("no key", 90).model_copy(update={"tier": Tier(provider="exa", effort=None, mode=None)})
    alone, beside_two = (compare(TODAY, rivals, rule, "search") for rivals in ([near], [near, refused, keyless]))
    beside_one_that_can = compare(TODAY, [near, _setting("behind", 50)], rule, "search")
    assert [next(one.word for one in read if one.rival == "near") for read in (alone, beside_two)] == ["TEST", "TEST"]
    assert next(one.word for one in beside_one_that_can if one.rival == "near") == "NO"


@pytest.mark.parametrize("n", [20, 60], ids=["first look", "verdict"])
def test_no_rival_joins_once_answers_were_compared(tmp_path: Path, rule_path: Path, previous: Path, n: int) -> None:
    """Each newcomer would be one more chance for a lead by luck, on top of those already read."""
    alone = _run(tmp_path / "alone", {LOW: 60, HIGH: 50}, n=n)
    assert api.compare_providers(_request(rule_path, previous, alone)).rivals[0].word in {"OUT", "NO"}
    joined = _run(tmp_path / "joined", {LOW: 60, HIGH: 50, BETWEEN: 66})
    _as_read(alone, joined)
    with pytest.raises(ProvidersAlreadyRead, match=BETWEEN):
        api.compare_providers(_request(rule_path, previous, joined))


def test_a_rival_that_loses_its_key_does_not_lower_the_bar_for_the_others(
    tmp_path: Path, rule_path: Path, previous: Path
) -> None:
    run = _run(tmp_path / "run", {LOW: 60, HIGH: NEAR, BETWEEN: 50}, n=20, wobble=18)
    api.compare_providers(_request(rule_path, previous, run))
    rule_path.write_text('without_key = ["tavily"]\n' + RULE)
    with pytest.raises(ProvidersAlreadyRead, match=BETWEEN):
        api.compare_providers(_request(rule_path, previous, run))


def test_rivals_may_join_and_leave_while_nothing_was_compared(tmp_path: Path, rule_path: Path, previous: Path) -> None:
    few = _run(tmp_path / "few", {LOW: 60, HIGH: 66}, n=9)
    assert api.compare_providers(_request(rule_path, previous, few)).rivals[0].word == "NO VERDICT"
    joined = _run(tmp_path / "joined", {LOW: 60, HIGH: 66, BETWEEN: 50}, n=20)
    _as_read(few, joined)
    words = {one.rival: one.word for one in api.compare_providers(_request(rule_path, previous, joined)).rivals}
    assert words == {HIGH: "STILL IN", BETWEEN: "OUT"}


def test_a_rival_webrouter_cannot_run_may_join_at_any_time(tmp_path: Path, rule_path: Path, previous: Path) -> None:
    look = _run(tmp_path / "look", {LOW: 60, HIGH: 66}, n=20)
    api.compare_providers(_request(rule_path, previous, look))
    joined = _run(tmp_path / "joined", {LOW: 60, HIGH: 66, NO_BACKEND: 90})
    _as_read(look, joined)
    words = {one.rival: one.word for one in api.compare_providers(_request(rule_path, previous, joined)).rivals}
    assert words == {HIGH: "TEST", NO_BACKEND: "NO"}


@pytest.fixture
def lost(tmp_path: Path, rule_path: Path, previous: Path) -> Path:
    """A folder whose first look was read, and whose last reading was NO VERDICT, for answers without a price."""
    look = _run(tmp_path / "look", {LOW: 60, HIGH: 66}, n=20)
    assert api.compare_providers(_request(rule_path, previous, look)).rivals[0].word == "STILL IN"
    unpriced = _run(tmp_path / "unpriced", {LOW: 60, HIGH: 66}, cost=None)
    _as_read(look, unpriced)
    assert api.compare_providers(_request(rule_path, previous, unpriced)).rivals[0].word == "NO VERDICT"
    return unpriced


def test_the_bars_stay_fixed_when_a_no_verdict_follows_a_first_look(
    tmp_path: Path, rule_path: Path, previous: Path, lost: Path
) -> None:
    rule_path.write_text(RULE.replace("lead = 0.95", "lead = 0.6"))
    priced = _run(tmp_path / "priced", {LOW: 60, HIGH: 66})
    _as_read(lost, priced)
    with pytest.raises(ProvidersAlreadyRead, match="other bars"):
        api.compare_providers(_request(rule_path, previous, priced))


def test_the_rivals_stay_fixed_when_a_no_verdict_follows_a_first_look(
    tmp_path: Path, rule_path: Path, previous: Path, lost: Path
) -> None:
    joined = _run(tmp_path / "joined", {LOW: 60, HIGH: 66, BETWEEN: 66})
    _as_read(lost, joined)
    with pytest.raises(ProvidersAlreadyRead, match=BETWEEN):
        api.compare_providers(_request(rule_path, previous, joined))
