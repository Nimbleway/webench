"""A provider rule that names its number of rivals before the run: the bar is that number's, whatever the run holds."""

from pathlib import Path

import pytest

from tests.test_compare_again import NEAR
from tests.test_compare_providers import (
    BETWEEN,
    HIGH,
    LOW,
    RULE,
    TODAY,
    _as_read,
    _request,
    _row,
    _run,
    _setting,
    _table,
)
from webench import api
from webench.errors import InvalidProviderRule, ProvidersAlreadyRead
from webench.router.provider_compare import compare
from webench.router.provider_rule import ProviderRule, load_provider_rule


def _rule(folder: Path, named: int | None, **changed: str) -> Path:
    text = RULE if named is None else f"rivals = {named}\n{RULE}"
    for old, new in changed.items():
        text = text.replace(f"{old} = ", f"{old} = {new} # ")
    path = folder / f"rule-{named}.toml"
    path.write_text(text)
    return path


@pytest.fixture
def two(tmp_path: Path) -> ProviderRule:
    return load_provider_rule(_rule(tmp_path, 2))


@pytest.fixture
def previous(tmp_path: Path) -> Path:
    return _table(tmp_path / "previous.json", _row(LOW, 0.60, 0.005, 0.4), _row(HIGH, 0.63, 0.010, 0.9))


def test_one_rival_meets_the_bar_of_the_two_the_rule_names(two: ProviderRule) -> None:
    near = _setting("near", NEAR, wobble=15)
    unnamed = two.model_copy(update={"rivals": None})
    assert [compare(TODAY, [near], rule, "search")[0].word for rule in (unnamed, two)] == ["TEST", "NO"]


def test_the_named_number_shares_out_what_the_lead_leaves_to_luck(tmp_path: Path) -> None:
    rule = load_provider_rule(_rule(tmp_path, 2, lead="0.90"))
    assert [rule.lead_needed(rivals) for rivals in (1, 2)] == pytest.approx([0.95, 0.95])


def test_more_rivals_than_the_rule_names_are_refused(two: ProviderRule) -> None:
    rivals = [_setting(name, 50) for name in ("first", "second", "third")]
    assert len(compare(TODAY, rivals[:2], two, "search")) == 2
    with pytest.raises(InvalidProviderRule, match="names 2 rivals, not 3"):
        compare(TODAY, rivals, two, "search")


def test_a_rival_users_cannot_get_is_none_of_the_named(two: ProviderRule) -> None:
    refused = _setting("refused", 90).model_copy(update={"refused": "no mode sends this request"})
    assert len(compare(TODAY, [_setting("first", 50), _setting("second", 50), refused], two, "search")) == 3


def test_too_few_redraws_for_the_named_rivals_are_refused_when_the_rule_is_read(tmp_path: Path) -> None:
    assert load_provider_rule(_rule(tmp_path, 5)).rivals == 5
    with pytest.raises(InvalidProviderRule, match="resamples has to be at least 2,400"):
        load_provider_rule(_rule(tmp_path, 6))


@pytest.mark.parametrize("named", [0, -1])
def test_a_rule_names_at_least_one_rival(tmp_path: Path, named: int) -> None:
    with pytest.raises(InvalidProviderRule, match="rivals: Input should be greater than 0"):
        load_provider_rule(_rule(tmp_path, named))


@pytest.mark.parametrize(("before", "after"), [(2, 1), (2, None), (None, 1)])
def test_the_number_stands_once_answers_were_compared(
    tmp_path: Path, previous: Path, before: int | None, after: int | None
) -> None:
    run = _run(tmp_path / "run", {LOW: 60, HIGH: 66}, n=20)
    api.compare_providers(_request(_rule(tmp_path, before), previous, run))
    with pytest.raises(ProvidersAlreadyRead, match="other bars"):
        api.compare_providers(_request(_rule(tmp_path, after), previous, run))


def test_a_named_place_left_free_is_not_filled_after_a_first_look(tmp_path: Path, previous: Path) -> None:
    path = _rule(tmp_path, 2)
    look = _run(tmp_path / "look", {LOW: 60, HIGH: 66}, n=20)
    api.compare_providers(_request(path, previous, look))
    joined = _run(tmp_path / "joined", {LOW: 60, HIGH: 66, BETWEEN: 66})
    _as_read(look, joined)
    with pytest.raises(ProvidersAlreadyRead, match=BETWEEN):
        api.compare_providers(_request(path, previous, joined))
