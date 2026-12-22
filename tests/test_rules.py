"""The rule set."""

import pytest

from tests.fixtures import SCORER, config_hash, prompt, response, verdict
from webench.errors import MixedScorerVersions
from webench.rules import counted_verdicts, final_responses, response_quality, select_prompts, unanswered

KEY = ("q1", config_hash("exa.research@high"))


def test_final_answer_is_last_non_pending() -> None:
    pending, ok = response("q1", status="pending"), response("q1")
    assert final_responses([pending, ok])[KEY] == ok
    retried = response("q1", status="vendor_error")  # after --retry-failed
    assert final_responses([pending, ok, retried])[KEY] == retried
    assert final_responses([ok, response("q1", status="pending")])[KEY] == ok


def test_only_pending_maps_to_the_last_pending() -> None:
    first, last = response("q1", status="pending"), response("q1", status="pending")
    assert final_responses([first, last])[KEY] == last


def test_verdict_on_superseded_answer_is_ignored() -> None:
    old = response("q1", status="our_error")
    new = response("q1")
    finals = final_responses([old, new])
    stale = verdict(old)
    kept = verdict(new, coverage=6.0)
    assert counted_verdicts([stale, kept], finals, SCORER) == {new.response_id: kept}


def test_mixed_scorer_versions_raise() -> None:
    r = response("q1")
    with pytest.raises(MixedScorerVersions):
        counted_verdicts([verdict(r), verdict(r, version="other@2")], final_responses([r]), SCORER)


def test_non_ok_verdicts_dont_count() -> None:
    r1, r2 = response("q1"), response("q2")
    finals = final_responses([r1, r2])
    assert counted_verdicts([verdict(r1, status="partial"), verdict(r2, status="error")], finals, SCORER) == {}


def test_the_last_kept_verdict_wins() -> None:
    r = response("q1")
    later = verdict(r, coverage=4.0)
    assert counted_verdicts([verdict(r), later], final_responses([r]), SCORER) == {r.response_id: later}


def test_answer_quality_excludes_schema_compliance() -> None:
    r = response("q1")
    v = verdict(r, factual_accuracy=8.0, coverage=6.0, schema_compliance=0.0, hallucination=None)
    assert response_quality(v) == pytest.approx(0.7)
    assert response_quality(verdict(r, schema_compliance=9.0)) is None
    with pytest.raises(ValueError):
        response_quality(verdict(r, coverage=11.0))


def test_select_prompts_by_vertical_split_ids_and_limit() -> None:
    ps = [
        prompt("a", "search"),
        prompt("b", "research", split="pick"),
        prompt("c", "research"),
        prompt("d", "research"),
    ]
    assert [p.id for p in select_prompts(ps, split="test")] == ["a", "c", "d"]
    assert [p.id for p in select_prompts(ps, vertical="research", split="test")] == ["c", "d"]
    assert [p.id for p in select_prompts(ps, split="pick")] == ["b"]
    assert [p.id for p in select_prompts(ps)] == ["a", "b", "c", "d"]  # None: any split
    assert [p.id for p in select_prompts(ps, ids={"d", "b", "zz"})] == ["b", "d"]  # file order, not the ids'
    assert [p.id for p in select_prompts(ps, vertical="research", limit=2)] == ["b", "c"]  # limit after the filters


def test_unanswered_is_every_prompt_without_an_ok_final_answer() -> None:
    prompts = [prompt("q1"), prompt("q2"), prompt("q3"), prompt("q4")]
    finals = final_responses(
        [response("q1"), response("q2", status="vendor_error"), response("q3", status="our_error")]
    )
    assert [p.id for p in unanswered(prompts, finals, KEY[1])] == ["q2", "q3", "q4"]
    assert unanswered(prompts, finals, config_hash("parallel.search@low")) == prompts
