"""Which vendor fact-checks an answer: web-evals' own pick, one per question, never the answering vendor."""

import pytest

from tests.fixtures import prompt, response
from tests.judge_fakes import FakeJudge, scorer
from webench.errors import NoNeutralEvidenceVendor
from webench.scoring.policy import EvidencePolicy
from webench.scoring.protocol import ScoreItem

KEY_ONE = "00000001" + "a" * 24  # picks providers[1 % 3], exa


def answer(vendor: str, text: str) -> ScoreItem:
    r = response("p1", f"{vendor}.research@high").model_copy(update={"text": text})
    return ScoreItem(prompt=prompt("p1"), response=r, vendor=vendor)


def judge_for_p1() -> FakeJudge:
    judge = FakeJudge()
    judge.question_keys["prompt p1"] = KEY_ONE
    return judge


def test_every_vendors_answer_to_a_question_is_checked_by_the_same_vendor() -> None:
    # A head-to-head never mixes in which search index each answer got.
    s = scorer(judge_for_p1())
    assert {s.evidence_vendor(answer(vendor, f"{vendor}'s answer")) for vendor in ("nimble", "parallel", "you")} == {
        "exa"
    }


def test_the_vendor_that_answered_never_checks_its_own_answer() -> None:
    assert scorer(judge_for_p1()).evidence_vendor(answer("exa", "exa's answer")) == "parallel"


def test_no_vendor_but_the_answering_one_skips_the_answer() -> None:
    judge = judge_for_p1()
    judge.providers = ["exa"]
    with pytest.raises(NoNeutralEvidenceVendor):
        scorer(judge).evidence_vendor(answer("exa", "exa's answer"))


def agents_answer(*used: str) -> ScoreItem:
    """An agent's answer to p1 (the question's pick is exa), written from ``used`` vendors' results."""
    r = response("p1").model_copy(update={"text": "the agent's answer"})
    return ScoreItem(prompt=prompt("p1"), response=r, vendor="", also_used=used)


@pytest.mark.parametrize(
    ("used", "checker"),
    [
        ((), "exa"),  # the question's pick
        (("tavily", "keenable"), "exa"),  # no evidence vendor among them
        (("exa",), "parallel"),
        (("exa", "parallel"), "nimble"),
        (("parallel", "exa"), "nimble"),
    ],
)
def test_an_agents_answer_is_never_checked_by_a_vendor_it_used(used: tuple[str, ...], checker: str) -> None:
    assert scorer(judge_for_p1()).evidence_vendor(agents_answer(*used)) == checker


def test_an_agents_answer_that_used_every_evidence_vendor_is_skipped() -> None:
    with pytest.raises(NoNeutralEvidenceVendor, match="nimble, exa, parallel"):
        scorer(judge_for_p1()).evidence_vendor(agents_answer("nimble", "exa", "parallel"))


def test_the_answering_vendor_and_the_vendors_used_are_all_kept_out() -> None:
    r = response("p1", "exa.research@high").model_copy(update={"text": "exa's answer"})
    item = ScoreItem(prompt=prompt("p1"), response=r, vendor="exa", also_used=("parallel", "exa"))
    assert scorer(judge_for_p1()).evidence_vendor(item) == "nimble"


def test_own_evidence_is_used_only_when_no_neutral_vendor_is_left() -> None:
    """Off by default. On, it is for a run that has no other evidence vendor: the verdicts say so in their version."""
    allowed = EvidencePolicy(allow_own=True)
    assert scorer(judge_for_p1(), policy=allowed).evidence_vendor(answer("exa", "exa's answer")) == "parallel"
    assert scorer(judge_for_p1(), policy=allowed).evidence_vendor(agents_answer("exa", "parallel")) == "nimble"
    judge = judge_for_p1()
    judge.providers = ["exa"]  # without the policy, the answer is skipped (above)
    assert scorer(judge, policy=allowed).evidence_vendor(answer("exa", "exa's answer")) == "exa"
