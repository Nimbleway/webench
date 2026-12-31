"""The web-evals adapter and Judgement → Verdict."""

from datetime import UTC, datetime
from decimal import localcontext

from tests.fixtures import SCORER, prompt, response
from tests.judge_fakes import FakeJudge, dims, scorer
from webench.scoring.judge_shapes import Citation, Dimension, JudgeInput, Judgement, Usage
from webench.scoring.protocol import EvidenceRecord, ScoreItem
from webench.scoring.verdicts import judgement_to_verdict, token_cost_usd
from webench.scoring.web_evals import to_judge_input

KEY = "00000001" + "a" * 24


def test_total_judge_cost_ignores_callers_decimal_precision() -> None:
    prices = {"valar:verifier": 0.00000001, "valar:judge": 0.12345611}
    with localcontext() as context:
        context.prec = 6
        assert token_cost_usd([VERIFIER, JUDGE], price=lambda model, *tokens: prices[model]) == 0.12345612


def UNPRICED(model: str, *tokens: int) -> None:
    return None


VERIFIER = Usage(role="verifier", model="valar:verifier", calls=1, input_tokens=100, output_tokens=10)
JUDGE = Usage(role="judge", model="valar:judge", calls=6, input_tokens=20, output_tokens=5)


def item() -> ScoreItem:
    r = response("p1", "nimble.research@high", response_id="r1")
    return ScoreItem(prompt=prompt("p1"), response=r, vendor="nimble")


def ev(*, ok: bool = True, error: str | None = None) -> EvidenceRecord:
    return EvidenceRecord(
        scorer_version=SCORER,
        evidence_key=KEY,
        evidence_vendor="exa",
        web_evals={"key": KEY},
        ok=ok,
        error=error,
        gathered_at=datetime(2026, 11, 24, tzinfo=UTC),
    )


def judgement(d: dict[str, Dimension], usage: list[Usage] | None = None) -> Judgement:
    return Judgement(
        judge_version="web-evals-v1.0",
        dimensions=d,
        scored=sum(x.status == "scored" for x in d.values()),
        usage=[VERIFIER, JUDGE] if usage is None else usage,
    )


def test_scorer_version() -> None:
    s = scorer(FakeJudge("web-evals-v1.0"), release="1.0.0")
    assert s.scorer_version == "web-evals-v1.0@1.0.0"
    assert s.evidence_vendors == ("nimble", "exa", "parallel")


def test_to_judge_input() -> None:
    r = response("p1", response_id="r1").model_copy(
        update={"text": "Paris is the capital [1][2].", "citations": ["https://b.example", "https://a.example"]}
    )
    ji = to_judge_input(ScoreItem(prompt=prompt("p1"), response=r, vendor="exa"))
    assert ji == JudgeInput(
        question="prompt p1",
        answer="Paris is the capital [1][2].",
        citations=[Citation(url="https://b.example"), Citation(url="https://a.example")],
        output_schema=None,
    )


def test_verdict_ok() -> None:
    v = judgement_to_verdict(
        item(),
        ev(),
        judgement=judgement(dims(8, 6, 7, 9, 10)),
        scorer_version=SCORER,
        price=UNPRICED,
        web_calls_usd=0.0,
    )
    assert v.status == "ok"
    assert v.dims == {
        "factual_accuracy": 8,
        "coverage": 6,
        "result_quality": 7,
        "sources_cited": 9,
        "hallucination": 10,
        "schema_compliance": None,
    }
    assert (v.response_id, v.prompt_id, v.vendor_config_hash) == ("r1", "p1", item().response.vendor_config_hash)
    assert (v.scorer_version, v.evidence_key, v.evidence_vendor, v.error) == (SCORER, KEY, "exa", None)
    scored = [x for x in v.dims.values() if x is not None]
    assert sum(scored) / len(scored) / 10 == 0.80  # quality leaves schema_compliance out


def test_verdict_rationale_lists_dimension_texts() -> None:
    v = judgement_to_verdict(
        item(), ev(), judgement=judgement(dims(8)), scorer_version=SCORER, price=UNPRICED, web_calls_usd=0.0
    )
    assert v.rationale == "factual_accuracy: scored 8\nschema_compliance: n/a"


def test_verdict_partial() -> None:
    v = judgement_to_verdict(
        item(),
        ev(),
        judgement=judgement(dims(8, 6, errors=1)),
        scorer_version=SCORER,
        price=UNPRICED,
        web_calls_usd=0.0,
    )
    assert v.status == "partial"
    assert v.dims == {"factual_accuracy": 8, "coverage": 6, "result_quality": None, "schema_compliance": None}
    assert v.error == "judge model failed"


def test_verdict_error() -> None:
    v = judgement_to_verdict(
        item(),
        ev(ok=False, error="search failed"),
        judgement=judgement(dims(errors=0)),
        scorer_version=SCORER,
        price=UNPRICED,
        web_calls_usd=0.0,
    )
    assert v.status == "error"
    assert v.dims == {"schema_compliance": None}
    assert v.error == "search failed"


def test_tokens_and_cost_unknown_model() -> None:
    v = judgement_to_verdict(
        item(),
        ev(),
        judgement=judgement(dims(8)),
        scorer_version=SCORER,
        price=lambda model, *tokens: None,
        web_calls_usd=0.0,
    )
    assert (v.tokens_in, v.tokens_out) == (120, 15)
    assert v.cost_usd is None
    assert token_cost_usd([VERIFIER, JUDGE], price=lambda model, *tokens: None) is None


def test_cost_sums_known_models_and_none_if_any_unknown() -> None:
    known = {"valar:verifier": 0.25, "valar:judge": 0.5}
    assert token_cost_usd([VERIFIER, JUDGE], price=lambda model, *tokens: known[model]) == 0.75
    verifier_only = {"valar:verifier": 0.25}
    assert token_cost_usd([VERIFIER, JUDGE], price=lambda model, *tokens: verifier_only.get(model)) is None


def test_reuse_counts_judge_tokens_only() -> None:
    v = judgement_to_verdict(
        item(),
        ev(),
        judgement=judgement(dims(8)),
        scorer_version=SCORER,
        reused=True,
        price=lambda model, *tokens: None,
        web_calls_usd=0.0,
    )
    assert (v.tokens_in, v.tokens_out) == (20, 5)


def test_cached_prompt_tokens_count_as_input_and_are_priced_at_their_own_rates() -> None:
    # A multi-turn fact-check reads most of its prompt from the cache: those tokens are sent, and cost.
    cached = Usage(
        role="verifier", model="valar:verifier", calls=3, input_tokens=100, output_tokens=10,
        cache_read_tokens=900, cache_write_tokens=50,
    )  # fmt: skip
    priced: list[tuple[int, ...]] = []

    def price(model: str, *tokens: int) -> float:
        priced.append(tokens)
        return 1.0

    v = judgement_to_verdict(
        item(), ev(), judgement=judgement(dims(8), [cached]), scorer_version=SCORER, price=price, web_calls_usd=0.0
    )
    assert (v.tokens_in, v.tokens_out, v.cost_usd) == (1050, 10, 1.0)
    assert priced == [(100, 10, 900, 50)]
