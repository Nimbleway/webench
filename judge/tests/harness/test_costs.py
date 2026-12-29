"""Prices and cost: the prices file, LiteLLM's list, what an answer cost, and the dry run's estimate."""

import json
from decimal import Decimal, localcontext
from functools import cache
from pathlib import Path

import pytest
from web_router import prices as web_router_prices

from fakes import (
    MODEL_ARGS,
    FakeTools,
    JudgeFakes,
    answers_file,
    gather,
    installed_litellm,
    prices_file,
    score_record,
    text_reply,
    tool_reply,
)
from web_evals import cli
from web_evals.clients.models import catalog
from web_evals.clients.models.payloads import MessagesReply
from web_evals.clients.models.usage import llm_usage_meter, record_usage
from web_evals.clients.models.valar_client import to_converse_response
from web_evals.harness import costs
from web_evals.harness.records import Cost, ScoreRecord
from web_evals.scoring.evidence import verifier
from web_evals.types import Usage

MODEL = "valar:zai-org/GLM-5.3"


def test_pricing_ignores_callers_decimal_precision() -> None:
    with localcontext() as context:
        context.prec = 6
        assert costs.token_cost_usd(MODEL, 2152, 27725) == 0.05000112


def test_rounded_answer_cost_ignores_callers_decimal_precision() -> None:
    usage = [Usage(role="judge", model=MODEL, calls=1, input_tokens=2_000_000, output_tokens=0)]
    with localcontext() as context:
        context.prec = 6
        assert costs.answer_cost(usage, {}, None, costs.Prices()).models_usd == 1.12


def test_answer_cost_does_not_double_round_under_low_precision() -> None:
    price = costs.TokenPrice(Decimal("0.00000001234549"), Decimal(0), Decimal(0), Decimal(0))
    usage = [Usage(role="judge", model=MODEL, calls=1, input_tokens=1_000_000, output_tokens=0)]
    with localcontext() as context:
        context.prec = 6
        assert costs.answer_cost(usage, {}, None, costs.Prices(models={MODEL: price})).models_usd == 0.012345


def test_a_prices_file_is_per_million_tokens_and_cache_rates_default_to_the_input_rate(tmp_path: Path) -> None:
    path = prices_file(tmp_path, {
        "models": {MODEL: {"input_per_mtok": 1.0, "output_per_mtok": 10.0, "cache_read_per_mtok": 0.5}},
        "web_calls": {"exa": 0.01},
    })  # fmt: skip
    prices = costs.load_prices(path)
    assert prices.model(MODEL) == costs.TokenPrice(input=1e-6, output=1e-5, cache_read=5e-7, cache_write=1e-6)
    assert prices.web_call("exa", "web_search") == prices.web_call("exa", "fetch_page") == 0.01
    assert prices.web_call(None, "web_search") is None


@pytest.mark.usefixtures("no_list_prices")
def test_a_missing_price_is_named() -> None:
    prices = costs.Prices(models={MODEL: costs.TokenPrice(1e-6, 1e-6, 1e-6, 1e-6)}, web_calls={"exa": 0.01})
    assert costs.missing_prices([MODEL, "valar:other/model"], ["exa", "nimble"], prices) == [
        "valar:other/model",
        "web_calls:nimble",
    ]


@pytest.mark.parametrize(
    ("model", "listed_as"),
    [
        ("litellm:gpt-4.1", "gpt-4.1"),
        ("bedrock:global.anthropic.claude-sonnet-4-6", "bedrock/global.anthropic.claude-sonnet-4-6"),
    ],
)
def test_litellm_and_bedrock_usage_is_priced_from_litellms_list_by_its_name_there(
    model: str, listed_as: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    listed, price, asked = catalog.price(listed_as), catalog.price, []
    assert listed is not None
    monkeypatch.setattr(catalog, "price", lambda name: asked.append(name) or price(name))
    assert costs.Prices().model(model) == costs.TokenPrice(*listed)
    assert asked == [listed_as]
    usage = [Usage(role="judge", model=model, calls=1, input_tokens=1_000_000, output_tokens=0)]
    cost = costs.answer_cost(usage, {}, None, costs.Prices())
    assert cost.total_usd == cost.models_usd == round(listed.input * 1_000_000, 6)


@pytest.mark.parametrize("model", ["litellm:gpt-4.1", "bedrock:global.anthropic.claude-sonnet-4-6"])
def test_a_prices_file_prices_litellm_and_bedrock_usage_over_litellms_list(tmp_path: Path, model: str) -> None:
    prices = costs.load_prices(prices_file(tmp_path, {"models": {model: {"input_per_mtok": 7, "output_per_mtok": 9}}}))
    usage = [Usage(role="judge", model=model, calls=1, input_tokens=1_000_000, output_tokens=1_000_000)]
    assert costs.answer_cost(usage, {}, None, prices).models_usd == 16.0


def test_a_window_falls_back_to_the_models_own_price() -> None:
    prices = costs.Prices(models={MODEL: costs.TokenPrice(1e-6, 1e-6, 1e-6, 1e-6)})
    assert prices.model(f"{MODEL}@asap") == prices.model(MODEL)


def test_an_estimate_takes_the_mean_of_the_priced_answers() -> None:
    def priced(total_usd: float | None) -> ScoreRecord:
        return score_record(cost=Cost(models_usd=total_usd, web_calls_usd=0.0, total_usd=total_usd))

    scored = [priced(0.02), priced(None), priced(0.04), score_record()]
    assert costs.estimate(scored, 5) == costs.Estimate(total_usd=0.15, per_answer_usd=0.03, priced=2)
    assert costs.estimate([score_record()], 5) is None


def test_a_bad_prices_file_is_a_usage_error(tmp_path: Path, fake_judge: JudgeFakes) -> None:
    bad = tmp_path / "prices.json"
    bad.write_text('{"models": {"m": {}}}', encoding="utf-8")
    with pytest.raises(SystemExit):
        cli.main(
            [
                "score",
                *MODEL_ARGS,
                str(answers_file(tmp_path, {"id": "q1", "question": "q1", "answer": "x"})),
                "--prices",
                str(bad),
            ]
        )


def test_cached_tokens_are_priced_at_their_own_rates() -> None:
    prices = costs.Prices(models={MODEL: costs.TokenPrice(input=1e-6, output=2e-6, cache_read=1e-7, cache_write=3e-6)})
    usage = [
        Usage(
            role="verifier",
            model=MODEL,
            calls=2,
            input_tokens=1000,
            output_tokens=100,
            cache_read_tokens=10_000,
            cache_write_tokens=500,
        )
    ]
    # 1,000 x 1e-6 + 100 x 2e-6 + 10,000 x 1e-7 + 500 x 3e-6
    assert costs.answer_cost(usage, {}, None, prices).models_usd == 0.0037


def test_usage_records_what_served_the_calls() -> None:
    with llm_usage_meter() as meter:
        for served in ("glm-5.3-a", "glm-5.3-a", "glm-5.3-b"):
            reply = to_converse_response(MessagesReply(model=served))
            record_usage(MODEL, reply.usage, reply.served_model)
    assert meter.records()[0].served_as == ("glm-5.3-a", "glm-5.3-b")


@pytest.mark.parametrize(
    "model",
    [
        "global.anthropic.claude-haiku-4-5-20251001-v1:0",  # a bare Bedrock id
        "bedrock:global.anthropic.claude-haiku-4-5-20251001-v1:0",  # a Bedrock model, as usage records it
        "global.zai.glm-5.3",
        "litellm:bedrock/global.anthropic.claude-haiku-4-5-20251001-v1:0",
        "litellm:gpt-4.1",
    ],
)
def test_bedrock_and_litellm_models_are_priced_without_a_prices_file(model: str) -> None:
    price = costs.Prices().model(model)
    assert price is not None and price.input > 0 and price.output > 0


@pytest.mark.parametrize(
    "model", ["valar:zai-org/GLM-5.3", "litellm:no-such/model", "litellm:openrouter/anthropic/claude-haiku-4.5"]
)
@pytest.mark.usefixtures("no_list_prices")
def test_valar_unmapped_and_zero_priced_models_are_unknown(model: str) -> None:
    # OpenRouter's entries in LiteLLM's list price some models at 0: that is unknown, never free.
    assert costs.Prices().model(model) is None


@pytest.mark.parametrize(
    ("model", "per_mtok"),
    [
        (MODEL, (0.56, 1.76, 0.104)),
        (f"{MODEL}@asap", (0.98, 3.08, 0.18)),
        (f"{MODEL}@priority", (0.84, 2.64, 0.156)),
        (f"{MODEL}@flex", (0.392, 1.232, 0.0728)),
    ],
)
def test_the_reference_model_is_priced_per_window_from_the_shipped_list_prices(
    model: str, per_mtok: tuple[float, float, float]
) -> None:
    price = costs.Prices().model(model)
    assert price is not None
    assert (price.input * 1_000_000, price.output * 1_000_000, price.cache_read * 1_000_000, price.cache_write) == (
        *(Decimal(str(rate)) for rate in per_mtok),
        0,
    )


def test_a_prices_file_overrides_the_shipped_list_prices(tmp_path: Path) -> None:
    prices = costs.load_prices(prices_file(tmp_path, {"models": {MODEL: {"input_per_mtok": 7, "output_per_mtok": 9}}}))
    assert prices.model(f"{MODEL}@asap") == prices.model(MODEL) == costs.TokenPrice(7e-6, 9e-6, 7e-6, 7e-6)


@pytest.mark.parametrize("provider", ["nimble", "exa"])
def test_a_web_call_is_priced_by_what_it_did_from_webrouters_list_prices(provider: str) -> None:
    search, page_read = web_router_prices.estimate(provider, "search"), web_router_prices.estimate(provider, "extract")
    assert search and page_read and search != page_read  # both published, and priced apart
    prices = costs.Prices()
    assert (prices.web_call(provider, "web_search"), prices.web_call(provider, "fetch_page")) == (search, page_read)
    cost = costs.answer_cost([], {"web_search": 2, "fetch_page": 3}, provider, prices)
    assert cost.web_calls_usd == cost.total_usd == round(2 * search + 3 * page_read, 6)


def test_a_made_up_tool_call_costs_nothing_and_leaves_the_web_calls_priced() -> None:
    req = {"set_question": False, "requirements": [{"id": "r1", "requirement": "rev", "critical": True}]}
    report, _ = gather(
        [
            text_reply(json.dumps(req)),
            text_reply(json.dumps({"checks": [{"id": "r1", "status": "covered"}]})),
            tool_reply("web_search", {"query": "q"}),
            tool_reply("browse", {"url": "https://x.io"}),  # no such tool: the verifier is told so, nothing is fetched
            text_reply(json.dumps({"claims": [], "summary": "ok"})),
        ],
        tools=FakeTools(results="r", page="p"),
    )
    assert [call.split(":", 1)[0] for call in report.tool_calls] == ["web_search"]  # a made-up tool is no web call
    # A report saved before made-up calls were left out still lists them: they cost nothing.
    assert costs.web_calls_by_tool([*report.tool_calls, 'browse:{"url": "https://x.io"}']) == {"web_search": 1}
    cost = costs.answer_cost([], costs.web_calls_by_tool(report.tool_calls), "nimble", costs.Prices())
    assert (cost.web_calls_usd, cost.unpriced) == (web_router_prices.estimate("nimble", "search"), [])


def test_every_verifier_tool_has_a_web_call_price_kind() -> None:
    assert set(costs._WEB_TOOL_METHODS) == set(verifier.TOOL_HANDLERS)


def test_a_provider_without_a_search_price_leaves_the_web_calls_unknown() -> None:
    cost = costs.answer_cost([], {"web_search": 1, "fetch_page": 1}, "parallel", costs.Prices())
    assert (cost.web_calls_usd, cost.total_usd, cost.unpriced) == (None, None, ["web_calls:parallel"])
    page_read = web_router_prices.estimate("parallel", "extract")
    assert page_read is not None
    assert costs.answer_cost([], {"fetch_page": 2}, "parallel", costs.Prices()).web_calls_usd == round(2 * page_read, 6)
    assert costs.missing_prices([MODEL], ["nimble", "exa", "parallel"], costs.Prices()) == ["web_calls:parallel"]


def test_a_prices_files_web_call_price_is_every_call_to_that_provider(tmp_path: Path) -> None:
    prices = costs.load_prices(prices_file(tmp_path, {"web_calls": {"nimble": 0.01}}))
    assert costs.answer_cost([], {"web_search": 1, "fetch_page": 1}, "nimble", prices).web_calls_usd == 0.02


def test_web_calls_are_counted_by_tool_from_the_reports_tool_calls() -> None:
    calls = ['web_search:{"query": "a:b"}', 'fetch_page:{"url": "https://x"}', 'web_search:{"query": "c"}']
    assert costs.web_calls_by_tool(calls) == {"web_search": 2, "fetch_page": 1}


def test_a_run_on_the_reference_model_is_priced_without_a_prices_file(tmp_path: Path, fake_judge: JudgeFakes) -> None:
    fake_judge.model.usage = {"inputTokens": 1000, "outputTokens": 100}
    out = tmp_path / "scores.jsonl"
    answers = answers_file(tmp_path, {"id": "q1", "question": "q1", "answer": "x"})
    assert cli.main(["score", *MODEL_ARGS, str(answers), "-o", str(out)]) == 0
    [row] = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    calls = costs.web_calls_by_tool(row["evidence"]["report"]["tool_calls"])
    provider = row["evidence"]["evidence_provider"]
    usage = [Usage.model_validate(u) for u in row["judgement"]["usage"]]
    assert row["cost"] == costs.answer_cost(usage, calls, provider, costs.Prices()).model_dump(mode="json")
    assert row["cost"]["total_usd"] is not None and row["cost"]["unpriced"] == []


@pytest.mark.parametrize(
    ("model", "listed_as"),
    [
        ("litellm:anthropic.claude-haiku-4-5@20251001", "anthropic.claude-haiku-4-5@20251001"),
        ("litellm:cloudflare/@cf/cloudflare/clef", "cloudflare/@cf/cloudflare/clef"),
    ],
)
def test_a_litellm_name_holding_an_at_sign_is_priced_by_that_name(model: str, listed_as: str) -> None:
    # Only a Valar id carries a window (``@asap``); in any other id the "@" is part of the model's name.
    listed = catalog.price(listed_as)
    assert listed is not None and costs.Prices().model(model) == costs.TokenPrice(*listed)


def test_token_cost_usd_prices_cached_tokens_at_their_own_rates() -> None:
    prices = costs.Prices(models={MODEL: costs.TokenPrice(input=1e-6, output=2e-6, cache_read=1e-7, cache_write=3e-6)})
    assert costs.token_cost_usd(MODEL, 1_000, 100, 10_000, 500, prices) == pytest.approx(1e-3 + 2e-4 + 1e-3 + 1.5e-3)


def test_token_cost_usd_prices_the_reference_model_from_the_shipped_list() -> None:
    assert costs.token_cost_usd("valar:zai-org/GLM-5.3", 1_000_000, 0) == pytest.approx(0.56)


def test_token_cost_usd_has_no_price_for_an_unknown_model() -> None:
    assert costs.token_cost_usd("valar:no-such-model", 1_000, 100) is None


def test_shipped_and_custom_per_million_rates_preserve_subcent_costs(tmp_path: Path) -> None:
    custom = costs.load_prices(
        prices_file(
            tmp_path,
            {"models": {MODEL: {"input_per_mtok": 0.56, "output_per_mtok": 1.76, "cache_read_per_mtok": 0.104}}},
        )
    )
    for prices in (custom, costs.Prices()):
        assert costs.token_cost_usd(MODEL, 0, 0, cache_read_tokens=1, prices=prices) == 0.000000104
        assert costs.token_cost_usd(MODEL, 1, 0, prices=prices) == 0.00000056
        assert costs.token_cost_usd(MODEL, 2_150, 27_725, prices=prices) == 0.05


def test_first_price_lookup_preserves_cached_rates_under_low_decimal_precision() -> None:
    costs._list_prices.cache_clear()
    try:
        with localcontext(prec=2):
            costs.Prices().model(MODEL)
        assert costs.token_cost_usd(MODEL, 0, 0, cache_read_tokens=1_000_000) == 0.104
    finally:
        costs._list_prices.cache_clear()


@pytest.mark.parametrize("installed", [None, "1.107.9"], ids=["missing", "outside-the-range"])
def test_a_litellm_the_judge_refuses_gives_no_price(installed: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(catalog, "price", cache(catalog.price.__wrapped__))  # prices are kept for the process
    assert costs.token_cost_usd("gpt-4.1", 100, 10) is not None
    monkeypatch.setattr(catalog, "price", cache(catalog.price.__wrapped__))
    installed_litellm(monkeypatch, installed)
    assert costs.token_cost_usd("gpt-4.1", 100, 10) is None
