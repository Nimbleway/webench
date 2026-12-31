"""What a dry run estimates from: past run folders, WebRouter's list prices, litellm's token prices."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.fixtures import WRITER, config, config_hash, manifest, response
from webench import llm
from webench.config import STATICS
from webench.dry_run.costs import ListPrices, RunsCostHistory, answer_writer_tokens
from webench.models import Response
from webench.vendors.prices import PriceRow, price_for

WRITER_MODEL = "anthropic/claude-sonnet-5-5"
# A slice of WebRouter's table: (vendor, tool, mode) → price of one call; None is a row with no fixed price.
ROWS: dict[tuple[str, str, str | None], float | None] = {
    ("parallel", "research", "low"): 0.005,
    ("parallel", "research", "high"): 0.1,
    ("parallel", "research", None): 0.025,
    ("exa", "search", None): 0.017,
    ("tavily", "search", "fast"): 0.016,
    ("tavily", "search", None): 0.008,
    ("you", "research", "high"): None,
    ("perplexity", "search", "perplexity-fast"): 0.001,
    ("perplexity", "search", None): 0.005,
}


def row_of(vendor: str, tool: str, mode: str | None) -> PriceRow | None:
    key = (vendor, tool, mode)
    return SimpleNamespace(estimate_usd=ROWS[key]) if key in ROWS else None


@pytest.mark.parametrize(
    ("name", "params", "expected"),
    [
        ("parallel.research@high", {"effort": "high"}, 0.1),  # its own effort, not the default's 0.025
        ("parallel.research@low", {"effort": "low"}, 0.005),
        ("tavily.search@base", {"search_depth": "fast"}, 0.016),
        ("exa.search@high", {"effort": "high", "search_depth": "fast"}, 0.017),  # no exa mode row: the default
        ("you.research@high", {"effort": "high"}, None),  # a row with no fixed price is unknown, never the default
        ("jina.search@base", {}, None),
        # WebRouter sends Perplexity's effort low as search_type fast, listed as perplexity-fast; high sends none
        ("perplexity.search@low", {"effort": "low", "search_depth": "fast"}, 0.001),
        ("perplexity.search@high", {"effort": "high", "search_depth": "fast"}, 0.005),
    ],
)
def test_webrouter_price_is_the_configs_own_mode(name: str, params: dict[str, str], expected: float | None) -> None:
    assert price_for(config(name, **params), row_of) == expected


def test_perplexity_search_low_is_priced_as_webrouters_fast_search_type() -> None:
    low = config("perplexity.search@low", max_results=10, search_depth="fast", effort="low")
    assert price_for(low) == pytest.approx(0.001)


def _folder(root: Path, responses: list[Response]) -> Path:
    root.mkdir(parents=True)
    (root / "responses.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in responses))
    return root


def test_history_means_ok_responses_across_folders(tmp_path: Path) -> None:
    exa = "exa.search@high"
    one = _folder(tmp_path / "a", [response("p1", exa, cost=0.01, writer_s=1.0, writer_cost=0.02)])
    two = _folder(
        tmp_path / "b",
        [
            response("p2", exa, cost=0.03, vendor_s=3.0),
            response("p3", exa, cost=None, vendor_s=2.0),  # no cost: left out of the cost mean, not a 0
            response("p4", exa, status="vendor_error"),
        ],
    )
    broken = tmp_path / "c"
    broken.mkdir()
    (broken / "responses.jsonl").write_text("not json\n{}\n")
    history = RunsCostHistory.read([one, two, one, broken, tmp_path / "missing"], WRITER_MODEL, "page_starts")
    assert history.mean_cost(config_hash(exa)) == pytest.approx(0.02)
    assert history.mean_latency(config_hash(exa)) == pytest.approx(2.0)
    assert history.mean_cost("unknown-hash") is None


def test_history_answer_writer_cost_is_this_models_only(tmp_path: Path) -> None:
    done = response("p1", "exa.search@high", writer_s=1.0, writer_cost=0.02)
    folder = _folder(tmp_path / "a", [done])
    assert (
        RunsCostHistory.read([folder], WRITER_MODEL, "page_starts").answer_writer_mean_cost() is None
    )  # fixture steps: no model
    priced = done.model_copy(
        update={"steps": [done.steps[0], done.steps[1].model_copy(update={"model": WRITER_MODEL})]}
    )
    other = _folder(tmp_path / "b", [priced])
    assert RunsCostHistory.read([other], WRITER_MODEL, "page_starts").answer_writer_mean_cost() == pytest.approx(0.02)
    assert RunsCostHistory.read([other], "valar/zai-org/GLM-5.3", "page_starts").answer_writer_mean_cost() is None


def _priced(prompt_id: str, usd: float) -> Response:
    done = response(prompt_id, "exa.search@high", writer_s=1.0, writer_cost=usd)
    return done.model_copy(update={"steps": [done.steps[0], done.steps[1].model_copy(update={"model": WRITER_MODEL})]})


def test_history_answer_writer_cost_is_of_runs_that_read_results_the_same_way(tmp_path: Path) -> None:
    """The server's reply is far shorter, so its runs would make a page_starts estimate too low."""
    before_the_setting = _folder(tmp_path / "a", [_priced("p1", 0.04)])
    old = manifest("exa.search@high").model_dump(mode="json")
    del old["answer_writer"]["results_as"]
    (before_the_setting / "run.json").write_text(json.dumps(old))
    replies = _folder(tmp_path / "b", [_priced("p2", 0.01)])
    writer = WRITER.model_copy(update={"results_as": "server_reply"})
    recorded = manifest("exa.search@high").model_copy(update={"answer_writer": writer})
    (replies / "run.json").write_text(recorded.model_dump_json())
    folders = [before_the_setting, replies]

    page_starts = RunsCostHistory.read(folders, WRITER_MODEL, results_as="page_starts")
    server_reply = RunsCostHistory.read(folders, WRITER_MODEL, results_as="server_reply")

    assert page_starts.answer_writer_mean_cost() == pytest.approx(0.04)
    assert server_reply.answer_writer_mean_cost() == pytest.approx(0.01)


def test_answer_writer_priced_from_tokens() -> None:
    asked: list[tuple[str, int, int]] = []

    def token_price(model: str, tokens_in: int, tokens_out: int) -> float | None:
        asked.append((model, tokens_in, tokens_out))
        return 0.03

    prompt_chars = len((STATICS / WRITER.prompt).read_text())
    assert answer_writer_tokens(WRITER) == ((prompt_chars + 30000) // 4, 1500)
    assert ListPrices(row_of=row_of, token_price=token_price).answer_writer_price(WRITER) == 0.03
    assert asked == [(WRITER_MODEL, (prompt_chars + 30000) // 4, 1500)]


def test_gateway_answer_writer_priced_under_its_wire_name() -> None:
    """litellm has no ``valar/`` prices: Valar's models are priced as the Anthropic models they serve."""
    asked: list[str] = []

    def token_price(model: str, tokens_in: int, tokens_out: int) -> float | None:
        asked.append(model)
        return 0.03

    valar = WRITER.model_copy(update={"vendor": "valar", "model": "claude-sonnet-5-5"})
    assert ListPrices(row_of=row_of, token_price=token_price).answer_writer_price(valar) == 0.03
    assert asked == ["anthropic/claude-sonnet-5-5"]


def test_litellm_is_imported_offline_without_leaving_the_flag_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The dry run's local-cost-map flag is set for litellm's first import only, so a later real run in the same
    process (or a subprocess it starts) doesn't inherit it."""
    fake = tmp_path / "litellm"
    fake.mkdir()
    (fake / "__init__.py").write_text("import os\nFLAG_AT_IMPORT = os.environ.get('LITELLM_LOCAL_MODEL_COST_MAP')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(sys.modules, "litellm", None)  # set first, so the stand-in goes even if litellm wasn't loaded
    monkeypatch.delitem(sys.modules, "litellm")
    monkeypatch.delenv(llm.LOCAL_COST_MAP, raising=False)
    llm.import_litellm_offline()
    assert sys.modules["litellm"].FLAG_AT_IMPORT == "True"
    assert llm.LOCAL_COST_MAP not in os.environ


def test_a_bad_gateway_from_the_answer_writers_host_is_retryable(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 502 passes like a 500 or 503; litellm raises it as a class of its own, and a refused key stays final."""
    monkeypatch.delitem(sys.modules, "litellm", raising=False)  # the real one, not a stand-in another test imported
    llm.import_litellm_offline()
    from litellm.exceptions import AuthenticationError, BadGatewayError

    assert llm.is_retryable(BadGatewayError("502 Bad Gateway", "anthropic", "claude-x"))
    assert not llm.is_retryable(AuthenticationError("401", "anthropic", "claude-x"))
