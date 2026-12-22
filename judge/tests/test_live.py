"""Live end to end: the real ``web-evals`` CLI in a subprocess, against each real model provider. Opt-in only.

Every test here is marked ``live``, which ``pytest`` deselects by default (``addopts`` in ``pyproject.toml``), so
``make check`` and CI never run them; for these tests alone, ``conftest.py`` lifts its network guard and keeps the
shell's keys. ``make test-live`` runs them all; one provider with ``-k``:

    uv run pytest -m live -rs -k valar      # VALAR_API_KEY
    uv run pytest -m live -rs -k bedrock    # AWS credentials + AWS_REGION [+ WEB_EVALS_LIVE_BEDROCK_MODEL]
    uv run pytest -m live -rs -k litellm    # OPENROUTER_API_KEY, or WEB_EVALS_LIVE_LITELLM_MODEL + its provider's key
    uv run pytest -m live -rs -k fact_check # a model's key + NIMBLE_API_KEY, EXA_API_KEY or PARALLEL_API_KEY

Each test skips, naming what is missing, when its keys or settings aren't there. Keys come from the shell only:
``conftest.py`` sets ``LITELLM_MODE=PRODUCTION`` before LiteLLM loads, so a ``.env`` file is not read.

The score tests make model calls only: their one answer is scored with saved evidence (``--reuse-evidence``) from a
tiny run written here, since evidence is reused by its key (version, question, answer, schema) and
``tests/golden/saved_run``'s keys are placeholders that match no answer. ``score`` needs no evidence key
when every answer's evidence is reused, so the score tests run without one.
``WEB_EVALS_LIVE_EVIDENCE`` picks the provider ``check`` probes (default: the first of nimble, parallel, exa with
a key).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from web_evals.clients.evidence.web_tools import WebRouterEvidence
from web_evals.clients.models.calls import converse_text
from web_evals.clients.models.refs import client_class, client_for_model, model_ref
from web_evals.errors import JudgeNotConfigured, ModelCallError
from web_evals.harness import costs
from web_evals.harness.records import AnswerRecord, ScoreRecord
from web_evals.judge import Judge
from web_evals.scoring.evidence.evidence_report import EvidenceReport
from web_evals.types import Evidence, Usage

pytestmark = pytest.mark.live

VALAR_MODEL = "valar:zai-org/GLM-5.3"
BEDROCK_MODEL = "bedrock:global.anthropic.claude-sonnet-4-6"
LITELLM_MODEL = "openrouter/z-ai/glm-5"
# One evidence provider, so the run needs one evidence key, not the version's three: WEB_EVALS_LIVE_EVIDENCE, else the
# first whose key is set (a provider out of credits fails ``check``), else exa with a placeholder key.
EVIDENCE = os.environ.get("WEB_EVALS_LIVE_EVIDENCE") or next(
    (p for p in ("nimble", "parallel", "exa") if os.environ.get(WebRouterEvidence.key_env(p))), "exa"
)
SOURCE = "https://en.wikipedia.org/wiki/Paris"
SCHEMA = {
    "type": "object",
    "properties": {"capital": {"type": "string"}},
    "required": ["capital"],
    "additionalProperties": False,
}
# One short answer with a schema, so every dimension of the version applies, schema_compliance included.
ANSWER = AnswerRecord(
    id="capital",
    question="What is the capital of France? Reply as JSON with the key capital.",
    answer='{"capital": "Paris"} [1]',
    citations=[{"url": SOURCE, "title": "Paris - Wikipedia"}],
    output_schema=SCHEMA,
)
# What a fact-check of ANSWER finds, written by hand: the saved evidence the score tests reuse.
REPORT = {
    "requirements": [{"id": "r1", "requirement": "Name the capital of France", "critical": True}],
    "checks": [{"id": "r1", "status": "covered"}],
    "verification": {
        "claims": [{"claim": "Paris is the capital of France", "verdict": "supported", "evidence_url": SOURCE}],
        "citation_checks": [{"url": SOURCE, "claim": "Paris is the capital of France", "supports": True}],
        "summary": "The answer's one claim is supported by the page it cites.",
    },
    "tool_calls": [f'fetch_page:{{"url": "{SOURCE}"}}'],
}


def _configured(model: str) -> Judge:
    """A judge of ``model`` in both roles, or a skip naming what its provider is missing (checked locally, no call)."""
    judge = Judge(model=model)
    try:
        judge.check()
    except JudgeNotConfigured as exc:
        pytest.skip(f"{model}: {exc}")
    return judge


def _web_evals(*args: str, env: dict[str, str] | None = None, timeout: float = 900) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "web_evals", *args],
        env=env or dict(os.environ), capture_output=True, text=True, encoding="utf-8", timeout=timeout,
    )  # fmt: skip


def _saved_run(judge: Judge, path: Path) -> Path:
    """A scores file holding ANSWER's evidence (REPORT) under its real key, as gathered by ``judge``'s model."""
    evidence = Evidence(
        judge_version=judge.version,
        key=judge.evidence_key(ANSWER),
        report=EvidenceReport.model_validate(REPORT),
        evidence_provider=EVIDENCE,
        gathered_at=datetime.now(UTC),
        settings=judge.settings(EVIDENCE),
        seconds=0.0,
        usage=[],
    )
    record = ScoreRecord(id=ANSWER.id, line=1, judge_version=judge.version, evidence=evidence)
    path.write_text(record.model_dump_json() + "\n", encoding="utf-8")
    return path


def _check(model: str) -> None:
    """``web-evals check``: both roles' model answers a live probe. The evidence line is asserted only when its key
    is set (no key: no call, ``missing``)."""
    run = _web_evals("check", "--model", model, "--evidence", EVIDENCE, timeout=300)
    lines = {line.split()[0]: line for line in run.stdout.splitlines() if line.strip()}
    for role in ("judge", "verifier"):
        assert lines.get(role, "").endswith("ok"), f"check: {role} not ok:\n{run.stdout}{run.stderr}"
    if os.environ.get(WebRouterEvidence.key_env(EVIDENCE)):
        assert run.returncode == 0, f"check failed:\n{run.stdout}{run.stderr}"
    else:
        assert "missing" in lines.get("evidence", ""), run.stdout


def _assert_judged(
    record: dict[str, Any], judge: Judge, *, verifier: str, not_applicable: frozenset[str] = frozenset()
) -> None:
    """Finished with no error, every dimension of the version scored 1-10 (but ``not_applicable``), and the judgement
    records the models, which thinking setting the judge model took and the version's thinking settings."""
    assert record["error"] is None, record["error"]
    judgement = record["judgement"]
    assert judgement is not None
    dimensions = judgement["dimensions"]
    assert set(dimensions) == set(judge.dimensions)
    for name, dimension in dimensions.items():
        wanted = "not_applicable" if name in not_applicable else "scored"
        assert dimension["status"] == wanted, f"{name}: {dimension['status']}: {dimension['error']}"
        if wanted == "scored":
            assert 1 <= dimension["score"] <= 10, f"{name}: {dimension['score']}"
    assert judgement["overall"] is not None
    settings = judgement["settings"]
    assert settings["models"] == {"judge": judge.models["judge"], "verifier": verifier}
    assert settings["thinking_control"] == {"judge": judge.thinking_control["judge"]}
    assert settings["thinking_budget"] == judge.thinking_budget.model_dump(mode="json")
    assert settings["effort"] == judge.effort.model_dump(mode="json")
    judged = [u for u in judgement["usage"] if u["role"] == "judge"]
    assert judged and all(u["model"].startswith(judge.models["judge"]) and u["calls"] > 0 for u in judged)


def _assert_priced(record: dict[str, Any], *, reused: bool) -> None:
    """The record's cost is its usage and web calls at list prices (no prices file), as the cost code prices them:
    every model the run used has a price, and so do the web calls when the provider publishes both of its prices
    (Parallel's search has none). Scoring saved evidence costs the scoring alone."""
    evidence = record["evidence"]
    provider = evidence["evidence_provider"]
    usage = [Usage.model_validate(u) for u in record["judgement"]["usage"]]
    prices = costs.Prices()
    if reused:
        expected = costs.scoring_cost(usage, provider, prices)
    else:
        calls = costs.web_calls_by_tool(evidence["report"]["tool_calls"])
        expected = costs.answer_cost(usage, calls, provider, prices)
    cost = record["cost"]
    assert cost == expected.model_dump(mode="json"), cost
    assert cost["models_usd"] is not None and cost["models_usd"] > 0, f"a model has no list price: {cost['unpriced']}"
    if reused or not costs.missing_prices([], [provider], prices):
        assert cost["unpriced"] == [] and cost["total_usd"] is not None and cost["total_usd"] > 0, cost


def _score_with_saved_evidence(judge: Judge, tmp_path: Path) -> dict[str, Any]:
    """``web-evals score`` of ANSWER into a run directory, with its saved evidence: model calls only. Returns its
    one record, after checking the run and its manifest."""
    model = judge.models["judge"]
    answers = tmp_path / "answers.jsonl"
    answers.write_text(ANSWER.model_dump_json(exclude_none=True) + "\n", encoding="utf-8")
    saved = _saved_run(judge, tmp_path / "saved.jsonl")
    env = {k: v for k, v in os.environ.items() if k != WebRouterEvidence.key_env(EVIDENCE)}  # reused: no key needed
    run_dir = tmp_path / "run"
    run = _web_evals(
        "score", str(answers), "--model", model, "--evidence", EVIDENCE, "--reuse-evidence", str(saved),
        "--run-dir", str(run_dir), "--concurrency", "1", env=env,
    )  # fmt: skip
    assert run.returncode == 0, f"score failed ({run.returncode}):\n{run.stderr}"
    assert "1 answer(s) scored with saved evidence" in run.stderr, run.stderr
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["models"] == {"judge": model, "verifier": model}
    assert manifest["thinking_control"] == judge.thinking_control
    assert manifest["evidence"] == EVIDENCE
    assert manifest["reuse_evidence"] == str(saved)
    records = [json.loads(line) for line in (run_dir / "scores.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in records] == [ANSWER.id]
    record = records[0]
    assert record["evidence_reused_from"] == str(saved)
    _assert_judged(record, judge, verifier=model)
    _assert_priced(record, reused=True)
    return record


def test_live_valar(tmp_path: Path) -> None:
    """``valar:zai-org/GLM-5.3``, the reference model: a thinking budget per dimension (``thinking_control``
    ``budget``). Saved evidence means no verifier call, so the verifier's per-stage budgets run in
    ``test_live_fact_check`` (which uses this model by default).

    Needs ``VALAR_API_KEY`` (``WEB_EVALS_VALAR_WINDOW`` optional). Cost: 2 probe calls and 6 dimension calls of a few
    thousand tokens each, well under $0.05 at GLM rates; a few minutes on Valar's standard window."""
    if not os.environ.get("VALAR_API_KEY"):
        pytest.skip("VALAR_API_KEY is not set")
    judge = _configured(VALAR_MODEL)
    assert judge.thinking_control == {"judge": "budget", "verifier": "budget"}
    _check(VALAR_MODEL)
    _score_with_saved_evidence(judge, tmp_path)


def _bedrock_model() -> str:
    """The Bedrock model under test (``WEB_EVALS_LIVE_BEDROCK_MODEL``, default a Claude 4.6 model on its global
    inference profile), or a skip naming what is missing."""
    if not os.environ.get("AWS_REGION"):
        pytest.skip("AWS_REGION is not set (Bedrock also needs AWS credentials)")
    model = model_ref(os.environ.get("WEB_EVALS_LIVE_BEDROCK_MODEL") or BEDROCK_MODEL)
    assert model.startswith("bedrock:"), f"WEB_EVALS_LIVE_BEDROCK_MODEL must be a bedrock:<model> ref, not {model}"
    assert client_class(model).thinking_control(model) == "effort", (
        f"{model} is not a Claude 4.6+ model: set WEB_EVALS_LIVE_BEDROCK_MODEL to one, so the effort path runs"
    )
    return model


def test_live_bedrock(tmp_path: Path) -> None:
    """A Claude 4.6+ model on Bedrock: adaptive thinking at the version's effort per dimension (``thinking_control``
    ``effort``), sent as ``additionalModelRequestFields``, beside the dimension's reply schema (``outputConfig``).

    Needs AWS credentials (any boto3 source), ``AWS_REGION`` and access to the model there;
    ``WEB_EVALS_LIVE_BEDROCK_MODEL`` picks another one (default ``bedrock:global.anthropic.claude-sonnet-4-6``).
    Cost: 2 probe calls and 6 dimension calls, about $0.05-0.20 at Sonnet rates."""
    model = _bedrock_model()
    judge = _configured(model)
    _check(model)
    _score_with_saved_evidence(judge, tmp_path)


def test_live_bedrock_takes_reply_schema_with_effort() -> None:
    """Does Bedrock take a Converse ``outputConfig`` (the reply's JSON schema) together with
    ``additionalModelRequestFields.output_config.effort``? Every dimension call of an effort model sends both.

    If it refuses the pair, how the code reacts depends on the error text (``calls._send``): an error naming
    ``outputConfig`` or ``output_config`` drops the schema and sends the call again, and that model's later calls on
    the client go without one (``refused_reply_schema``), so a CLI run still passes, on JSON the host no longer
    enforces; any other ``ValidationException`` is ``provider_rejected``, and every dimension call fails. This test
    fails in both cases, with Bedrock's error. Needs what ``test_live_bedrock`` needs. Cost: one short call, < $0.01."""
    model = _bedrock_model()
    _configured(model)
    client = client_for_model(model)
    refused: list[str] = []
    send = client.converse

    def recording(request: dict[str, Any], *, after_timeout: bool = False) -> dict[str, Any]:
        try:
            return send(request, after_timeout=after_timeout)
        except Exception as exc:
            refused.append(f"{type(exc).__name__}: {exc}")
            raise

    client.converse = recording  # type: ignore[method-assign]
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"],
              "additionalProperties": False}  # fmt: skip
    try:
        text = converse_text(
            'Reply with the JSON {"ok": true}.', client=client, model_id=model, max_tokens=64, retries=1,
            output_schema=("probe", schema), effort="low",
        )  # fmt: skip
    except ModelCallError as exc:
        pytest.fail(f"Bedrock refused outputConfig with output_config.effort, and the call failed: {exc}")
    assert not client.refused_reply_schema, (
        "Bedrock refused outputConfig together with output_config.effort; the code dropped the reply schema and its "
        f"later calls go without one. Bedrock said: {refused}"
    )
    assert json.loads(text) == {"ok": True}, text


def test_live_litellm(tmp_path: Path) -> None:
    """A LiteLLM model: ``openrouter/z-ai/glm-5`` by default, or ``WEB_EVALS_LIVE_LITELLM_MODEL`` (any LiteLLM name,
    such as ``anthropic/claude-opus-4-7``, which takes the effort path). Records which thinking setting it took:
    ``none`` for GLM-5 on OpenRouter (the provider's default), ``effort`` for Claude 4.6+.

    Needs ``OPENROUTER_API_KEY`` for the default, else the chosen provider's key (``ANTHROPIC_API_KEY`` ...).
    Cost: 2 probe calls and 6 dimension calls; cents on GLM-5, about $0.10-0.50 on Claude Opus."""
    chosen = os.environ.get("WEB_EVALS_LIVE_LITELLM_MODEL")
    if not chosen and not os.environ.get("OPENROUTER_API_KEY"):
        pytest.skip(f"OPENROUTER_API_KEY is not set (for {LITELLM_MODEL}), nor WEB_EVALS_LIVE_LITELLM_MODEL")
    model = model_ref(chosen or LITELLM_MODEL)
    assert model.startswith("litellm:"), f"WEB_EVALS_LIVE_LITELLM_MODEL must be a LiteLLM model, not {model}"
    judge = _configured(model)
    _check(model)
    record = _score_with_saved_evidence(judge, tmp_path)
    assert record["judgement"]["settings"]["thinking_control"]["judge"] in {"effort", "budget", "none"}


def test_live_fact_check(tmp_path: Path) -> None:
    """A fresh fact-check: ``score`` of a plain answer with no saved evidence, so the verifier runs its stages and
    tool loop (each stage on its own thinking budget or effort) against a real evidence provider, and a model that
    caches must report cached tokens read back by the loop's later turns. The model is
    ``WEB_EVALS_LIVE_FACT_CHECK_MODEL``, default ``valar:zai-org/GLM-5.3``; the provider is the first of Nimble, Exa
    and Parallel whose key is set.

    Needs the model's key and one of ``NIMBLE_API_KEY``, ``EXA_API_KEY``, ``PARALLEL_API_KEY``. Cost: 3 verifier
    stages, a tool loop of up to 16 web calls, and 5 dimension calls: under $0.10 on GLM, plus the web calls."""
    provider = next((p for p in ("nimble", "exa", "parallel") if os.environ.get(WebRouterEvidence.key_env(p))), None)
    if provider is None:
        pytest.skip("no evidence key: set NIMBLE_API_KEY, EXA_API_KEY or PARALLEL_API_KEY")
    model = model_ref(os.environ.get("WEB_EVALS_LIVE_FACT_CHECK_MODEL") or VALAR_MODEL)
    judge = _configured(model)
    answers = tmp_path / "answers.jsonl"
    plain = AnswerRecord(
        id="plain", question="What is the capital of France?", answer="Paris is the capital of France [1].",
        citations=[{"url": SOURCE, "title": "Paris - Wikipedia"}],
    )  # fmt: skip
    answers.write_text(plain.model_dump_json(exclude_none=True) + "\n", encoding="utf-8")
    run = _web_evals("score", str(answers), "--model", model, "--evidence", provider, "--concurrency", "1")
    assert run.returncode == 0, f"score failed ({run.returncode}):\n{run.stderr}"
    [record] = [json.loads(line) for line in run.stdout.splitlines()]
    evidence = record["evidence"]
    assert evidence["error"] is None, evidence["error"]
    assert evidence["evidence_provider"] == provider
    assert evidence["web_calls"] > 0
    assert evidence["settings"]["thinking_control"] == judge.thinking_control
    assert [u["role"] for u in evidence["usage"]] and all(u["role"] == "verifier" for u in evidence["usage"])
    if client_for_model(model).takes_cache_points(model):
        # The tool loop sends its whole history every turn, marked for caching; a web call means a later turn, which
        # reads that prefix back. No cached tokens: the host ignored the marks (or refused them), so every turn of
        # every fact-check pays full input price.
        assert sum(u["cache_read_tokens"] for u in evidence["usage"]) > 0, evidence["usage"]
    assert record["evidence_reused_from"] is None
    _assert_judged(record, judge, verifier=model, not_applicable=frozenset({"schema_compliance"}))
    _assert_priced(record, reused=False)
    if not costs.missing_prices([], [provider], costs.Prices()):
        assert record["cost"]["web_calls_usd"] > 0, record["cost"]  # its web calls were priced, not free
