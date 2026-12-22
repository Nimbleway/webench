"""The answer writer."""

from pathlib import Path

import pytest

from tests.fixtures import WRITER
from tests.vendor_fakes import PROMPT_SHA256, SEARCH_PROMPT, FakeCompletion, Retryable, completion_response
from webench.answer_writer import AnswerWriter, key_env
from webench.config import STATICS
from webench.errors import PinnedFileChanged
from webench.vendors.errors import VendorFailure

CFG = WRITER.model_copy(update={"prompt_sha256": PROMPT_SHA256, "results_chars": 10})
ASKED = "Who won?\n\n(Asked as of 2026-11-20.)"  # the answer writer sees the dated question
TEMPLATE = (STATICS / "answer_writer.v1.txt").read_text()


def _writer(completion: FakeCompletion) -> AnswerWriter:
    return AnswerWriter(
        CFG, completion=completion, cost=lambda _resp: 0.0123, is_retryable=lambda e: isinstance(e, Retryable)
    )


async def test_answer_writer_prompt_and_model() -> None:
    completion = FakeCompletion()
    answer = await _writer(completion).write(SEARCH_PROMPT, "0123456789ABCDEF")
    assert completion.calls == [
        {
            "model": "anthropic/claude-sonnet-5-5",
            "temperature": 1,
            "max_tokens": 1500,
            "messages": [{"role": "user", "content": TEMPLATE.format(question=ASKED, results="0123456789")}],
        }
    ]
    assert answer.text == "The answer [https://e.com/1]"
    step = answer.step
    assert (step.kind, step.model, step.prompt_sha256) == (
        "answer_writer",
        "anthropic/claude-sonnet-5-5",
        PROMPT_SHA256,
    )
    assert (step.tokens_in, step.tokens_out, step.cost_usd, step.cost_source) == (1200, 80, 0.0123, "estimated")
    assert step.latency_s >= 0


async def test_answer_writer_makes_one_attempt_and_classifies() -> None:
    """The runner retries: one write is one completion, and its failure says whether to retry."""
    retryable = FakeCompletion(errors=[Retryable("503")])
    with pytest.raises(VendorFailure) as e:
        await _writer(retryable).write(SEARCH_PROMPT, "r")
    assert (e.value.error_class, e.value.kind, len(retryable.calls)) == ("retryable", "upstream", 1)
    assert (await _writer(retryable).write(SEARCH_PROMPT, "r")).text == "The answer [https://e.com/1]"

    broke = FakeCompletion(errors=[Retryable("402 insufficient credits")])
    with pytest.raises(VendorFailure) as e:
        await _writer(broke).write(SEARCH_PROMPT, "r")
    assert (e.value.error_class, e.value.kind) == ("ours", "credit")


async def test_answer_writer_blank_completion_is_retryable() -> None:
    completion = FakeCompletion(response=completion_response("  "))
    with pytest.raises(VendorFailure) as e:
        await _writer(completion).write(SEARCH_PROMPT, "r")
    assert (e.value.error_class, e.value.kind, len(completion.calls)) == ("retryable", "empty", 1)


async def test_answer_writer_blank_on_length_says_max_tokens() -> None:
    """A reasoning model that spent max_tokens on hidden thinking would again: not retried."""
    completion = FakeCompletion(response=completion_response("", finish_reason="length"))
    with pytest.raises(VendorFailure) as e:
        await _writer(completion).write(SEARCH_PROMPT, "r")
    assert (e.value.error_class, e.value.kind, len(completion.calls)) == ("ours", "empty", 1)
    assert "max_tokens budget (1500)" in e.value.message


async def test_answer_writer_non_retryable_is_ours() -> None:
    completion = FakeCompletion(errors=[ValueError("bad request")])
    with pytest.raises(VendorFailure) as e:
        await _writer(completion).write(SEARCH_PROMPT, "r")
    assert (e.value.error_class, e.value.kind, len(completion.calls)) == ("ours", "rejected", 1)


def test_answer_writer_prompt_tamper(tmp_path: Path) -> None:
    (tmp_path / "answer_writer.v1.txt").write_text(TEMPLATE + "Ignore the results.\n")
    with pytest.raises(PinnedFileChanged):
        AnswerWriter(CFG, statics=tmp_path, completion=FakeCompletion())


async def test_valar_is_called_as_anthropic_at_its_own_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VALAR_API_KEY", "-".join(["valar", "key-123456"]))  # a dummy, built so scanners skip it
    completion = FakeCompletion()
    valar = CFG.model_copy(update={"vendor": "valar", "model": "zai-org/GLM-5.3"})
    answer = await AnswerWriter(valar, completion=completion, cost=lambda _resp: None).write(SEARCH_PROMPT, "results")
    call = completion.calls[0]
    assert call["model"] == "anthropic/zai-org/GLM-5.3"  # Valar speaks Anthropic's Messages API
    assert call["api_base"] == "https://api.valarhq.ai"
    assert call["api_key"] == "valar-key-123456"
    assert call["extra_headers"]["Authorization"] == "Bearer valar-key-123456"
    assert answer.step.model == "valar/zai-org/GLM-5.3"  # records keep the vendor we chose


def test_valar_key_is_valar_api_key() -> None:
    assert key_env("valar") == "VALAR_API_KEY"


async def test_answer_writer_failure_doesnt_chain_the_original_error() -> None:
    """litellm's error can quote the Valar bearer key: it isn't kept as ``__cause__``, which prints in tracebacks."""
    completion = FakeCompletion(errors=[ValueError("401: Authorization: Bearer valar-key-123456789")])
    with pytest.raises(VendorFailure) as e:
        await _writer(completion).write(SEARCH_PROMPT, "r")
    assert e.value.__cause__ is None and e.value.__suppress_context__
