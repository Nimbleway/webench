"""Declarations: models, constants and the statics file."""

import hashlib

import pytest
from pydantic import ValidationError

from tests.fixtures import WRITER
from tests.vendor_fakes import EXA_HIGH, PROMPT_SHA256, ctx
from webench.answer_writer import WrittenAnswer
from webench.config import DIRECT_SEARCH, STATICS, VendorConfig
from webench.datasets import PromptFile
from webench.errors import DuplicatePrompt, InvalidVendorConfigs, PinnedFileChanged, PromptWithoutSplit, WebenchError
from webench.models import Step
from webench.tools import ResponseDraft, build_tools
from webench.vendors import SearchResult, VendorOutput
from webench.vendors.direct import REQUESTS
from webench.vendors.errors import VendorFailure

READER_PROMPT = (
    "Answer the question using only the search results below. Be concise and specific, and cite the URLs you\n"
)
READER_PROMPT += """rely on. If the results don't contain the answer, say what is missing rather than guessing.

Question: {question}

Search results:
{results}"""


def test_statics_prompt_is_the_reader_prompt() -> None:
    raw = (STATICS / "answer_writer.v1.txt").read_bytes()
    assert raw.decode().rstrip("\n") == READER_PROMPT
    assert hashlib.sha256(raw).hexdigest() == PROMPT_SHA256


def test_answer_writer_defaults() -> None:
    assert (WRITER.max_tokens, WRITER.results_chars) == (1500, 30000)
    with pytest.raises(ValidationError):  # no default temperature: a model may refuse any one value
        WRITER.model_validate(WRITER.model_dump(exclude={"temperature"}))
    with pytest.raises(ValidationError):
        WRITER.model_validate({**WRITER.model_dump(), "top_p": 1})


def test_vendor_config_shape() -> None:
    assert EXA_HIGH.timeout_s is None
    with pytest.raises(ValidationError):
        VendorConfig.model_validate({"vendor": "exa", "tool": "extract", "tier": "high"})
    with pytest.raises(ValidationError):
        VendorConfig.model_validate({"vendor": "exa", "tool": "search", "tier": "max"})
    with pytest.raises(ValidationError):
        VendorConfig.model_validate({"vendor": "exa", "tool": "search", "tier": "low", "name": "x"})
    with pytest.raises(ValidationError):
        EXA_HIGH.vendor = "you"  # type: ignore[misc]


def test_vendor_output_defaults() -> None:
    out = VendorOutput(vendor="exa", tool="search", latency_s=0.1)
    assert (out.results, out.response, out.citations, out.raw, out.cost_usd, out.cost_source, out.request_id) == (
        [],
        None,
        [],
        None,
        None,
        None,
        None,
    )
    assert SearchResult(title="t", url="u", content="c").content == "c"


def test_response_draft_and_written_answer() -> None:
    step = Step(kind="answer_writer", latency_s=1.0)
    assert WrittenAnswer(text="a", step=step).step.kind == "answer_writer"
    assert ResponseDraft(text="a", citations=["u"], steps=[step]).citations == ["u"]


def test_suite_file_adds_tools() -> None:
    f = PromptFile(path="webrouter-v2/scale_r21.questions.jsonl", sha256="a" * 64, tools=["research"])
    assert f.tools == ["research"]


def test_vendor_failure_holds_its_fields() -> None:
    f = VendorFailure("retryable", "rate_limit", status_code=429, retry_after=3.0, message="slow down")
    assert (f.error_class, f.kind, f.status_code, f.retry_after, f.message) == (
        "retryable",
        "rate_limit",
        429,
        3.0,
        "slow down",
    )
    assert isinstance(f, WebenchError)


@pytest.mark.parametrize("exc", [InvalidVendorConfigs, PinnedFileChanged, DuplicatePrompt, PromptWithoutSplit])
def test_errors_are_webench_errors(exc: type[Exception]) -> None:
    assert issubclass(exc, WebenchError)


def test_constants() -> None:
    assert frozenset({"firecrawl", "jina", "brightdata", "oxylabs"}) == DIRECT_SEARCH
    assert set(REQUESTS) == set(DIRECT_SEARCH)  # a request builder for every direct vendor
    tools = build_tools(ctx())
    assert sorted(tools) == ["research", "search"]
    assert tools["search"].name == "search" and tools["research"].name == "research"
