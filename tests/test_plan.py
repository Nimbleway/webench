"""The plan: which vendor calls still need running."""

from pathlib import Path

import pytest

from tests.fixtures import WRITER, config, prompts, response
from tests.runner_fakes import MemoryRawIndex, MemorySink, run_paths
from webench.errors import UnknownVendorConfig
from webench.hashing import vendor_config_hash
from webench.runner.plan import Selection, planned_calls


def test_answer_cut_off_by_max_tokens_is_retried_only_on_request(tmp_path: Path) -> None:
    """A blank answer cut off on max_tokens (ours/empty at the answer writer) fails the same way until the config
    changes: a resume doesn't pay for it again; --retry-failed does. Another our_error at the answer writer is
    re-planned as usual."""
    paths, a = run_paths(tmp_path), config("exa.search@high")
    sink = MemorySink()
    cut_off = response("q1", a.name, status="our_error", error_kind="empty")
    other = response("q2", a.name, status="our_error", error_kind="rejected")
    sink.responses = [r.model_copy(update={"failed_step": "answer_writer"}) for r in (cut_off, other)]
    ps, raw = prompts(2), MemoryRawIndex(sink)

    p = planned_calls(
        paths,
        ps,
        finals=sink.finals(),
        selection=Selection(tool="search"),
        configs=[a],
        raw_index=raw,
        answer_writer=WRITER,
    )
    assert [(c.prompt.id, c.reason) for c in p.calls] == [("q2", "our_error")]
    assert p.already_final == 1

    p = planned_calls(
        paths,
        ps,
        finals=sink.finals(),
        selection=Selection(tool="search", retry_failed=True),
        configs=[a],
        raw_index=raw,
        answer_writer=WRITER,
    )
    assert [(c.prompt.id, c.reason) for c in p.calls] == [("q1", "retry_failed"), ("q2", "our_error")]


def test_plan_reasons(tmp_path: Path) -> None:
    paths, a = run_paths(tmp_path), config("exa.search@high")
    h = vendor_config_hash(a, WRITER)
    sink = MemorySink()
    sink.responses = [
        response("q2", a.name, status="pending"),
        response("q3", a.name, status="our_error"),
        response("q4", a.name, status="vendor_error", error_kind="target"),
        response("q5", a.name),
    ]
    ps, raw = prompts(5), MemoryRawIndex(sink)

    p = planned_calls(
        paths,
        ps,
        finals=sink.finals(),
        selection=Selection(tool="search"),
        configs=[a],
        raw_index=raw,
        answer_writer=WRITER,
    )
    assert [(c.prompt.id, c.reason) for c in p.calls] == [("q1", "new"), ("q2", "pending"), ("q3", "our_error")]
    assert {c.config_hash for c in p.calls} == {h}
    assert p.already_final == 2
    assert all(c.saved_results is None for c in p.calls)

    retry = Selection(tool="search", retry_failed=True)
    p = planned_calls(
        paths, ps, finals=sink.finals(), selection=retry, configs=[a], raw_index=raw, answer_writer=WRITER
    )
    assert [(c.prompt.id, c.reason) for c in p.calls][-1] == ("q4", "retry_failed")
    assert len(p.calls) == 4
    assert p.already_final == 1

    with pytest.raises(UnknownVendorConfig):
        unknown = Selection(tool="search", vendor_configs=["nope.search@high"])
        planned_calls(
            paths, ps, finals=sink.finals(), selection=unknown, configs=[a], raw_index=raw, answer_writer=WRITER
        )
