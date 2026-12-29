"""What a Claude Code run that its model's provider refused leaves in the answer's error: the provider's own words."""

from dataclasses import dataclass, field
from typing import Any

import pytest

from tests.harness_fakes import TIMEOUT_ERROR, init_event, noisy_lines, process_result, result_event
from webench.harness.answer import answer_line

NO_CREDIT = "Credit balance is too low"


@dataclass(frozen=True)
class Run:
    """A run of Claude Code whose last event is flagged as an error, unless ``last`` says otherwise. ``without``: what
    that event doesn't have at all."""

    error: str | None
    last: dict[str, Any]
    without: tuple[str, ...] = ()
    first: dict[str, Any] = field(default_factory=dict)
    ended: dict[str, Any] = field(default_factory=lambda: {"exit_code": 1})

    def stream(self) -> tuple[str, ...]:
        last = result_event(**{"is_error": True, **self.last})
        return noisy_lines(init_event(**self.first), {key: last[key] for key in last if key not in self.without})


@pytest.mark.parametrize(
    "run",
    [
        pytest.param(Run("is_error: Credit balance is too low", {"result": NO_CREDIT}), id="subtype success"),
        pytest.param(
            Run("is_error: Credit balance is too low", {"result": NO_CREDIT}, without=("subtype",)), id="no subtype"
        ),
        pytest.param(
            Run("is_error: Invalid API key", {"result": "Invalid API key"}, ended={"exit_code": 0}), id="exit code 0"
        ),
        pytest.param(Run("is_error: " + "a" * 298 + "z", {"result": "a" * 298 + "z"}), id="299 characters"),
        pytest.param(Run("is_error: " + "a" * 299 + "z", {"result": "a" * 299 + "z"}), id="300 characters"),
        pytest.param(Run("is_error: " + "a" * 299 + "y", {"result": "a" * 299 + "yz"}), id="301 characters"),
        pytest.param(Run("is_error", {"result": ""}), id="empty words"),
        pytest.param(Run("is_error", {"result": " \n\t "}), id="blank words"),
        pytest.param(Run("is_error", {}, without=("result",)), id="no words"),
        pytest.param(
            Run("error_max_turns", {"subtype": "error_max_turns", "result": NO_CREDIT}), id="too many turns, with words"
        ),
        pytest.param(
            Run("error_during_execution", {"subtype": "error_during_execution", "result": NO_CREDIT}),
            id="another error's subtype, with words",
        ),
        pytest.param(
            Run(TIMEOUT_ERROR, {"result": NO_CREDIT}, ended={"timed_out": True, "seconds": 600.0}),
            id="its time limit, with words",
        ),
        pytest.param(
            Run("isolation: was offered WebSearch", {"result": NO_CREDIT}, first={"tools": ["WebSearch"]}),
            id="a broken isolation, with words",
        ),
        pytest.param(
            Run(
                "server failed: nimble",
                {"result": NO_CREDIT},
                first={"tools": [], "mcp_servers": [{"name": "nimble", "status": "failed"}]},
            ),
            id="a server that failed, with words",
        ),
        pytest.param(
            Run("the CLI exited with exit code 1", {"is_error": False, "result": NO_CREDIT}),
            id="an exit code, not flagged",
        ),
        pytest.param(
            Run(None, {"is_error": False, "result": NO_CREDIT}, ended={"exit_code": 0}), id="an answer, not flagged"
        ),
    ],
)
def test_only_a_run_flagged_as_an_error_that_nothing_else_names_keeps_its_words(run: Run) -> None:
    line = answer_line("q1", "claude-code", "nimble", process_result(run.stream(), **run.ended), [], None)
    assert line.error == run.error
    assert line.ok is (run.error is None)
