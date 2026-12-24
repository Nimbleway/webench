"""``webench explain`` on webench's own run folders: its numbers are the paired report's, and ``check --rules`` leaves
an explanation of each pair."""

import json
from pathlib import Path

import pytest

from tests.fixtures import FakeClock, agent_config, agent_response, model_turn, response, verdict, web_call
from tests.harness_fakes import RULES_ROWS, TIMEOUT_ERROR, add_verdict, folder_of, server_config, store
from tests.test_costs_reconcile import run_folder
from tests.validation_fakes import data_sets
from webench import api
from webench.api.commands import board
from webench.api.explain import explain_pair
from webench.cli.commands import Commands
from webench.cli.settings import Check
from webench.errors import InvalidExplainInput
from webench.explain.report import explain
from webench.explain.run_folders import load_runs
from webench.harness.answer import REFUSED
from webench.harness.report import paired_report
from webench.harness.run import RunPair, load_run
from webench.models import AgentConfig, Prompt
from webench.validation.manifest import open_validation


def request(tool: str) -> str:
    return json.dumps({"tool": tool, "arguments": {}})


def harness_run(tmp_path: Path, name: str, server: str, *, web: float, seconds: float, score: float) -> Path:
    """Four questions: s1 and e1 judged, s2 stopped at its time limit, r1 not judged."""
    config = server_config(server)
    path = folder_of(tmp_path, name, config)
    steps = [
        model_turn(0.10, latency_s=seconds).model_copy(update={"turns": 4}),
        web_call(cost=web, served_by="acme", request=request("web_run")).model_copy(
            update={"effort": "high", "tries": 2}
        ),
        web_call(None, cost=0.0, served_by=None, request=request("research_status")),
        web_call(None, cost=0.0, served_by=None, request=request("fetch_raw")),
        web_call(None, cost=0.0, served_by=None, request=request("web_run"), error=REFUSED),
    ]
    answers = {row["id"]: agent_response(row["id"], config, steps=steps) for row in RULES_ROWS}
    answers["s2"] = agent_response("s2", config, steps=steps, status="vendor_error").model_copy(
        update={"error": TIMEOUT_ERROR}
    )
    store(path, *answers.values())
    for prompt_id in ("s1", "e1"):
        add_verdict(path, verdict(answers[prompt_id], coverage=score))
    return path


@pytest.fixture
def runs(tmp_path: Path) -> list[Path]:
    return [
        harness_run(tmp_path, "first", "nimble-mcp", web=0.04, seconds=20.0, score=6.0),
        harness_run(tmp_path, "later", "webrouter-mcp", web=0.01, seconds=30.0, score=9.0),
    ]


def test_a_harness_pairs_numbers_are_the_paired_reports(runs: list[Path]) -> None:
    first, later = (load_run(path) for path in runs)
    theirs = paired_report([first, later], [RunPair(first=first, later=later)])
    report = explain(load_runs(runs))
    changes = {comparison.measure: comparison.change for comparison in report.contrasts[0].comparisons}
    assert changes["quality"].mean_diff == pytest.approx(theirs.quality_vs_first["later"].mean_diff)
    assert changes["total_cost_usd"].mean_diff == pytest.approx(theirs.cost_vs_first["later"].mean_diff)
    for mine, summary in zip(report.arms, theirs.runs, strict=True):
        assert mine.arm == summary.run
        assert mine.totals["quality"] == pytest.approx(summary.quality)
        assert mine.totals["total_cost_usd"] == pytest.approx(summary.cost_usd)
        assert mine.totals["latency_p50_s"] == pytest.approx(summary.latency_p50_all_s)
        assert mine.totals["web_calls"] == pytest.approx(summary.web_calls_per_task)
    assert all(check.passed for check in report.checks)


def test_a_harness_answer_keeps_its_tools_providers_effort_retries_and_turns(runs: list[Path]) -> None:
    given = load_runs(runs)
    stopped = next(one for one in given.answers if one.question_id == "s2" and one.arm == "later")
    assert (stopped.status, stopped.scores, stopped.model_turns) == ("timeout", {"quality": 0.0}, 4)
    assert (stopped.setup, stopped.question_type) == ("claude-code/claude-sonnet-5-5", "search")
    work, poll, page, refused = stopped.calls
    assert (work.tool, work.provider, work.effort, work.provider_retries) == ("web_run", "acme", "high", 1)
    assert (poll.role, page.role, refused.status) == ("poll", "page", "refused")


def test_a_flagged_0_is_an_unknown_price_only_when_the_call_was_answered(tmp_path: Path) -> None:
    config = server_config("nimble-mcp")
    path = folder_of(tmp_path, "flagged", config)
    steps = [
        model_turn(0.10),
        *(
            web_call(cost=cost, request=request("map"), error=error).model_copy(update={"flagged": flagged})
            for cost, error, flagged in ((0.0, None, True), (0.0, REFUSED, True), (0.01, None, True), (0.0, None, None))
        ),
    ]
    store(path, agent_response("s1", config, steps=steps))
    other = folder_of(tmp_path, "other", server_config())
    (flagged,) = load_runs([other, path]).answers
    assert [made.zero_cost for made in flagged.calls] == ["unknown", None, None, None]
    assert all((made.start_s, made.issued_s, made.result_tokens) == (None, None, None) for made in flagged.calls)


def test_runs_that_cannot_be_compared_are_refused(tmp_path: Path, runs: list[Path]) -> None:
    other = folder_of(tmp_path, "other", server_config(), suite="another")
    with pytest.raises(InvalidExplainInput, match="different suites: another, fresh"):
        load_runs([runs[0], other])
    with pytest.raises(InvalidExplainInput, match="nothing to be compared with"):
        load_runs(runs[:1])
    with pytest.raises(InvalidExplainInput, match="no arm is called 'gone'"):
        load_runs(runs, reference="gone")
    same_name = harness_run(tmp_path / "elsewhere", "first", "webrouter-mcp", web=0.0, seconds=1.0, score=5.0)
    with pytest.raises(InvalidExplainInput, match="same arm"):
        load_runs([runs[0], same_name])


def test_a_validation_folder_compares_its_sides_and_keeps_its_models_as_setups(tmp_path: Path) -> None:
    configs: list[AgentConfig] = [
        agent_config(model, side) for side in ("base", "candidate") for model in ("claude-sonnet-5-5", "gpt-6.2-sol")
    ]
    _, suite = data_sets(tmp_path / "data", RULES_ROWS)
    folder = open_validation(
        tmp_path / "stage",
        suite,
        prompts=[Prompt.model_validate(row) for row in RULES_ROWS],
        configs=configs,
        requirements=[],
        versions={"webench": "0.1.0"},
        clock=FakeClock(),
    )
    store(folder.root, *(agent_response(row["id"], config) for config in configs for row in RULES_ROWS))
    report = explain(load_runs([folder.root]))
    contrast = report.contrasts[0]
    assert (contrast.contrast.later, contrast.contrast.reference, contrast.pairs) == ("candidate", "base", 8)
    assert contrast.cost is not None
    assert [part.choice.provider for part in contrast.cost.web_parts if part.choice] == ["parallel"]
    assert next(arm for arm in report.arms if arm.arm == "base").overhead.model_turns == 2


def test_check_rules_writes_each_pairs_explanation_to_the_later_run(
    tmp_path: Path, runs: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "harness_rules.toml").write_text(
        '[[rule_set]]\nname = "report-only"\ndescription = "no gate"\n'
        'rules = [{ kind = "answered_share", min = 0.0 }]\n'
    )
    assert Commands(api, tmp_path, {}).check(Check(rules="report-only", run=runs)) == 0
    written = runs[1] / "explain-vs-first.md"
    assert f"wrote {written}" in capsys.readouterr().out
    assert "later vs first" in written.read_text()
    assert json.loads(written.with_suffix(".json").read_text())["schema_version"] == 1
    assert not list(runs[0].glob("explain*"))


def test_a_pair_with_no_question_in_common_is_left_unexplained(tmp_path: Path) -> None:
    first = folder_of(tmp_path, "first", server_config("nimble-mcp"))
    later = folder_of(tmp_path, "later", server_config())
    assert explain_pair(first, later, None) == []


def test_a_vendor_run_compares_its_configs_with_the_tier_as_the_effort(tmp_path: Path) -> None:
    exa, parallel = "exa.research@high", "parallel.research@low"
    answers = [
        response("q1", exa, vendor_s=9.0, cost=0.05),
        response("q1", parallel, vendor_s=2.0, cost=0.01),
        response("q2", exa, vendor_s=9.0, cost=0.05),
        response("q2", parallel, status="vendor_error", cost=0.0),
        response("q3", exa, status="our_error"),
    ]
    folder = run_folder(tmp_path, [exa, parallel], answers)
    given = load_runs([folder.root], reference=exa)
    contrast = explain(given).contrasts[0]
    assert (contrast.contrast.later, contrast.contrast.reference, contrast.pairs) == (parallel, exa, 2)
    assert contrast.cost is not None
    assert contrast.cost.web_change_usd == pytest.approx(-0.04)
    assert contrast.cost.left_out == 1, "a failed vendor call stores no step, so its cost is unknown"
    called = {(call.provider, call.method, call.effort, call.status) for one in given.answers for call in one.calls}
    assert called == {
        ("exa", "research", "high", "ok"),
        ("parallel", "research", "low", "ok"),
        ("parallel", "research", "low", "error"),
    }
    assert given.manifest.exclusions[0].count == 1


def test_a_board_explains_each_vendors_higher_tiers_against_its_lowest(tmp_path: Path) -> None:
    names = ["exa.research@high", "exa.research@low", "exa.research@medium", "parallel.research@low"]
    folder = run_folder(tmp_path, names, [response(q, name, cost=0.01) for q in ("q1", "q2") for name in names])
    run = json.loads(folder.manifest.read_text())
    medium = next(c for c in run["vendor_configs"].values() if c["name"] == "exa.research@medium")
    medium["name"] += ".reader"
    folder.manifest.write_text(json.dumps(run))
    out = board(folder.root)
    assert (out.explained.files, out.explained.skipped) == ([tmp_path / "explain.json", tmp_path / "explain.md"], None)
    contrasts = json.loads((tmp_path / "explain.json").read_text())["manifest"]["contrasts"]
    assert [(c["later"], c["reference"], c["varies"]) for c in contrasts] == [
        ("exa.research@medium.reader", "exa.research@low", None),
        ("exa.research@high", "exa.research@low", "the effort tier"),
    ]


def test_a_board_with_one_config_says_why_it_has_no_explanation(tmp_path: Path) -> None:
    folder = run_folder(tmp_path, ["exa.research@low"], [response("q1", "exa.research@low")])
    out = board(folder.root)
    assert out.board_json.exists() and out.explained.files == []
    assert out.explained.skipped is not None and "nothing to be compared with" in out.explained.skipped


def test_logged_starts_and_result_sizes_become_the_time_and_token_tables(tmp_path: Path) -> None:
    roots = []
    for name, server, chars in (("first", "nimble-mcp", 400), ("later", "webrouter-mcp", 1200)):
        config = server_config(server)
        call = web_call(cost=0.01, request=request("web_run"))
        steps = [
            model_turn(0.10, latency_s=5.0),
            call.model_copy(update={"result_chars": chars, "markup_chars": 0, "start_s": 1.0}),
        ]
        roots.append(folder_of(tmp_path, name, config))
        store(roots[-1], *(agent_response(row["id"], config, steps=steps) for row in RULES_ROWS))
    given = load_runs(roots)
    report = explain(given)
    assert report.contrasts[0].time is not None
    counted = {arm.arm: arm.new_tokens.search for arm in report.arms if arm.new_tokens is not None}
    assert counted == {"first": 100, "later": 300}
    assert "characters divided by 4" in given.manifest.limits[0]
