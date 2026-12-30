"""The validation report, and the gate on it."""

from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import SCORER, T0, FakeClock, agent_config, agent_response, model_turn, prompt, verdict, web_call
from webench.hashing import agent_config_hash
from webench.models import AgentConfig, Prompt, Response, Verdict
from webench.scoring.policy import EvidencePolicy
from webench.store import RunFolder, append_jsonl, atomic_write
from webench.validation.gate import gate
from webench.validation.manifest import ValidationManifest
from webench.validation.replay import logged_calls
from webench.validation.report import ValidationReport, build_report, write_report
from webench.validation.thresholds import Thresholds

BASE, CANDIDATE = agent_config(side="base"), agent_config(side="candidate")
SOL = agent_config("gpt-6.1-sol", "base", budget_usd=0.083), agent_config("gpt-6.1-sol", "candidate", budget_usd=0.083)
PROMPTS = [prompt("q1"), prompt("q2"), prompt("q3", "search"), prompt("q4", "search")]  # all four in a pilot
Part = tuple[list[Response], list[Verdict]]


def answers(config: AgentConfig, score: float | None = 7.0, ids: str = "q1 q2 q3 q4", **call: Any) -> Part:
    """An ok answer per id, each with one web call logged under the config's own router and release unless ``call``
    says otherwise, all scored ``score`` (0-10; None leaves them unscored)."""
    call = {"router": f"{config.router} {config.release}", **call}
    made = [agent_response(i, config, steps=[model_turn(0.01), web_call(cost=0.02, **call)]) for i in ids.split()]
    return made, [] if score is None else [verdict(r, coverage=score) for r in made]


def failed(config: AgentConfig, prompt_id: str, status: str) -> Part:
    return [agent_response(prompt_id, config, steps=[], status=status)], []  # type: ignore[arg-type]


def report(
    tmp_path: Path,
    *parts: Part,
    configs: tuple[AgentConfig, ...] = (BASE, CANDIDATE),
    prompts: list[Prompt] = PROMPTS,
    **kwargs: Any,
) -> ValidationReport:
    folder = RunFolder(tmp_path)
    by_hash = {agent_config_hash(config): config for config in configs}
    manifest = ValidationManifest(
        run_hash="0" * 16, suite="fresh", files=[], agent_configs=by_hash, requirements=[], versions={}, created_at=T0
    )
    atomic_write(folder.validation, manifest.model_dump_json().encode())
    folder.prompts.write_text("".join(p.model_dump_json(by_alias=True) + "\n" for p in prompts))
    folder.verdicts(SCORER).parent.mkdir(exist_ok=True)
    for responses, verdicts in parts:
        for record in [*responses, *verdicts]:
            append_jsonl(folder.verdicts(SCORER) if isinstance(record, Verdict) else folder.responses, record)
    judged = kwargs.get("scorer_version", SCORER) is not None
    defaults = {"stage": "half", "scorer_version": SCORER, "evidence": EvidencePolicy() if judged else None}
    return build_report(folder, **{**defaults, "clock": FakeClock(), **kwargs})


def test_schema_one_report_without_net_latency_loads(tmp_path: Path) -> None:
    payload = report(tmp_path, answers(BASE), answers(CANDIDATE)).model_dump()
    for side in ("base", "candidate"):
        del payload["models"][0][side]["latency_net"]

    model = ValidationReport.model_validate(payload).models[0]
    assert model.base.latency_net is None and model.candidate.latency_net is None
    assert model.base.latency is not None and model.candidate.latency is not None


def test_the_report_has_each_model_both_sides_and_the_pooled_difference(tmp_path: Path) -> None:
    parts = [answers(BASE), answers(CANDIDATE, 8.0), answers(SOL[0]), answers(SOL[1], 8.0)]
    made = report(tmp_path, *parts, configs=(BASE, CANDIDATE, *SOL), stage="pilot")
    assert (made.stage, made.suite, made.scorer_version, made.questions, made.resamples) == (
        "pilot",
        "fresh",
        SCORER,
        4,
        4000,
    )
    assert [m.model for m in made.models] == ["claude-sonnet-5-5", "gpt-6.1-sol"]
    sonnet = made.models[0]
    assert (sonnet.base_config, sonnet.candidate_config) == (BASE, CANDIDATE)
    assert sonnet.candidate.cost_per_question_usd == pytest.approx(0.03)
    assert sonnet.diff is not None and (sonnet.diff.n, sonnet.diff.mean_diff) == pytest.approx((4, 0.1))
    assert made.pooled is not None and (made.pooled.n, made.pooled.mean_diff) == pytest.approx((8, 0.1))
    assert (made.n_scored, made.n_unscored, made.self_judged) == (16, 0, 0)
    assert made.created_at == T0 + timedelta(seconds=1)  # the clock it was given


def test_the_stage_picks_the_questions_and_pick_questions_never_count(tmp_path: Path) -> None:
    six = [prompt("p1", split="pick"), *(prompt(f"q{i}") for i in range(1, 7))]
    ids = " ".join(p.id for p in six)
    folder_parts = (answers(BASE, ids=ids), answers(CANDIDATE, 8.0, ids=ids))
    pilot = report(tmp_path / "pilot", *folder_parts, prompts=six, stage="pilot")
    assert (pilot.questions, pilot.models[0].base.n_asked, pilot.pooled and pilot.pooled.n) == (2, 2, 2)
    assert report(tmp_path / "half", *folder_parts, prompts=six).questions == 6


def test_no_scorer_version_is_a_report_without_quality_even_with_verdicts(tmp_path: Path) -> None:
    made = report(tmp_path, answers(BASE), answers(CANDIDATE, 8.0), scorer_version=None)
    assert (made.scorer_version, made.evidence, made.pooled, made.models[0].diff) == (None, None, None, None)
    assert (made.n_scored, made.n_unscored) == (0, 8)


def test_only_the_agent_configs_asked_for_are_reported(tmp_path: Path) -> None:
    """A folder keeps every agent config it was ever run with: an earlier candidate must not join this report, and
    without the filter two candidates leave the model unpaired."""
    earlier = agent_config(side="candidate", webrouter="git:earlier")
    parts = [answers(BASE), answers(CANDIDATE, 8.0), answers(earlier, 2.0)]
    asked = [agent_config_hash(BASE), agent_config_hash(CANDIDATE)]
    (model,) = report(tmp_path, *parts, configs=(BASE, CANDIDATE, earlier), config_hashes=asked).models
    assert model.candidate_config == CANDIDATE and model.diff is not None and model.diff.mean_diff == pytest.approx(0.1)
    assert report(tmp_path, configs=(BASE, CANDIDATE, earlier)).models == []


def test_the_report_records_the_evidence_policy(tmp_path: Path) -> None:
    policy = EvidencePolicy(exclude=("exa",))
    assert report(tmp_path, answers(BASE), answers(CANDIDATE), evidence=policy).evidence == policy


def self_judged() -> Part:
    made, verdicts = answers(BASE, served_by="search:exa")
    return made, [verdicts[0].model_copy(update={"evidence_vendor": "exa"}), *verdicts[1:]]


SMOKE = EvidencePolicy(allow_own=True)
ROUTED = "claude-sonnet-5-5@candidate: 4 calls were routed by data-driven 0.1.3, not data-driven 0.2.0"
GATE_CASES: dict[str, tuple[Callable[[], list[Part]], dict[str, Any], list[str]]] = {
    "a good run passes": (lambda: [answers(BASE), answers(CANDIDATE, 8.0)], {}, []),
    "a small drop passes the pilot": (lambda: [answers(BASE), answers(CANDIDATE, 6.8)], {"stage": "pilot"}, []),
    "a clear drop stops the pilot": (
        lambda: [answers(BASE), answers(CANDIDATE, 6.0)],
        {"stage": "pilot"},
        ["pilot: candidate minus base is -10.0 points over 4 pairs, under -5.0"],
    ),
    "a clear drop past the pilot fails": (
        lambda: [answers(BASE), answers(CANDIDATE, 6.0)],
        {},
        ["half: candidate minus base is -10.0 points (95% interval -10.0 to -10.0) over 4 pairs, wholly below 0"],
    ),
    "a drop the interval doesn't show past the pilot passes": (
        lambda: [answers(BASE), answers(CANDIDATE, 8.0, "q1 q2"), answers(CANDIDATE, 6.0, "q3 q4")],
        {},
        [],
    ),
    "a failed answer": (
        lambda: [answers(BASE), answers(CANDIDATE, 8.0, "q1 q2 q3"), failed(CANDIDATE, "q4", "vendor_error")],
        {},
        [
            "claude-sonnet-5-5@candidate: 75% answered, under 95%",
            "claude-sonnet-5-5@candidate: 75% of its questions judged, under 95%",
        ],
    ),
    "a lost answer": (
        lambda: [answers(BASE), answers(CANDIDATE, 8.0, "q1 q2 q3"), failed(CANDIDATE, "q4", "our_error")],
        {},
        [
            "claude-sonnet-5-5@candidate: 75% answered, under 95%",
            "claude-sonnet-5-5@candidate: 75% of its questions judged, under 95%",
        ],
    ),
    "an unjudged answer": (
        lambda: [answers(BASE), answers(CANDIDATE, 8.0, "q1 q2 q3"), answers(CANDIDATE, None, "q4")],
        {},
        ["claude-sonnet-5-5@candidate: 75% of its questions judged, under 95%"],
    ),
    "questions never asked count against the rate": (
        lambda: [answers(BASE, ids="q1"), answers(CANDIDATE, ids="q1")],
        {},
        [
            f"claude-sonnet-5-5@{side}: 25% {what}, under 95%"
            for side in ("base", "candidate")
            for what in ("answered", "of its questions judged")
        ],
    ),
    "a side asked nothing": (lambda: [answers(BASE)], {}, ["claude-sonnet-5-5@candidate: no question was asked of it"]),
    "nothing judged on both sides fails the pilot": (
        lambda: [answers(BASE), answers(CANDIDATE, None)],
        {"stage": "pilot", "thresholds": Thresholds(min_judged=0.0)},
        ["pilot: no question was judged on both sides"],
    ),
    "a call routed by another release": (
        lambda: [answers(BASE), answers(CANDIDATE, 8.0, router="data-driven 0.1.3")],
        {},
        [ROUTED],
    ),
    "calls that name no router pass unless none does": (
        lambda: [answers(BASE), answers(CANDIDATE, 8.0, "q1 q2"), answers(CANDIDATE, 8.0, "q3 q4", router=None)],
        {},
        [],
    ),
    "no call names its router": (
        lambda: [answers(BASE), answers(CANDIDATE, 8.0, router=None)],
        {},
        ["claude-sonnet-5-5@candidate: none of its 4 calls named the router that chose"],
    ),
    "a self-judged answer": (
        lambda: [self_judged(), answers(CANDIDATE, 8.0)],
        {},
        ["1 answer was fact-checked by a vendor it was written from"],
    ),
    "own evidence is a smoke run": (
        lambda: [answers(BASE), answers(CANDIDATE, 8.0)],
        {"evidence": SMOKE},
        ["judged with --own-evidence, so not independently: a smoke run, never a gated result"],
    ),
    "no model to compare": (
        lambda: [answers(BASE), answers(CANDIDATE)],
        {"configs": (BASE, CANDIDATE, agent_config(side="candidate", webrouter="git:earlier"))},
        ["no model has one agent config on each side to compare"],
    ),
}


@pytest.mark.parametrize(("parts", "options", "failures"), GATE_CASES.values(), ids=GATE_CASES)
def test_the_gate(
    tmp_path: Path, parts: Callable[[], list[Part]], options: dict[str, Any], failures: list[str]
) -> None:
    options = dict(options)
    thresholds = options.pop("thresholds", Thresholds())
    made = report(tmp_path, *parts(), **options)
    assert gate(made, thresholds).failures == failures and gate(made, thresholds).passed == (not failures)


def test_the_result_counts_the_answers_that_reached_a_limit_and_says_when_they_are_many(tmp_path: Path) -> None:
    loose, tight = (
        report(tmp_path / "a", answers(BASE), answers(CANDIDATE)),
        CANDIDATE.model_copy(update={"max_calls": 1}),
    )
    assert (
        "over 4 pairs; 0 of 4 base answers and 0 of 4 candidate answers reached a limit; the web cost"
        in gate(loose, Thresholds()).result
    )
    stopped = report(tmp_path / "b", answers(BASE), answers(tight), configs=(BASE, tight))
    assert (
        "0 of 4 base answers and 4 of 4 candidate answers (calls 4) reached a limit, more than 2%: "
        "the limits may have shaped it;"
    ) in gate(stopped, Thresholds()).result


def test_the_result_gives_the_web_cost_of_an_answer_on_each_side_and_fails_nothing_on_it(tmp_path: Path) -> None:
    dear = [r.model_copy(update={"steps": [*r.steps, web_call(cost=0.50)]}) for r in answers(CANDIDATE, ids="q3 q4")[0]]
    unpriced = [
        r.model_copy(update={"steps": [*r.steps, web_call(cost=None)]}) for r in answers(CANDIDATE, ids="q1 q2")[0]
    ]
    made = report(tmp_path, answers(BASE), ([*unpriced, *dear], [verdict(r, coverage=7.0) for r in [*unpriced, *dear]]))
    assert made.web_cost is not None
    assert (made.web_cost.base_usd, made.web_cost.candidate_usd) == pytest.approx((0.02, 0.27))
    found = gate(made, Thresholds())
    assert "$0.0200 an answer on base and $0.2700 on candidate, +$0.2500 (95% interval " in found.result
    assert "over 4 pairs, 2 calls without a price left out" in found.result
    assert not any("web" in failure for failure in found.failures)


def test_the_result_names_a_setting_the_servers_were_given(tmp_path: Path) -> None:
    on = {"server_settings": (("WEB_ROUTER_MCP_ROUTER", "data-driven"),), "tool_source": "mcp"}
    base, candidate = BASE.model_copy(update=on), CANDIDATE.model_copy(update=on)
    made = report(tmp_path, answers(base), answers(candidate), configs=(base, candidate))
    assert "ran with WEB_ROUTER_MCP_ROUTER=data-driven, not as installed" in gate(made, Thresholds()).result


def test_replay_uses_the_builds_in_the_completed_report_after_switching_back(tmp_path: Path) -> None:
    other = CANDIDATE.model_copy(update={"webrouter": "built:other"})
    current = {agent_config_hash(BASE), agent_config_hash(CANDIDATE)}
    selected = report(
        tmp_path,
        answers(BASE, request="base"),
        answers(CANDIDATE, request="current"),
        answers(other, request="older"),
        configs=(BASE, CANDIDATE, other),
        config_hashes=current,
    )
    folder = RunFolder(tmp_path)
    write_report(folder, selected)
    assert {c.request for c in logged_calls(folder)} == {"base", "current"}
