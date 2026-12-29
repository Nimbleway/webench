"""``webench try <experiment.toml>`` up to the paid run: what it takes, what it prints, and what stops it."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from tests.harness_fakes import fake_version
from tests.trial_asking_fakes import Asker, change, numbered, rows, write_experiment
from tests.trial_command_fakes import (
    ALL_KEYS,
    FETCH_RAW,
    SEARCH,
    SERVED,
    WEB_RUN,
    Assistant,
    Before,
    Builds,
    Served,
    Server,
    TrialApi,
    amounts,
    counts,
    everything_in,
    keys_without,
    lacks_shares,
    run_try,
    trial_project,
    try_command,
)
from tests.trial_fakes import OPUS, SONNET
from webench.trial.estimate import price_trial
from webench.trial.plan import plan_trial

FILE = "trials/speed-up.toml"
RUNS = ("--run", "runs/agent/today", "--run", "runs/agent/faster")
INPUT = ("--input", "benchmark")


@pytest.mark.parametrize(
    ("named", "taken", "refused"),
    [
        pytest.param(
            "--input",
            [(FILE,), RUNS, INPUT],
            [(), (FILE, *RUNS), (FILE, *INPUT), (*RUNS, *INPUT), (FILE, *RUNS, *INPUT)],
            id="exactly one of the three",
        ),
        pytest.param("--dry-run", [(FILE, "--dry-run")], [(*RUNS, "--dry-run"), (*INPUT, "--dry-run")], id="--dry-run"),
        pytest.param(
            "--skip-provider-check",
            [(FILE, "--skip-provider-check"), (FILE, "--dry-run", "--skip-provider-check")],
            [(*RUNS, "--skip-provider-check"), (*INPUT, "--skip-provider-check")],
            id="--skip-provider-check",
        ),
        pytest.param(
            "--rule",
            [(*RUNS, "--rule", "strict.toml"), (*INPUT, "--rule", "strict.toml")],
            [(FILE, "--rule", "strict.toml"), (FILE, "--rule", "change_rule.toml")],
            id="--rule, the default one too",
        ),
        pytest.param(
            "--reference", [(*RUNS, "--reference", "today")], [(FILE, "--reference", "today")], id="--reference"
        ),
        pytest.param(
            "--scorer-version",
            [(*RUNS, "--scorer-version", "v1")],
            [(FILE, "--scorer-version", "v1")],
            id="--scorer-version",
        ),
    ],
)
def test_it_reads_a_trials_file_or_runs_or_an_input_and_refuses_the_flags_of_the_others(
    named: str, taken: Sequence[Sequence[str]], refused: Sequence[Sequence[str]]
) -> None:
    assert taken
    for args in taken:
        command = try_command(*args)
        given = (command.experiment is not None, command.run is not None, command.input is not None)
        assert given == (args[0] == FILE, args[0] == "--run", args[0] == "--input")
    assert refused
    for args in refused:
        with pytest.raises(ValidationError, match=named):
            try_command(*args)


FAR_ABOVE, FAR_BELOW = {"latency_s": -0.5}, {"latency_s": -0.001}
KINDS = [
    *rows("s1", "s2", "s3", "s4", "s5"),
    *rows("e1", "e2", tool="extract"),
    *rows("picked", split="pick"),
    *rows("r1", "r2", "r3", tool="research"),
]


@pytest.mark.parametrize(
    ("gain", "max_usd", "begun"),
    [
        pytest.param({"latency_s": -0.35}, 12.5, False, id="worth starting"),
        pytest.param(FAR_BELOW, 7.5, True, id="begun, so no longer refused for its chances and its cost"),
    ],
)
def test_the_dry_run_prints_the_trial_starts_every_side_for_free_and_leaves_its_folder_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], gain: dict[str, float], max_usd: float, begun: bool
) -> None:
    """Ten questions, three sides and two models are 60 answers: $6.00, and $2.40 for judging. One of the changes is
    today's build set up otherwise."""
    root = trial_project(tmp_path, KINDS, Before(), Before(model=OPUS))
    changes = [
        change("faster", 21, best_gain=gain),
        change("planned", 20, server_setup="planned-methods", best_gain=FAR_BELOW),
    ]
    fields: dict[str, Any] = {"changes": changes, "models": (SONNET, OPUS)}
    path = write_experiment(root, max_usd=100.0, **fields)
    if begun:
        assert Asker().ask(plan_trial(root, path, version=fake_version)).finished
    write_experiment(root, max_usd=max_usd, **fields)
    other = root / "runs" / "try" / "another" / "trial.json"
    other.parent.mkdir(parents=True)
    other.write_text("{}")
    before = everything_in(root / "runs")
    builds = Builds()
    assistant = Assistant(builds, lambda server: (*SERVED, FETCH_RAW) if server.settings else SERVED)
    trial = TrialApi(assistant)

    ended = run_try(trial, root, ALL_KEYS, capsys, str(path), "--dry-run")

    assert ended.code == 0, ended.text
    assert trial.nothing_was_paid()
    assert everything_in(root / "runs") == before

    assert sorted(builds.installed) == ["webrouter[all]==0.20.0", "webrouter[all]==0.21.0"]
    started = [(server.build[-6:], bool(server.settings), model) for server, model in assistant.started]
    assert sorted(started) == sorted(
        (*side, model) for side in (("0.20.0", False), ("0.21.0", False), ("0.20.0", True)) for model in (SONNET, OPUS)
    )
    for start in assistant.starts:
        assert start.env["EXA_API_KEY"] == ALL_KEYS["EXA_API_KEY"]
        assert not {ALL_KEYS["ANTHROPIC_API_KEY"], ALL_KEYS["VALAR_API_KEY"]} & set(start.env.values())
        assert start.timeout_s <= 120

    for side in ("today", "faster", "planned", "0.20.0", "0.21.0"):
        assert side in ended.text
    assert counts(ended.text, 5, "search")
    assert counts(ended.text, 2, "extract")
    assert counts(ended.text, 3, "research")
    assert counts(ended.text, 60, "answer")
    assert amounts(ended.text) >= {8.40, max_usd}
    chances = price_trial(root, plan_trial(root, path, version=fake_version)).chances
    shares = [share for row in chances.words for share in (row.keep, row.drop, row.not_shown)]
    assert len(shares) == 18
    assert lacks_shares(ended.text, [*shares, chances.false_keep]) == []
    assert all(word in ended.text for word in ("KEEP", "DROP", "NOT SHOWN"))
    assert "it can only act on results" in ended.text
    assert "fetch_raw" in ended.text


TODAY, FASTER = "webrouter[all]==0.20.0", "webrouter[all]==0.21.0"
WITHOUT_EXTRACT: Mapping[str, tuple[Served, ...]] = {FASTER: (SEARCH, WEB_RUN)}


@dataclass(frozen=True)
class Refused:
    """A trial that can't be paid for, and what is printed about it."""

    says: tuple[str, ...] = ()
    usd: tuple[float, ...] = ()
    fields: Mapping[str, Any] = field(default_factory=dict)
    lacks: tuple[str, ...] = ()  # the keys that aren't set
    serves: Mapping[str, tuple[Served, ...]] = field(default_factory=dict)  # by build; the others serve ``SERVED``
    broken: Mapping[str, str] = field(default_factory=dict)
    keys_of: Mapping[str, tuple[str, ...]] = field(default_factory=dict)  # by build

    def assistant(self) -> Assistant:
        def serves(server: Server) -> tuple[Served, ...]:
            return self.serves.get(server.build, SERVED)

        return Assistant(Builds(keys_of=self.keys_of), serves, broken=self.broken)


def gains(gain: Mapping[str, float]) -> dict[str, Any]:
    return {"changes": [change("faster", 21, best_gain=dict(gain))]}


@pytest.mark.parametrize(
    "refused",
    [
        pytest.param(Refused(("don't run", "faster"), fields=gains(FAR_BELOW)), id="don't run"),
        pytest.param(Refused(usd=(2.80, 2.79), fields={"max_usd": 2.79}), id="too dear"),
        pytest.param(Refused(("faster", SONNET, "extract"), serves=WITHOUT_EXTRACT), id="a tool is lost"),
        pytest.param(
            Refused(("faster", SONNET, "no such program"), broken={FASTER: "no such program: claude"}),
            id="a side that doesn't start",
        ),
        pytest.param(Refused(("ANTHROPIC_API_KEY",), lacks=("ANTHROPIC_API_KEY",)), id="no model key"),
        pytest.param(
            Refused(
                ("OPENAI_API_KEY",), fields={"harness": "codex", "models": ("gpt-6.2-sol",)}, lacks=("OPENAI_API_KEY",)
            ),
            id="no model key for the other assistant",
        ),
        pytest.param(
            Refused(("TAVILY_API_KEY",), lacks=("TAVILY_API_KEY",), keys_of={TODAY: ("TAVILY_API_KEY",)}),
            id="no provider key for today's server",
        ),
        pytest.param(
            Refused(("TAVILY_API_KEY",), lacks=("TAVILY_API_KEY",), keys_of={FASTER: ("TAVILY_API_KEY",)}),
            id="no provider key for the change's server",
        ),
        pytest.param(Refused(("VALAR_API_KEY",), lacks=("VALAR_API_KEY",)), id="no judge key"),
        pytest.param(Refused(("PARALLEL_API_KEY",), lacks=("PARALLEL_API_KEY",)), id="no key to check facts with"),
        pytest.param(
            Refused(
                ("don't run", "extract", "ANTHROPIC_API_KEY", "VALAR_API_KEY", "PARALLEL_API_KEY"),
                usd=(2.80, 2.79),
                fields={**gains(FAR_BELOW), "max_usd": 2.79},
                lacks=("ANTHROPIC_API_KEY", "VALAR_API_KEY", "PARALLEL_API_KEY"),
                serves=WITHOUT_EXTRACT,
            ),
            id="its chances, its cost, a lost tool and the keys of the model and the judge",
        ),
        pytest.param(
            Refused(
                ("don't run", "ANTHROPIC_API_KEY", "TAVILY_API_KEY", "VALAR_API_KEY"),
                usd=(2.80, 2.79),
                fields={**gains(FAR_BELOW), "max_usd": 2.79},
                lacks=("ANTHROPIC_API_KEY", "TAVILY_API_KEY", "VALAR_API_KEY"),
                keys_of={TODAY: ("TAVILY_API_KEY",)},
            ),
            id="its chances, its cost and every key",
        ),
    ],
)
def test_whatever_keeps_a_trial_from_being_paid_for_is_printed_at_once_before_any_paid_call(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], refused: Refused
) -> None:
    """Ten questions on two sides are 20 answers: $2.00, and $0.80 for judging. The dry run comes first, and the paid
    run after it is refused all the same."""
    root = trial_project(tmp_path, numbered(10))
    path = write_experiment(root, **{**gains(FAR_ABOVE), **refused.fields})
    env = keys_without(*refused.lacks)
    before = everything_in(root / "runs")

    for flags, code in ((("--dry-run",), 1), ((), 2), (("--skip-provider-check",), 2)):
        trial = TrialApi(refused.assistant())
        ended = run_try(trial, root, env, capsys, str(path), *flags)

        assert ended.code == code, ended.text
        assert [part for part in refused.says if part.lower() not in ended.text.lower()] == []
        assert amounts(ended.text) >= set(refused.usd)
        assert not [value for value in ALL_KEYS.values() if value in ended.text]
        assert trial.nothing_was_paid()
        assert everything_in(root / "runs") == before
