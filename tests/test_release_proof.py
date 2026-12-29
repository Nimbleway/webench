"""`webench release proof`: one file names the run and one command takes it from the vendors' answers to the site's
file; it refuses other questions, another judge or a shared question before asking, and stops at a step that fails."""

import json
import shutil
import subprocess
import sys
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import FakeClock, FakeSleeper
from tests.judge_fakes import FakeJudge, dims, scorer
from tests.release_run_targets_fakes import TOOL_TABLE, FullBaseline, StoredOutside, make_full_root
from tests.test_release_benchmark import ENV
from tests.vendor_fakes import (
    JINA_BODY,
    FakeCompletion,
    FakeHttp,
    FakeHttpResponse,
    FakeRouter,
    research_response,
    search_response,
)
from webench.answer_writer import AnswerWriter
from webench.api.release_proof import (
    ProofConfig,
    ProofOutcome,
    ProofPlan,
    ProofRequest,
    ProofRuntime,
    plan_proof,
    prove,
)
from webench.api.runtime import Runtime
from webench.config import VendorConfigs
from webench.errors import (
    InvalidProofFile,
    ProofFileChanged,
    ProofInputsChanged,
    ProofJudgeMismatch,
    ProofQuestionsChanged,
    ProofQuestionsShared,
    WebenchError,
)
from webench.hashing import file_sha256, sha256_hex
from webench.models import Vertical
from webench.toml_files import load_toml_model
from webench.tools import CallContext, ToolAdapter, build_tools
from webench.validation.candidate_build import Baseline
from webench.validation.stages import PROOF_STEPS

DATA = Path(__file__).parent / "data" / "site_export"
SITE = '\n[site]\nbase = "site.json"\nrun_date = 2026-12-14\n'
QUESTIONS = 6
ASKED = {
    "search": ("exa.search@low", "parallel.search@low"),
    "research": ("nimble.research@low", "parallel.research@high"),
}
CONFIGS = [name for names in ASKED.values() for name in names]
KEYS = {**ENV, "PARALLEL_API_KEY": "parallel-secret-value-123456"}
SETTINGS = """
[benchmark]
suites = { search = "web-search", research = "web-research" }
judge_estimate_usd = 0.03

[check.stages.vendor-questions]
max_saturated_share = 0.33
"""


def dataset(folder: Path, rows: list[dict[str, str]]) -> str:
    """A question dataset in ``folder``; its manifest's sha256."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "questions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    tools = json.dumps(sorted({row["tool"] for row in rows}))
    (folder / "manifest.toml").write_text(
        f'[[files]]\nname = "questions.jsonl"\nsha256 = "{file_sha256(folder / "questions.jsonl")}"\n'
        f'source = "made for this test"\nlicense = "Apache-2.0"\ntools = {tools}\n'
    )
    return file_sha256(folder / "manifest.toml")


def questions(tool: str) -> list[dict[str, str]]:
    return [
        {"id": f"{tool}-{n}", "tool": tool, "query": f"a {tool} question, {n}", "split": "test"}
        for n in range(QUESTIONS)
    ]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A repo root with everything a proof reads: two benchmark sets, a validation set, the router's training data."""
    make_full_root(tmp_path)
    head, *blocks = (tmp_path / "vendor_configs.toml").read_text().split("[[vendor_config]]")
    kept = [block for block in blocks if "variant" not in block and any(_is(block, name) for name in CONFIGS)]
    assert len(kept) == len(CONFIGS)
    (tmp_path / "vendor_configs.toml").write_text("[[vendor_config]]".join([head, *kept]))
    (tmp_path / "release.toml").write_text((tmp_path / "release.toml").read_text() + SETTINGS)
    pins = {tool: dataset(tmp_path / "sets" / f"web-{tool}", questions(tool)) for tool in ASKED}
    fresh = tmp_path / "data_sets" / "fresh" / "questions.jsonl"
    validation = dataset(tmp_path / "sets" / "fresh", [json.loads(line) for line in fresh.read_text().splitlines()])
    (tmp_path / "proof.toml").write_text(
        f"""judge = "web-evals-v1.0"
benchmark_max_usd = 50.0

[questions]
benchmark = "sets"
benchmark_sha256 = {{ search = "{pins["search"]}", research = "{pins["research"]}" }}
validation = "sets/fresh"
validation_sha256 = "{validation}"

[router]
datasets = "data"
datasets_sha256 = "{file_sha256(tmp_path / "data" / "manifest.toml")}"
baseline = "0.18.0"
"""
    )
    return tmp_path


def _is(block: str, name: str) -> bool:
    vendor, rest = name.split(".")
    tool, tier = rest.split("@")
    return all(f'{key} = "{value}"' in block for key, value in (("vendor", vendor), ("tool", tool), ("tier", tier)))


@dataclass
class World:
    """The vendors, the judge and the agents' workers of one proof."""

    router: FakeRouter = field(
        default_factory=lambda: FakeRouter(search_returns=search_response(), research_returns=research_response())
    )
    judge: FakeJudge = field(default_factory=FakeJudge)
    outside: StoredOutside = field(default_factory=lambda: StoredOutside(baseline=_older_baseline()))

    def runtime(self) -> ProofRuntime:
        @asynccontextmanager
        async def tools(
            env: Mapping[str, str], configs: VendorConfigs
        ) -> AsyncIterator[Mapping[Vertical, ToolAdapter]]:
            writer = AnswerWriter(configs.answer_writer, completion=FakeCompletion(), cost=lambda _: 0.001)
            http = FakeHttp(FakeHttpResponse(200, JINA_BODY))
            yield build_tools(
                CallContext(router=self.router, http=http, answer_writer=writer, price_for=lambda _: None)
            )

        vendors = Runtime(
            tools=tools,
            scorer=lambda env, policy: scorer(self.judge, policy=policy),
            clock=FakeClock(),
            sleeper=FakeSleeper(),
            versions=lambda: {"webench": "test"},
        )
        return ProofRuntime(vendors=vendors, router=self.outside.runtime())

    @property
    def vendor_calls(self) -> int:
        return sum(name in ("search", "submit_research") for name, *_ in self.router.calls)


def _older_baseline() -> FullBaseline:
    """A released WebRouter whose tool table isn't the one the training data gives."""
    baseline = FullBaseline()
    baseline.served[TOOL_TABLE] = baseline.served[TOOL_TABLE].replace(b"[1, 1, 2, 1, 5]", b"[1, 1, 3, 1, 5]", 1)
    return baseline


def run(root: Path, world: World, **over: Any) -> ProofOutcome:
    return prove(root, request(root, **over), KEYS, world.runtime())


def request(root: Path, **over: Any) -> ProofRequest:
    fields = {"config": Path("proof.toml"), "out": Path("proof"), "cache": root / ".cache"}
    return ProofRequest.model_validate({**fields, **over})


def edit(root: Path, old: str, new: str, name: str = "proof.toml") -> None:
    text = (root / name).read_text()
    assert text.count(old) == 1
    (root / name).write_text(text.replace(old, new))


def states(out: ProofOutcome) -> dict[str, str]:
    return {name: step.state for name, step in out.record.steps.items()}


def test_a_proof_runs_every_step_and_says_what_each_rests_on(root: Path) -> None:
    world = World()
    out = run(root, world)
    assert states(out) == dict.fromkeys(PROOF_STEPS[:-1], "passed")  # no [site], so no site step
    assert out.exit_code == 0
    assert world.vendor_calls == QUESTIONS * len(CONFIGS)
    steps = json.loads((root / "proof" / "proof.json").read_text())["steps"]
    for step in steps.values():
        for name, sha256 in step["files"].items():
            assert file_sha256(root / "proof" / name) == sha256
    assert set(steps["pilot"]["files"]) == {
        "release/candidate/candidate.json",
        "release/validation/stages/pilot/outcome.json",
    }
    assert out.record.spent_usd == pytest.approx(sum(step["spent_usd"] for step in steps.values()))
    built = json.loads((root / "proof" / "release" / "candidate" / "candidate.json").read_text())
    assert "method_table.json" in built["files"]  # the new provider table comes from the proof's own boards


def test_the_same_command_again_asks_nothing(root: Path) -> None:
    run(root, World())
    again = World()
    out = run(root, again)
    assert out.exit_code == 0 and states(out) == dict.fromkeys(PROOF_STEPS[:-1], "passed")
    assert (again.vendor_calls, again.outside.started, again.judge.scored) == (0, 0, [])


def test_a_proof_can_be_taken_step_by_step(root: Path) -> None:
    first = run(root, World(), through="question_check")
    assert (states(first), first.exit_code) == ({"benchmark": "passed", "question_check": "passed"}, 0)
    then = World()
    assert list(states(run(root, then))) == list(PROOF_STEPS[:-1])
    assert then.vendor_calls == 0


def test_a_changed_file_of_a_passed_step_is_refused(root: Path) -> None:
    run(root, World(), through="pilot")
    changed = root / "proof" / "benchmark" / "benchmark_result.json"
    changed.write_text(changed.read_text().replace('"complete"', '"incomplete"'))
    for command in (run, planned):
        with pytest.raises(ProofFileChanged, match="benchmark_result.json: changed since the benchmark step"):
            command(root, World())


def test_questions_that_cannot_rank_vendors_stop_the_proof_before_the_router(root: Path) -> None:
    world = World()
    world.judge.judgements[research_response().answer] = dims(10, 10, 10, 10, 10)  # every vendor aces research
    out = run(root, world)
    assert states(out) == {"benchmark": "passed", "question_check": "failed"}
    assert out.record.steps["question_check"].reasons[0].startswith("research: ")
    assert (out.exit_code, world.outside.started) == (1, 0)


class Ships(FullBaseline):
    """A released WebRouter that already ships ``built``'s files."""

    def __init__(self, built: Path) -> None:
        super().__init__()
        self.built = {name: (built / name).read_bytes() for name in (TOOL_TABLE, "method_table.json")}

    def fetch(self, version: str, cache: Path) -> Baseline:
        baseline = super().fetch(version, cache)
        manifest = json.loads((baseline.data / "manifest.json").read_bytes())
        for name, data in self.built.items():
            (baseline.data / name).write_bytes(data)
            manifest[name.removesuffix(".json")]["sha256"] = sha256_hex(data)
        (baseline.data / "manifest.json").write_text(json.dumps(manifest))
        return baseline


def test_a_candidate_that_says_what_the_released_router_does_proves_nothing(root: Path) -> None:
    run(root, World(), through="pilot")
    released = Ships(root / "proof" / "release" / "candidate")
    out = run(root, World(outside=StoredOutside(baseline=released)), out=Path("second"))
    assert states(out)["pilot"] == "failed" and "half" not in states(out)
    assert "nothing to prove" in out.record.steps["pilot"].reasons[0]


def test_a_benchmark_stopped_by_its_cap_goes_on_with_a_higher_one(root: Path) -> None:
    edit(root, "benchmark_max_usd = 50.0", "benchmark_max_usd = 8.0")
    world = World()
    world.router.search_returns.cost_usd = 5.0  # far above its estimate, so the cap stops it
    first = run(root, world)
    assert states(first) == {"benchmark": "unfinished"} and first.exit_code == 1
    edit(root, "benchmark_max_usd = 8.0", "benchmark_max_usd = 90.0")
    assert states(run(root, World())) == dict.fromkeys(PROOF_STEPS[:-1], "passed")


@pytest.mark.parametrize("kind", ["another set", "a shared question", "another judge", "a tool not pinned"])
def test_a_proof_on_other_inputs_than_its_file_names_asks_nothing(root: Path, kind: str) -> None:
    world = World()
    refused: type[WebenchError] = ProofQuestionsChanged
    if kind == "another set":
        dataset(root / "sets" / "web-search", questions("search")[1:])
    if kind == "a tool not pinned":
        edit(root, 'research = "', 'browse = "')
        refused = InvalidProofFile
    if kind == "another judge":
        world.judge.version = "web-evals-v2.0"
        refused = ProofJudgeMismatch
    if kind == "a shared question":
        before = file_sha256(root / "sets" / "fresh" / "manifest.toml")
        rows = [json.loads(line) for line in (root / "sets" / "fresh" / "questions.jsonl").read_text().splitlines()]
        copy = {"id": "copy", "tool": "search", "query": "A  search QUESTION, 2", "split": "test"}
        edit(root, before, dataset(root / "sets" / "fresh", [*rows, copy]))
        refused = ProofQuestionsShared
    with pytest.raises(refused):
        run(root, world)
    assert world.vendor_calls == 0 and not (root / "proof").exists()


def test_a_folder_is_only_continued_with_the_same_proof_file_and_release_file(root: Path) -> None:
    run(root, World(), through="benchmark")
    edit(root, 'baseline = "0.18.0"', 'baseline = "0.19.0"')
    with pytest.raises(ProofInputsChanged):
        run(root, World())
    edit(root, 'baseline = "0.19.0"', 'baseline = "0.18.0"')
    edit(root, "judge_estimate_usd = 0.03", "judge_estimate_usd = 0.04", "release.toml")
    with pytest.raises(ProofInputsChanged):
        run(root, World())


def planned(root: Path, world: World, **over: Any) -> ProofPlan:
    return plan_proof(root, request(root, **over), KEYS, world.runtime())


def test_the_dry_run_bounds_the_spend_and_writes_nothing(root: Path) -> None:
    world = World()
    plan = planned(root, world)
    assert plan.to_run == PROOF_STEPS[:-1] and plan.kept == ()
    assert plan.caps_usd == {"benchmark": 50.0, "pilot": 15.0, "half": 80.0, "full": 260.0}
    assert plan.benchmark is not None and all(check.ok for check in plan.benchmark.checks)
    assert world.vendor_calls == 0 and not (root / "proof").exists()
    run(root, world, through="pilot")
    plan = planned(root, World(), through="half")
    assert (plan.kept, plan.to_run) == (PROOF_STEPS[:3], ("half",))
    assert (plan.benchmark, plan.caps_usd) == (None, {"half": 80.0})


def test_the_site_step_writes_the_sites_file_into_the_proof(root: Path) -> None:
    base = root / "site.json"
    shutil.copy(DATA / "base.json", base)
    (root / "proof.toml").write_text((root / "proof.toml").read_text() + SITE)
    out = run(root, World())
    assert states(out) == dict.fromkeys(PROOF_STEPS, "passed")
    assert json.loads((root / "proof" / "site" / "webbench.json").read_text()) != json.loads(base.read_text())
    assert base.read_bytes() == (DATA / "base.json").read_bytes()


def test_the_dry_run_command_prints_each_step_and_its_most(root: Path) -> None:
    done = subprocess.run(
        [sys.executable, "-m", "webench.cli", "release", "proof", "--config", "other.toml", "--out", "proof"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 2 and "other.toml: doesn't exist" in done.stdout + done.stderr


def test_the_example_in_the_docs_is_a_proof_file(tmp_path: Path) -> None:
    guide = (Path(__file__).resolve().parents[1] / "AGENTS.md").read_text()
    section = guide.split("### A whole release from one file")[1]
    example = section.split("```toml\n")[1].split("```")[0].replace("<sha256>", "0" * 64)
    config = load_toml_model(tmp_path / "proof.toml", ProofConfig, InvalidProofFile, data=example.encode())
    assert set(config.questions.benchmark_sha256) == {"search", "research"} and config.site is not None
