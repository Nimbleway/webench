"""What ``judge`` suggests when an evidence vendor refuses, with a fake judge: no network and no keys."""

# ruff: noqa: F811  (tests take the imported fixture as an argument)

from collections.abc import Mapping, Sequence
from pathlib import Path

from tests.fixtures import FakeClock
from tests.judge_fakes import FakeJudge, scorer
from tests.test_api_commands import SECRETS, fake_runtime, root  # noqa: F401  (root is a fixture)
from webench import api
from webench.api import RunRequest, Runtime
from webench.models import Response
from webench.scoring.policy import DEFAULT_POLICY, EvidencePolicy
from webench.scoring.protocol import Scorer
from webench.store import RunFolder, read_jsonl

ENV = {**SECRETS, "NIMBLE_API_KEY": "nimble-secret-value-123456", "LINKUP_API_KEY": "linkup-secret-value-123456"}


def _judged_with_exas_key_refused(
    root: Path,
    *,
    env: Mapping[str, str] = ENV,
    evidence: EvidencePolicy = DEFAULT_POLICY,
    repeat: api.Repeat | None = None,
    vendor_configs: Sequence[str] = ("parallel.research@low",),
    run_meanwhile: Sequence[str] = (),
) -> api.JudgeOutcome:
    """A run of two answers per vendor config, judged with Exa's key refused. ``run_meanwhile``: vendor configs
    another ``run`` adds to the folder once the judge has stopped."""
    req = RunRequest(tool="research", suite="v2-research", limit=2, vendor_configs=list(vendor_configs))
    folder = RunFolder(api.run(root, req, ENV, fake_runtime()).run_dir)
    judge = FakeJudge()
    refusal = "exa rejected the request (401): invalid API key"
    judge.fatal = {answer.text: refusal for answer in read_jsonl(folder.responses, Response) if answer.text}

    def build(env: Mapping[str, str], policy: EvidencePolicy) -> Scorer:
        if run_meanwhile and "exa" in policy.exclude:
            api.run(root, req.model_copy(update={"vendor_configs": list(run_meanwhile)}), ENV, fake_runtime())
        judge.providers = [vendor for vendor in FakeJudge().providers if vendor not in policy.exclude]
        return scorer(judge, policy=policy)

    runtime = Runtime(scorer=build, clock=FakeClock())
    return api.judge(folder.root, env, workers=1, evidence=evidence, repeat=repeat, runtime=runtime)


def test_judge_says_which_evidence_vendors_to_leave_out_when_one_refuses_its_key(root: Path) -> None:
    refused = _judged_with_exas_key_refused(root)
    assert refused.unscored == 2
    assert refused.without_refused == api.JudgeWithout(exclude_evidence=["exa"], answers=2)

    kept = _judged_with_exas_key_refused(root, evidence=EvidencePolicy(exclude=("parallel",)))
    assert kept.without_refused == api.JudgeWithout(exclude_evidence=["exa", "parallel"], answers=2)


def test_an_evidence_vendor_without_a_key_is_left_out_with_the_one_that_refused(root: Path) -> None:
    """Else the suggested command would stop at it, and the next one would pay for the same answers again."""
    no_nimble_key = {**ENV, "NIMBLE_API_KEY": " "}
    others = _judged_with_exas_key_refused(root, env=no_nimble_key, vendor_configs=["linkup.research@low"])
    assert others.without_refused == api.JudgeWithout(exclude_evidence=["exa", "nimble"], answers=2)

    no_other_key = {**no_nimble_key, "PARALLEL_API_KEY": ""}
    none_left = _judged_with_exas_key_refused(root, env=no_other_key, vendor_configs=["linkup.research@low"])
    assert none_left.without_refused is None


def test_judging_without_a_vendor_counts_the_scored_answers_it_judges_again(root: Path) -> None:
    one = RunRequest(tool="research", suite="v2-research", limit=1, vendor_configs=["parallel.research@low"])
    judged = api.judge(api.run(root, one, SECRETS, fake_runtime()).run_dir, SECRETS, runtime=fake_runtime())
    refused = _judged_with_exas_key_refused(root)
    assert (refused.scored, refused.unscored) == (1, 1)
    assert refused.without_refused == api.JudgeWithout(
        exclude_evidence=["exa"], answers=2, scored_again=1, other_scorer_versions=[judged.scorer_version]
    )


def test_judging_without_a_vendor_goes_on_in_that_policys_own_verdict_file(root: Path) -> None:
    """The one verdict file there is the suggested command's own, so a board needs no --scorer-version."""
    one = RunRequest(tool="research", suite="v2-research", limit=1, vendor_configs=["parallel.research@low"])
    folder = api.run(root, one, SECRETS, fake_runtime()).run_dir
    api.judge(folder, SECRETS, evidence=EvidencePolicy(exclude=("exa",)), runtime=fake_runtime())
    refused = _judged_with_exas_key_refused(root)
    assert refused.without_refused == api.JudgeWithout(exclude_evidence=["exa"], answers=1)


def test_judging_without_a_vendor_counts_the_answers_the_one_left_wrote(root: Path) -> None:
    no_nimble = EvidencePolicy(exclude=("nimble",))
    both = ("parallel.research@low", "linkup.research@low")
    refused = _judged_with_exas_key_refused(root, evidence=no_nimble, vendor_configs=both)
    assert refused.without_refused == api.JudgeWithout(exclude_evidence=["exa", "nimble"], answers=2, no_neutral=2)

    own = no_nimble.model_copy(update={"allow_own": True})
    allowed = _judged_with_exas_key_refused(root, evidence=own, vendor_configs=both).without_refused
    assert allowed is not None and (allowed.answers, allowed.no_neutral) == (4, 0)


def test_answers_a_run_adds_while_judging_count_as_unscored(root: Path) -> None:
    refused = _judged_with_exas_key_refused(root, run_meanwhile=["linkup.research@low"])
    assert refused.without_refused == api.JudgeWithout(exclude_evidence=["exa"], answers=4)


def test_judge_suggests_nothing_that_would_only_judge_scored_answers_again(root: Path) -> None:
    linkup = RunRequest(tool="research", suite="v2-research", limit=2, vendor_configs=["linkup.research@low"])
    no_nimble = EvidencePolicy(exclude=("nimble",))
    api.judge(api.run(root, linkup, ENV, fake_runtime()).run_dir, ENV, evidence=no_nimble, runtime=fake_runtime())
    # Only Parallel would be left, and every unscored answer is its own.
    refused = _judged_with_exas_key_refused(root, evidence=no_nimble)
    assert (refused.scored, refused.unscored, refused.without_refused) == (2, 2, None)


def test_judge_names_no_vendor_to_leave_out_when_that_would_not_help(root: Path) -> None:
    for left in (("nimble", "parallel"), ("nimble",)):  # no vendor would be left, or only the one that answered
        refused = _judged_with_exas_key_refused(root, evidence=EvidencePolicy(exclude=left))
        assert (refused.unscored, refused.without_refused) == (2, None)

    api.judge(refused.run_dir, SECRETS, workers=1, runtime=fake_runtime())
    # A repeat pass judges answers its own scorer version has scored, and another policy's has none.
    repeated = _judged_with_exas_key_refused(root, repeat=api.Repeat(size=2, seed=0))
    assert (repeated.unscored, repeated.without_refused) == (2, None)
