"""A trial's answers: its run folders, one for each pass, read as one set that every side's answers pair in."""

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

from webench.errors import NoVerdict
from webench.explain.models import Contrast, ExplainInput
from webench.explain.run_folders import LOST, load_runs
from webench.models import AgentConfig, Prompt, Response
from webench.rules import final_responses
from webench.store import RunFolder, read_jsonl
from webench.trial.experiment import Experiment
from webench.validation.manifest import read_validation

ResponseKey = tuple[int, str | None]
"""A response: its pass and its id, which its answer has as ``repeat`` and ``trace``."""


@dataclass(frozen=True)
class TrialAnswers:
    """``given`` has a contrast of each change with today's version, in the experiment file's order. An answer of the
    nth pass is repeat n of its question and setup."""

    given: ExplainInput
    prompts: list[Prompt]
    responses: dict[ResponseKey, Response]


def _timed_once(response: Response, config: AgentConfig) -> Response:
    """A harness's model turn lasts as long as the whole answer, so its web calls get no time of their own."""
    if config.harness is None:
        return response
    steps = [
        step.model_copy(update={"latency_s": 0.0, "wait_s": None}) if step.kind == "web_call" else step
        for step in response.steps
    ]
    return response.model_copy(update={"steps": steps})


def _responses(root: Path) -> list[Response]:
    folder = RunFolder(root)
    configs = read_validation(folder).agent_configs
    finals = final_responses(read_jsonl(folder.responses, Response)).values()
    return [_timed_once(final, configs[final.vendor_config_hash]) for final in finals]


def _pooled(loaded: Sequence[ExplainInput], experiment: Experiment) -> ExplainInput:
    first, today = loaded[0].manifest, experiment.today.name
    also_differs = {one.later: one.also_differs for given in loaded for one in given.manifest.contrasts}
    contrasts = [
        Contrast(
            name=f"{change.name} vs {today}",
            later=change.name,
            reference=today,
            also_differs=also_differs.get(change.name, []),
        )
        for change in experiment.changes
    ]
    methodology = first.methodology.model_copy(update={"seed": experiment.seed})
    return ExplainInput(
        manifest=first.model_copy(update={"contrasts": contrasts, "methodology": methodology}),
        answers=[
            answer.model_copy(update={"repeat": number})
            for number, given in enumerate(loaded, 1)
            for answer in given.answers
        ],
    )


def read_answers(
    passes: Sequence[Path],
    experiment: Experiment,
    scorer_version: str | None,
    *,
    prompt_ids: Collection[str] | None = None,
) -> TrialAnswers:
    """NoVerdict when an answer was lost. ``prompt_ids`` keeps only the answers to those questions."""
    # Read one at a time: the same side in two folders would be two configs of one arm.
    loaded = [
        load_runs([root], reference=experiment.today.name, scorer_version=scorer_version, prompt_ids=prompt_ids)
        for root in passes
    ]
    if lost := sum(one.count for given in loaded for one in given.manifest.exclusions if one.reason == LOST):
        raise NoVerdict(f"{lost} answers {LOST}")
    prompts = {prompt.id: prompt for root in passes for prompt in read_jsonl(RunFolder(root).prompts, Prompt)}
    return TrialAnswers(
        given=_pooled(loaded, experiment),
        prompts=list(prompts.values()),
        responses={
            (number, response.response_id): response
            for number, root in enumerate(passes, 1)
            for response in _responses(root)
        },
    )
