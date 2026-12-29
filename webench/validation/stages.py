"""The stages of a validation, and the questions each one asks.

A stage asks the first questions of each tool from the suite's test split. The run, the report, the gate and the
command's totals all take a stage's questions from ``stage_prompts``, so what is paid for and what is counted are the
same questions.

``replay`` is a stage too, a free one: it asks no question. It plans the web calls an earlier run logged with both
builds (``validation.replay``), so a candidate that routes almost every call the same way, or to providers nobody
measured, shows before a paid stage is run.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal, get_args

from webench.models import Prompt
from webench.rules import select_prompts

Stage = Literal["pilot", "half", "full"]
PILOT: Stage = "pilot"
FULL: Stage = "full"
STAGES: Mapping[Stage, int | None] = {"pilot": 2, "half": 13, "full": None}
"""Questions per tool at each stage; None is all of them. A stage holds every question of the one before."""
ORDER: tuple[Stage, ...] = ("pilot", "half", "full")
ProofStepName = Literal["benchmark", "question_check", "pilot", "half", "full", "report", "site"]
PROOF_STEPS: tuple[ProofStepName, ...] = get_args(ProofStepName)
"""The steps of ``webench release proof``, in order: these stages, what comes before them and what comes after."""
STAGES_FOLDER = "stages"
"""Each stage's own files go in ``stages/<stage>/`` of the validation folder: the stages share its answers, and each
keeps its report and gate."""
Replay = Literal["replay"]
REPLAY: Replay = "replay"


def stage_prompts(prompts: Sequence[Prompt], stage: Stage) -> list[Prompt]:
    """The stage's questions: the first ``STAGES[stage]`` test questions of each tool, in file order. A ``pick``
    question helped build or tune a router, so it is neither asked (it would be paid for) nor counted."""
    per_tool = STAGES[stage]
    taken: dict[str, int] = {}
    staged = []
    for prompt in select_prompts(prompts, split="test"):
        if per_tool is None or taken.get(prompt.vertical, 0) < per_tool:
            taken[prompt.vertical] = taken.get(prompt.vertical, 0) + 1
            staged.append(prompt)
    return staged


def stage_folder(root: Path, stage: Stage) -> Path:
    """Where ``stage`` keeps its report, gate and outcome in the validation folder at ``root``."""
    return root / STAGES_FOLDER / stage


def own_prompts(prompts: Sequence[Prompt], stage: Stage) -> list[Prompt]:
    """The questions ``stage`` adds to the one before it: what its spend cap is about. The pilot's are all its own."""
    index = ORDER.index(stage)
    earlier = {prompt.id for prompt in stage_prompts(prompts, ORDER[index - 1])} if index else set()
    return [prompt for prompt in stage_prompts(prompts, stage) if prompt.id not in earlier]
