"""The saved answers of a run, each with its own log. A question can have several tries in a run: only the one that
counts is read, and only what was recorded about that one comes with it."""

from collections.abc import Collection
from pathlib import Path

from webench.models import Prompt, Record, Response, Verdict
from webench.rules import counted_verdicts, final_responses
from webench.store import FolderRawIndex, RunFolder, read_jsonl
from webench.vendors.models import VendorOutput


class SavedAnswer(Record):
    run: str
    prompt: Prompt
    response: Response
    """Its steps are an agent's log: each model turn and web call, with its time and cost."""
    output: VendorOutput | None = None
    """A vendor call's log: all it returned. None when none was saved under this answer's own id."""
    verdict: Verdict | None = None
    """None when this answer has no score, whatever an earlier try was given."""

    @property
    def logged(self) -> bool:
        return self.output is not None or any(step.kind == "model_turn" for step in self.response.steps)


def settled(root: Path) -> list[Response]:
    """The try that counts of every question and config in the run folder at ``root``, once it has an outcome."""
    finals = final_responses(read_jsonl(RunFolder(root).responses, Response)).values()
    return [final for final in finals if final.status != "pending"]


def saved_answers(root: Path, prompt_ids: Collection[str], scorer_version: str | None = None) -> list[SavedAnswer]:
    """Every settled answer to ``prompt_ids`` in the run folder at ``root``; no other answer's output is read out. Its
    scores are ``scorer_version``'s, which a run with several scorers needs (ScorerVersionRequired)."""
    folder = RunFolder(root)
    prompts = {prompt.id: prompt for prompt in read_jsonl(folder.prompts, Prompt)}
    finals = {(one.prompt_id, one.vendor_config_hash): one for one in settled(root) if one.prompt_id in prompt_ids}
    scorer = folder.chosen_scorer_version(scorer_version)
    verdicts = counted_verdicts(read_jsonl(folder.verdicts(scorer), Verdict), finals, scorer) if scorer else {}
    outputs = FolderRawIndex(folder, finals)
    return [
        SavedAnswer(
            run=str(root),
            prompt=prompts[prompt_id],
            response=final,
            output=outputs.saved(prompt_id, config_hash),
            verdict=verdicts.get(final.response_id),
        )
        for (prompt_id, config_hash), final in finals.items()
    ]
