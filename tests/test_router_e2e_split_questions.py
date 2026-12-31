"""How many questions `webench router e2e` says a router and its random split were compared on."""

import json
from pathlib import Path

from tests.fixtures import SCORER, FakeClock, prompt, response, verdict
from tests.test_router_e2e import RESEARCH, SEARCH, build_candidate, write_run
from webench.models import Prompt
from webench.router.e2e import RouterE2ERequest, router_e2e
from webench.store import RunFolder, append_jsonl, read_jsonl
from webench.store.folder import write_prompts


def add_question(run: RunFolder, prompt_id: str, *, research_judged: bool) -> None:
    """One more question of the run, answered on both sides."""
    write_prompts(run, [*read_jsonl(run.prompts, Prompt), prompt(prompt_id, "search")], clock=FakeClock())
    search, research = response(prompt_id, SEARCH), response(prompt_id, RESEARCH)
    for answered in (search, research):
        append_jsonl(run.responses, answered)
    for judged in (search, research) if research_judged else (search,):
        append_jsonl(run.verdicts(SCORER), verdict(judged))


def test_a_random_splits_questions_are_the_ones_with_two_judged_answers(tmp_path: Path) -> None:
    candidate, release = build_candidate(tmp_path)
    folder = write_run(tmp_path / "run")  # 3 questions, each with two judged answers
    for prompt_id, research_judged in {"q4": True, "q5": True, "q6": False, "q7": False}.items():
        add_question(RunFolder(folder), prompt_id, research_judged=research_judged)
    outcome = router_e2e(RouterE2ERequest(run=folder, candidate=candidate, release=release))
    (split,) = json.loads(outcome.file.read_bytes())["random_splits"]
    assert split["vs_random"]["questions"] == 5
