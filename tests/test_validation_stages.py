"""A stage's questions: the first of each tool, from the test split only."""

from tests.fixtures import prompt
from webench.models import Tool
from webench.validation.stages import REPLAY, STAGES, stage_prompts

TOOLS: tuple[Tool, ...] = ("search", "research")
PROMPTS = [prompt(f"{tool[0]}{i}", tool) for i in range(1, 16) for tool in TOOLS]


def test_a_stage_is_the_first_questions_of_each_tool() -> None:
    staged = [*PROMPTS, prompt("e1", "extract")]
    assert [p.id for p in stage_prompts(staged, "pilot")] == ["s1", "r1", "s2", "r2", "e1"]
    assert len(stage_prompts(staged, "half")) == 2 * 13 + 1
    assert stage_prompts(staged, "full") == staged


def test_a_later_stage_holds_every_question_of_an_earlier_one() -> None:
    ids = {stage: {p.id for p in stage_prompts(PROMPTS, stage)} for stage in ("pilot", "half", "full")}
    assert ids["pilot"] < ids["half"] < ids["full"]


def test_pick_questions_are_never_staged() -> None:
    picks = [prompt("p1", "search", "pick"), prompt("p2", "search", "pick")]
    mixed = [*picks, prompt("s1", "search"), prompt("s2", "search"), prompt("s3", "search")]
    assert [p.id for p in stage_prompts(mixed, "pilot")] == ["s1", "s2"]
    assert [p.id for p in stage_prompts(mixed, "full")] == ["s1", "s2", "s3"]


def test_replay_is_a_free_stage_that_asks_no_question() -> None:
    assert REPLAY == "replay"
    assert REPLAY not in {str(stage) for stage in STAGES}
