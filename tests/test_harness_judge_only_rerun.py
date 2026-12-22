"""Running ``agent --harness`` again on a folder whose every question has a final answer (the judge-only rerun)
installs nothing, needs no model or server key and makes no billed provider check: there is nothing to ask."""

from pathlib import Path

from tests.harness_fakes import KEYS, WEBROUTER, FakeAgent, FakeEnvironment, make_root, plan_for
from webench.api.harness_run import ask_harness


def test_a_fully_answered_folder_installs_nothing_and_checks_no_provider(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    plan = plan_for(root, WEBROUTER, limit=2)
    questions = [p.text for p in plan.prompts]
    ask_harness(root, plan, KEYS, run=FakeAgent(questions, server="webrouter"), environment=FakeEnvironment())
    again = FakeAgent(questions, server="webrouter")
    environment = FakeEnvironment()

    asked = ask_harness(root, plan, {}, run=again, environment=environment)

    assert (environment.installed, environment.key_name_reads, environment.checks) == ([], [], [])
    assert again.seen == []
    assert asked.folder == plan.folder
    assert (asked.tally.answered, asked.tally.not_asked) == (0, 0)


def test_a_folder_with_a_question_left_installs_the_build_and_checks_providers(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    plan = plan_for(root, WEBROUTER, limit=2)
    questions = [p.text for p in plan.prompts]
    ask_harness(
        root,
        plan_for(root, WEBROUTER, limit=1),
        KEYS,
        run=FakeAgent(questions, server="webrouter"),
        environment=FakeEnvironment(),
    )
    environment = FakeEnvironment()

    asked = ask_harness(root, plan, KEYS, run=FakeAgent(questions, server="webrouter"), environment=environment)

    assert len(environment.installed) == 1 and len(environment.checks) == 1
    assert asked.tally.answered == 1
