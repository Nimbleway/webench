"""What `run --dry-run` says with nothing to ask, and which commands say they spend money. No network, no keys."""

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, get_args

import pytest
from pydantic import BaseModel

from webench import api as real_api
from webench.cli import __main__ as cli
from webench.cli import commands, env
from webench.cli.settings import Webench

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "runs" / "v3" / "v2-search-0123abcd"
NOTHING_LEFT = "Total: 0 calls, nothing left to run"
SPENDING = {
    ("run",),
    ("judge",),
    ("judge-check", "pairwise"),
    ("judge-check", "closed-book"),
    ("judge-check", "planted-errors"),
    ("validate",),
    ("agent",),
    ("release", "run"),
    ("release", "benchmark"),
}
SPENDING_GROUPS = {("judge-check",), ("release",)}


class FakeApi:
    """Returns a canned plan and check; a dry run that starts a run fails. Models and errors are the real api's."""

    def __init__(self) -> None:
        self.rows: list[real_api.VendorConfigPlan] = []
        self.already_done = real_api.StatusCounts()
        self.answer_writer_calls = 0
        self.total_usd: float | None = None
        self.check_ok = True

    def __getattr__(self, name: str) -> Any:
        return getattr(real_api, name)

    def plan(self, root: Path, req: real_api.RunRequest, env: Any = None) -> real_api.Plan:
        return real_api.Plan(
            run_dir=RUN_DIR,
            rows=self.rows,
            already_done=self.already_done,
            answer_writer="anthropic/claude-sonnet-5-5",
            answer_writer_calls=self.answer_writer_calls,
            total_estimated_cost_usd=self.total_usd,
        )

    def checks(self, root: Path, req: real_api.RunRequest, env: Any) -> list[real_api.Check]:
        return [real_api.Check(name="judge keys", ok=self.check_ok, detail="VALAR_API_KEY looked up")]

    def run(self, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("a dry run must not run")


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeApi:
    api = FakeApi()
    monkeypatch.setattr(commands, "real_api", api)
    monkeypatch.setattr(env, "run_env", lambda root: {})  # never the developer's own key files
    return api


@pytest.fixture
def wide(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COLUMNS", "1000")  # argparse would otherwise also wrap inside names like judge-check


def dry_run(capsys: pytest.CaptureFixture[str], tool: str = "search", split: str = "test") -> tuple[int, str]:
    code = cli.run(["run", tool, "--suite", "s", "--split", split, "--dry-run"], root=ROOT)
    return code, capsys.readouterr().out


def help_of(path: tuple[str, ...], capsys: pytest.CaptureFixture[str]) -> str:
    with pytest.raises(SystemExit) as exited:
        cli.run([*path, "--help"], root=ROOT)
    assert exited.value.code == 0
    return capsys.readouterr().out


def command_text(path: tuple[str, ...], capsys: pytest.CaptureFixture[str]) -> str:
    """What --help says of the command itself: after the usage, before the first list of arguments."""
    out = help_of(path, capsys)
    found = re.search(r"\n\n(.*?)^(?:positional arguments|options|subcommands):", out, flags=re.MULTILINE | re.DOTALL)
    assert found, out
    return " ".join(found.group(1).split())


def option_text(command: str, option: str, capsys: pytest.CaptureFixture[str]) -> str:
    out = help_of((command,), capsys)
    found = re.search(rf"^  {option}[ ,](.*?)(?=^  -|\Z)", out, flags=re.MULTILINE | re.DOTALL)
    assert found, out
    return " ".join(found.group(1).split())


def top_level_rows(capsys: pytest.CaptureFixture[str]) -> dict[str, str]:
    """Each command `webench --help` lists, with its text."""
    listed = help_of((), capsys).split("\nsubcommands:\n")[1]
    rows = re.findall(r"^    (\S+)(.*?)(?=^    \S|\Z)", listed, flags=re.MULTILINE | re.DOTALL)
    return {name: " ".join(text.split()) for name, text in rows}


def command_models(
    model: type[BaseModel], path: tuple[str, ...] = ()
) -> Iterator[tuple[tuple[str, ...], type[BaseModel]]]:
    """Every command and group below ``model``, by the path a user types."""
    for name, field in model.model_fields.items():
        for arg in get_args(field.annotation):
            if isinstance(arg, type) and issubclass(arg, BaseModel):
                below = (*path, (field.alias or name).replace("_", "-"))
                yield below, arg
                yield from command_models(arg, below)


@pytest.mark.parametrize(("check_ok", "code"), [(True, 0), (False, 1)])
@pytest.mark.parametrize(
    ("tool", "split", "message"),
    [
        (
            "search",
            "test",
            "no search question in this suite matches --split test (and any --labels, --ids, --tier-hint)",
        ),
        (
            "research",
            "pick",
            "no research question in this suite matches --split pick (and any --labels, --ids, --tier-hint)",
        ),
    ],
)
def test_a_dry_run_that_matches_no_question_names_the_tool_and_split(
    fake: FakeApi, capsys: pytest.CaptureFixture[str], tool: str, split: str, message: str, check_ok: bool, code: int
) -> None:
    fake.check_ok = check_ok
    exit_code, out = dry_run(capsys, tool, split)
    assert message in out
    assert "cost unknown" not in out and "nothing left to run" not in out
    assert "judge keys" in out and "VALAR_API_KEY looked up" in out
    assert exit_code == code


@pytest.mark.parametrize(("check_ok", "code"), [(True, 0), (False, 1)])
@pytest.mark.parametrize("final", [{"ok": 3, "vendor_error": 1}, {"ok": 4}, {"vendor_error": 2}])
def test_a_dry_run_says_nothing_is_left_only_when_no_call_of_any_kind_is(
    fake: FakeApi, capsys: pytest.CaptureFixture[str], final: dict[str, int], check_ok: bool, code: int
) -> None:
    fake.check_ok = check_ok
    fake.already_done = real_api.StatusCounts(**final)
    exit_code, out = dry_run(capsys)
    assert NOTHING_LEFT in out
    assert "question in this suite matches" not in out and "cost unknown" not in out
    assert "judge keys" in out and "VALAR_API_KEY looked up" in out
    assert exit_code == code

    # The same folder with the vendor's answers saved and three still to be written up.
    fake.rows = [
        real_api.VendorConfigPlan(vendor_config="exa.search@high", calls=0, estimated_cost_usd=0, estimated_seconds=0)
    ]
    fake.answer_writer_calls = 3
    fake.total_usd = 0.25
    exit_code, out = dry_run(capsys)
    assert "nothing left" not in out and "question in this suite matches" not in out
    assert re.search(r"^Total: .*\$0\.25", out, flags=re.MULTILINE), out
    assert "judge keys" in out and "VALAR_API_KEY looked up" in out
    assert exit_code == code


@pytest.mark.usefixtures("wide")
def test_exactly_the_commands_that_take_a_spend_cap_say_they_spend_money(capsys: pytest.CaptureFixture[str]) -> None:
    models = dict(command_models(Webench))
    assert {path for path, model in models.items() if "max_usd" in model.model_fields} == SPENDING
    assert models.keys() >= SPENDING_GROUPS

    texts = {path: command_text(path, capsys) for path in models}
    says_so = {path for path, text in texts.items() if "spends money" in text.lower()}
    assert says_so == SPENDING | SPENDING_GROUPS

    rows = top_level_rows(capsys)
    assert rows.keys() == {path[0] for path in models}
    assert {name for name, text in rows.items() if "spends money" in text.lower()} == {
        "run",
        "judge",
        "judge-check",
        "validate",
        "agent",
        "release",
    }

    for text in (texts[("validate",)], rows["validate"]):
        assert re.search(r"\breplay\b[^.]*\bfree\b|\bfree\b[^.]*\breplay\b", text), text


@pytest.mark.usefixtures("wide")
@pytest.mark.parametrize(
    ("command", "option", "facts"),
    [
        # One sentence says that judging is left out of the total.
        (
            "run",
            "--dry-run",
            [r"(?i)(?=[^.]*\bjudg)(?=[^.]*\btotal\b)(?=[^.]*(\bnot\b|n't\b|\bwithout\b|\bexclud|\bleaves? out\b))"],
        ),
        ("run", None, [r"\bwebench judge\b(?!-)"]),
        ("run", "--vendor-configs", [r"--dry-run\b", r"\bvendor_configs\.toml\b"]),
        ("judge", None, [r"\bwebench board\b"]),
        ("agent", "--max-usd", [r"(?i)\brefused\b", r"(?i)\bwithout\b", r"--harness\b", r"(?i)\bno (spend )?cap\b"]),
        # harness_configs.toml is the one that goes with --harness, not the other way round.
        (
            "agent",
            "--model",
            [
                r"\bagent_configs\.toml\b",
                r"\bharness_configs\.toml[^.;]*--harness\b|--harness\b[^.;]*\bharness_configs",
            ],
        ),
    ],
)
def test_help_states_what_a_reader_needs_before_running(
    capsys: pytest.CaptureFixture[str], command: str, option: str | None, facts: list[str]
) -> None:
    text = option_text(command, option, capsys) if option else command_text((command,), capsys)
    assert [fact for fact in facts if not re.search(fact, text)] == [], text
