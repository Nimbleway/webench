"""The API contract the CLI relies on: request checks, dry-run checks, exit codes, keys. No network, no keys."""

import os
from pathlib import Path

import pytest

from webench import api
from webench.answer_writer import key_env
from webench.api import Check, JudgeOutcome, RunOutcome, RunRequest, StatusCounts
from webench.api.runtime import _export
from webench.api.setup import RunSetup, run_setup
from webench.errors import IdsFileMissing, IdsFileWithoutIdColumn, SuiteRequired, UnknownLabel
from webench.hashing import file_sha256
from webench.rules import select_prompts
from webench.vendors.keys import vendor_key_missing

RUN_DIR = Path("runs/v3/v2-research-0123abcd")


def outcome(**counts: int) -> RunOutcome:
    return RunOutcome(run_dir=RUN_DIR, counts=StatusCounts(**counts), rows=[], cost_usd=None)


# --- requests ---------------------------------------------------------------------------------------------------------


def test_new_run_needs_a_suite() -> None:
    with pytest.raises(SuiteRequired, match="--suite"):
        api.validate_request(RunRequest(tool="research"))


def test_a_resumed_run_needs_no_suite() -> None:
    api.validate_request(RunRequest(tool="research", run=RUN_DIR))


# --- exit codes ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("counts", "code"),
    [
        ({"ok": 4}, 0),
        ({"ok": 3, "vendor_error": 1}, 0),  # a vendor error is a final result, counted against the vendor config
        ({"ok": 3, "our_error": 1}, 1),
        ({"ok": 3, "pending": 1}, 1),
    ],
)
def test_run_exit_codes(counts: dict[str, int], code: int) -> None:
    assert api.exit_code_for_run(outcome(**counts)) == code


def test_run_exit_1_when_a_call_asked_for_never_ran() -> None:
    assert api.exit_code_for_run(outcome(ok=3).model_copy(update={"not_run": 1})) == 1


def test_judge_exit_1_when_unscored() -> None:
    done = JudgeOutcome(run_dir=RUN_DIR, scorer_version="web-evals-v1.0@1.0.0", scored=4, unscored=0)
    left = done.model_copy(update={"scored": 3, "unscored": 1, "first_error": "Parallel 402"})
    assert (api.exit_code_for_judge(done), api.exit_code_for_judge(left)) == (0, 1)


def test_dry_run_exit_1_on_failed_check() -> None:
    ok = [Check(name="vendor keys", ok=True, detail="exa, you"), Check(name="suite", ok=True, detail="sha256 ok")]
    assert api.exit_code_for_dry_run(ok) == 0
    assert api.exit_code_for_dry_run([*ok, Check(name="judge keys", ok=False, detail="VALAR_API_KEY missing")]) == 1


def test_missing_judge_keys_still_allow_run() -> None:
    assert not api.blocks_run([Check(name="judge keys", ok=False, detail="VALAR_API_KEY missing")])
    assert not api.blocks_run([Check(name="judge", ok=False, detail="web_evals doesn't import")])
    assert api.blocks_run([Check(name="vendor keys", ok=False, detail="EXA_API_KEY missing")])
    assert api.blocks_run([Check(name="answer writer", ok=False, detail="ANTHROPIC_API_KEY missing")])


@pytest.mark.parametrize(
    ("vendor", "key"),
    [("anthropic", "ANTHROPIC_API_KEY"), ("openai", "OPENAI_API_KEY"), ("deepseek", "DEEPSEEK_API_KEY")],
)
def test_answer_writer_key_uses_litellm_names(vendor: str, key: str) -> None:
    assert key_env(vendor) == key


# --- keys and ids -----------------------------------------------------------------------------------------------------


def test_vendor_keys_name_what_is_missing_never_the_value() -> None:
    assert vendor_key_missing("exa", {"EXA_API_KEY": "k" * 20}) is None
    assert vendor_key_missing("brave", {"BRAVE_API_KEY": "k" * 20}) is None  # either of brave's names
    assert vendor_key_missing("oxylabs", {"OXYLABS_USERNAME": "u"}) == ["OXYLABS_USERNAME", "OXYLABS_PASSWORD"]
    assert vendor_key_missing("exa", {"EXA_API_KEY": "  "}) == ["EXA_API_KEY"]


def test_redactor_hides_every_key_value() -> None:
    env = {"EXA_API_KEY": "exa-secret-value-123456", "OXYLABS_PASSWORD": "oxy-password-99", "HOME": "/Users/me"}
    redact = api.redactor(api.secret_values(env))
    assert (
        redact("401 for exa-secret-value-123456 and oxy-password-99 in /Users/me") == "401 for *** and *** in /Users/me"
    )


def test_export_makes_the_process_env_the_checked_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """The libraries read os.environ: they must call with the key the checks read, not a different shell value."""
    monkeypatch.setenv("EXA_API_KEY", "stale-shell-value")
    monkeypatch.delenv("YOU_API_KEY", raising=False)
    _export({"EXA_API_KEY": "checked-value", "YOU_API_KEY": "from-a-key-file"})
    assert (os.environ["EXA_API_KEY"], os.environ["YOU_API_KEY"]) == ("checked-value", "from-a-key-file")


def test_export_sets_braves_key_under_the_name_webrouter_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    """``BRAVE_API_KEY`` alone makes Brave keyed (``vendor_key_missing``), but WebRouter reads only
    ``BRAVE_SEARCH_API_KEY``: without it there, every Brave call fails as having no key."""
    monkeypatch.setattr(os, "environ", dict[str, str]())
    key = "-".join(("dummy", "brave", "0123456789"))
    _export({"BRAVE_API_KEY": key})
    assert os.environ["BRAVE_SEARCH_API_KEY"] == key
    _export({"BRAVE_API_KEY": key, "BRAVE_SEARCH_API_KEY": "its-own-value"})
    assert os.environ["BRAVE_SEARCH_API_KEY"] == "its-own-value"


def test_export_switches_webrouters_answer_cache_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """A repeated query answered from WebRouter's cache has no raw body for the judge and no price for a run."""
    monkeypatch.setenv("WEB_ROUTER_CACHE", "memory")
    _export({"WEB_ROUTER_CACHE": "memory"})
    assert "WEB_ROUTER_CACHE" not in os.environ


def test_read_ids_keeps_this_tools_rows(tmp_path: Path) -> None:
    path = tmp_path / "ids.csv"
    path.write_text("id,tool\nq1,search\nq2,research\nq3,\n")
    assert api.read_ids(path, "research") == {"q2", "q3"}
    path.write_text("question\nq1\n")
    with pytest.raises(IdsFileWithoutIdColumn, match="no id column"):
        api.read_ids(path, "search")
    with pytest.raises(IdsFileMissing, match="no such file"):
        api.read_ids(tmp_path / "missing.csv", "search")


def test_read_ids_reads_a_file_that_starts_with_a_byte_order_mark(tmp_path: Path) -> None:
    """A spreadsheet's "CSV UTF-8" export starts with one; its first column is still ``id``."""
    path = tmp_path / "ids.csv"
    path.write_bytes("\ufeffid,tool\nq1,search\nq2,research\n".encode())
    assert api.read_ids(path, "search") == {"q1"}


def test_suites_with_no_suites_folder_is_empty(tmp_path: Path) -> None:
    assert api.suites(tmp_path) == []


def test_new_run_folders_go_under_runs_v3(tmp_path: Path) -> None:
    assert api.runs_dir(tmp_path) == tmp_path / "runs" / "v3"


def test_secret_values_cover_every_vendor_credential_longest_first() -> None:
    """Every name a vendor's credentials use is redacted (not just *_API_KEY), and a value that contains another is
    masked whole, not left with the longer one's remainder."""
    env = {
        "OXYLABS_USERNAME": "oxy-user-name-1",
        "BRIGHTDATA_ZONE": "bright-zone-77",
        "EXA_API_KEY": "abcdefgh",
        "JINA_API_KEY": "abcdefgh-and-more",
        "HOME": "/Users/me-and-more",
    }
    assert api.secret_values(env) == ["abcdefgh-and-more", "oxy-user-name-1", "bright-zone-77", "abcdefgh"]
    redact = api.redactor(["abcdefgh", "abcdefgh-and-more"])  # in any order
    assert redact("abcdefgh-and-more, abcdefgh, oxy") == "***, ***, oxy"


# --- labels -----------------------------------------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DD = frozenset({"dd1", "dd2"})
KYC = frozenset({"kyc1", "kyc2"})
LABELS = """
finance = ["dd1", "dd2", "kyc1", "kyc2"]
gtm = ["gtm1"]
due_diligence = ["dd1", "dd2"]
kyc = ["kyc1", "kyc2"]
"""


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A repo root with one labelled research suite, ``s``."""
    folder = tmp_path / "data_sets" / "q"
    folder.mkdir(parents=True)
    questions = folder / "q.jsonl"
    ids = ["dd1", "dd2", "kyc1", "kyc2", "gtm1"]
    questions.write_text("".join(f'{{"id": "{i}", "tool": "research", "query": "Q", "split": "test"}}\n' for i in ids))
    (folder / "q.toml").write_text(f'source = "q.jsonl"\nsha256 = "{file_sha256(questions)}"\ntools = ["research"]\n')
    (folder / "labels.toml").write_text(LABELS)
    suites = tmp_path / "data_sets" / "suites"
    suites.mkdir()
    (suites / "s.toml").write_text('name = "s"\nmanifests = ["q/q.toml"]\nlabels = "q/labels.toml"\n')
    (tmp_path / "vendor_configs.toml").write_text((ROOT / "vendor_configs.toml").read_text())
    return tmp_path


def _setup(root: Path, **request: object) -> RunSetup:
    return run_setup(root, RunRequest(tool="research", suite="s", **request))


def test_labels_select_their_union_and_narrow_ids(root: Path) -> None:
    assert _setup(root).selection.ids is None
    assert _setup(root, labels=["due_diligence", "kyc"]).selection.ids == DD | KYC
    ids = root / "ids.csv"
    ids.write_text("id\ndd2\ngtm1\n")
    assert _setup(root, labels=["due_diligence"], ids=ids).selection.ids == frozenset({"dd2"})


def test_limit_applies_after_labels(root: Path) -> None:
    setup = _setup(root, labels=["kyc"], limit=2)
    selection = setup.selection
    picked = select_prompts(setup.prompts, vertical="research", ids=selection.ids, limit=selection.limit)
    assert [p.id for p in picked] == ["kyc1", "kyc2"]


def test_labels_are_a_filter_not_part_of_the_run_folder(root: Path) -> None:
    whole = _setup(root).run_dir
    assert _setup(root, labels=["finance"]).run_dir == whole == _setup(root, labels=["gtm"], limit=1).run_dir


def test_an_unknown_label_is_refused(root: Path) -> None:
    with pytest.raises(UnknownLabel, match="no label nope"):
        _setup(root, labels=["nope"])


def test_labels_given_but_empty_are_refused_not_the_whole_suite(root: Path) -> None:
    """`--labels ,` (or an empty variable) must not quietly run, and pay for, every prompt."""
    with pytest.raises(UnknownLabel, match="names no label"):
        _setup(root, labels=[])


@pytest.mark.parametrize("vendor", ["you-mcp", "exa-mcp", "parallel-mcp"])
def test_webrouters_hosted_mcp_providers_need_no_key(vendor: str) -> None:
    assert vendor_key_missing(vendor, {}) is None
