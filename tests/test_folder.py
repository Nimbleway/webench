"""The two hashes and opening a run folder."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import WRITER, FakeClock, config, prompts
from tests.runner_fakes import SUITE
from webench.errors import RunHashChanged, TierHintMismatch
from webench.hashing import canonical_json, run_hash, sha256_hex, vendor_config_hash
from webench.models import RunManifest, SuiteFile
from webench.store.folder import folder_name, open_run, run_folder_path

VERSIONS = {"webench": "0.1.0", "webrouter": "0.14.0"}


def spec_hash(obj: dict[str, Any]) -> str:
    """The definition in ``hashing``'s docstring, written out independently of the code."""
    text = json.dumps({"v": 1, **obj}, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


AW = {
    "vendor": "anthropic",
    "model": "claude-sonnet-5-5",
    "prompt_sha256": "0" * 64,
    "temperature": 1,
    "max_tokens": 1500,
    "results_chars": 30000,
}


def test_run_hash_is_canonical() -> None:
    assert canonical_json({"b": 1, "a": [1, "é"], "t": 0.0}) == '{"a":[1,"é"],"b":1,"t":0}'.encode()
    with pytest.raises(ValueError):
        canonical_json({"x": float("nan")})
    assert sha256_hex(b"") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

    h = run_hash(SUITE, WRITER)
    assert h == spec_hash({"suite": sorted(f.sha256 for f in SUITE.files), "ids": None, "answer_writer": AW})
    assert run_hash(SUITE.model_copy(update={"files": SUITE.files[::-1]}), WRITER) == h  # file order
    moved = [f.model_copy(update={"path": f"moved/{f.path}"}) for f in SUITE.files]
    assert run_hash(SUITE.model_copy(update={"files": moved}), WRITER) == h  # contents, not paths

    changed_file = [SUITE.files[0].model_copy(update={"sha256": "9" * 64}), SUITE.files[1]]
    assert run_hash(SUITE.model_copy(update={"files": changed_file}), WRITER) != h
    assert run_hash(SUITE, WRITER.model_copy(update={"prompt_sha256": "b" * 64})) != h
    ids = SuiteFile(path="webrouter-v2/top100_ids_2026-11-22.csv", sha256="3" * 64)
    assert run_hash(SUITE.model_copy(update={"ids_file": ids}), WRITER) != h


def test_vendor_config_hash_ignores_name() -> None:
    a = config("exa.search@high", max_results=10)
    h = vendor_config_hash(a, WRITER)
    expected = {"vendor": "exa", "tool": "search", "tier": "high", "params": {"max_results": 10}}
    assert h == spec_hash({**expected, "answer_writer": AW})
    assert vendor_config_hash(a.model_copy(update={"timeout_s": 30.0}), WRITER) == h
    assert vendor_config_hash(config("exa.search@high", max_results=20), WRITER) != h

    r = config("parallel.research@high")
    research: dict[str, Any] = {"vendor": "parallel", "tool": "research", "tier": "high", "params": {}}
    research["answer_writer"] = None
    assert vendor_config_hash(r, WRITER) == spec_hash(research)

    assert folder_name("v2-search", "0123456789abcdef") == "v2-search-01234567"
    assert folder_name("v2-search", "0123456789abcdef", "try1") == "v2-search-01234567-try1"


def test_open_run_writes_manifest_once(tmp_path: Path) -> None:
    a, b = config("exa.search@high"), config("tavily.search@high")
    ha, hb = vendor_config_hash(a, WRITER), vendor_config_hash(b, WRITER)
    path = run_folder_path(tmp_path, SUITE.name, run_hash(SUITE, WRITER))
    first = open_run(
        path, SUITE, prompts=prompts(3), answer_writer=WRITER, configs=[a], versions=VERSIONS, clock=FakeClock()
    )
    assert first.root == tmp_path / folder_name(SUITE.name, run_hash(SUITE, WRITER))
    m1 = RunManifest.model_validate_json(first.manifest.read_text())
    assert m1.run_hash == run_hash(SUITE, WRITER)
    assert m1.answer_writer == WRITER
    assert {h: e.name for h, e in m1.vendor_configs.items()} == {ha: "exa.search@high"}
    lines = first.prompts.read_text().splitlines()
    assert [json.loads(line)["id"] for line in lines] == ["q1", "q2", "q3"]
    prompts_bytes = first.prompts.read_bytes()

    second = open_run(
        path, SUITE, prompts=prompts(3), answer_writer=WRITER, configs=[a, b], versions=VERSIONS, clock=FakeClock()
    )
    assert second.root == first.root
    m2 = RunManifest.model_validate_json(second.manifest.read_text())
    assert sorted(m2.vendor_configs) == sorted([ha, hb])
    assert (m2.run_hash, m2.created_at, m2.files) == (m1.run_hash, m1.created_at, m1.files)
    assert second.prompts.read_bytes() == prompts_bytes

    raw = json.loads(first.manifest.read_text())
    first.manifest.write_text(json.dumps({**raw, "run_hash": "f" * 16}))
    with pytest.raises(RunHashChanged):
        open_run(
            path, SUITE, prompts=prompts(3), answer_writer=WRITER, configs=[a], versions=VERSIONS, clock=FakeClock()
        )


def test_open_run_never_adds_a_tier_table_to_a_folder_made_without_one(tmp_path: Path) -> None:
    """run.json's tier table is written when the folder is made, never after: a folder of every config stays one
    (its answers would be planned and counted by a table they weren't asked by), and a folder made with a table
    keeps the one it has."""
    a, b = config("exa.search@high"), config("tavily.search@high")
    table, other = {"high": frozenset({a.name})}, {"high": frozenset({b.name})}
    args: dict[str, Any] = {"prompts": prompts(1), "answer_writer": WRITER, "versions": VERSIONS, "clock": FakeClock()}

    plain = open_run(tmp_path / "plain", SUITE, configs=[a], **args)
    before = plain.manifest.read_bytes()
    with pytest.raises(TierHintMismatch, match="made without --tier-hint"):
        open_run(plain.root, SUITE, configs=[a, b], tier_hint=table, **args)
    assert plain.manifest.read_bytes() == before  # not the table, nor the config that run would have added

    tiered = open_run(tmp_path / "tiered", SUITE, configs=[a], tier_hint=table, **args)
    for later in (other, {}):  # the suite's table changed since, or the caller passed none
        open_run(tiered.root, SUITE, configs=[a], tier_hint=later, **args)
        assert RunManifest.model_validate_json(tiered.manifest.read_text()).tier_hint_asked() == table


@pytest.mark.parametrize("run_json", ["[]", "null", '"text"', "{not json"], ids=["list", "null", "string", "cut"])
def test_a_folder_whose_run_json_isnt_a_manifest_is_not_this_run(tmp_path: Path, run_json: str) -> None:
    """Another label's folder is looked at for this run's hash: one with a broken run.json is passed over."""
    rh = run_hash(SUITE, WRITER)
    other = tmp_path / folder_name(SUITE.name, rh, "other")
    other.mkdir()
    (other / "run.json").write_text(run_json)
    assert run_folder_path(tmp_path, SUITE.name, rh) == tmp_path / folder_name(SUITE.name, rh)
