"""Vendor configs, their hashes, and the run hash.

The pinned values are ``hashing``'s one definition (16 hex chars, ``"v": 1``, suite by file sha256s)."""

from pathlib import Path

import pytest

from tests.fixtures import WRITER
from tests.vendor_fakes import EXA_HIGH, PARALLEL_RESEARCH_LOW, PROMPT_SHA256, VENDOR_CONFIGS
from webench.config import VendorConfig, load_vendor_configs
from webench.datasets import PromptFile, Suite
from webench.errors import InvalidVendorConfigs, UnknownVendorConfig
from webench.hashing import run_hash, vendor_config_hash

R21 = "9f23f4e8daedbccd9980bded508c072e8cd12192aa3877b34f2efd04bfcd3ef7"
R22 = "a2337c688a058335c46d7c6347e7ee51e144c816bba85f52628dff2154c1a42b"
SUITE = Suite(
    name="v2-research",
    files=[
        PromptFile(path="webrouter-v2/scale_r21.questions.jsonl", sha256=R21, tools=["research"]),
        PromptFile(path="webrouter-v2/scale_r22.questions.jsonl", sha256=R22, tools=["research"]),
    ],
)


def test_name() -> None:
    assert EXA_HIGH.name == "exa.search@high"
    assert PARALLEL_RESEARCH_LOW.name == "parallel.research@low"


def test_config_hash_is_stable_and_canonical() -> None:
    assert vendor_config_hash(EXA_HIGH, WRITER) == "791a603f4912d338"
    reordered = EXA_HIGH.model_copy(update={"params": {"effort": "high", "search_depth": "fast", "max_results": 10}})
    assert vendor_config_hash(reordered, WRITER) == "791a603f4912d338"
    low_effort = EXA_HIGH.model_copy(update={"params": {**EXA_HIGH.params, "effort": "low"}})
    assert vendor_config_hash(low_effort, WRITER) != "791a603f4912d338"


def test_name_not_in_hash() -> None:
    renamed = EXA_HIGH.model_copy(update={"tier": "low"})
    assert vendor_config_hash(renamed, WRITER) == "542d5ca082b34c69"
    assert vendor_config_hash(EXA_HIGH.model_copy(update={"timeout_s": 30.0}), WRITER) == "791a603f4912d338"


def test_search_hash_includes_answer_writer() -> None:
    other = WRITER.model_copy(update={"model": "claude-opus-5-5"})
    assert vendor_config_hash(EXA_HIGH, other) == "be8f1667151eaa7f"
    assert vendor_config_hash(PARALLEL_RESEARCH_LOW, WRITER) == "566f6e04875d791d"
    assert vendor_config_hash(PARALLEL_RESEARCH_LOW, other) == "566f6e04875d791d"


def test_run_hash_ignores_vendor_configs_and_limit() -> None:
    assert run_hash(SUITE, WRITER) == "87c231a7f9c1863e"
    reversed_files = SUITE.model_copy(update={"files": list(reversed(SUITE.files))})
    assert run_hash(reversed_files, WRITER) == "87c231a7f9c1863e"
    assert run_hash(SUITE, WRITER.model_copy(update={"model": "claude-opus-5-5"})) == "e17bf39b7dcd51a2"


def test_site_configs_load() -> None:
    vc = load_vendor_configs(VENDOR_CONFIGS)
    assert len(vc.configs) == 39
    assert len(vc.select(None, tool="search")) == 18
    # the site's 15, Exa's agent 2, Exa read by the writer's 3; ultra2x is opt-in
    assert len(vc.select(None, tool="research")) == 20
    assert len(vc.select(None, tool="research", opted_in=["parallel.research@high.ultra2x"])) == 21
    assert vc.answer_writer.prompt_sha256 == PROMPT_SHA256
    assert vc.concurrency["exa"] == 8
    exa = vc.by_name("exa.search@high")
    assert exa.params == {"max_results": 10, "search_depth": "fast", "effort": "high"}
    assert set(vc.configs) == {vendor_config_hash(c, vc.answer_writer) for c in vc.configs.values()}
    assert [c.name for c in vc.select(["you.research@low", "exa.search@low"])] == ["you.research@low", "exa.search@low"]
    assert vc.by_name("parallel.research@high").timeout_s == 3600
    assert vc.by_name("parallel.research@low").timeout_s == 1800
    assert vc.by_name("linkup.search@high").params == {"max_results": 10, "effort": "high"}
    assert vc.by_name("firecrawl.search@base").params == {"max_results": 10}
    assert {tier: vc.by_name(f"perplexity.search@{tier}").params for tier in ("low", "high")} == {
        tier: {"max_results": 10, "search_depth": "fast", "effort": tier} for tier in ("low", "high")
    }
    assert vc.by_name("perplexity.research@medium").params == {"effort": "medium"}


def _write(tmp_path: Path, extra: str) -> Path:
    base = VENDOR_CONFIGS.read_text().split("[[vendor_config]]")[0]
    p = tmp_path / "vendor_configs.toml"
    p.write_text(base + extra)
    return p


def test_unknown_param_or_vendor_rejected(tmp_path: Path) -> None:
    bad_param = '[[vendor_config]]\nvendor = "exa"\ntool = "search"\ntier = "low"\nparams = { foo = 1 }\n'
    with pytest.raises(InvalidVendorConfigs):
        load_vendor_configs(_write(tmp_path, bad_param))
    jina_research = '[[vendor_config]]\nvendor = "jina"\ntool = "research"\ntier = "low"\nparams = {}\n'
    with pytest.raises(InvalidVendorConfigs):
        load_vendor_configs(_write(tmp_path, jina_research))


@pytest.mark.parametrize(
    "params", ['{ effort = "extreme" }', '{ search_depth = "ultra" }'], ids=["effort", "search_depth"]
)
def test_bad_param_value_rejected(tmp_path: Path, params: str) -> None:
    entry = f'[[vendor_config]]\nvendor = "exa"\ntool = "search"\ntier = "low"\nparams = {params}\n'
    with pytest.raises(InvalidVendorConfigs):
        load_vendor_configs(_write(tmp_path, entry))


@pytest.mark.parametrize(
    "params",
    ["{ max_results = inf }", "{ max_results = nan }", "{ include_domains = [2026-01-01] }"],
    ids=["inf", "nan", "date"],
)
def test_param_value_that_cant_be_hashed_rejected(tmp_path: Path, params: str) -> None:
    entry = f'[[vendor_config]]\nvendor = "exa"\ntool = "search"\ntier = "low"\nparams = {params}\n'
    with pytest.raises(InvalidVendorConfigs, match=r"exa\.search@low: a param's value can't be hashed"):
        load_vendor_configs(_write(tmp_path, entry))


@pytest.mark.parametrize("params", ['{ effort = ["high"] }', "{ effort = { level = 1 } }"], ids=["list", "table"])
def test_param_value_of_the_wrong_type_rejected(tmp_path: Path, params: str) -> None:
    entry = f'[[vendor_config]]\nvendor = "parallel"\ntool = "research"\ntier = "low"\nparams = {params}\n'
    with pytest.raises(InvalidVendorConfigs, match="effort"):
        load_vendor_configs(_write(tmp_path, entry))


@pytest.mark.parametrize("limit", ['"four"', "[4]"], ids=["text", "list"])
def test_concurrency_that_isnt_a_number_rejected(tmp_path: Path, limit: str) -> None:
    path = _write(tmp_path, "")
    path.write_text(path.read_text().replace("[concurrency]\n", f"[concurrency]\nodd = {limit}\n", 1))
    with pytest.raises(InvalidVendorConfigs, match=r"vendor_configs\.toml"):
        load_vendor_configs(path)


@pytest.mark.parametrize("limit", ["0", "-1", "2.5", "true"], ids=["zero", "negative", "fraction", "boolean"])
def test_concurrency_below_one_rejected(tmp_path: Path, limit: str) -> None:
    """At 0 the run would wait forever on that vendor's turn; a dry run can't show it."""
    path = _write(tmp_path, "")
    path.write_text(path.read_text().replace("[concurrency]\n", f"[concurrency]\nodd = {limit}\n", 1))
    with pytest.raises(InvalidVendorConfigs, match=r"1 or more; got odd = "):
        load_vendor_configs(path)


def test_concurrency_that_isnt_a_table_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path, "")
    text = path.read_text()
    table = text[text.index("[concurrency]") :]
    path.write_text("concurrency = 4\n" + text.replace(table, ""))
    with pytest.raises(InvalidVendorConfigs, match="table"):
        load_vendor_configs(path)


@pytest.mark.parametrize("max_results", ['"ten"', "0", "-3", "2.5"], ids=["text", "zero", "negative", "fraction"])
def test_direct_vendor_max_results_that_isnt_a_count_rejected(tmp_path: Path, max_results: str) -> None:
    """Nothing else checks a direct vendor's params: a bad one would fail every call as the vendor's error."""
    params = f"{{ max_results = {max_results} }}"
    entry = f'[[vendor_config]]\nvendor = "jina"\ntool = "search"\ntier = "base"\nparams = {params}\n'
    with pytest.raises(InvalidVendorConfigs, match="max_results"):
        load_vendor_configs(_write(tmp_path, entry))


def test_a_config_named_twice_is_selected_once() -> None:
    """Twice in the selection would be two paid calls per prompt for one counted answer."""
    vc = load_vendor_configs(VENDOR_CONFIGS)
    twice = vc.select(["exa.search@high", "exa.search@low", "exa.search@high"], tool="search")
    assert [c.name for c in twice] == ["exa.search@high", "exa.search@low"]


def test_duplicate_name_rejected(tmp_path: Path) -> None:
    entry = '[[vendor_config]]\nvendor = "exa"\ntool = "search"\ntier = "high"\nparams = { max_results = 10 }\n'
    with pytest.raises(InvalidVendorConfigs):
        load_vendor_configs(_write(tmp_path, entry + "\n" + entry.replace("10", "5")))


def test_missing_prompt_file_rejected(tmp_path: Path) -> None:
    with pytest.raises(InvalidVendorConfigs):
        load_vendor_configs(VENDOR_CONFIGS, statics=tmp_path)


def test_by_name_unknown_raises() -> None:
    vc = load_vendor_configs(VENDOR_CONFIGS)
    with pytest.raises(UnknownVendorConfig):
        vc.by_name("exa.search@max")


def test_name_base_tier() -> None:
    assert VendorConfig(vendor="brave", tool="search", tier="base").name == "brave.search@base"
