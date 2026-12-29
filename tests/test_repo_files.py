"""The repo's own vendor_configs.toml and suites load, and match the site's tiers."""

import tomllib
from importlib.metadata import requires

from tests.vendor_fakes import VENDOR_CONFIGS
from webench.config import load_vendor_configs
from webench.datasets import DATA_SETS, load_prompts, load_suite
from webench.vendors.prices import price_for
from webench.vendors.research_request import STORED_SETTINGS

REPO_VENDOR_CONFIGS = DATA_SETS.parent / "vendor_configs.toml"

V2_FILE_NAMES = ("scale_r21", "scale_r22", "scale_s21", "scale_s22", "top100_ids", "top150_")


def test_repo_vendor_configs_are_the_sites_tiers() -> None:
    repo = load_vendor_configs(REPO_VENDOR_CONFIGS)
    fixture = load_vendor_configs(VENDOR_CONFIGS)
    assert repo == fixture  # same writer, limits and hashes as the tested fixture


def test_every_nimble_research_config_names_what_an_account_would_decide() -> None:
    configs = load_vendor_configs(REPO_VENDOR_CONFIGS).configs.values()
    nimble = [config for config in configs if (config.vendor, config.tool) == ("nimble", "research")]
    assert [config.tier for config in nimble] == ["low", "medium", "high"]
    for config in nimble:
        assert config.params["effort"] == config.tier
        options = config.params["provider_options"]
        assert set(options) == STORED_SETTINGS["nimble"]
        assert options["trust_mode"] == "full_trust"  # what a new account gets
        assert config.price_usd == price_for(config)  # WebRouter estimates no call with provider_options


def test_repo_suites_load() -> None:
    suites = sorted(path.stem for path in (DATA_SETS / "suites").glob("*.toml"))
    for name in suites:
        assert load_prompts(load_suite(name))


def test_the_v2_questions_are_not_in_the_repo() -> None:
    files = [path.name for path in DATA_SETS.rglob("*") if path.is_file()]
    assert not [name for name in files if name.startswith(V2_FILE_NAMES)]
    assert not (DATA_SETS / "suites" / "v2-search.toml").exists()


def test_installed_webench_requires_the_locked_webrouter_revision() -> None:
    lock = tomllib.loads((REPO_VENDOR_CONFIGS.parent / "uv.lock").read_text())
    package = next(p for p in lock["package"] if p["name"] == "webrouter")
    if "git" in package["source"]:
        repo, revision = package["source"]["git"].split("#")
        requirement = f"webrouter@git+{repo.split('?')[0]}@{revision}"
    else:
        requirement = f"webrouter=={package['version']}"
    assert requirement in [r.replace(" ", "") for r in requires("webench") or []]
