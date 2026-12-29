"""The experiment file of ``webench try``: a complete one is read as written, and one that could never be carried out,
or not twice the same way, is refused before anything is asked."""

from pathlib import Path

import pytest

from webench.errors import InvalidExperiment
from webench.trial.experiment import Experiment, load_experiment

COMMIT = "92f6816e0c1d4b7a9e3f5a6b7c8d9e0f1a2b3c4d"
HEAD = """\
description = "Two made-up builds against today's."
suite = "fresh"
limit = 40
harness = "claude-code"
models = ["claude-sonnet-5-5", "claude-opus-5-5"]
max_usd = 25.0
earlier = ["runs/agent/earlier"]
"""
TODAY = """
[today]
name = "today"
webrouter = "webrouter[all]==0.20.0"
release = "0.20.0"
must_serve = ["search", "extract"]
"""
FIRST = """
[[changes]]
name = "first"
webrouter = "webrouter[all]==0.21.0"
release = "0.21.0"
best_gain = { latency_s = -0.1 }
best_gain_source = "the maker's notes"
"""
SECOND = f"""
[[changes]]
name = "second"
server = "webrouter-nimble-only"
webrouter = "webrouter[all] @ git+https://github.com/acme/webrouter@{COMMIT}"
release = "0.22.0"
must_serve = ["search"]
drops = ["extract"]
best_gain = {{ quality = 0.03, total_cost_usd = -0.2 }}
best_gain_source = "ten made-up answers"
"""
TODAYS_BUILD = '"webrouter[all]==0.20.0"'
LAST_BUILD = f'"webrouter[all] @ git+https://github.com/acme/webrouter@{COMMIT}"'
LAST_GAIN = "{ quality = 0.03, total_cost_usd = -0.2 }"


def written(tmp_path: Path, *swaps: tuple[str, str]) -> Path:
    """The complete file with each ``(written, instead)`` swapped."""
    text = HEAD + TODAY + FIRST + SECOND
    for before, after in swaps:
        assert text.count(before) == 1, before
        text = text.replace(before, after)
    path = tmp_path / "experiment.toml"
    path.write_text(text)
    return path


def is_read(path: Path) -> bool:
    """False when it is refused, which always names the file first."""
    try:
        read = load_experiment(path)
    except InvalidExperiment as refused:
        assert str(refused).startswith(str(path))
        return False
    assert isinstance(read, Experiment)
    return True


def test_reads_a_complete_file_and_fills_in_the_defaults(tmp_path: Path) -> None:
    read = load_experiment(written(tmp_path))
    assert (read.suite, read.limit, read.ids) == ("fresh", 40, ())
    assert (read.harness, read.models) == ("claude-code", ("claude-sonnet-5-5", "claude-opus-5-5"))
    assert (read.max_usd, read.earlier) == (25.0, (Path("runs/agent/earlier"),))
    assert (read.at_once, read.repeats, read.min_keep_chance, read.choose_by) == (2, 1, 0.5, None)
    assert (read.rule, read.seed) == (Path("change_rule.toml"), 0)

    assert (read.today.name, read.today.webrouter, read.today.release) == ("today", "webrouter[all]==0.20.0", "0.20.0")
    assert (read.today.server, read.today.server_setup) == ("webrouter-mcp", "default")
    assert (read.today.must_serve, read.today.drops) == (("search", "extract"), ())

    first, second = read.changes
    assert (first.name, second.name) == ("first", "second")
    assert (first.best_gain, first.best_gain_source) == ({"latency_s": -0.1}, "the maker's notes")
    assert (first.server, first.server_setup, first.must_serve, first.drops) == ("webrouter-mcp", "default", (), ())
    assert second.webrouter == f"webrouter[all] @ git+https://github.com/acme/webrouter@{COMMIT}"
    assert (second.server, second.must_serve, second.drops) == ("webrouter-nimble-only", ("search",), ("extract",))
    assert second.best_gain == {"quality": 0.03, "total_cost_usd": -0.2}


@pytest.mark.parametrize(
    "swaps",
    [
        pytest.param(None, id="no file"),
        pytest.param([("limit = 40", "limit = ")], id="not TOML"),
        pytest.param([("limit = 40", 'limit = 40\ncolour = "red"')], id="unknown key"),
        pytest.param([('release = "0.21.0"', 'release = "0.21.0"\ncolour = "red"')], id="unknown key of a change"),
        pytest.param([("max_usd = 25.0\n", "")], id="no max_usd"),
        pytest.param([(TODAY, "")], id="no today"),
        pytest.param([('best_gain_source = "ten made-up answers"\n', "")], id="a change without its source"),
    ],
)
def test_refuses_a_file_that_cannot_be_read_and_names_it(tmp_path: Path, swaps: list[tuple[str, str]] | None) -> None:
    path = tmp_path / "none.toml" if swaps is None else written(tmp_path, *swaps)
    with pytest.raises(InvalidExperiment) as refused:
        load_experiment(path)
    assert str(refused.value).startswith(str(path))


@pytest.mark.parametrize("side", [TODAYS_BUILD, LAST_BUILD], ids=["today", "last change"])
@pytest.mark.parametrize(
    ("build", "pinned"),
    [
        ("webrouter[all]==0.20.0", True),
        ("webrouter==0.20.0", True),
        (f"webrouter[all] @ git+https://github.com/acme/webrouter@{COMMIT}", True),
        ("webrouter[all] @ git+https://github.com/acme/webrouter@main", False),
        ("webrouter[all] @ git+https://github.com/acme/webrouter@92f6816e", False),
        (f"webrouter[all] @ git+https://github.com/acme/webrouter@{COMMIT[:39]}", False),
        (f"webrouter[all] @ git+https://github.com/acme/webrouter@{COMMIT}0", False),
        (f"webrouter[all] @ git+https://github.com/acme/webrouter@{'g' * 40}", False),
        ("webrouter[all] @ git+https://github.com/acme/webrouter", False),
        ("webrouter[all]>=0.20", False),
        ("webrouter[all]~=0.20.0", False),
        ("webrouter[all]==0.20.*", False),
        ("webrouter[all]==", False),
        ("webrouter", False),
        ("", False),
    ],
)
def test_takes_only_a_build_pinned_to_a_version_or_a_full_commit(
    tmp_path: Path, side: str, build: str, pinned: bool
) -> None:
    assert is_read(written(tmp_path, (side, f'"{build}"'))) is pinned


@pytest.mark.parametrize(
    ("gain", "possible"),
    [
        ("{ latency_s = -0.1 }", True),
        ("{ latency_s = -0.999 }", True),
        ("{ latency_s = -1 }", False),
        ("{ latency_s = -1.5 }", False),
        ("{ latency_s = 0 }", False),
        ("{ latency_s = 0.1 }", False),
        ("{ latency_s = nan }", False),
        ("{ total_cost_usd = -0.001 }", True),
        ("{ total_cost_usd = -0.999 }", True),
        ("{ total_cost_usd = -1 }", False),
        ("{ total_cost_usd = 0 }", False),
        ("{ total_cost_usd = 0.1 }", False),
        ("{ quality = 1 }", True),
        ("{ quality = 0.001 }", True),
        ("{ quality = 1.01 }", False),
        ("{ quality = 0 }", False),
        ("{ quality = -0.02 }", False),
        ("{ quality = nan }", False),
        ("{ quality = 0.03, latency_s = 0.1 }", False),
        ("{ latency_s = -0.1, quality = -0.02 }", False),
        ("{ web_calls = -0.1 }", False),
        ("{}", False),
    ],
)
def test_takes_only_a_best_gain_that_is_a_gain_and_possible(tmp_path: Path, gain: str, possible: bool) -> None:
    assert is_read(written(tmp_path, (LAST_GAIN, gain))) is possible


@pytest.mark.parametrize(
    ("swaps", "allowed"),
    [
        pytest.param([('name = "second"', 'name = "first"')], False, id="two changes of one name"),
        pytest.param([('name = "second"', 'name = "today"')], False, id="a change named as today"),
        pytest.param([('name = "second"', 'name = "0.22-rc_1"')], True, id="every sign a name may have"),
        pytest.param([('name = "second"', 'name = "Second"')], False, id="capital letter"),
        pytest.param([('name = "second"', 'name = "-second"')], False, id="starts with a dash"),
        pytest.param([('name = "second"', 'name = ".second"')], False, id="starts with a dot"),
        pytest.param([('name = "second"', 'name = "_second"')], False, id="starts with an underscore"),
        pytest.param([('name = "second"', 'name = "sec ond"')], False, id="space"),
        pytest.param([('name = "second"', 'name = "../second"')], False, id="path"),
        pytest.param([('name = "second"', 'name = "sécond"')], False, id="accent"),
        pytest.param([('name = "second"', 'name = "second\\n"')], False, id="ends with a line break"),
        pytest.param([('name = "second"', 'name = ""')], False, id="no name"),
        pytest.param([('name = "today"', 'name = "To day"')], False, id="today badly named"),
        pytest.param([(FIRST, "")], True, id="one change"),
        pytest.param([("limit = 40", "limit = 40\nchanges = []"), (FIRST, ""), (SECOND, "")], False, id="no change"),
        pytest.param([(', "claude-opus-5-5"]', "]")], True, id="one model"),
        pytest.param([('["claude-sonnet-5-5", "claude-opus-5-5"]', "[]")], False, id="no model"),
        pytest.param([('"claude-opus-5-5"]', '"claude-sonnet-5-5"]')], False, id="a model twice"),
        pytest.param([('["runs/agent/earlier"]', "[]")], False, id="no earlier folder"),
        pytest.param([("limit = 40", 'ids = ["q1", "q2"]')], True, id="ids alone"),
        pytest.param([("limit = 40", 'limit = 40\nids = ["q1", "q2"]')], False, id="ids and limit"),
        pytest.param([("limit = 40", 'ids = ["q1", "q2", "q1"]')], False, id="an id twice"),
        pytest.param([('"ten made-up answers"', '""')], False, id="a gain from nowhere"),
        pytest.param([('release = "0.20.0"', 'release = "0.20.0"\ndrops = ["extract"]')], False, id="today drops"),
    ],
)
def test_refuses_a_trial_that_could_never_be_carried_out(
    tmp_path: Path, swaps: list[tuple[str, str]], allowed: bool
) -> None:
    assert is_read(written(tmp_path, *swaps)) is allowed
