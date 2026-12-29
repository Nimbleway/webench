"""`webench router compare-providers --final`: which rival, judges and questions it takes, and what the command prints.
Every question, source, judge, score, price and time here is made up: none is a measurement of the provider it stands
next to."""

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import WRITER
from tests.test_compare_providers import BETWEEN, HIGH, LOW, NO_BACKEND, RESEARCH, RULE, SERVER_WRITER, _config, _row
from tests.test_compare_providers import _request as _comparison
from tests.test_compare_providers import _run as _compared_run
from tests.test_named_first_choice import _table
from tests.test_provider_final import FIRST, GAMMA_BESIDE, SECOND, Group, Made, _edit, _request, _rule
from webench import api
from webench.cli import __main__ as cli
from webench.config import VendorConfig
from webench.errors import NoProviderVerdict, ProvidersAlreadyRead
from webench.hashing import vendor_config_hash
from webench.models import RunManifest
from webench.store import RunFolder
from webench.store.folder import manifest_entries


def _compare(request: api.ProviderFinalRequest, **more: Any) -> api.ProviderChoice:
    """The same run and rule, read without ``--final``."""
    return api.compare_providers(api.CompareProvidersRequest.model_validate({**request.model_dump(), **more}))


def _saved(run: Path) -> list[str]:
    return sorted(path.name for path in run.glob("*.json"))


def _measure(run: Path, rival: VendorConfig) -> None:
    """The run asked ``rival`` where it asked another one beside LOW, and got the same answers and scores."""
    folder = RunFolder(run)
    manifest = RunManifest.model_validate_json(folder.manifest.read_text())
    ((old_hash, old),) = [(key, entry) for key, entry in manifest.vendor_configs.items() if entry.name != LOW]
    entries = manifest_entries([_config(LOW), rival], SERVER_WRITER)
    folder.manifest.write_text(manifest.model_copy(update={"vendor_configs": entries}).model_dump_json())
    for path in (folder.responses, folder.verdicts(FIRST), folder.verdicts(SECOND)):
        lines = path.read_text().replace(old_hash, vendor_config_hash(rival, SERVER_WRITER))
        path.write_text(lines.replace(f'"{old.name}"', f'"{rival.name}"'))


UNSENDABLE = _config(HIGH).model_copy(update={"params": {**_config(HIGH).params, "max_results": 5}})


@pytest.mark.parametrize(
    ("rival", "without_key", "within_reach"),
    [
        (_config(BETWEEN), "tavily", _config(BETWEEN)),
        (_config(NO_BACKEND), "jina", _config(HIGH)),
        (UNSENDABLE, "jina", _config(HIGH)),
    ],
    ids=["no key for it", "no backend for it", "params no mode sends"],
)
def test_a_rival_users_cannot_get_is_refused_with_its_reason_and_uses_up_no_question(
    tmp_path: Path, rival: VendorConfig, without_key: str, within_reach: VendorConfig
) -> None:
    """The rival is well ahead with both judges. ``within_reach`` is what the same folder holds when it can be read."""
    request = _request(tmp_path, Made())
    _measure(request.run, rival)
    rule = request.rule.read_text()
    request.rule.write_text(f'without_key = ["{without_key}"]\n{rule}')
    with pytest.raises(NoProviderVerdict) as refused:
        api.read_provider_final(request)
    assert _saved(request.run) == ["run.json"]
    (plain,) = _compare(request).rivals
    assert (plain.rival, plain.word) == (rival.name, "NO")
    assert plain.why and plain.why.lower() in str(refused.value).lower()
    _measure(request.run, within_reach)
    request.rule.write_text(f'without_key = ["jina"]\n{rule}')
    final = api.read_provider_final(request)
    assert (final.rival, final.result) == (within_reach.name, "confirmed")


def _judged_by(request: api.ProviderFinalRequest, first: str, second: str) -> api.ProviderFinalRequest:
    """The same run and scores, by judges of these names."""
    run = RunFolder(request.run)
    for old, new in ((FIRST, first), (SECOND, second)):
        lines = run.verdicts(old).read_text()
        run.verdicts(old).unlink()
        run.verdicts(new).write_text(lines.replace(old, new))
    _edit(request.rule, SECOND, second)
    return request.model_copy(update={"scorer_version": first})


JUDGE, OTHER_JUDGE = "made-up-judge", "made-up-judge-large"  # one name starts with the other


@pytest.mark.parametrize(
    ("one_judge", "two_judges"),
    [
        ((JUDGE, f"{JUDGE}+no-exa+own-evidence"), (JUDGE, f"{OTHER_JUDGE}+no-exa+own-evidence")),
        ((f"{JUDGE}+no-exa+own-evidence", JUDGE), (f"{OTHER_JUDGE}+no-exa+own-evidence", JUDGE)),
        ((f"{JUDGE}+no-exa", f"{JUDGE}+no-nimble+any-left"), (f"{JUDGE}+no-exa", f"{OTHER_JUDGE}+no-exa")),
    ],
    ids=["the second left vendors out", "the first left vendors out", "both left vendors out"],
)
def test_a_judge_that_left_other_evidence_vendors_out_is_no_second_judge(
    tmp_path: Path, one_judge: tuple[str, str], two_judges: tuple[str, str]
) -> None:
    refused = _judged_by(_request(tmp_path / "one judge", Made()), *one_judge)
    with pytest.raises(NoProviderVerdict, match="judge"):
        api.read_provider_final(refused)
    assert _saved(refused.run) == ["run.json"]
    final = api.read_provider_final(_judged_by(_request(tmp_path / "two judges", Made()), *two_judges))
    assert (final.first_scorer_version, final.second_scorer_version) == two_judges
    assert final.result == "confirmed"


def _research_reading(folder: Path) -> Path:
    """The file of a plain reading that compared research answers."""
    folder.mkdir()
    rule = folder / "rule.toml"
    rule.write_text(RULE.replace("[search]", "[research]"))
    table = _table(folder / "previous.json", [_row(name, 0.6, 0.01, 30.0 + k) for k, name in enumerate(RESEARCH)])
    run = _compared_run(folder / "run", dict(zip(RESEARCH, (60, 66), strict=True)), tool="research", writer=WRITER)
    reading = api.compare_providers(_comparison(rule, table, run).model_copy(update={"tool": "research"}))
    assert reading.compared
    return run / f"provider_choice-{RESEARCH[0]}.json"


def _asked(alpha: int, beta: int) -> Made:
    return Made(groups=(Group("alpha", alpha), Group("beta", beta)), final={"questions": str(alpha + beta)})


@pytest.mark.parametrize(
    ("compared", "today", "word", "file"),
    [
        (_asked(5, 5), None, "STILL IN", f"provider_choice-{LOW}.json"),
        (_asked(40, 20), HIGH, "NO", f"provider_choice-{HIGH}.json"),
    ],
    ids=["a first look at today's choice", "a verdict against another choice of today"],
)
def test_the_final_test_needs_questions_no_plain_reading_has_compared(
    tmp_path: Path, compared: Made, today: str | None, word: str, file: str
) -> None:
    """A first look needs 10 questions. The final test itself is always read against LOW."""
    read_before = _request(tmp_path / "read before", compared)
    plain = _compare(read_before, today=today)
    assert (plain.compared, [one.word for one in plain.rivals]) == (True, [word])
    with pytest.raises(ProvidersAlreadyRead, match=re.escape(file)):
        api.read_provider_final(read_before)
    assert _saved(read_before.run) == [file, "run.json"]

    not_compared = _request(tmp_path / "not compared", _asked(5, 4))
    assert [one.word for one in _compare(not_compared, today=today).rivals] == ["NO VERDICT"]
    other_tool = _research_reading(tmp_path / "research")
    (not_compared.run / other_tool.name).write_bytes(other_tool.read_bytes())
    assert api.read_provider_final(not_compared).questions == 9

    read_after = _request(tmp_path / "read after", compared)
    assert api.read_provider_final(read_after).today == LOW
    assert _compare(read_after, today=today).rivals == plain.rivals


SURE = (0.0, 0.0)  # no wobble, so that every mean is as written


@pytest.mark.parametrize(
    ("groups", "final", "shared", "changes", "shown"),
    [
        (
            (Group("alpha", 50, 8, 5, SURE), Group("beta", 20, 2, 2, SURE), Group("gamma", 20, -30, -20, SURE)),
            GAMMA_BESIDE,
            ("alpha", "gamma"),
            (6.0, 4.0, 5.0),
            {"alpha": (40, 8.0, 5.0), "beta": (20, 2.0, 2.0), "beside": (20, -20.5, -13.75)},
        ),
        (
            (Group("alpha", 20, -30, -20, SURE), Group("beta", 50, 8, 5, SURE), Group("gamma", 20, 2, 2, SURE)),
            {"deciding": '["beta", "gamma"]', "beside": '["alpha"]'},
            ("beta", "alpha"),
            (6.0, 4.0, 5.0),
            {"beta": (40, 8.0, 5.0), "gamma": (20, 2.0, 2.0), "beside": (20, -20.5, -13.75)},
        ),
        (
            (Group("alpha", 40, 12, 6, SURE), Group("beta", 30, 0, -3, SURE)),
            {},
            ("alpha", "beta"),
            (7.0, 2.25, 4.625),
            {"alpha": (40, 10.5, 4.875), "beta": (30, 2.0, -1.5)},
        ),
    ],
    ids=["deciding, then beside", "beside, then deciding", "two deciding sources"],
)
def test_a_question_of_several_sources_is_one_question_and_never_decides_when_one_is_beside(
    tmp_path: Path,
    groups: tuple[Group, ...],
    final: dict[str, str],
    shared: tuple[str, str],
    changes: tuple[float, ...],
    shown: dict[str, tuple[int, float, float]],
) -> None:
    """The first 10 questions of the two ``shared`` sources are the same ones, and the rival's points differ by listing:
    each such question counts with the mean of both. 60 different questions decide."""
    request = _request(tmp_path, Made(groups=groups))
    source, also = shared
    for q in range(10):
        _edit(RunFolder(request.run).prompts, f'"{also} {q}?"', f'"{source} {q}?"')
    _rule(request.rule, {**final, "questions": "61"})
    with pytest.raises(NoProviderVerdict, match="60"):
        api.read_provider_final(request)
    _rule(request.rule, {**final, "questions": "60"})
    read = api.read_provider_final(request)
    leads = (read.first_judge, read.second_judge, read.average)
    assert (read.questions, [lead.change.n for lead in leads]) == (60, [60, 60, 60])
    assert [lead.change.mean_diff for lead in leads] == pytest.approx(changes)
    apart = {one.name: (one.questions, one.first_judge.mean_diff, one.second_judge.mean_diff) for one in read.groups}
    assert apart == {name: pytest.approx(numbers) for name, numbers in shown.items()}


@pytest.mark.parametrize(
    ("first", "without_key", "today", "rival", "points"),
    [({"search": HIGH}, "jina", HIGH, LOW, [-6.0, -4.0]), ({}, "tavily", LOW, HIGH, [6.0, 4.0])],
    ids=["the arm the table names first", "not the provider users hold no key for"],
)
def test_todays_choice_is_what_users_get_from_the_table(
    tmp_path: Path, first: dict[str, str], without_key: str, today: str, rival: str, points: list[float]
) -> None:
    """By its rows alone the table picks a third provider, which the run doesn't hold."""
    request = _request(tmp_path, Made())
    assert request.previous
    rows = [_row(BETWEEN, 0.63, 0.001, 0.2), _row(LOW, 0.60, 0.005, 0.4), _row(HIGH, 0.63, 0.010, 0.9)]
    _table(request.previous, rows, measured="made up")
    with pytest.raises(NoProviderVerdict, match=BETWEEN):
        api.read_provider_final(request)
    _table(request.previous, rows, measured="made up", first=first)
    request.rule.write_text(f'without_key = ["{without_key}"]\n{request.rule.read_text()}')
    final = api.read_provider_final(request)
    assert (final.today, final.rival) == (today, rival)
    assert [lead.change.mean_diff for lead in (final.first_judge, final.second_judge)] == pytest.approx(points)


@pytest.mark.parametrize(
    ("made", "word"), [(_asked(10, 10), "STILL IN"), (_asked(40, 20), "TEST")], ids=["first look", "verdict"]
)
def test_the_final_table_can_be_added_and_changed_after_a_plain_reading(tmp_path: Path, made: Made, word: str) -> None:
    request = _request(tmp_path, made)
    _rule(request.rule, None)
    without = _compare(request)
    assert [(one.rival, one.word) for one in without.rivals] == [(HIGH, word)]
    _rule(request.rule, {})
    assert _compare(request).rivals == without.rivals
    changed = {
        "deciding": '["gamma", "delta"]',
        "beside": '["alpha", "beta"]',
        "questions": "7",
        "second_judge": '"made-up-third-judge"',
        "lead_average": "0.7",
        "lead_each": "0.55",
    }
    _rule(request.rule, changed)
    assert _compare(request).rivals == without.rivals


def _line(printed: str, name: str) -> list[float]:
    """Every number on the one line that starts with ``name``, in order."""
    (line,) = [line for line in printed.splitlines() if line.strip().startswith(name)]
    return [float(number) for number in re.findall(r"[-+]?\d+(?:\.\d+)?", line)]


@pytest.mark.parametrize(
    ("flags", "today", "rival", "judges", "sources"),
    [
        (
            [],
            LOW,
            HIGH,
            {"first judge": (3.0, (-4.6, 10.6), 78), "second judge": (7.0, (3.1, 10.9), 100)},
            {"alpha": [2.3, 9.2], "beta": [4.4, 2.6], "beside": [-7.1, -4.6]},
        ),
        (
            ["--today", HIGH],
            HIGH,
            LOW,
            {"first judge": (-3.0, (-10.6, 4.6), 22), "second judge": (-7.0, (-10.9, -3.1), 0)},
            {"alpha": [-2.3, -9.2], "beta": [-4.4, -2.6], "beside": [7.1, 4.6]},
        ),
    ],
    ids=["today's choice from the table", "today's choice from the flag"],
)
def test_the_command_prints_each_judges_numbers_on_its_line_and_each_sources_in_order(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
    today: str,
    rival: str,
    judges: Mapping[str, tuple[float, tuple[float, float], float]],
    sources: Mapping[str, list[float]],
) -> None:
    """Intervals and shares are those of a normal mean of 60 questions, with a give or take of 30 and of 15 points. The
    average of the judges would show 5.0, -0.7 to 10.7 and 96%."""
    groups = (
        Group("alpha", 40, 2.3, 9.2, (30, 15)),
        Group("beta", 20, 4.4, 2.6, (30, 15)),
        Group("gamma", 10, -7.1, -4.6),
    )
    request = _request(tmp_path, Made(groups=groups, final=GAMMA_BESIDE))
    files = ["--run", str(request.run), "--rule", str(request.rule), "--previous", str(request.previous)]
    cli.run(["router", "compare-providers", "search", *files, "--scorer-version", FIRST, "--final", *flags])
    printed = capsys.readouterr().out.replace(FIRST, "").replace(SECOND, "")
    saved = api.ProviderFinal.model_validate_json((request.run / "provider_final.json").read_text())
    assert (saved.today, saved.rival) == (today, rival)
    for name, (difference, interval, share) in judges.items():
        numbers = _line(printed, name)
        assert numbers[0] == difference
        assert numbers[1:3] == pytest.approx(interval, abs=1.0)
        assert numbers[-1] == pytest.approx(share, abs=3)
    for name, differences in sources.items():
        assert [number for number in _line(printed, name) if number in differences] == differences
