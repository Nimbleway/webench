"""The import takes the delivered search-or-research model beside the tool table, and replays it in the golden file."""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from importlib import resources
from pathlib import Path
from typing import Any

import pytest

from scripts import import_release as importer
from scripts.release_files import METHOD_FILE, STAGE2_FILE
from tests import test_lookup_release as delivery_fixtures
from webrouter_data_driven.stage2 import checked_stage2

release = delivery_fixtures.release
GOLDEN = Path(__file__).parent / "data" / "golden.jsonl.gz"
SHIPPED = resources.files("webrouter_data_driven").joinpath("data")
MODEL = {"features": ["words"], "intercept": 0.5, "onehot": {"words=<15": -2.0}, "terms": {"report": [1.0, 3.0]}}
TRAINING_CODE = {
    "__init__.py": "",
    "features.py": "def featurize(text, names):\n    return {name: 'x' for name in names}\n",
    "router1.py": (
        "import json\n"
        "from dataclasses import dataclass\n"
        "LOADED = []\n"
        "@dataclass\n"
        "class Stage2:\n"
        "    features: list\n"
        "    threshold: float\n"
        "    def p_research(self, query):\n"
        "        return 0.75 if 'report' in query else 0.25\n"
        "class Router1:\n"
        "    features = []\n"
        "    @classmethod\n"
        "    def load(cls, path, stage2_path):\n"
        "        LOADED.append(stage2_path)\n"
        "        router = cls()\n"
        "        router.stage2 = None\n"
        "        if stage2_path is not None:\n"
        "            data = json.loads(stage2_path.read_text())\n"
        "            router.stage2 = Stage2(data['features'], data['threshold'])\n"
        "        return router\n"
        "    def predict_table(self, query):\n"
        "        return 'search'\n"
        "    def predict(self, query):\n"
        "        if self.stage2 is None:\n"
        "            return 'search'\n"
        "        return 'research' if self.stage2.p_research(query) > self.stage2.threshold else 'search'\n"
    ),
    "stage2_features.py": "def featurize(text, names):\n    return {name: str(len(text)) for name in names}\n",
}


def _model(**changes: Any) -> dict[str, Any]:
    return {**MODEL, "threshold": 0.5, **changes}


def _deliver_model(source: Path, model: dict[str, Any]) -> bytes:
    content = (json.dumps(model) + "\n").encode()
    (source / importer.SOURCE_STAGE2).write_bytes(content)
    return content


def _manifest(output: Path) -> dict[str, Any]:
    return dict(json.loads((output / importer.DATA_DRIVEN_MANIFEST_FILE).read_bytes()))


def _release_bytes(output: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in output.iterdir()}


RECORDED_TRAINING_CODE = {
    "__init__.py": "",
    "features.py": (
        "import json, pathlib\n"
        "ANSWERS = json.loads((pathlib.Path(__file__).parent / 'answers.json').read_text())\n"
        "def featurize(text, names):\n"
        "    return dict(zip(names, ANSWERS[text][0]))\n"
    ),
    "router1.py": (
        "from webrouter.features import ANSWERS\n"
        "class Router1:\n"
        "    features = ['f1', 'f2', 'f3', 'f4', 'f5']\n"
        "    stage2 = None\n"
        "    @classmethod\n"
        "    def load(cls, path, stage2_path):\n"
        "        if stage2_path is not None:\n"
        "            raise ModuleNotFoundError('webrouter.stage2_features')\n"
        "        return cls()\n"
        "    def predict_table(self, query):\n"
        "        return ANSWERS[query][1]\n"
    ),
}
"""A table-only delivery: training code that gives each request the table's answers in the shipped golden file,
and has no model code."""


def _write_golden(rows: list[list[Any]]) -> None:
    importer.GOLDEN.write_bytes(gzip.compress("".join(json.dumps(row) + "\n" for row in rows).encode()))


@contextmanager
def _installed(source: Path, files: dict[str, str]) -> Iterator[Path]:
    """``files`` as the delivered ``webrouter`` package in ``source``, unloaded again afterwards."""
    package = source / "webrouter"
    (package / "artifacts").mkdir(parents=True, exist_ok=True)
    for name, code in files.items():
        (package / name).write_text(code, encoding="utf-8")
    before = set(sys.modules)
    try:
        yield source
    finally:
        for name in set(sys.modules) - before:
            if name == "webrouter" or name.startswith("webrouter."):
                del sys.modules[name]
        while str(source) in sys.path:
            sys.path.remove(str(source))


@pytest.fixture
def training_code(tmp_path: Path) -> Iterator[Path]:
    """A delivered training package whose router records the model path it was loaded with."""
    source = tmp_path / "training"
    (source / "webrouter" / "artifacts").mkdir(parents=True)
    (source / importer.SOURCE_TABLE).write_text("{}", encoding="utf-8")
    with _installed(source, TRAINING_CODE):
        yield source


def test_a_delivered_model_is_published_as_delivered_and_named_by_checksum(release: tuple[Path, Path, Path]) -> None:
    source, output, _ = release
    content = _deliver_model(source, _model())
    assert importer.import_release(source, "0.1.1", []) == []
    assert (output / STAGE2_FILE).read_bytes() == content
    assert _manifest(output)["stage2"] == {
        "file": STAGE2_FILE,
        "sha256": hashlib.sha256(content).hexdigest(),
        "features": 1,
        "terms": 1,
    }


@pytest.mark.parametrize(
    "model",
    [
        _model(features=["no_such_feature"]),
        _model(threshold=None),
        _model(terms={"report": [1.0]}),
        _model(onehot={"words=<15": float("inf")}),
        {"features": ["words"]},
    ],
)
def test_a_model_the_router_would_refuse_stops_the_import(
    model: dict[str, Any], release: tuple[Path, Path, Path]
) -> None:
    source, output, _ = release
    _deliver_model(source, _model())
    importer.import_release(source, "0.1.1", [])
    before = _release_bytes(output)
    _deliver_model(source, model)
    with pytest.raises(ValueError, match="search-or-research model is not usable"):
        importer.import_release(source, "0.1.2", [])
    assert _release_bytes(output) == before


def test_a_changed_model_needs_a_higher_release_version(release: tuple[Path, Path, Path]) -> None:
    source, output, _ = release
    _deliver_model(source, _model())
    importer.import_release(source, "0.1.1", [])
    importer.import_release(source, "0.1.1", [])
    before = _release_bytes(output)
    _deliver_model(source, _model(intercept=0.25))
    with pytest.raises(ValueError, match=r"model differs from the shipped one.*higher than '0\.1\.1'"):
        importer.import_release(source, "0.1.1", [])
    assert _release_bytes(output) == before
    assert importer.import_release(source, "0.1.2", []) == []
    assert checked_stage2(json.loads((output / STAGE2_FILE).read_bytes())).intercept == 0.25


def test_a_delivery_with_no_model_keeps_the_shipped_one(release: tuple[Path, Path, Path]) -> None:
    source, output, _ = release
    content = _deliver_model(source, _model())
    importer.import_release(source, "0.1.1", [])
    (source / importer.SOURCE_STAGE2).unlink()
    assert importer.import_release(source, "0.1.1", []) == []
    assert (output / STAGE2_FILE).read_bytes() == content


def test_golden_rows_replay_the_delivered_model_with_the_training_code(training_code: Path) -> None:
    _deliver_model(training_code, _model(features=["words", "length"]))
    rows = importer.golden_rows(training_code, importer.release_model(training_code))
    loaded = sys.modules["webrouter.router1"].LOADED
    assert loaded == [training_code / importer.SOURCE_STAGE2]
    by_prompt = {row[0]: row for row in rows}
    report = next(prompt for prompt in by_prompt if "report" in prompt)
    assert by_prompt[report][2:] == ["search", [str(len(report))] * 2, 0.75, "research"]
    assert all(len(row) == 6 for row in rows)


def test_a_delivery_with_no_model_replays_the_shipped_one(training_code: Path, tmp_path: Path) -> None:
    """A method-table refresh keeps the shipped model, so its golden rows replay that model, not the table alone."""
    folder = tmp_path / "release"
    folder.mkdir()
    content = (json.dumps(_model()) + "\n").encode()
    (folder / STAGE2_FILE).write_bytes(content)
    named = {"file": STAGE2_FILE, "sha256": hashlib.sha256(content).hexdigest()}
    (folder / importer.DATA_DRIVEN_MANIFEST_FILE).write_text(json.dumps({"stage2": named}), encoding="utf-8")
    model = importer.release_model(training_code, folder)
    assert model == folder / STAGE2_FILE
    rows = importer.golden_rows(training_code, model)
    assert [model] == sys.modules["webrouter.router1"].LOADED
    assert all(len(row) == 6 for row in rows)
    _deliver_model(training_code, _model())
    assert importer.release_model(training_code, folder) == training_code / importer.SOURCE_STAGE2


def test_a_delivered_model_needs_the_training_codes_stage2_features(training_code: Path) -> None:
    """Replaying a new model takes the delivery's ``stage2_features.py``: its absence is named before anything runs."""
    (training_code / importer.SOURCE_STAGE2_FEATURES).unlink()
    _deliver_model(training_code, _model())
    with pytest.raises(ValueError, match=r"stage2_features\.py, which the delivery does not have"):
        importer.golden_rows(training_code, importer.release_model(training_code))
    assert len(importer.golden_rows(training_code)[0]) == 3, "a release with no model needs no model code"


def test_a_kept_model_with_no_recorded_answer_at_the_tables_tool_needs_its_model_code(
    training_code: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shipped golden file answers only for the tool it was recorded at: a request the table moves needs the
    model code."""
    (training_code / importer.SOURCE_STAGE2_FEATURES).unlink()
    recorded = [
        [prompt, values, "extract", [], 0.25, "extract"] for prompt, values, _ in importer.golden_rows(training_code)
    ]
    monkeypatch.setattr(importer, "GOLDEN", tmp_path / "golden.gz")
    _write_golden(recorded)
    with pytest.raises(ValueError, match=rf"for {len(recorded)} request\(s\) at the delivered table's tool"):
        importer.golden_rows(training_code, tmp_path / STAGE2_FILE)


def test_golden_rows_of_a_delivery_with_no_model_hold_the_table_alone(training_code: Path) -> None:
    rows = importer.golden_rows(training_code)
    assert sys.modules["webrouter.router1"].LOADED == [None]
    assert all(len(row) == 3 for row in rows)


def test_a_method_table_refresh_without_a_model_replays_the_carried_one_end_to_end(
    release: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    """The shipped model is kept, the golden rows replay it, and the replay check still holds for rows that do not."""
    source, output, _ = release
    shipped_model = _deliver_model(source, json.loads(SHIPPED.joinpath(STAGE2_FILE).read_bytes()))
    golden = [json.loads(line) for line in gzip.decompress(GOLDEN.read_bytes()).splitlines()][:200]
    assert importer.import_release(source, "0.1.1", golden) == []
    (source / importer.SOURCE_STAGE2).unlink()
    methods = tmp_path / "methods.json"
    methods.write_bytes(SHIPPED.joinpath(METHOD_FILE).read_bytes())
    assert importer.release_model(source) == output / STAGE2_FILE
    assert len(golden) == 200 and all(len(row) == 6 for row in golden)
    assert importer.import_release(source, "0.1.2", golden, methods=methods) == []
    assert (output / STAGE2_FILE).read_bytes() == shipped_model
    assert (output / METHOD_FILE).read_bytes() == methods.read_bytes()
    table_only = [row[:3] for row in golden]
    assert importer.import_release(source, "0.1.2", table_only, methods=methods) == [importer.MSG_NO_MODEL_REPLAY]


def test_a_release_with_a_model_its_golden_rows_do_not_replay_is_refused(release: tuple[Path, Path, Path]) -> None:
    source, output, _ = release
    _deliver_model(source, json.loads(SHIPPED.joinpath(STAGE2_FILE).read_bytes()))
    wrong = importer.import_release(source, "0.1.1", [["weather", ["other", "none", "no", "no", "no"], "search"]])
    assert wrong == [importer.MSG_NO_MODEL_REPLAY]
    assert not output.exists() or STAGE2_FILE not in _release_bytes(output)


def test_main_refreshes_the_method_table_of_a_delivery_with_no_model_code_and_replays_the_kept_model(
    release: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A table-only delivery, no model and no ``stage2_features.py``, through the command: the golden rows carry the
    kept model's recorded answers, and the replay still refuses them when web-router disagrees."""
    source, output, _ = release
    shipped_model = _deliver_model(source, json.loads(SHIPPED.joinpath(STAGE2_FILE).read_bytes()))
    golden = [json.loads(line) for line in gzip.decompress(GOLDEN.read_bytes()).splitlines()]
    assert importer.import_release(source, "0.1.1", golden) == []
    (source / importer.SOURCE_STAGE2).unlink()
    answers = {prompt: [values, tool] for prompt, values, tool, *_ in golden}
    (source / "webrouter" / "answers.json").write_text(json.dumps(answers), encoding="utf-8")
    methods = tmp_path / "methods.json"
    methods.write_bytes(SHIPPED.joinpath(METHOD_FILE).read_bytes())
    argv = ["data-driven-router", "--source", str(source), "--version", "0.1.2", "--methods", str(methods)]
    monkeypatch.setattr(importer.sys, "argv", argv)
    with _installed(source, RECORDED_TRAINING_CODE):
        _write_golden([[*golden[0][:4], golden[0][4] + 0.1, golden[0][5]], *golden[1:]])
        assert importer.main() == 1, "a recorded score web-router does not give is still refused"
        assert METHOD_FILE not in _release_bytes(output)
        _write_golden(golden)
        assert importer.main() == 0
    assert (output / STAGE2_FILE).read_bytes() == shipped_model
    assert (output / METHOD_FILE).read_bytes() == methods.read_bytes()
    assert [json.loads(line) for line in gzip.decompress(importer.GOLDEN.read_bytes()).splitlines()] == golden


def test_the_import_help_says_a_kept_model_needs_no_model_code(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(importer.sys, "argv", ["data-driven-router", "--help"])
    monkeypatch.setenv("COLUMNS", "400")
    with pytest.raises(SystemExit):
        importer.main()
    assert "a delivery keeping the shipped model may leave both out" in capsys.readouterr().out
