"""The seeded merge: N per tool from each build's kept (and fit) rows, drawn before any answer exists."""

import json
import random
import tomllib
from pathlib import Path

import pytest

from question_generation import cli, locations, merge, overlap
from question_generation.records import Json

READ_BY_WEBENCH = Path(__file__).parents[2] / "tests/data/generated_set"
"""A set as `merge` writes it, which webench's own tests read as a suite: the two can't drift apart unseen."""


def write_build(folder: Path, tool: str, n: int, fit: dict[str, bool] | None = None) -> Path:
    folder.mkdir(parents=True)
    rows = [
        {
            "id": f"v2:{tool}:{i:03d}",
            "tool": tool,
            "category": "people",
            "query": f"Invented {tool} question {i}?",
            "source_url": f"https://example.com/{tool}/{i}",
        }
        for i in range(n)
    ]
    (folder / "kept.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if fit is not None:
        (folder / "research_fit.jsonl").write_text(
            "".join(json.dumps({"id": key, "research_fit": value}) + "\n" for key, value in fit.items())
        )
    return folder


@pytest.fixture
def builds(tmp_path: Path) -> list[merge.Build]:
    fit = {f"v2:research:{i:03d}": i % 3 != 0 for i in range(12)}
    return [
        merge.load_build(write_build(tmp_path / "s", "search", 10)),
        merge.load_build(write_build(tmp_path / "r", "research", 12, fit)),
        merge.load_build(write_build(tmp_path / "e", "extract", 8)),
    ]


def draw(builds: list[merge.Build], per_tool: int, seed: int, split: str | None = None) -> tuple[list[Json], Json]:
    built = merge.pool(builds)
    return merge.sample(built, merge.fit_only(built), per_tool, seed, split)


def ids(rows: list[Json]) -> list[object]:
    return [row["id"] for row in rows]


def test_same_seed_same_ids(builds: list[merge.Build]) -> None:
    a, _ = draw(builds, per_tool=4, seed=2025)
    b, _ = draw(builds, per_tool=4, seed=2025)
    assert ids(a) == ids(b)
    assert len(a) == 12


def test_different_seed_differs(builds: list[merge.Build]) -> None:
    a, _ = draw(builds, per_tool=4, seed=2025)
    b, _ = draw(builds, per_tool=4, seed=7)
    assert ids(a) != ids(b)


def test_draw_matches_the_source_recipe(builds: list[merge.Build]) -> None:
    rng = random.Random(2025)
    expected: list[object] = []
    for build in builds:
        rows = [row for row in build.rows if build.fit is None or build.fit.get(row["id"])]
        rows.sort(key=lambda row: row["id"])
        rng.shuffle(rows)
        expected += ids(rows[:4])
    got, _ = draw(builds, per_tool=4, seed=2025)
    assert ids(got) == expected


def test_rows_carry_tool_build_and_split(builds: list[merge.Build]) -> None:
    rows, _ = draw(builds, per_tool=2, seed=1, split="lift_test")
    assert {(row["tool_built"], row["build"]) for row in rows} == {("search", "s"), ("research", "r"), ("extract", "e")}
    assert {row["split"] for row in rows} == {"lift_test"}


def test_research_rows_need_fit(builds: list[merge.Build]) -> None:
    rows, report = draw(builds, per_tool=100, seed=1)
    research = [row for row in rows if row["tool_built"] == "research"]
    assert len(research) == 8
    assert report["research"] == {"built": 12, "after_filters": 8, "taken": 8, "categories": {"people": 8}}


def test_research_build_without_a_fit_file_is_refused(tmp_path: Path) -> None:
    build = merge.load_build(write_build(tmp_path / "r", "research", 3))
    with pytest.raises(merge.FitMissing, match="question-generation fit"):
        draw([build], per_tool=2, seed=1)


def test_tools_are_drawn_in_a_fixed_order_whatever_the_build_order(builds: list[merge.Build]) -> None:
    a, _ = draw(builds, per_tool=3, seed=5)
    b, _ = draw(list(reversed(builds)), per_tool=3, seed=5)
    assert ids(a) == ids(b)
    assert [row["tool_built"] for row in a][::3] == ["search", "research", "extract"]


def test_an_unknown_tool_is_refused(tmp_path: Path) -> None:
    build = merge.load_build(write_build(tmp_path / "x", "crawl", 2))
    with pytest.raises(ValueError, match="crawl"):
        draw([build], per_tool=1, seed=1)


def test_merge_without_exclude_warns_and_writes(
    builds: list[merge.Build], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    merge.merge(builds, out, per_tool=2, seed=1, exclude=[])
    assert "nothing was checked" in capsys.readouterr().err
    assert len((out / merge.QUESTIONS_FILE).read_text().splitlines()) == 6
    assert json.loads((out / merge.REPORT_FILE).read_text())["overlap"]["earlier_rows"] == 0


def test_merge_with_overlap_fails_listing_ids_and_writes_nothing(builds: list[merge.Build], tmp_path: Path) -> None:
    earlier = [{"id": "old", "query": "Invented search question 0?", "source_url": "https://other.org"}]
    out = tmp_path / "out"
    with pytest.raises(merge.OverlapFound) as error:
        merge.merge(builds, out, per_tool=100, seed=1, exclude=earlier)
    assert [(item.id, item.kind) for item in error.value.found] == [("v2:search:000", "text")]
    assert "v2:search:000" in str(error.value)
    assert not out.exists()


def test_drop_overlap_removes_overlapping_rows_before_the_draw(builds: list[merge.Build], tmp_path: Path) -> None:
    earlier = [{"id": "old", "query": "x", "source_url": "https://example.com/search/0"}]
    rows = merge.merge(builds, tmp_path / "out", per_tool=100, seed=1, exclude=earlier, drop_overlap=True)
    assert "v2:search:000" not in ids(rows)
    report = json.loads((tmp_path / "out" / merge.REPORT_FILE).read_text())
    assert report["overlap"]["dropped"] == {"source_url": ["v2:search:000"]}


def test_the_source_layout_fit_file_under_tier_is_read(tmp_path: Path) -> None:
    folder = write_build(tmp_path / "r", "research", 3)
    (folder / "tier").mkdir()
    (folder / "tier" / "research_fit.jsonl").write_text(
        json.dumps({"id": "v2:research:001", "research_fit": True}) + "\n"
    )
    assert merge.load_build(folder).fit == {"v2:research:001": True}


def test_drop_overlap_keeps_one_copy_of_repeated_rows(builds: list[merge.Build], tmp_path: Path) -> None:
    rows = merge.merge([builds[0], builds[0]], tmp_path / "out", per_tool=100, seed=1, exclude=[], drop_overlap=True)
    once = {row["id"] for row in builds[0].rows}
    assert len(rows) == len(once)
    assert set(ids(rows)) == once
    report = json.loads((tmp_path / "out" / merge.REPORT_FILE).read_text())
    assert set(report["overlap"]["dropped"]["id"]) == once
    assert report["search"]["built"] == 20
    assert report["search"]["after_filters"] == 10


def test_a_research_row_the_fit_file_does_not_cover_is_refused(tmp_path: Path) -> None:
    build = merge.load_build(write_build(tmp_path / "r", "research", 3, {"v2:research:000": True}))
    with pytest.raises(merge.FitMissing, match="v2:research:001"):
        draw([build], per_tool=2, seed=1)


def test_drop_overlap_never_drops_a_fit_row_for_an_unfit_one(tmp_path: Path) -> None:
    doc = "https://www.govinfo.gov/content/pkg/FR-2026-12-07/html/2026-12345.htm"
    rows = [
        {
            "id": f"v2:research:{letter}",
            "tool": "research",
            "category": "gov/legal",
            "query": f"Invented {letter}?",
            "source_url": doc,
        }
        for letter in "ab"
    ]
    build = merge.Build("r", rows, {"v2:research:a": False, "v2:research:b": True})
    got = merge.merge([build], tmp_path / "out", per_tool=5, seed=1, exclude=[], drop_overlap=True)
    assert ids(got) == ["v2:research:b"]


def test_repeated_draw_rows_fail_without_drop_overlap(builds: list[merge.Build], tmp_path: Path) -> None:
    with pytest.raises(merge.OverlapFound) as error:
        merge.merge([builds[0], builds[0]], tmp_path / "out", per_tool=100, seed=1, exclude=[])
    assert {item.id for item in error.value.found} == {row["id"] for row in builds[0].rows}
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("quota", [-1, 0])
def test_draw_refuses_nonpositive_quota(builds: list[merge.Build], quota: int) -> None:
    with pytest.raises(ValueError, match="per_tool"):
        draw(builds, per_tool=quota, seed=1)


@pytest.mark.parametrize("quota", [-1, 0])
def test_merge_refuses_nonpositive_quota(builds: list[merge.Build], tmp_path: Path, quota: int) -> None:
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="per_tool"):
        merge.merge(builds, out, per_tool=quota, seed=1, exclude=[])
    assert not out.exists()


def test_merge_refuses_to_replace_an_existing_output(builds: list[merge.Build], tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    original = out / merge.QUESTIONS_FILE
    original.write_text("keep this set\n")
    with pytest.raises(FileExistsError, match="output folder already exists"):
        merge.merge(builds, out, per_tool=2, seed=1, exclude=[])
    assert original.read_text() == "keep this set\n"


def test_runs_records_resolved_local_and_original_s3_build_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local = write_build(tmp_path / "search", "search", 1)
    remote = write_build(tmp_path / "saved", "browse", 1)

    def download(bucket: str, prefix: str, root: Path) -> None:
        (root / "kept.jsonl").write_bytes((remote / "kept.jsonl").read_bytes())

    monkeypatch.setattr(locations, "download", download)
    monkeypatch.chdir(local)
    cli.run_merge(cli.command(["merge", "--runs", ".", "s3://bucket/runs/browse/", "--per-tool", "1", "--out", "out"]))
    rows = list(map(json.loads, Path("out/questions.jsonl").read_text().splitlines()))
    assert [row["build"] for row in rows] == ["search", "browse"]


def test_runs_uses_the_explicit_local_symlink_name(tmp_path: Path) -> None:
    actual = write_build(tmp_path / "run-123", "search", 1)
    alias = tmp_path / "search"
    alias.symlink_to(actual, target_is_directory=True)
    out = tmp_path / "out"
    cli.run_merge(cli.command(["merge", "--runs", str(alias), "--per-tool", "1", "--out", str(out)]))
    assert json.loads((out / merge.QUESTIONS_FILE).read_text())["build"] == "search"


def test_a_merge_still_being_written_is_not_read_as_an_earlier_set(tmp_path: Path) -> None:
    finished = tmp_path / "sets" / "done"
    finished.mkdir(parents=True)
    (finished / merge.QUESTIONS_FILE).write_text(json.dumps({"id": "old", "query": "Done?"}) + "\n")
    unfinished = tmp_path / "sets" / ".merge-abc123" / "set"
    unfinished.mkdir(parents=True)
    (unfinished / merge.QUESTIONS_FILE).write_text('{"id": "half')
    assert ids(overlap.read_set(tmp_path / "sets")) == ["old"]


def test_an_output_name_at_the_filesystem_limit_is_written(builds: list[merge.Build], tmp_path: Path) -> None:
    out = tmp_path / ("m" * 250)
    merge.merge(builds, out, per_tool=1, seed=1, exclude=[])
    assert (out / merge.QUESTIONS_FILE).exists()


def test_the_report_records_the_settings_and_a_fingerprint_of_each_input(
    builds: list[merge.Build], tmp_path: Path
) -> None:
    earlier = [{"id": "old", "query": "Something else?"}]
    merge.merge(builds, tmp_path / "a", per_tool=2, seed=9, exclude=earlier, split="lift_test")
    edited = merge.Build(builds[0].name, builds[0].rows[1:], builds[0].fit)
    merge.merge([edited, *builds[1:]], tmp_path / "b", per_tool=2, seed=9, exclude=earlier, split="lift_test")
    a = json.loads((tmp_path / "a" / merge.REPORT_FILE).read_text())
    b = json.loads((tmp_path / "b" / merge.REPORT_FILE).read_text())
    assert a["settings"] == {"per_tool": 2, "seed": 9, "split": "lift_test", "drop_overlap": False}
    assert [x["build"] for x in a["inputs"]["builds"]] == ["s", "r", "e"]
    assert a["inputs"]["builds"][0]["sha256"] != b["inputs"]["builds"][0]["sha256"]
    assert a["inputs"]["builds"][1:] == b["inputs"]["builds"][1:]
    assert a["inputs"]["exclude_sha256"] == b["inputs"]["exclude_sha256"]


def test_a_finished_hidden_set_is_read_as_an_earlier_set(tmp_path: Path) -> None:
    visible = tmp_path / "sets" / "done"
    visible.mkdir(parents=True)
    (visible / merge.QUESTIONS_FILE).write_text(json.dumps({"id": "old", "query": "Done?"}) + "\n")
    hidden = tmp_path / "sets" / ".private"
    hidden.mkdir()
    (hidden / merge.QUESTIONS_FILE).write_text(json.dumps({"id": "secret", "query": "Hidden?"}) + "\n")
    assert sorted(map(str, ids(overlap.read_set(tmp_path / "sets")))) == ["old", "secret"]


def test_an_output_folder_created_during_the_draw_is_kept(
    builds: list[merge.Build], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    real_sample = merge.sample

    def sample_then_race(*args: object, **kwargs: object) -> tuple[list[Json], Json]:
        out.mkdir()
        return real_sample(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(merge, "sample", sample_then_race)
    with pytest.raises(FileExistsError, match="output folder already exists"):
        merge.merge(builds, out, per_tool=1, seed=1, exclude=[])
    assert out.is_dir() and not any(out.iterdir())
    assert not any(p.name.startswith(".merge-") for p in tmp_path.iterdir())


def test_a_merge_never_renames_a_folder_onto_an_existing_one(
    builds: list[merge.Build], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rename = Path.rename

    def windows_rename(self: Path, target: Path) -> Path:
        if Path(target).exists():
            raise FileExistsError(target)
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", windows_rename)
    out = tmp_path / "set"
    merge.merge(builds, out, per_tool=1, seed=1, exclude=[])
    assert (out / merge.QUESTIONS_FILE).exists()


def test_a_set_with_a_webench_split_is_a_webench_dataset(builds: list[merge.Build], tmp_path: Path) -> None:
    out = tmp_path / "out"
    merge.merge(builds[:2], out, per_tool=1, seed=1, exclude=[], split="test", license_name="Apache-2.0")
    for name in (merge.QUESTIONS_FILE, merge.MANIFEST_FILE):
        assert (out / name).read_bytes() == (READ_BY_WEBENCH / name).read_bytes(), name


@pytest.mark.parametrize("split", [None, "lift_test"])
def test_a_set_webench_cannot_read_gets_no_manifest(
    builds: list[merge.Build], tmp_path: Path, capsys: pytest.CaptureFixture[str], split: str | None
) -> None:
    out = tmp_path / "out"
    merge.merge(builds, out, per_tool=1, seed=1, exclude=[], split=split)
    assert not (out / merge.MANIFEST_FILE).exists()
    assert "--split pick or --split test" in capsys.readouterr().err


def test_a_build_name_is_quoted_in_the_manifest(builds: list[merge.Build], tmp_path: Path) -> None:
    odd = merge.Build('a "b"\\c é', builds[0].rows, None)
    merge.merge([odd], tmp_path / "out", per_tool=1, seed=1, exclude=[], split="pick")
    [entry] = tomllib.loads((tmp_path / "out" / merge.MANIFEST_FILE).read_text())["files"]
    assert entry["source"] == 'question-generation merge, seed 1: a "b"\\c é'
    assert (entry["split"], entry["license"]) == ("pick", "not stated")
