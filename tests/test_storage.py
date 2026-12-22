"""Datasets come in from a local folder or s3://, checked against their manifest; results go out once, index last."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.storage_fakes import MemoryStore, PutFailsStore
from webench.errors import (
    DatasetFileMissing,
    DatasetManifestMissing,
    InvalidDatasetManifest,
    InvalidLocation,
    NotInManifest,
    PinnedFileChanged,
    UploadOntoItself,
)
from webench.storage import fetch_dataset, upload_folder
from webench.storage.dataset import DatasetFile


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _manifest(files: dict[str, bytes], **overrides: str) -> str:
    lines = []
    for name, data in files.items():
        entry = {"name": name, "sha256": _sha(data), "source": "test", "license": "CC0-1.0"} | overrides
        lines.append("[[files]]\n" + "\n".join(f'{key} = "{value}"' for key, value in entry.items()))
    return "\n\n".join(lines) + "\n"


def _local_dataset(root: Path, files: dict[str, bytes], **overrides: str) -> Path:
    root.mkdir(parents=True)
    for name, data in files.items():
        (root / name).write_bytes(data)
    (root / "manifest.toml").write_text(_manifest(files, **overrides))
    return root


def _s3_dataset(store: MemoryStore, prefix: str, files: dict[str, bytes]) -> None:
    for name, data in files.items():
        store.put("bucket", f"{prefix}/{name}", data)
    store.put("bucket", f"{prefix}/manifest.toml", _manifest(files).encode())


FILES = {"train.jsonl": b'{"q": "a"}\n', "test.jsonl": b'{"q": "b"}\n'}


def test_a_local_folder_and_an_s3_prefix_give_the_same_bytes(tmp_path: Path) -> None:
    local = fetch_dataset(str(_local_dataset(tmp_path / "local", FILES)), cache=tmp_path / "cache")
    store = MemoryStore()
    _s3_dataset(store, "data/v1", FILES)
    remote = fetch_dataset("s3://bucket/data/v1", cache=tmp_path / "cache", store=store)
    for name in FILES:
        assert local.path(name).read_bytes() == remote.path(name).read_bytes() == FILES[name]


def test_a_dataset_file_whose_sha256_differs_is_refused_and_named(tmp_path: Path) -> None:
    root = _local_dataset(tmp_path / "d", FILES)
    (root / "train.jsonl").write_bytes(b"changed\n")
    with pytest.raises(PinnedFileChanged, match=r"train\.jsonl"):
        fetch_dataset(str(root), cache=tmp_path / "cache")


def test_a_downloaded_file_whose_sha256_differs_is_refused(tmp_path: Path) -> None:
    store = MemoryStore()
    _s3_dataset(store, "d", FILES)
    store.put("bucket", "d/test.jsonl", b"tampered\n")
    with pytest.raises(PinnedFileChanged, match=r"test\.jsonl"):
        fetch_dataset("s3://bucket/d", cache=tmp_path / "cache", store=store)


def test_a_file_the_manifest_does_not_name_cannot_be_read(tmp_path: Path) -> None:
    root = _local_dataset(tmp_path / "d", FILES)
    (root / "extra.jsonl").write_bytes(b"{}\n")
    dataset = fetch_dataset(str(root), cache=tmp_path / "cache")
    with pytest.raises(NotInManifest, match=r"extra\.jsonl"):
        dataset.path("extra.jsonl")


def test_a_file_the_manifest_does_not_name_is_never_downloaded(tmp_path: Path) -> None:
    store = MemoryStore()
    _s3_dataset(store, "d", FILES)
    store.put("bucket", "d/private.jsonl", b"{}\n")
    fetch_dataset("s3://bucket/d", cache=tmp_path / "cache", store=store)
    assert not any(path.name == "private.jsonl" for path in (tmp_path / "cache").rglob("*"))


def test_a_file_the_manifest_names_but_the_location_lacks_is_named(tmp_path: Path) -> None:
    root = _local_dataset(tmp_path / "d", FILES)
    (root / "test.jsonl").unlink()
    with pytest.raises(DatasetFileMissing, match=r"test\.jsonl"):
        fetch_dataset(str(root), cache=tmp_path / "cache")


def test_a_manifest_without_license_or_source_is_invalid(tmp_path: Path) -> None:
    root = _local_dataset(tmp_path / "d", FILES)
    (root / "manifest.toml").write_text(f'[[files]]\nname = "train.jsonl"\nsha256 = "{_sha(FILES["train.jsonl"])}"\n')
    with pytest.raises(InvalidDatasetManifest, match=r"manifest\.toml"):
        fetch_dataset(str(root), cache=tmp_path / "cache")


def test_a_manifest_name_that_leaves_the_dataset_folder_is_invalid(tmp_path: Path) -> None:
    root = _local_dataset(tmp_path / "d", FILES)
    (root / "manifest.toml").write_text(_manifest({"../outside.jsonl": b"x"}))
    with pytest.raises(InvalidDatasetManifest, match="outside"):
        fetch_dataset(str(root), cache=tmp_path / "cache")


def test_the_manifest_sha256_given_must_match(tmp_path: Path) -> None:
    root = _local_dataset(tmp_path / "d", FILES)
    manifest_sha = _sha((root / "manifest.toml").read_bytes())
    assert fetch_dataset(str(root), cache=tmp_path / "c", manifest_sha256=manifest_sha).manifest_sha256 == manifest_sha
    with pytest.raises(PinnedFileChanged, match=r"manifest\.toml"):
        fetch_dataset(str(root), cache=tmp_path / "c", manifest_sha256="0" * 64)


def test_an_s3_uri_without_a_bucket_is_an_invalid_location(tmp_path: Path) -> None:
    with pytest.raises(InvalidLocation, match="s3://"):
        fetch_dataset("s3:///data", cache=tmp_path / "cache", store=MemoryStore())


def test_uploading_a_folder_puts_every_file_and_the_index_last(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    (folder / "verdicts").mkdir(parents=True)
    (folder / "run.json").write_text("{}")
    (folder / "verdicts" / "v1.jsonl").write_text("{}\n")
    store = MemoryStore()
    upload_folder(folder, "s3://bucket/results/r1", store=store)
    assert store.written[-1] == ("bucket", "results/r1/index.json")
    index = json.loads(store.get("bucket", "results/r1/index.json"))
    assert {entry["name"] for entry in index["files"]} == {"run.json", "verdicts/v1.jsonl"}
    assert store.get("bucket", "results/r1/verdicts/v1.jsonl") == b"{}\n"


def test_uploading_the_same_folder_twice_gives_the_same_index(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "a.json").write_text("{}")
    store = MemoryStore()
    upload_folder(folder, "s3://bucket/r", store=store)
    first = store.get("bucket", "r/index.json")
    upload_folder(folder, "s3://bucket/r", store=store)
    assert store.get("bucket", "r/index.json") == first


def test_uploading_to_a_local_folder_copies_it(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "a.json").write_text("{}")
    upload_folder(folder, str(tmp_path / "out"))
    assert (tmp_path / "out" / "a.json").read_text() == "{}"
    assert (tmp_path / "out" / "index.json").is_file()


def test_importing_the_cli_does_not_import_boto3() -> None:
    code = "import sys, webench.cli.__main__, webench.storage; print('boto3' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "False"


@pytest.mark.parametrize("uri", ["s3:/bucket/data", "S3://bucket/data", "gs://bucket/data", "file:/tmp/data"])
def test_a_location_with_any_scheme_but_s3_is_invalid_not_a_local_folder(uri: str, tmp_path: Path) -> None:
    with pytest.raises(InvalidLocation, match="s3://<bucket>/<prefix>"):
        upload_folder(tmp_path, uri, store=MemoryStore())


@pytest.mark.parametrize("uri", ["s3://../data", "s3://bucket/../outside", "s3://bucket/a/../../b", "s3://bucket/./a"])
def test_an_s3_location_with_a_dot_segment_is_invalid(uri: str, tmp_path: Path) -> None:
    with pytest.raises(InvalidLocation, match=r"\."):
        fetch_dataset(uri, cache=tmp_path / "cache", store=MemoryStore())


def test_a_trailing_slash_on_an_s3_prefix_names_the_same_keys(tmp_path: Path) -> None:
    store = MemoryStore()
    _s3_dataset(store, "data/v1", FILES)
    dataset = fetch_dataset("s3://bucket/data/v1/", cache=tmp_path / "cache", store=store)
    assert dataset.path("train.jsonl").read_bytes() == FILES["train.jsonl"]


def test_an_s3_manifest_whose_sha256_differs_from_the_one_given_is_refused(tmp_path: Path) -> None:
    store = MemoryStore()
    _s3_dataset(store, "d", FILES)
    with pytest.raises(PinnedFileChanged, match=r"manifest\.toml"):
        fetch_dataset("s3://bucket/d", cache=tmp_path / "cache", store=store, manifest_sha256="0" * 64)


def test_a_file_the_s3_manifest_names_but_the_bucket_lacks_is_named(tmp_path: Path) -> None:
    store = MemoryStore()
    _s3_dataset(store, "d", FILES)
    del store.objects[("bucket", "d/test.jsonl")]
    with pytest.raises(DatasetFileMissing, match=r"s3://bucket/d/test\.jsonl"):
        fetch_dataset("s3://bucket/d", cache=tmp_path / "cache", store=store)


def test_an_s3_location_without_a_manifest_is_named(tmp_path: Path) -> None:
    with pytest.raises(DatasetManifestMissing, match=r"s3://bucket/d/manifest\.toml"):
        fetch_dataset("s3://bucket/d", cache=tmp_path / "cache", store=MemoryStore())


def test_a_local_folder_without_a_manifest_is_named(tmp_path: Path) -> None:
    (tmp_path / "d").mkdir()
    with pytest.raises(DatasetManifestMissing, match=r"manifest\.toml"):
        fetch_dataset(str(tmp_path / "d"), cache=tmp_path / "cache")


def test_a_cached_file_that_changed_since_its_download_is_downloaded_again(tmp_path: Path) -> None:
    store = MemoryStore()
    _s3_dataset(store, "d", FILES)
    first = fetch_dataset("s3://bucket/d", cache=tmp_path / "cache", store=store)
    first.path("train.jsonl").write_bytes(b"tampered in the cache\n")
    second = fetch_dataset("s3://bucket/d", cache=tmp_path / "cache", store=store)
    assert second.path("train.jsonl").read_bytes() == FILES["train.jsonl"]


def test_a_cached_file_that_still_matches_is_not_downloaded_again(tmp_path: Path) -> None:
    store = MemoryStore()
    _s3_dataset(store, "d", FILES)
    fetch_dataset("s3://bucket/d", cache=tmp_path / "cache", store=store)
    del store.objects[("bucket", "d/train.jsonl")]
    dataset = fetch_dataset("s3://bucket/d", cache=tmp_path / "cache", store=store)
    assert dataset.path("train.jsonl").read_bytes() == FILES["train.jsonl"]


@pytest.mark.parametrize("name", ["/etc/outside.jsonl", "sub\\\\outside.jsonl", ".", ""])
def test_a_manifest_name_that_is_absolute_or_has_a_backslash_is_invalid(name: str, tmp_path: Path) -> None:
    root = _local_dataset(tmp_path / "d", FILES)
    (root / "manifest.toml").write_text(_manifest({name: b"x"}))
    with pytest.raises(InvalidDatasetManifest, match="inside the dataset"):
        fetch_dataset(str(root), cache=tmp_path / "cache")


def test_a_manifest_sha256_in_upper_case_is_read_as_lower_case() -> None:
    entry = DatasetFile(name="a.jsonl", sha256="AB" * 32, source="test", license="CC0-1.0")
    assert entry.sha256 == "ab" * 32


@pytest.mark.parametrize("sha256", ["zz" * 32, "ab" * 31, "ab" * 33])
def test_a_manifest_sha256_that_is_not_64_hex_characters_is_invalid(sha256: str, tmp_path: Path) -> None:
    root = _local_dataset(tmp_path / "d", FILES)
    (root / "manifest.toml").write_text(_manifest(FILES, sha256=sha256))
    with pytest.raises(InvalidDatasetManifest, match="sha256"):
        fetch_dataset(str(root), cache=tmp_path / "cache")


def test_a_local_upload_writes_an_index_listing_every_file(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "a.json").write_bytes(b"{}")
    upload_folder(folder, str(tmp_path / "out"))
    index = json.loads((tmp_path / "out" / "index.json").read_bytes())
    assert index["files"] == [{"name": "a.json", "sha256": _sha(b"{}"), "bytes": 2}]


def test_an_index_json_in_the_folder_is_not_uploaded_as_a_file(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "a.json").write_bytes(b"{}")
    (folder / "index.json").write_bytes(b"stale")
    store = MemoryStore()
    upload_folder(folder, "s3://bucket/r", store=store)
    index = json.loads(store.get("bucket", "r/index.json"))
    assert [entry["name"] for entry in index["files"]] == ["a.json"]
    assert store.written.count(("bucket", "r/index.json")) == 1


def test_the_index_carries_a_hash_of_its_file_list_that_changes_with_the_content(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "a.json").write_bytes(b"{}")
    store = MemoryStore()
    upload_folder(folder, "s3://bucket/r", store=store)
    first = json.loads(store.get("bucket", "r/index.json"))["content_sha256"]
    (folder / "a.json").write_bytes(b"[]")
    upload_folder(folder, "s3://bucket/r", store=store)
    assert json.loads(store.get("bucket", "r/index.json"))["content_sha256"] != first


def test_a_failed_reupload_leaves_no_index_claiming_the_upload_finished(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "a.json").write_bytes(b"{}")
    (folder / "b.json").write_bytes(b"{}")
    store = PutFailsStore(failing_key="r/b.json")
    store.objects[("bucket", "r/index.json")] = b'{"files": []}'
    with pytest.raises(ConnectionError):
        upload_folder(folder, "s3://bucket/r", store=store)
    assert ("bucket", "r/index.json") not in store.objects


def test_a_failed_local_reupload_leaves_no_index(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "a.json").write_bytes(b"{}")
    out = tmp_path / "out"
    upload_folder(folder, str(out))
    (out / "a.json").chmod(0o400)
    (folder / "a.json").write_bytes(b"[]")
    with pytest.raises(PermissionError):
        upload_folder(folder, str(out))
    assert not (out / "index.json").exists()


def test_a_symlink_in_the_folder_is_not_uploaded(tmp_path: Path) -> None:
    (tmp_path / "secret.txt").write_bytes(b"not part of the run")
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "a.json").write_bytes(b"{}")
    (folder / "link.txt").symlink_to(tmp_path / "secret.txt")
    (folder / "linked_dir").symlink_to(tmp_path, target_is_directory=True)
    store = MemoryStore()
    upload_folder(folder, "s3://bucket/r", store=store)
    assert sorted(key for _, key in store.objects) == ["r/a.json", "r/index.json"]


@pytest.mark.parametrize("inside", ["", "sub"])
def test_uploading_a_folder_onto_itself_is_a_named_error(inside: str, tmp_path: Path) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "a.json").write_bytes(b"{}")
    with pytest.raises(UploadOntoItself, match="another folder"):
        upload_folder(folder, str(folder / inside))
    assert (folder / "a.json").read_bytes() == b"{}"


def test_an_incomplete_upload_puts_the_files_and_removes_the_old_index_without_writing_one(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "a.json").write_bytes(b"{}")
    store = MemoryStore()
    store.objects[("bucket", "r/index.json")] = b'{"files": []}'
    upload_folder(folder, "s3://bucket/r", store=store, complete=False)
    assert store.get("bucket", "r/a.json") == b"{}"
    assert ("bucket", "r/index.json") not in store.objects


def test_an_incomplete_local_upload_leaves_no_index(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "a.json").write_bytes(b"{}")
    out = tmp_path / "out"
    upload_folder(folder, str(out))
    upload_folder(folder, str(out), complete=False)
    assert (out / "a.json").read_bytes() == b"{}"
    assert not (out / "index.json").exists()


def test_an_upload_of_named_files_puts_only_those(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "a.json").write_bytes(b"{}")
    (folder / ".env").write_bytes(b"NOT_UPLOADED=1")
    store = MemoryStore()
    upload_folder(folder, "s3://bucket/r", store=store, names=("a.json", "missing.json"))
    assert sorted(key for _, key in store.objects) == ["r/a.json", "r/index.json"]
    assert [entry["name"] for entry in json.loads(store.get("bucket", "r/index.json"))["files"]] == ["a.json"]


def test_an_upload_of_named_files_skips_a_named_symlink(tmp_path: Path) -> None:
    (tmp_path / "secret.txt").write_bytes(b"not part of the run")
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "link.txt").symlink_to(tmp_path / "secret.txt")
    store = MemoryStore()
    upload_folder(folder, "s3://bucket/r", store=store, names=("link.txt",))
    assert sorted(key for _, key in store.objects) == ["r/index.json"]


def test_an_upload_of_named_files_skips_a_name_outside_the_folder(tmp_path: Path) -> None:
    (tmp_path / "secret.txt").write_bytes(b"not part of the run")
    folder = tmp_path / "run"
    folder.mkdir()
    store = MemoryStore()
    upload_folder(folder, "s3://bucket/r", store=store, names=("../secret.txt",))
    assert sorted(key for _, key in store.objects) == ["r/index.json"]
