"""A shipped version file is never edited.

Changing it may change the scores the version gives, so a change to it is a new version, not a new hash
here. The converse is not promised: the code that runs a version can change between package releases, and can
change its scores while the file stays the same. Adding a version only needs a new line.
"""

from web_evals.scoring.judge_version import VERSIONS_DIR, load_version

FROZEN = {
    "web-evals-v1.0": "24de35fa040f06105285db5fd86126f11098d38daf29c915e66bd7b5f42ab995",
    "exp-web-evals-joined": "049ded3c4ed207f844bc4de51a5963df247254d1c413959d3d219ca6df886486",
}


def test_every_shipped_version_is_frozen() -> None:
    shipped = {f.stem for f in VERSIONS_DIR.glob("*.json")}
    assert shipped == set(FROZEN), "every shipped version is pinned here, and a pinned one is never deleted"
    for version, digest in FROZEN.items():
        assert load_version(version).sha256 == digest, f"{version}'s file changed: ship the change as a new version"
