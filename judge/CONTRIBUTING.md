# Contributing

## Setup

```bash
make install    # uv sync --all-extras --dev
cp .env.example .env    # only to run the CLI yourself; never commit .env
```

## Day to day

- `make check` runs ruff, the format check, mypy and the tests, as CI does (the repo's `scripts/check.sh judge`,
  which also checks `uv.lock` matches `pyproject.toml`).
- Ruff also gates complexity: at most 12 per function (C901) and 50 statements (PLR0915). Split a function that
  grows past them rather than adding a `noqa` or raising the limit in `pyproject.toml`.
- Tests never call a live API and need no keys. `tests/test_cli_end_to_end.py` runs `web-evals score` against a
  stub on localhost through `VALAR_BASE_URL` and `EXA_BASE_URL`.

## Changing the judge

A change to a version's prompts, models, budgets or evidence providers is a **new judge version**: a new
file in `src/web_evals/scoring/versions/`, pinned in `tests/scoring/versions/test_frozen.py`, and made the default
(`judge_version.JUDGE_VERSION`) only once it has been checked. A released version file is never edited.

Code changes can move scores too (a client, retries, how evidence is laid out in a prompt) without touching
any version file. That is allowed, but say so in the PR and in `CHANGELOG.md`: the version file only promises
that changing it may change scores, not that leaving it alone keeps them.

A new setting that changes what a call sends goes into `CallSettings` (read by the client's `read_call_settings`), so
results record it, a resume compares it and `--like` replays it. Leave it out of the fingerprint
(`harness/records.py`: `_NOT_FINGERPRINTED`) only if it can't change a score, and say why in the comment there.

The requests v1.0 sends are pinned as text in `tests/golden/v1_0_requests.json`
(`tests/scoring/versions/test_v1_0.py`). A failure there prints a diff of what changed. If the change is on
purpose, rewrite the file from today's rendering with `uv run pytest tests/scoring/versions/test_v1_0.py
--regen-golden`, review its diff, and add a `CHANGELOG.md` line saying v1.0's requests changed.

`tests/golden/saved_run/` is a run directory as web-evals 1.0 writes it, and
`tests/harness/test_store.py::test_a_run_dir_this_release_saved_still_loads` checks today's code still reads it and
summarizes it to the same figures. It has no `--regen-golden`: never rewrite it to make the test pass. A change that
fails there would stop people's saved runs from loading. Make the code read the old form too, or, if dropping it is
on purpose, say so in `CHANGELOG.md` and add the new form next to the old one rather than replacing it.

## Commits and pull requests

Follow the repo's [CONTRIBUTING.md](../CONTRIBUTING.md) (commit subjects scoped to the project: `fix(judge): ...`).
On top of that, a user-visible change to the judge adds a `- ` line under `## [Unreleased]` in `CHANGELOG.md`.

## AI coding agents

[AGENTS.md](AGENTS.md) holds the conventions agents should follow in this project. Keep it in sync when the ones
above change.
