# Contributing

This repo holds four uv projects, each with its own `pyproject.toml` and lockfile:

- the repo root: the benchmark and the `webench` CLI (`src/webench/`, `tests/`);
- [`judge/`](judge/): web-evals, the judge;
- [`question_generation/`](question_generation/): the question builder;
- [`webrouter_data_driven/`](webrouter_data_driven/): webrouter's data-driven router, published to PyPI.

This file covers what applies to all of them. A project can add its own rules: [`judge/CONTRIBUTING.md`](judge/CONTRIBUTING.md)
does, for example a `CHANGELOG.md` line in every pull request that touches `judge/`. When the two differ, the project's
own guide wins for changes inside that project; this file applies everywhere else.

## Setup

You need [uv](https://docs.astral.sh/uv/). Run commands from the repo root:

```sh
uv run webench --help
```

Keys go in the repo's `.env` (gitignored; copy [`.env.example`](.env.example)) or your shell, never in a committed
file. Never print, log or store a key value: see [SECURITY.md](SECURITY.md#credentials).

## Checks

```sh
./scripts/check.sh .          # the root project: locked install, ruff, mypy and tests, as it configures them
./scripts/check.sh judge      # the same for another project; run it on every project you touched
./scripts/test_check.sh       # the tests of check.sh itself, when you change it
```

Tests run offline and need no keys.

## CI

Every pull request and every push to `main` runs:

- **CI** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)):
  - `scripts/check.sh` on the root and on each top-level folder with a `pyproject.toml`, found at run time, so a new
    project is checked without editing the workflow;
  - `scripts/test_check.sh`, the tests of `check.sh`;
  - gitleaks over the full git history, since a key removed in a later commit is still in the history.
- **CodeQL** ([`.github/workflows/codeql.yml`](.github/workflows/codeql.yml)): code scanning of the Python code and
  of the workflows. It also runs weekly.

A project can add its own job to `ci.yml` when it needs more, such as other Python versions or operating systems.

## Commits and pull requests

- Conventional-commit subjects, with the project as the scope: `fix(webench): ...`, `feat(judge): ...`,
  `test(question_generation): ...`. A change across the repo (docs, CI) takes no scope: `docs: ...`.
- Every top-level path needs an owner in [`.github/CODEOWNERS`](.github/CODEOWNERS) (the org's coverage check fails
  without one).
- Never commit run output: `runs/` is gitignored.

## License

Contributions are accepted under the [Apache License 2.0](LICENSE), the same license as the code. The question sets
in [`data_sets/`](data_sets/) are under it too, unless a file's `.toml` manifest has a `license` field that says
otherwise. Give a new question file's manifest one.

## Conduct and security

See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md). Report security problems privately, as [SECURITY.md](SECURITY.md)
describes, never in a public issue.

## AI coding agents

[AGENTS.md](AGENTS.md) is the guide for coding agents. Keep it in step when the rules above change.
