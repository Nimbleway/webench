# WebBench

A benchmark for web search and research APIs. It sends the same prompts to each vendor at each of its effort tiers,
records the answers, cost and latency, and scores every answer with an LLM judge
([web-evals](judge/)) that checks facts against the live web. Published results: [webench.net](https://webench.net).

Status: research code, run from a checkout. It is not on PyPI yet, and the command line may change.

## Requirements

- Python 3.12 and [uv](https://docs.astral.sh/uv/).
- An API key for each vendor you want to compare. A run stops before its first call when a vendor config it
  selects has no key, naming each one: set the key, or name the configs to run with `--vendor-configs`.
- For search: `ANTHROPIC_API_KEY`. A fixed answer writer turns every search vendor's results into an answer, so
  search vendors are compared on their results, not on their own answer models.
- For judging: `VALAR_API_KEY` (the judge model) and the keys of the vendors it checks facts on: `NIMBLE_API_KEY`,
  `EXA_API_KEY` and `PARALLEL_API_KEY`.

Copy [`.env.example`](.env.example) to `.env` (gitignored) and fill in what you have.

## Quick start

From the repo root. Start with `--dry-run`: it makes no billed call and prints, per vendor config, the calls, the
estimated cost and time, and whether the keys, the answer writer and the judge are ready.

```sh
uv run webench datasets
uv run webench run research --suite public-use-cases --limit 5 --dry-run
uv run webench run research --suite public-use-cases --limit 5 --name try1   # spends money; prints its folder
uv run webench judge --run runs/v3/<folder>
uv run webench board --run runs/v3/<folder>                                  # board.json and summary.md
```

[`scripts/webench_example.sh`](scripts/webench_example.sh) runs this loop on a few prompts.

## How it works

- **Suites** ([`data_sets/suites/`](data_sets/suites/)) name the question files a run uses, each pinned by sha256.
  `public-use-cases` is the finance and GTM use-case set.
- **Datasets outside the repo.** The V2 questions behind webench.net are a dataset in S3, not files here. `--suite`
  also takes a dataset location (an `s3://<bucket>/<prefix>` or a folder with a `manifest.toml`):
  `uv run webench run search --suite s3://<bucket>/<prefix>/v2-search --dry-run` (needs `uv sync --extra s3` and AWS
  credentials). Its files are downloaded to `~/.cache/webench/datasets`, each checked by sha256, and `run.json`
  records the manifest's sha256: a resume refuses a dataset whose manifest changed. A dataset suite has no labels or
  tier hints; its `manifest.toml` may carry a `[pair_tools]` table, as a suite does.
- **Vendor configs** ([`vendor_configs.toml`](vendor_configs.toml)) are one vendor at one effort tier with fixed
  params, for example `exa.search@high`. A config's identity is a hash of those params.
- **Runs** go to `runs/v3/<suite>-<hash>[-<name>]/` (gitignored): `run.json` (what was asked and the versions it ran
  on), `prompts.jsonl`, `responses.jsonl`, `verdicts/<scorer version>.jsonl`, `board.json` and `summary.md`.
  Re-running the same command, or `--run <folder>`, resumes; only one process writes a folder at a time.
- **Run health.** `webench check --run <folder>` writes `check.json` and `CHECK.md` from saved responses and verdicts.
  Concurrent checks take turns writing the two reports. The answered and judged shares determine the gate exit code. Effort and question quality are reported for
  interpretation. `--stage probe` selects a threshold preset in `release.toml`. The caller decides whether to run
  the next stage. The legacy per-vertical acceptance rules and shell workflows are outside this command's scope.
  With no `--release`, the command reads the repository's `release.toml` if present and otherwise uses the built-in
  thresholds. An explicit file must exist.
  In `check.json`, `quality[].provider_hashes` identifies the lowest eligible representatives for saturation,
  Friedman and the noise comparison. `quality[].spread.best_config_hashes` lists every revision that attained its
  vendor's best score on a question counted toward spread, including ties. Markdown shows hashes when names collide.
  In Python, `webench.api.check(run_dir)` returns a `RunHealthOutcome` with the gate result and both report paths.
  Outside a checkout it uses built-in thresholds unless you pass `root=` or `release=`.
- **Exit codes:** `run` exits 1 when a call ended in our own error or is still pending (resume it), `judge` exits 1
  when a response couldn't be scored (usually a judge or evidence vendor out of credit; fix it and judge again).

webench.net's current scores were made with an earlier implementation and judge, which are not open source, so
numbers from this repo aren't directly comparable with the site's.

## What's here

| Path | What it is |
| --- | --- |
| [`src/webench/`](src/webench/) | The benchmark: vendors, runner, store, scoring, board, and the `webench` CLI (`cli/`) |
| [`tests/`](tests/) | Offline tests; no keys or network |
| [`vendor_configs.toml`](vendor_configs.toml) | Every vendor config and the answer writer |
| [`data_sets/`](data_sets/) | Suites and question sets, one manifest per file |
| [`docs/`](docs/) | Methodology, limitations, and a run-rules template |
| [`judge/`](judge/) | web-evals, the open judge, developed here |
| [`question_generation/`](question_generation/) | The builder that writes new questions from recent web changes |

## Develop

```sh
./scripts/check.sh .                     # locked install, ruff, mypy, tests: what CI runs
./scripts/check.sh judge                 # each folder with a pyproject.toml is its own project
```

[CONTRIBUTING.md](CONTRIBUTING.md) covers setup, checks, what CI runs, commit style and the license of contributions.

## Security

Please don't open a public issue for a security problem. Report it privately through
[GitHub security advisories](../../security/advisories/new), as [SECURITY.md](SECURITY.md) describes. It also lists
where your data goes when you run a benchmark, judge it or generate questions.

## License

The code and the question sets in [`data_sets/`](data_sets/) are under the [Apache License 2.0](LICENSE), except
where a file's manifest `license` field says otherwise. [`judge/`](judge/) carries its own copy of the same license.
A license never covers the web pages a question links to.
