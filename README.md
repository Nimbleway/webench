# WebBench

The open code behind [webench.net](https://webench.net), a benchmark of web-data APIs for AI agents. It asks every
vendor the same fresh questions and records cost and speed. A judge then checks each answer's claims on the live
web, with no stored answer key.

- **Results**: [webench.net](https://webench.net). Its [methodology](https://webench.net/methodology) explains the
  questions, judge and tiers, and [governance](https://webench.net/governance) covers who runs the boards.
- **This repo**: the harness that runs the boards, the judge, and the generator that writes the questions.

Nimble runs WebBench and scores its own APIs under the same rules as every other vendor.

## What's here

| Path | What it is |
| --- | --- |
| [`webench/`](webench/) | The harness and the `webench` CLI: run vendors, judge, write boards, check run health |
| [`vendor_configs.toml`](vendor_configs.toml) | Every vendor setting (one vendor at one effort tier, fixed params) |
| [`judge/`](judge/) | web-evals, the judge: fact-checks claims on the live web, then scores six dimensions |
| [`question_generation/`](question_generation/) | Writes new questions from facts that changed on the web days earlier |
| [`data_sets/`](data_sets/) | Suites and question sets, each file pinned by sha256 |
| [`docs/`](docs/) | [Methodology](docs/methodology.md) and [limitations](docs/limitations.md): read these before quoting a number. [Comparing two judge versions](docs/calibrate.md), with an offline example: `uv run pytest tests/test_calibrate_example.py` |

The V2 questions behind webench.net are kept out of this repo as a separate dataset. `--suite` takes a dataset
folder or an `s3://` location, so you can run them, or your own, when you have access.

## Quick start

You need Python 3.12, [uv](https://docs.astral.sh/uv/), and an API key for each vendor you compare. Copy
[`.env.example`](.env.example) to `.env`. Start with `--dry-run`: it makes no billed call and shows each setting's
calls, estimated cost and missing keys. The repo ships no questions: point `--suite` at a dataset folder or an
`s3://` location of your own (see [`data_sets/`](data_sets/README.md)).

```sh
uv run webench run research --suite <dataset folder> --limit 5 --dry-run
uv run webench run research --suite <dataset folder> --limit 5 --name try1   # spends money; prints its folder
uv run webench judge --run runs/v3/<folder>
uv run webench board --run runs/v3/<folder>                                  # board.json and summary.md
```

Coding agents: read [AGENTS.md](AGENTS.md) first. It covers every command and what it costs.

## Comparing with webench.net

The site's published numbers came from an earlier harness and judge version, so a run of this repo won't
reproduce them exactly. The method is the same: fresh questions, a judge that checks the live web, and paired tiers.

## Develop, security, license

- `./scripts/check.sh .` runs what CI runs. See [CONTRIBUTING.md](CONTRIBUTING.md).
- Report security problems privately, as [SECURITY.md](SECURITY.md) describes.
- [Apache License 2.0](LICENSE), unless a data file's manifest says otherwise.
