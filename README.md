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
| [`docs/`](docs/) | [Methodology](docs/methodology.md) and [limitations](docs/limitations.md): read these before quoting a number |

The V2 questions behind webench.net are kept out of this repo as a separate dataset. `--suite` takes a dataset
folder or an `s3://` location, so you can run them, or your own, when you have access.

## Quick start

You need Python 3.12, [uv](https://docs.astral.sh/uv/), and an API key for each vendor you compare. Copy
[`.env.example`](.env.example) to `.env`. The repo ships a five-question `example` suite: its
[README](data_sets/example/README.md) lists the headers a dataset needs.

Start with `--dry-run`: it makes no billed call and shows each setting's calls, estimated cost and missing keys. It
prints its plan with no keys set, and exits 1 until the keys it names are set. The two vendors below need
`NIMBLE_API_KEY` and `PARALLEL_API_KEY`. Search also needs `ANTHROPIC_API_KEY`, for the model that writes its answers.
Judging adds `EXA_API_KEY` and `VALAR_API_KEY`.

`run research` asks only the research questions and `run search` only the search ones. Each has its own vendor configs.

```sh
uv run webench run research --suite example --vendor-configs nimble.research@low,parallel.research@low --dry-run
uv run webench run search --suite example --vendor-configs nimble.search@base,parallel.search@low --dry-run
# spends money; prints its folder
uv run webench run research --suite example --vendor-configs nimble.research@low,parallel.research@low --name try1
uv run webench judge --run runs/v3/<folder>
uv run webench board --run runs/v3/<folder>   # board.json and summary.md
```

Coding agents: read [AGENTS.md](AGENTS.md) first. It covers every command and what it costs.

### Use your own data

Copy the example under your own name, here `mydata`:

```sh
cp -R data_sets/example data_sets/mydata
sed 's|example/|mydata/|g' data_sets/suites/example.toml > data_sets/suites/mydata.toml
```

1. Replace the rows in the copy's `*.questions.jsonl` files. Each row needs `id`, `tool`, `query` and `split`.
2. Run `shasum -a 256 data_sets/mydata/*.questions.jsonl`. Put each file's new `sha256` in its manifest
   (`search.toml`, `research.toml`), with your own `name`, `description` and `license`. The copied `README.md` and
   `LICENSE-simpleqa` describe the example's rows: replace the first with your own and delete the second.
3. Don't need search or research? Delete its manifest from `manifests` in `data_sets/suites/mydata.toml`.
4. Run `uv run webench datasets` to check the files. Then run the command of each tool your rows have, with
   `--suite mydata`: `run search` for search rows, `run research` for research rows.

Your copy sits in a clone of a public repo, so don't commit private rows. To keep them outside the clone, see the
[example's README](data_sets/example/README.md#use-your-own-data). A run copies its questions into its folder under
`runs/`, which is gitignored.

## Comparing with webench.net

The site's published numbers came from an earlier harness and judge version, so a run of this repo won't
reproduce them exactly. The method is the same: fresh questions, a judge that checks the live web, and paired tiers.

## Develop, security, license

- `./scripts/check.sh .` runs what CI runs. See [CONTRIBUTING.md](CONTRIBUTING.md).
- Report security problems privately, as [SECURITY.md](SECURITY.md) describes.
- [Apache License 2.0](LICENSE), unless a data file's manifest says otherwise.
