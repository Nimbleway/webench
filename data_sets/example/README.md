# example

Five questions (3 search, 2 research) that show what a dataset looks like: an example to copy, not a benchmark to
quote.

## Headers

Each line of a `*.questions.jsonl` file is one question: a JSON object with these keys.

| Header | Required? | What it is |
|---|---|---|
| `id` | required | The question's name. Unique across the whole suite. |
| `tool` | required | `search` or `research` for `webench run`. `extract` and `browse` are for `webench agent` and `webench validate`. |
| `query` | required | The question, as sent to the vendor. For a job, it holds the instructions, the task and the schema. |
| `split` | required | `test` or `pick`. A run asks `test` unless you pass `--split pick`. `webench board` counts only `test`. |
| `category` | optional | The topic. |
| `difficulty` | optional | Your own label, such as `easy`. webench doesn't act on it. |
| `reference_date` | optional | A date, as YYYY-MM-DD. Adds "(Asked as of <date>.)" to the `query` a vendor gets. The judge doesn't see it. |
| `output_schema` | optional | The JSON schema the answer should match. The judge also scores schema compliance. Part of a job. |
| `instructions` | optional | How to do the work. Part of a job. |
| `task` | optional | The one thing to find out. Part of a job. |
| `use_case` | optional | The kind of job, such as `research` or `dataset_building`. Only Nimble gets it, and only with a job. `research` is Nimble's default, so it changes nothing. |
| `tier_hint` | optional | `low`, `medium`, `high` or `base`: the tier to ask. Acts only with `--tier-hint` and a `[tier_hint]` table in the suite. |
| `schema_version` | optional | The version of this row format: 1, the default. |

- **Jobs:** `instructions`, `task` and `output_schema` together make a research question a job. Only Nimble and
  Parallel research get the three in their own fields, without the `reference_date` line. Every other vendor gets
  `query`, so `query` must hold all three.
- **Today's date:** `{today}` in `query`, `instructions` or `task` becomes the day of the run (UTC).
- **Other columns** are kept and ignored, except `source_feed` and `source`, which `judge-check closed-book` groups by
  (`category` when a row has neither). `canary` is SealQA's own.
- **No reference answers:** the judge checks answers on the live web. The sources' own answers were left out.

## Manifest and suite

- Each data file has a manifest ([`search.toml`](search.toml), [`research.toml`](research.toml)). webench reads its
  `source` (the data file), `sha256` and `tools`. A test requires a `license` for every suite in this repo. `name` and
  `description` are for readers.
- The suite, [`../suites/example.toml`](../suites/example.toml), lists the manifests under `manifests`. With no `name`,
  a suite is named for its file.

## Use your own data

Follow [Use your own data](../../README.md#use-your-own-data) in the main README.

To keep private rows outside this clone, use a folder of your own with your data files and one `manifest.toml`. It
needs no suite file. Give each data file an entry:

```toml
[[files]]
name = "search.questions.jsonl"   # the data file, inside this folder
sha256 = "<the file's sha256>"
source = "written by us"          # where the rows come from
license = "private"
tools = ["search"]
```

Then pass the folder: `--suite <folder>`. The suite is named for the folder. A run still copies its
questions into its folder under this clone's `runs/`, which is gitignored.

## Where the rows come from

- **Search:** 3 questions from [SimpleQA Verified](https://huggingface.co/datasets/google/simpleqa-verified),
  `simpleqa_verified.csv` at revision `0dc97e0d28d8233463e005cdc4475cc2a13ba2dc`. The number in each id is its
  `original_index`. MIT license. It is built on OpenAI's SimpleQA, whose license is in
  [`LICENSE-simpleqa`](LICENSE-simpleqa).
- **Research:** 2 questions from [SealQA](https://huggingface.co/datasets/vtllms/sealqa), `seal-hard.parquet` at
  revision `0e75db526ad93dd039714897b7631afc03510e30`. Apache-2.0: the license text is this
  repo's own [LICENSE](../../LICENSE).

The question text is unchanged. We chose the ids, `split`, `difficulty`, `reference_date` and the job fields, and
wrapped the last question as a job. `category` is the source's topic. No row names a private individual.
