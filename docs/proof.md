# The proof: one file, one command

`webench release proof` takes a router from the vendors' answers to a verdict. One TOML file names the run; the command
runs every step in order and stops at the first that doesn't pass.

```sh
uv run webench release proof --config proof.toml --out <folder> --dry-run
uv run webench release proof --config proof.toml --out <folder> --through question_check
uv run webench release proof --config proof.toml --out <folder>
```

## The file

```toml
judge = "web-evals-v1.0"            # the judge's version; another one is refused
benchmark_max_usd = 400.0           # most to spend on the vendors' answers and judging them; the one value that may change
question_check = "vendor-questions" # the [check.stages.<name>] of release.toml that the questions must pass

[questions]
benchmark = "s3://<bucket>/questions/january"   # a folder per suite of release.toml's [benchmark]
validation = "s3://<bucket>/questions/january-validation"
validation_sha256 = "0000000000000000000000000000000000000000000000000000000000000000"

[questions.benchmark_sha256]        # each suite's manifest.toml, by tool
search = "0000000000000000000000000000000000000000000000000000000000000000"
research = "0000000000000000000000000000000000000000000000000000000000000000"

[router]
datasets = "s3://<bucket>/router-training"
datasets_sha256 = "0000000000000000000000000000000000000000000000000000000000000000"
baseline = "0.18.0"                 # the released WebRouter the candidate is compared with
depth = false                       # true builds the depth model too (needs the train extra)

[site]                              # optional: also write the site's webbench.json, into the proof's folder
base = "site/webbench.json"
run_date = 2027-01-15
```

`models = ["<name>", ...]` at the top limits the agent models of `agent_configs.toml`. A location is a folder, relative to
the repo root, or an `s3://` prefix.

## The steps

| Step | What it runs | It passes when |
|---|---|---|
| `benchmark` | `release benchmark`: every vendor answers, the judge scores | every question is answered and judged |
| `question_check` | `check --stage <question_check>` on each board's run | the questions can rank vendors |
| `pilot` | `release run`: build the router from those boards, score it, ask the first questions | the pilot's gate passes |
| `half`, `full` | `validate half`, then `full` | each stage's gate passes |
| `report` | `release report` | every stage through full passed |
| `site` | `site export`, only with a `[site]` table | the file is written; nothing is published |

## What is refused before anything is asked

- A question set or training set whose `manifest.toml` isn't the one the file pins.
- A benchmark question that is also a validation question: the router would be judged on what its table was built from.
- Another judge version than the file names. How good the judge is isn't checked here: see `webench judge-check`.
- The same folder with another proof file or release file, `benchmark_max_usd` aside.
- A file of a passed step that was changed since.

## Spending

`--dry-run` prints the most each step left may spend: `benchmark_max_usd`, then the release file's caps for the pilot,
half and full stages. No step spends past its cap by more than the answers already under way and their judging.
`--through <step>` stops after a step, so each paid step can be looked at before the next.

## `proof.json`

Written in the folder after every step: the proof file as it was read, the release file's sha256, the scorer version, and
per step its state (`passed`, `failed`, `unfinished`), the reasons, what it spent over every attempt and the sha256 of each
file it rests on. The same command again keeps the steps that passed and carries on: an `unfinished` step asks only what is
missing. The command exits 0 when every step it was asked for passed.
