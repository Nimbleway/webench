# Comparing judge versions

`webench judge-check calibrate` answers one question: is another judge version better than the one you use? Every
version judges the same answers, whose errors you already know, and a rule you wrote beforehand chooses one, or none.

All examples below are invented. The real judge checks facts on the live web, so a paid run needs real questions with
real answers: it finds nothing about an invented bridge, whatever the version.

## See it work first, offline

```sh
uv run pytest tests/test_calibrate_example.py
```

This runs a whole comparison, from the dry run to the choice, with two made-up judges: no key, no cost. It prints
`2 passed`. Its config and answers are in [`docs/examples/calibrate/`](examples/calibrate/), good files to copy from.
The careful judge notices every wrong total, the hasty one only some, so it ends with:

```text
careful-judge is chosen: better than hasty-judge on number by +30.0 points (+16.4 to +40.9)
```

To read the report it writes, keep its folder (pytest empties that folder first):

```sh
uv run pytest tests/test_calibrate_example.py --basetemp /tmp/calibrate-example
cat /tmp/calibrate-example/test_the_example*0/runs/v3/calibrate-example/checks/calibrate.md
```

The made-up judges exist only in that test, so `webench judge-check calibrate` can't run the example's config itself.

## Make a second judge version

A judge version is a file in `judge/src/web_evals/scoring/versions/`, named without `.json`. The repo ships
`web-evals-v1.0`. To test a change, copy it under a new name and set its `version` key to that name:

```sh
cd judge/src/web_evals/scoring/versions
sed 's/"version": "web-evals-v1.0"/"version": "web-evals-v1.1"/' web-evals-v1.0.json > web-evals-v1.1.json
cd -
```

Then edit the copy, such as a prompt under `metrics`. Never edit the shipped file. A copy with a missing or misspelled
key is refused by name. So is a copy that changes only its name and `description`: it could only compare the judge
with itself. For how much the judge's scores vary by chance, use the judge command's `--repeat-sample`. Each version
runs on the models its own file names under `reference_models`, so you can compare models too.

Both versions run on the code you have installed, so this compares version files only. A change to the judge's code
can't be compared this way.

## 1. Write the answers

A cases file holds one JSON object per line. Two kinds of rows are useful, and a file may mix them:

- **A copy with a known error**, beside its original. A good judge scores the copy lower.
- **A labelled answer**, `right` or `wrong`. A good judge scores the right ones higher.

```json
{"id": "bridge", "question": "How long is the Fennimore bridge?", "answer": "It is 412 metres long.", "citations": ["https://example.com/bridge"]}
{"id": "bridge-number", "question": "How long is the Fennimore bridge?", "answer": "It is 618 metres long.", "citations": ["https://example.com/bridge"], "error": "number", "original": "bridge", "dimension": "factual_accuracy"}
{"id": "ferry-1", "question": "When does the Osk ferry stop for winter?", "answer": "On 1 November.", "label": "right"}
{"id": "ferry-2", "question": "When does the Osk ferry stop for winter?", "answer": "It runs all year.", "label": "wrong"}
```

| Field | Meaning |
|---|---|
| `id`, `question`, `answer` | Required. Each `id` is used once |
| `citations` | The answer's links |
| `output_schema` | The JSON schema the answer had to match, if any |
| `vendor` | Who wrote the answer, by its WebBench name, such as `exa`: that vendor never fact-checks it. Another name is refused |
| `error`, `original` | On a copy: your name for the kind of error, and the `id` of the answer it was made from, with the same question |
| `dimension` | On a copy: the score the error should lower. Without it, overall quality is compared |
| `label` | `right` or `wrong`, never on a copy |

Dimensions: `factual_accuracy`, `coverage`, `result_quality`, `sources_cited`, `hallucination`, and `schema_compliance`
(only scored against an `output_schema`: the copy and its original both need one, with `properties` or of type `array`).

The line you want to improve needs at least 20 different questions, and 30 or more is better (see
[Limits](#limits)). Ten answers to one question count as one.

**Or plant the errors in a run.** With `[planted]` instead of `cases`, the copies are made from a judged run's good
answers, as `judge-check planted-errors` makes them. The run needs verdicts from the reference version, and isn't
changed. The copies are saved in the calibration's folder, so it resumes on the same ones if the run changes later.

## 2. Write the config

```toml
name = "stricter-numbers"          # the folder: runs/v3/calibrate-stricter-numbers/
reference = "web-evals-v1.0"       # the judge you use now
candidates = ["web-evals-v1.1"]    # one or more to compare with it
cases = "my_cases/numbers.jsonl"   # relative to the repo root
seed = 0                           # any whole number: it fixes the random draws behind the ranges
usd_per_answer = 0.05              # your guess at one verdict's cost, for the dry run only

[rule]
target = "number"                  # the line that must get better
max_loss = { undamaged = 3.0 }     # and what may be lost elsewhere, in points
max_missing = 0.0                  # the share of a version's answers that may lack a score
max_tries = 3                      # how often a version may fail at one answer
```

You may leave out `seed`, `usd_per_answer`, `max_loss`, `max_missing` and `max_tries`. The last two are then 0 and 3.

To plant errors in a run, replace the `cases` line with this table, at the end of the file:

```toml
[planted]
run = "runs/v3/my-run"
size = 30                          # how many good answers to copy
kinds = ["number", "date"]         # number, date, name, no_sources, half
```

`target` and the names in `max_loss` are lines of the report:

| Line | What it measures, in points out of 100 (higher is better) |
|---|---|
| each `error` name | How far the copy's score falls below its original's |
| `undamaged` | The overall quality given to `right` answers and to originals |
| `right_wrong` | The mean quality of `right` answers less that of `wrong` ones |

A candidate passes when the target is `better`, no other line is `worse`, and each `max_loss` line is shown to lose less
than its limit. Of several that pass, the one with the largest gain on the target is chosen.

**Missing scores count against a candidate.** A verdict can fail, or lack a score. The report's tables leave such an
answer out, so a candidate could look good by failing on the hard ones. It must therefore pass a second time, with the
worst value wherever it lacks a score the reference has: 0 points for a right or original answer, 100 for a wrong one,
and no fall for a copy (or the reference's own value, if the reference scored the copy higher than its original). When
that second reading sinks it, the conclusion says so, with the number of scores it lacks. A score that only the
reference lacks is left out both times.

## 3. Run it

```sh
uv run webench judge-check calibrate --config my_cases/calibrate.toml --dry-run      # checks, count, cost; no call
uv run webench judge-check calibrate --config my_cases/calibrate.toml --max-usd 20   # spends money
```

Both need the judge's keys: copy `.env.example` to `.env` and fill in `VALAR_API_KEY`, `NIMBLE_API_KEY`,
`EXA_API_KEY` and `PARALLEL_API_KEY`. The dry run only checks that they are set, so any placeholder will do for it. It
also needs both version files and your cases file, prints the folder and the number of answers to judge (answers times
versions), and writes nothing.

**Refused before any call, in the dry run too:** a config or cases file with a mistake, a target or `max_loss` line with
fewer than 20 questions, an unknown `vendor`, a version that doesn't score a dimension your cases name, versions whose
overall quality counts different dimensions, a version file whose `version` key isn't its file name, two versions whose
files differ only in name and description, a `schema_compliance` copy without a usable `output_schema`, and an answer
whose `vendor` is the only search provider in the reference's file, since nobody is left to check its facts.

`--max-usd` covers all versions together. If it stops early, or isn't decided, the same command judges only the
answers whose verdict is missing, failed or lacks a score the comparison needs. The answers tried least come first, so
the ones that stopped a run can't keep it from the others.

**A version gets `max_tries` tries at an answer,** one per run, so it can't fail on hard answers until it is lucky. A
try is a verdict that failed or lacks a needed score. A failure uses up no try when its saved error clearly says that it
was on your side: the account is out of credit, over its quota or lacks a permission, the key is refused, or your own
network is down. Any other failure does, a timeout, a busy model host or a bare HTTP 403 included. After the last try
the version leaves that answer alone, and its score stays missing. When that happens to more than `max_missing` of a
version's answers, the comparison ends without a choice. To try again, use another `name`, which judges every answer
again. That is a new test: when you report a result, say how many you ran.

The first real run saves the rule, seed, versions and a digest of the answers in `plan.json`. Changing any of them later
is refused, so the test can't be bent to its result: give the config another `name` to start again. `usd_per_answer`,
`--max-usd` and `--workers` may change.

Don't edit the folder's files or delete lines from them. Tries are counted from the saved verdict lines, so a deleted
line would give a version another try, and no check finds that. If `plan.json` is gone but verdicts or a choice are
there, or the saved verdicts no longer give the choice in `choice.json`, the command refuses and repairs nothing: put
the files back, or use another `name`. A lost report is written again.

## 4. Read the result

The command prints the conclusion. `checks/calibrate.md` in the calibration's folder has the tables,
`checks/calibrate.json` the same numbers, and `choice.json` the choice. No default changes: using the chosen version is
up to you.

**When a decision is final.** Once every version has tried every answer, and none lacks more than `max_missing` of the
scores, the calibration is decided, with tries left or not: `choice.json` is saved, with a version or with none. It
stays so. The same command again judges nothing and gives the same report, even if a few verdicts are still missing. To
test again, use another `name`.

**Before that you see counts only.** An unfinished or undecided run shows how many verdicts are in or missing, and no
difference, table or choice, so nobody can stop at a moment that looks good.

- **`better` / `worse`:** the whole range of the difference is above, or below, zero. The range is a 95% bootstrap over
  questions, wider with more candidates (97.5% each for two). A question's right and wrong answers are drawn together.
- **`not shown`:** these questions can't tell. It doesn't mean the versions score alike; more questions may show it.
- **`too few questions`:** under 20, or for `right_wrong` under 20 right or 20 wrong. Its question count is the smaller
  of the two.
- **`none is better: keep ...`:** no candidate passed the rule. This is a final decision too.
- **`not decided`:** a version lacks more scores than `max_missing` allows. Run the same command again.
- **`not decided, and this is final`:** the same, and that version has no tries left. Nothing more is judged.
- **`not finished`:** it stopped early: at the cap, on a refusal, or because three answers in a row failed with the same
  error, as when a model host is down. Errors that differ only in an id, a date or a time count as the same one. Run the
  same command again.

The first table counts, for each version, the answers with a missing score, with a failed try and with no tries left.
Below each candidate's table stands how many answers were left out because only the reference lacks a score. A high
count means the comparison rests on fewer answers than you gave it.

Every version checks an answer with the same evidence vendor, the one the reference picks. If the first line of the
report is a warning, a candidate also gathers evidence in its own way, so a difference may come from the evidence and
not from the scoring.

## Limits

- **Few questions make luck likelier.** With as few as 20 questions the range is a little too narrow, so two equally
  good versions come out as `better` somewhat more often than the 2.5% it promises. Use 30 or more when you can.
- **Planted errors can favour the reference on `undamaged`.** With `[planted]`, the originals are answers the reference
  already scored high, so `undamaged` can lean towards it.
- **A refusal stops the run,** since the next answer may be refused too. One that names your key or account costs no
  try: fix it and run again. One that doesn't say whose fault it is (HTTP 403) does, so an answer that is refused each
  time is left alone after `max_tries` runs.
- **Cases used to tune a candidate can't prove it is better.** It was shaped to do well on them. Compare it on new ones.
