# Trying one change

`webench try <experiment.toml>` answers one question: is this change worth keeping? It asks today's version and the
changed one the same questions at the same time, judges the answers, and says KEEP, DROP or NOT SHOWN, once.

**KEEP means "goes into the next build", no more.** The release check (`webench validate`) has the last word. It also
holds the total of time and cost.

## Running it

```sh
uv run webench try trials/my-change.toml --dry-run   # starts every side, prints cost and chances, pays nothing
uv run webench try trials/my-change.toml             # asks, judges and reads. Run it again to resume
```

1. Write the experiment file and commit it. It names the questions, the models, the stop price, the rule and the sides.
2. Run the dry run. It says "don't run" when even the best possible gain would rarely be kept.
3. Run it. A trial that stopped goes on with the same command. An answer that was paid for is never asked again.
4. Read the word. A trial is read once: another rule or more questions are refused afterwards.

## The experiment file

```toml
description = "Does the shorter page text make answers cheaper?"
suite = "my-questions"
harness = "claude-code"
models = ["claude-sonnet-5-5", "claude-opus-5-5"]
max_usd = 40.0
rule = "change_rule.toml"
earlier = ["runs/agent/earlier-a", "runs/agent/earlier-b"]   # how much answers cost and differ

[today]
name = "today"
webrouter = "webrouter[all]==0.19.0"
release = "0.19.0"

[[changes]]
name = "short-pages"
webrouter = "webrouter[all] @ git+https://github.com/<org>/webrouter@<full commit>"
release = "short-pages"
best_gain = { total_cost_usd = -0.1 }
best_gain_source = "where the figure comes from"
```

A trial can end early. With this table, the first questions are asked before all others, and the rest only when one
change gained enough on them:

```toml
[stop]
after = 50
unless = { total_cost_usd = -0.05, latency_s = -0.05 }
```

A question with an answer whose price nobody knows is left out of that look. When fewer than half of the questions are
left, the gain can't be told and the trial goes on.

A side is a name plus how to start it. `must_serve` lists the tools the assistant has to be given. A changed side also
needs all of today's tools, unless `drops` names those it leaves out on purpose.

## What the dry run checks

- **Every side really starts.** Each one is started with each assistant as in the paid run, with the same keys and
  settings. Only the model is a stand-in on this computer. So a side that would serve fewer tools is seen for free.
- **What it costs:** answers and judging, beside the stop price.
- **What it can show:** how often each word would come out at the best possible gain, at half of it and at none. The
  figures come from made-up trials drawn from the `earlier` answers.

## How a word is reached

| Word | When |
|---|---|
| KEEP | quality, cost or time is surely better, none is surely worse, and quality surely lost no more than the floor |
| DROP | one is surely worse, whatever else is better |
| NOT SHOWN | neither. Today's version stays. It isn't proof that nothing changed |

**Time and cost are decided on the typical answer, and the total must not have risen** (`time_and_cost = "typical"` in
the rule file). The total depends on a few very slow answers, so a small test rarely shows even a large true gain in
it. The price of this choice: a change that makes most answers faster and a few much slower can look better than it is.
Three things guard against it:

- The total must not have risen.
- The report always shows both, and names the slowest answers of each side.
- The release check holds the total too.

"The typical answer" is the average ratio of the two sides, question by question, with every question counting the same.
With `time_and_cost = "total"` the total decides instead. The rule file is committed before the first call, and the
report names the setting. Never change it after seeing a result.

**An answer that failed or ran out of time counts as 0,** never as missing. The report shows how many each side had.

**An error that isn't the side's own,** such as a refusing model provider, stops the trial. The same command asks that
block again.

**An answer whose cost nobody knows** takes cost out of the decision. The report says how many each side had.

**With several changes,** the bar is shared by all of them. The winner is chosen on four fifths of the questions and
measured on the other fifth, five times in turn. Its lines show that measurement and decide nothing.

## What it can't say

- Why a side is better. `explain.md` in the trial's folder says where the time and money went.
- How a change does on other questions, models or days than those it was tried on.
- Which of two settings helped, when one side changes both.
