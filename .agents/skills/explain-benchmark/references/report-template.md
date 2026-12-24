# Report template

Put this in front of the generated `explain.md`. Keep it to one page.

```markdown
# <later arm> against <reference arm>: <benchmark>, <dataset>

**Result.** Quality <change, interval>. Total cost <change, interval>. Median time <a> to <b>, p90 <a> to <b>.
In one sentence: what is better, and what it costs on the other two.

**Where the cost went (exact).** Web <change>, mostly <tool · provider · effort>. Model <change>, because
<more turns or tokens | a higher cost per turn>. Paging, polling and failed calls: <counts per answer>.

**What each arm ran (counts).** <the two or three choices that differ most: calls, and share of answers using them>

**What controlled comparisons show (measured).** <contrast or shift with one thing varied, and its effect>.
None, if every contrast changes several things.

**Hypotheses about quality.** For each:
- Seen: <association, with the reference arm's score on the same questions>
- Could also be: <harder questions, another setup, chance>
- Would settle it: <the run that changes only this>

**Examples.** <one gain and one loss, from section 6, and what their traces show>

**Limits.** <verdicts that rest on one setup, calls at $0 of unknown price, missing fields, exclusions,
prices as of, questions per group>

**Verified.** <n> of <n> totals match <the original report>. <Any that don't, and why.>
```
