# Training method

How any part of the router or the judge is trained, chosen and tested here, so that a gain found on our own questions
also holds on somebody else's. The parts: the tool choice, the provider choice, what an assistant sees of the router,
and the judge.

**The rule: a gain counts only when questions by people outside the project show it on their own, once, for one locked
version.**

In use since December 2026. Results from before then weren't tested this way.

## Four kinds of sets

| Set | Job | Made by | Opened |
|---|---|---|---|
| Training | Fits numbers | Anybody, licence allowing | Freely |
| Development | Chooses between versions | At least half by others | Every look is counted |
| Internal held-out | Stands beside the outside result, never decides | Us, but not whoever trains that part | Once per cycle |
| Outside | Decides | Others, at least two makers | One sealed slice per cycle |

- A set only moves down this list. A set that was opened is development from then on.
- After a slice is opened, the rest of that source counts as opened too for anything fitted to wording.
- A set called new has no question that was used before.

## Folds

- A fold never splits a group: a source family (the sources of one maker), a page, a writer, or close wordings.
- A fitted part reports three scores: its own rows, random folds, and whole source families held out. Only the third
  may stand for new sources, with its interval over redraws of families.
- A part that is one fixed choice is chosen on half of the families and scored on the other half, many times.
- A made set comes from at least 20 sources, none above 5% of it.

## Too simple, too flexible, or too few sources

| Score on its own rows | Score on held-out families | Reading | What to do |
|---|---|---|---|
| Low | Close to it | Too simple | Richer features or a larger model |
| High | Far below, flat as sources are added | Too flexible | A smaller model |
| High | Far below, rising with more sources | Too few sources | New sources, not more rows of the same ones |
| High | Close to it | Enough | Stop training this part |

For a part that is chosen and not fitted, flexibility is the number of options tried. A report names every option.

## The final test

Written down before anything is opened:

1. One locked version per part and cycle.
2. One main claim: better, cheaper or faster. The other two stay within the release limits, on a whole answer.
3. The size of gain that is needed, and the bar: above 0 in 95 of 100 redraws, on the outside questions alone.
4. The number of outside questions, large enough to show that size in 80 of 100 cases.
5. Two judges from different makers. The mean of their two differences meets the bar, and each one alone is above 0 in
   90 of 100 redraws.
6. The current version runs beside the new one, on the same day. Saved scores are never the comparison.

The outside result is reported whatever it is, for each maker apart. A gain too small for the test ends as "not shown",
which is not the same as "no gain" or "no loss".

## The judge

- It has its own four sets and its own owner, who doesn't see scores by provider.
- Sets with an answer key check it without human raters: does it say "right" where the key does?
- Known errors are planted in every new set, and the catch rate is given per set (`webench judge-check planted-errors`).
- In a final test, its evidence never comes from a provider in the comparison.

## One part at a time, then together

Each part is improved alone. Kept changes then go into one build, and that build meets the final test once
(`webench validate`). A change with no result of its own is also taken out of the build once, on development questions.

## What this can't promise

Two makers don't stand for everybody. If a gain differs a lot from maker to maker, a useless change passes more often
than 5 in 100. A taste both judges share is found only by sets with an answer key.
