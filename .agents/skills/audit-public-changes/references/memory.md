# Memory: remembered dismissals

Used only when `~/.claude/memory/AGENTS.md` exists. That file's rules govern every read and write; this page
says what the audit keeps. Read only `skills/audit-public-changes.md` and `shared/preferences/*.md` there.

## What a dismissal records

Save one only after the user dismisses a finding in chat (step 7), on the audit's skill page:

| Field | Value |
| --- | --- |
| Scope | the repo (`owner/name`) or the document's name |
| Check | the checklist check that produced the finding |
| Locator | file path, or branch, commit, PR text, slide or paragraph for metadata and documents |
| Title | the report's one-line title for the finding, never the matched text or diff text |
| Severity | P2 or P3, as reported when dismissed |
| Date, reason | when, and the user's reason in their words |

Never save a dismissal for a P0 or P1 finding or a secret. Never save a repo's exposure profile as
`internal`: the profile is decided fresh on every run (`modes.md`).

## Applying it (before the step 6 report)

A P2 or P3 finding is marked `dismissed (memory, <date>)` and stays listed only when a saved dismissal
matches its scope, check, locator **and** title, and its severity now is not higher than when it was saved.
A dismissed finding stays visible but does not count toward the verdict or the severity tally: if every
P2 left is dismissed, the verdict is as if it were not there. Anything else, including a new finding in a
file where another one was dismissed, is reported normally.
A dismissal never hides a P0, a P1 or a secret.
