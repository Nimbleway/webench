# Report format

Used by SKILL.md steps 6 and 7.

The report is read in a terminal and in the desktop app, so write plain GitHub-flavored Markdown that degrades gracefully at any width.

## Rendering rules

- No ANSI colour codes, no HTML, no box-drawing characters, no ASCII art dividers. Markdown headings and lists only.
- Never rely on colour or emoji alone to carry meaning. Severity is the literal text `P0`–`P3`. At most one leading marker per finding, and the text must still read correctly without it.
- Keep prose lines short: aim for one sentence per line, under roughly 100 characters. Long paragraphs wrap unpredictably in narrow terminals.
- Use fenced code blocks **only** for copy-paste content: commands, proposed replacement text, redacted evidence snippets. Terminals do not wrap inside a fence, so never put report prose, findings, or tables in one.
- Put each locator on its own line as `` `path/to/file.ext:42` `` so terminals can linkify it. Do not bury it mid-sentence.
- Tables only for short, scannable facts, at most three narrow columns, never with prose in a cell. When in doubt use a bullet list.
- Nest lists at most one level deep.
- Use `##` and `###` headings only. Blank line between findings.
- The verdict must be readable in the first two lines, without scrolling and without any rendering.

## Structure

Open with a heading and a verdict line, then a one-line severity tally:

```text
## Public-release audit: feature/xyz → main

**BLOCK**: 0 P0 · 1 P1 · 2 P2 · 1 P3
Repository: public (github.com/org/repo) · 7 commits · 12 files · metadata in scope
```

Verdict words: `BLOCK` (any P0 or P1), `CHANGES REQUESTED` (P2), `PASS` (none, or P3 only).

Then the findings, in severity order, each shaped like this:

```text
## [P1] Short imperative title

`src/config/loader.ts:88`

- **Category:** confidentiality | secret | privacy | license/IP | security | claim | docs | metadata | policy
- **Confidence:** high | medium | low
- **Evidence:** concise, redacted description tied to the changed content
- **Impact:** why publishing this creates a concrete problem
- **Remediation:** the smallest safe change, or the reviewer who must decide
```

For a metadata finding, the locator line names the surface instead of a path, for example `` `commit a1b2c3d, "fix loader for acme prod outage"` ``, `` `branch: feat/acme-migration` ``, or `` `PR #214 description` ``. Add two things:

- **Status:** whether the text is still reword-able (unpushed), needs a coordinated force-push, or is already permanent.
- The corrected text verbatim in a fenced block, so the fix is a copy-paste:

```text
fix(loader): retry config fetch on transient failure

The loader now retries once on a 5xx before surfacing the error.
```

Close with these sections, each a short bullet list:

- `## Scope audited`: base and head, committed range, worktree state, artifact types, repository visibility, and which metadata surfaces were read.
- `## Checks completed`: applicable checklist areas, one per line.
- `## Needs review`: unresolved ownership, legal, security, or policy questions that are not confirmed findings.
- `## Not audited`: unavailable context, tools, generated output, external links, runtime behavior, or other explicit limits, including any metadata surface that could not be read, such as a PR that is not yet open or comments unreachable without network access.

Omit `Needs review` entirely when empty rather than printing an empty heading. `Scope audited`, `Checks completed`, and `Not audited` are always present.

If no actionable findings exist, say so directly under the verdict in one line and skip the findings section, but still print scope, checks, and limitations. Do not invent findings to populate the report. Do not claim absolute compliance; say that no issues were found within the audited scope.

End with a single line confirming the standing rule (SKILL.md step 8) is now active for this repository or document.

Scale the report to the finding count. A clean audit should fit on one screen. A large one stays scannable because every finding has the same six or seven labelled lines in the same order: never reorder or rename the labels.

## Document mode

Same structure, with these changes so a non-engineer can act on it:

- Verdict words: `DO NOT SHARE YET` (P0/P1), `FIX THEN SHARE` (P2), `OK TO SHARE` (none or P3 only). Keep the tally.
- Locator: slide, page or paragraph number plus its first few words, never the sensitive value itself.
- Drop the `Status` line. Put the proposed replacement passage in a fenced block under each finding.
- Add `**Ask:**` with who must sign off when the fix is not a rewrite: legal, security, the account owner, or product marketing.
- `## Scope audited` lists each layer as `inspected` or `not inspected`: body, speaker notes, comments, tracked changes, file metadata.

## Next-step options (step 7)

| Verdict | Typical options |
| --- | --- |
| `BLOCK` / `DO NOT SHARE YET` | fix the P0/P1 items now; fix only P0/P1 and defer the rest; rotate or revoke the exposed secret; escalate to security or legal review |
| `CHANGES REQUESTED` / `FIX THEN SHARE` | apply the content fixes; rewrite the flagged metadata |
| `PASS` / `OK TO SHARE` | proceed as drafted; save the report; re-audit after further changes |
| any | write the report to a file; walk through findings one at a time and decide each |
