# Exposure profiles and document mode

Used by SKILL.md step 1. The profile decides what is in scope. "Public" means who will see it, not only the
GitHub visibility flag.

## Contents
1. Profiles
2. Finding the profile
3. Declaring a profile
4. History scan
5. Document mode

## 1. Profiles

| Profile | Example | In scope |
| --- | --- | --- |
| `public` | an open-source repo | content and all metadata |
| `publishes-content` | a private repo that builds the public docs site | the declared published paths plus what generates or deploys them (templates, site config, build and deploy scripts, data they pull in); PR, commit and branch text are out of scope |
| `external-or-future-public` | a private repo that will be made public | everything, as for `public`, plus what a flip to public exposes: closed PRs and review threads, issues, releases, all branches and tags. Offer the history scan once |
| `external-share` | a deck, doc or email, no repo | the whole document and every layer it carries |
| `internal` | everything else | nothing: say the audit does not apply, and run it anyway if the user insists |

## 2. Finding the profile

Exposure can only be raised by what you find, never lowered. Go through all of these:

1. **Live visibility.** `gh repo view --json visibility,isFork`. `PUBLIC` is final: the profile is `public`
   whatever else says.
2. **Declaration on the default branch.** Read it from the default branch, never from the branch under audit:
   find the branch with `gh repo view --json defaultBranchRef -q .defaultBranchRef.name` (or
   `git symbolic-ref --short refs/remotes/origin/HEAD`, then `origin/main`, then `origin/master`), and read
   `git show origin/<default>:AGENTS.md` (or `CLAUDE.md`), section `## Public exposure`. A branch could
   otherwise lower its own audit. If the audited diff touches that section, report it as a P1 finding.
3. **Signals.**
   - a docs-site config (`mint.json`, `docusaurus.config.*`, `mkdocs.yml`, `CNAME`, a Pages or Vercel
     deploy) pointing at a public domain
   - README or repo description words such as "preview", "beta", "open source soon"
4. **Hints.** No list of known repos ships with this copy, so hints don't apply; live visibility, the
   declaration and the signals above decide the profile.
5. **Ask** when any signal is present or unknown and nothing above settled it. Never assume `internal` when
   there is a signal. Offer the profiles as options, with what each puts in scope.

The highest exposure found wins. Say in the report which source decided it.

## 3. Declaring a profile

After the first audit of a repo that is not plainly `public`, offer to draft this section for the repo's
`AGENTS.md`, to be merged on the default branch. Write it only after the user says yes.

```markdown
## Public exposure

- profile: publishes-content
- published paths: docs/, snippets/
- public URL: https://docs.example.com
```

Later audits and other agents read it there.

## 4. History scan

Only for `external-or-future-public`, offered once per repo. The offer says it fetches from every remote,
so it runs only after the user accepts. It never prints a full secret: the redaction rule applies to tool
output as well as to the report.

1. `git fetch --all --tags`. This writes remote-tracking refs, local tags and `FETCH_HEAD`, and needs the
   network; it never touches the worktree. No `--prune`, which would delete local refs. Without the fetch, a
   stale clone misses remote-only branches and reports clean.
2. If `gitleaks` is installed: `gitleaks git --redact --no-banner --report-format json --report-path <tmp>`
   and read the JSON. If it is missing, say so in `Not audited` and suggest installing it.
3. A pattern pass over `git log -p --all` that prints only `commit:path:line:class`, never the match.
   This copy has no pattern file. Record that pass under `Not audited` and rely on the gitleaks scan.
4. Read commit messages, branch names, tag names and the hits in chunks. Never load the full patch stream.
5. List the GitHub surfaces separately: closed PRs and their review threads, issues, releases and their
   notes, Actions logs. Audit them when `gh` can reach them, otherwise put them under `Not audited`.

## 5. Document mode

For anything shared outside the company that is not a repo change: decks, one-pagers, blog posts, case
studies, customer emails, docs pages.

- **Inputs:** pasted text, an attached file (docx, pptx, pdf, md), or a page read through a connector
  (Google Drive, Notion). Prefer the original file: exports and connector reads often drop speaker notes,
  comments and tracked changes.
- **Layers:** body, titles, speaker notes, hidden slides, comments, tracked changes, file metadata (author,
  company, template name), image alt text and any text visible in screenshots. In the report, list each
  layer as `inspected` or `not inspected`. A layer you could not read is never "clean". When notes or
  comments matter and are missing, ask for the original file.
- **Audience first.** Ask who receives it (a named customer, a partner, the public). For a named recipient,
  their own name and data are expected; flag other customers' names, internal-only data and pricing beyond
  what was quoted to them.
- **Checks:** checklist section 11, plus sections 1, 3 and 6.
- **No writes.** Never share, comment on, move or edit the document during the audit. Fixes are proposed as
  replacement passages in the report.
- **No repo tools needed.** Works without git, `gh` or a disk. Without `AskUserQuestion`, list the next
  steps as numbered options and wait.
