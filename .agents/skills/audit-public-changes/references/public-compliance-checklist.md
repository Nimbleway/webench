# Public Compliance Checklist

Use this checklist for every audit, selecting all sections relevant to the changed public surface. Repository-specific rules take precedence. Treat legal and license questions as review flags unless the evidence is definitive.

## 1. Confidentiality and internal information

Check changed content, examples, fixtures, metadata, and filenames for:

- internal URLs, hosts, dashboards, tickets, chats, documents, repository names, codenames, architecture, roadmaps, pricing, metrics, customer data, or incident details
- employee, contractor, partner, prospect, or customer names when publication was not clearly intended
- screenshots, recordings, images, PDFs, archives, and document metadata containing private tabs, comments, paths, author names, coordinates, or revision history
- local paths, usernames, private package names, private network ranges, environment names, account IDs, resource IDs, or operational runbooks that reveal internal topology
- statements that reveal exploitable weaknesses, nonpublic defensive gaps, or unsupported fallback procedures

Allow public company and product names when the context is already public and appropriate. Prefer reserved domains such as `example.com` and fictional names in reusable examples.

## 2. Secrets and sensitive configuration

Check both content and Git history introduced by the branch for:

- API keys, tokens, passwords, private keys, certificates, signed URLs, session values, webhook secrets, database strings, cloud credentials, and populated `.env` files
- realistic credentials in tests, docs, logs, shell history, recordings, encoded blobs, or generated outputs
- configuration that weakens authentication, authorization, encryption, tenant isolation, origin checks, or production safety

Distinguish obvious placeholders from usable values. If a real secret may have been committed, recommend blocking publication, rotating or revoking it, and purging it according to repository policy. Redact the value in the report.

## 3. Privacy and personal data

Check for personal, behavioral, account, support, analytics, health, financial, location, or authentication data. Include fixtures, logs, screenshots, sample payloads, and telemetry examples.

Verify that public examples use synthetic data and do not enable re-identification. Flag collection, retention, deletion, tracking, cookie, consent, or data-sharing claims that contradict the implementation or public policy.

## 4. Licensing, copyright, and intellectual property

Check whether the delta:

- copies or closely adapts code, prose, images, diagrams, fonts, datasets, schemas, prompts, or examples from third parties
- adds or changes dependencies, vendored code, generated code, submodules, model artifacts, or binary assets
- removes or alters license headers, copyright notices, attribution, provenance, `LICENSE`, `NOTICE`, source-offer instructions, or third-party notices
- uses material whose license, author, source, modification notice, redistribution terms, patent terms, trademark conditions, or compatibility is unclear
- changes packaging or distribution in a way that may trigger new source, notice, attribution, or reciprocal-license obligations
- claims ownership, originality, endorsement, certification, or affiliation without support

Inspect manifests and lockfiles when dependencies change. Do not label a license compatible or incompatible without sufficient evidence. Request owner or legal review for ambiguous, custom, source-available, copyleft, asset, dataset, or trademark terms.

## 5. Security and safe public guidance

Check for:

- code or instructions that introduce injection, path traversal, unsafe deserialization, authentication bypass, privilege escalation, insecure defaults, sensitive logging, or supply-chain risk
- exploit details for an unpatched or nonpublic vulnerability
- examples that disable verification, expose broad permissions, bind unsafe services publicly, or encourage copying production-unsafe configuration
- security guarantees, compliance claims, threat-model statements, or vulnerability-handling promises unsupported by the code or policy
- debugging endpoints, source maps, verbose errors, internal identifiers, or operational controls unintentionally exposed in public builds

Judge exploitability and public impact, not merely the presence of security-related keywords. Route plausible vulnerabilities through the repository's security process.

## 6. Public claims and organizational risk

Check prose, examples, comments, changelogs, and UI copy for:

- inaccurate product behavior, availability, compatibility, performance, pricing, roadmap, support, SLA, privacy, security, accessibility, or regulatory claims
- absolute promises such as “always,” “never,” “guaranteed,” “fully compliant,” “secure,” or “anonymous” without strong support
- customer, partner, benchmark, testimonial, certification, award, or market-position claims lacking public approval or citation
- disparaging competitor language, speculation presented as fact, or wording that unnecessarily advertises product weakness or internal limitations
- instructions inconsistent with the current public API, supported versions, or deployment model

Prefer precise, verifiable wording. Do not hide real limitations that users need for safe and accurate operation.

## 7. Documentation and public usability

Check that:

- commands, paths, identifiers, snippets, configuration keys, imports, and output examples are internally consistent
- public links are appropriate and not private, malformed, stale, or misleading
- new behavior is documented where repository policy requires it; removed behavior and migration impact are explained
- examples use safe placeholders and clearly separate development from production guidance
- terminology, capitalization, voice, version support, and navigation match the surrounding docs
- changed generated docs match their source and are not hand-edited contrary to repository rules
- accessibility-sensitive text, headings, link labels, alt text, and tables remain understandable

Only verify external links over the network when authorized and useful. Otherwise list link reachability as not audited.

## 8. Repository and release hygiene

Check for:

- accidental build output, caches, logs, editor files, archives, large binaries, temporary notes, conflict markers, patch artifacts, or unrelated changes
- executable-bit, symlink, line-ending, file-mode, filename-case, or generated-file changes with unintended cross-platform consequences
- missing tests, validation, changelog, migration note, release note, sign-off, provenance, or contributor declaration required by repository policy
- changes to contribution, governance, security, ownership, funding, or community-health files that create unintended commitments

Commit messages, branch names, and PR-facing text get their own section below.

Do not treat style preferences as compliance failures unless repository policy makes them required or they materially affect public trust and usability.

## 9. Public metadata: branches, commits, PRs, and release notes

Apply this section whenever the change lands in a public repository, a public mirror, or a public forge. Metadata is permanent and indexed; a commit message cannot be quietly edited after it is pushed.

Surfaces to read: branch name; every commit subject and body in the audited range, plus trailers, co-author lines, and author email domains; tags and release names; PR title, description, and review comments; linked issues; changelog and release-note entries.

### 9.1 Leakage

Flag text that names or links to:

- customers, prospects, deal sizes, contract terms, or named accounts
- internal hostnames, dashboards, clusters, environments, service names, private repository names, or codenames
- incident IDs, postmortem content, on-call detail, or outage causes not yet publicly disclosed
- private tracker links or IDs, and private discussion links: Slack, Notion, Linear, Jira, Confluence, Google Docs, internal wikis
- employee, contractor, or partner identities where publication was not intended, including personal email addresses in author or co-author fields
- unreleased products, roadmap, pricing, headcount, internal metrics, or org structure

### 9.2 Over-detail

Accurate, non-secret text can still say too much. Flag when public text:

- narrates internal decision-making, failed attempts, or who requested the change and where
- describes internal architecture, thresholds, quotas, or operational limits the public code does not already reveal
- gives enough detail about a security fix to reproduce the vulnerability, absent coordinated disclosure
- carries agent or tooling narration, prompt fragments, internal review chatter, or scratch reasoning
- restates competitive positioning, internal criticism of a vendor or competitor, or speculation as fact
- would lose its sensitive content entirely if trimmed to the facts a reviewer needs

The test is not length; it is whether the surplus detail is what creates the exposure. A thorough explanation of the *code* is good open-source practice. A thorough explanation of the *company* is not. Never recommend removing a limitation, breaking change, deprecation, or security caveat that users need in order to act correctly.

### 9.3 Convention and hygiene

- branch name follows repository convention and carries no customer, codename, or ticket-title leakage
- commit subjects match required format (for example conventional commits) and describe the change, not the workflow
- PR description fills the repository template and does not paste internal status updates
- release notes describe shipped behavior only, with no unreleased commitments and no internal metrics
- author and committer identities are the intended ones; no stray internal email domains or unintended co-author trailers
- referenced issues and links resolve for an outside reader

### 9.4 Remediation

State whether the text is still changeable:

- unpushed commits: reword with `git commit --amend` or an interactive rebase before pushing
- pushed but unmerged: reword and force-push if the branch is not shared, otherwise coordinate
- merged or tagged: the message is effectively permanent; recommend a follow-up note or, for genuinely sensitive content, escalate to whoever owns history rewriting and secret rotation
- PR titles, descriptions, and comments: editable in the forge, but edits may be visible in the edit history and in notification emails already sent

Always propose the corrected text verbatim rather than describing the fix abstractly.

## 10. Final consistency check

Before reporting:

- ensure each finding points to changed content and has a concrete public impact
- merge duplicates that share one root cause
- remove speculative findings that cannot be supported
- redact sensitive evidence
- distinguish confirmed blockers from questions for owner, security, or legal review
- state gaps caused by missing base refs, unavailable generated output, lack of network access, or untested runtime behavior
- reject the usual excuses: "the key was revoked" (it still shows hostnames and patterns), "we will rewrite history later" (clones and forks keep it), "it is only test data" (check it is synthetic)

## 11. Documents shared externally

For decks, one-pagers, blog posts, case studies, customer emails and docs pages (document mode). Read every layer the file carries; an unread layer is `not inspected`, never clean.

- customer, prospect or partner names, logos and quotes without written permission to use them publicly
- usage, revenue, customer counts, deal sizes, discounts or pricing that is not on the public site
- roadmap, unreleased features, dates and launch plans
- benchmarks, success rates, latency, scale or coverage numbers without a dated, reproducible source
- superlatives and competitor comparisons without a source ("fastest", "only", "unblockable")
- legal and compliance claims about data collection ("fully legal", "GDPR compliant", "respects every site's terms"): always `needs legal review`, never a pass
- named target sites or data sources in examples, demos and screenshots that imply a third party's data is being collected
- real records or personal data in sample output and screenshots; API keys, account IDs or other customers' names visible in a screenshot
- SLA, uptime or support promises in customer emails
- third-party trademarks and partner logos, and co-marketing claims not agreed with the partner
- internal links, ticket keys, people's names and quotes from internal chat
- hidden content: speaker notes, hidden slides, comments, tracked changes, file author and template metadata
