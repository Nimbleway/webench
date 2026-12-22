---
name: coding-conventions
description: >
  WebBench's code conventions, each with good and bad examples: the reuse-first ladder, the anti-patterns this repo
  rejects (error-conversion wrappers, coincidental abstractions, tuple returns, unused code), Python style, module
  design, errors, settings and keys, comments, when not to extract a function, imports and new dependencies. Read
  before writing or reviewing code in src/, tests/, judge/ or question_generation/.
---

# Coding conventions

The one-line versions are in the root `AGENTS.md` ("Engineering rules"). Each reference below has the full rule
with examples. Read the ones that match what you are changing. A project's own `AGENTS.md` (`judge/AGENTS.md`) adds
its rules; where the two differ inside that project, the project's wins.

| Reference | Read when |
|---|---|
| `references/ponytail.md` | Before writing any code: the reuse-first ladder, root-cause bug fixes |
| `references/anti-patterns.md` | Always, and when reviewing: every pattern this repo rejects, in one list |
| `references/no-unused-code.md` | Always: add nothing no one calls; delete unused code you find |
| `references/python-rules.md` | Any Python: style, module design, typing, async, model conversion, errors |
| `references/settings-and-config.md` | Adding a setting, key, constant or file of settings; any `os.environ` read |
| `references/concise-comments.md` | Before committing: review every comment your diff adds |
| `references/avoid-single-use-one-line-functions.md` | Extracting a helper or a field-mapping function |
| `references/top-level-imports.md` | Adding an import |
| `references/dependency-selection.md` | Adding a runtime dependency to a `pyproject.toml` |

## Code to read first

Parts of the code that already follow the rules. Each is named for the rule it shows, not as a model in every
respect.

- **Bounding a call:** `_bounded` in `src/webench/vendors/webrouter.py`: a timeout with a named constant carrying
  its unit, failing as the domain's error. (The same file returns tuples from `_cost` and `submit_research`: not the
  example to follow there.)
- **One place decides, by table:** `PROVIDER_KINDS`, `STATUS_KINDS` and `classify_failure` in
  `src/webench/vendors/errors.py`: every failed vendor call is classified there.
- **One error class per failure, named for the state:** `src/webench/errors.py`; `LockHeld`'s message
  says what to do next.
- **A seam for each outside system:** the `Protocol`s in `src/webench/vendors/ports.py` and `src/webench/ports.py`,
  so tests pass fakes and the modules import neither WebRouter nor an HTTP library.
- **A concurrency guard with the test that fails without it:** `src/webench/store/locks.py` and
  `test_two_processes_never_both_take_over_one_stale_lock` in `tests/test_locks.py`.
