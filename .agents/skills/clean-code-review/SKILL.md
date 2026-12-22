---
name: clean-code-review
description: >
  Review Python code in this repo for structure and clean code: small single-purpose modules, frozen models, no deep
  nesting, tables instead of if-chains, one error class per failure, one place per concept, names that say what they
  return, comments that say why. Measures file and function length and nesting with a bundled script. Use when asked
  for a clean-code, structure or architecture review of a diff, branch, PR, module or package, or before opening a PR
  that adds a module. Reports findings; changes code only when asked.
---

# Clean-code review

Review the target (a path, package, branch diff or PR; default: the current branch's diff against `origin/main`)
against `coding-conventions` and the checklist below. Report findings; change code only if asked.

This review is about structure. For correctness bugs, run a bug review as well.

## Steps

1. **Scope.** Resolve the target to a list of Python files. For a diff, review the changed files, but read whole
   functions and modules, not only the changed lines.
2. **Measure.** Run the bundled script on the files or folders:

   ```sh
   uv run python .agents/skills/clean-code-review/scripts/metrics.py <files or folders>
   ```

   It prints file length, function length and nesting depth, with the worst offenders. Run it on the package before
   and after the change: a module over ~300 lines, a function over ~40 lines or three levels deep, or a package whose
   share of those grew, is a finding. Ruff already fails a function over 12 in complexity or 50 statements.
3. **Read for the rules.** Go through `coding-conventions` (start with `references/anti-patterns.md`) and the
   checklist below. For a large target, split it by package across subagents, giving each the rules and the files,
   not your conclusions.
4. **Look for seams.** Code written in parallel or by different people repeats itself: types, hashing, error
   classification, retries, timeouts, file writes, filtering, price lookups. Grep for each and name every copy.
5. **Report.** A list ranked by how structural each finding is (a concept in two places before a long function,
   a long function before a stray comment). Each finding has `path:line`, the rule it breaks, and the concrete fix:
   the new names, the table, the model, the function that goes. Then one paragraph: what already meets the standard,
   and the single biggest structural issue. Keep it under ~1,200 words.

## Checklist

### Data is frozen and typed

- Models refuse unknown fields and are frozen (`models.Record`); small value types are frozen dataclasses.
- Constant collections are a `frozenset` or a `MappingProxyType`. A closed set of values is a `Literal` or `StrEnum`.
- Several values returned together are a model, never a tuple of different things.
- A `Protocol` is the seam to each outside system (`vendors/ports.py`).

### One error class per failure

- Each failure a user can see is one class in `errors.py`, named for the state (`LockHeld`), whose message says what
  to do next.
- Errors are raised where the failing I/O is; nothing in between only re-raises them as another class.
- `from None` only where the cause could quote a key or a request, with a comment saying so.
- Every failed vendor call goes through `classify_failure`; nothing else classifies one.

### Every outside call is bounded

- `asyncio.timeout` with a named constant carrying its unit and a comment saying why the number.
- Slow I/O never runs while holding a lock another process waits on.

### No nesting

- Guard clauses and early returns; the walrus for lookup-then-use.
- Comprehensions instead of loops that append.
- Three levels of `if`/`for`/`with`/`try` inside each other is a finding: flatten it with a guard, a function, a
  comprehension or a table.

### Tables over if-chains; one place per concept

- Mapping one value to another is a table (`PROVIDER_KINDS`), not an `if`/`elif` chain.
- A repeated `try`/`except` becomes one context manager (`_bounded` in `vendors/webrouter.py`).
- Any concept implemented twice (a hash, a classifier, a retry loop, a file write, a filter, a price) is a top
  finding: name each copy and the one place it should live.

### Small modules, each with one job

- A module over ~300 lines usually holds a second concern; a function over ~40 lines, a second step.
- No `utils` / `helpers` modules. `__init__.py` only re-exports.
- Deleting a module beats adding one.

### Names say what they are

- Functions are named for what they return or the state they test (`final_responses`, `is_out_of_credit`), builders
  for their result.
- No abbreviations; constants carry units; names use the docs' words and don't shadow the standard library.

### Comments say why; docstrings state the contract

- No comment that restates the code. A deliberate shortcut is marked `ponytail:` with its limit.
- A docstring says what is returned, when it is `None`, and what is raised. A module docstring explains the design
  when the design isn't obvious (`store/locks.py`).

### Money, keys and records

- Anything that may have been billed is recorded before it is retried, so a resume never pays twice.
- No key or key-quoting text reaches output, a record or an error message.
- A change that can move scores says so in the PR.

## Don't hold code to these

Reviewers over-apply rules. Don't report:

- a long function that is one flat sequence of steps with no nesting and no second concern (a command that runs its
  stages in order);
- a docstring longer than two lines: the two-line limit is for `#` comments;
- a `**params: Any` on a `Protocol` that mirrors an outside library's signature;
- reading an outside library's objects by shape (`getattr`) so the module need not import it.
