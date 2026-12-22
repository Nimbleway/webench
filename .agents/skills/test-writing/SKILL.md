---
name: test-writing
description: >
  How to write and fix tests in WebBench: every test passes, a bug fix starts with the test that reproduces it, real
  models instead of mocks, one fake per outside system, offline with no keys, tests that check what a caller relies on
  (no repeated billed call, a resume that redoes only what failed). Read before adding, changing or fixing any test in
  tests/, judge/tests/ or question_generation/.
---

# Writing tests

Follow `coding-conventions` too: these rules are what tests add.

## Every test passes

- All tests pass. Never dismiss a failure as "pre-existing" or "unrelated to my change": find its root cause and fix
  it, or report what blocks the fix.
- A bug fix starts with a test that reproduces the bug and fails, then the fix that makes it pass.
- When a test fails in CI, reproduce it locally with the same command before changing anything
  (`./scripts/check.sh <project>` runs what CI runs). Capture the failing test's name and its first real error, then
  find the cause. Don't change a test to make it pass unless the test itself is wrong, and say why in the PR.

## Offline, with no keys

- Tests make no network call and read no key. Every outside system is faked at its seam: a vendor through
  `tests/vendor_fakes.py` and `tests/runner_fakes.py`, the judge through `tests/judge_fakes.py`, an agent's model
  and web replies through `tests/agent_fakes.py`, object storage through `tests/storage_fakes.py`, WebRouter's router
  files through `tests/router_fakes.py`, a validation run through `tests/validation_fakes.py`, the clock and sleeper
  through `tests/fixtures.py`. A new outside system gets its `Protocol` in a `ports.py` and its fake beside these.
- A test that needs data outside the repo (the parity tests) skips when the env var pointing at it is unset, and
  names that variable in its skip reason.
- `judge/` has its own rules for its one opt-in live test file: `judge/AGENTS.md`, "No live calls in tests".

## Fakes and real models

- Build test data from the real models (`Response(...)`, `VendorConfig(...)`, the builders in `tests/fixtures.py`),
  never `MagicMock()`. A real model catches attribute typos, wrong types and schema drift that a mock hides.
- Reuse the shared fake for a seam; don't write a fresh stand-in inside one test file, and don't add a second fake
  for a seam that has one.
- A fake records what it was asked (`FakeVendor.calls`, `prompt_ids`), so a test can assert on calls made, not only on
  results.
- An interface with a fake and real implementations gets a test that runs them through the same cases, so the fake
  can't drift from the real thing.
- A concurrency guard (a lock, an exclusive create) gets a test that fails when the guard is removed
  (`test_two_processes_never_both_take_over_one_stale_lock` in `tests/test_locks.py`).

## What to test

Test what a caller relies on, through the public function a command calls, not the private steps behind it.

- **Money:** a call that has a final record is never made again, and a resume redoes only the calls that didn't finish
  (`tests/test_resume.py`).
- **Records:** what a command writes to a run folder reads back, and older records still load.
- **Failures:** each failure a user can meet raises its own error class, and a vendor failure is classified as
  `ours`, `retryable` or `vendor` as the user would expect.
- **Output a person reads:** the command's exit code and the lines that tell them what to do next.

```python
# Bad: tests a private step, with a mock that accepts any attribute
def test_plan_builds_calls() -> None:
    sink = MagicMock()
    assert len(_calls_for(sink, prompts(2))) == 2


# Good: through the public path, with fakes that record what was called
async def test_resume_makes_no_repeated_calls(tmp_path: Path) -> None:
    exa = FakeVendor()
    ...
    assert exa.calls == 2
```

## Shape

- One behaviour per test, named for it: `test_lock_from_another_host_is_never_taken_over`, not `test_lock_3`.
- A docstring only when the name can't carry the whole contract (why the case matters, what it guards against).
- Arrange, act, assert, without section comments. A comment in a test passes the same bar as anywhere else
  (`coding-conventions`, `concise-comments.md`).
- `pytest.mark.parametrize` for the same behaviour over several inputs.
- `tmp_path` for every file a test writes; never the repo's `runs/`.
- No `print`. Never sleep to wait for something to happen: use `FakeClock`, `FakeSleeper`, an event or a barrier.
- Tests are typed like the code: `mypy` checks `tests/`.
