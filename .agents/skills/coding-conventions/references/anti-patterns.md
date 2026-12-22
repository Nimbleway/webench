# Anti-patterns

Every pattern this repo rejects, in one place. Each has a one-line rule; where another reference has the detail, it
is named. Check a diff against this list before committing, and fix what you find in code you touch.

## Errors

**A function or `try`/`except` that only converts one error into another.** When a caller must see a domain error,
the code that does the failing I/O raises it, catching only the exceptions that I/O raises. The layers above let it
through. The CLI already answers every `WebenchError` (exit 2), and `classify_failure` already turns any failed
vendor call into a `VendorFailure`.

```python
# Bad: a wrapper whose only job is to swap the error class
def load_suite(path: Path) -> Suite:
    try:
        return read_suite(path)
    except UnreadableSuite as exc:
        raise SuiteError(str(exc)) from exc


# Good: read_suite raises the error the user sees, so callers call it directly
suite = read_suite(path)
```

**A catch-all that logs and re-raises.** `except Exception as exc: print(exc); raise RunFailed() from exc` in every
method above the I/O turns a bug into "run failed". A bug must surface as itself.

**Two classes for one failure.** Keep one, named for the state it reports (`LockHeld`, not `LockError` beside
`LockHeldError`).

**A secret in an error's cause.** When the exception you catch can quote a key or a request, raise yours
`from None` and say why in one comment. Otherwise chain it: `raise ... from exc`.

## Abstractions

- **Coincidental abstraction:** types or functions merged because they share fields or steps today, not because
  they are the same thing. Keep them separate until they must change together.
- **A `kind` field a function switches on** to behave differently. It is two things: write two types.
- **God object:** one class holding a concern for every tool (a `Formatter` with `search()`, `research()`,
  `browse()`). Each tool owns its own; share only plain values.
- **Single-use one-expression function**, and any field-mapping function
  (`avoid-single-use-one-line-functions.md`).
- **An interface with one implementation, a factory for one product, or a setting for a value that never changes**
  (`ponytail.md`). A `Protocol` that is a seam for tests (`vendors/ports.py`) is not this: it has the real
  implementation and the fake.
- **Reaching through an object to its collaborator** (`self._runner.store.folder`). If you need it, take it as your
  own argument.

## Signatures and returns

- **A bare tuple return of different things, or values to unpack.** Return one model whose fields say what each
  value is (`python-rules.md`, Function design). `tuple[str, ...]`, a sequence of one kind, is fine.
- **Defensive type coercion** (`isinstance`, `dict` or `hasattr` fallbacks for a caller passing the wrong type).
  Declare the strict type; the caller converts. Reading an outside library's object by shape, so the module need not
  import the library (`vendors/errors.py`), is not this.
- **`Optional[X]` / `Union[...]`.** Write `X | None`.
- **An implicit return type.** Every function states one.
- **`**kwargs` pass-through.** Name every typed parameter. A `Protocol` mirroring an outside library's own
  signature (`Router.search`) is the exception.
- **A parameter or option no caller passes** (`no-unused-code.md`).
- **A mutable default argument.** Use `None`, or `Field(default_factory=...)` on a model.

## Code that should not be there

- **Unused code:** functions, properties, parameters, branches or modules nothing calls (`no-unused-code.md`).
- **Scaffolding "for later".**
- **A comment that narrates a name**, or one with counts or dates that go stale (`concise-comments.md`).
- **A catch-all module** (`utils.py`, `helpers.py`, `common.py` with no single concern). Code goes in the module that
  owns its concern.
- **A module that only re-exports moved names.** Update the importers instead, unless the name is public API
  (`judge/`'s `__all__`).

## Modules, settings and output

- **Blocking I/O in an `async def`** (`requests`, `time.sleep`, a sync subprocess wait). Use the async client, or
  `asyncio.to_thread` (`python-rules.md`, Async).
- **An `await` inside a call's arguments** (`Output(cost=await price())`). Await into a named variable first.
- **An unbounded outside call.** Every vendor, model and network call has a timeout (`python-rules.md`, Async).
- **A key, or text that may quote one, in output, a record or an error message.** Redact it (`webench.secrets`) or
  leave it out; never print a key value, only its name and whether it is set.
- **An `os.environ` read in library code, a `""` / `None` default for a required key, or a value that changes
  results hard-coded in a module** (`settings-and-config.md`).
- **An inline import** without a reason in a comment (`top-level-imports.md`).
- **Test data from `MagicMock()`** where the real model fits, or a failing test waved off as "pre-existing"
  (`test-writing` skill).
- **A new dependency for what a few lines do** (`dependency-selection.md`).
