# Python rules

Ruff and strict mypy check what a tool can (`./scripts/check.sh <project>`). These rules are the rest.

## Style

- Names say what a thing is or returns: `final_responses`, `is_out_of_credit`, `pending`. No abbreviations (`cfg`,
  `resp`, `ev`); a constant carries its unit (`_SEARCH_TIMEOUT_S`). Use the words the docs use (`vendor config`,
  `answer writer`, `verdict`), in code, docstrings and tests alike.
- Type hints on every parameter and return. `X | None`, never `Optional[X]` or `Union[...]`.
- Guard clauses and early returns instead of nesting. Three levels of `if`/`for`/`with`/`try` inside each other is
  too deep: flatten it with a guard, a comprehension, a table or a function.
- A comprehension, not a loop that appends.
- A table (a `MappingProxyType` dict) instead of an `if`/`elif` chain that maps one value to another
  (`PROVIDER_KINDS` in `vendors/errors.py`).
- `with` for every file, lock, client and process.

## Module design

- Put new code in the module that owns its concern. Read the package layout first and follow it; a new concern gets
  its own small module. No `utils` / `helpers` / `misc` modules.
- Keep modules small and single-purpose; past ~300 lines, look for the second concern inside.
- Dependencies between modules point one way. Never import another module's private (`_`) name.
- A CLI command is a thin dispatch: `cli/` parses and prints, `api/` does the work. A command's JSON output writes
  nothing but JSON to stdout; anything else goes to stderr.
- One module owns each file a run writes (`store/`); nothing else writes it.
- Each outside system (WebRouter, an HTTP client, a model, the clock) is reached through one seam, a `Protocol`
  (usually in a `ports.py`), so tests pass a fake there and nowhere else.

## Typing and models

- Data is a pydantic model or a frozen dataclass, frozen and refusing unknown fields
  (`model_config = ConfigDict(frozen=True, extra="forbid")`, as `models.Record` sets). A closed set of values is a
  `Literal` or a `StrEnum`.
- No defensive type coercion: declare the strict type and trust the caller. A caller holding raw data (a dict read
  from JSON) validates it into the model first, so misuse fails where it happens.
- Validation that several fields share is an `Annotated` type with a `BeforeValidator` / `AfterValidator`, not a
  `@field_validator` copied onto each model.

## Records on disk

Run folders outlive the code that wrote them, and published numbers are traced to them.

- A record's meaning never changes in place. A new field gets a default, so older records still load; reading code
  keeps reading what older versions wrote (`LEGACY_ANSWER_WRITER_PREFIX` in `models.py`).
- Anything that can change a score is pinned and recorded: question files by sha256, the answer writer's prompt by
  its bytes' sha256, the judge by its version file (`judge/AGENTS.md`). Say in the PR when a change can move scores.

## Async

- All I/O in async code is awaited. Never a blocking call (`requests`, `time.sleep`, a sync subprocess wait) inside
  an `async def`; wrap unavoidable blocking work in `asyncio.to_thread`.
- Every outside call is bounded: `asyncio.timeout` with a named constant in seconds, failing as the domain's error
  (`_bounded` in `vendors/webrouter.py`).
- Await into a named variable on its own line, then pass the variable, so every place the function waits is a
  statement of its own.

```python
# Bad
return VendorOutput(vendor=config.vendor, cost_usd=await price(config))

# Good
cost_usd = await price(config)
return VendorOutput(vendor=config.vendor, cost_usd=cost_usd)
```

## Model conversion

- Convert one model into another by naming every field: `Target(a=source.a, b=source.b)`.
- Never splat a dump (`Target(**source.model_dump())`) and never copy with
  `Target.model_validate(source, from_attributes=True)`: what crosses the boundary must be visible at the call.
- Writing a model to disk or the wire (`record.model_dump_json()`) is not a conversion and is fine.
- Write the field-by-field constructor inline where the conversion happens, even when several places repeat it
  (`avoid-single-use-one-line-functions.md`).

## Errors

- Every error a user can see is one class in the project's `errors.py`, subclassing its base (`WebenchError`), named
  for the state it reports, without an `Error` suffix: `LockHeld`, `PinnedFileChanged`. Its message says what happened
  and what to do next. An `errors.py` holds exception classes only. The judge's error names are public API
  (`web_evals.__all__`): they stay as they are.
- The code that does the failing I/O raises the domain error, catching only the exceptions that I/O raises. Never a
  function or `try`/`except` that only converts one error into another (`anti-patterns.md`).
- Specific exceptions only; never a bare `except:` or a catch-all that hides a bug.
- Chain with `raise ... from exc`. Use `from None` only when the cause could quote a key or a request, with a comment
  saying so.
- A failed vendor call is classified in one place, `vendors.errors.classify_failure`, as `ours`, `retryable` or
  `vendor`. Don't write a second classifier; extend that one.

## Function design

- Keep functions small and single-purpose. Past ~40 lines, or three levels deep, split by concern.
- A function returns one thing. Several values that travel together are one model whose fields say what each is,
  never a bare tuple to unpack. A parameter has the name of the field it feeds.

```python
# Bad: four values to unpack in the right order
def _webrouter_rules() -> tuple[dict[str, set[str]], dict[str, set[str]], set[str], set[str]]: ...

vendors, params, efforts, depths = _webrouter_rules()


# Good
class WebRouterRules(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    vendors_by_tool: Mapping[str, frozenset[str]]
    params_by_tool: Mapping[str, frozenset[str]]
    efforts: frozenset[str]
    search_depths: frozenset[str]


def _webrouter_rules() -> WebRouterRules: ...
```

- No `**kwargs: Any` pass-through: name every parameter with its type. Where a few call shapes differ, take a typed
  flag. Arguments past the obvious first ones are keyword-only (`*`).
- No mutable default arguments.
