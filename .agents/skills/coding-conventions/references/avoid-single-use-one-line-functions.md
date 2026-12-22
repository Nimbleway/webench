# Avoid single-use one-expression functions

Don't create a function when all of these hold:

- Its body is a single expression or statement, however many lines it spans. A `return Model(field=..., ...)` that
  maps one object onto another is one expression, even across ten lines.
- It is called in one place.
- Inlining it keeps the caller readable.

Inline the expression at its call site. If the function's docstring carried a useful note, keep it as a one-line
comment there. Extract a function only when it is reused, names logic that is really complex (branches, loops,
several statements), or is a boundary the design needs (a seam for tests).

A docstring or a descriptive name is not "naming complex logic": `_build_request(args)` around a field-by-field
constructor adds a hop for the reader and nothing else.

```python
# Bad
def _run_name(suite: str, digest: str) -> str:
    return f"{suite}-{digest[:8]}"

folder = runs / _run_name(suite.name, digest)

# Good
folder = runs / f"{suite.name}-{digest[:8]}"
```

## Field-mapping functions: call the constructor, whatever the callers

A function whose whole body passes one object's fields to a constructor is not written at all, even when several
places would call it: the constructor already is that function. Call it at each site, naming every field there, so
the reader sees what crosses the boundary where it crosses.

```python
# Bad: a mapper, however many callers it has
def _search_result(result: Any) -> SearchResult:
    return SearchResult(title=result.title or "", url=result.url or "", content=result.content or "")

results = [_search_result(result) for result in response.results]

# Good
results = [
    SearchResult(title=result.title or "", url=result.url or "", content=result.content or "")
    for result in response.results
]
```

The same holds for a nested model: build it inline inside the outer constructor.
