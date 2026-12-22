# Comments

Default: no comment. Readable names and types are the documentation. If a reader can tell what something does from
the code, leave it uncommented: a constant, a field and a `Literal` value are named, not described.

Write a comment only when the code can't say it: a non-obvious why, a hidden invariant, a known limit. Never narrate
a field, flag or call whose name already explains it, and never copy a neighbour's comment just because the file has
them.

Before committing, read every `#` line your diff adds and delete each one that doesn't pass the rule above. This holds
in tests too: a test's name and its asserts say what it checks.

If a comment needs more than two lines, rename the thing so it explains itself, move the reasoning into the
docstring of the function or module it belongs to, or put it in the PR. Docstrings are not under this two-line limit:
they state the contract (what is returned, when it is `None`, what is raised) and a module's docstring explains its
design (`store/locks.py`).

A comment never holds what goes stale: counts, dates, "currently", the name of a caller.

```python
# Bad: restates the name
# The vendor config's timeout, in seconds.
timeout_s: float | None = None

# Good
timeout_s: float | None = None


# Bad: a paragraph wedged into the code
# We pass the job's own timeout to aresult and also wrap it in asyncio.timeout, because WebRouter's wait
# has been seen to hang past its timeout on some vendors, and when that happens the job holds its slot and
# its pending record until the whole run ends, so we add a grace period on top and fail it ourselves.
async with asyncio.timeout(timeout_s + _RESULT_GRACE_S):
    response = await job.aresult(timeout=timeout_s)

# Good: one line for the non-obvious why
# Bounds a WebRouter wait that doesn't end at its own timeout.
async with asyncio.timeout(timeout_s + _RESULT_GRACE_S):
    response = await job.aresult(timeout=timeout_s)
```
