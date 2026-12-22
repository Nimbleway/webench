# No unused code

Never write code nothing calls: no function, method, property, class, field, setting, flag, constant, parameter,
branch or test helper "for later". Later adds it when it has a caller.

When you find unused code, in your diff or anywhere you are working, delete it. You don't need to be asked. Unused
code is not free: every reader has to work out that nothing calls it, it drifts from the code around it, and it
reads as a feature the system has.

Keep it only with a good, explicit reason, written as a comment where it lives:

```python
# Kept for records written before schema 3, which still name it.
def legacy_status(record: Response) -> str: ...
```

"Might be useful", "symmetry with X" or "was there before" are not reasons.

## How to check

- Search every caller before keeping a symbol: `rg -n "\bname\b"` across `webench/`, `tests/`, `judge/`,
  `question_generation/` and `scripts/`. A symbol only tests call is unused, unless the test checks a contract other
  code relies on.
- A public name (`judge/`'s `__all__`, a CLI flag, a field of a record that is written to disk) is used by people
  and files outside the repo: removing one is a breaking change, said in the PR.
- Entry points, pytest fixtures and pydantic validators are called by name: they are used even when nothing calls
  them directly.

## Examples

```python
# Bad: a property added "in case" and never read
class VendorConfig(BaseModel):
    @property
    def is_deep(self) -> bool:
        return self.tier in {"high", "xhigh"}

# Good: removed; the code that needs the tier reads `tier`
```

```python
# Bad: an option no caller passes, kept "for flexibility"
async def search(config: VendorConfig, query: str, router: Router, *, retries: int = 0) -> VendorOutput: ...

# Good: no parameter until a caller needs it
async def search(config: VendorConfig, query: str, router: Router) -> VendorOutput: ...
```
