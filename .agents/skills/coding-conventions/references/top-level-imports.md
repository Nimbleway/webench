# Top-level imports

Imports go at the top of the file, in ruff's order (standard library, third party, ours). Ruff sorts them.

An import inside a function is allowed only for one of these reasons, given in the function's docstring or a short
comment beside the import:

- **An optional extra:** the module comes from an extra (`s3`, `train`) that a default install lacks. Catch the
  `ImportError` and raise the error that says which extra to install (`storage/objects.py`'s `s3_store`).
- **A heavy library only some commands use** (litellm, WebRouter), so the commands that don't use it start fast.
- **A proven circular import** that restructuring can't remove. Prefer a `TYPE_CHECKING` block when only the type is
  needed (`webench/errors.py`).

`judge/` is stricter: top-level imports only (`judge/AGENTS.md`), and its rule wins there.

Not a reason: keeping an import "close to where it is used", a linter warning, or avoiding a cycle you could remove
by moving code to the module that owns it.

```python
# Bad: no reason; the module is in every install and cheap to import
def parse(path: Path) -> dict[str, object]:
    import tomllib

    return tomllib.loads(path.read_text())


# Good
import tomllib


def parse(path: Path) -> dict[str, object]:
    return tomllib.loads(path.read_text())
```
