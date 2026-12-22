# Settings and config

Every setting comes from a place a reader can find, so it is clear what configures what, and a run can record what
it ran with.

## Where settings live

- **What a benchmark runs with** (vendors, tiers, params, prices, budgets, models, what a release builds from) is in
  the TOML files at the repo root: `vendor_configs.toml`, `agent_configs.toml`, `release.toml`. They are read into
  frozen models, and a run records what it used (`run.json`). A value that can change a result never sits as a
  constant in a module.
- **What one command does** is a CLI flag (`cli/settings.py`), passed down as an argument.
- **Keys** come from the environment: `~/.config/webrouter/*.env`, then the repo's `.env`, then the process
  environment (`cli/env.py`). `.env.example` lists every key name; a new key is added there in the same PR.
- **A fixed engineering limit** that changes no result (a timeout's bound, a retry count, a batch size) may be a
  module constant: named for what it is, with its unit, and a comment saying why the number.

## Rules

- **No `os.environ` reads in library code.** A command reads the environment once, at its start (`cli/env.py`), and
  passes down what code needs: a setting a code path needs is its argument, not something it looks up.
  `api/runtime.py` exports the keys for the libraries that read their own (WebRouter, LiteLLM). Some reads in `src/webench` predate this rule: move them to an argument when you change that code. The
  judge has its own key handling (`judge/AGENTS.md`).
- **Required means required.** A key a command can't work without is checked before anything is spent, and its
  absence stops the command with every missing name (`vendors.keys.require_keys`, which raises `MissingKeys`).
  Never a `""` / `None` default followed by code that skips a feature when it is empty.
- **An optional feature is one optional model, never optional fields** scattered through a required one: the
  feature is `X | None`, and its fields inside are required.
- **Keep a name people already set.** Rename a key or a TOML field only with a reason, and say it in the PR: every
  `.env` and every saved run uses the old one.
- **Never print, log or store a key value.** Report its name and whether it is set, missing or refused.

## Example

```python
# Bad: a key read deep in a library, with an empty default and a silent skip
def judge_client() -> Client | None:
    key = os.environ.get("VALAR_API_KEY", "")
    if not key:
        return None
    return Client(key)


# Good: the command checks the key before spending anything, and passes it down
require_keys(["VALAR_API_KEY"], env)
client = Client(api_key=env["VALAR_API_KEY"])
```

## Reviewing

Flag an `os.environ` read outside the CLI's setup, a key with an empty or `None` default, code that branches on a
missing key instead of failing before the run, a result-changing value hard-coded in a module, and a new key missing
from `.env.example`.
