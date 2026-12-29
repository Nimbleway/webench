# Components

webench is one command line over parts that can each be changed on their own. This page says where each part lives,
what goes in and out of it, and what the others may use.

| Component | Lives in | Commands | Settings | Reads | Writes |
|---|---|---|---|---|---|
| Data | `question_generation/`, `webench/datasets.py` | `question-generation`, `datasets` | `recipes.toml`, a dataset's `manifest.toml` | Pages and feeds | Question files, pinned by sha256 |
| Judge | `judge/`, `webench/scoring/` | `judge`, `judge-check` | The scorer version | A run's `responses.jsonl` | `verdicts/<scorer version>.jsonl`, `checks/` |
| Router: tool and depth | `webench/router/` (`tool_table`, `stage2*`) | `router build plan-tools`, `plan-depth` | `[tool_table]`, `[stage2]` in `release.toml` | A pinned dataset | `tool_table.json`, `stage2.json`, `candidate.json` |
| Router: providers | `webench/router/` (`method_table`, `measures`, `modes`) | `release benchmark`, `router build plan-providers` | `[benchmark]`, `[method_table]` | `board.json` | `method_table.json`, `candidate.json` |
| Agents and MCP servers | `webench/agent/`, `webench/harness/` | `agent`, `agent --harness` | `agent_configs.toml`, `harness_configs.toml` | A suite, a WebRouter build | A folder under `runs/agent/` |
| Validation and evaluation | `webench/validation/`, `check/`, `report/` | `validate`, `check`, `board`, `release run` | `[validation]`, `[check]`, `harness_rules.toml` | A candidate, a suite, verdicts | `report.json`, `gate.json`, `run_report.json`, `board.json` |

`webench/api/` and `webench/cli/` put the components together. Everything else in `webench/` is shared code: models,
stores, storage, vendors, the runner, hashing and statistics.

## The rules

1. **Components meet in files first.** Records, boards, candidates and reports name their schema version, and their
   reader refuses one it doesn't know. Question files are pinned by sha256. So a component can be rewritten while its
   files stay. `gate.json` doesn't name a version yet.
2. **In code, use only a component's listed modules.** `tests/test_component_borders.py` holds the list, and fails on
   any other use and on a listed module nobody uses.
3. **Shared code uses no component.** Five lines still do; the same test lists them, and they are to be removed.
4. **A change to one component is one pull request:** its code, its tests, its settings and its docs. A change to
   shared code is a pull request of its own.
5. **A new component** is a package with its own settings, tests and page in `docs/`, one command in a file of its
   own under `webench/cli/`, and a row here.
