# Dependency selection

First ask whether a dependency is needed at all: the standard library, a dependency the project already has, or a
20-line function often does the job (`ponytail.md`).

When one is needed and more than one library could do it, compare them before picking:

1. **Adoption:** downloads (pypistats.org) and GitHub stars.
2. **Maintenance:** the last release and commit. Flag anything not released in over 12 months.
3. **Footprint:** how many packages it pulls in (`uv tree --package <name>` after a trial add). Fewer means less to
   audit and a smaller lockfile.
4. **License:** compatible with Apache-2.0, the license of this repo.

Pick the one that wins on 1 and 2. Use 3 to break a tie, or to overrule the popular pick only when the difference is
large. A library that fails 4 is out.

## Where it goes

- A dependency only some commands need goes in an extra (`[project.optional-dependencies]`, as `s3` and `train` are),
  imported where it is used with the `ImportError` turned into an error that names the extra
  (`top-level-imports.md`).
- Each project has its own `pyproject.toml` and `uv.lock`: add the dependency to the project that uses it, and commit
  the lockfile with it.

## Surfacing the comparison

When the choice isn't obvious, put a small table in the PR (downloads, last release, packages pulled in, license) so
the trade-off is on record and nobody re-argues it later.
