---
title: "Move the full Python 3.8-3.15 pinned environments to a separate repository; keep main to current versions"
status: in-progress
kind: "build"
area: "build/environments"
discovered_during: "Maintainer request after PR 1128 (2026-12-06); inventory of docker/env_conda, docker/env_pipenv, docker/env_uv and requirements/ on main 5ffc178a"
release_note: "required"
towncrier_section: "unknown"
towncrier_type: "other"
towncrier_fragment: ""
---

# Move the full Python 3.8-3.15 pinned environments to a separate repository; keep main to current versions

## Summary

The main repository carries pre-pinned environment files for many Python
versions in three tools, about 5.6 MB of lock files, and the version sets do
not agree:

| Tool | In `main` | Notes |
|---|---|---|
| uv (`docker/env_uv/`) | py310 to py315, plus a root copy of py311 | 3.8 and 3.9 "do not resolve: several requirements need Python 3.10" (`ci_uv_artifact.yml`) |
| Pipenv (`docker/env_pipenv/`) | py310 to py314, plus a root copy of py311; py38 and py39 only as frozen `*.template` files | the workflow offers 3.15, but no `py315/` is committed; the py38 lock (51 KB) is much smaller than py39 (338 KB), not yet explained |
| conda (`docker/env_conda/`) | three unversioned files | no per-version files |

The package itself declares `requires-python = ">=3.8"` and its CI tests 3.8
to 3.15. Maintainer's decision (2026-12-06): `main` keeps environments for
**current** Python versions only (3.11 to 3.15 today), regenerated often for
security fixes; a **separate repository** keeps pre-pinned environments for
**every** supported version, 3.8 to 3.15, in every tool, for users who need
an older interpreter. Users choose either.

## Why it matters

- **Security and upkeep.** Locks for end-of-life interpreters (3.8: October
  2024, 3.9: October 2025, 3.10: October 2026) cannot take current fixes: new
  releases of many dependencies dropped those versions. Kept in `main`, they
  either go stale or block regeneration ("several requirements need Python
  3.10"). Dependabot cannot scan them either: `.github/dependabot.yml`
  enumerates directories by hand because Dependabot pip needs 3.10+ and a
  parent directory pulls in the EOL subfolders.
- **Inconsistency.** Three tools, three different version sets; 3.8 and 3.9
  exist only for Pipenv, as templates no workflow regenerates.
- **Size and noise.** About 5.6 MB of locks in `main`; each regeneration is
  one pull request per version.
- **Users of old interpreters** still need a working pinned environment;
  removing the files without a replacement would break them.

## Current evidence

- `ls docker/env_uv docker/env_pipenv docker/env_conda` on 5ffc178a: the
  folders above; `du -sh`: env_pipenv 2.7 MB, env_uv 2.9 MB.
- `.github/workflows/ci_uv_artifact.yml` and `ci_pipenv_artifact.yml`:
  `SUPPORTED=(3.10 3.11 3.12 3.13 3.14 3.15)`; the Pipenv list once held
  3.8 and 3.9 (commented out).
- `.pre-commit-config.yaml` excludes `docker/env_pipenv/py38/*.template` and
  `py39/*.template`; `.github/dependabot.yml` omits both with EOL reasons.
- `pyproject.toml`: `requires-python = ">=3.8"`; `requirements/legacy.txt`
  holds the 3.8 and 3.9 markers (`numpy>=1.20,!=1.24.0;python_version<"3.9"`).
- Published links that must keep working: `README.md` (raw `py311/`
  `pyproject.toml`, `uv.lock`, `Pipfile`, `Pipfile.lock` on `main`) and
  `docs/source/devel/guide_python_env_manager.rst`.
- Generators: `.github/scripts/flatten_reqs.py`,
  `.github/scripts/uv_project_from_reqs.py` (and the Pipenv equivalent in
  `ci_pipenv_artifact.yml`), fed by `requirements/*.txt`, which
  `tools/generate_requirements.py` writes from `pyproject.toml`.

## Root cause / current understanding

One repository serves two goals with opposite update policies: the newest
safe pins for current interpreters, and frozen, reproducible pins for old
ones. The requirement set in `main` follows current releases, so it no longer
resolves for 3.8 and 3.9, and the old locks have no generator.

## Expected behavior

- `main` holds environment files only for current CPython versions. Proposed
  rule: **the versions that are not end-of-life** (3.11 to 3.15 today), so
  the range moves with the calendar instead of being edited by hand. The
  default (3.11) keeps its paths, so every published raw link keeps working.
- A separate repository holds uv, Pipenv and conda environments for 3.8 to
  3.15, each with a manifest saying which scikit-plots commit and requirement
  set produced it, when, with which resolver version, and its status
  (`maintained`, or `frozen` for end-of-life interpreters).
- Both are generated from one source: `main`'s `pyproject.toml` and
  `requirements/`, at a recorded commit. The separate repository never edits
  requirements by hand, so the two cannot drift silently.
- Docs and README say which to use: `main` for current Python; the separate
  repository for older Python or an exact historical pin.

## Affected paths and ownership

`docker/env_uv/`, `docker/env_pipenv/`, `docker/env_conda/`,
`requirements/legacy.txt`, `.github/workflows/ci_uv_artifact.yml`,
`.github/workflows/ci_pipenv_artifact.yml`,
`.github/workflows/zz_ci_conda_lock_files_update.yml`,
`.github/dependabot.yml`, `.pre-commit-config.yaml` (template excludes and the
commented uv lock check), `README.md`,
`docs/source/devel/guide_python_env_manager.rst`; owner
`maintenances/_repo` (repository-wide CI and release tooling).

## Constraints and non-goals

- Raw links to `main`'s `docker/env_uv/py311/` and `docker/env_pipenv/py311/`
  (and the root copies) must keep working.
- No change to `requires-python` here; that decision is
  `upcoming_changes/build/python-floor/runtime-code-needs-newer-python-than-declared.md`.
- The package's own CI matrix (3.8 to 3.15) is not driven by these files and
  does not change.
- Locks for end-of-life interpreters must not be presented as receiving
  security fixes: they are frozen, labeled as such.
- Creating the new repository is an organization action for a maintainer;
  this note does not assume it exists.

## Edge cases to cover

- 3.8 and 3.9 need a requirement set that still resolves for them: either
  `main` at the last commit that resolved, or the current set with
  `uv pip compile --python-version 3.8 --exclude-newer DATE` (the
  release-date approach of PR 1128's MLflow sweep). Record which.
- 3.15 is pre-release: its locks may need pre-release wheels; mark them.
- A version leaves `main` when it reaches end of life: its last locks move to
  the separate repository as `frozen`, and nothing else changes.
- Platform markers (Windows, macOS, emscripten, `sys_platform` lines in
  `requirements/`) must stay in the locks, not be resolved for Linux only.
- Pipenv has no 3.15 folder today and uv has no 3.8/3.9: the separate
  repository should have the full set for every tool, or state which
  combinations cannot resolve and why.
- Dependabot in `main` becomes simple once only current versions remain
  (list the parent folders again).

## Proposed direction

1. Name: **`scikit-plots/scikit-plots-envs`** (recommended: owned by the
   project, sorts next to it, and says what it holds; a generic name such as
   `python-environment` is ambiguous inside the organization).
2. Layout: `uv/py3XY/`, `pipenv/py3XY/`, `conda/py3XY/` for 3.8 to 3.15,
   plus `MANIFEST.json` (version, tool, source commit, generated date,
   resolver version, status) and a README with a table of what exists.
3. One generator, kept in `main` (the scripts above, extended for 3.8 and 3.9
   and for conda per version), run by a workflow in the separate repository
   that checks out `main` at a tag or commit and records it. A scheduled
   workflow refreshes the `maintained` versions; `frozen` ones are never
   regenerated.
4. Verify each lock before publishing: a fresh environment per version and
   tool, `uv sync --frozen` / `pipenv install --deploy` / conda, then
   `python -c "import scikitplot"` and a short smoke test.
5. Migrate without breaking links: publish the separate repository and
   verify it first; then point README and the environment guide to it; then
   remove `py310` and the `py38`/`py39` templates from `main`, set
   `SUPPORTED` to the non-end-of-life versions in both workflows, and
   simplify `.github/dependabot.yml` and `.pre-commit-config.yaml`.

Open decisions for the maintainer: whether `main` follows "non-end-of-life"
automatically or a fixed list; whether conda gets per-version files; refresh
schedule for the `maintained` versions.

## Progress

- Repository name: decided. The maintainer created
  `scikit-plots/scikit-plots-envs` (2026-12-06).
- PR 1133 (main side): `docker/environments.json` is the single list (`all`
  3.8-3.15, `main` 3.10-3.15, `default`, `runners`, `env_markers`,
  `pipenv_uv_floors`). Both lock workflows read it through
  `tools/maint_tools/env_policy.py` (same versions; `full` builds 3.8 and 3.9
  and uploads them as artifacts, never committed here), and `env_policy.py
  check` fails on drift.
- How 3.8 and 3.9 are resolved: decided, neither old commit nor date cap.
  uv needed one change: the MCP SDK (Python 3.10+) is left out of the
  environments by `env_markers` (the `[mcp]` extra itself is unchanged).
  Pipenv also needs lower bounds from uv's lock of the same requirements
  (`.github/scripts/floors_from_uv_lock.py`), because pip's resolver otherwise
  backtracks into 2019-2020 releases that no longer build. Verified: uv
  3.8-3.15 lock and `uv lock --check`; 3.8 and 3.9 install and import;
  Pipenv 3.8 and 3.9 lock, verify, install and import.
- `scikit-plots-envs` (PR 1 there): seed locks, per-cell `MANIFEST.json`, a
  monthly regeneration workflow that runs this repository's generator at a
  recorded commit; its first full run locked 15 of 16 cells. Pipenv 3.15
  failed on installing the development set; PR 1136 here and PR 3 there lock
  without installing it (a dry run locked every Pipenv cell, 3.8 to 3.15).
- Maintainer decision (2026-12-11): `main` keeps 3.11 to 3.15, both tools;
  `scikit-plots-envs` keeps 3.8 to 3.15, both tools. `py310` leaves `main`
  in the same change as the policy (3.10 reached end of life in October 2026).
- Remaining: conda per version; Docker images built from these locks; point
  the documentation to `scikit-plots-envs` for 3.8 to 3.10.

## Verification / acceptance criteria

- The separate repository has, for every listed version and tool, a lock that
  installs from scratch and imports scikit-plots (one CI job per cell; a
  cell that cannot resolve is listed with the reason).
- `MANIFEST.json` records the source commit of `main` for every lock, and a
  check fails when a lock's inputs differ from that commit's requirements.
- `main` contains environment files only for the chosen current versions; the
  raw `py311` links in `README.md` and the environment guide still return
  the files.
- `ci_uv_artifact.yml` and `ci_pipenv_artifact.yml` list the same versions;
  Dependabot scans every remaining environment folder without hand
  enumeration of excluded ones.

## Documentation impact

`README.md` (install section), `docs/source/devel/guide_python_env_manager.rst`,
`docker/env_uv/README.md`, `docker/env_pipenv/README.md`, `docker/README.md`.

## Release-note promotion

Required when implemented: a `documentation` or `other` fragment under the
build/packaging section saying where pinned environments for each Python
version now live.
