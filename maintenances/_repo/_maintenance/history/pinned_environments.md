# Task: Pinned environments for every Python from 3.8 to 3.15, kept here and in scikit-plots-envs

## Context

- Goal: every pinned environment (uv and Pipenv, Python 3.8 to 3.15) can be
  regenerated at any time, in this repository for the versions it keeps and
  in [scikit-plots/scikit-plots-envs](https://github.com/scikit-plots/scikit-plots-envs)
  for all of them (ledger note `upcoming_changes/build/environments/split-pinned-environments-repo.md`).
- Found: four version lists that had drifted (two bash `SUPPORTED` arrays,
  two dropdowns; the Pipenv dropdown offered 3.8 and 3.9 and its bash list
  refused them). The workflow comment "several requirements need Python
  3.10" was stale: with uv, 3.8 and 3.9 failed on one requirement only,
  `mcp>=2.0.0` (the MCP SDK needs 3.10).

## Changes

- `docker/environments.json`: the only list. `all` (3.8-3.15), `main`
  (3.10-3.15, committed here), `default` (3.11), `env_markers` (MCP SDK
  needs 3.10, for the environments only: the `[mcp]` extra keeps no marker,
  so `pip install scikit-plots[mcp]` on 3.9 still fails on purpose),
  `pipenv_uv_floors` (3.8, 3.9), `runners` (3.8 and 3.9 on `ubuntu-24.04`).
- `.github/scripts/flatten_reqs.py --env-markers`: a line whose
  environment marker is false is dropped; otherwise the line is written
  unchanged, so the 3.10-3.15 flat files are byte-identical with and
  without the policy.
- `.github/scripts/floors_from_uv_lock.py`: on 3.8 and 3.9 pip's resolver
  (Pipenv) walked back through `myst-nb`, `myst-parser` and
  `sphinx-gallery` to 2019-2020 sdists whose `setup.py` no longer builds
  ("metadata generation failed"); bounding two packages by hand only moved
  the failure. Each direct requirement now gets `>=` the version uv resolved
  for the same inputs (the lowest, where uv's lock forks by marker). Lower
  bounds, never `==` pins.
- Pipenv 2024.4.1, the newest that installs on 3.8, writes the lock before
  it imports `-r`, leaving `[dev-packages]` out. The workflow re-locks only
  when `pipenv verify` reports the lock stale (3.8 yes, 3.9 with Pipenv
  2025.0.4 no).
- Both lock workflows read the matrix from `tools/maint_tools/env_policy.py`
  (sparse checkout in `setup`). `all` = versions kept here (one PR each),
  `full` adds 3.8 and 3.9, which are uploaded as artifacts and never
  committed here (Dependabot cannot read a Pipfile for an end-of-life
  Python). `env_policy.py check` (and its test, in CI) fails when the
  policy, the dropdowns and the committed folders disagree.

## Results Review - 2026-12-06

- uv, through the scripts as the workflow runs them: 3.8 (264 packages),
  3.9 (262), 3.10 (272), 3.11 (268), 3.12 (266), 3.13 (266), 3.14 (266),
  3.15 (265); `uv lock --check` passes for each; 3.8 and 3.9 install with
  `uv sync --frozen --no-dev` and import numpy, scipy, pandas, matplotlib,
  scikit-learn (3.8: numpy 1.24.4, scikit-learn 1.3.2; 3.9: numpy 2.0.2,
  scikit-learn 1.6.1). The 3.10-3.15 `pyproject.toml` files are
  byte-identical to the committed ones.
- Pipenv with the floors: 3.8 (24 default, 251 develop, 184 s), 3.9 (24,
  252, 292 s); `pipenv verify` up to date; imports pass. Without floors 3.8
  fails to lock.
- Tests: `.github/scripts/tests/test_flatten_reqs.py`,
  `test_floors_from_uv_lock.py`, `tools/maint_tools/tests/test_env_policy.py`
  on Python 3.8 and 3.13.
- `actions/setup-python` has no 3.8 for Ubuntu 26.04 (`ubuntu-latest`;
  `pr_check_maint_tools.yml` already runs 3.8 on `ubuntu-24.04`). The policy's
  `runners` gives 3.8 and 3.9 `ubuntu-24.04`; both update jobs run on
  `matrix.runner`, and `check` fails if a workflow stops using it. The first
  `full` run of each workflow is the evidence that the runner image works.

## 2026-12-11 (PR 1136): Pipenv locks without installing the development set

The first full run of `scikit-plots-envs`' regeneration locked 15 of 16 cells;
Pipenv 3.15 failed because `pipenv install --dev -r` installs the development
set, and on the 3.15 beta `catboost` and `h5py` have no wheels and do not
build from source (`yarn`, HDF5). The lock is the deliverable, not the
installation (the uv store already locks and installs the runtime set only).
`.github/scripts/pipfile_from_reqs.py` writes the Pipfile as `pipenv install
-r` did, byte for byte for the committed py310-py314 (a test checks it); a
name required twice is merged by meaning (one marker: specifiers intersect,
`pydantic` and `pydantic>=2,<3`; one unmarked: unmarked, `tomli-w`), the
order Pipenv used, other combinations raise. Then `pipenv lock`, `pipenv
verify`, `pipenv sync` (runtime) and an import. Verified locally: 3.13
(Pipenv 2026.12.6) 18 + 253 packages in 82 s, the Pipfile hash equal to the
committed lock's; 3.8 (Pipenv 2024.4.1, uv floors) 24 + 251, no re-lock
workaround needed. 3.15 cannot run Pipenv here (it does not parse
`3.15.0b4`); its evidence is the CI run.

## 2026-12-11: `main` keeps Python 3.11 to 3.15

Maintainer decision: `main` keeps 3.11 to 3.15 for uv and Pipenv,
`scikit-plots-envs` all of 3.8 to 3.15. `docker/environments.json` `main` drops
3.10 and `docker/env_{uv,pipenv}/py310` are removed in the same change
(`env_policy.py check` requires both). 3.10 stays in `all`: `py_version=full`
or `3.10` still locks it, as an artifact, and the backup repository keeps it.
`docker/env_pipenv/py315` comes from the workflow (PR 1136 made it lockable).
Also removed, at the maintainer's request: `docker/env_pipenv/py38` and `py39`
(template-only folders kept for Dependabot reasons); `main` has no folder for
any version outside `main` now, and `env_policy.py check` fails on one,
templates included (it had rejected only lock files).
