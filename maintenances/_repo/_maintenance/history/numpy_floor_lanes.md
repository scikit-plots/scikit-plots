## Task: NumPy-floor lanes in CI (2026-12-05, PR 1100)

### Context
- Rule 174: code runs on the oldest NumPy each supported Python can install
  and on the newest. The static half is `sweep_static.py`
  (`numpy-floor-name`, `numpy-removed-name`, PR 1095); the behaviour half
  was run by hand on stand-ins, so nothing held it.
- Running the lanes by hand across 3.8 to 3.14 found five bugs, each fixed
  in its own PR first: `get_entry_points` shape on 3.8/3.9/3.12+ (PR 1096),
  a bare `%` in argparse help failing on 3.14 (PR 1097), and
  `numpy.typing.NDArray` built at import in `corpus` on NumPy 1.20 (PR 1098);
  plus Pillow 10.4.0 on 3.8 with NumPy 1.20 (ledger note) and scikit-learn
  version-dependent tests (scikit-learn floor note).

### Done
- `tools/maint_tools/numpy_floor_lanes.json`: lanes 3.8 (NumPy 1.20.0) to
  3.14 (2.3.2), shared requirements, 20 submodules run (with `python`,
  `with` and per-lane `deselect` exceptions, each with its reason) and 18
  left out with their reasons.
- `submodule_check.py lanes`: `--matrix`, `--plan` (fails when a submodule
  with tests is neither run nor left out, or a named one is gone),
  `--requirements`, `--run` (refuses an interpreter or NumPy other than the
  lane's, and a deselected test that no longer exists).
- `.github/workflows/pr_check_numpy_floor.yml`: a plan job builds the matrix
  from the file; one job per lane installs `--requirements` with
  `--only-binary :all:` and runs `--run python`.
- Ledger: `build/dependencies/pillow-10-4-needs-numpy-1-21.md` (new);
  lane evidence added to the Python-floor and scikit-learn-floor notes.
  Rule 174 names the job.

### Results Review
- Each lane installed from `--requirements` and run with `--run`: see the
  pull request for per-lane counts; 0 failures on all seven lanes.
- `LaneFileTests`, `LanePlanTests`, `LaneRunTests`, `LaneCommandLineTests`
  on 3.8, 3.13 and 3.14 (no build); 19/19 mutations of the new code killed
  (two survived at first: `with` not passed, `--plan` ignoring gaps; tests
  added).

## Task: lane runners, and a 3.15 lane (2026-12-05, PR 1102)

### Context
- After PR 1100 merged, the 3.8 and 3.9 lanes failed in CI before any test:
  "The version '3.8' with architecture 'x64' was not found for Ubuntu
  26.04" (`ubuntu-latest` moved to 26.04; the package's other "Verify" jobs
  already run 3.8/3.9 on `ubuntu-24.04`).
- Maintainer: add a 3.15 lane.

### Done
- Lane file: optional per-lane `runner` (default `ubuntu-latest`, needs a
  `why`); 3.8 and 3.9 run on `ubuntu-24.04`; `--matrix` emits `runner`; the
  workflow uses `runs-on: ${{ matrix.runner }}` and `allow-prereleases: true`.
- Lane 3.15: NumPy 2.5.2, the oldest release with a cp315 wheel (PyPI; scipy
  1.18.1, scikit-learn 1.9.1, pandas 3.0.6+, matplotlib 3.11.2 have cp315
  wheels). `hypothesis<6.170.14`: from 6.170.14 hypothesis names its native
  module `_native.abi3t-x86_64-linux-gnu.so`, which CPython 3.15.0b4 does not
  load (6.170.13 ships `_native.abi3t.so`, which it does); the bound goes
  when the lane's CPython loads the newer name.
- Rule 174 lists 3.15: 2.5.2.

### Results Review
- Lane 3.15 (CPython 3.15.0b4, NumPy 2.5.2, hypothesis 6.170.13): 20 suites,
  0 failed. Before the hypothesis bound, every suite's tests passed and
  pytest then failed loading the hypothesis plugin; the lane reported 20
  failures rather than passing.
- Lane tests on 3.8 and 3.13 (40 passed), with the runner cases added.
