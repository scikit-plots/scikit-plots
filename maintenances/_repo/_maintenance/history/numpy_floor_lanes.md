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
