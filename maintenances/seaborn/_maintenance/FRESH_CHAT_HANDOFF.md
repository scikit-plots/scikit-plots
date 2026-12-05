# Fresh-chat handoff

State after 2026-12-06: maintenance PASS, runtime PASS, release BLOCKED (complete-package evidence only); no open findings.

1. Read `MAINTENANCE.json`, `REVIEW.json`, `STATE.json`, and `VERIFICATION.md`.
2. Run `python -B maintenances/seaborn/_maintenance/check_trackers.py --json`.
3. Run `python -B maintenances/seaborn/_maintenance/review_subsystem.py --json`.
4. Run the maintenance regression tests.
5. Test on a stand-in in both lanes, with and without seaborn installed (`VERIFICATION.md`). Re-vendor only with `make seaborn` in `tools/`; keep scikit-plots changes as patches in `tools/submodules/patches/seaborn/`.
6. Design rules now in force: default colors only through `_utils._resolve_color`; `modelplot` plots `x_estimator` attributes and rejects data variables; decile assignment only through `_assign_deciles`; every hue option is forwarded to `map_hue`.
7. Before changing a plotter, run `tools/probe_plots.py` on `main` and on the branch and explain every difference.
