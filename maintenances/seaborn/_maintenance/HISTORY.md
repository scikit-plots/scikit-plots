# History

2026-09-12: first dedicated maintenance/skill onboarding from the accumulated submodule archive. No prior seaborn maintenance scaffold existed.

## 2026-12-05 - review findings resolved

- SBN-COMPAT-001: `_utils._resolve_color` replaces seaborn's private `_default_color` at all five call sites; artist kind is explicit, no `__name__` check. Under a wrapped `Axes.plot` all plotters draw (on main all three failed).
- SBN-MODEL-001: `modelplot` plots `x_estimator.feature_importances_` (sorted bars, `feature_names_in_` labels, ensemble spread, `top_n`); data variables raise with a pointer to `evalplot`. Maintainer chose this design. Its tests were rewritten (confusion-matrix tests now test importance extraction, spread and drawing).
- SBN-DEC-001/002/003: weighted decile tables, forwarded hue options, exact decile assignment (`linspace` misplaced rows for 2% of sizes).
- SBN-HYG-001: narrow exception handling in `print_labels` and the report display.
- SBN-VENDOR-001 recorded, open, owned by the vendored seaborn copy.
- Maintenance: AST behaviour rules (a docstring mention no longer satisfies a rule), manifest-driven inventory, relative-import rule, contract tests on minimal copies; new `tools/probe_plots.py` (real data, `--compare`); mutation config `tools/maint_tools/mutations/seaborn.json` 13/13.
