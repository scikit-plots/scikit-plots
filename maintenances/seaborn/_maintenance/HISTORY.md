# History

2026-09-12: first dedicated maintenance/skill onboarding from the accumulated submodule archive. No prior seaborn maintenance scaffold existed.

## 2026-12-05 - review findings resolved

- SBN-COMPAT-001: `_utils._resolve_color` replaces seaborn's private `_default_color` at all five call sites; artist kind is explicit, no `__name__` check. Under a wrapped `Axes.plot` all plotters draw (on main all three failed).
- SBN-MODEL-001: `modelplot` plots `x_estimator.feature_importances_` (sorted bars, `feature_names_in_` labels, ensemble spread, `top_n`); data variables raise with a pointer to `evalplot`. Maintainer chose this design. Its tests were rewritten (confusion-matrix tests now test importance extraction, spread and drawing).
- SBN-DEC-001/002/003: weighted decile tables, forwarded hue options, exact decile assignment (`linspace` misplaced rows for 2% of sizes).
- SBN-HYG-001: narrow exception handling in `print_labels` and the report display.
- SBN-VENDOR-001 recorded, open, owned by the vendored seaborn copy.
- Maintenance: AST behaviour rules (a docstring mention no longer satisfies a rule), manifest-driven inventory, relative-import rule, contract tests on minimal copies; new `tools/probe_plots.py` (real data, `--compare`); mutation config `tools/maint_tools/mutations/seaborn.json` 13/13.

## 2026-12-06 - vendored fallback works (SBN-VENDOR-001)

- `tools/Makefile` target `seaborn` re-vendors upstream 03d80c1 and runs the AST import rewriter with `--keep-type-checking`: 92 absolute `seaborn` imports become package-relative, nothing else changes. The rewriter first had to stop rebuilding files with `ast.unparse` (it deleted every comment): `_build_utils` finding BLD-IMPORT-001.
- One patch, `tools/submodules/patches/seaborn/axisgrid.patch`: FacetGrid identified seaborn's own functions with `func.__module__.startswith("seaborn")`; vendored names start with `scikitplot.externals._seaborn`, so `ax=` was not passed and `lmplot` failed. A `_canonical_module` helper maps the vendored name back.
- `make seaborn` is reproducible (same tree hash on re-run). The patch is checked by `tools/maint_tools/tests/test_vendor_check.py` (reverses cleanly).
- New `tests/test__vendored_fallback.py` blocks `import seaborn` in a child process: plotters draw, FacetGrid/lmplot work, no absolute import remains.

2026-12-06: PR 1121 re-ran `make seaborn` with the fixed v2 rewriter: `external/appdirs.py` has its module docstring as `__doc__` again (the future import had been placed above it), and fourteen modules gained a blank line between docstring and future import. Tree hash changed; `make seaborn` reproduces it.

## 2026-12-26 - aucplot takes any finite score (SBN-AUC-001)

- `_prepare_subset` no longer asks for scores from 0 to 1, and the copy of `assert_binary_compat` in `_auc.py` is gone; `_validate_curve_inputs`, which was there unused, does the rest. `evalplot` keeps its check, because it needs a threshold.
- `_keep_scores_as_given` puts the scores of the user into `comp_data`. Without it, text, dates and a log y axis would have given a wrong curve where there was none before.
- Two classes are counted before the labels are cut to integers, so swapped `x` and `y` are noticed also when the highest probability is 1.
- Unchanged: rows with a missing or infinite score are left out without a word. Mutations 22/22.

## 2026-12-27 - the random column of `decileplot` follows the size of each group

- `cnt_resp_rndm_true` was the (weighted) number of positives divided by `n_deciles`. It is now `cnt_resp_total` times the overall share of positives, so `decile_wise_lift` equals `rate_resp / overall_rate`, also with weights. Groups of one size keep their exact values (PR 1534, same cause as in `scikitplot.decile`).
- With weights, the perfect model (`cnt_resp_wiz_true` and what is built on it) had groups of its own, matched with the model's by position and divided by the model's weights: a rate above 100 %, and in some tables fewer positives than there are. It now fills the model's groups from the top: `min(cum_resp_total, all positives)`. Found by the review of PR 1534. Without weights the values are the same.
- A group whose rows all have weight 0 has no `decile_wise_lift` any more (NaN, was 0), like its `rate_resp`.

## 2026-12-27 - the module can be imported with Matplotlib before 3.8

- `_decile.py` imported `matplotlib.typing`, which is new in Matplotlib 3.8, and never used it. The line is gone (PR 1541). On Python 3.8, where Matplotlib 3.7.5 is the last version, no test of the module could run before.
- New `tests/test___init__.py` imports the module in a child process where `matplotlib.typing` is blocked, so the fault is seen with every Matplotlib. A type from there that is wanted later goes under `if TYPE_CHECKING:`.
- `scikitplot/_typing/_typing.py` had the same unused line, so `import scikitplot._typing` stopped too. It is repaired in the same pull request, with a test of its own.
- 211 tests pass with Matplotlib 3.5.3, 3.6.3, 3.7.5 and 3.8.4 (Python 3.8 and 3.9) and 3.11.2 (Python 3.13). With 3.4.3 `decileplot` draws only with pandas before 2, because that Matplotlib indexes a Series in a way pandas 2 removed. Mutations 3/3 (`seaborn_import_needs_no_matplotlib_typing.json`).

## 2026-12-27 - the legend names every group (SBN-LEGEND-001)

- `aucplot` and `decileplot` keep the entries of all `hue` groups and draw each legend once, after the last group; a legend for each group left only the last one. In `decileplot` the score stands beside the name of its group, and each line of comparison has one entry, or one for each group where it reads differently (`decile_wise_gain`).
- A report draws its legends before `tight_layout`, which makes room for them. Its panels still hold only the last group: each group clears the figure (open note `reports-erase-the-other-plots.md`).
- Unchanged: every plot without `hue`, and everything but the legend with it. Mutations 32/32.
