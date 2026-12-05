# Verification policy

## Lane A — static contract

Run the contract and its mutation suite. It checks the surface listed in `MAINTENANCE.json` (`required_files`, `test_files`), public exports, runtime/maintenance plane separation, the per-feature layout owner (`_build_cache` loops per feature and reads the grouping and drop metadata; `_transform` uses it and routes unknowns to the infrequent column; `transform()` does not re-apply drop; inverse decodes via `_compute_transformed_categories`), GetDummies validation wired through `_parameter_constraints` and `_fit_context`, evidence integrity, and the fresh-chat skill.

## Lane B — isolated runtime

Use a stand-in (`python tools/maint_tools/submodule_check.py standin preprocessing DEST --with-auto`). On 2026-12-05: 210 focused tests and 280 seeded randomized subtests pass on Python 3.10-3.15 stand-ins (scikit-learn 1.6.1-1.9.1, pandas 2.0.3-3.1.2, NumPy 1.21-2.5). Each module also runs as `python -m scikitplot.preprocessing.tests.<module>`.

## Lane C — negative semantic probes

Always include cases absent from the current suite:

1. two input features sharing the same label (for example both contain `"x"`);
2. `min_frequency`/`max_categories` where multiple raw categories should collapse to one output dimension;
3. invalid `GetDummies.handle_unknown` values;
4. transform width == `len(get_feature_names_out())` == `sum(_n_features_outs)` where applicable;
5. inverse-transform compatibility with the actual transformed matrix.

Use `tools/encoder_snapshot.py` (cases `layout_*` cover these) and compare `main` with the branch under several hash seeds. On 2026-12-05 all five are green; the comparison is `evidence/encoder-snapshot-layout.log`.

## Lane D — complete package

Run from an installed/full checkout with the real root package, vendored packaging module, supported pandas/sklearn/scipy versions, and normal package imports. Test `set_output` containers, pipelines/cloning, sparse outputs, feature-name metadata, dependency minimum/maximum policy, and docs examples.

## Release

All review findings are resolved. Release stays blocked only while complete-package/dependency/platform evidence is unavailable. Real data: the gallery example on the public autoscout24 dataset (`evidence/gallery-real-data.log`).
