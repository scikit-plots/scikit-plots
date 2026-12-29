# Maintaining `scikitplot.feature_selection`

`scikitplot.feature_selection` profiles wide pandas tables into a fitted
`FeatureSchema`, traces fitted scikit-learn pipelines into a `FeatureLineage`,
freezes drift references, and measures each column against a yes/no target. Runtime: `scikitplot/feature_selection/`
(pure Python on pandas, NumPy, SciPy and scikit-learn; PyYAML, `tomli-w` and
Matplotlib optional). Skill: [`plugins/scikitplot-dev/skills/scikitplot-feature-selection-dev/SKILL.md`](../../plugins/scikitplot-dev/skills/scikitplot-feature-selection-dev/SKILL.md).

Start a session with [`maintenances/README.md`](../README.md), then the active
[`todo/todo.md`](todo/todo.md) and this area's [`todo/lessons.md`](todo/lessons.md).

## Module map

| Module | Owns |
|---|---|
| `_types.py` | the closed vocabularies (state, family, kind, role, relation, quality) |
| `_errors.py` | error types; every one also derives from the built-in a caller expects |
| `_serialize.py` | json / jsonl / yaml / toml, each write verified by reading it back |
| `_policy.py` | `FeaturePolicy` and its sections; strict `from_dict` |
| `_stats.py` | `FeatureStats`, dtype family, one pass per column |
| `_assessments.py` | providers, the shared registry, built-in questions |
| `_binning.py` | bin recommendations (Knuth exhaustive search, NumPy rules) |
| `_schema.py` | `FeatureSpec`, `FeatureSchema`, `profile_features` |
| `_rename.py` | `RenamePlan` |
| `_estimators.py` | `FeatureProfiler`, `FeatureFilter`, `FeatureColumnSelector`, `FeatureRenamer` |
| `_lineage.py` | `trace_pipeline`, `FeatureLineage`, `FeatureMapping`, `Attribution` |
| `_drift.py` | `ReferenceProfile`: the drift of all rows, and per time window |
| `_drift_plots.py` | `plot_drift`, `plot_drift_over_time`, `plot_feature_drift`: draw a report, judge nothing |
| `_univariate_auc.py` | `univariate_auc`: what each column alone tells about a yes/no target |
| `_univariate_auc_plots.py` | `plot_univariate_auc`: draws that result, judges nothing |
| `_analysis.py` | `analysis_plan`, `recommend_treatments` (advisory tables) |

## Invariants (each has tests in `scikitplot/feature_selection/tests/`)

1. Data-derived state is learned in `fit` / `profile_features` only; `transform`,
   `audit` and `drift` never refit.
2. `unknown` and `not_applicable` are never `false`; selections count only `true`.
3. Default provider parameters are defined once, on the providers; the policy's
   built-in specs carry none. Kind inference reads the `binary` and `discrete`
   assessments (after overrides).
4. A manual override keeps `inferred_state`.
5. Lineage edges come from an estimator's `get_feature_lineage`, public fitted
   attributes or column-wise class contracts; names are never parsed. A step
   whose values combine columns (row-wise `OneToOneFeatureMixin` classes,
   KNN/iterative imputers, PCA-like) is `mixed`; a step without a contract is
   `unknown`. Neither is attributed. Ground truth for an adapter: perturb one
   raw column and see which outputs change (`_changed_outputs` in
   `test_fs_review_findings.py`).
6. Every traced stage's count equals `len(get_feature_names_out())`, and the
   observed width when a sample is given; otherwise `LineageError`.
7. Every persisted artefact has `schema_version` and `artifact`; another
   generation raises `IncompatibleSchemaError`; every field is type-checked.
8. Values that a format cannot hold are refused at write time (Rule 107).
9. A chart shows what the report says: statuses come from the report, thresholds
   from the policy of its reference, and a report that does not fit is refused.
   Only the reason of `drift` is worked out from the report (`_lost_values`): with
   fewer than `min_count` values left, the values are missing.
   Matplotlib is imported inside the functions only.
10. Few values have two reasons, and `drift` tells them apart by the training: the
    rows would hold at least `min_count` values with its missing share, and the PSI
    of missing against not missing reaches the alert (lost, `drift`), or not
    (`insufficient`). The number of rows alone is no rule: a column that is 95%
    empty is empty in 21% of the tables with 30 rows.
11. A value with more rows than an even bucket of a number lies between two borders,
    itself and `_next_number` of it; a number without such a value has plain quantiles
    of all values, to the last digit. The others get as many buckets as their share
    fills, but at least three: with more, small later tables of unchanged data are
    called `drift` (`_numeric_cuts`). The charts name such a bucket by its value, and
    find it by the same `_next_number`. The form of a stored reference is as before.
12. The target is only read. `univariate_auc` works from the distinct values of a
    column and their counts, in sorted order, so the order of the rows changes no digit.
    A word needs a p-value (Holm, over all questions of all columns) and a size.
    `not_shown` and `too_few` are never drawn or named as "no effect".
13. Each bucket of values is judged with the variance of its own rate, and with
    `groups` that between the groups. Groups never make a column look surer. A bucket
    also has to expect `min_events` groups of each class (`_fewest_for_events`): few
    large groups can hold nearly all yes rows, and their variance is then unknown. What
    these rules promise is repeated by
    `_maintenance/tools/univariate_auc_trial.py`: at most 5% of the tables have a word
    on a column that says nothing.

## Verification

```sh
python -B -m pytest scikitplot/feature_selection -q --doctest-modules -p no:cacheprovider
python -I scikitplot/_build_utils/generate_apis_reference/__init__.py --module scikitplot.feature_selection check --strict-coverage
```

After a change to a test, a bucket or a word of `univariate_auc`, repeat the trial
(about two minutes; exit status 1 when there are too many false words):

```sh
python -B maintenances/feature_selection/_maintenance/tools/univariate_auc_trial.py --tables 400
python -B maintenances/feature_selection/_maintenance/tools/univariate_auc_trial.py --tables 400 --rows 2000 --base 0.2 --copies 5
```

Run once with the optional libraries present (`pyyaml`, `tomli-w`, `pyarrow`,
`pydantic`) and once at the dependency floor (see the results in `todo/todo.md`).
