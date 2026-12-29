# `scikitplot.feature_selection` maintenance: active tasks

Rules that apply to every increment: [`plugins/_shared/skills/scikitplot-engineering-rules/`](../../../plugins/_shared/skills/scikitplot-engineering-rules/SKILL.md).
Release-note PR for this round: **866** (given by the maintainer, Rule 100).

## Task: FS-1, the first `scikitplot.feature_selection` (2026-10-19)

### Context

- **Goal.** A pandas-native subsystem that answers, for a wide table (100+
  columns), three questions people currently answer by hand:
  1. *What is each feature?* Role, physical family, semantic kind, and
     policy-backed traits ("am I skewed / discrete / constant / binary /
     identifier-like / high-cardinality ...?"), each with evidence and an
     explicit UNKNOWN / NOT_APPLICABLE state, fitted on training data only.
  2. *What happened to each feature in a fitted pipeline?* Which steps
     touched it, which outputs it became (one-hot children, polynomial
     terms, PCA components), where it was dropped, and how a transformed
     feature importance maps back to the raw feature.
  3. *Has it drifted?* A frozen training reference compared with later data,
     kind-aware (numeric bins, category frequencies, missingness).
- **Rationale.** The prototype `classify_variable_type` (supplied
  `simple_pure_pandas_based.txt`) answers question 1 with one mutable dict.
  Its defects, verified by reading it: ID-like columns are labelled
  constant (`unique_ratio >= uniq_thr` in the constant branch); `bin_enc_thr`
  compares a ratio with a count (25); docstring and signature defaults
  differ; `target_enc_cols` is unused; the column name `tenure` is hard
  coded; `feature` is reset to every column at the end; the categories are
  mutually exclusive although "skewed" and "continuous" are independent; a
  wall-clock timestamp sits inside the result; and nothing is fitted, so
  val/test re-profiling recategorises and leaks.
- **Reference, not ground.** `scikitplot_feature_selection_architecture_review_v3`
  (supplied) is read as a design checklist only. Its 15-subpackage layout
  is not adopted: Simplicity First keeps one flat package of small modules.

### Big picture

```text
FeaturePolicy (TOML/YAML/JSON, frozen dataclass, digest)
   │
   ▼
profile_features(X_train) / FeatureProfiler.fit(X_train)
   │   FeatureStats per column  ──►  assessment providers (registry)
   │                                 binning recommendation
   ▼
FeatureSchema (fitted, immutable, serialisable)
   ├── schema["age"].assess("skewed")  -> Assessment(state, evidence, reasons)
   ├── schema.select(kind=..., is_=..., tag=...) / groups() / summary()
   ├── schema.audit(X_val)             -> structural mismatches (no refit)
   ├── analysis_plan / recommend_treatments (advisory rule tables)
   └── ReferenceProfile.fit(X_train) -> drift(X_new)
            │
sklearn Pipeline / ColumnTransformer (FeatureColumnSelector, FeatureFilter,
FeatureRenamer, FeatureProfiler as steps; any sklearn transformer)
            │
trace_pipeline(fitted) -> FeatureLineage (stage DAG)
   ├── origins / descendants / history / dropped / stage_summary
   └── attribute(importances) -> raw-feature importances (exact only)
```

### Invariants

1. **Fit on train, observe later.** Every data-derived decision (kind,
   assessment, bin edges, selection mask, rename map, drift reference) is
   learned in `fit`; `transform` and `audit` never refit.
2. **UNKNOWN is not FALSE.** Too little evidence is `unknown`; a question
   that does not apply is `not_applicable`. Selections treat only `true` as
   true.
3. **Multi-axis.** Role, family, kind, assessments and user tags are
   independent fields of one `FeatureSpec`.
4. **One threshold, one place.** Kind inference reads the `binary` and
   `discrete` assessments; there is no second threshold table.
5. **Manual overrides keep the evidence.** An override records
   `origin="manual"` and the inferred state it replaced.
6. **Lineage is never fabricated.** Exact edges come from fitted
   attributes or class contracts; PCA-like steps are `mixed`; anything else
   is `unknown`. Attribution sums only single-origin, non-unknown paths and
   returns the rest as unattributed.
7. **Width reconciliation.** A traced stage's output count equals
   `len(get_feature_names_out())` and, when a sample is given, the actual
   transformed width; a disagreement raises `LineageError`.
8. **Config is policy; fitted state is separate.** Callables are never
   serialised; every write is verified by reading it back (Rule 107).

### Failure modes handled explicitly

Empty frame; all-null column; non-string or duplicate column labels;
unhashable cells (lists/dicts); infinities; nullable and pyarrow-backed
dtypes; ordered categoricals; booleans; tiny `n` (skewness needs a floor);
missing / extra / reordered / retyped columns at transform; unknown
transformers in a pipeline; `remainder` as a string (sklearn < 1.7) or a
`FunctionTransformer` (newer); duplicate output names; YAML aliases and
dates; TOML's lack of null.

### Module map (`scikitplot/feature_selection/`)

| Module | Responsibility |
|---|---|
| `_types.py` | enums: state, family, kind, role, relation, lineage quality |
| `_errors.py` | error types (policy, schema mismatch, incompatible schema, lineage) |
| `_serialize.py` | json / jsonl / yaml / toml text I/O, strict and verified |
| `_policy.py` | `ColumnRule`, `AssessmentSpec`, `BinningPolicy`, `DriftPolicy`, `FeaturePolicy` |
| `_stats.py` | `FeatureStats`, dtype family, one pass per column |
| `_assessments.py` | `Assessment`, `AssessmentContext`, provider registry, built-ins |
| `_binning.py` | `BinningRecommendation`, Knuth and NumPy bin rules |
| `_schema.py` | `FeatureSpec`, `FeatureSchema`, `profile_features` |
| `_rename.py` | `RenamePlan` (dict / list / callable / template) |
| `_estimators.py` | `FeatureProfiler`, `FeatureFilter`, `FeatureColumnSelector`, `FeatureRenamer` |
| `_lineage.py` | `trace_pipeline`, `FeatureLineage`, `Attribution` |
| `_drift.py` | `ReferenceProfile`, `drift` report |
| `_analysis.py` | `analysis_plan`, `recommend_treatments` |

### Implementation steps

- [x] 1. Plan (this section).
- [x] 2. Core contracts: types, errors, serialisation, policy.
- [x] 3. Profiling: stats, assessments, binning, schema.
- [x] 4. Estimators and rename plan.
- [x] 5. Lineage tracer and attribution.
- [x] 6. Drift and analysis routing.
- [x] 7. Tests.
- [x] 8. Repository integration: root `_submodules`, stub, Towncrier
      section and fragment 866, labeler, maintenance plane, skill.
- [x] 9. Verification: newest and floor dependency sets, doctests,
      formatter, repository checkers, independent review (Rule 92).

### Acceptance criteria

- [x] Every prototype defect above has a regression test that the new API passes.
- [x] A fitted `FeatureProfiler` in a `Pipeline` survives `clone`, `pickle`,
      `GridSearchCV` and `set_output(transform="pandas")`; validation data
      never changes the schema.
- [x] `trace_pipeline` reconciles widths on a pipeline with
      `ColumnTransformer` (imputer with indicator, scaler, one-hot with drop
      and infrequent), `PolynomialFeatures`, `SelectKBest`, `PCA` in a
      `FeatureUnion`, and remainder passthrough; attribution of a one-hot
      importance sums to the raw column exactly.
- [x] A policy round-trips through JSON, YAML and TOML equal to itself;
      off-contract records (unknown key, bool for int, YAML date, alias) are
      refused.
- [x] Suite passes on the newest dependencies and on Python 3.11 with
      NumPy 2.0 / pandas 2.2.2 / scikit-learn 1.4.2.

### Risks and mitigation

- sklearn private attributes move between releases → use public fitted
  attributes only (`categories_`, `drop_idx_`, `infrequent_categories_`,
  `n_bins_`, `powers_`, `statistics_`, `indicator_.features_`,
  `output_indices_`, `get_support`), and check every adapter's count
  against `get_feature_names_out`.
- Profiling cost on wide tables → one pass per column, no pairwise work by
  default.
- Scope creep → plotting and statistical tests are *routed* (named), not
  executed; execution stays with `scikitplot.stats`, plotting modules and
  sklearn.

## Results review - FS-1 (2026-10-19)

### Implementation summary

- New package `scikitplot/feature_selection/` (13 modules, pure Python) and
  its suite `tests/` (11 files).
- Repository planes: root `_submodules` entry; Towncrier section
  (`generate_towncrier_sections.py sync --apply`) and fragment
  `scikitplot.feature_selection/866.feature.rst` (one bullet); labeler
  (`generate_pr_labeler.py sync --apply`); API reference blueprint entry and
  regenerated `docs/source/apis_reference.py` (`rebuild --apply`); user guide
  `docs/source/user_guide/feature_selection/` (5 pages and an executing sync
  test) linked from the user-guide index; gallery
  `galleries/examples/feature_selection/`; this maintenance plane and
  `plugins/scikitplot-dev/skills/scikitplot-feature-selection-dev/SKILL.md`. The root `__init__.pyi` lists no
  subpackages, so it needed no change (plan step 8 named it; no deviation in
  behaviour).

### Verification evidence

| Lane | Environment | Result |
|---|---|---|
| Source tree, newest | Python 3.13, NumPy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, SciPy 1.18.1, pyarrow, pydantic, PyYAML, tomli-w | 408 passed (suite, doctests, guide), 0 skipped |
| Floor | Python 3.11, NumPy 2.0.0, pandas 2.2.2, scikit-learn 1.4.2, SciPy 1.13.1 (Rule 11 pair) | 406 passed, 2 skipped (pydantic, pyarrow not installed there) |
| Oldest Python | Python 3.9.25, same floor pins, tomli, pydantic | 407 passed, 1 skipped (pyarrow) — needed `Optional[int]` for pydantic on 3.9 and a FeatureUnion test guarded for scikit-learn < 1.5 |
| Installed full build | meson build of a copy (placeholder `CITATION.bib`/`README.md`, absent from the upload), final pure-Python package copied over the installed one, repo `pytest.ini` + `conftest.py`, warnings as errors | 405 passed + guide 3 passed; earlier `-n 4` ×3 green |
| User guide | every `python` block executed in order; TOML example loaded | 3 passed |
| API reference | `rebuild` reproducible; runtime `check --strict-coverage --module scikitplot.feature_selection` | stale=0 missing=0 |
| Repository checks | `generate_towncrier_sections.py check`, `generate_pr_labeler.py check`, `check_path_lengths.py check` | pass; `check_records.py` output identical before and after (its router/rules/archives failures exist on the uploaded tree) |
| Formatting | black 26.5.1 (repo config), codespell (repo ignore file absent from upload, default dictionary) | clean |
| Performance | 500 columns x 10,000 rows | 1.2 s default, 0.9 s without binning, 6.2 s with `rule="knuth"` |

Pre-existing, not touched: `test_api_reference_sync.py[scikitplot.cexternals]`
fails on the uploaded tree too (stale `_f2py`, `_numcpp`).

### Independent review (Rule 92)

A reviewer who had not seen the work probed a snapshot read-only, with
ground truth from perturbing one raw column and watching which outputs move.
Confirmed correct: SplineTransformer order, PolynomialFeatures, KBins one-hot,
OneHotEncoder with every `drop` / infrequent / `max_categories` combination,
TargetEncoder, selectors, imputer indicators on all-NaN columns, every
ColumnTransformer column-spec and remainder form, sparse output, `set_output`,
fold-local selection under `GridSearchCV`, PSI and JS against SciPy.
Ten findings, each fixed with a regression in `tests/test_fs_review_findings.py`
(31 of its 32 tests fail on the reviewed snapshot):

| # | Severity | Finding | Fix |
|---|---|---|---|
| 1 | high | categorical `value_counts()` counted unused categories (constant/binary wrong) | count positive entries only |
| 2 | high | container without names invented duplicate names; attribution by name merged them | refuse duplicate fallback names (`LineageError`); refuse name-aligned values when names repeat |
| 3 | high | `Normalizer`, `TfidfTransformer`, KNN/iterative imputers marked exact one-to-one | `_COLUMNWISE` allowlist; other one-to-one classes and model-based imputers are `mixed`; per-output qualities keep indicators exact |
| 4 | medium | `FeatureLineage.dumps("toml")` wrote what the loader refused | omitted `None` keys accepted; every dump verified by reading back |
| 5 | medium | lineage loader accepted bad ids and types | per-field record contract (`_record`, `_ids`), order and stage checks |
| 6 | medium | other loaders: wrong-length proportions, reversed cuts, nested params, string reasons, inconsistent names/positions | explicit checks in each `from_dict` |
| 7 | medium | drift parsed numeric strings as numbers | reference records the training dtype family; another family is `type_changed` |
| 8 | medium | a final model with `transform` (LDA, KMeans) was traced as a transformer | last top-level step with `predict` is the model; `trace_final=True` opts in |
| 9 | low | a manual `binary=false` did not change a boolean's kind | respected (`categorical_nominal`) |
| 10 | low | NumPy integers in a policy broke `digest` | sections and params store built-in `int`/`float` |

Re-review of the fixes: all ten reproductions now give the expected result;
the `_COLUMNWISE` allowlist matches every `OneToOneFeatureMixin` class of
scikit-learn 1.9 (nine column-wise, `Normalizer` and `TfidfTransformer`
mixed). Three new findings, fixed with regressions that fail on the
re-reviewed snapshot (4 of 4):

| # | Severity | Finding | Fix |
|---|---|---|---|
| R1 | medium | a final step that is itself a `Pipeline` was taken as the model | recurse; its own last `predict` step is the model |
| R2 | low | equal-width edges narrower than float spacing repeated, so `dumps` refused a fitted schema | unique edges, reason `tied_edges_merged` |
| R3 | medium | references without `family` refused; all-missing or object-dtype numbers reported `type_changed` | missing `family` loads as unknown; no family check without values; object columns of numbers are `integer`/`float` |

Not changed: `check_estimator(FeatureRenamer())` disagrees with scikit-learn's
generic `n_features_in_` message (it raises `SchemaMismatchError`, a
`ValueError`); a convention, recorded here for a later round.

### Deviations from plan

- No `__init__.pyi` change (the root stub lists no subpackages).
- Added during the round: `AssessmentRegistry.copy()`, `trace_final=`,
  `FeatureMapping.output_qualities`, identifier-like features skipped by
  drift, integer identifiers opt-in (`include_integers`).

### Technical debt

- Profiling is single-threaded; 500 x 10,000 takes about 1 s (6 s with Knuth).
- Datetime and text features are not compared by `ReferenceProfile`.
- Lineage of third-party transformers without `get_feature_lineage` is
  `unknown` by design; adapters for category_encoders / feature-engine are
  future work.

## Task: drift charts (2026-12-27, pull request 1525)

- **Added.** `ReferenceProfile.drift_over_time` in `_drift.py` and the charts of
  `_drift_plots.py`. `drift` gives the same results as before.
- **Decided.** The charts take the reference and a report, not the data, so a
  stored report can be drawn and nothing is calculated twice. Only
  `plot_feature_drift` needs data: a report has no buckets. The PSI axis is even
  up to the alert threshold and in powers of ten above it; one PSI of 9 would hide
  the thresholds on an even axis. Windows are periods of one calendar unit:
  pandas starts a period such as `2D` at every single date, so they overlap.
- **Learned from the check by another chat.** `insufficient` has two reasons: few
  rows, or a column that has lost its values. The charts tell them apart by the
  missing shares in the report. "No value at all" is not enough as a rule: it
  misses 29 of 4,000 values, and it is true for 67% of the tables with 40 rows
  when the column was 99% empty in the training.
- **Found, not repaired here.** `few-rows-are-called-drift.md`,
  `mostly-zero-numbers-hide-drift.md` and `lost-values-are-not-called-drift.md`
  under `upcoming_changes/scikitplot/feature_selection/`.
- **Checked.** `tools/maint_tools/mutations/feature_selection_drift_plots.json`.

## Task: a column that has lost its values (2026-12-27, pull request 1563)

- **Repaired.** `drift` stopped below `min_count` values before it looked at the
  missing share. Now this share alone is judged there, by the PSI of two buckets.
- **Decided by the maintainer.** (1) The rule counts the values that were to be
  expected, not the rows. With the rows, a column that was 95% empty in the training
  is a false alarm in 21% of the tables with 30 rows; with the expected values the
  largest chance is 0.18% (5.65% empty, 32 rows; binomial, default policy, shares
  in steps of 0.05%). The price: a column that was 60% empty is judged from 75 rows
  on, and in smaller tables the charts say "too few values" where they said "values
  are missing". (2) A column that was empty in the training stays `not_applicable`
  when it is full later: its reference is `skipped` and holds no share.
- **Different from the note.** `_lost_values` stays in the charts, only shorter: a
  report says `drift`, and the reader needs the reason. It judges nothing any more.
- **Found by the lanes with NumPy 1.20.** Before pandas 2.0, `numeric_values` refused
  an object column with `pandas.NA`, so `drift` said `type_changed`. It drops the
  missing values first now; the numbers are the same.
- **Checked.** 3,063 features with 30 values or more, in 1,296 tables: identical to
  the last digit before and after.
  `tools/maint_tools/mutations/feature_selection_lost_values_are_not_called_drift.json`.

## Task: a number that is mostly zero (2026-12-28, pull request 1568)

- **Repaired.** Quantiles alone put a frequent value and all larger ones into one
  bucket. With more than nine tenths of 0, the PSI was 0 whatever came later.
- **Decided by the maintainer.** (1) With 95% zeros, amounts times 20 are `warn`, not
  `drift`: only 5% of the rows have changed. (2) The names in the chart are part of the
  change; without it a bucket was called `0 to 2.225e-308`.
- **Different from the note.** (1) After 0 the border is the smallest normal number, not
  `nextafter(0)`: in the mode that `-ffast-math` switches on, the processor reads
  `5e-324` as 0, and every 0 fell among the amounts. (2) A value counts as frequent by
  its rows, not by two equal quantiles, so its place among the others does not matter.
  (3) The others do not get as many buckets as `min_count` allows. With nine of them, 80%
  zeros and 100 later rows, 26% of the unchanged tables were `drift`; with three, none.
- **Known limits.** 500 training rows with 95% zeros have one bucket for all amounts. A
  frequent fraction in `float64` leaves its bucket when the later data is `float32`.
- **Found, not repaired here.** Before NumPy 2, `profile_features` stops with an
  `OverflowError` when a column holds the largest float (`_binning._rule_count`).
- **Checked.** 1,500 numbers without a frequent value: the same borders and PSI to the
  last digit. 100 references stored before the change: 400 identical reports.
  `tools/maint_tools/mutations/feature_selection_mostly_zero_numbers_hide_drift.json`.

## Task: columns against a yes/no target (2026-12-29, pull request 1583)

- **Added.** `univariate_auc`, its result, and `plot_univariate_auc`. `analysis_plan`
  names the chart for a binary target, in place of `target_rate_bar`, which nothing drew.
  `_drift.py` is unchanged.
- **Decided.** (1) The AUC of the buckets ranks the columns: it sees both ends, words and
  empty cells. (2) A line that turns is called `turns`, also when it rises on the whole.
  (3) Empty cells have a word and a p-value of their own. (4) `min_events` counts the
  rarer class, so yes and no can be swapped. (5) `n_bins` and `min_count` come from the
  `drift` section of the policy; a section of its own would break stored schemas. (6) Every
  bucket has `min_count` rows, also of a number with few values, so no name is the value
  of one row.
- **Learned.** (1) A pair of buckets without an error was left out of the formula, so a copy
  of the target scored 0.5 and stood last. (2) DeLong's test is too sure when a rare value has
  no yes row by luck; the rank-sum test is too sure when one class only spreads wider (13% to
  17% false directions). A direction has to pass both. (3) DeLong's interval around the
  AUC of the buckets holds the truth in 77% to 93%, so there is none.
- **Known limits.** Identifiers that are whole numbers, and text that repeats, are measured
  unless the policy says what they are. Weights, three classes, a number as target and the
  same buckets on later data are not there.
- **Found, not repaired here.** `profile_features` stops with `Too many bins for data range`
  when large whole numbers lie close together, such as `2**60 + np.arange(400)`
  (`_binning._rule_count`).
- **Checked.** `tools/maint_tools/mutations/feature_selection_univariate_auc.json`, and
  `_maintenance/tools/univariate_auc_trial.py`.
- **Audit of the pull request (2026-12-29).** Even groups kept the promise of 5%, uneven
  ones did not: with a few large customers that hold most yes rows, 29% to 54% of the
  tables had a false word. Two causes. (1) Only all groups were counted, not those of each
  class: `_fewest_for_events`. (2) A variance measured with few groups was taken as known:
  Student's distribution with Satterthwaite's degrees. Now 0% to 5.2%. The price: with 300
  uneven groups, an effect of one standard deviation is found in 84% of the tables, not in
  94%. Also, `complete_separation` was missing when only the empty cells tell the classes
  apart. The trial tool draws even groups only, so it cannot show the first two.
