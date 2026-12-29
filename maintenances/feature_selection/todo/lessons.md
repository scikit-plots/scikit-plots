# `scikitplot.feature_selection`: lessons that only this area needs

- **TOML has no null, so `None` means "default" everywhere a value can be
  persisted.** Policy parameters, provider parameters recorded in an
  `Assessment`, and evidence values that are `None` are omitted, never stored.
  Found when the first TOML round trip of a schema failed on
  `max_unique_ratio = None` (FS-1). Check: `test_schema_round_trips[toml]`.
- **A lone surrogate is valid in a Python string and invalid in a UTF-8 file.**
  `tomli-w` writes it raw; `_serialize.dumps` therefore encodes the text
  strictly before returning. Check: `test_toml_refuses_a_lone_surrogate_at_write_time`.
- **`SimpleImputer(add_indicator=True)` keeps an all-missing column alive as its
  indicator.** The values are dropped, the indicator survives, so the raw
  column is not "dropped" in lineage. Check:
  `test_simple_imputer_dropping_an_empty_column`.
- **Unique integers are not identifiers by default.** Integer measurements
  (amounts, counts) are often all distinct in small samples;
  `identifier_like` checks integers only with `include_integers=True`, and
  integer keys should be declared with `roles.identifier`.
- **`OneToOneFeatureMixin` is a naming contract, not a dependency contract.**
  `Normalizer` and `TfidfTransformer` keep one output per input name but scale
  each row by a norm over all columns; KNN and iterative imputers fill a
  column from the others. Only the column-wise classes in `_COLUMNWISE` are
  exact. Found by the FS-1 review (finding 3) by perturbing one raw column.
  Check: `test_steps_that_combine_columns_are_not_exact`.
- **A categorical's `value_counts()` lists unused categories with count 0.**
  Count only positive entries. Found by the FS-1 review (finding 1).
- **`to_numpy(dtype="float64")` parses numeric strings.** A drift reference
  records the training dtype family and reports another family as
  `type_changed` instead of comparing parsed values (finding 7).
- **Before pandas 2.0, `to_numpy(dtype="float64", na_value=np.nan)` refuses
  `pandas.NA` in an object column** (`TypeError`). Drop the missing values first, as
  `numeric_values` does. Newer versions do not show it. Check:
  `test_a_column_that_lost_its_values_is_drift[number-0-NA]` in the lane "Python 3.8,
  NumPy 1.20.0".
- **`numpy.nextafter(0, 1)` is no safe border.** A library built with `-ffast-math` can
  make the processor read numbers below `sys.float_info.min` as 0, for the whole thread.
  Use `_next_number`. Check: `test_the_border_above_zero_is_a_normal_number`.
- **Rows of one customer are not independent.** With 300 customers of ten rows, columns
  that say nothing got a direction in 100% of the tables. Any test here needs a way to say
  which rows belong together. Check:
  `test_ten_rows_of_a_customer_are_no_ten_proofs`.
- **Many groups are no proof when few of them hold one class.** With 1,000 customers of
  two rows and three with 100 yes rows each, 45% of the tables had a false word. Count the
  groups of each class, not only all of them. Even groups cannot show this. Check:
  `test_yes_rows_of_three_customers_are_three_proofs`.
- **One variance for all buckets makes false turns.** Beside many rows without a yes, the
  shared `base * (1 - base)` is far too small for a bucket with a rate near one half: 29%
  false turns in place of 5%. Check: `test_a_rise_that_stays_level_is_no_turn`.
- **A categorical compares `True` and `1` as different.** `series == 1` is `False`
  everywhere for the categories `[False, True]`. Compare the NumPy values. Check:
  `test_targets`.
