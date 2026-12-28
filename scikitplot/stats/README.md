# scikitplot.stats

Statistics for reading plots and comparing models.

## What is in it

| You want to | Use |
|---|---|
| know whether 2 models differ in accuracy | `mcnemar_test` |
| the same for 3 or more models | `cochran_q_test` |
| know whether 2 models differ in ROC AUC | `delong_test` |
| know which of 3 or more models differ over many data sets | `friedman_posthoc_test` |
| know how sure a score or a curve is | `bootstrap_interval` |
| robust and circular statistics, histogram bins, bootstrap | the functions of the bundled astropy copy, such as `sigma_clip` and `bootstrap` |
| the Tweedie family of distributions | `tweedie` |

`scikitplot.stats.__all__` lists every name.

## Example

```python
from scikitplot.stats import mcnemar_test

y_true = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0]
model_a = [1, 1, 1, 1, 1, 1, 0, 0, 0, 1]
model_b = [0, 0, 0, 0, 0, 1, 0, 0, 0, 1]

result = mcnemar_test(y_true, model_a, model_b)
result.table  # [[4, 5], [0, 1]]: 5 samples that only model_a gets right
result.pvalue  # 0.0625: not enough to say that they differ
```

The user guide, `docs/source/user_guide/stats/index.rst`, has a longer one.

## Where things are

| File | What it does |
|---|---|
| `_model_comparison.py` | the three tests for models on one data set; needs only NumPy, SciPy and pandas |
| `_many_datasets.py` | the test for models over many data sets; needs only NumPy, SciPy and pandas |
| `_bootstrap_interval.py` | draws rows or whole groups again; needs only NumPy and pandas |
| `__init__.py` | adds the names of the two bundled backends, when they import |
| `../cexternals/_astropy/` | the bundled astropy copy; compiled |
| `../externals/_tweedie/` | the bundled Tweedie distribution |

## Tests

```sh
# The tests in this folder need no build:
python -B tools/maint_tools/submodule_check.py standin stats DEST --with-auto --checkout --run PYTHON

# The names of the bundled backends, with a build:
pytest scikitplot/tests/test_stats_api.py
```

There is no folder `maintenances/stats/`; open work is in
`upcoming_changes/scikitplot/stats/`.
