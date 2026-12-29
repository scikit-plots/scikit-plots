"""
============================================
Which columns tell the target, and which way
============================================

.. currentmodule:: scikitplot.feature_selection

A table with many columns and a yes/no target: :func:`univariate_auc` measures
what each column *alone* tells about it, and :func:`plot_univariate_auc` draws the
target rate along the values of the strongest ones.
"""

# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

# %%
# Columns whose truth is known
# ============================
# 6,000 made-up patients, one of five with a "yes". ``pressure`` is risky when it is
# very low or very high, ``last_check`` tells something only where it is empty, and
# ``shoe_size`` tells nothing.
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

from scikitplot.feature_selection import plot_univariate_auc, univariate_auc

rng = np.random.default_rng(0)
n = 6000
y = rng.random(n) < 0.2
X = pd.DataFrame(
    {
        "age": rng.normal(50, 12, n) + 9 * y,
        "exercise": rng.gamma(2, 2, n) * (1 - 0.4 * y),
        "pressure": rng.normal(size=n) * (1 + 1.6 * y),
        "smoker": rng.random(n) < 0.2 + 0.3 * y,
        "town": np.where(
            rng.random(n) < 0.05 + 0.2 * y, "van", rng.choice(["ankara", "izmir"], n)
        ),
        "visits": np.where(rng.random(n) < 0.7, 0, rng.poisson(3, n)),
        "last_check": np.where(
            rng.random(n) < 0.1 + 0.45 * y, np.nan, rng.normal(size=n)
        ),
        "shoe_size": rng.normal(42, 2, n).round(),
    }
)
result = univariate_auc(X, y)
result.table[["feature", "auc", "auc_buckets", "direction", "missing_direction"]]

# %%
# All panels have one scale, and the dashed line is the rate of all rows. Blue columns
# tell something, gray ones show nothing beyond luck. The hollow diamond stands for the
# empty cells.
axes = plot_univariate_auc(result)

# %%
# The numbers behind one panel:
buckets = result.buckets
buckets.loc[
    buckets["feature"] == "pressure", ["label", "n", "rate", "rate_low", "rate_high"]
]

# %%
# Real data: thirty measurements of a tumour
# ==========================================
# "Yes" is a harmless tumour here. All of the strongest columns fall: an AUC of 0.02 is
# as strong as 0.98. Neighbours with the same picture are often the same thing twice,
# such as perimeter and area.
data = load_breast_cancer(as_frame=True)
tumours = univariate_auc(data.data, data.target)
axes = plot_univariate_auc(tumours, max_features=6)
