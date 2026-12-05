# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Fitted-model attribute visualization [1]_ [2]_.

Supported attributes:

- ``feature_importances_`` (with ``feature_names_in_`` for labels and
  ``estimators_`` for the spread across ensemble members)

See Also
--------
FastICA : A fast algorithm for Independent Component Analysis.
IncrementalPCA : Incremental Principal Component Analysis.
NMF : Non-Negative Matrix Factorization.
PCA : Principal component analysis (PCA).
KernelPCA : Kernel Principal component analysis (KPCA).
SparsePCA : Sparse Principal Components Analysis (SparsePCA).
TruncatedSVD : Dimensionality reduction using truncated SVD.
permutation_importance : Permutation importance for feature evaluation [BRE]_.
partial_dependence : Compute Partial Dependence values.
PartialDependenceDisplay : Partial dependence visualization.
PartialDependenceDisplay.from_estimator : Plot Partial Dependence.
DecisionBoundaryDisplay : Decision boundary visualization.
DecisionBoundaryDisplay.from_estimator : Plot decision boundary given an estimator.

References
----------
.. [BRE] :doi:`L. Breiman, "Random Forests", Machine Learning, 45(1), 5-32,
   2001. <10.1023/A:1010933404324>`
.. [1] `scikit-learn contributors. (2025).
   "sklearn.decomposition"
   scikit-learn. https://scikit-learn.org/stable/api/sklearn.decomposition.html
   <https://scikit-learn.org/stable/api/sklearn.decomposition.html>`_
.. [2] `scikit-learn contributors. (2025).
   "sklearn.inspection"
   scikit-learn. https://scikit-learn.org/stable/api/sklearn.inspection.html
   <https://scikit-learn.org/stable/api/sklearn.inspection.html>`_
"""

from __future__ import annotations

import numbers
from typing import Literal

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

try:
    from seaborn.utils import _check_argument
except ImportError:
    from ..externals._seaborn.utils import _check_argument

__all__ = [
    "modelplot",
]

#: Supported ``kind`` values of :func:`modelplot`.
_KINDS = ("feature_importances",)


# ==================================================================================== #
# Internal API
# ==================================================================================== #


class _ModelPlotter:
    """
    Extract and draw a fitted estimator's feature importances.

    Parameters
    ----------
    estimator : estimator
        Fitted estimator exposing ``feature_importances_``.

    Attributes
    ----------
    importances : ndarray of shape (n_features,)
        ``estimator.feature_importances_`` as float.
    spread : ndarray of shape (n_features,) or None
        Standard deviation of ``feature_importances_`` across the ensemble
        members in ``estimator.estimators_``, or ``None`` when the estimator
        is not an ensemble or its members do not all expose importances over
        the same features.
    names : ndarray of str, shape (n_features,)
        ``estimator.feature_names_in_`` when it matches the importances,
        otherwise ``x0``, ``x1``, ... (scikit-learn's default names).

    Raises
    ------
    sklearn.exceptions.NotFittedError
        If ``estimator`` is not fitted.
    TypeError
        If ``estimator`` has no ``feature_importances_``.
    ValueError
        If the importances are empty, not one-dimensional or not finite.

    Notes
    -----
    Developer note: ``feature_importances_`` is read first, so duck-typed
    models that are not scikit-learn estimators work; ``check_is_fitted`` only
    explains a missing attribute. Everything is computed once in
    ``__init__``; plotting
    only selects and orders. Ordering uses a stable sort on the negated
    importances, so ties keep the input feature order (deterministic).
    """

    def __init__(self, estimator):
        try:
            values = estimator.feature_importances_
        except NotFittedError:
            raise
        except AttributeError:
            # Explain the missing attribute: unfitted estimators first.
            if hasattr(estimator, "fit"):
                check_is_fitted(estimator)
            hint = (
                " (for a Pipeline, pass pipeline[-1])"
                if hasattr(estimator, "steps")
                else ""
            )
            raise TypeError(
                f"{type(estimator).__name__} has no feature_importances_; pass a fitted "
                f"model that defines it, such as a tree ensemble{hint}."
            ) from None
        imp = np.asarray(values, dtype=float)
        if imp.ndim != 1 or imp.size == 0:
            raise ValueError(
                f"feature_importances_ must be a non-empty 1-D array, got shape {imp.shape}."
            )
        if not np.isfinite(imp).all():
            raise ValueError("feature_importances_ contains NaN or infinite values.")
        self.importances = imp
        self.spread = self._member_spread(estimator, imp.size)
        self.names = self._names(estimator, imp.size)

    @staticmethod
    def _member_spread(estimator, n_features):
        """Std of member importances, or None (see class docstring)."""
        members = getattr(estimator, "estimators_", None)
        if members is None:
            return None
        flat = np.asarray(members, dtype=object).ravel()
        rows = []
        for member in flat:
            values = getattr(member, "feature_importances_", None)
            if values is None:
                return None
            values = np.asarray(values, dtype=float)
            if values.shape != (n_features,):
                return None
            rows.append(values)
        if len(rows) < 2:  # noqa: PLR2004
            return None
        return np.std(np.vstack(rows), axis=0)

    @staticmethod
    def _names(estimator, n_features):
        """Feature names from the estimator, or x0..x(n-1)."""
        names = getattr(estimator, "feature_names_in_", None)
        if names is not None and len(names) == n_features:
            return np.asarray([str(n) for n in names], dtype=object)
        return np.asarray([f"x{i}" for i in range(n_features)], dtype=object)

    def order(self, top_n=None):
        """
        Return feature indices, largest importance first.

        Parameters
        ----------
        top_n : int or None, default=None
            Keep only the ``top_n`` largest; ``None`` keeps all.

        Returns
        -------
        ndarray of int
            Indices into :attr:`importances`.
        """
        idx = np.argsort(-self.importances, kind="stable")
        return idx if top_n is None else idx[:top_n]

    def plot(self, ax, *, top_n=None, error_bars=True, color=None, **bar_kws):
        """
        Draw horizontal bars, largest on top, on ``ax``.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Target Axes.
        top_n : int or None, default=None
            See :meth:`order`.
        error_bars : bool, default=True
            Draw :attr:`spread` as horizontal error bars when available.
        color : color or None, default=None
            Bar color; ``None`` uses the Axes' property cycle.
        **bar_kws
            Passed to :meth:`matplotlib.axes.Axes.barh`.

        Returns
        -------
        matplotlib.container.BarContainer
            The drawn bars.
        """
        idx = self.order(top_n)
        pos = np.arange(idx.size)
        if error_bars and self.spread is not None:
            bar_kws.setdefault("xerr", self.spread[idx])
        if color is not None:
            bar_kws["color"] = color
        bars = ax.barh(pos, self.importances[idx], **bar_kws)
        ax.set_yticks(pos)
        ax.set_yticklabels(self.names[idx])
        if not ax.yaxis_inverted():
            ax.invert_yaxis()  # largest on top
        ax.set(xlabel="Importance", title="Feature importances")
        return bars


# --------------------------------------------------------------------
# Public API functions (wrappers)
# --------------------------------------------------------------------
def modelplot(
    data=None,
    *,
    x=None,
    y=None,
    hue=None,
    x_estimator=None,
    kind: Literal["feature_importances"] | None = None,
    top_n: int | None = None,
    error_bars: bool = True,
    color=None,
    ax: mpl.axes.Axes | None = None,
    **kwargs,
) -> mpl.axes.Axes:
    """
    Plot a fitted model's attributes.

    Supported kinds:

    - ``'feature_importances'`` (default): ``x_estimator.feature_importances_``
      as horizontal bars, largest on top, labelled with
      ``feature_names_in_`` (or ``x0``, ``x1``, ...). For an ensemble whose
      members all expose importances, error bars show their standard
      deviation across members.

    Parameters
    ----------
    data, x, y, hue : None
        Not used: the plotted values come from ``x_estimator``. Passing any of
        them raises :class:`ValueError`; for a confusion matrix of labels and
        predictions use :func:`evalplot`.
    x_estimator : estimator
        Fitted estimator with ``feature_importances_`` (for example a random
        forest or gradient boosting model). For a
        :class:`~sklearn.pipeline.Pipeline`, pass ``pipeline[-1]``.
    kind : {'feature_importances'} or None, default=None
        Kind of plot; ``None`` means ``'feature_importances'``. Matching is
        case-insensitive.
    top_n : int or None, default=None
        Show only the ``top_n`` most important features. Ties keep the input
        feature order.
    error_bars : bool, default=True
        Draw the spread across ensemble members when it is available.
    color : color or None, default=None
        Bar color; ``None`` uses the Axes' property cycle.
    ax : matplotlib.axes.Axes or None, default=None
        Axes to draw on; ``None`` uses :func:`matplotlib.pyplot.gca`.
    **kwargs
        Passed to :meth:`matplotlib.axes.Axes.barh` (for example ``alpha``,
        ``edgecolor``, ``xerr`` to override the error bars).

    Returns
    -------
    matplotlib.axes.Axes
        The Axes with the plot.

    Raises
    ------
    ValueError
        If ``x_estimator`` is missing, ``kind`` is unsupported, ``top_n`` is
        not a positive integer, data variables are passed, or the importances
        are empty or not finite.
    TypeError
        If ``x_estimator`` has no ``feature_importances_``.
    sklearn.exceptions.NotFittedError
        If ``x_estimator`` is not fitted.

    See Also
    --------
    evalplot : Confusion matrix and classification report from labels.
    sklearn.inspection.permutation_importance : Model-agnostic importances.

    Notes
    -----
    User note: impurity-based importances (trees) are computed on the training
    data and favour high-cardinality features; prefer
    :func:`~sklearn.inspection.permutation_importance` on held-out data when
    that matters.

    Developer note: before 2026-12-05 this function ignored ``x_estimator``
    and drew a confusion matrix from ``x``/``y`` whatever ``kind`` said;
    those arguments now raise instead of being silently reinterpreted.

    Examples
    --------
    .. jupyter-execute::

      >>> from sklearn.datasets import load_iris
      >>> from sklearn.ensemble import RandomForestClassifier
      >>> import scikitplot.seaborn as sp
      >>> X, y = load_iris(return_X_y=True, as_frame=True)
      >>> model = RandomForestClassifier(random_state=0).fit(X, y)
      >>> sp.modelplot(x_estimator=model, top_n=3)
    """
    kind = (kind and kind.lower().strip()) or "feature_importances"
    _check_argument("kind", list(_KINDS), kind)
    passed = [
        n
        for n, v in (("data", data), ("x", x), ("y", y), ("hue", hue))
        if v is not None
    ]
    if passed:
        raise ValueError(
            f"modelplot(kind={kind!r}) plots attributes of x_estimator and does not "
            f"use {', '.join(passed)}; for a confusion matrix of labels and "
            "predictions use evalplot."
        )
    if x_estimator is None:
        raise ValueError(f"modelplot(kind={kind!r}) requires a fitted x_estimator.")
    if top_n is not None and (
        isinstance(top_n, bool) or not isinstance(top_n, numbers.Integral) or top_n < 1
    ):
        raise ValueError(f"top_n must be a positive integer or None, got {top_n!r}.")

    plotter = _ModelPlotter(x_estimator)
    if ax is None:
        ax = plt.gca()
    plotter.plot(ax, top_n=top_n, error_bars=error_bars, color=color, **kwargs)
    return ax
