# scikitplot/decile/kds/_kds.py
#
# fmt: off
# ruff: noqa
# ruff: noqa: PGH004
# flake8: noqa
# pylint: skip-file
# mypy: ignore-errors
# type: ignore
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Machine learning evaluation decile analysis e.g. Gain, Lift and Decile charts, etc.

References
----------
[1] https://github.com/tensorbored/kds/blob/master/kds/metrics.py

This package/module is designed to be compatible with both Python 2 and Python 3.
The imports below ensure consistent behavior across different Python versions by
enforcing Python 3-like behavior in Python 2.

- ``kds`` adapter smoke tests (extended)
"""

from __future__ import annotations

import contextlib
import warnings
import numpy as np  # type: ignore[reportMissingModuleSource]
import pandas as pd  # type: ignore[reportMissingModuleSource]

from ... import _preprocess
from ..._docstrings import _docstring
from ...api._utils.validation import (
    validate_plotting_kwargs_decorator,
    validate_shapes_decorator,
    validate_y_probas_bounds_decorator,
    validate_y_probas_decorator,
    validate_y_true_decorator,
)
from ...externals._packaging.version import parse as _parse_version
from ...utils._matplotlib import save_plot_decorator

## Define __all__ to specify the public interface of the module, not required default all above func
__all__ = [
    "decile_table",
    "plot_cumulative_gain",
    "plot_ks_statistic",
    "plot_lift",
    "plot_lift_decile_wise",
    "print_labels",
    "report",
]



def _groupby_apply_include_groups(val):
    """
    Return ``{"include_groups": val}`` on pandas >= 2.2, where it exists, else ``{}``.

    Notes
    -----
    **Developer notes.** The same rule as seaborn's private helper, kept here:
    importing it from ``scikitplot.externals._seaborn`` loaded that whole
    vendored copy, which imports the installed ``seaborn`` package, so
    ``scikitplot.decile.kds`` failed to import without seaborn, a dependency
    of the ``core`` extra only.
    """
    if _parse_version(pd.__version__) < _parse_version("2.2.0"):
        return {}
    return {"include_groups": val}

def print_labels(**kwargs):
    """
    Display a legend for the abbreviations of decile table column names.

    .. versionadded:: 0.3.9

    See Also
    --------
    print_labels
        A legend for the abbreviations of decile table column names.
    decile_table
        Generates the Decile Table from labels and probabilities.
    plot_lift
        Generates the Decile based cumulative Lift Plot from labels and probabilities.
    plot_lift_decile_wise
        Generates the Decile-wise Lift Plot from labels and probabilities.
    plot_cumulative_gain
        Generates the cumulative Gain Plot from labels and probabilities.
    plot_ks_statistic
        Generates the Kolmogorov-Smirnov (KS) Statistic Plot from labels and probabilities.

    References
    ----------
    [1] https://github.com/tensorbored/kds/blob/master/kds/metrics.py#L382

    Examples
    --------
    .. jupyter-execute::

      >>> import scikitplot.decile.kds as kds
      >>> kds.print_labels()

    """
    # One line for each column of decile_table, in its order. TestPrintLabels
    # compares the names with a table.
    print(
        "LABELS INFO:\n\n",
        "decile           : Number of the decile, 1 has the highest probabilities\n",
        "prob_min         : Minimum probability in a particular decile\n",
        "prob_max         : Maximum probability in a particular decile\n",
        "prob_avg         : Average probability in a particular decile\n",
        "cnt_cust         : Count of customers in a particular decile\n",
        "cnt_resp         : Count of responders in a particular decile\n",
        "cnt_non_resp     : Count of non-responders in a particular decile\n",
        "cnt_resp_rndm    : Count of responders if customers assigned randomly in a particular decile\n",
        "cnt_resp_wiz     : Count of best possible responders in a particular decile\n",
        "resp_rate        : Response Rate in a particular decile [(cnt_resp/cnt_cust)*100]\n",
        "cum_cust         : Cumulative sum of customers decile-wise \n",
        "cum_resp         : Cumulative sum of responders decile-wise \n",
        "cum_resp_wiz     : Cumulative sum of best possible responders decile-wise \n",
        "cum_non_resp     : Cumulative sum of non-responders decile-wise \n",
        "cum_cust_pct     : Cumulative sum of percentages of customers decile-wise \n",
        "cum_resp_pct     : Cumulative sum of percentages of responders decile-wise \n",
        "cum_resp_pct_wiz : Cumulative sum of percentages of best possible responders decile-wise \n",
        "cum_non_resp_pct : Cumulative sum of percentages of non-responders decile-wise \n",
        "KS               : KS Statistic decile-wise \n",
        "lift             : Cumulative Lift Value decile-wise",
    )


@validate_shapes_decorator
@validate_y_true_decorator
@validate_y_probas_decorator
@validate_y_probas_bounds_decorator
# @_docstring.interpd
def decile_table(
    ## default params
    y_true,  # 1D, 2D, ... nD
    y_score,  # 1D, 2D, ... nD
    *,
    labels=None,
    class_index=1,  # for y_score
    pos_label=None,  # for binary y_true
    change_deciles=10,
    digits=6,
    feature_infos=None,
    ## additional params
    **kwargs,
):
    """
    Generate the Decile Table from labels and probabilities.

    The Decile Table is creared by first sorting the customers by their predicted
    probabilities, in decreasing order from highest (closest to one) to
    lowest (closest to zero). Splitting the customers into equally sized segments,
    we create groups containing the same numbers of customers, for example, 10 decile
    groups each containing 10% of the customer base.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True labels of two or more classes.
    y_score : array-like of shape (n_samples,)
        Target scores, can either be probability estimates of the positive class,
        confidence values, or non-thresholded measure of decisions
        (as returned by “decision_function” on some classifiers).
        For decision_function scores, values greater than or equal to zero
        should indicate the positive class.
    pos_label : int, float, bool or str, default=None
        With two classes, the label of the class that the table is about. It counts
        more than `class_index`. Not used for more classes.
    class_index : int, optional, default=1
        The place of the class that the table is about, in the sorted labels and in
        the columns of `y_score`. One column of scores belongs to the second of two
        classes: for the first one, say `pos_label`.

        .. versionadded:: 0.3.9
    labels : None
        Not used: the table is always built for the class that ``pos_label``
        and ``class_index`` select. Passing anything else warns.
    change_deciles : int, optional, default=10
        The number of partitions for creating the table. Defaults to 10 for deciles.
    digits : int, optional, default=6
        The decimal precision for the result.

        .. versionadded:: 0.3.9
    feature_infos : bool, optional, default=None
        If True, prints a legend for the abbreviations of decile table column names.
    **kwargs : dict, optional
        Not used. A keyword this function does not know warns and is ignored:
        it is usually a misspelled option (``round_decimal`` for ``digits``)
        or one it does not support (``sample_weight``).

        .. versionadded:: 0.3.9

    Returns
    -------
    pandas.DataFrame
        The dataframe `dt` (decile-table) with the deciles and related information.

    See Also
    --------
    print_labels
        A legend for the abbreviations of decile table column names.
    decile_table
        Generates the Decile Table from labels and probabilities.
    plot_lift
        Generates the Decile based cumulative Lift Plot from labels and probabilities.
    plot_lift_decile_wise
        Generates the Decile-wise Lift Plot from labels and probabilities.
    plot_cumulative_gain
        Generates the cumulative Gain Plot from labels and probabilities.
    plot_ks_statistic
        Generates the Kolmogorov-Smirnov (KS) Statistic Plot from labels and probabilities.

    References
    ----------
    [1] https://github.com/tensorbored/kds/blob/master/kds/metrics.py#L382

    Examples
    --------
    .. jupyter-execute::

      >>> from sklearn.datasets import (
      ...     load_breast_cancer as data_2_classes,
      ... )
      >>> from sklearn.model_selection import train_test_split
      >>> from sklearn.tree import DecisionTreeClassifier
      ...
      >>> X, y = data_2_classes(return_X_y=True, as_frame=True)
      >>> X_train, X_test, y_train, y_test = train_test_split(
      ...     X, y, test_size=0.5, random_state=0
      ... )
      >>> clf = DecisionTreeClassifier(max_depth=1, random_state=0).fit(
      ...     X_train, y_train
      ... )
      >>> y_prob = clf.predict_proba(X_test)
      ...
      >>> import scikitplot.decile.kds as kds
      >>> kds.decile_table(
      >>>     y_test, y_prob, class_index=1
      >>> )

    """
    ignored = sorted(kwargs) + (["labels"] if labels is not None else [])
    if ignored:
        warnings.warn(
            f"decile_table ignores {ignored}: it has no such option, so the table "
            "is built as if they were not passed",
            UserWarning,
            stacklevel=2,
        )

    # Create DataFrame
    df = pd.DataFrame()
    df["y_true"] = y_true
    df["y_prob"] = y_score

    # df['decile']=pd.qcut(df['y_prob'], 10, labels=list(np.arange(10,0,-1)))
    # ValueError: Bin edges must be unique
    # Sort by probabilities
    df = df.sort_values(by=["y_prob"], ascending=False)
    df["decile"] = np.linspace(1, change_deciles + 1, len(df), False, dtype=int)

    # Apply the groupby operation
    # dt abbreviation for decile_table
    dt = (
        df.groupby("decile", group_keys=False)
        .apply(
            lambda x: pd.Series(
                [
                    np.min(x["y_prob"]),
                    np.max(x["y_prob"]),
                    np.mean(x["y_prob"]),
                    np.size(x["y_prob"]),
                    np.sum(x["y_true"]),
                    np.size(x["y_true"][x["y_true"] == 0]),
                ],
                index=(
                    [
                        "prob_min",
                        "prob_max",
                        "prob_avg",
                        "cnt_cust",
                        "cnt_resp",
                        "cnt_non_resp",
                    ]
                ),
            ),
            **_groupby_apply_include_groups(
                False
            ),  # Deprecated since version 2.2.0: Setting include_groups to True is deprecated.
        )
        .reset_index()
    )

    # Round the results
    dt["prob_min"] = dt["prob_min"].round(digits)
    dt["prob_max"] = dt["prob_max"].round(digits)
    dt["prob_avg"] = round(dt["prob_avg"], digits)
    # dt=dt.sort_values(by='decile',ascending=False).reset_index(drop=True)

    # Calculate additional columns
    tmp = df[["y_true"]].sort_values("y_true", ascending=False)
    tmp["decile"] = np.linspace(1, change_deciles + 1, len(tmp), False, dtype=int)

    # A random choice finds the share of all responders, in a group of any size.
    # Multiply first: equal groups then give exactly responders / deciles.
    dt["cnt_resp_rndm"] = (
        dt["cnt_cust"] * np.sum(dt["cnt_resp"]) / np.sum(dt["cnt_cust"])
    )
    dt["cnt_resp_wiz"] = (
        tmp.groupby(
            "decile",
            as_index=True,
            group_keys=False,  # Changed in version 2.0.0: group_keys now defaults to True.
        )["y_true"]
        .sum()
        .reset_index(drop=True)
    )  # ['y_true']

    dt["resp_rate"] = round(dt["cnt_resp"] * 100 / dt["cnt_cust"], digits)
    dt["cum_cust"] = np.cumsum(dt["cnt_cust"])
    dt["cum_resp"] = np.cumsum(dt["cnt_resp"])
    dt["cum_resp_wiz"] = np.cumsum(dt["cnt_resp_wiz"])
    dt["cum_non_resp"] = np.cumsum(dt["cnt_non_resp"])
    dt["cum_cust_pct"] = round(dt["cum_cust"] * 100 / np.sum(dt["cnt_cust"]), digits)
    dt["cum_resp_pct"] = round(dt["cum_resp"] * 100 / np.sum(dt["cnt_resp"]), digits)
    dt["cum_resp_pct_wiz"] = round(
        dt["cum_resp_wiz"] * 100 / np.sum(dt["cnt_resp_wiz"]), digits
    )
    dt["cum_non_resp_pct"] = round(
        dt["cum_non_resp"] * 100 / np.sum(dt["cnt_non_resp"]), digits
    )
    dt["KS"] = round(dt["cum_resp_pct"] - dt["cum_non_resp_pct"], digits)
    dt["lift"] = round(dt["cum_resp_pct"] / dt["cum_cust_pct"], digits)

    if feature_infos is True:
        # print decile table feature infos
        print_labels()
    return dt


@_preprocess._preprocess_data(
    replace_names=["y_true", "y_score"]
    # label_namer="y",  # for label params
)
@validate_plotting_kwargs_decorator
@save_plot_decorator
@_docstring.interpd
def plot_lift(
    ## default params
    y_true,
    y_score,
    *,
    pos_label=None,  # for y_true
    class_index=1,  # for y_score
    # class_names=None,
    # to_plot_class_index=None,
    ## plotting params
    title="Lift Curves",
    title_fontsize="large",
    text_fontsize="medium",
    # cmap=None,
    # show_labels=True,
    # plot_micro=False,
    # plot_macro=False,
    ## additional params
    **kwargs,
):
    """
    Generate the Decile based cumulative Lift Plot from labels and probabilities.

    The lift curve is used to determine the effectiveness of a
    binary classifier. A detailed explanation can be found at
    http://www2.cs.uregina.ca/~dbd/cs831/notes/lift_chart/lift_chart.html
    The implementation here works only for binary classification.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground truth (correct) target values.

    y_score : array-like of shape (n_samples,) or (n_samples, n_classes)
        Predicted probabilities for each class or only target class probabilities.
        If 1D, it is treated as probabilities for the positive class in binary
        or multiclass classification with the `class_index`.

    class_index : int, optional, default=1
        Index of the class that the plot is about, in the sorted labels and in the
        columns of `y_score`. With two classes `pos_label` counts more.

    title : str, default='Lift Curves'
        Title of the plot.

    title_fontsize : str or int, optional, default='large'
        Font size for the plot title.

    text_fontsize : str or int, optional, default='medium'
        Font size for the text in the plot.

    **kwargs : dict, optional
        Generic keyword arguments.

    Other Parameters
    ----------------
    %(_validate_plotting_kwargs_doc)s

    %(_save_plot_decorator_kwargs_doc)s

    Returns
    -------
    ax : matplotlib.axes.Axes
        The axes with the plotted lift curves.

    See Also
    --------
    print_labels
        A legend for the abbreviations of decile table column names.
    decile_table
        Generates the Decile Table from labels and probabilities.
    plot_lift
        Generates the Decile based cumulative Lift Plot from labels and probabilities.
    plot_lift_decile_wise
        Generates the Decile-wise Lift Plot from labels and probabilities.
    plot_cumulative_gain
        Generates the cumulative Gain Plot from labels and probabilities.
    plot_ks_statistic
        Generates the Kolmogorov-Smirnov (KS) Statistic Plot from labels and probabilities.

    References
    ----------
    [1] https://github.com/tensorbored/kds/blob/master/kds/metrics.py#L382

    Examples
    --------
    .. plot::
       :include-source:
       :align: center
       :context: close-figs
       :alt: Lift Curves

        >>> from sklearn.datasets import load_iris as data_3_classes
        >>> from sklearn.model_selection import train_test_split
        >>> from sklearn.linear_model import LogisticRegression
        ...
        >>> X, y = data_3_classes(return_X_y=True, as_frame=False)
        >>> X_train, X_val, y_train, y_val = train_test_split(
        ...     X, y, test_size=0.5, random_state=0
        ... )
        >>> model = LogisticRegression(max_iter=int(1e5), random_state=0).fit(
        ...     X_train, y_train
        ... )
        >>> y_score = model.predict_proba(X_val)
        ...
        >>> import scikitplot.decile.kds as kds
        >>> kds.plot_lift(
        >>>     y_val, y_score, class_index=1,
        >>> );

    """
    # Convert input to numpy arrays for efficient processing

    pl = decile_table(y_true, y_score, pos_label=pos_label, class_index=class_index)

    ##################################################################
    ## Plotting
    ##################################################################
    # fig, ax = validate_plotting_kwargs(
    #     ax=ax, fig=fig, figsize=figsize, subplot_position=111
    # )
    # Proceed with your plotting logic here, e.g.:
    fig, ax = kwargs.get("fig"), kwargs.get("ax")
    ax.plot(pl.decile.values, pl.lift.values, marker="o", label="Model")
    # plt.plot(list(np.arange(1,11)), np.ones(10), 'k--',marker='o')
    ax.plot([1, 10], [1, 1], "k--", marker="o", label="Random")
    ax.legend()
    ax.set_title(title, fontsize=title_fontsize)
    ax.set_xlabel("Deciles", fontsize=text_fontsize)
    ax.set_ylabel("Lift", fontsize=text_fontsize)
    ax.grid(True)
    return ax


@_preprocess._preprocess_data(
    replace_names=["y_true", "y_score"]
    # label_namer="y",  # for label params
)
@validate_plotting_kwargs_decorator
@save_plot_decorator
@_docstring.interpd
def plot_lift_decile_wise(
    ## default params
    y_true,
    y_score,
    *,
    pos_label=None,  # for y_true
    class_index=1,  # for y_score
    # class_names=None,
    # to_plot_class_index=None,
    ## plotting params
    title="Decile-wise Lift Plot",
    title_fontsize="large",
    text_fontsize="medium",
    # cmap=None,
    # show_labels=True,
    # plot_micro=False,
    # plot_macro=False,
    ## additional params
    **kwargs,
):
    """
    Generate the Decile-wise Lift Plot from labels and probabilities.

    The lift curve is used to determine the effectiveness of a
    binary classifier. A detailed explanation can be found at
    http://www2.cs.uregina.ca/~dbd/cs831/notes/lift_chart/lift_chart.html
    The implementation here works only for binary classification.

    Parameters
    ----------
    y_true : array-like, shape (n_samples,)
        Ground truth (correct) target values.

    y_score : array-like, shape (n_samples, n_classes)
        Prediction probabilities for each class returned by a classifier.

    title : str, optional, default='Decile-wise Lift Plot'
        Title of the generated plot.

    title_fontsize : str or int, optional, default=14
        Font size for the plot title. Use e.g., "small", "medium", "large" or integer-values
        (8, 10, 12, etc.).

    text_fontsize : str or int, optional, default=10
        Font size for the text in the plot. Use e.g., "small", "medium", "large" or integer-values
        (8, 10, 12, etc.).

    **kwargs : dict, optional
        Generic keyword arguments.

    Other Parameters
    ----------------
    %(_validate_plotting_kwargs_doc)s

    %(_save_plot_decorator_kwargs_doc)s

    Returns
    -------
    ax : matplotlib.axes.Axes
        The axes with the plotted Decile-wise Lift curves.

    See Also
    --------
    print_labels
        A legend for the abbreviations of decile table column names.
    decile_table
        Generates the Decile Table from labels and probabilities.
    plot_lift
        Generates the Decile based cumulative Lift Plot from labels and probabilities.
    plot_lift_decile_wise
        Generates the Decile-wise Lift Plot from labels and probabilities.
    plot_cumulative_gain
        Generates the cumulative Gain Plot from labels and probabilities.
    plot_ks_statistic
        Generates the Kolmogorov-Smirnov (KS) Statistic Plot from labels and probabilities.

    References
    ----------
    [1] https://github.com/tensorbored/kds/blob/master/kds/metrics.py#L382

    Examples
    --------
    .. plot::
       :include-source:
       :align: center
       :context: close-figs
       :alt: Lift Decile Wise Curves

        >>> from sklearn.datasets import load_iris
        >>> from sklearn.model_selection import train_test_split
        >>> from sklearn.tree import DecisionTreeClassifier
        ...
        >>> X, y = load_iris(return_X_y=True)
        >>> X_train, X_test, y_train, y_test = train_test_split(
        ...     X, y, test_size=0.5, random_state=0
        ... )
        >>> clf = DecisionTreeClassifier(max_depth=1, random_state=0)
        >>> clf = clf.fit(X_train, y_train)
        >>> y_prob = clf.predict_proba(X_test)
        ...
        >>> import scikitplot.decile.kds as kds
        >>> kds.plot_lift_decile_wise(y_test, y_prob, class_index=1)

    """
    # Convert input to numpy arrays for efficient processing

    pldw = decile_table(y_true, y_score, pos_label=pos_label, class_index=class_index)

    ##################################################################
    ## Plotting
    ##################################################################
    # fig, ax = validate_plotting_kwargs(
    #     ax=ax, fig=fig, figsize=figsize, subplot_position=111
    # )
    # Proceed with your plotting logic here, e.g.:
    fig, ax = kwargs.get("fig"), kwargs.get("ax")
    ax.plot(
        pldw.decile.values,
        pldw.cnt_resp.values / pldw.cnt_resp_rndm.values,
        marker="o",
        label="Model",
    )
    # plt.plot(list(np.arange(1,11)), np.ones(10), 'k--',marker='o')
    ax.plot([1, 10], [1, 1], "k--", marker="o", label="Random")
    ax.legend()
    ax.set_title(title, fontsize=title_fontsize)
    ax.set_xlabel("Deciles", fontsize=text_fontsize)
    ax.set_ylabel("Lift @ Decile", fontsize=text_fontsize)
    ax.grid(True)
    return ax


@_preprocess._preprocess_data(
    replace_names=["y_true", "y_score"]
    # label_namer="y",  # for label params
)
@validate_plotting_kwargs_decorator
@save_plot_decorator
@_docstring.interpd
def plot_cumulative_gain(
    ## default params
    y_true,
    y_score,
    *,
    pos_label=None,  # for y_true
    class_index=1,  # for y_score
    # class_names=None,
    # to_plot_class_index=None,
    ## plotting params
    title="Cumulative Gain Plot",
    title_fontsize="large",
    text_fontsize="medium",
    # cmap=None,
    # show_labels=True,
    # plot_micro=False,
    # plot_macro=False,
    ## additional params
    **kwargs,
):
    """
    Generate the Decile-wise Lift Plot from labels and probabilities.

    The lift curve is used to determine the effectiveness of a
    binary classifier. A detailed explanation can be found at
    http://www2.cs.uregina.ca/~dbd/cs831/notes/lift_chart/lift_chart.html
    The implementation here works only for binary classification.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground truth (correct) target values.

    y_score : array-like of shape (n_samples,) or (n_samples, n_classes)
        Predicted probabilities for each class or only target class probabilities.
        If 1D, it is treated as probabilities for the positive class in binary
        or multiclass classification with the `class_index`.

    class_index : int, optional, default=1
        Index of the class that the plot is about, in the sorted labels and in the
        columns of `y_score`. With two classes `pos_label` counts more.

    title : str, optional, default='Cumulative Gain Curves'
        Title of the generated plot.

    title_fontsize : str or int, optional, default='large'
        Font size for the plot title.

    text_fontsize : str or int, optional, default='medium'
        Font size for the text in the plot.

    **kwargs : dict, optional
        Generic keyword arguments.

    Other Parameters
    ----------------
    %(_validate_plotting_kwargs_doc)s

    %(_save_plot_decorator_kwargs_doc)s

    Returns
    -------
    ax: matplotlib.axes.Axes
        The axes with the plotted cumulative gain curves.

    Notes
    -----
    The implementation is specific to binary classification.

    See Also
    --------
    print_labels
        A legend for the abbreviations of decile table column names.
    decile_table
        Generates the Decile Table from labels and probabilities.
    plot_lift
        Generates the Decile based cumulative Lift Plot from labels and probabilities.
    plot_lift_decile_wise
        Generates the Decile-wise Lift Plot from labels and probabilities.
    plot_cumulative_gain
        Generates the cumulative Gain Plot from labels and probabilities.
    plot_ks_statistic
        Generates the Kolmogorov-Smirnov (KS) Statistic Plot from labels and probabilities.

    References
    ----------
    [1] https://github.com/tensorbored/kds/blob/master/kds/metrics.py#L382

    Examples
    --------
    .. plot::
       :include-source:
       :align: center
       :context: close-figs
       :alt: Cumulative Gain Curves

        >>> from sklearn.datasets import load_iris as data_3_classes
        >>> from sklearn.model_selection import train_test_split
        >>> from sklearn.linear_model import LogisticRegression
        ...
        >>> X, y = data_3_classes(return_X_y=True, as_frame=False)
        >>> X_train, X_val, y_train, y_val = train_test_split(
        ...     X, y, test_size=0.5, random_state=0
        ... )
        >>> model = LogisticRegression(max_iter=int(1e5), random_state=0).fit(
        ...     X_train, y_train
        ... )
        >>> y_score = model.predict_proba(X_val)
        ...
        >>> import scikitplot.decile.kds as kds
        >>> kds.plot_cumulative_gain(
        >>>     y_val, y_score, class_index=1,
        >>> );

    """
    # Convert input to numpy arrays for efficient processing

    pcg = decile_table(y_true, y_score, pos_label=pos_label, class_index=class_index)

    ##################################################################
    ## Plotting
    ##################################################################
    # fig, ax = validate_plotting_kwargs(
    #     ax=ax, fig=fig, figsize=figsize, subplot_position=111
    # )
    # Proceed with your plotting logic here, e.g.:
    fig, ax = kwargs.get("fig"), kwargs.get("ax")
    ax.plot(
        np.append(0, pcg.decile.values),
        np.append(0, pcg.cum_resp_pct.values),
        marker="o",
        label="Model",
    )
    ax.plot(
        np.append(0, pcg.decile.values),
        np.append(0, pcg.cum_resp_pct_wiz.values),
        "c--",
        label="Wizard",
    )
    # plt.plot(list(np.arange(1,11)), np.ones(10), 'k--',marker='o')
    ax.plot([0, 10], [0, 100], "k--", marker="o", label="Random")
    ax.legend()
    ax.set_title(title, fontsize=title_fontsize)
    ax.set_xlabel("Deciles", fontsize=text_fontsize)
    ax.set_ylabel("% Resonders", fontsize=text_fontsize)
    ax.grid(True)
    return ax


@_preprocess._preprocess_data(
    replace_names=["y_true", "y_score"]
    # label_namer="y",  # for label params
)
@validate_plotting_kwargs_decorator
@save_plot_decorator
@_docstring.interpd
def plot_ks_statistic(
    ## default params
    y_true,
    y_score,
    *,
    pos_label=None,  # for y_true
    class_index=1,  # for y_score
    # class_names=None,
    # to_plot_class_index=None,
    ## plotting params
    title="KS Statistic Plot",
    title_fontsize="large",
    text_fontsize="medium",
    digits=2,
    ## additional params
    **kwargs,
):
    """
    Generate the KS Statistic Plot from labels and probabilities.

    Kolmogorov-Smirnov (KS) statistic is used to measure how well the
    binary classifier model separates the Responder class (Yes) from
    Non-Responder class (No). The range of K-S statistic is between 0 and 1.
    Higher the KS statistic value better the model in separating the
    Responder class from Non-Responder class.

    Parameters
    ----------
    y_true : array-like, shape (n_samples)
        Ground truth (correct) target values.

    y_score : array-like, shape (n_samples, n_classes)
        Prediction probabilities for each class returned by a classifier.

    class_index : int, optional, default=1
        Index of the class that the plot is about, in the sorted labels and in the
        columns of `y_score`. With two classes `pos_label` counts more.

    title : str, optional, default='KS Statistic Plot'
        Title of the generated plot.

    title_fontsize : str or int, optional
        Matplotlib-style fontsizes. Use e.g. "small", "medium", "large" or integer-values.
        Defaults to "large".

    text_fontsize : str or int, optional
        Matplotlib-style fontsizes. Use e.g. "small", "medium", "large" or integer-values.
        Defaults to "medium".

    digits : int, optional
        Number of digits for formatting output floating point values. Use e.g. 2 or 4.
        Defaults to 2.

        .. versionadded:: 0.3.9

    **kwargs : dict, optional
        Generic keyword arguments.

    Other Parameters
    ----------------
    %(_validate_plotting_kwargs_doc)s

    %(_save_plot_decorator_kwargs_doc)s

    Returns
    -------
    ax : matplotlib.axes.Axes
        The axes on which the plot was drawn.

    See Also
    --------
    print_labels
        A legend for the abbreviations of decile table column names.
    decile_table
        Generates the Decile Table from labels and probabilities.
    plot_lift
        Generates the Decile based cumulative Lift Plot from labels and probabilities.
    plot_lift_decile_wise
        Generates the Decile-wise Lift Plot from labels and probabilities.
    plot_cumulative_gain
        Generates the cumulative Gain Plot from labels and probabilities.
    plot_ks_statistic
        Generates the Kolmogorov-Smirnov (KS) Statistic Plot from labels and probabilities.

    References
    ----------
    [1] https://github.com/tensorbored/kds/blob/master/kds/metrics.py#L382

    Examples
    --------
    .. plot::
       :include-source:
       :align: center
       :context: close-figs
       :alt: KS Statistic Plot

        >>> from sklearn.datasets import (
        ...     load_breast_cancer as data_2_classes,
        ... )
        >>> from sklearn.model_selection import train_test_split
        >>> from sklearn.linear_model import LogisticRegression
        ...
        >>> X, y = data_2_classes(return_X_y=True, as_frame=False)
        >>> X_train, X_val, y_train, y_val = train_test_split(
        ...     X, y, test_size=0.5, random_state=0
        ... )
        >>> model = LogisticRegression(max_iter=int(1e5), random_state=0).fit(
        ...     X_train, y_train
        ... )
        >>> y_score = model.predict_proba(X_val)
        ...
        >>> import scikitplot.decile.kds as kds
        >>> kds.plot_ks_statistic(
        >>>     y_val, y_score, class_index=1,
        >>> );

    """
    # Convert input to numpy arrays for efficient processing

    pks = decile_table(y_true, y_score, pos_label=pos_label, class_index=class_index)

    ##################################################################
    ## Plotting
    ##################################################################
    # fig, ax = validate_plotting_kwargs(
    #     ax=ax, fig=fig, figsize=figsize, subplot_position=111
    # )
    # Proceed with your plotting logic here, e.g.:
    fig, ax = kwargs.get("fig"), kwargs.get("ax")
    ax.plot(
        np.append(0, pks.decile.values),
        np.append(0, pks.cum_resp_pct.values),
        marker="o",
        label="Responders",
    )
    ax.plot(
        np.append(0, pks.decile.values),
        np.append(0, pks.cum_non_resp_pct.values),
        marker="o",
        label="Non-Responders",
    )
    # ax.plot(list(np.arange(1,11)), np.ones(10), 'k--',marker='o')
    ksmx = pks.KS.max()
    ksdcl = pks[ksmx == pks.KS].decile.values
    ax.plot(
        [ksdcl, ksdcl],
        [
            pks[ksmx == pks.KS].cum_resp_pct.values,
            pks[ksmx == pks.KS].cum_non_resp_pct.values,
        ],
        "g--",
        marker="o",
        label="KS Statistic: " + str(ksmx) + " at decile " + str(list(ksdcl)[0]),
    )
    ax.legend()
    ax.set_title(title, fontsize=title_fontsize)
    ax.set_xlabel("Deciles", fontsize=text_fontsize)
    ax.set_ylabel("% Resonders", fontsize=text_fontsize)
    ax.grid(True)
    return ax


@_preprocess._preprocess_data(
    replace_names=["y_true", "y_score"]
    # label_namer="y",  # for label params
)
@validate_plotting_kwargs_decorator
@save_plot_decorator
@_docstring.interpd
def report(
    ## default params
    y_true,
    y_score,
    *,
    pos_label=None,  # for y_true
    class_index=1,  # for y_score
    # class_names=None,
    feature_infos=True,
    digits=3,
    ## plotting params
    title_fontsize="large",
    text_fontsize="medium",
    plot_style=None,
    # add docstr
    figsize=(10, 5),
    nrows=2,
    ncols=2,
    ## additional params
    **kwargs,
):
    """
    Generate a decile table and four plots.

    - ``Lift`` -> :func:`~scikitplot.decile.kds.plot_lift`
    - ``Lift@Decile`` -> :func:`~scikitplot.decile.kds.plot_lift_decile_wise`
    - ``Gain`` -> :func:`~scikitplot.decile.kds.plot_cumulative_gain`
    - ``KS`` -> :func:`~scikitplot.decile.kds.plot_ks_statistic`

    from labels and probabilities.

    Parameters
    ----------
    y_true : array-like, shape (n_samples,)
        Ground truth (correct) target values.

    y_score : array-like, shape (n_samples, n_classes)
        Prediction probabilities for each class returned by a classifier.

    class_index : int, optional, default=1
        Index of the class that the plot is about, in the sorted labels and in the
        columns of `y_score`. With two classes `pos_label` counts more.

    labels : bool, optional, default=True
        If True, prints a legend for the abbreviations of decile table column names.

        .. deprecated:: 0.3.9
            This parameter is deprecated and will be removed in version 0.5.0. Use
            ``feature_infos`` instead.

    feature_infos : bool, optional, default=True
        If True, prints a legend for the abbreviations of decile table column names.

        .. versionadded:: 0.3.9

    title_fontsize : str or int, optional, default='large'
        Font size for the plot title. Use e.g., "small", "medium", "large" or integer-values.

    text_fontsize : str or int, optional, default='medium'
        Font size for the text in the plot. Use e.g., "small", "medium", "large" or integer-values.

    digits : int, optional, default=3
        Number of digits for formatting output floating point values. Use e.g., 2 or 4.

        .. versionadded:: 0.3.9

    **kwargs : dict, optional
        Generic keyword arguments.

    Other Parameters
    ----------------
    %(_validate_plotting_kwargs_doc)s

    %(_save_plot_decorator_kwargs_doc)s

    Returns
    -------
    pandas.DataFrame
        The dataframe containing the decile table with the deciles and related information.

    See Also
    --------
    print_labels
        A legend for the abbreviations of decile table column names.
    decile_table
        Generates the Decile Table from labels and probabilities.
    plot_lift
        Generates the Decile based cumulative Lift Plot from labels and probabilities.
    plot_lift_decile_wise
        Generates the Decile-wise Lift Plot from labels and probabilities.
    plot_cumulative_gain
        Generates the cumulative Gain Plot from labels and probabilities.
    plot_ks_statistic
        Generates the Kolmogorov-Smirnov (KS) Statistic Plot from labels and probabilities.

    References
    ----------
    [1] https://github.com/tensorbored/kds/blob/master/kds/metrics.py#L382

    Examples
    --------
    .. plot::
      :include-source:
      :align: center
      :context: close-figs
      :alt: KDS Report

      >>> from sklearn.datasets import (
      ...     load_breast_cancer as data_2_classes,
      ... )
      >>> from sklearn.model_selection import train_test_split
      >>> from sklearn.tree import DecisionTreeClassifier
      ...
      >>> X, y = data_2_classes(return_X_y=True, as_frame=True)
      >>> X_train, X_test, y_train, y_test = train_test_split(
      ...     X, y, test_size=0.5, random_state=0
      ... )
      >>> clf = DecisionTreeClassifier(max_depth=1, random_state=0).fit(
      ...     X_train, y_train
      ... )
      >>> y_prob = clf.predict_proba(X_test)
      ...
      >>> import scikitplot.decile.kds as kds
      >>> dt = kds.report(
      >>>     y_test, y_prob, class_index=1
      >>> )
      >>> dt

    """
    # Convert input to numpy arrays for efficient processing
    dc = decile_table(
        y_true,
        y_score,
        pos_label=pos_label,
        class_index=class_index,
        digits=digits,
        feature_infos=feature_infos,
    )
    ##################################################################
    ## Plotting
    ##################################################################
    # Proceed with your plotting logic here, e.g.:
    fig, ax = kwargs.get("fig"), kwargs.get("ax")
    # Cumulative Lift Plot
    plot_lift(
        y_true,
        y_score,
        pos_label=pos_label,
        class_index=class_index,
        fig=fig,
        ax=ax[0][0],
        show_fig=False,
    )
    #  Decile-wise Lift Plot
    plot_lift_decile_wise(
        y_true,
        y_score,
        pos_label=pos_label,
        class_index=class_index,
        fig=fig,
        ax=ax[0][1],
        show_fig=False,
    )
    # Cumulative Gains Plot
    plot_cumulative_gain(
        y_true,
        y_score,
        pos_label=pos_label,
        class_index=class_index,
        fig=fig,
        ax=ax[1][0],
        show_fig=False,
    )
    # KS Statistic Plot
    plot_ks_statistic(
        y_true,
        y_score,
        pos_label=pos_label,
        class_index=class_index,
        fig=fig,
        ax=ax[1][1],
        show_fig=False,
    )
    fig.tight_layout()
    return dc


##############################################################################
# kds adapter — extended smoke tests
##############################################################################


# class TestKdsAdapterExtended(unittest.TestCase):
#     """
#     Extended smoke tests for the kds adapter module.

#     Notes
#     -----
#     The legacy ``kds`` adapter (``decile/kds/_kds.py``) has two pre-existing
#     incompatibilities with **pandas >= 3.0** that affect ``decile_table`` and
#     all functions that call it internally:

#     1. ``df["y_prob"] = y_score`` raises ``ValueError`` when ``y_score`` is a
#        2-D probability matrix — pandas 3.0 no longer allows assigning a 2-D
#        array to a single column slot.
#     2. ``groupby(...).apply(..., include_groups=False)`` changed its API in
#        pandas 3.0 such that the legacy signature raises ``TypeError``.

#     Tests that exercise these code paths are decorated with
#     ``@unittest.expectedFailure`` to:

#     - Keep them in the suite as tracked regressions (not silently skipped).
#     - Make it immediately obvious when the legacy module is fixed.
#     - Prevent false-green status in CI.

#     Tests that do NOT call ``decile_table`` (``print_labels``) pass normally.
#     """

#     @classmethod
#     def setUpClass(cls):
#         from scikitplot.decile.kds._kds import (
#             decile_table,
#             plot_cumulative_gain,
#             plot_ks_statistic,
#             plot_lift,
#             plot_lift_decile_wise,
#             print_labels,
#             report,
#         )
#         cls.decile_table = staticmethod(decile_table)
#         cls.plot_cumulative_gain = staticmethod(plot_cumulative_gain)
#         cls.plot_ks_statistic = staticmethod(plot_ks_statistic)
#         cls.plot_lift = staticmethod(plot_lift)
#         cls.plot_lift_decile_wise = staticmethod(plot_lift_decile_wise)
#         cls.print_labels = staticmethod(print_labels)
#         cls.report = staticmethod(report)

#         from sklearn.datasets import load_breast_cancer
#         X, y = load_breast_cancer(return_X_y=True)
#         rng = np.random.default_rng(0)
#         perm = rng.permutation(len(X))
#         X, y = X[perm], y[perm]

#         lr = LogisticRegression(max_iter=5000, random_state=0).fit(X, y)
#         cls.y = y
#         cls.probas_2d = lr.predict_proba(X)   # 2-D: shape (n, 2)
#         cls.probas_1d = cls.probas_2d[:, 1]   # 1-D: positive class scores

#     def tearDown(self):
#         plt.close("all")

#     # ------------------------------------------------------------------ #
#     # Tests that work: print_labels does not call decile_table             #
#     # ------------------------------------------------------------------ #

#     def test_print_labels_runs(self):
#         """print_labels() does not depend on decile_table and must pass."""
#         buf = io.StringIO()
#         with contextlib.redirect_stdout(buf):
#             self.print_labels()
#         self.assertGreater(len(buf.getvalue()), 0)

#     # ------------------------------------------------------------------ #
#     # Pre-existing pandas 3.x failures — tracked as expectedFailure       #
#     # ------------------------------------------------------------------ #

#     @unittest.expectedFailure
#     def test_decile_table_shape(self):
#         """
#         TRACKED BUG: decile_table fails under pandas >= 3.0.

#         ``df["y_prob"] = y_score`` raises ``ValueError`` when ``y_score`` is
#         2-D. Fix: pass only the positive-class column to ``decile_table``.
#         """
#         dt = self.decile_table(self.y, self.probas_1d, labels=True)
#         self.assertIsInstance(dt, pd.DataFrame)
#         self.assertGreater(len(dt), 0)

#     @unittest.expectedFailure
#     def test_decile_table_positive_index(self):
#         """TRACKED BUG: see test_decile_table_shape."""
#         dt = self.decile_table(self.y, self.probas_1d, labels=True)
#         self.assertGreaterEqual(int(dt.index.max()), 1)

#     @unittest.expectedFailure
#     def test_plot_lift_returns_axes(self):
#         """TRACKED BUG: plot_lift calls decile_table; fails on pandas >= 3.0."""
#         ax = self.plot_lift(self.y, self.probas_2d)
#         self.assertIsInstance(ax, plt.Axes)

#     @unittest.expectedFailure
#     def test_plot_lift_decile_wise_returns_axes(self):
#         """TRACKED BUG: plot_lift_decile_wise calls decile_table."""
#         ax = self.plot_lift_decile_wise(self.y, self.probas_1d)
#         self.assertIsInstance(ax, plt.Axes)

#     @unittest.expectedFailure
#     def test_plot_cumulative_gain_returns_axes(self):
#         """TRACKED BUG: plot_cumulative_gain calls decile_table."""
#         ax = self.plot_cumulative_gain(self.y, self.probas_1d)
#         self.assertIsInstance(ax, plt.Axes)

#     @unittest.expectedFailure
#     def test_plot_ks_statistic_binary(self):
#         """TRACKED BUG: plot_ks_statistic calls decile_table."""
#         ax = self.plot_ks_statistic(self.y, self.probas_1d)
#         self.assertIsInstance(ax, plt.Axes)

#     @unittest.expectedFailure
#     def test_plot_lift_with_ax(self):
#         """TRACKED BUG: plot_lift calls decile_table; fails on pandas >= 3.0."""
#         _, ax = plt.subplots()
#         result = self.plot_lift(self.y, self.probas_2d, ax=ax)
#         self.assertIs(result, ax)

#     @unittest.expectedFailure
#     def test_plot_cumulative_gain_with_ax(self):
#         """TRACKED BUG: plot_cumulative_gain calls decile_table."""
#         _, ax = plt.subplots()
#         result = self.plot_cumulative_gain(self.y, self.probas_1d, ax=ax)
#         self.assertIs(result, ax)

#     @unittest.expectedFailure
#     def test_plot_ks_statistic_with_ax(self):
#         """TRACKED BUG: plot_ks_statistic calls decile_table."""
#         _, ax = plt.subplots()
#         result = self.plot_ks_statistic(self.y, self.probas_1d, ax=ax)
#         self.assertIs(result, ax)

#     @unittest.expectedFailure
#     def test_report_runs_without_error(self):
#         """TRACKED BUG: report() calls decile_table; fails on pandas >= 3.0."""
#         buf = io.StringIO()
#         with contextlib.redirect_stdout(buf):
#             self.report(self.y, self.probas_1d)

#     @unittest.expectedFailure
#     def test_plot_lift_array_like(self):
#         """TRACKED BUG: plot_lift calls decile_table via array-like input."""
#         ax = self.plot_lift([0, 1], [[0.8, 0.2], [0.2, 0.8]])
#         self.assertIsInstance(ax, plt.Axes)

#     @unittest.expectedFailure
#     def test_plot_cumulative_gain_array_like(self):
#         """TRACKED BUG: plot_cumulative_gain calls decile_table."""
#         ax = self.plot_cumulative_gain([0, 1], [0.2, 0.8])
#         self.assertIsInstance(ax, plt.Axes)
