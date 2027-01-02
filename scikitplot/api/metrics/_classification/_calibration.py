# code that needs to be compatible with both Python 2 and Python 3

# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

# pylint: disable=import-error
# pylint: disable=broad-exception-caught

"""
The :mod:`~scikitplot.metrics` module includes plots for machine learning
evaluation metrics e.g. confusion matrix, silhouette scores, etc.

The Scikit-plots Functional API

This package/module is designed to be compatible with both Python 2 and Python 3.
The imports below ensure consistent behavior across different Python versions by
enforcing Python 3-like behavior in Python 2.
"""

from collections.abc import KeysView, Set, ValuesView

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from sklearn.calibration import calibration_curve

from ...._docstrings import _docstring
from ..._utils.validation import validate_inputs, validate_plotting_kwargs_decorator
from ....utils._matplotlib import save_plot_decorator
from ._curve_names import curve_names

## Define __all__ to specify the public interface of the module,
# not required default all above func
__all__ = [
    "plot_calibration",
]

ListLike = (list, tuple, set, KeysView, ValuesView, np.ndarray)


def _class_columns(y_true, y_probas, pos_label, class_index, class_names):
    """
    Bring the labels, the scores and the names of one model into the same order.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,) or (n_samples, n_classes)
        The labels as the user gave them. A table has zeros and ones.
    y_probas : array-like of shape (n_samples,) or (n_samples, n_classes)
        The scores of one model as the user gave them.
    pos_label : scalar or None
        The class of interest, when there are two.
    class_index : int or None
        The class of interest, when there are more than two.
    class_names : iterable or None
        One name for each class, in the order of the columns.

    Returns
    -------
    is_class : numpy.ndarray of shape (n_samples, n_curves)
        For each curve, which rows belong to its class.
    scores : numpy.ndarray of shape (n_samples, n_curves)
        For each curve, the probability of its class.
    names : list of str
        For each curve, its name in the legend.

    Raises
    ------
    ValueError
        If the number of classes and the number of columns do not fit.

    Notes
    -----
    **Developer notes.** The class is chosen here for all three together.
    `validate_inputs` moves the labels with `pos_label` and the scores with
    `class_index`, so one option alone would compare two different classes.
    Every result has the columns in the order of the labels, or "the others" and
    "the class" when one class was asked for.

    Examples
    --------
    >>> is_class, scores, names = _class_columns(
    ...     ["no", "yes", "no"], [[0.9, 0.1], [0.2, 0.8], [0.7, 0.3]], "no", None, None
    ... )
    >>> names
    ['Class yes', 'Class no']
    >>> is_class[:, 1].tolist(), scores[:, 1].tolist()
    ([1, 0, 1], [0.9, 0.2, 0.7])
    """
    y_true, y_probas = (
        # One column in a table is the same as a plain list
        values[:, 0] if values.ndim == 2 and values.shape[1] == 1 else values
        for values in (np.asanyarray(y_true), np.asanyarray(y_probas))
    )
    is_table = y_true.ndim == 2
    labels = np.unique(y_true)
    classes = y_true.shape[1] if is_table else len(labels)
    two_classes = classes == 2
    if class_index is not None and not 0 <= class_index < classes:
        raise ValueError(
            f"class_index {class_index} out of bounds for `y_true`. "
            f"It must be between 0 and {classes - 1}."
        )
    if is_table or not two_classes:
        pos_label = None
    if two_classes:
        if class_index == 0 and y_probas.ndim == 1 and pos_label is None:
            # Ignored like 1, it would compare this column with the other class
            raise ValueError(
                "One column of scores belongs to the second of two classes, and "
                "`class_index=0` is the first one. Give both columns"
                + ("." if is_table else f", or say `pos_label={labels.tolist()[0]!r}`.")
            )
        class_index = None

    enough = two_classes or class_index is not None
    if is_table and y_probas.ndim == 1 and enough:
        # One column of scores needs one column of labels
        is_class = y_true[:, 1 if class_index is None else class_index]
    else:
        is_class = y_true
    is_class, scores = validate_inputs(
        is_class, y_probas, pos_label=pos_label, class_index=class_index
    )
    # Before one column is taken out: nobody can tell which class a table lacks
    given = 1 if y_probas.ndim == 1 else y_probas.shape[1]
    if given != classes and not (given == 1 and enough):
        found = ", ".join(map(str, labels[:10])) + ", ..." * (classes > 10)
        raise ValueError(
            f"`y_true` has {classes} classes ({found}) and the scores of a model have "
            f"{given} column{'s' * (given != 1)}. Give one column for each class. Or "
            "give one column, and "
            + (
                "the label of its class as `pos_label`."
                if two_classes
                else "as `class_index` the place of its class in this list, from 0."
            )
        )
    if is_class.ndim == 2 and class_index is not None:
        is_class = is_class[:, class_index]
    # The names belong to the classes of `y_true`, in every form of the scores: one
    # name too much would move the others to the curve of another class.
    names = curve_names(y_true, np.empty((0, classes)), class_names, class_index)
    # One column is the class of interest. The other curve is the rest.
    if is_class.ndim == 1:
        is_class = np.column_stack([1 - is_class, is_class])
    if scores.ndim == 1:
        scores = np.column_stack([1 - scores, scores])
    if pos_label is not None and pos_label == labels[0]:
        names = names[::-1]
        if given > 1:
            scores = scores[:, ::-1]
    return is_class, scores, names


@validate_plotting_kwargs_decorator
@save_plot_decorator
@_docstring.interpd
def plot_calibration(
    ## default params
    y_true,
    y_probas_list,
    *,
    pos_label=None,  # for binary y_true
    class_index=None,  # for multi-class y_probas
    class_names=None,
    to_plot_class_index=1,
    estimator_names=None,
    n_bins=10,
    strategy="uniform",
    ## plotting params
    title="Calibration Curves (Reliability Diagrams)",
    title_fontsize="large",
    text_fontsize="medium",
    cmap="inferno",
    ## additional params
    **kwargs,
):
    """
    Plot calibration curves for a set of classifier probability estimates.

    This function plots calibration curves, also known as reliability curves,
    which are useful to assess the calibration of probabilistic models.
    For a well-calibrated model, the predicted probability should match the
    observed frequency of the positive class.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground truth (correct) target values.

    y_probas_list : list of array-like, shape (n_samples, n_classes) or (n_samples,)
        A list containing the outputs of classifiers' `predict_proba` or
        `decision_function` methods. One column alone belongs to the class of
        interest: the second of two, `pos_label` or `class_index`.

    pos_label : scalar or None, optional, default=None
        The class of interest when there are two. If None, it is the second one.
        Ignored for more classes, and for a table of labels.

    n_bins : int, optional, default=10
        Number of bins to use in the calibration curve. A higher number requires
        more data to produce reliable results.

    strategy : str, optional, default='uniform'
        Strategy used to define the widths of the bins:

        - 'uniform': Bins have identical widths.
        - 'quantile': Bins have the same number of samples and depend on `y_probas_list`.

        .. versionadded:: 0.3.9

    estimator_names : list of str or None, optional, default=None
        A list of classifier names corresponding to the probability estimates in
        `y_probas_list`. If None, the names will be generated automatically as
        "Classifier 1", "Classifier 2", etc.

    class_names : list of str or None, optional, default=None
        One name for each class of `y_true`, in the order of its sorted labels or
        of its columns. If None, the legend shows the labels of `y_true`, or the
        numbers of the columns when `y_true` is a table of zeros and ones.

    class_index : int or None, optional, default=None
        The class that is compared with all others, for more than two classes.
        It is the place of the class in the sorted labels of `y_true`.
        Then the plot has two curves: 0 is "Not NAME" and 1 is "Class NAME".
        Ignored for two classes: both curves are there already. Only 0 together
        with one column of scores is an error: use `pos_label` for that class.

    to_plot_class_index : int, list-like, optional, default=1
        The numbers of the curves to plot, in the order of the classes. With
        `pos_label` or `class_index`, 1 is that class and 0 is the rest.
        A number that does not exist is ignored when another one does.
        If None, all curves are plotted.

    title : str, optional, default='Calibration plots (Reliability Curves)'
        Title of the generated plot.

    title_fontsize : str or int, optional, default='large'
        Font size of the plot title. Accepts Matplotlib-style sizes like "small",
        "medium", "large", or an integer.

    text_fontsize : str or int, optional, default='medium'
        Font size of the plot text (axis labels). Accepts Matplotlib-style sizes
        like "small", "medium", "large", or an integer.

    cmap : None, str or matplotlib.colors.Colormap, optional, default=None
        Colormap used for plotting.
        Options include 'viridis', 'PiYG', 'plasma', 'inferno', 'nipy_spectral', etc.
        See Matplotlib Colormap documentation for available choices.

        - https://matplotlib.org/stable/users/explain/colors/index.html
        - plt.colormaps()
        - plt.get_cmap()  # None == 'viridis'

    **kwargs: dict
        Generic keyword arguments.

    Other Parameters
    ----------------
    %(_validate_plotting_kwargs_doc)s

    %(_save_plot_decorator_kwargs_doc)s

    Returns
    -------
    ax : matplotlib.axes.Axes
        The axes on which the plot was drawn.

    Raises
    ------
    ValueError
        If the classes of `y_true` do not fit the columns of a model, the number of
        `class_names` or `class_index`, if `to_plot_class_index` names no curve, or
        if there is no model.

    Notes
    -----
    - The calibration curve is plotted for the class specified by `to_plot_class_index`.
    - This function currently supports binary and multiclass classification.


    .. dropdown:: References

      * `"scikit-learn calibration_curve"
        <https://scikit-learn.org/stable/modules/generated/sklearn.calibration.calibration_curve.html#>`_.

    Examples
    --------
    .. plot::
      :include-source:
      :align: center
      :context: close-figs
      :alt: Calibration Curves

      >>> from sklearn.datasets import make_classification
      >>> from sklearn.model_selection import train_test_split
      >>> from sklearn.linear_model import LogisticRegression
      >>> from sklearn.naive_bayes import GaussianNB
      >>> from sklearn.svm import LinearSVC
      >>> from sklearn.calibration import CalibratedClassifierCV
      >>> from sklearn.ensemble import RandomForestClassifier
      >>> from sklearn.model_selection import cross_val_predict
      >>> import numpy as np
      ...
      ... np.random.seed(0)
      >>> # importing pylab or pyplot
      >>> import matplotlib.pyplot as plt
      >>>
      >>> # Import scikit-plot
      >>> import scikitplot as skplt
      >>>
      >>> # Load the data
      >>> X, y = make_classification(
      >>>     n_samples=100000,
      >>>     n_features=20,
      >>>     n_informative=4,
      >>>     n_redundant=2,
      >>>     n_repeated=0,
      >>>     n_classes=3,
      >>>     n_clusters_per_class=2,
      >>>     random_state=0
      >>> )
      >>> X_train, y_train, X_val, y_val = (
      ...     X[:1000],
      ...     y[:1000],
      ...     X[1000:],
      ...     y[1000:],
      ... )
      >>>
      >>> # Create an instance of the LogisticRegression
      >>> lr_probas = (
      ...     LogisticRegression(max_iter=int(1e5), random_state=0)
      ...     .fit(X_train, y_train)
      ...     .predict_proba(X_val)
      ... )
      >>> nb_probas = GaussianNB().fit(X_train, y_train).predict_proba(X_val)
      >>> svc_scores = LinearSVC().fit(X_train, y_train).decision_function(X_val)
      >>> svc_isotonic = (
      ...     CalibratedClassifierCV(LinearSVC(), cv=2, method='isotonic')
      ...     .fit(X_train, y_train)
      ...     .predict_proba(X_val)
      ... )
      >>> svc_sigmoid = (
      ...     CalibratedClassifierCV(LinearSVC(), cv=2, method='sigmoid')
      ...     .fit(X_train, y_train)
      ...     .predict_proba(X_val)
      ... )
      >>> rf_probas = (
      ...     RandomForestClassifier(random_state=0)
      ...     .fit(X_train, y_train)
      ...     .predict_proba(X_val)
      ... )
      >>>
      >>> probas_dict = {
      >>>     LogisticRegression(): lr_probas,
      >>> # GaussianNB(): nb_probas,
      >>>     "LinearSVC() + MinMax": svc_scores,
      >>>     "LinearSVC() + Isotonic": svc_isotonic,
      >>>     "LinearSVC() + Sigmoid": svc_sigmoid,
      >>> # RandomForestClassifier(): rf_probas,
      >>> }
      >>> # Plot!
      >>> fig, ax = plt.subplots(figsize=(12, 6))
      >>> ax = skplt.metrics.plot_calibration(
      >>>     y_val,
      >>>     y_probas_list=probas_dict.values(),
      >>>     estimator_names=probas_dict.keys(),
      >>>     ax=ax,
      >>> );

    """
    ##################################################################
    ## Preprocessing
    ##################################################################
    # Proceed with your preprocess logic here
    # Handle the case where estimator_names are not provided
    if estimator_names is None:
        estimator_names = [f"Clf_{i + 1}" for i, _model in enumerate(y_probas_list)]

    if isinstance(estimator_names, ListLike) and isinstance(y_probas_list, ListLike):
        estimator_names = np.asanyarray(list(estimator_names), dtype=str)
        # Safely stack values from a list-like
        # y_probas_list = np.stack([np.asanyarray(v) for v in y_probas_list])
        # y_probas_list = np.asanyarray(list(map(np.asanyarray, y_probas_list)))
        y_probas_list = list(map(np.asanyarray, y_probas_list))

        # Check if the length of estimator_names matches y_probas_list
        if len(estimator_names) != len(y_probas_list):
            raise ValueError(
                f"Length of `estimator_names` ({len(estimator_names)}) does not match "
                f"length of `y_probas_list` ({len(y_probas_list)})."
            )
    else:
        raise ValueError(
            f"`estimator_names` type {type(estimator_names)} must be a None "
            f"or list of (str, model), `y_probas_list` type {type(y_probas_list)} "
            f"must be a list of probability arrays."
        )

    if not y_probas_list:
        raise ValueError("`y_probas_list` needs the scores of at least one model.")
    chosen = to_plot_class_index
    if isinstance(chosen, (Set, ValuesView)):
        # NumPy takes a set for one value
        chosen = list(chosen)

    # The points of every model come before the first line is drawn: a model that
    # does not fit leaves no half of a plot. Only the points are kept, not the tables.
    models = []
    for y_probas in y_probas_list:
        is_class, scores, names = _class_columns(
            y_true, y_probas, pos_label, class_index, class_names
        )
        curves = np.arange(len(names))
        if chosen is not None:
            curves = curves[np.isin(curves, chosen)]
        if not len(curves):
            raise ValueError(
                f"`to_plot_class_index` {to_plot_class_index!r} names no curve. "
                f"The curves of this plot are 0 to {len(names) - 1}."
            )
        models.append(
            [
                (
                    names[i],
                    *calibration_curve(
                        is_class[:, i], scores[:, i], n_bins=n_bins, strategy=strategy
                    ),
                )
                for i in curves
            ]
        )

    ##################################################################
    ## Plotting
    ##################################################################
    # fig, ax = validate_plotting_kwargs(
    #     ax=ax, fig=fig, figsize=figsize, subplot_position=111
    # )
    # Proceed with your plotting logic here
    _fig, ax = kwargs.get("fig"), kwargs.get("ax")

    # Loop through classes and classifiers
    for one_class in zip(*models):
        for j, (name, fraction_of_positives, mean_predicted_value) in enumerate(
            one_class
        ):
            ax.plot(
                mean_predicted_value,
                fraction_of_positives,
                marker="s",
                ls="-",
                color=plt.get_cmap(cmap)(float(j) / len(models)),
                lw=2,
                label=f"{name}, {estimator_names[j]}",
            )

    # Plot the diagonal line for reference
    ax.plot([0, 1], [0, 1], c="gray", ls=":", lw=2, label="Perfectly calibrated")

    # Set plot title, labels, and formatting
    ax.set_title(title, fontsize=title_fontsize)
    ax.set_xlabel("Mean predicted probability [0, 1]", fontsize=text_fontsize)
    ax.set_ylabel("Fraction of positives", fontsize=text_fontsize)
    ax.tick_params(labelsize=text_fontsize)

    ax.set_xlim([-0.035, 1.05])
    ax.set_ylim([-0.050, 1.05])

    # Define the desired number of ticks
    num_ticks = 10

    # Set x-axis ticks and labels
    # ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator( (ax.get_xlim()[1] / 10) ))
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=num_ticks, integer=False))
    ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.1f"))
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=num_ticks, integer=False))
    ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.1f"))

    # Enable grid and display legend
    ax.grid(True)
    handles, _labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="lower right", title="Classifier Model", alignment="left")
    return ax
