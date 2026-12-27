"""
The :mod:`~scikitplot.metrics` module includes plots for machine learning
evaluation metrics e.g. confusion matrix, silhouette scores, etc.

The Scikit-plots Functional API

This package/module is designed to be compatible with both Python 2 and Python 3.
The imports below ensure consistent behavior across different Python versions by
enforcing Python 3-like behavior in Python 2.
"""

# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

# code that needs to be compatible with both Python 2 and Python 3

# pylint: disable=import-error
# pylint: disable=broad-exception-caught

import numpy as np  # type: ignore[reportMissingImports]

# import matplotlib as mpl  # type: ignore[reportMissingModuleSource]
import matplotlib.pyplot as plt  # type: ignore[reportMissingModuleSource]

# Sigmoid and Softmax functions
from sklearn.metrics import auc, roc_curve
from sklearn.preprocessing import label_binarize
from sklearn.utils import deprecated

from ..._utils.validation import (
    validate_plotting_kwargs_decorator,
    validate_shapes_decorator,
    validate_y_probas_bounds_decorator,
    validate_y_probas_decorator,
    validate_y_true_decorator,
)
from ....utils._matplotlib import save_plot_decorator
from ...._docstrings import _docstring
from ._curve_names import curve_names_decorator
from ._roc_interval import area_text, draw_band, roc_interval, warn_about

## Define __all__ to specify the public interface of the module,
# not required default all above func
__all__ = ["plot_roc", "plot_roc_curve"]


@deprecated(
    "This will be removed in v0.5.0. Please use scikitplot.metrics.plot_roc instead."
)
def plot_roc_curve(
    y_true,
    y_probas,
    title="ROC Curves",
    curves=("micro", "macro", "each_class"),
    ax=None,
    figsize=None,
    cmap="nipy_spectral",
    title_fontsize="large",
    text_fontsize="medium",
):
    """
    Generates the ROC curves from labels and predicted scores/probabilities

    Args:
        y_true (array-like, shape (n_samples)):
            Ground truth (correct) target values.

        y_probas (array-like, shape (n_samples, n_classes)):
            Prediction probabilities for each class returned by a classifier.

        title (string, optional): Title of the generated plot. Defaults to
            "ROC Curves".

        curves (array-like): A listing of which curves should be plotted on the
            resulting plot. Defaults to `("micro", "macro", "each_class")`
            i.e. "micro" for micro-averaged curve, "macro" for macro-averaged
            curve

        ax (:class:`matplotlib.axes.Axes`, optional): The axes upon which to
            plot the curve. If None, the plot is drawn on a new set of axes.

        figsize (2-tuple, optional): Tuple denoting figure size of the plot
            e.g. (6, 6). Defaults to ``None``.

        cmap (string or :class:`matplotlib.colors.Colormap` instance, optional):
            Colormap used for plotting the projection. View Matplotlib Colormap
            documentation for available options.
            https://matplotlib.org/users/colormaps.html

        title_fontsize (string or int, optional): Matplotlib-style fontsizes.
            Use e.g. "small", "medium", "large" or integer-values. Defaults to
            "large".

        text_fontsize (string or int, optional): Matplotlib-style fontsizes.
            Use e.g. "small", "medium", "large" or integer-values. Defaults to
            "medium".

    Returns:
        ax (:class:`matplotlib.axes.Axes`): The axes on which the plot was
            drawn.

    Example:
        >>> import scikitplot as skplt
        >>> nb = GaussianNB()
        >>> nb = nb.fit(X_train, y_train)
        >>> y_probas = nb.predict_proba(X_test)
        >>> skplt.metrics.plot_roc_curve(y_test, y_probas)

        .. image:: /_static/examples/plot_roc_curve.png
           :align: center
           :alt: ROC Curves

    """
    y_true = np.array(y_true)
    y_probas = np.array(y_probas)

    if "micro" not in curves and "macro" not in curves and "each_class" not in curves:
        raise ValueError(
            "Invalid argument for curves as it "
            'only takes "micro", "macro", or "each_class"'
        )

    classes = np.unique(y_true)
    probas = y_probas

    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    for i in range(len(classes)):
        fpr[i], tpr[i], _ = roc_curve(y_true, probas[:, i], pos_label=classes[i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # Compute micro-average ROC curve and ROC area
    micro_key = "micro"
    i = 0
    while micro_key in fpr:
        i += 1
        micro_key += str(i)

    y_true = label_binarize(y_true, classes=classes)
    if len(classes) == 2:
        y_true = np.hstack((1 - y_true, y_true))

    fpr[micro_key], tpr[micro_key], _ = roc_curve(y_true.ravel(), probas.ravel())
    roc_auc[micro_key] = auc(fpr[micro_key], tpr[micro_key])

    # Compute macro-average ROC curve and ROC area

    # First aggregate all false positive rates
    all_fpr = np.unique(np.concatenate([fpr[x] for x in range(len(classes))]))

    # Then interpolate all ROC curves at this points
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(len(classes)):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])

    # Finally average it and compute AUC
    mean_tpr /= len(classes)

    macro_key = "macro"
    i = 0
    while macro_key in fpr:
        i += 1
        macro_key += str(i)
    fpr[macro_key] = all_fpr
    tpr[macro_key] = mean_tpr
    roc_auc[macro_key] = auc(fpr[macro_key], tpr[macro_key])

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize)

    ax.set_title(title, fontsize=title_fontsize)

    if "each_class" in curves:
        for i in range(len(classes)):
            color = plt.get_cmap(cmap)(float(i) / len(classes))
            ax.plot(
                fpr[i],
                tpr[i],
                lw=2,
                color=color,
                label=f"ROC curve of class {classes[i]} (area = {roc_auc[i]:0.2f})",
            )

    if "micro" in curves:
        ax.plot(
            fpr[micro_key],
            tpr[micro_key],
            label=f"micro-average ROC curve (area = {roc_auc[micro_key]:0.2f})",
            color="deeppink",
            linestyle=":",
            linewidth=4,
        )

    if "macro" in curves:
        ax.plot(
            fpr[macro_key],
            tpr[macro_key],
            label=f"macro-average ROC curve (area = {roc_auc[macro_key]:0.2f})",
            color="navy",
            linestyle=":",
            linewidth=4,
        )

    ax.plot([0, 1], [0, 1], "k--", lw=2)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=text_fontsize)
    ax.set_ylabel("True Positive Rate", fontsize=text_fontsize)
    ax.tick_params(labelsize=text_fontsize)

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="lower right", fontsize=text_fontsize)
    return ax


@validate_plotting_kwargs_decorator
@validate_shapes_decorator
@curve_names_decorator
@validate_y_true_decorator
@validate_y_probas_decorator
@validate_y_probas_bounds_decorator
@save_plot_decorator
@_docstring.interpd
def plot_roc(
    ## default params
    y_true,
    y_probas,
    *,
    # pos_label=None,  # for binary y_true
    class_index=None,  # for multi-class y_probas
    class_names=None,
    multi_class=None,
    to_plot_class_index=None,
    ## plotting params
    title="ROC AUC Curves",
    title_fontsize="large",
    text_fontsize="medium",
    cmap=None,
    show_labels=True,
    digits=4,
    plot_micro=True,
    plot_macro=False,
    ## uncertainty params
    ci=None,
    n_boot=1000,
    seed=0,
    groups=None,
    ## additional params
    **kwargs,
):
    """
    Generates the ROC AUC curves from labels and predicted scores/probabilities.

    ROC (Receiver Operating Characteristic) curve plots the true positive rate
    against the false positive rate at various threshold settings. The AUC (Area Under
    the Curve) represents the degree of separability achieved by the classifier. This
    function supports both binary and multiclass classification tasks.

    Parameters
    ----------
    y_true : array-like, shape (n_samples,)
        Ground truth (correct) target values.

    y_probas : array-like, shape (n_samples,) or (n_samples, n_classes)
        Predicted probabilities for each class or only target class probabilities.
        If 1D, it is treated as probabilities for the positive class in binary
        or multiclass classification with the ``class_index``.

    class_names : list of str, optional, default=None
        One name for each class, in the order of the columns of `y_probas`.
        If None, the legend shows the labels of `y_true`, or the numbers of the
        columns when `y_true` is a table of zeros and ones or lacks a class.
        With ``class_index`` the other curve is called "Not NAME".

    multi_class : {'ovr', 'multinomial', None}, optional, default=None
        Strategy for handling multiclass classification:
            - 'ovr': One-vs-Rest, plotting binary problems for each class.
            - 'multinomial' or None: Multinomial plot for the entire probability distribution.

    class_index : int, optional, default=1
        Index of the class of interest for multi-class classification.
        Ignored for binary classification.

    to_plot_class_index : list-like, optional, default=None
        Specific classes to plot. If a given class does not exist, it will be ignored.
        If None, all classes are plotted.

    title : str, optional, default='ROC AUC Curves'
        Title of the generated plot.

    title_fontsize : str or int, optional, default='large'
        Font size for the plot title.

    text_fontsize : str or int, optional, default='medium'
        Font size for the text in the plot.

    cmap : None, str or matplotlib.colors.Colormap, optional, default=None
        Colormap used for plotting.
        Options include 'viridis', 'PiYG', 'plasma', 'inferno', 'nipy_spectral', etc.
        See Matplotlib Colormap documentation for available choices.

        - https://matplotlib.org/stable/users/explain/colors/index.html
        - plt.colormaps()
        - plt.get_cmap()  # None == 'viridis'

    show_labels : bool, optional, default=True
        Whether to display the legend labels.

    digits : int, optional, default=3
        Number of digits for formatting ROC AUC values in the plot.

        .. versionadded:: 0.3.9

    plot_micro : bool, optional, default=False
        Whether to plot the micro-average ROC AUC curve.

    plot_macro : bool, optional, default=False
        Whether to plot the macro-average ROC AUC curve.

    ci : float, optional, default=None
        Level of the confidence interval, such as 0.95. Each curve gets a pale
        band, and the legend shows the interval of its area:
        ``0.84 (0.71 to 0.95)``. If None, there is neither.

        .. versionadded:: 0.5.0

    n_boot : int, optional, default=1000
        How often the rows are drawn again for the interval.

        .. versionadded:: 0.5.0

    seed : int, optional, default=0
        Seed of these draws. The same seed gives the same interval.

        .. versionadded:: 0.5.0

    groups : array-like, shape (n_samples,), optional, default=None
        What each row belongs to, such as the patient of a photo or the document
        of a question. Whole groups are drawn then. Without it the interval is
        too narrow when rows belong together. Needs `ci`.

        .. versionadded:: 0.5.0

    **kwargs: dict
        Generic keyword arguments.

    Other Parameters
    ----------------
    %(_validate_plotting_kwargs_doc)s

    %(_save_plot_decorator_kwargs_doc)s

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the plotted ROC AUC curves.

    Raises
    ------
    TypeError, ValueError
        If an input is wrong, if `groups` is given without `ci`, or if `ci` is
        given with ``class_index=0`` and there are two classes.

    Warns
    -----
    UserWarning
        With `ci`: if a class has fewer than 10 rows or groups, if an interval has
        no width, or if a class was missing in some draws.

    See Also
    --------
    scikitplot.stats.delong_test : Whether two models differ in ROC AUC.
    scikitplot.stats.bootstrap_interval : The interval of any other metric.

    Notes
    -----
    **User notes.** With `ci` the rows are drawn again `n_boot` times, inside of
    each class, so that no class is ever missing. The size of each class is taken
    as it is. Whole `groups` are drawn inside of each class too, if no group has
    rows of two classes. Else a class can be missing in a draw. Such draws are
    left out, and a warning says how many.

    The band says for each point where the curve may lie there. It does not say
    that the whole curve lies inside of it.

    Two bands that overlap do not say that two models are equally good: both
    models have the same rows. Use :func:`~scikitplot.stats.delong_test` for that.

    The band knows chance only. Test data that do not look like the real world
    give a narrow band around a wrong curve.

    For a clear picture of several classes, choose some of them with
    ``to_plot_class_index`` and set ``plot_micro=False``.

    The implementation is specific to binary classification. For multiclass problems,
    the 'ovr' or 'multinomial' strategies can be used. When ``multi_class='ovr'``,
    the plot focuses on the specified class (``class_index``).


    .. dropdown:: References

      * `"scikit-learn plot_roc"
        <https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html#>`_.

    Examples
    --------
    .. plot::
      :include-source:
      :align: center
      :context: close-figs
      :alt: ROC AUC Curves

      >>> from sklearn.datasets import load_digits as data_10_classes
      >>> from sklearn.model_selection import train_test_split
      >>> from sklearn.naive_bayes import GaussianNB
      >>> import scikitplot as skplt
      >>> X, y = data_10_classes(return_X_y=True, as_frame=False)
      >>> X_train, X_val, y_train, y_val = train_test_split(
      ...     X, y, test_size=0.5, random_state=0
      ... )
      >>> model = GaussianNB()
      >>> model.fit(X_train, y_train)
      >>> y_probas = model.predict_proba(X_val)
      >>> skplt.metrics.plot_roc(
      >>>     y_val, y_probas,
      >>> );

    How sure are the curves of two of the classes?

    .. plot::
      :include-source:
      :align: center
      :context: close-figs
      :alt: ROC AUC Curves of two classes, each with a pale band

      >>> ax = skplt.metrics.plot_roc(
      ...     y_val,
      ...     y_probas,
      ...     ci=0.95,
      ...     to_plot_class_index=[1, 8],
      ...     plot_micro=False,
      ...     digits=3,
      ... )

    """
    if groups is not None and ci is None:
        raise ValueError(
            "groups says which rows are drawn together for the interval, so it needs "
            "ci too, such as ci=0.95."
        )
    # Goes with upcoming_changes/scikitplot/api/
    # first-class-of-two-is-drawn-upside-down.md: repair that, remove this.
    if ci is not None and class_index == 0 and not class_names[0].startswith("Not "):
        raise ValueError(
            "with two classes, class_index=0 can draw the curves upside down, and an "
            "interval would make a wrong curve look sure. Leave class_index out: both "
            "classes are drawn then. to_plot_class_index=[0] chooses the first."
        )
    ##################################################################
    ## Preprocessing
    ##################################################################
    # Proceed with your preprocess logic here
    # Convert input to numpy arrays for efficient processing
    # equalize ndim for y_true and y_probas 2D
    if y_true.ndim == 1:
        # Binarize the true labels only
        # NumPy slicing using None (or np.newaxis) to add a new axis, slice(None)
        y_true = y_true[:, None]  # or y_true.reshape(-1, 1)
        y_true = np.column_stack([1 - y_true, y_true])

    # y_probas should be 2D (n_samples, n_classes) or 1D (n_samples,)
    if y_probas.ndim == 1:
        # If binary classification with probabilities for positive class only
        # Convert to 2D by stacking prob for negative class as 1 - prob
        # NumPy slicing using None (or np.newaxis) to add a new axis, slice(None)
        # y_probas = y_probas[:, None]  # or y_true.reshape(-1, 1)
        y_probas = np.column_stack([1 - y_probas, y_probas])

    if y_true.shape != y_probas.shape:
        raise ValueError(
            f"Shape mismatch `y_true` shape {y_true.shape}, "
            f"`y_probas` shape {y_probas.shape}"
        )

    # Get unique classes and filter the ones to plot
    classes = np.arange(y_true.shape[1])
    to_plot_class_index = (
        classes if to_plot_class_index is None else to_plot_class_index
    )
    to_plot_class_index = (
        [to_plot_class_index]
        if isinstance(to_plot_class_index, int)
        else to_plot_class_index
    )
    indices_to_plot = np.isin(element=classes, test_elements=to_plot_class_index)

    ##################################################################
    ## Plotting
    ##################################################################
    # fig, ax = validate_plotting_kwargs(
    #     ax=ax, fig=fig, figsize=figsize, subplot_position=111
    # )
    # Proceed with your plotting logic here
    fig, ax = kwargs.get("fig"), kwargs.get("ax")
    # Initialize dictionaries to store
    fpr_dict, tpr_dict = {}, {}
    roc_auc_dict = {}
    line_kwargs = {}
    intervals = []

    def interval_of(name, columns):
        """Return the interval of a curve, and remember it for the warnings."""
        if ci is None:
            return None
        interval = roc_interval(
            y_true, y_probas, columns, ci=ci, n_boot=n_boot, seed=seed, groups=groups
        )
        intervals.append((name, interval))
        return interval

    # Loop for all classes to get different class
    for i, to_plot in enumerate(indices_to_plot):
        fpr_dict[i], tpr_dict[i], _ = roc_curve(
            y_true[:, i],
            y_probas[:, i],
            # pos_label=classes[i]
        )
        roc_auc_dict[i] = auc(fpr_dict[i], tpr_dict[i])
        # to plot
        if to_plot:
            color = plt.get_cmap(cmap)(float(i) / len(classes))
            interval = interval_of(class_names[i], [i])
            draw_band(ax, interval, color)
            # to plot
            ax.plot(
                fpr_dict[i],
                tpr_dict[i],
                # fmt = '[marker][line][color]'
                # marker='o',
                ls="-",
                color=color,
                lw=2,
                label=class_names[i] + area_text(roc_auc_dict[i], digits, interval),
            )

    # Whether or to plot macro or micro
    if plot_micro:
        fpr, tpr, _ = roc_curve(y_true.ravel(), y_probas.ravel())
        roc_auc = auc(fpr, tpr)
        interval = interval_of("micro-average", [slice(None)])
        draw_band(ax, interval, "deeppink")
        # to plot
        ax.plot(
            fpr,
            tpr,
            # fmt = '[marker][line][color]'
            # marker='o',
            ls=":",
            color="deeppink",
            lw=3,
            label="micro-average" + area_text(roc_auc, digits, interval),
        )

    if plot_macro:
        # Compute macro-average ROC curve and ROC area
        # First aggregate all false positive rates
        all_fpr = np.unique(np.concatenate([fpr_dict[i] for i in range(len(classes))]))
        # Then interpolate all ROC curves at this points
        mean_tpr = np.zeros_like(all_fpr)
        for i in range(len(classes)):
            mean_tpr += np.interp(all_fpr, fpr_dict[i], tpr_dict[i])

        # Finally average it and compute AUC
        mean_tpr /= len(classes)
        roc_auc = auc(all_fpr, mean_tpr)
        interval = interval_of("macro-average", list(range(len(classes))))
        draw_band(ax, interval, "navy")
        # to plot
        ax.plot(
            all_fpr,
            mean_tpr,
            # fmt = '[marker][line][color]'
            # marker='o',
            ls=":",
            color="navy",
            lw=3,
            label="macro-average" + area_text(roc_auc, digits, interval),
        )

    # Plot the baseline, label='Baseline'
    ax.plot([0, 1], [0, 1], ls="--", lw=1, c="gray", label="Chance level (AUC = 0.5)")

    # Set title, labels, and formatting
    ax.set_title(title, fontsize=title_fontsize)
    ax.set_xlabel("False Positive Rate", fontsize=text_fontsize)
    ax.set_ylabel("True Positive Rate", fontsize=text_fontsize)
    ax.tick_params(labelsize=text_fontsize)

    ax.set_xlim([-0.035, 1.00])
    ax.set_ylim([-0.000, 1.05])

    # Define the desired number of ticks
    # num_ticks = 10

    ## Set x-axis ticks and labels
    ## ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator( (ax.get_xlim()[1] / 10) ))
    # ax.xaxis.set_major_locator( mpl.ticker.MaxNLocator(nbins=num_ticks, integer=False) )
    # ax.xaxis.set_major_formatter( mpl.ticker.FormatStrFormatter('%.1f') )
    # ax.yaxis.set_major_locator( mpl.ticker.MaxNLocator(nbins=num_ticks, integer=False) )
    # ax.yaxis.set_major_formatter( mpl.ticker.FormatStrFormatter('%.1f') )

    # Enable grid and display legend
    ax.grid(True)
    if show_labels:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(
                loc="lower right",
                fontsize=text_fontsize,
                title="ROC AUC"
                + (" One-vs-Rest (OVR)" if multi_class == "ovr" else "")
                + ("" if ci is None else f", {100 * ci:g}% interval"),
                alignment="left",
            )

    warn_about(intervals, n_boot=n_boot, grouped=groups is not None)

    # equalize the scales
    # plt.axis('equal')
    # ax.set_aspect(aspect='equal', adjustable='box')
    # plt.tight_layout()
    return ax
