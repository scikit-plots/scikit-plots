# code that needs to be compatible with both Python 2 and Python 3

# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Utility Functions for Validation

This module provides utility functions designed to validate inputs and
parameters within the scikit-plots library. These functions assist in ensuring
that inputs conform to expected formats and constraints, and support various
data handling tasks. The utilities in this module are essential for robust
data validation and manipulation, enhancing the reliability and usability
of the library.

Functions and classes provided include (Development):

- Validation and type-checking utilities
- Functions for handling numpy arrays and NaN values
- Decorators for managing deprecated or positional arguments
- Utilities for inspecting function signatures

This module is part of the scikit-plots library and is intended for internal use
to facilitate the validation and processing of inputs.
"""

# +------------------+---------------------+--------------------------------------------+---------------------------------------------+
# | Function         | Copies Data?        | Preserves Subclasses (e.g., masked array)? | Primary Use Case                            |
# +==================+=====================+============================================+=============================================+
# | ``np.array``     | ✅ Yes             | ❌ No                                      | Always returns ``ndarray``; optionally      |
# |                  | (by default)        |                                            | copies input                                |
# +------------------+---------------------+--------------------------------------------+---------------------------------------------+
# | ``np.asarray``   | ❌ No (if already  | ❌ No                                      | Avoids unnecessary copy; returns base       |
# |                  | ``ndarray``)        |                                            | ``ndarray`` only                            |
# +------------------+---------------------+--------------------------------------------+---------------------------------------------+
# | ``np.asanyarray``| ❌ No (if already  | ✅ Yes                                     | Like ``asarray``, but preserves subclasses  |
# |                  | ``ndarray``)        |                                            | like ``np.matrix`` or ``np.ma.masked_array``|
# +------------------+---------------------+--------------------------------------------+---------------------------------------------+

from __future__ import annotations

import difflib
import functools
import importlib
import inspect
import logging
import sys
import warnings
from collections.abc import Sequence
from contextlib import nullcontext
from typing import TYPE_CHECKING

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import label_binarize

from ...exceptions import ScikitplotException
from ...utils._inspect import (
    _get_args_kwargs,
    _get_param_w_index,
    _resolve_args_and_kwargs,
)
from ...utils._path import get_path
from ..._docstrings import _docstring

if TYPE_CHECKING:
    from typing import (  # noqa: F401
        Callable,
        Optional,
        Type,
        Union,
    )

    # F = TypeVar("F", bound=Callable[..., any])

logger = logging.getLogger(__name__)

__all__ = [
    "validate_inputs",
    "validate_plotting_decorator",
    "validate_plotting_kwargs",
    "validate_plotting_kwargs_decorator",
    "validate_shapes",
    "validate_shapes_decorator",
    "validate_y_probas",
    "validate_y_probas_bounds",
    "validate_y_probas_bounds_decorator",
    "validate_y_probas_decorator",
    "validate_y_true",
    "validate_y_true_decorator",
]

######################################################################
## _get_style_context
######################################################################


def _get_style_context(plot_style=None):
    plot_style = None if isinstance(plot_style, int) else plot_style
    if plot_style is None:
        return nullcontext()
    if not isinstance(plot_style, (str, list, tuple)):
        raise TypeError(
            f"`plot_style` must be a str or list of styles, not {type(plot_style).__name__}"
        )
    return plt.style.context(plot_style)


######################################################################
## validate_plotting_decorator
######################################################################


# The decorator function
# Applying the decorator using @ syntax
def validate_plotting_decorator(func):
    """
    A decorator to validate if required plotting libraries are installed.

    This decorator checks for the presence of the `matplotlib.pyplot` module
    before executing the decorated function. If the module is not found,
    an ImportError is raised.

    .. versionadded:: 0.3.9

    Parameters
    ----------
    func : callable
        The function to be decorated.

    Returns
    -------
    callable
        The wrapped function that checks for library availability.

    Raises
    ------
    ImportError
        If `matplotlib` is not installed.
    """

    # The wrapper function (adds behavior around `func`)
    # Preserves the original function's metadata
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        # Check if matplotlib is installed
        if importlib.util.find_spec("matplotlib.pyplot") is None:
            logger.error("Matplotlib is required for plotting.")
            raise ScikitplotException("Matplotlib is required for plotting.")
        # Continue with the original function
        return func(*args, **kwargs)

    return wrapper


######################################################################
## validate_plotting_kwargs_decorator
######################################################################

# The docstrings here must be generic enough to apply to all relevant methods.
_docstring.interpd.register(_validate_plotting_kwargs_doc="""\
ax : matplotlib.axes.Axes, optional, default=None
    The axis to plot the figure on. If None is passed in the current axes
    will be used (or generated if required).

    .. versionadded:: 0.4.0
fig : matplotlib.pyplot.figure, optional, default: None
    The figure to plot the Visualizer on. If None is passed in the current
    plot will be used (or generated if required).

    .. versionadded:: 0.4.0
figsize : tuple, optional, default=None
    Width, height in inches.
    Tuple denoting figure size of the plot e.g. (12, 5)

    .. versionadded:: 0.4.0
nrows : int, optional, default=1
    Number of rows in the subplot grid.

    .. versionadded:: 0.4.0
ncols : int, optional, default=1
    Number of columns in the subplot grid.

    .. versionadded:: 0.4.0
plot_style : str, optional, default=None
    Check available styles with "plt.style.available". Examples include:
    ['ggplot', 'seaborn', 'bmh', 'classic', 'dark_background', 'fivethirtyeight',
    'grayscale', 'seaborn-bright', 'seaborn-colorblind', 'seaborn-dark',
    'seaborn-dark-palette', 'tableau-colorblind10', 'fast'].

    .. versionadded:: 0.4.0\
""".rstrip())
# index : int or tuple, optional, default=1
#     The position of the subplot on the grid. It can be:
#     - An integer specifying the position (1-based).


@validate_plotting_decorator
@_docstring.interpd
def validate_plotting_kwargs(
    *args: tuple,
    **kwargs: dict,
):
    """
    Validate the provided axes and figure or create new ones if needed.

    This function checks if valid axes and figure objects are provided. If not, it creates
    new ones based on the specified parameters.

    .. versionadded:: 0.3.9

    Parameters
    ----------
    %(_validate_plotting_kwargs_doc)s

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure to be used for plotting.

    ax : matplotlib.axes.Axes or list of matplotlib.axes.Axes
        The axes to be used for plotting.
        Returns a single Axes object if only one subplot is created,
        or a list of Axes objects if multiple subplots are created.

    Notes
    -----
    The subplot position can be described by either:

      - Three integers (nrows, ncols, index)
      - The subplot will take the index position on a grid with nrows rows and ncols columns.
        index starts at 1 in the upper left corner and increases to the right.

    Examples
    --------
    Create a new figure and axes:

    >>> fig, ax = validate_plotting_kwargs()

    Use an existing axes:

    >>> fig, ax = plt.subplots()
    >>> fig, ax = validate_plotting_kwargs(ax=ax)
    """
    # Proceed with your plotting logic here, e.g.:
    plot_style = kwargs.get("plot_style", 1)
    ax = kwargs.get("ax")
    fig = kwargs.get("fig")
    figsize = kwargs.get("figsize")
    nrows = kwargs.get("nrows", 1)
    ncols = kwargs.get("ncols", 1)
    # Validate the types of ax and fig if they are provided
    if ax is not None:
        # Flatten ax to ensure consistent shape
        _ax = np.ravel([ax]).tolist()
        # Check if ax is a sequence (list or tuple), but not a single Axes object
        if isinstance(_ax, (list, tuple, np.ndarray, Sequence)):
            if not all(isinstance(a, mpl.axes.Axes) for a in _ax):
                raise ValueError(
                    "Each item in ax must be an instance of matplotlib.axes.Axes"
                )
        # elif not isinstance(ax, mpl.axes.Axes):
        #     raise ValueError(
        #         "Provided ax must be an instance of matplotlib.axes.Axes"
        #     )
    # Validate `fig` if provided
    if fig is not None and not isinstance(fig, mpl.figure.Figure):
        raise ValueError("Provided fig must be an instance of matplotlib.figure.Figure")
    # Create a new figure and axes if neither ax nor fig is provided
    if ax is None and fig is None:
        # plt.style.use('seaborn-darkgrid')  # or 'ggplot', 'fivethirtyeight', etc.
        # _ = None if plot_style is None else plt.style.use(plot_style)
        # For temporary styling, use a context manager:
        with _get_style_context(plot_style):
            fig, ax = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize)
        return fig, ax  # Return immediately for new figure/axes

    # If fig is provided but ax is not, create new subplots in the existing figure
    if ax is None and fig is not None:
        ax = []  # Initialize list to hold axes
        # fig override subplot define (nrows, ncols, index)
        # int, (int, int, index), or SubplotSpec, default: (1, 1, 1)
        n_subplots = nrows * ncols
        for idx in range(1, n_subplots + 1):
            # plt.style.use('seaborn-darkgrid')  # or 'ggplot', 'fivethirtyeight', etc.
            # _ = None if plot_style is None else plt.style.use(plot_style)
            # For temporary styling, use a context manager:
            with _get_style_context(plot_style):
                # Each subplot is placed in a grid defined by nrows x ncols at position idx
                ax.append(fig.add_subplot(nrows, ncols, idx))
        # Return the figure and axes (single axis if only one)
        return fig, ax[0] if len(ax) == 1 else ax

    # Use the provided ax for plotting if it is provided (whether fig is provided or not)
    # Use the provided ax and its figure for plotting. plt.gcf()
    fig = (
        ax[0].figure
        if isinstance(ax, (list, tuple, np.ndarray, Sequence)) == 1
        else ax.figure
    )
    return fig, ax


def _option_names(func):
    """Return the names of the parameters, without ``*args`` and ``**kwargs``."""
    several = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    parameters = inspect.signature(func).parameters.values()
    return {p.name for p in parameters if p.kind not in several}


# What a plot passes on through its ``**kwargs``: `validate_plotting_kwargs`
# reads the first line, `save_plot_decorator` the second, and it gives the
# rest to `get_path`.
_SHARED_OPTIONS = {
    *("ax", "fig", "figsize", "nrows", "ncols", "plot_style"),
    *("show_fig", "save_fig", "save_fig_filename"),
    *_option_names(get_path),
}


def _line_of_the_user():
    """
    Return the ``stacklevel`` with which a warning names the line of the user.

    Returns
    -------
    int
        For a ``warnings.warn`` in the function that calls this one.

    Notes
    -----
    **Developer notes.** That is the first line outside the package. Python
    shows a warning once for each line, so a line of ours would hide the second
    mistake of the user. The tests are inside the package and count as a user.
    """
    package = __name__.partition(".")[0] + "."
    frame, stacklevel = sys._getframe(1), 1
    while frame.f_back is not None:
        module = frame.f_globals.get("__name__", "")
        if not module.startswith(package) or ".tests." in module:
            break
        frame, stacklevel = frame.f_back, stacklevel + 1
    return stacklevel


def _warn_unknown_options(func, given):
    """
    Warn about each keyword that neither a plot nor its decorators read.

    Parameters
    ----------
    func : callable
        The plot.
    given : iterable of str
        The keywords of the call.

    Warns
    -----
    UserWarning
        Once for each unknown keyword, with the names that are close to it.
    """
    known = _option_names(func) | _SHARED_OPTIONS
    unknown = [name for name in given if name not in known]
    if not unknown:
        return
    stacklevel = _line_of_the_user()
    for name in unknown:
        close = difflib.get_close_matches(name, sorted(known), n=3, cutoff=0.8)
        hint = f" Did you mean {' or '.join(map(repr, close))}?" if close else ""
        warnings.warn(
            f"{func.__name__} ignores {name!r}: it has no such option, so the plot "
            f"is drawn as if it were not passed.{hint}",
            UserWarning,
            stacklevel=stacklevel,
        )


# Define the decorator to validate plotting arguments
def validate_plotting_kwargs_decorator(func):
    """
    Give a plot its figure and axes, and warn about options it does not know.

    Parameters
    ----------
    func : callable
        The plot. It reads ``fig`` and ``ax`` from its keywords.

    Returns
    -------
    callable
        The plot, which gets a valid ``fig`` and ``ax``.

    See Also
    --------
    validate_plotting_kwargs : Makes the figure and the axes.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        # First, so that no figure is left when a warning is an error
        _warn_unknown_options(func, kwargs)
        _args, _kwargs = _resolve_args_and_kwargs(
            *args,
            **{**kwargs, "func": func},
        )
        # Call the validation function to ensure proper fig and ax are set
        fig, ax = validate_plotting_kwargs(
            **_kwargs,
        )
        # Update kwargs to pass the validated fig and ax
        kwargs["fig"] = fig
        kwargs["ax"] = ax
        # Call the actual plotting function
        return func(*args, **kwargs)

    return wrapper


######################################################################
## validate_shapes_decorator
######################################################################


def validate_shapes(y_true, y_probas):
    """
    Validate the shapes of y_true and y_probas.

    .. versionadded:: 0.3.9

    Parameters
    ----------
    y_true : array-like
        True labels for the samples. Can be 1D (binary or multi-class) or 2D (one-hot encoded).
    y_probas : array-like
        Predicted probabilities. Can be 1D (binary) or 2D (multi-class).

    Raises
    ------
    ValueError
        If shapes of y_true and y_probas do not match or are not valid.
    """
    # np.asarray(...) Not copy, validate shape, or add axes. It's a lightweight,
    # shallow wrapper — useful, but limited.
    y_true = np.asanyarray(y_true)
    y_probas = np.asanyarray(y_probas)

    # Check for binary classification
    if y_true.ndim == 1:
        if y_probas.ndim == 1:  # Binary case (single class probability)
            if len(y_true) != len(y_probas):
                raise ValueError(
                    f"Shape mismatch `y_true` length {len(y_true)}, "
                    f"`y_probas` length {len(y_probas)}"
                )
        elif y_probas.ndim == 2:  # Binary case (two class probabilities)
            if len(y_true) != y_probas.shape[0]:
                raise ValueError(
                    f"Shape mismatch `y_true` length {len(y_true)}, "
                    f"`y_probas` shape {y_probas.shape}"
                )
        else:
            raise ValueError("Invalid shape for `y_probas`.")

    # Check for multi-class classification
    elif y_true.ndim == 2:
        # if y_probas.ndim != np.unique(y_true):
        if y_probas.ndim != 2:
            raise ValueError(
                "`y_probas` must be a 2D array for multi-class classification."
            )

        if len(y_true) != y_probas.shape[0]:
            raise ValueError(
                f"Shape mismatch `y_true` length {len(y_true)}, "
                f"`y_probas` shape {y_probas.shape}"
            )

        # Check number of classes for one-hot encoding
        if y_true.shape[1] != y_probas.shape[1]:
            raise ValueError(
                f"Number of classes in `y_true` ({y_true.shape[1]}) does not match "
                f"`y_probas` number of classes ({y_probas.shape[1]})"
            )

        # if np.unique(y_true).size != y_probas.shape[1]:
        #     raise ValueError(
        #         f"Number of classes in `y_true` ({np.unique(y_true).size}) does not match "
        #         f"`y_probas` number of classes ({y_probas.shape[1]})"
        #     )

    else:
        raise ValueError("Invalid shape for `y_true`.")


# Define the decorator to validate shapes
def validate_shapes_decorator(func):
    """
    Decorator to validate the shapes of `y_true` (or `y`) and `y_probas`
    before passing them to the decorated function.

    .. versionadded:: 0.3.9

    Parameters
    ----------
    func : callable
        The function to decorate.

    Returns
    -------
    callable
        The wrapped function with validated shapes.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        # Find and validate y_true and y_probas
        # Ensure you explicitly specify params before unpacking
        _, _, y_true = _get_param_w_index(
            *args,  # Unpack args here
            **{
                **kwargs,
                "func": func,
                "params": ["y_true", "y"],
            },
        )
        _, _, y_probas = _get_param_w_index(
            *args,  # Unpack args here
            **{
                **kwargs,
                "func": func,
                "params": ["y_score", "y_probas"],
            },
        )

        # Validate only if both parameters are found
        if y_true is None or y_probas is None:
            raise ValueError("Both 'y_true' and 'y_probas' must be provided.")

        # Perform shape validation
        validate_shapes(y_true, y_probas)

        # Call the original function if validation passes
        return func(*args, **kwargs)

    return wrapper


######################################################################
## validate_y_true_decorator
######################################################################


def validate_y_true(y_true, pos_label=None, class_index=None) -> np.ndarray:
    """
    Validate and process y_true.

    .. versionadded:: 0.3.9

    Parameters
    ----------
    y_true : array-like
        True labels. Can be string, numeric, or mixed types.
    pos_label : scalar, optional
        The positive label for binary classification. Defaults to second unique class.
    class_index : int, optional
        Index of the class for which to extract as positive label in multi-class case.
        If None, returns all class labels in 2D form.

    Returns
    -------
    numpy.ndarray
        Processed y_true: boolean array for binary or one-hot encoded for multiclass.

    Raises
    ------
    ValueError
        If y_true is invalid or has fewer than two classes.

    Examples
    --------
    >>> validate_y_true([0, 1, 1, 0], pos_label=0)
    array([ True, False, False,  True])

    >>> validate_y_true(['class_0', 'class_1', 'class_1', 'class_0'], None)
    array([False,  True,  True, False])
    """
    # Check if y_true is iterable
    if not hasattr(y_true, "__iter__") or isinstance(y_true, (str, bytes)):
        raise ValueError(
            "`y_true` must be of type bool, str, numeric, or a mix (object) type."
        )

    # np.asarray(...) Not copy, validate shape, or add axes. It's a lightweight,
    # shallow wrapper — useful, but limited.
    y_true = np.asanyarray(y_true)

    # Ensure y_true can handle string, numeric, or mixed types
    if not (
        np.issubdtype(y_true.dtype, np.object_)
        or np.issubdtype(y_true.dtype, np.number)
        or np.issubdtype(y_true.dtype, np.str_)
        or np.issubdtype(y_true.dtype, np.bool_)
    ):
        raise ValueError(
            "`y_true` must be of type bool, str, numeric, or a mix (object) type."
        )

    # Identify unique classes in y_true
    classes = np.unique(y_true)
    if len(classes) < 2:
        raise ValueError("`y_true` must contain more than one distinct class.")

    # Handle binary classification, return 2D selected classes
    if len(classes) == 2:
        if pos_label is None:
            pos_label = classes[1]  # Default to the second class if pos_label is None

        if pos_label not in classes:
            raise ValueError(
                f"`pos_label` must be one of label classes: {list(classes)}"
            )

        y_true = y_true == pos_label
        return y_true

    # case for multi-class
    y_true_bin = label_binarize(y_true, classes=classes)
    if class_index is None:
        # Return all columns if class_index is None
        # may use None instead of np.newaxis. These are the same objects:
        return y_true_bin

    # Handle multi-class classification, return 2D
    if (
        # Make sure the index is within bounds
        class_index < 0
        or class_index >= y_true_bin.shape[1]
    ):
        raise ValueError(
            f"class_index {class_index} out of bounds for `y_true`. "
            f"It must be between 0 and {y_true_bin.shape[1] - 1}."
        )
    return y_true_bin[:, class_index]


def _class_of_two(y_true, y_probas, pos_label, class_index, *, has_pos_label=True):
    """
    Choose one class of two for the labels and for the scores.

    Parameters
    ----------
    y_true : array-like
        The labels, as the user gave them.
    y_probas : array-like
        The scores, as the user gave them.
    pos_label : scalar or None
        The label of the positive class. It counts more than `class_index`.
    class_index : int or None
        The place of the positive class in the sorted labels.
    has_pos_label : bool, default=True
        Whether the caller has the option `pos_label`. Without it the positive
        class is the second one: `plot_roc` and `plot_precision_recall` draw the
        first class as its opposite, and ignore `class_index`.

    Returns
    -------
    pos_label : scalar or None
        The option for `validate_y_true`.
    class_index : int or None
        The option for `validate_y_probas`.

    Raises
    ------
    ValueError
        If there is one column of scores, and `class_index` alone names the
        first class.

    Notes
    -----
    **Developer notes.** With two classes `validate_y_true` looks only at
    `pos_label`, and `validate_y_probas` only at `class_index`. Both options
    come from here, so they name the same class. All else is returned as it
    came: more classes, a number out of bounds, and a table with more columns
    than the labels have classes, where nothing tells which class is missing
    (``upcoming_changes/scikitplot/api/a-missing-class-moves-the-columns.md``).
    """
    if class_index not in (0, 1):
        return pos_label, class_index
    class_index = int(class_index)  # True would choose rows, and not a column
    y_true, y_probas = np.asanyarray(y_true), np.asanyarray(y_probas)
    both_columns = y_probas.ndim == 2 and y_probas.shape[1] == 2  # noqa: PLR2004
    if not has_pos_label:
        two_classes = (
            y_true.shape[1] == 2  # noqa: PLR2004
            if y_true.ndim == 2  # noqa: PLR2004
            else len(np.unique(y_true)) == 2  # noqa: PLR2004
        )
        return pos_label, 1 if two_classes and both_columns else class_index

    classes = np.unique(y_true)
    if y_true.ndim != 1 or len(classes) != 2:  # noqa: PLR2004
        return pos_label, class_index
    if pos_label is not None:
        place = np.flatnonzero(classes == pos_label)
        # An unknown label is refused by `validate_y_true`
        if both_columns and len(place):
            class_index = int(place[0])
    elif both_columns:
        pos_label = classes[class_index]
    elif y_probas.ndim == 1 and class_index == 0:
        raise ValueError(
            "One column of scores belongs to the second of two classes, and "
            "`class_index=0` is the first one. Give both columns, or say "
            f"`pos_label={classes.tolist()[0]!r}`."
        )
    return pos_label, class_index


def validate_y_true_decorator(func):
    """
    Decorator to validate the `y_true` parameter before executing the function.

    This decorator will call `validate_y_true` to ensure that the
    `y_true` input meets the required criteria. With two classes it also sets
    `class_index`, so that `validate_y_probas_decorator`, which has to stand
    below it, takes the scores of the same class.

    .. versionadded:: 0.3.9

    Parameters
    ----------
    func : callable
        The function to decorate.

    Returns
    -------
    callable
        The wrapped function with validated `y_true`.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        # Find and validate y_true
        y_true_name, y_true_index, y_true = _get_param_w_index(
            *args,  # Unpack args here
            **{
                **kwargs,
                "func": func,
                "params": ["y_true", "y"],
            },
        )

        # Extract pos_label and class_index from kwargs (if provided)
        _, _, pos_label = _get_param_w_index(
            *args,  # Unpack args here
            **{
                **kwargs,
                "func": func,
                "params": ["pos_label"],
            },
        )
        class_index_name, class_index_index, class_index = _get_param_w_index(
            *args,  # Unpack args here
            **{
                **kwargs,
                "func": func,
                "params": ["class_index"],
            },
        )

        _, _, y_probas = _get_param_w_index(
            *args,  # Unpack args here
            **{
                **kwargs,
                "func": func,
                "params": ["y_score", "y_probas"],
            },
        )
        if y_probas is not None:
            pos_label, chosen = _class_of_two(
                y_true,
                y_probas,
                pos_label,
                class_index,
                has_pos_label="pos_label" in inspect.signature(func).parameters,
            )
            if chosen is not class_index:
                # It can be a default, which `_get_args_kwargs` does not replace
                class_index = chosen
                if class_index_index < len(args):
                    args = list(args)
                    args[class_index_index] = class_index
                else:
                    kwargs[class_index_name] = class_index

        # Call the validate_y_true function to validate y_true
        validated_y_true = validate_y_true(y_true, pos_label, class_index)

        # Ensure validated_y_true is passed correctly
        if validated_y_true is not None:
            new_args, new_kwargs = _get_args_kwargs(
                *args,  # Unpack args here
                **{
                    **kwargs,
                    "param_key": y_true_name,
                    "param_index": y_true_index,
                    "param_value": validated_y_true,
                },
            )
        else:
            new_args, new_kwargs = args, kwargs

        # Call the original function with updated args and kwargs
        return func(*new_args, **new_kwargs)

    return wrapper


######################################################################
## validate_y_probas_decorator
######################################################################


def _may_be_labels(y_probas):
    """
    Tell whether `predict` can return an array of this form.

    `predict` gives one column, or a table of whole numbers when the model was
    trained on one-hot labels. `predict_proba` gives a table of floats.
    """
    return (
        y_probas.ndim == 1
        or y_probas.shape[1] == 1
        or np.issubdtype(y_probas.dtype, np.integer)
    )


def _refuse_labels(y_probas):
    """
    Refuse an array of only 0 and 1: it is what `predict` returns.

    Parameters
    ----------
    y_probas : numpy.ndarray
        An array for which `_may_be_labels` is true.

    Raises
    ------
    ValueError
        If the values are exactly 0 and 1.

    Notes
    -----
    **Developer notes.** Ask only about what the user gave. A table of
    probabilities can hold only 0 and 1 too: a decision tree with its default
    settings gives such a table, but of floats. A column that `class_index`
    takes out of it looks like the result of `predict`, so the question comes
    before the column is taken. One-hot labels as floats cannot be told from
    the probabilities of a tree, and are accepted.
    """
    if np.array_equal(np.unique(y_probas), [0, 1]):
        raise ValueError(
            "`y_probas` holds only two values, as `predict` returns them. Pass the "
            "table of `predict_proba`: floats, with one column for each class."
        )


def validate_y_probas(
    y_probas: "np.ndarray | list",
    class_index: "int | None" = None,
) -> np.ndarray:
    """
    Validate the `y_probas` parameter.

    .. versionadded:: 0.3.9

    Parameters
    ----------
    y_probas : array-like
        Predicted probabilities, must be 1D or 2D.
    class_index : int, optional
        Index of the class for which to extract probabilities in multi-class case.
        If None, returns all class probabilities in the 2D case. Ignored if y_probas is 1D.

    Returns
    -------
    numpy.ndarray
        The validated `y_probas` values.
        Processed probabilities for the specified class, or all classes if class_index is None.

    Raises
    ------
    ValueError
        If `y_probas` is not an array of numerical values.
        If y_probas does not meet the expected criteria.
        If y_probas is one column, or a table of whole numbers, of only 0
        and 1, as `predict` returns it.

    Examples
    --------
    >>> validate_y_probas([[0.8, 0.2], [0.2, 0.8]], class_index=1)
    array([0.2, 0.8])

    >>> validate_y_probas([0.9, 0.1])
    array([0.9, 0.1])

    >>> validate_y_probas([[0.6, 0.4], [0.3, 0.7]], class_index=None)
    array([[0.6, 0.4],
           [0.3, 0.7]])
    """
    # Check if y_probas is iterable
    if not hasattr(y_probas, "__iter__"):
        raise ValueError("`y_probas` must be of type float type.")

    # np.asarray(...) Not copy, validate shape, or add axes. It's a lightweight,
    # shallow wrapper — useful, but limited.
    y_probas = np.asanyarray(y_probas)

    if not np.issubdtype(y_probas.dtype, np.number):
        raise ValueError("`y_probas` must be an array of numerical values.")

    # Check y_probas shape
    if y_probas.ndim not in [1, 2]:  # Now checks for 0D or 3D
        raise ValueError("`y_probas` must be either a 1D or 2D array.")

    if _may_be_labels(y_probas):
        _refuse_labels(y_probas)

    # In 1D case, ignore class_index and return y_probas as is
    if y_probas.ndim == 1:
        # 1D probabilities, typically binary classifier probability for positive class
        return y_probas

    # Handle multi-class probabilities
    if class_index is None:
        # Return all columns if class_index is None
        # may use None instead of np.newaxis. These are the same objects:
        # return y_probas[:, slice(None)]
        return y_probas[:, :]

    # 2D array case for multi-class probabilities
    if (
        # Make sure the index is within bounds
        class_index < 0
        or class_index >= y_probas.shape[1]
    ):
        raise ValueError(
            f"class_index {class_index} out of bounds for `y_probas`. "
            f"It must be between 0 and {y_probas.shape[1] - 1}."
        )

    return y_probas[:, class_index]  # Return specified class probabilities


def validate_y_probas_decorator(func):
    """
    Decorator to validate the `y_probas` parameter before executing the function.

    This decorator will call `validate_y_probas` to ensure that the
    `y_probas` input meets the required criteria.

    .. versionadded:: 0.3.9

    Parameters
    ----------
    func : callable
        The function to decorate.

    Returns
    -------
    callable
        The wrapped function with validated `y_probas`.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        # Find and validate y_probas
        y_probas_name, y_probas_index, y_probas = _get_param_w_index(
            *args,  # Unpack args here
            **{
                **kwargs,
                "func": func,
                "params": ["y_score", "y_probas"],
            },
        )

        # Extract class_index from kwargs (default to 0 if not provided)
        _, _, class_index = _get_param_w_index(
            *args,  # Unpack args here
            **{
                **kwargs,
                "func": func,
                "params": ["class_index"],
            },
        )

        # Call the validate_y_probas function to validate y_probas
        validated_y_probas = validate_y_probas(y_probas, class_index)

        # Ensure validated_y_true is passed correctly
        if validated_y_probas is not None:
            new_args, new_kwargs = _get_args_kwargs(
                *args,  # Unpack args here
                **{
                    **kwargs,
                    "param_key": y_probas_name,
                    "param_index": y_probas_index,
                    "param_value": validated_y_probas,
                },
            )
        else:
            new_args, new_kwargs = args, kwargs

        # Call the original function with updated args and kwargs
        return func(*new_args, **new_kwargs)

    return wrapper


######################################################################
## validate_y_probas_bounds_decorator
######################################################################


def _range01(x):
    """
    Normalizing input

    Parameters
    ----------
    x : list of numeric data
        List of numeric data to get normalized

    Returns
    -------
    normalized version of x
    """
    return (x - np.min(x)) / (np.max(x) - np.min(x))


def validate_y_probas_bounds(y_probas, method="minmax", axis=0):
    """
    Apply min-max scaling (normalization) to transform numerical values into a range,
    typically between 0 and 1. This method ensures the input values (probabilities or
    other numerical data) are valid, applying scaling if necessary.

    .. versionadded:: 0.3.9

    Parameters
    ----------
    y_probas : array-like
        Input numerical data or predicted probabilities to be scaled. This can be a 1D
        or 2D array.
    method : {'minmax', 'sigmoid'}, default='minmax'
        The scaling method to apply. 'minmax' for min-max scaling and 'sigmoid'
        for logistic sigmoid scaling.
    axis : int, optional, default=0
        Axis along which to compute the scaling for min-max method. Default is 0,
        which applies scaling column-wise. Ignored for sigmoid method.

    Returns
    -------
    numpy.ndarray
        Scaled values where each element falls within the [0, 1] range.

    Raises
    ------
    ValueError
        If y_probas contains invalid data types or dimensions, or if an unknown method is specified.

    Examples
    --------
    >>> min_max_scaling(np.array([-0.5, 0.2, 1.5]))
    array([0.  , 0.35, 1.  ])

    >>> min_max_scaling(np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]))
    array([[0.1, 0.2],
           [0.3, 0.4],
           [0.5, 0.6]])

    >>> min_max_scaling(np.array([[-5, 0], [10, 15]]))
    array([[0.  , 0.25],
           [0.75, 1.  ]])
    """

    # np.asarray(...) Not copy, validate shape, or add axes. It's a lightweight,
    # shallow wrapper — useful, but limited.
    y_probas = np.asanyarray(y_probas)

    # Check if input is numerical
    if not np.issubdtype(y_probas.dtype, np.number):
        raise ValueError("`y_probas` must be an array of numerical values.")

    if y_probas.ndim == 1:  # Binary case
        if np.any((y_probas < 0) | (y_probas > 1)):
            if method == "minmax":
                y_probas = np.clip(
                    (y_probas - y_probas.min()) / (y_probas.max() - y_probas.min()),
                    0,
                    1,
                )
                return y_probas
            if method == "sigmoid":
                y_probas = 1 / (1 + np.exp(-y_probas))
                return y_probas

    elif y_probas.ndim == 2:  # Multi-class case
        if np.any(y_probas < 0) or np.any(y_probas > 1):
            if method == "minmax":
                min_val = y_probas.min(axis=axis, keepdims=True)
                max_val = y_probas.max(axis=axis, keepdims=True)
                scaled = (y_probas - min_val) / (max_val - min_val)
                y_probas = np.clip(scaled, 0, 1)
                return y_probas
            if method == "sigmoid":
                y_probas = 1 / (
                    1 + np.exp(-y_probas)
                )  # Applies sigmoid to each element
                return y_probas

    return y_probas  # Return unmodified if within valid range


def validate_y_probas_bounds_decorator(func):
    """
    Decorator to validate and apply bounds validation on `y_probas`
    before passing it to the decorated function.

    .. versionadded:: 0.3.9

    Parameters
    ----------
    func : callable
        The function to decorate.

    Returns
    -------
    callable
        The wrapped function with validated and scaled `y_probas`.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        # Find and validate y_probas
        y_probas_name, y_probas_index, y_probas = _get_param_w_index(
            *args,  # Unpack args here
            **{
                **kwargs,
                "func": func,
                "params": ["y_score", "y_probas"],
            },
        )

        # Retrieve method and axis from kwargs
        _, _, method = _get_param_w_index(
            *args,  # Unpack args here
            **{
                **kwargs,
                "func": func,
                "params": ["method"],
            },
        )
        _, _, axis = _get_param_w_index(
            *args,  # Unpack args here
            **{
                **kwargs,
                "func": func,
                "params": ["axis"],
            },
        )

        # Validate y_probas and apply bounds scaling
        validated_y_probas = validate_y_probas_bounds(
            y_probas, method=method, axis=axis
        )

        # Create new args and kwargs with validated y_probas
        if validated_y_probas is not None:
            new_args, new_kwargs = _get_args_kwargs(
                *args,  # Unpack args here
                **{
                    **kwargs,
                    "param_key": y_probas_name,
                    "param_index": y_probas_index,
                    "param_value": validated_y_probas,
                },
            )
        else:
            new_args, new_kwargs = args, kwargs

        # Call the original function with updated args and kwargs
        return func(*new_args, **new_kwargs)

    return wrapper


######################################################################
## validate inputs
######################################################################


def validate_inputs(
    y_true,
    y_probas,
    pos_label=None,
    class_index=None,
    method="minmax",
    axis=0,
):
    """
    Validate the inputs for y_true and y_probas, and apply bounds validation if necessary.

    .. versionadded:: 0.3.9

    Parameters
    ----------
    y_true : array-like
        The ground truth labels to validate.
    y_probas : array-like
        The predicted probabilities to validate.
    pos_label : optional
        The positive label for binary classification. It counts more than `class_index`.
    class_index : optional
        The index of the class whose labels and scores are returned. If None, all
        columns of scores are returned.
    method : str, optional
        The method to use for scaling y_probas, default is 'minmax'.
    axis : int, optional
        The axis along which to perform the scaling, default is 0.

    Returns
    -------
    tuple
        A tuple containing the validated y_true and y_probas.

    Raises
    ------
    ValueError
        If any of the validation checks fail.
    """
    y_true = np.asanyarray(y_true)
    y_probas = np.asanyarray(y_probas)

    # Validate shapes
    validate_shapes(y_true, y_probas)
    logger.debug("y_true shape: %s", y_true.shape)
    logger.debug("y_probas shape: %s", y_probas.shape)

    # Validate y_true
    if y_probas.ndim == 2:  # noqa: PLR2004
        # With one column, the caller may have taken out one class of many already
        pos_label, class_index = _class_of_two(y_true, y_probas, pos_label, class_index)
    y_true = validate_y_true(y_true, pos_label, class_index)
    logger.debug("y_true shape: %s", y_true.shape)

    # Validate y_probas
    may_be_labels = _may_be_labels(y_probas)
    y_probas = validate_y_probas(y_probas, class_index)
    logger.debug("y_probas shape: %s", y_probas.shape)

    # Validate bounds on y_probas
    y_probas = validate_y_probas_bounds(y_probas, method=method, axis=axis)
    if may_be_labels:
        # Scaling turns labels such as -1 and 1 into 0 and 1
        _refuse_labels(y_probas)
    logger.debug("y_probas shape: %s", y_probas.shape)

    return y_true, y_probas


######################################################################
##
######################################################################
