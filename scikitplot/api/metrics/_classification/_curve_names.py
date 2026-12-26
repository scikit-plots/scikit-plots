# scikitplot/api/metrics/_classification/_curve_names.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
The names of the curves in the legend of a plot with one curve for each class.

The plots get their labels as columns of zeros and ones
(:func:`~scikitplot.api._utils.validation.validate_y_true`). A column has no
name, so the names are made before that.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

import numpy as np

from ....utils._inspect import _get_param_w_index

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable


def _columns(values: Any) -> int:
    """Return how many columns a table has, or 0 for a plain list."""
    shape = np.shape(values)
    return shape[1] if len(shape) == 2 else 0


def _own_names(y_true: Any, columns: int, class_index: int | None) -> list[str]:
    """
    Return the names that the data give to the classes.

    Notes
    -----
    **Developer notes.** The labels name the columns only when there are as many
    of both. Else a class is missing in the data, and nobody can tell which one: the
    number of the column is all that is known. A dollar sign is written as ``\\$``,
    because Matplotlib takes the text between two of them for a formula.
    """
    labels = np.unique(np.asanyarray(y_true))
    asked = 0 if class_index is None else class_index + 1
    if _columns(y_true) > 1:
        return [str(number) for number in range(_columns(y_true))]
    if columns > 1 and columns != len(labels):
        return [str(number) for number in range(columns)]
    if asked > len(labels):
        return [str(number) for number in range(asked)]
    return [str(label).replace("$", r"\$") for label in labels]


def _given_names(
    class_names: Iterable[Any], y_true: Any, columns: int, class_index: int | None
) -> list[Any]:
    """
    Return *class_names* as a list, when there is one for each class.

    Raises
    ------
    TypeError
        If they are a dict or a set, which have no names in a sure order.
    ValueError
        If their number is wrong.
    """
    if isinstance(class_names, (dict, set, frozenset)):
        raise TypeError(
            "`class_names` needs a list with the names in the order of the columns, "
            f"got a {type(class_names).__name__}"
        )
    names = [class_names] if isinstance(class_names, str) else list(class_names)
    labels = len(np.unique(np.asanyarray(y_true)))
    classes = _columns(y_true) if _columns(y_true) > 1 else columns
    if classes < 2:
        # One column of scores does not say how many classes there are. With
        # `class_index` one of them can be missing in the data.
        one_of_them = class_index is not None and 0 <= class_index < len(names)
        classes = len(names) if one_of_them and len(names) > labels else max(labels, 2)
    if len(names) != classes:
        raise ValueError(
            f"`class_names` needs one name for each of the {classes} classes, "
            f"got {len(names)}: {names}"
        )
    return names


def curve_names(
    y_true: Any,
    y_probas: Any,
    class_names: Iterable[Any] | None = None,
    class_index: int | None = None,
) -> list[str]:
    """
    Return what the legend calls each curve.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,) or (n_samples, n_classes)
        The labels as the user gave them. A table has zeros and ones.
    y_probas : array-like of shape (n_samples,) or (n_samples, n_classes)
        The probabilities as the user gave them.
    class_names : iterable or None, optional
        One name for each class, in the order of the columns of *y_probas*.
        None takes the labels of *y_true*. Default: None.
    class_index : int or None, optional
        The class that is plotted against all others. With two classes it
        changes nothing: both curves are there already. Default: None.

    Returns
    -------
    list of str
        One text for each curve: ``"Class NAME"`` for each class, or
        ``"Not NAME"`` and ``"Class NAME"`` with *class_index*.

    Raises
    ------
    TypeError
        If *class_names* is a dict or a set.
    ValueError
        If *class_names* has another number of names than there are classes.

    Notes
    -----
    **User notes.** Without names the legend shows the labels as they stand in
    the data: words stay words, and 10, 20 and 30 are not called 0, 1 and 2. Where
    the labels cannot name the columns, it shows the number of the column: for a
    table of zeros and ones, and when a class is missing in the data.

    **Developer notes.** A *class_index* that is out of range is left to
    :func:`~scikitplot.api._utils.validation.validate_y_true`, which says so.

    Examples
    --------
    >>> curve_names(["b", "a", "b"], [0.9, 0.2, 0.7])
    ['Class a', 'Class b']
    >>> curve_names([0, 1, 2], [0.1, 0.2, 0.9], ["low", "mid", "high"], class_index=2)
    ['Not high', 'Class high']
    """
    columns = _columns(y_probas)
    if class_names is None:
        names: list[Any] = _own_names(y_true, columns, class_index)
    else:
        names = _given_names(class_names, y_true, columns, class_index)
    if _columns(y_true) == columns == 1 and len(names) == 2:
        # One column of labels and one of scores make one curve: the second class.
        names = names[1:]
    if class_index is not None and len(names) > 2 and 0 <= class_index < len(names):
        return [f"Not {names[class_index]}", f"Class {names[class_index]}"]
    return [f"Class {name}" for name in names]


def curve_names_decorator(func: Callable[..., Any]) -> Callable[..., Any]:
    """
    Give *func* the names of its curves as ``class_names``.

    Parameters
    ----------
    func : callable
        A plot with the parameters ``y_true``, ``y_probas``, ``class_names``
        and ``class_index``.

    Returns
    -------
    callable
        The same plot. Its ``class_names`` is never None and has one text for
        each curve (:func:`curve_names`).

    Notes
    -----
    **Developer notes.** It has to stand above ``validate_y_true_decorator``,
    which replaces the labels by columns of zeros and ones.
    """

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        given = {
            name: _get_param_w_index(
                *args, **{**kwargs, "func": func, "params": [name]}
            )[2]
            for name in ("y_true", "y_probas", "class_names", "class_index")
        }
        return func(*args, **{**kwargs, "class_names": curve_names(**given)})

    return wrapper
