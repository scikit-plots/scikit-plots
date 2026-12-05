# scikitplot/logging/__init__.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
:py:mod:`~.logging` (alias, :py:obj:`~.logger`) module provide unified both Python :py:mod:`logging` and :py:class:`logging.Logger` utilities.

.. dropdown:: View aliases

    **Main aliases**

    `scikitplot.logging`

    **Compat aliases**

    `scikitplot.logger`

Inspired by `"Tensorflow's logging system"
<https://github.com/tensorflow/tensorflow/blob/master/tensorflow/python/platform/tf_logging.py#L94>`_ [1]_.

This module provides advanced logging utilities for Python applications,
including support for singleton-based logging with customizable formatters,
handlers, and thread-safety.

It extends Python's standard logging library to enhance usability
and flexibility for large-scale projects.

Scikit-plots logging helpers, supports vendoring.

Module Dependencies:
- Python standard library: :py:mod:`logging`

.. seealso::
  * https://github.com/python/cpython/blob/main/Lib/logging/__init__.py

References
----------
.. [1] `Tensorflow contributors. (2025).
   "Tensorflow's logging system"
   Tensorflow. https://github.com/tensorflow/tensorflow/blob/master/tensorflow/python/platform/tf_logging.py#L94
   <https://github.com/tensorflow/tensorflow/blob/master/tensorflow/python/platform/tf_logging.py#L94>`_
"""  # noqa: D205, D400

# scikitplot.logging
# │
# ├── __init__.py
# │   └── public facade / compatibility contract
# │
# └── _logging.py
#     └── logger implementation / handlers / formatters / env policy

from __future__ import annotations

from typing import Iterable

from . import _logging
from ._logging import *  # noqa: F403

__all__ = []
__all__ += _logging.__all__

######################################################################
## logging falling back to python logging
######################################################################


# Names a ``logging.Logger`` answers: its methods and its instance attributes.
_LOGGER_NAMES = frozenset(dir(_logging.Logger)) | frozenset(
    vars(_logging.Logger("_skplt_names_probe"))
)


def __getattr__(name: str) -> any:
    """
    Dynamic attribute resolver for this module.

    A name not defined here is looked up in the standard library
    :mod:`logging` module, then on the shared logger (:func:`get_logger`).

    Parameters
    ----------
    name : str
        The attribute name being accessed.

    Returns
    -------
    Any
        The stdlib ``logging`` attribute, or the shared logger's attribute.

    Raises
    ------
    AttributeError
        If neither stdlib ``logging`` nor ``logging.Logger`` has the name.

    Notes
    -----
    **User notes.** ``scikitplot.logger`` is this module, so logger methods
    and attributes work on it: ``scikitplot.logger.addHandler(h)`` reaches
    the shared logger. A name stdlib ``logging`` also defines resolves to
    the stdlib one: ``scikitplot.logger.handlers`` is the
    ``logging.handlers`` module once that is imported, so use
    ``get_logger().handlers`` for the logger's handler list.

    **Developer notes.**

    - Dunder names are never proxied, so introspection tools are not misled.
    - A name that is neither in stdlib ``logging`` nor a ``Logger``
      attribute raises without creating or configuring the shared logger.
    - Stdlib names are cached on the module. Logger attributes are not,
      because values such as ``level`` or ``propagate`` change.

    Examples
    --------
    >>> import scikitplot.logging as splog
    >>> splog.getLevelName(10)
    'DEBUG'
    >>> splog.NonexistentAttribute  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    AttributeError: NonexistentAttribute
    """
    # Never proxy dunder names; tooling probes these (e.g., __mro__).
    if name.startswith("__") and name.endswith("__"):
        raise AttributeError(name)

    try:
        attr = getattr(_logging, name)  # this module's core, then stdlib logging
    except AttributeError:
        if name not in _LOGGER_NAMES:
            raise AttributeError(
                f"module {__name__!r} has no attribute {name!r}"
            ) from None
        return getattr(_logging.get_logger(), name)

    # Cache stdlib names on this module for speed + stable introspection.
    globals()[name] = attr
    return attr


def __dir__() -> Iterable[str]:
    """
    Improve `dir(scikitplot.logging)` results.

    Returns
    -------
    Iterable[str]
        Combined names from this module and stdlib logging.
    """
    return sorted(set(globals().keys()) | set(dir(_logging)))
