"""Look up the entry points installed under a group.

``importlib.metadata.entry_points`` returns a different shape on each Python:
a dict of tuples on 3.8 and 3.9, a list subclass on 3.10 and 3.11, and a tuple
subclass (``EntryPoints``) from 3.12. :func:`get_entry_points` hides that and
always returns a new :class:`list`.
"""

from __future__ import annotations  # `list[EntryPoint]` on Python 3.8

import sys as _sys

try:
    from importlib.metadata import EntryPoint, entry_points
except ImportError:  # pragma: no cover - the backport, where installed instead
    from importlib_metadata import EntryPoint, entry_points


def _get_entry_points(group: str) -> list[EntryPoint]:
    if _sys.version_info >= (3, 10):
        return list(entry_points(group=group))

    eps = entry_points()
    try:
        selected = eps.get(group, [])  # stdlib 3.8 and 3.9: a dict
    except AttributeError:
        selected = eps.select(group=group)  # the backport: EntryPoints
    return list(selected)


def get_entry_points(group: str) -> list[EntryPoint]:
    """Return the entry points registered under ``group``.

    Parameters
    ----------
    group : str
        The entry-point group, for example ``"console_scripts"``.

    Returns
    -------
    list of importlib.metadata.EntryPoint
        A new list, empty when nothing is registered under ``group``.

    Notes
    -----
    User note: the result is always a ``list`` you may change, on every
    supported Python.

    Developer note: ``entry_points`` returns a dict of tuples on 3.8 and 3.9, a
    list subclass on 3.10 and 3.11, and a tuple subclass from 3.12, so each
    branch copies its result into a list. The annotations are strings
    (``from __future__ import annotations``) so ``list[...]`` imports on 3.8.

    Examples
    --------
    >>> from scikitplot._utils.plugins import get_entry_points
    >>> isinstance(get_entry_points("__no_such_group__"), list)
    True
    """
    return _get_entry_points(group)
