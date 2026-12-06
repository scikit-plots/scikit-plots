# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
scikit-plots: ``utils.data`` cannot work in the bundled copy, and says so.

The copy ships neither astropy's ``config`` package nor
``astropy-iers-data``. The module used to swallow that ``ImportError`` and fail
later with an unrelated ``NameError``, and ``utils.misc.find_api_page`` (which
imports it) failed the same way. Both now raise one ``ImportError`` that names
what is missing.
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _utils_imports():
    # The copy's ``utils`` package itself needs Python 3.11 (``typing.Self``);
    # below that it fails before ``data`` is reached.
    try:
        from .. import utils  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"the bundled astropy utils does not import here: {exc}")


def test_data_module_names_what_is_missing():
    with pytest.raises(ImportError, match="astropy-iers-data") as info:
        from ..utils import data  # noqa: F401
    assert isinstance(info.value.__cause__, ImportError)


def test_find_api_page_raises_the_same_import_error():
    from ..utils.misc import find_api_page

    with pytest.raises(ImportError, match="bundled astropy copy"):
        find_api_page("numpy.mean", openinbrowser=False)
