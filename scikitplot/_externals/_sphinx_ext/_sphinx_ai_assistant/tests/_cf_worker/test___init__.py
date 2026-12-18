# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""Import/layout contract for :mod:`_cf_worker.__init__`."""
from __future__ import annotations

def test_package_init_is_importable_without_side_effect_api():
    from ... import _cf_worker as mod

    assert mod.__name__.endswith("._cf_worker")
    assert not getattr(mod, "__all__", ())
