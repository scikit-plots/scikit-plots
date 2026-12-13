# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""Import/layout contract for :mod:`_hf_spaces_model.__init__`."""
from __future__ import annotations

def test_package_init_is_importable_without_eager_service_startup():
    from ... import _hf_spaces_model as mod

    assert mod.__name__.endswith("._hf_spaces_model")
    assert not getattr(mod, "__all__", ())
