# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""Public export contract for :mod:`_hf_spaces_proxy._providers.__init__`."""
from __future__ import annotations

def test_provider_package_exports_are_unique_and_resolvable():
    from ....._hf_spaces_proxy._space import _providers as mod

    names = tuple(mod.__all__)
    assert names
    assert len(names) == len(set(names))
    assert all(hasattr(mod, name) for name in names)

def test_provider_package_does_not_export_private_credentials():
    from ....._hf_spaces_proxy._space import _providers as mod

    lowered = {name.lower() for name in mod.__all__}
    assert not any(token in name for name in lowered for token in ("secret", "token", "password", "credential"))
