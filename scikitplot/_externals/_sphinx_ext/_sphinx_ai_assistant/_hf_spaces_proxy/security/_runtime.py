# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Where the runtime that the release gates check lives.

The gates verify files the Space runs: the proxy folder (``Dockerfile``,
``app.py``, ``_space/``, ``_dataset/``) and the extension around it. They
locate those through the ``_space`` package they already import, never
through their own file path. Each gate therefore checks the same runtime
wherever the gate itself is kept: inside the proxy today, or in the
maintenance plane once the release tooling moves there.

Notes
-----
**User note:** nothing to configure; :func:`proxy_root` is the folder that
holds the Space's ``app.py`` and ``_space/``.

**Developer note:** ``_space/__init__.py`` imports nothing, so importing it
to read its location loads no server code. A gate keeps only its own
policy files (``HERE / "<gate>_policy.toml"``) relative to itself. A test
in ``tests/_hf_spaces_proxy/security/test__runtime.py`` checks that no gate
walks up from its own path to reach the runtime.
"""

from __future__ import annotations

from pathlib import Path

from .. import _space

__all__ = ["extension_root", "import_root", "proxy_root"]


def proxy_root() -> Path:
    """
    Return the proxy folder the Space runs from.

    Returns
    -------
    pathlib.Path
        The parent of the ``_space`` package: the folder that holds
        ``app.py``, ``Dockerfile`` and ``_space/``.
    """
    return Path(_space.__file__).resolve().parent.parent


def extension_root() -> Path:
    """
    Return the ``_sphinx_ai_assistant`` extension folder around the proxy.

    Returns
    -------
    pathlib.Path
        The parent of :func:`proxy_root`.
    """
    return proxy_root().parent


def import_root() -> Path:
    """
    Return the folder that holds the top-level ``scikitplot`` package.

    Returns
    -------
    pathlib.Path
        The folder that, on ``PYTHONPATH``, makes ``scikitplot`` importable:
        a source checkout's root, or ``site-packages``.
    """
    return extension_root().parents[3]
