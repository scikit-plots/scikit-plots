# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Where the runtime that the release gates check lives.

The gates verify files the Space runs: the proxy folder (``Dockerfile``,
``app.py``, ``_space/``, ``_dataset/``) and the extension around it. They
locate those through the ``_space`` package they already import, never
through their own file path, so each gate checks the same runtime wherever
the gate itself is kept. The gates live in the maintenance plane
(:func:`tooling_root`), which the library and the Space do not ship; the
bootstrap ``gate.py`` joins the two folders into one package.

Notes
-----
**User note:** nothing to configure; :func:`proxy_root` is the folder that
holds the Space's ``app.py`` and ``_space/``.

**Developer note:** ``_space/__init__.py`` imports nothing, so importing it
to read its location loads no server code. A gate keeps only its own
policy files (``HERE / "<gate>_policy.toml"``) relative to itself, and
reaches every other folder through this module. A test in
``_maintenance/tests/security/test__runtime.py`` checks that
no gate walks up from its own path.
"""

from __future__ import annotations

from pathlib import Path

from .. import _space

__all__ = ["extension_root", "import_root", "proxy_root", "tooling_root"]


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


def tooling_root() -> Path:
    """
    Return the maintenance folder that holds the release tooling.

    Returns
    -------
    pathlib.Path
        The folder that holds ``security/``, ``ci/``, ``gate.py`` and the
        operator references (``docker-compose.hardened.reference.yml``):
        ``maintenances/.../_hf_spaces_proxy``.

    Notes
    -----
    This module lives in ``security/``, so its folder's parent is the tooling
    folder; it is the one module allowed to say so (the walk-up guard in
    ``test__runtime.py`` exempts it).
    """
    return Path(__file__).resolve().parent.parent
