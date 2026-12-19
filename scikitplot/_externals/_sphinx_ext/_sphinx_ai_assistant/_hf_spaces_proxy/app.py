# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Entry point of the HF Spaces proxy: ``uvicorn app:app``.

The server lives in :mod:`._space._server`; this file only
exposes its ``app``. In the Docker image this file sits next to the
``_space`` package and is a top-level module; inside
scikit-plots it is a module of the ``_hf_spaces_proxy`` package. The one
import below is chosen by ``__package__``, which says which of the two this
is, never by catching an import error.
"""

from __future__ import annotations

if __package__:
    from ._space._server import app
else:  # the Docker image: ``_space`` is a top-level package
    from _space._server import app

__all__ = ["app"]
