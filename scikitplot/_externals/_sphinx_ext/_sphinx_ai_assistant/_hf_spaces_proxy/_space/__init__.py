# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
The HF Spaces proxy's server: every module the deployed Space runs.

``_server`` is the FastAPI application; ``_utils`` holds its contracts,
stores and guards, ``_providers`` the upstream model adapters and
``_page_feedback`` the byte-identical mirror of ``_sphinx_feedback`` the
Space ships. Every module here imports its siblings relatively.

Notes
-----
**Developer.** The Docker image copies this folder whole, next to the thin
``app.py`` that ``uvicorn app:app`` starts; there it is a top-level package.
Inside scikit-plots it is
``scikitplot._externals._sphinx_ext._sphinx_ai_assistant._hf_spaces_proxy._space``.
The same relative imports work in both places, so there is no import
fallback.
"""
