# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""Nebius Token Factory resource adapter marker (OpenAI-compatible, Path 1)."""

from __future__ import annotations

from .registry import StaticProviderAdapter


class NebiusAdapter(StaticProviderAdapter):
    def __init__(self, **kwargs):
        super().__init__("nebius", **kwargs)
