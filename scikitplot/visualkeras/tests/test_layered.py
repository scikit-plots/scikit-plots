import logging

import pytest

from .._layered import layered_view


def test_graph_view(model):
    layered_view(model)


def test_default_call_logs_no_deprecation(sequential_model, caplog):
    # VKR-LAY-001: the default (15) was "nonzero", so every call warned.
    with caplog.at_level(logging.WARNING):
        layered_view(sequential_model, show_fig=False)
    assert "legend_text_spacing_offset" not in caplog.text


def test_passing_the_deprecated_offset_logs_it(sequential_model, caplog):
    with caplog.at_level(logging.WARNING):
        layered_view(sequential_model, legend_text_spacing_offset=15, show_fig=False)
    assert "legend_text_spacing_offset parameter is deprecated" in caplog.text
