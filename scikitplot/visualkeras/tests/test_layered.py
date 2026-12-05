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


def _keras():
    return pytest.importorskip("keras")


@pytest.mark.parametrize("shape", [(None, 8), (None, None, 3)])
def test_unknown_dimensions_draw_at_the_minimum_size(shape):
    keras = _keras()
    i = keras.Input(shape=shape)
    if len(shape) == 2:
        x = keras.layers.LSTM(4, return_sequences=True)(i)
    else:
        x = keras.layers.Conv2D(4, 3)(i)
    layered_view(keras.Model(i, x), legend=True, show_dimension=True, show_fig=False)


def test_a_layer_with_several_outputs_is_drawn_by_its_first():
    keras = _keras()
    i = keras.Input(shape=(5, 3))
    seq, h, c = keras.layers.LSTM(4, return_sequences=True, return_state=True)(i)
    model = keras.Model(i, keras.layers.Concatenate()([keras.layers.Flatten()(seq), h, c]))
    layered_view(model, show_fig=False)


def test_orientation_is_validated(sequential_model):
    with pytest.raises(ValueError, match="one_dim_orientation"):
        layered_view(sequential_model, one_dim_orientation="w", show_fig=False)


def test_nothing_left_to_draw_is_an_error():
    keras = _keras()
    i = keras.Input(shape=(4,))
    model = keras.Model(i, keras.layers.Dense(2)(i))
    with pytest.raises(ValueError, match="no layer to draw"):
        layered_view(model, type_ignore=[keras.layers.Dense, keras.layers.InputLayer], show_fig=False)


def test_color_map_styles_subclasses_and_is_not_modified():
    keras = _keras()

    class MyDense(keras.layers.Dense):
        pass

    i = keras.Input(shape=(4,))
    model = keras.Model(i, MyDense(2)(i))
    color_map = {keras.layers.Dense: {"fill": (255, 0, 0, 255)}}
    img = layered_view(model, color_map=color_map, show_fig=False).convert("RGBA")
    assert any(p[:3] == (255, 0, 0) for p in img.getdata())
    assert list(color_map) == [keras.layers.Dense]
