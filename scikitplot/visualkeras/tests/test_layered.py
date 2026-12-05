import warnings

import pytest

from .. import layered_view


def test_layered_view(model):
    layered_view(model)


def _warning_texts(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [str(w.message) for w in caught]


def test_default_call_does_not_warn_about_the_deprecated_offset(sequential_model):
    # VKR-LAY-001 (patch layered/01): the default (15) is non-zero, so every
    # call warned.
    texts = _warning_texts(lambda: layered_view(sequential_model))
    assert not [t for t in texts if "legend_text_spacing_offset" in t]


def test_passing_the_deprecated_offset_warns(sequential_model):
    texts = _warning_texts(lambda: layered_view(sequential_model, legend_text_spacing_offset=15))
    assert [t for t in texts if "legend_text_spacing_offset parameter is deprecated" in t]


def _keras():
    return pytest.importorskip("keras")


@pytest.mark.parametrize("shape", [(None, 8), (None, None, 3)])
def test_unknown_dimensions_render(shape):
    # VKR-SHAPE-002: an unknown dimension (variable length, unsized image).
    keras = _keras()
    i = keras.Input(shape=shape)
    x = keras.layers.LSTM(4, return_sequences=True)(i) if len(shape) == 2 else keras.layers.Conv2D(4, 3)(i)
    layered_view(keras.Model(i, x), legend=True, show_dimension=True)


def test_a_layer_with_several_outputs_renders():
    keras = _keras()
    i = keras.Input(shape=(5, 3))
    seq, h, c = keras.layers.LSTM(4, return_sequences=True, return_state=True)(i)
    model = keras.Model(i, keras.layers.Concatenate()([keras.layers.Flatten()(seq), h, c]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "Multi-output layer detected"
        layered_view(model)


def test_orientation_is_validated(sequential_model):
    # Patch layer_utils.patch: any other value drew as 'z'.
    with pytest.raises(ValueError, match="one_dim_orientation"):
        layered_view(sequential_model, one_dim_orientation="w")


def test_each_orientation_draws_one_dimensional_layers_differently():
    # Patch layer_utils.patch: 'x' was documented but drew as 'z'. In the
    # layered view 'z' runs left to right, 'y' is the height and 'x' the
    # depth drawn by the volume effect.
    keras = _keras()
    i = keras.Input(shape=(4,))
    model = keras.Model(i, keras.layers.Dense(40)(i))
    x, y, z = (layered_view(model, one_dim_orientation=o).size for o in "xyz")
    assert len({x, y, z}) == 3
    assert z[0] > x[0] and z[0] > y[0]  # 'z' is the widest
    assert y[1] > x[1] > z[1]  # 'y' the tallest; 'x' adds depth over 'z'


def test_nothing_left_to_draw_is_an_error():
    # VKR-EMPTY-001 (patch layered/02): upstream raised OverflowError.
    keras = _keras()
    i = keras.Input(shape=(4,))
    model = keras.Model(i, keras.layers.Dense(2)(i))
    with pytest.raises(ValueError, match="no layer to draw"):
        layered_view(model, type_ignore=[keras.layers.Dense, keras.layers.InputLayer])


def test_styles_cover_subclasses_and_color_map_is_not_modified():
    # VKR-STYLE-001: ``styles`` follows the class hierarchy; ``color_map``
    # is the coarse exact-class option. Neither mapping is changed.
    keras = _keras()

    class MyDense(keras.layers.Dense):
        pass

    i = keras.Input(shape=(4,))
    model = keras.Model(i, MyDense(2)(i))
    styles = {keras.layers.Dense: {"fill": (255, 0, 0, 255)}}
    color_map = {keras.layers.Dense: {"fill": (0, 0, 255, 255)}}
    img = layered_view(model, styles=styles, color_map=color_map).convert("RGBA")
    assert (255, 0, 0, 255) in set(img.getdata())
    assert list(styles) == [keras.layers.Dense]
    assert list(color_map) == [keras.layers.Dense]
