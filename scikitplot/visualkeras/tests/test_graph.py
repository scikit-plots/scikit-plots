from types import SimpleNamespace

import pytest

from .. import _graph
from .._graph import _output_shapes, graph_view


def test_graph_view(model):
    graph_view(model)


def test_graph_view_flattened_single_output(sequential_model):
    # VKR-GRAPH-001: a one-output model has output_shape=(None, units), and
    # output_shape[0] (None) was taken as the first output's shape.
    graph_view(sequential_model, inout_as_tensor=False, show_fig=False)


def test_graph_view_flattened_several_outputs(functional_model):
    graph_view(functional_model, inout_as_tensor=False, show_fig=False)


def test_output_shapes_one_per_output():
    one = SimpleNamespace(outputs=[SimpleNamespace(shape=(None, 3))], output_shape=(None, 3))
    assert _output_shapes(one) == [(None, 3)]
    two = SimpleNamespace(outputs=[SimpleNamespace(shape=(None, 3)), SimpleNamespace(shape=(None, 4, 5))])
    assert _output_shapes(two) == [(None, 3), (None, 4, 5)]


@pytest.mark.parametrize(("value", "error"), [(0, ValueError), (-1, ValueError), (True, TypeError), (2.5, TypeError)])
def test_ellipsize_after_is_validated(value, error):
    with pytest.raises(error, match="ellipsize_after"):
        graph_view(object(), ellipsize_after=value, show_fig=False)


def _dense_chain(keras, units):
    inputs = keras.Input(shape=(4,))
    x = inputs
    for i, n in enumerate(units):
        x = keras.layers.Dense(n, name=f"dense_{n}_{i}")(x)
    return keras.Model(inputs, x)


def test_only_truncated_layers_get_an_ellipsis(monkeypatch):
    # VKR-GRAPH-002: the ellipsis was placed by index alone, so a layer of
    # 9 or 10 units (not truncated at 10) was drawn as truncated.
    keras = pytest.importorskip("keras")
    drawn = []

    class Recording(_graph.Ellipses):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            drawn.append(self)

    monkeypatch.setattr(_graph, "Ellipses", Recording)
    graph_view(_dense_chain(keras, [9, 10]), ellipsize_after=10, show_fig=False)
    assert drawn == []
    graph_view(_dense_chain(keras, [9, 12]), ellipsize_after=10, show_fig=False)
    assert len(drawn) == 1


def test_flattened_outputs_do_not_count_the_batch_axis(monkeypatch):
    keras = pytest.importorskip("keras")
    units = []
    real = _graph.DummyLayer

    class Recording(real):
        def __init__(self, name, units_=None, **kwargs):
            units.append(units_)
            super().__init__(name, units_, **kwargs)

    monkeypatch.setattr(_graph, "DummyLayer", Recording)
    i = keras.Input(shape=(3,), batch_size=4)
    graph_view(keras.Model(i, keras.layers.Dense(2)(i)), inout_as_tensor=False, show_fig=False)
    assert units == [2]


def test_a_layer_reused_by_another_model_renders():
    keras = pytest.importorskip("keras")
    shared = keras.layers.Dense(3, name="shared")
    a = keras.Input(shape=(4,))
    keras.Model(a, keras.layers.Dense(1, name="h1")(shared(a)))
    b = keras.Input(shape=(4,))
    graph_view(keras.Model(b, keras.layers.Dense(2, name="h2")(shared(b))), show_fig=False)


def test_the_same_model_renders_the_same_image():
    keras = pytest.importorskip("keras")
    a = keras.Input(shape=(4,), name="a")
    b = keras.Input(shape=(4,), name="b")
    x = keras.layers.Concatenate()([keras.layers.Dense(3)(a), keras.layers.Dense(3)(b)])
    model = keras.Model([a, b], keras.layers.Dense(1)(x))
    assert graph_view(model, show_fig=False).tobytes() == graph_view(model, show_fig=False).tobytes()
