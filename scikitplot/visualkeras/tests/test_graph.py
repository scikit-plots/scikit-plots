import pytest

from ...externals._visualkeras import graph as _graph
from .. import graph_view


def test_graph_view(model):
    graph_view(model)


def test_graph_view_flattened_single_output(sequential_model):
    # VKR-GRAPH-001: a one-output model's flattened output must render.
    graph_view(sequential_model, inout_as_tensor=False)


def test_graph_view_flattened_several_outputs(functional_model):
    graph_view(functional_model, inout_as_tensor=False)


def _keras():
    return pytest.importorskip("keras")


def test_graph_view_flattened_dict_outputs():
    keras = _keras()
    i = keras.Input(shape=(4,))
    x = keras.layers.Dense(8)(i)
    model = keras.Model(i, {"score": keras.layers.Dense(1)(x), "cls": keras.layers.Dense(3)(x)})
    graph_view(model, inout_as_tensor=False)


def test_flattened_unknown_dimension_is_refused_with_advice():
    # One node per neuron needs every non-batch dimension known; the error
    # names the way out.
    keras = _keras()
    i = keras.Input(shape=(None, 8))
    model = keras.Model(i, keras.layers.Dense(2)(i))
    with pytest.raises(RuntimeError, match="inout_as_tensor"):
        graph_view(model, inout_as_tensor=False)


def _dense_chain(keras, units):
    inputs = keras.Input(shape=(4,))
    x = inputs
    for i, n in enumerate(units):
        x = keras.layers.Dense(n, name=f"dense_{n}_{i}")(x)
    return keras.Model(inputs, x)


def _record_ellipses(monkeypatch):
    drawn = []

    class Recording(_graph.Ellipses):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            drawn.append(self)

    monkeypatch.setattr(_graph, "Ellipses", Recording)
    return drawn


def test_only_truncated_layers_get_an_ellipsis(monkeypatch):
    # VKR-GRAPH-002 (patch graph.patch): the ellipsis was placed by index
    # alone, so a layer of 9 or 10 units (not truncated at 10) showed one.
    keras = _keras()
    drawn = _record_ellipses(monkeypatch)
    graph_view(_dense_chain(keras, [9, 10]), ellipsize_after=10)
    assert drawn == []
    graph_view(_dense_chain(keras, [9, 12]), ellipsize_after=10)
    assert len(drawn) == 1


@pytest.mark.parametrize("limit", [None, 0])
def test_no_limit_draws_every_unit(monkeypatch, limit):
    # ellipsize_after None or 0 means no truncation (upstream contract).
    keras = _keras()
    drawn = _record_ellipses(monkeypatch)
    graph_view(_dense_chain(keras, [12]), ellipsize_after=limit)
    assert drawn == []


def test_flattened_outputs_do_not_count_the_batch_axis():
    # VKR-GRAPH-004: a fixed batch size draws the same neurons as none.
    keras = _keras()
    fixed = keras.Input(shape=(3,), batch_size=4)
    free = keras.Input(shape=(3,))
    a = graph_view(keras.Model(fixed, keras.layers.Dense(2)(fixed)), inout_as_tensor=False)
    b = graph_view(keras.Model(free, keras.layers.Dense(2)(free)), inout_as_tensor=False)
    assert a.size == b.size


def test_a_layer_reused_by_another_model_renders():
    # VKR-GRAPH-003: the other model's inbound nodes must not leak in.
    keras = _keras()
    shared = keras.layers.Dense(3, name="shared")
    a = keras.Input(shape=(4,))
    keras.Model(a, keras.layers.Dense(1, name="h1")(shared(a)))
    b = keras.Input(shape=(4,))
    graph_view(keras.Model(b, keras.layers.Dense(2, name="h2")(shared(b))))


def test_the_same_model_renders_the_same_image():
    keras = _keras()
    a = keras.Input(shape=(4,), name="a")
    b = keras.Input(shape=(4,), name="b")
    x = keras.layers.Concatenate()([keras.layers.Dense(3)(a), keras.layers.Dense(3)(b)])
    model = keras.Model([a, b], keras.layers.Dense(1)(x))
    assert graph_view(model).tobytes() == graph_view(model).tobytes()
