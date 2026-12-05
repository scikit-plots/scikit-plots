import numpy as np
import pytest

from ...externals._visualkeras.layer_utils import (
    find_input_layers,
    find_layer_by_id,
    find_layer_by_name,
    find_output_layers,
    get_incoming_layers,
    get_outgoing_layers,
    is_internal_input,
)


def test_get_incoming_layers(functional_model):
    assert len(list(get_incoming_layers(functional_model.get_layer("input_1")))) == 0

    assert list(get_incoming_layers(functional_model.get_layer("layer_1_1"))) == [
        functional_model.get_layer("input_1")
    ]

    assert list(get_incoming_layers(functional_model.get_layer("concat"))) == [
        functional_model.get_layer("layer_1_2"),
        functional_model.get_layer("layer_2_2"),
        functional_model.get_layer("layer_3_2"),
        functional_model.get_layer("input_2"),
    ]


def test_get_outgoing_layers(functional_model):
    # Test case: no outgoing layers for 'dense_4'
    assert len(list(get_outgoing_layers(functional_model.get_layer("dense_4")))) == 0

    # Test case: outgoing layers from 'input_1' should be 'layer_1_1', 'layer_2_1', and 'layer_3_1'
    assert list(get_outgoing_layers(functional_model.get_layer("input_1"))) == [
        functional_model.get_layer("layer_1_1"),
        functional_model.get_layer("layer_2_1"),
        functional_model.get_layer("layer_3_1"),
    ]

    # Test case: outgoing layers from 'concat' should be 'flatten'
    assert list(get_outgoing_layers(functional_model.get_layer("concat"))) == [
        functional_model.get_layer("flatten")
    ]


def test_find_layer_by_id(functional_model):
    assert find_layer_by_id(functional_model, 0) is None

    layer = functional_model.get_layer("dense_1")
    assert find_layer_by_id(functional_model, id(layer)) == layer


def test_find_layer_by_name(functional_model):
    assert find_layer_by_name(
        functional_model, "input_1"
    ) == functional_model.get_layer("input_1")


def test_find_input_layers(functional_model):
    assert list(find_input_layers(functional_model)) == [
        functional_model.get_layer("input_1"),
        functional_model.get_layer("input_2"),
    ]


def test_find_output_layers(functional_model):
    assert list(find_output_layers(functional_model)) == [
        functional_model.get_layer("dense_4"),
        functional_model.get_layer("concat"),
    ]


def _input_layers(model):
    from ...externals._visualkeras.layer_utils import get_layers

    # get_layers reads whichever layer container this Keras version has.
    return [layer for layer in get_layers(model) if type(layer).__name__ == "InputLayer"]


def test_is_internal_input_False(model):
    # A computing layer is never an input node.
    assert is_internal_input(model.get_layer("dense_1")) is False


def test_input_layers_are_internal_inputs(model):
    # Upstream contract: every InputLayer (Keras 2, Keras 3, tf.keras) is an
    # input node, so its neurons can be drawn with inout_as_tensor=False.
    inputs = _input_layers(model)
    assert inputs
    assert all(is_internal_input(layer) for layer in inputs)


def test_is_internal_input_True(internal_model):
    # Rewritten: it used to wrap its assertions in a bare ``except: pass``.
    inputs = _input_layers(internal_model)
    assert inputs
    assert all(is_internal_input(layer) is True for layer in inputs)


def test_spacing_dummy_layer_is_a_backend_layer():
    # With Keras or TensorFlow installed the spacing layer is a real Layer
    # (upstream falls back to a placeholder class only when neither is).
    keras = pytest.importorskip("keras")
    from .. import SpacingDummyLayer

    assert isinstance(SpacingDummyLayer(spacing=7), keras.layers.Layer)
    assert SpacingDummyLayer(spacing=7).spacing == 7


def test_dummy_model(sequential_model):
    # Moved from conftest.py, where pytest never collects a test, and where it
    # used tf unconditionally; each available backend builds a model here.
    assert sequential_model.layers


# extract_primary_shape: every form a layer reports its output shape in.
class _TensorShapeLike:
    """Duck type of a TensorFlow TensorShape (``as_list`` fails for unknown rank)."""

    def __init__(self, dims):
        self._dims = dims

    def as_list(self):
        if self._dims is None:
            raise ValueError("unknown rank")
        return list(self._dims)


@pytest.mark.parametrize(
    ("output_shape", "expected"),
    [
        ((None, 3), (None, 3)),
        ([(None, 3), (None, 4)], (None, 3)),  # several outputs: the first
        ([None, 8], (None, 8)),  # a flat list is one shape
        ({"a": (None, 2), "b": (None, 5)}, (None, 2)),
        (_TensorShapeLike([None, 7]), (None, 7)),
        (_TensorShapeLike(None), (None, 1)),  # unknown rank: a placeholder
        ([_TensorShapeLike([None, 6])], (None, 6)),
        (None, (None, 1)),
        ([], (None, 1)),
        ((None, np.int64(4)), (None, 4)),  # NumPy dimensions compare as ints
    ],
)
def test_extract_primary_shape_forms(output_shape, expected):
    import warnings

    from ...externals._visualkeras.layer_utils import extract_primary_shape

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # placeholders and dropped outputs warn
        assert tuple(extract_primary_shape(output_shape)) == expected


def test_spacing_layer_saves_and_loads(tmp_path):
    keras = pytest.importorskip("keras")
    from .. import SpacingDummyLayer

    model = keras.Sequential([keras.Input(shape=(4,)), keras.layers.Dense(3), SpacingDummyLayer(spacing=20), keras.layers.Dense(1)])
    path = tmp_path / "model.keras"
    model.save(path)
    loaded = keras.models.load_model(path)
    assert loaded.layers[1].spacing == 20
    # One class for every spacing layer of one backend.
    assert type(SpacingDummyLayer()) is type(SpacingDummyLayer(spacing=5))


def test_a_layer_reused_by_another_model_is_scoped_to_this_model():
    # Inbound nodes of the other model must not enter this model's graph.
    keras = pytest.importorskip("keras")
    from ...externals._visualkeras.layer_utils import model_to_adj_matrix, model_to_hierarchy_lists

    shared = keras.layers.Dense(3, name="shared")
    a = keras.Input(shape=(4,))
    keras.Model(a, keras.layers.Dense(1, name="h1")(shared(a)))
    b = keras.Input(shape=(4,))
    model = keras.Model(b, keras.layers.Dense(2, name="h2")(shared(b)))
    mapping, adj = model_to_adj_matrix(model)
    assert adj.shape == (3, 3)
    assert len(mapping) == 3
    names = [[layer.name for layer in level] for level in model_to_hierarchy_lists(model, mapping, adj)]
    assert names[1:] == [["shared"], ["h2"]]
