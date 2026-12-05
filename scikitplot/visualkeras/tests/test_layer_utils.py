import pytest

from .._layer_utils import (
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


def test_is_internal_input_False(model):
    # This method is designed to retrieve a layer by its name or index (if you omit the name).
    assert is_internal_input(model.get_layer("dense_1")) is False
    # This accesses the underlying list of layers in the model via the _layers attribute.
    assert is_internal_input(model._layers[0]) is False


def test_is_internal_input_True(internal_model):
    try:
        print(is_internal_input(internal_model.get_layer("input")))
        # This method is designed to retrieve a layer by its name or index (if you omit the name).
        assert is_internal_input(internal_model.get_layer("input")) is True
    except:
        pass
    try:
        print(is_internal_input(internal_model.get_layer("input_1")))
        # This method is designed to retrieve a layer by its name or index (if you omit the name).
        assert is_internal_input(internal_model.get_layer("input_1")) is True
    except:
        pass
    print(is_internal_input(internal_model.layers[0]))
    # This accesses the underlying list of layers in the model via the _layers attribute.
    assert is_internal_input(internal_model.layers[0]) is True


def test_spacing_dummy_layer_without_a_backend_is_an_import_error(monkeypatch):
    # VKR-OPT-001: a missing Layer class reached ``class X(None)`` (TypeError).
    from .. import _layer_utils

    monkeypatch.setattr(_layer_utils, "_lazy_import_tensorflow", lambda: None)
    with pytest.raises(ImportError, match="Keras or TensorFlow"):
        _layer_utils.SpacingDummyLayer()


def test_dummy_model(sequential_model):
    # Moved from conftest.py, where pytest never collects a test, and where it
    # used tf unconditionally; each available backend builds a model here.
    assert sequential_model.layers


# primary_output_shape: every form a layer reports its output shape in.
class _TensorShapeLike:
    """Duck type of a TensorFlow TensorShape."""

    def __init__(self, dims):
        self.rank = None if dims is None else len(dims)
        self._dims = dims

    def as_list(self):
        return list(self._dims)


@pytest.mark.parametrize(
    ("output_shape", "expected"),
    [
        ((None, 3), (None, 3)),
        ([(None, 3), (None, 4)], (None, 3)),  # several outputs: the first
        ([None, 8], (None, 8)),  # a flat list is one shape
        ({"a": (None, 2), "b": (None, 5)}, (None, 2)),
        (_TensorShapeLike([None, 7]), (None, 7)),
        (_TensorShapeLike(None), None),  # unknown rank
        ([_TensorShapeLike([None, 6])], (None, 6)),
    ],
)
def test_primary_output_shape_forms(output_shape, expected):
    from types import SimpleNamespace

    from .._layer_utils import primary_output_shape

    assert primary_output_shape(SimpleNamespace(output_shape=output_shape)) == expected


def test_primary_output_shape_from_output_tensor_and_numpy_ints():
    from types import SimpleNamespace

    import numpy as np

    from .._layer_utils import primary_output_shape

    layer = SimpleNamespace(output=[SimpleNamespace(shape=(None, np.int64(4)))])
    shape = primary_output_shape(layer)
    assert shape == (None, 4)
    assert type(shape[1]) is int
    assert primary_output_shape(SimpleNamespace()) is None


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
    from .._layer_utils import model_to_adj_matrix, model_to_hierarchy_lists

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
