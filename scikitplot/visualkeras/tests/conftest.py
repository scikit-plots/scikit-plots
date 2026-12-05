import importlib.util
import os
from pathlib import Path

import pytest

# These tests load TensorFlow (or Keras on it) into the test process, and
# that is safe only in a session that loads nothing else native of the kind.
# With TensorFlow loaded first, a later import of triton (torch._dynamo,
# transformers, sentence-transformers) crashes the whole session with SIGSEGV
# and no Python error: tensorflow 2.21.0 with triton 3.8.0 (CI run
# 40244733381, which lost every result after 62 percent of the suite). So
# where triton is installed they run only in a session that declares itself
# a TensorFlow session; CI runs that session separately.
#
# The tests are skipped one by one (pytest_collection_modifyitems below), not
# by pytest.skip(allow_module_level=True) in this file: pytest loads the
# conftest of a directory given on the command line before collecting, and a
# skip raised there ends the whole session with exit status 1.
TENSORFLOW_SESSION_ENV = "SKPLT_TEST_TENSORFLOW"
_HERE = Path(__file__).resolve().parent


def _skip_reason():
    """Return why these tests cannot run in this session, or ``None``."""
    if (
        importlib.util.find_spec("triton") is not None
        and os.environ.get(TENSORFLOW_SESSION_ENV, "") != "1"
    ):
        return (
            "visualkeras tests load TensorFlow, which must not share a session "
            "with triton (torch, transformers); run them on their own: "
            f"{TENSORFLOW_SESSION_ENV}=1 python -m pytest scikitplot/visualkeras"
        )
    if (
        importlib.util.find_spec("tensorflow") is None
        and importlib.util.find_spec("keras") is None
    ):
        return "Required packages (tensorflow or keras) not available."
    return None


SKIP_REASON = _skip_reason()
HAS_TF = SKIP_REASON is None and importlib.util.find_spec("tensorflow") is not None
HAS_KERAS = SKIP_REASON is None and importlib.util.find_spec("keras") is not None

if HAS_TF:
    import tensorflow as tf
if HAS_KERAS:
    import keras


def pytest_collection_modifyitems(config, items):
    """Skip every test of this directory when :data:`SKIP_REASON` is set."""
    if SKIP_REASON is None:
        return
    marker = pytest.mark.skip(reason=SKIP_REASON)
    for item in items:
        if _HERE in Path(item.path).resolve().parents:
            item.add_marker(marker)


def get_functional_model(lib):
    shape_x = 48
    shape_y = 48

    input_img = lib.layers.Input(shape=(shape_x, shape_y, 1), name="input_1")  # input

    layer_1 = lib.layers.Conv2D(
        1, (1, 1), padding="same", activation="relu", name="layer_1_1"
    )(input_img)
    layer_1 = lib.layers.Conv2D(
        1, (3, 3), padding="same", activation="relu", name="layer_1_2"
    )(layer_1)

    layer_2 = lib.layers.Conv2D(
        1, (1, 1), padding="same", activation="relu", name="layer_2_1"
    )(input_img)
    layer_2 = lib.layers.Conv2D(
        1, (5, 5), padding="same", activation="relu", name="layer_2_2"
    )(layer_2)

    layer_3 = lib.layers.MaxPooling2D(
        (3, 3), strides=(1, 1), padding="same", name="layer_3_1"
    )(input_img)
    layer_3 = lib.layers.Conv2D(
        1, (1, 1), padding="same", activation="relu", name="layer_3_2"
    )(layer_3)

    input_img2 = lib.layers.Input(shape=(shape_x, shape_y, 1), name="input_2")  # input

    mid_1 = lib.layers.concatenate(
        [layer_1, layer_2, layer_3, input_img2], axis=3, name="concat"
    )

    flat_1 = lib.layers.Flatten(name="flatten")(mid_1)
    dense_1 = lib.layers.Dense(1, activation="relu", name="dense_1")(flat_1)
    dense_2 = lib.layers.Dense(1, activation="relu", name="dense_2")(dense_1)
    dense_3 = lib.layers.Dense(1, activation="relu", name="dense_3")(dense_2)
    output = lib.layers.Dense(1, activation="softmax", name="dense_4")(dense_3)

    model = lib.Model([input_img, input_img2], [output, mid_1])
    return model


def get_functional_model_with_nested(lib):
    shape_x = 48
    shape_y = 48

    input_img = lib.layers.Input(shape=(shape_x, shape_y, 1), name="input_1")  # input

    layer_1 = lib.layers.Conv2D(
        1, (1, 1), padding="same", activation="relu", name="layer_1_1"
    )(input_img)
    layer_1 = lib.layers.Conv2D(
        1, (3, 3), padding="same", activation="relu", name="layer_1_2"
    )(layer_1)

    layer_2 = lib.layers.Conv2D(
        1, (1, 1), padding="same", activation="relu", name="layer_2_1"
    )(input_img)
    layer_2 = lib.layers.Conv2D(
        1, (5, 5), padding="same", activation="relu", name="layer_2_2"
    )(layer_2)

    layer_3 = lib.layers.MaxPooling2D(
        (3, 3), strides=(1, 1), padding="same", name="layer_3_1"
    )(input_img)
    layer_3 = lib.layers.Conv2D(
        1, (1, 1), padding="same", activation="relu", name="layer_3_2"
    )(layer_3)

    input_img2 = lib.layers.Input(shape=(shape_x, shape_y, 1), name="input_2")  # input

    mid_1 = lib.layers.concatenate(
        [layer_1, layer_2, layer_3, input_img2], axis=3, name="concat"
    )

    flat_1 = lib.layers.Flatten(name="flatten")(mid_1)
    dense_1 = lib.layers.Dense(1, activation="relu", name="dense_1")(flat_1)
    dense_2 = lib.layers.Dense(1, activation="relu", name="dense_2")(dense_1)
    dense_3 = lib.layers.Dense(1, activation="relu", name="dense_3")(dense_2)

    # Nested subnet model
    subsubnet_in = lib.layers.Input(shape=(1,), name="sub_input")
    subsubnet_l1 = lib.layers.Dense(10, activation="relu", name="sub_dense_1")(
        subsubnet_in
    )
    subsubnet_l2 = lib.layers.Dense(10, activation="relu", name="sub_dense_2")(
        subsubnet_in
    )
    subsubnet_m1 = lib.layers.concatenate(
        [subsubnet_l1, subsubnet_l2], axis=1, name="sub_concatenate"
    )

    subsubnet_model = lib.Model([subsubnet_in], [subsubnet_m1], name="sub_model")

    # Fix: Extract the first element of the tuple returned by the nested model
    # sub_out = (output_tensor,)
    sub_out = subsubnet_model(dense_3)[0]  # Extracting the first output of the tuple
    output = lib.layers.Dense(1, activation="softmax", name="dense_4")(sub_out)

    model = lib.Model([input_img, input_img2], [output, mid_1])
    return model


def get_sequential_model(lib):
    image_size = 8
    model = lib.models.Sequential()
    model.add(
        lib.layers.InputLayer(input_shape=(image_size, image_size, 3), name="input")
    )
    model.add(lib.layers.ZeroPadding2D((1, 1), name="zero_padding"))
    model.add(lib.layers.Conv2D(64, activation="relu", kernel_size=(3, 3), name="conv"))
    model.add(lib.layers.MaxPooling2D((2, 2), strides=(2, 2), name="max_pooling"))
    model.add(lib.layers.Flatten(name="flatten"))
    model.add(lib.layers.Dense(1, activation="relu", name="dense_1"))
    model.add(lib.layers.Dropout(0.5, name="dropout"))
    model.add(lib.layers.Dense(1, activation="softmax", name="dense_2"))

    return model


def get_sequential_model_with_nested(lib):
    submodel = lib.models.Sequential()
    submodel.add(lib.layers.Dense(1, activation="relu", name="sub_dense_1"))
    submodel.add(lib.layers.Dropout(0.5, name="sub_dropout"))
    submodel.add(lib.layers.Dense(1, activation="relu", name="sub_dense_2"))

    image_size = 8
    model = lib.models.Sequential()
    model.add(
        lib.layers.InputLayer(input_shape=(image_size, image_size, 3), name="input")
    )
    model.add(lib.layers.ZeroPadding2D((1, 1), name="zero_padding"))
    model.add(lib.layers.Conv2D(64, activation="relu", kernel_size=(3, 3), name="conv"))
    model.add(lib.layers.MaxPooling2D((2, 2), strides=(2, 2), name="max_pooling"))
    model.add(lib.layers.Flatten(name="flatten"))
    model.add(lib.layers.Dense(1, activation="relu", name="dense_1"))
    model.add(lib.layers.Dropout(0.5, name="dropout"))
    model.add(submodel)
    model.add(lib.layers.Dense(1, activation="softmax", name="dense_2"))

    return model


def _backend_params(names):
    """
    Mark each model id as skipped when its library is not installed.

    An id ending in ``_tf`` (or containing ``_tf_``) needs TensorFlow; one
    with ``_keras`` needs standalone Keras. Without the mark a missing
    library surfaces as a fixture error (``NameError: tf``) rather than a
    skip, so a Keras-only session reported setup errors (VKR-TEST-001).
    """
    params = []
    for name in names:
        needs_tf = name.endswith("_tf") or "_tf_" in name
        available = HAS_TF if needs_tf else HAS_KERAS
        library = "tensorflow" if needs_tf else "keras"
        params.append(
            pytest.param(
                name,
                marks=pytest.mark.skipif(not available, reason=f"{library} is not installed"),
            )
        )
    return params


def pytest_generate_tests(metafunc):
    if "functional_model" in metafunc.fixturenames:
        metafunc.parametrize(
            "functional_model",
            _backend_params(["functional_model_tf", "functional_model_keras"]),
            indirect=True,
        )
    if "sequential_model" in metafunc.fixturenames:
        metafunc.parametrize(
            "sequential_model",
            _backend_params(["sequential_model_tf", "sequential_model_keras"]),
            indirect=True,
        )
    if "internal_model" in metafunc.fixturenames:
        metafunc.parametrize(
            "internal_model",
            _backend_params(["internal_functional_model_tf", "internal_sequential_model_tf"]),
            indirect=True,
        )
    if "model" in metafunc.fixturenames:
        metafunc.parametrize(
            "model",
            _backend_params(
                [
                    "sequential_model_tf",
                    "sequential_model_keras",
                    "functional_model_tf",
                    "functional_model_keras",
                    "sequential_model_tf_with_nested",
                    "sequential_model_keras_with_nested",
                    "functional_model_tf_with_nested",
                    "functional_model_keras_with_nested",
                ]
            ),
            indirect=True,
        )


def _get_models(request):
    if request.param == "functional_model_tf":
        return get_functional_model(tf.keras)
    if request.param == "functional_model_keras":
        return get_functional_model(keras)
    # Sequential ids build Sequential models (they used to build functional
    # ones, so no test ever drew a Sequential model).
    if request.param == "sequential_model_tf":
        return get_sequential_model(tf.keras)
    if request.param == "sequential_model_keras":
        return get_sequential_model(keras)

    if request.param in [
        "internal_functional_model_tf",
        "internal_sequential_model_tf",
    ]:
        import tensorflow.python as tf_python

        return get_functional_model(tf_python.keras)

    if request.param == "functional_model_tf_with_nested":
        return get_functional_model_with_nested(tf.keras)
    if request.param == "functional_model_keras_with_nested":
        return get_functional_model_with_nested(keras)
    if request.param == "sequential_model_tf_with_nested":
        return get_sequential_model_with_nested(tf.keras)
    if request.param == "sequential_model_keras_with_nested":
        return get_sequential_model_with_nested(keras)

    raise ValueError("invalid internal test config")


@pytest.fixture
def functional_model(request):
    return _get_models(request)


@pytest.fixture
def sequential_model(request):
    return _get_models(request)


@pytest.fixture
def internal_model(request):
    return _get_models(request)


@pytest.fixture
def model(request):
    return _get_models(request)
