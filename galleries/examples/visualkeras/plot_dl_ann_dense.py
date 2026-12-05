"""
visualkeras: Spam Dense example
==========================================

.. currentmodule:: scikitplot.visualkeras

An example showing the :py:func:`~scikitplot.visualkeras` function
used by a :py:class:`~tensorflow.keras.Model` model.
"""

# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

# %%

# visualkeras Need aggdraw tensorflow
# !pip install scikitplot[core, cpu]
# or
# !pip install aggdraw
# !pip install tensorflow
# python -c "import tensorflow as tf, google.protobuf as pb; print('tf', tf.__version__); print('protobuf', pb.__version__)"
# python -m pip check
# If Needed
# pip install -U "protobuf<6"
# pip install protobuf==5.29.4
import tensorflow as tf

# Clear any session to reset the state of TensorFlow/Keras
tf.keras.backend.clear_session()

import tensorflow.python as tf_python

# Clear any session to reset the state of TensorFlow/Keras
tf_python.keras.backend.clear_session()

# %%
model = tf_python.keras.models.Sequential()
model.add(tf_python.keras.layers.InputLayer(input_shape=(100,)))

# Add Dense layers
model.add(tf_python.keras.layers.Dense(64, activation="relu"))  # input_shape=(100,)
model.add(tf_python.keras.layers.Dense(32, activation="relu"))
model.add(tf_python.keras.layers.Dense(1, activation="sigmoid"))

# Compile the model
model.compile(optimizer="rmsprop", loss="binary_crossentropy", metrics=["accuracy"])
model.summary()

# %%
import matplotlib.pyplot as plt
from scikitplot import visualkeras

# %%
# Every view returns a ``PIL.Image.Image``; ``_show`` draws it with Matplotlib
# so the gallery captures it. ``_font`` is a TrueType font of a given size
# (Matplotlib's DejaVu Sans), for captions and legends.
from matplotlib import font_manager
from PIL import ImageFont


def _font(size):
    return ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)


def _show(image):
    plt.figure(figsize=(10, 10 * image.height / max(image.width, 1)))
    plt.imshow(image)
    plt.axis("off")
    plt.show()


# %%
img_spam = visualkeras.graph_view(
    model,
    # to_file="result_images/spam_dense_x.png",
)
_show(img_spam)

# %%
img_spam = visualkeras.layered_view(
    model,
    min_z=1,
    min_xy=1,
    max_z=4096,
    max_xy=4096,
    scale_z=1,
    scale_xy=1,
    font=_font(7),
    text_callable="name_shape",
    one_dim_orientation="x",
    # to_file="result_images/spam_dense_x.png",
)
_show(img_spam)

# %%
img_spam = visualkeras.layered_view(
    model,
    min_z=1,
    min_xy=1,
    max_z=4096,
    max_xy=4096,
    scale_z=1,
    scale_xy=1,
    font=_font(7),
    text_callable="name_shape",
    one_dim_orientation="y",
    # to_file="result_images/spam_dense_y.png",
)
_show(img_spam)

# %%
img_spam = visualkeras.layered_view(
    model,
    min_z=1,
    min_xy=1,
    max_z=4096,
    max_xy=4096,
    scale_z=1,
    scale_xy=1,
    font=_font(7),
    text_callable="name_shape",
    one_dim_orientation="z",
    # to_file="result_images/spam_dense_z.png",
)
_show(img_spam)

# %%
#
# .. tags::
#
#    model-type: classification
#    model-workflow: model building
#    plot-type: visualkeras
#    domain: neural network
#    level: beginner
#    purpose: showcase
