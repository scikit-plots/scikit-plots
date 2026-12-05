"""
Architecture diagrams of Keras models.

:py:mod:`scikitplot.visualkeras` draws a Keras model as a diagram and returns
it as a :class:`PIL.Image.Image`:

* :func:`layered_view`: one box per layer, sized by its output shape;
* :func:`graph_view`: neurons and connections, for small dense networks;
* :func:`functional_view`: a graph-aware layered diagram for branching models;
* :func:`lenet_view`: feature maps drawn as stacked planes;
* :func:`show`: one entry point for every view, by ``mode``.

Each view takes an options object (:class:`LayeredOptions`,
:class:`GraphOptions`, :class:`FunctionalOptions`, :class:`LenetOptions`) or
a named preset, and ``to_file`` saves the image. :class:`SpacingDummyLayer`
adds a visual gap between layers.

Notes
-----
**User notes.** Pillow, NumPy and aggdraw are required; a Keras model needs
Keras or TensorFlow. Display the returned image with ``image.show()``, or in
Matplotlib with ``plt.imshow(image)``.

**Developer notes.** The drawing code is upstream visualkeras, vendored
unchanged apart from package-relative imports, ``from __future__ import
annotations``, the repository's text rules and the patches under
``tools/submodules/patches/visualkeras/`` (one per upstream file, or a
folder of numbered parts for a large one). Refresh it with ``make
visualkeras`` in ``tools/``; ``scikitplot/externals/_visualkeras/
vendor.lock.json`` records the commit. This module only re-exports it.
"""

from __future__ import annotations

from .._testing._pytesttester import PytestTester
from ..externals._visualkeras import (
    FUNCTIONAL_PRESETS,
    GRAPH_PRESETS,
    LAYERED_PRESETS,
    LAYERED_TEXT_CALLABLES,
    LENET_PRESETS,
    FunctionalOptions,
    GraphOptions,
    LayeredOptions,
    LenetOptions,
    SpacingDummyLayer,
    __version__,
    functional_view,
    graph_view,
    layered_view,
    lenet_view,
    show,
)

test = PytestTester(__name__)
del PytestTester

__all__ = [
    "FUNCTIONAL_PRESETS",
    "GRAPH_PRESETS",
    "LAYERED_PRESETS",
    "LAYERED_TEXT_CALLABLES",
    "LENET_PRESETS",
    "FunctionalOptions",
    "GraphOptions",
    "LayeredOptions",
    "LenetOptions",
    "SpacingDummyLayer",
    "functional_view",
    "graph_view",
    "layered_view",
    "lenet_view",
    "show",
]
