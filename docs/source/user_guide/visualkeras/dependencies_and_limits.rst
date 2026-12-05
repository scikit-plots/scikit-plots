.. _visualkeras-dependencies-and-limits:

Dependencies and limits
=======================

Pillow, NumPy and aggdraw are required. Keras or TensorFlow is needed to build
the model you draw; importing :mod:`scikitplot.visualkeras` loads it when it is
installed (about the cost of importing Keras itself) and works without it.

The drawing code is the upstream visualkeras project, vendored at a pinned
commit with small, single-purpose patches (``tools/submodules/patches/
visualkeras/``) for defects found here. Treat representative gallery output as
examples, not proof that every custom layer/framework version is supported.

Large models can create very large images or unreadable graphs: a 200-layer
dense network drawn with :func:`graph_view` is tens of thousands of pixels
wide. Use filtering, scaling, ``ellipsize_after`` and focused sub-model
diagrams when a single “whole network” picture stops communicating useful
structure.
