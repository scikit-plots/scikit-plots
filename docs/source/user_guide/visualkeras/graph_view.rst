.. _visualkeras-graph-view:

Graph view
==========

:func:`graph_view` builds a connectivity-oriented representation from the Keras
model graph: one node per neuron of each dense or convolutional layer, joined by
connectors.

``ellipsize_after`` caps the nodes drawn per layer: a layer with more units than
the cap shows that many nodes, the second-to-last drawn as an ellipsis; a layer
at or below the cap shows every unit. ``None`` or ``0`` draws every unit.

With ``inout_as_tensor=False``, inputs and outputs are drawn one node per
scalar, so every non-batch dimension must be known; a model with an unknown
dimension is refused with an error that suggests ``inout_as_tensor=True``. The
batch axis is never counted.

Graph extraction depends on Keras/TensorFlow layer/node metadata whose internal
representation has changed across framework releases. Treat framework-version
compatibility as part of your visualization test matrix rather than assuming a
single graph traversal path works forever.
