.. _visualkeras-troubleshooting:

Troubleshooting
===============

Unknown or missing shape
   Some custom/lazy layers do not expose a usable output shape at visualization
   time. Build/call the model as appropriate or provide labels that do not
   require unavailable shape metadata.

``neuron rendering requires known positive non-batch dimensions``
   :func:`graph_view` with ``inout_as_tensor=False`` draws one node per scalar,
   which needs every dimension known. Use ``inout_as_tensor=True``.

``Unknown text_callable preset``
   Use a name from :data:`LAYERED_TEXT_CALLABLES` (``name``, ``name_shape``,
   ``shape``, ``type``) or pass a callable.

``layered_view has no layer to draw``
   Every layer is ignored by ``type_ignore``/``index_ignore``; keep at least one.

Graph edges missing after framework upgrade
   Verify Keras/TensorFlow compatibility and layer-node traversal rather than
   changing graph layout parameters first.

Text/font errors
   Confirm the selected font exists in the documentation/runtime environment.
   Avoid embedding machine-specific font paths in reusable examples.

Image too large
   Reduce scale, ignore non-essential layers, lower ``ellipsize_after``, or
   render a selected sub-model.
