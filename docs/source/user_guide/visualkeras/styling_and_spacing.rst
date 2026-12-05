.. _visualkeras-styling-and-spacing:

Styling and spacing
===================

``color_map`` gives each layer class a fill and outline: the quick, coarse
option, matched by exact class. ``styles`` is the fine-grained one: rules keyed
by layer class or layer name, resolved along the class hierarchy, so a rule for
``Dense`` also styles a subclass of ``Dense`` and the subclass's own rule wins.
Neither mapping is modified by the views. Keep styling deterministic in
generated docs by using explicit colors/fonts/layout parameters where visual
diffs matter.

:class:`SpacingDummyLayer` is an identity Keras layer used only to introduce
visual separation; it is registered for Keras serialization, so a model that
holds one can be saved and loaded. Do not add spacing layers to a production
computational graph merely to obtain a nicer documentation image; build a
visualization-specific model when possible.
