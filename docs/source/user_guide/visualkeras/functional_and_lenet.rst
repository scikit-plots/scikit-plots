.. _visualkeras-functional-and-lenet:

Functional and LeNet views
==========================

:func:`functional_view` lays layers out in the order of the model's graph, so
branches, merges and several inputs or outputs stay readable. It shares the
layered view's box sizing and styling, and adds grouping and collapsing of
sub-graphs (see :class:`FunctionalOptions` and :data:`FUNCTIONAL_PRESETS`).

:func:`lenet_view` draws each feature map as a stack of planes, the style of
classic convolutional network figures; :class:`LenetOptions` and
:data:`LENET_PRESETS` configure it.

:func:`show` dispatches to any view by ``mode`` and accepts the same options
and presets, which is convenient when the view is chosen at run time.
