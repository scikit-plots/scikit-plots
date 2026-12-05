.. Do not use here directive ``autosummary``

.. _visualkeras-python-api:

Python API
==========

The stable surface is what :mod:`scikitplot.visualkeras` exports: the views
(``layered_view``, ``graph_view``, ``functional_view``, ``lenet_view``,
``show``), their options classes (``LayeredOptions``, ``GraphOptions``,
``FunctionalOptions``, ``LenetOptions``), the preset tables
(``LAYERED_PRESETS``, ``GRAPH_PRESETS``, ``FUNCTIONAL_PRESETS``,
``LENET_PRESETS``, ``LAYERED_TEXT_CALLABLES``) and ``SpacingDummyLayer``.

The drawing code is upstream visualkeras, vendored in
``scikitplot.externals._visualkeras``; its other modules are internal and
follow upstream between releases.
