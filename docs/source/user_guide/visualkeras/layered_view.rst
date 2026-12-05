.. _visualkeras-layered-view:

Layered view
============

:func:`layered_view` represents layers as scaled boxes and is especially useful
for convolutional architectures. Controls include minimum/maximum rendered
sizes, x/y/z scaling, ``sizing_mode`` (``accurate``, ``capped``, ``balanced``,
``logarithmic``, ``relative``), layer type/index ignore lists, colors and
``styles``, spacing, padding, legends, captions and ``to_file``.

In this view ``z`` runs left to right, ``y`` is the height and ``x`` the depth
drawn by the volume effect. ``one_dim_orientation`` (``'x'``, ``'y'`` or
``'z'``) chooses the axis of a one-dimensional layer such as ``Dense``; any
other value is refused.

Captions come from ``text_callable``: one of the presets in
:data:`LAYERED_TEXT_CALLABLES` (``name``, ``name_shape``, ``shape``,
``type``) or your own callable.

Visual dimensions are explanatory encodings, not literal physical tensor
sizes. Extreme tensor dimensions are intentionally clipped/scaled to keep the
figure usable. An unknown dimension (a variable-length sequence, an image of
any size) is drawn at the minimum size, and a layer with several outputs by its
first. When exact shapes matter, include text labels or a separate model
summary.
