.. _visualkeras-getting-started:

Getting started
===============

.. code-block:: python

   import scikitplot.visualkeras as visualkeras

   image = visualkeras.layered_view(model)  # a PIL.Image.Image
   image.save("model.png")  # or: visualkeras.layered_view(model, to_file="model.png")

Every view returns a :class:`PIL.Image.Image`. Display it with
``image.show()``, or in Matplotlib with ``plt.imshow(image)`` and
``plt.axis("off")``.

Choose the view by what the diagram must show:

* :func:`layered_view`: one box per layer, sized by its output shape; best for
  sequential and convolutional models.
* :func:`graph_view`: neurons and their connections; best for small dense
  networks and branching models.
* :func:`functional_view`: a layered diagram that follows the model's graph,
  for models with branches, merges and several inputs or outputs.
* :func:`lenet_view`: feature maps as stacked planes, in the style of classic
  CNN figures.
* :func:`show`: one entry point for all of them, chosen by ``mode``.

Each view takes an options object (:class:`LayeredOptions`,
:class:`GraphOptions`, :class:`FunctionalOptions`, :class:`LenetOptions`) or a
named ``preset`` from :data:`LAYERED_PRESETS` and its siblings; keyword
arguments given in the call override both.
