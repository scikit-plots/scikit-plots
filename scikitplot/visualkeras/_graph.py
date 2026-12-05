# scikitplot/visualkeras/_graph.py
# pylint: disable=import-error
# pylint: disable=broad-exception-caught
# pylint: disable=logging-fstring-interpolation

"""visualkeras _graph.py"""

from __future__ import annotations

import logging
from math import ceil
from typing import TYPE_CHECKING

# import aggdraw
# from PIL import Image
import numpy as np

from .._compat.optional_deps import LazyImport
from .._docstrings import _docstring
from ..utils._pil import get_font, save_image_pil_decorator
from ._layer_utils import *
from ._utils import *
from ._utils import style_for

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    # Only imported during type checking
    from typing import (
        Optional,
        TypeVar,
        Union,
    )

    import aggdraw
    from PIL import Image  # for type hints only
else:
    # Lazy imports at runtime – heavy deps only loaded on first use
    aggdraw = LazyImport("aggdraw", package=None, default=None, error="raise")
    PIL = LazyImport("PIL", package=None, default=None, error="raise")

    Image = LazyImport("PIL.Image", package=None, default=None, error="raise")
    ImageColor = LazyImport("PIL.ImageColor", package=None, default=None, error="raise")
    ImageDraw = LazyImport("PIL.ImageDraw", package=None, default=None, error="raise")
    ImageFont = LazyImport("PIL.ImageFont", package=None, default=None, error="raise")

# Optionally, matplotlib here as well if needed at runtime
matplotlib = LazyImport("matplotlib", package=None, default=None, error="raise")

## Define __all__ to specify the public interface of the module
__all__ = [
    "graph_view",
]


def _output_shapes(model) -> list:
    """
    Return one shape per entry of ``model.outputs``.

    Parameters
    ----------
    model : keras.Model
        A built model.

    Returns
    -------
    list of tuple
        The shape of each output tensor, in the order of ``model.outputs``.

    Notes
    -----
    **Developer notes.** ``model.output_shape`` is a single tuple such as
    ``(None, units)`` for a one-output model and a list of tuples only for
    several outputs, so indexing it by output position picks a dimension
    (``None``) for a one-output model. Each output tensor's own ``shape`` is
    the same information without that ambiguity, in Keras 2 and 3.
    """
    return [tuple(output.shape) for output in model.outputs]


def _draw_connector(
    draw: "aggdraw.Draw",
    start_node: object,
    end_node: object,
    color: "Union[str, tuple[int, int, int]]",
    width: int,
) -> None:
    """
    Draw a connector line between two nodes on a canvas.

    Parameters
    ----------
    draw : aggdraw.Draw
        The drawing context used to render the connector.

    start_node : object
        The node to start the connector from. The object should have
        `x2`, `y1`, and `y2` attributes that define the position of the node.

    end_node : object
        The node to end the connector at. The object should have
        `x1`, `y1`, and `y2` attributes that define the position of the node.

    color : str or tuple of int
        The color of the connector line. Accepts a hex string (e.g. "#FF0000")
        or an RGB tuple (e.g. (255, 0, 0)).

    width : int
        Width of the connector line in pixels.

    Returns
    -------
    None

    Raises
    ------
    AttributeError
        If any of the required attributes are missing in start_node or end_node.

    Notes
    -----
    The connector is drawn as a straight line from the center of the vertical edges
    of the start and end nodes.
    """

    # Check if the start_node and end_node have the required attributes
    for node, attrs in [
        (start_node, ("x2", "y1", "y2")),
        (end_node, ("x1", "y1", "y2")),
    ]:
        for attr in attrs:
            if not hasattr(node, attr):
                raise AttributeError(f"{node} is missing required attribute '{attr}'")

    # Create a Pen object with specified color and width for the line
    pen = aggdraw.Pen(color, width)

    # Calculate the center of the vertical edges of the start node
    x1 = start_node.x2
    y1 = start_node.y1 + (start_node.y2 - start_node.y1) / 2

    # Calculate the center of the vertical edges of the end node
    x2 = end_node.x1
    y2 = end_node.y1 + (end_node.y2 - end_node.y1) / 2

    # Draw a line from the center of the start node to the center of the end node
    draw.line([x1, y1, x2, y2], pen)


@save_image_pil_decorator
@_docstring.interpd
def graph_view(
    model,
    to_file: "Optional[str]" = None,
    color_map: 'Optional["dict"]' = None,
    node_size: int = 50,
    background_fill: "any" = "white",
    padding: int = 10,
    layer_spacing: int = 250,
    node_spacing: int = 10,
    connector_fill: "any" = "gray",
    connector_width: int = 1,
    ellipsize_after: int = 10,
    inout_as_tensor: bool = True,
    show_neurons: bool = True,
    backend: "Optional[Union[bool,str]]" = None,
    show_os_viewer: bool = False,
    show_fig: bool = True,
    save_fig: bool = False,
    save_fig_filename: str = "",
    overwrite: bool = True,
    add_timestamp=False,
    verbose: bool = False,
    **kwargs,
) -> "PIL.Image.Image | matplotlib.image.AxesImage": # type: ignore
    """
    Generates an architectural visualization for a given linear Keras
    :py:class:`~tensorflow.keras.Model` model
    (i.e., one input and output tensor for each layer) in graph style.

    Parameters
    ----------
    model : tensorflow.keras.Model
        A Keras :py:class:`~tensorflow.keras.Model` model to be visualized.
    to_file : str, optional
        Path to the file where the generated image will be saved.
        The file type is inferred from the file extension.
        If None, the image is not saved.

        .. versionchanged:: 0.4.0
            The `to_file` is now deprecated, and will be removed in a future release.
            Users are encouraged to use `'save_fig'` and `'save_fig_filename'`
            instead for improved compatibility.
    color_map : dict, optional
        A dictionary defining the fill and outline colors for each layer type.
        Layers not specified will use default (None uses default colors).
    node_size : int, optional
        The size (in pixels) of each node (default is 50).
    background_fill : str or tuple, optional
        Background color of the image (default is "white").
        Can be a string or a tuple (R, G, B, A).
    padding : int, optional
        Padding before and after layers (default is 10).
        Distance (in pixels) before the first and
        after the last layer in the visualization.
    layer_spacing : int, optional
        Horizontal spacing (in pixels) between consecutive layers (default is 250).
    node_spacing : int, optional
        Horizontal spacing (in pixels) between nodes within the layer (default is 10).
    connector_fill : str or tuple, optional
        Color of connectors between layers (default is "gray").
        Can be a string or a tuple (R, G, B, A).
    connector_width : int, optional
        Line width (in pixels) of the connectors between nodes (default is 1).
    ellipsize_after : int, optional
        Maximum number of neurons per layer to visualize, at least 1.
        A layer with more neurons than this shows that many nodes, the
        second-to-last drawn as an ellipsis for the neurons left out; a
        layer with at most this many shows every neuron (default is 10).
    inout_as_tensor : bool, optional
        If True, one input and output node will be created for each tensor.
        If False, tensors will be flattened, and one node for each scalar will be created
        (e.g., a tensor with shape (10, 10) will be represented by 100 nodes)
        (default is True).
    show_neurons : bool, optional
        If True, each neuron in supported layers will be represented as a node
        (subject to `ellipsize_after` limit).
        If False, each layer is represented by a single node
        (default is True).
    **kwargs : dict
        Generic keyword arguments.

    Other Parameters
    ----------------
    %(_save_image_pil_kwargs_doc)s

    Returns
    -------
    PIL.Image.Image or matplotlib.image.AxesImage
        The generated image visualizing the model's architecture.

    Raises
    ------
    TypeError
        If ``ellipsize_after`` is not an int.
    ValueError
        If ``ellipsize_after`` is less than 1.
    """
    if color_map is None:
        color_map = {}
    if isinstance(ellipsize_after, bool) or not isinstance(ellipsize_after, int):
        raise TypeError(f"ellipsize_after must be an int, got {ellipsize_after!r}")
    if ellipsize_after < 1:
        raise ValueError(f"ellipsize_after must be at least 1, got {ellipsize_after}")

    # Iterate over the model to compute bounds and generate boxes
    # Initialize variables for storing layer details
    layers = []
    layer_y = []

    # Determine output names compatible with both Keras versions
    # Get output names based on Keras version
    output_names = []
    if hasattr(model, "output_names"):
        # Older versions of Keras
        output_names = model.output_names
    else:
        # Newer versions of Keras
        for output in model.outputs:
            if hasattr(output, "_keras_history"):
                # Get the layer that produced the output
                layer = output._keras_history[0]
                output_names.append(layer.name)
            else:
                # Fallback
                # Use the tensor's name or a default name if keras_history is not available
                output_names.append(
                    getattr(output, "name", f"output_{len(output_names)}")
                )

    # Attach helper layers
    # Generate adjacency matrix and hierarchy for layers
    id_to_num_mapping, adj_matrix = model_to_adj_matrix(model)
    model_layers = model_to_hierarchy_lists(model, id_to_num_mapping, adj_matrix)

    # Add fake output layers as dummy layers
    shapes = None if inout_as_tensor else _output_shapes(model)
    model_layers.append(
        [
            DummyLayer(
                output_names[i],
                # Neurons per sample: the batch axis is not counted.
                None if inout_as_tensor else self_multiply(shapes[i][1:]),
            )
            for i in range(len(model.outputs))
        ]
    )
    id_to_num_mapping, adj_matrix = augment_output_layers(
        model, model_layers[-1], id_to_num_mapping, adj_matrix
    )

    # Create the architecture visualization
    # Starting X position for the layers
    current_x = padding  # + input_label_size[0] + text_padding
    id_to_node_list_map = {}

    # Iterate over the layers to place nodes and calculate positions
    for _, layer_list in enumerate(model_layers):
        current_y = 0
        nodes = []
        for layer in layer_list:
            is_box = True
            units = 1

            # Determine whether the layer represents neurons or is a box
            if show_neurons:
                if hasattr(layer, "units"):
                    is_box = False
                    units = layer.units
                elif hasattr(layer, "filters"):
                    is_box = False
                    units = layer.filters
                elif is_internal_input(layer) and not inout_as_tensor:
                    is_box = False
                    units = self_multiply(layer.input_shape[1:])

            n = min(units, ellipsize_after)
            # Only a layer with more units than shown is truncated; its
            # second-to-last node stands for the units left out.
            ellipsis_at = n - 2 if units > ellipsize_after else None
            layer_nodes = []

            # Create nodes for each unit
            for i in range(n):
                scale = 1
                if not is_box:
                    c = Ellipses() if i == ellipsis_at else Circle()
                else:
                    c = Box()
                    scale = 3

                c.x1 = current_x
                c.y1 = current_y
                c.x2 = c.x1 + node_size
                c.y2 = c.y1 + node_size * scale

                current_y = c.y2 + node_spacing

                style = style_for(color_map, type(layer))
                c.fill = style.get("fill", "orange")
                c.outline = style.get("outline", "black")

                layer_nodes.append(c)

            # Map the layer ID to its corresponding nodes
            id_to_node_list_map[id(layer)] = layer_nodes
            nodes.extend(layer_nodes)
            current_y += 2 * node_size

        layer_y.append(current_y - node_spacing - 2 * node_size)
        layers.append(nodes)
        current_x += node_size + layer_spacing

    # Generate image dimensions
    img_width = (
        len(layers) * node_size + (len(layers) - 1) * layer_spacing + 2 * padding
    )
    img_height = max(*layer_y) + 2 * padding
    img = Image.new(
        "RGBA", (int(ceil(img_width)), int(ceil(img_height))), background_fill
    )
    draw = aggdraw.Draw(img)

    # Adjust Y positions to center layers vertically
    # y correction (centering)
    for i, layer in enumerate(layers):
        y_off = (img.height - layer_y[i]) / 2
        for node in layer:
            node.y1 += y_off
            node.y2 += y_off

    # Draw connectors between layers based on the adjacency matrix
    num_to_id = {num: key for key, num in id_to_num_mapping.items()}
    for start_idx, end_idx in zip(*np.where(adj_matrix > 0)):
        start_id = num_to_id[start_idx]
        end_id = num_to_id[end_idx]

        start_layer_list = id_to_node_list_map[start_id]
        end_layer_list = id_to_node_list_map[end_id]

        # Draw connectors between each pair of nodes
        for _, start_node in enumerate(start_layer_list):
            for end_node in end_layer_list:
                if not isinstance(start_node, Ellipses) and not isinstance(
                    end_node, Ellipses
                ):
                    _draw_connector(
                        draw,
                        start_node,
                        end_node,
                        color=connector_fill,
                        width=connector_width,
                    )

    # Draw all nodes
    for i, layer in enumerate(layers):
        for _, node in enumerate(layer):
            node.draw(draw)

    draw.flush()

    # Save the image to file if specified
    # if to_file is not None:
    #     img.save(to_file)
    return img
