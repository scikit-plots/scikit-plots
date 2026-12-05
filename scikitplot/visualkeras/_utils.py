# scikitplot/visualkeras/_utils.py

"""visualkeras _utils.py"""

from __future__ import annotations

# import os
# import warnings
# import platform
# import logging
from typing import TYPE_CHECKING

# import aggdraw  # Anti-Grain Geometry (AGG) graphics library
# from PIL import (
#     Image,
#     ImageColor,
#     ImageDraw,
#     ImageFont,
# )

from .._compat.optional_deps import LazyImport

if TYPE_CHECKING:
    # Only imported during type checking
    from typing import (
        Any,
        Dict,
        List,
        Optional,
        Union,
    )

    import aggdraw
    from PIL import Image, ImageColor, ImageDraw, ImageFont
else:
    # Runtime lazy imports
    aggdraw = LazyImport("aggdraw", package=None, default=None, error="raise")
    PIL = LazyImport("PIL", package=None, default=None, error="raise")

    Image = LazyImport("PIL.Image", package=None, default=None, error="raise")
    ImageColor = LazyImport("PIL.ImageColor", package=None, default=None, error="raise")
    ImageDraw = LazyImport("PIL.ImageDraw", package=None, default=None, error="raise")
    ImageFont = LazyImport("PIL.ImageFont", package=None, default=None, error="raise")


## Define __all__ to specify the public interface of the module
__all__ = [
    "Box",
    "Circle",
    "ColorWheel",
    "Ellipses",
    "RectShape",
    "fade_color",
    "get_keys_by_value",
    "get_rgba_tuple",
    "linear_layout",
    "self_multiply",
    "style_for",
    "vertical_image_concat",
]


######################################################################
## base
######################################################################


class RectShape:
    x1: int
    x2: int
    y1: int
    y2: int
    _fill: "Any"
    _outline: "Any"

    @property
    def fill(self):
        return self._fill

    @property
    def outline(self):
        return self._outline

    @fill.setter
    def fill(self, v):
        self._fill = get_rgba_tuple(v)

    @outline.setter
    def outline(self, v):
        self._outline = get_rgba_tuple(v)

    def _get_pen_brush(self):
        pen = aggdraw.Pen(self._outline)
        brush = aggdraw.Brush(self._fill)
        return pen, brush


class Box(RectShape):
    de: int
    shade: int

    def draw(self, draw: ImageDraw, draw_reversed: bool = False):
        pen, brush = self._get_pen_brush()

        if hasattr(self, "de") and self.de > 0:
            brush_s1 = aggdraw.Brush(fade_color(self.fill, self.shade))
            brush_s2 = aggdraw.Brush(fade_color(self.fill, 2 * self.shade))
            if draw_reversed:
                draw.line(
                    [
                        self.x2 - self.de,
                        self.y1 - self.de,
                        self.x2 - self.de,
                        self.y2 - self.de,
                    ],
                    pen,
                )
                draw.line(
                    [
                        self.x2 - self.de,
                        self.y2 - self.de,
                        self.x2,
                        self.y2,
                    ],
                    pen,
                )
                draw.line(
                    [
                        self.x1 - self.de,
                        self.y2 - self.de,
                        self.x2 - self.de,
                        self.y2 - self.de,
                    ],
                    pen,
                )
                draw.polygon(
                    [
                        self.x1,
                        self.y1,
                        self.x1 - self.de,
                        self.y1 - self.de,
                        self.x2 - self.de,
                        self.y1 - self.de,
                        self.x2,
                        self.y1,
                    ],
                    pen,
                    brush_s1,
                )
                draw.polygon(
                    [
                        self.x1 - self.de,
                        self.y1 - self.de,
                        self.x1,
                        self.y1,
                        self.x1,
                        self.y2,
                        self.x1 - self.de,
                        self.y2 - self.de,
                    ],
                    pen,
                    brush_s2,
                )
            else:
                draw.line(
                    [
                        self.x1 + self.de,
                        self.y1 - self.de,
                        self.x1 + self.de,
                        self.y2 - self.de,
                    ],
                    pen,
                )
                draw.line(
                    [
                        self.x1 + self.de,
                        self.y2 - self.de,
                        self.x1,
                        self.y2,
                    ],
                    pen,
                )
                draw.line(
                    [
                        self.x1 + self.de,
                        self.y2 - self.de,
                        self.x2 + self.de,
                        self.y2 - self.de,
                    ],
                    pen,
                )
                draw.polygon(
                    [
                        self.x1,
                        self.y1,
                        self.x1 + self.de,
                        self.y1 - self.de,
                        self.x2 + self.de,
                        self.y1 - self.de,
                        self.x2,
                        self.y1,
                    ],
                    pen,
                    brush_s1,
                )
                draw.polygon(
                    [
                        self.x2 + self.de,
                        self.y1 - self.de,
                        self.x2,
                        self.y1,
                        self.x2,
                        self.y2,
                        self.x2 + self.de,
                        self.y2 - self.de,
                    ],
                    pen,
                    brush_s2,
                )

        draw.rectangle([self.x1, self.y1, self.x2, self.y2], pen, brush)


class Circle(RectShape):
    def draw(self, draw: ImageDraw):
        pen, brush = self._get_pen_brush()
        draw.ellipse([self.x1, self.y1, self.x2, self.y2], pen, brush)


class Ellipses(RectShape):
    def draw(self, draw: ImageDraw):
        pen, brush = self._get_pen_brush()
        w = self.x2 - self.x1
        d = int(w / 7)
        draw.ellipse(
            [
                self.x1 + (w - d) / 2,
                self.y1 + 1 * d,
                self.x1 + (w + d) / 2,
                self.y1 + 2 * d,
            ],
            pen,
            brush,
        )
        draw.ellipse(
            [
                self.x1 + (w - d) / 2,
                self.y1 + 3 * d,
                self.x1 + (w + d) / 2,
                self.y1 + 4 * d,
            ],
            pen,
            brush,
        )
        draw.ellipse(
            [
                self.x1 + (w - d) / 2,
                self.y1 + 5 * d,
                self.x1 + (w + d) / 2,
                self.y1 + 6 * d,
            ],
            pen,
            brush,
        )


class ColorWheel:
    def __init__(self, colors: list = None):
        self._cache = dict()
        # The default color cycle is defined by the following colors:
        # self.colors = colors if colors is not None else [
        #   "#ffd166", "#ef476f", "#118ab2", "#073b4c", "#842da1", "#ffbad4", "#fe9775", "#83d483", "#06d6a0", "#0cb0a9"
        # ]
        self.colors = (
            colors
            if colors is not None
            else [
                "gray",
                "orange",
                "red",
                "pink",
                "salmon",
                "olive",
                "limegreen",
                "green",
                "dodgerblue",
                "cyan",
                "blue",
                "purple",
                "brown",
            ]
        )

    def get_color(self, class_type: type):
        if class_type not in self._cache.keys():
            index = len(self._cache.keys()) % len(self.colors)
            self._cache[class_type] = self.colors[index]
        return self._cache.get(class_type)


def fade_color(color: tuple, fade_amount: int) -> tuple:
    """
    Darken (positive ``fade_amount``) or brighten (negative) an RGBA color.

    Each RGB channel stays within 0..255; alpha is kept.

    Examples
    --------
    >>> fade_color((250, 10, 128, 255), -40)
    (255, 50, 168, 255)
    """
    r, g, b = (min(255, max(0, channel - fade_amount)) for channel in color[:3])
    return r, g, b, color[3]


def style_for(color_map: dict, layer_type: type) -> dict:
    """
    Return the style ``color_map`` gives ``layer_type`` or its nearest base class.

    Parameters
    ----------
    color_map : dict
        Maps a layer class to a style dict (``fill``, ``outline``).
    layer_type : type
        The class of the layer being drawn.

    Returns
    -------
    dict
        The entry of the first class in ``layer_type``'s method resolution
        order that ``color_map`` names, or an empty dict.

    Notes
    -----
    An entry for ``keras.layers.Dense`` styles a subclass of ``Dense`` too;
    an entry for the subclass itself wins over it.
    """
    for cls in getattr(layer_type, "__mro__", (layer_type,)):
        if cls in color_map:
            return color_map[cls]
    return {}


def get_rgba_tuple(color: "Any") -> tuple:
    """
    :param color:
    :return: (R, G, B, A) tuple
    """
    if isinstance(color, tuple):
        rgba = color
    elif isinstance(color, int):
        rgba = (color >> 16 & 0xFF, color >> 8 & 0xFF, color & 0xFF, color >> 24 & 0xFF)
    else:
        rgba = ImageColor.getrgb(color)

    if len(rgba) == 3:
        rgba = (rgba[0], rgba[1], rgba[2], 255)
    return rgba


def get_keys_by_value(d, v):
    for key in d.keys():  # reverse search the dict for the value
        if d[key] == v:
            yield key


def self_multiply(tensor_tuple: tuple):
    """
    Return the product of the known dimensions of a shape.

    Parameters
    ----------
    tensor_tuple : tuple
        A shape such as ``(None, 4, 5)``; ``None`` marks an unknown
        dimension (the batch, or a variable length).

    Returns
    -------
    int
        The product of the dimensions that are not ``None``, or 0 when
        none is known.

    Examples
    --------
    >>> self_multiply((None, 4, 5))
    20
    >>> self_multiply((None, None, 3))
    3
    """
    # Every unknown dimension is left out, not only the first one.
    tensor_list = [dim for dim in tensor_tuple if dim is not None]
    if len(tensor_list) == 0:
        return 0
    s = tensor_list[0]
    for i in range(1, len(tensor_list)):
        s *= tensor_list[i]
    return s


def vertical_image_concat(im1: Image, im2: Image, background_fill: "Any" = "white"):
    """
    Vertical concatenation of two PIL images.

    :param im1: top image
    :param im2: bottom image
    :param background_fill: Color for the image background. Can be str or (R,G,B,A).
    :return: concatenated image
    """
    dst = Image.new(
        "RGBA", (max(im1.width, im2.width), im1.height + im2.height), background_fill
    )
    dst.paste(im1, (0, 0))
    dst.paste(im2, (0, im1.height))
    return dst


def linear_layout(
    images: list,
    max_width: int = -1,
    max_height: int = -1,
    horizontal: bool = True,
    padding: int = 0,
    spacing: int = 0,
    background_fill: "Any" = "white",
):
    """
    Creates a linear layout of a passed list of images in horizontal or vertical orientation. The layout will wrap in x
    or y dimension if a maximum value is exceeded.

    :param images: List of PIL images
    :param max_width: Maximum width of the image. Only enforced in horizontal orientation.
    :param max_height: Maximum height of the image. Only enforced in vertical orientation.
    :param horizontal: If True, will draw images horizontally, else vertically.
    :param padding: Top, bottom, left, right border distance in pixels.
    :param spacing: Spacing in pixels between elements.
    :param background_fill: Color for the image background. Can be str or (R,G,B,A).
    :return:
    """
    coords = list()
    width = 0
    height = 0

    x, y = padding, padding

    for img in images:
        if horizontal:
            if max_width != -1 and x + img.width > max_width:
                # make a new row
                x = padding
                y = height - padding + spacing
            coords.append((x, y))

            width = max(x + img.width + padding, width)
            height = max(y + img.height + padding, height)

            x += img.width + spacing
        else:
            if max_height != -1 and y + img.height > max_height:
                # make a new column
                x = width - padding + spacing
                y = padding
            coords.append((x, y))

            width = max(x + img.width + padding, width)
            height = max(y + img.height + padding, height)

            y += img.height + spacing

    layout = Image.new("RGBA", (width, height), background_fill)
    for img, coord in zip(images, coords):
        layout.paste(img, coord)

    return layout
