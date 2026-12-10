"""Draw your own RammpUI-styled frames on a capability engine's camera overlay feed.

    from ramms_ui_tools import Overlay, Box, render, Feed, ProcessRenderer

Modules: style (tokens, fonts), frame (Layout: geometry and the tap mapping), canvas (drawing
primitives), render (Overlay, Box, Countdown, render, the layer hook), pan (digital pan), feed
(the drawing thread), process (rendering in a worker process), ros (Image conversion, the
overlay feed on ROS, Heartbeat; imports ROS lazily). Imported by module, not re-exported: boxes
(labels, 3D boxes), progress (bars, the panel's progress), taps (pick a mask, box an object),
gestures (the joystick) and guides (control guides).
"""

from . import style
from .canvas import Canvas
from .feed import Feed
from .frame import Layout, compute_layout, fit_region, frame_size
from .pan import CropFollow, CropTween, crop, ease_in_out
from .process import InProcessRenderer, ProcessRenderer, make_renderer
from .render import (
    Z_BANDS,
    Z_BOXES,
    Z_IMAGE,
    Z_LAYER,
    Z_MESSAGE,
    Z_SCAN,
    Box,
    Countdown,
    Layer,
    Overlay,
    layout_for,
    render,
)
from .style import font_name, text_alpha

__all__ = [
    "Box",
    "Canvas",
    "Countdown",
    "CropFollow",
    "CropTween",
    "Feed",
    "InProcessRenderer",
    "Layer",
    "Layout",
    "Overlay",
    "ProcessRenderer",
    "Z_BANDS",
    "Z_BOXES",
    "Z_IMAGE",
    "Z_LAYER",
    "Z_MESSAGE",
    "Z_SCAN",
    "compute_layout",
    "crop",
    "ease_in_out",
    "fit_region",
    "font_name",
    "frame_size",
    "layout_for",
    "make_renderer",
    "render",
    "style",
    "text_alpha",
]

__version__ = "0.1.0"
