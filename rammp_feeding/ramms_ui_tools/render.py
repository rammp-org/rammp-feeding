"""The overlay frame: what render() draws, and the layer hook for drawing more.

render(image, overlay) returns a NEW frame (never modifying `image`) of a set size and aspect
(RammpUI shows the overlay feed in a square panel: aspect 1.0):

    title band   slate; overlay.title (or overlay.scan_text while scanning), white
    image area   the source image (overlay.crop widened to the area's shape, the rest
                 letterboxed), the scanning line (with overlay.scan_sparkles: the edges it
                 passes lit gold, shedding sparkles; sparkles.py), boxes with label pills
                 (selected: yellow, dark text; others: blue, white text; placed so no two
                 overlap, see boxes.py), a message pill
    info band    slate; hints (shrunk to fit, every hint whole), or a hold countdown (the band
                 fills yellow from the left), or the message when there are no hints

Layers: overlay.layers is a tuple of objects with a `draw(canvas, layout)` method and an optional
`z` (default Z_LAYER). They are drawn in z order among the built-in steps:

    Z_IMAGE 0     the letterbox and the image
    Z_SCAN 10     the scanning line (and under it, overlay.scan_sparkles)
    Z_BOXES 20    the boxes
    Z_LAYER 25    (a layer's default: over the boxes, under the bands, so the bands clip it)
    Z_BANDS 30    both bands and their text (title, hints, countdown, info message)
    Z_MESSAGE 40  the message pill on the image

A layer that draws in a band (a control guide, a progress bar) uses a z above Z_BANDS; leave the
built-in text of that band empty (no hints, no countdown) if the layer replaces it. Layers equal
in z draw in tuple order.

Rules for a layer, so a frame renders the same in a worker process (ProcessRenderer):
  - a plain (frozen) dataclass at module level: picklable, no lambdas or closures, no handles;
  - a pure function of its fields: no clock, no globals that change. Put time in a field (a
    phase, a fraction) and set it where the Overlay is built.
  - draw only through `canvas` (its primitives, or cv2 / numpy on canvas.img) and `layout`
    (layout.box_to_frame / to_frame for source coordinates, layout.resample for source-sized
    masks, layout.area / shown / title_h / info_h for placement).

Pure numpy + cv2 + PIL: no ROS.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from .boxes import Item, draw_items
from .canvas import Canvas
from .frame import Layout, compute_layout
from .sparkles import ScanSparkles
from .style import WHITE

Z_IMAGE, Z_SCAN, Z_BOXES, Z_LAYER, Z_BANDS, Z_MESSAGE = 0.0, 10.0, 20.0, 25.0, 30.0, 40.0


@runtime_checkable
class Layer(Protocol):
    """Anything drawn on top of (or among) the built-in steps. `z` is optional (Z_LAYER)."""

    def draw(self, canvas: Canvas, layout: Layout) -> None: ...


@dataclass(frozen=True)
class Box:
    xyxy: tuple[float, float, float, float]  # source image pixels; may extend past its edges
    label: str = ""  # the label pill's text ("" for none)
    selected: bool = False  # yellow and on top; else blue


@dataclass(frozen=True)
class Countdown:
    fraction: float  # elapsed, 0..1: how far the info band has filled
    text: str = "Hold > to exit"  # hint words; "<", ">", "^", "v" are drawn as arrows


@dataclass(frozen=True)
class Overlay:
    """Everything drawn on one frame. Frozen and picklable (layers too)."""

    title: str = ""  # the title band
    boxes: tuple[Box, ...] = ()
    hints: tuple[str, ...] = ()  # the info band, e.g. ("< > item", "^ v row", "hold to exit")
    message: str = ""  # a pill on the image (in the info band when there are no hints)
    countdown: Countdown | None = None  # replaces the hints while set
    scanning: float | None = None  # the scan line's phase in [0, 1); None: no scan line
    scan_text: str = ""  # the title while scanning and `title` is empty, e.g. "Looking..."
    crop: tuple[int, int, int, int] | None = None  # the source region to show (digital pan)
    layers: tuple = ()  # extra drawing: see the module docstring
    scan_sparkles: bool | ScanSparkles = False  # while scanning: True, or knobs (phase ignored)
    title_band: float = 78.0  # band heights, px at 720 (0: no band)
    info_band: float = 78.0


def layout_for(image_shape, overlay: Overlay, *, aspect=None, height=None) -> Layout:
    """The Layout render() uses for an image of `image_shape` (h, w[, c]) and `overlay`."""
    h, w = int(image_shape[0]), int(image_shape[1])
    return compute_layout(
        w,
        h,
        crop=overlay.crop,
        aspect=aspect,
        height=height,
        title_band=overlay.title_band,
        info_band=overlay.info_band,
    )


def render(
    image: np.ndarray,
    overlay: Overlay,
    *,
    bgr: bool,
    aspect=None,
    height=None,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """The frame: H x W x 3 uint8 (frame_size(aspect, height); default the source's), the bands,
    `image` in the area between them and `overlay` drawn. `bgr`: the channel order of `image` and
    of the frame. A grey (2-D) image comes back as 3 channels. `image` is never modified. `out`:
    an H x W x 3 uint8 array to draw into (returned), e.g. shared memory."""
    src = three_channel(image)
    layout = layout_for(src.shape, overlay, aspect=aspect, height=height)
    H, W = layout.height, layout.width
    if out is None:
        out = np.empty((H, W, 3), np.uint8)
    elif out.shape != (H, W, 3) or out.dtype != np.uint8:
        raise ValueError(f"out is {out.shape} {out.dtype}, the frame is {(H, W, 3)} uint8")
    d = Canvas(out, bgr)
    steps = [
        (Z_IMAGE, 0, lambda: d.image(src, layout)),
        (Z_SCAN, 0, lambda: _scan(d, overlay, layout)),
        (Z_BOXES, 0, lambda: _boxes(d, overlay, layout)),
        (Z_BANDS, 0, lambda: _bands(d, overlay, layout)),
        (Z_MESSAGE, 0, lambda: _message(d, overlay, layout)),
    ]
    for i, layer in enumerate(overlay.layers):
        z = float(getattr(layer, "z", Z_LAYER))
        steps.append((z, 1 + i, lambda layer=layer: layer.draw(d, layout)))
    for _, _, step in sorted(steps, key=lambda s: (s[0], s[1])):
        step()
    return out


def three_channel(image: np.ndarray) -> np.ndarray:
    """`image` as H x W x 3 (grey made 3-channel; a 4th channel dropped). No copy when already."""
    if image.ndim == 3 and image.shape[2] == 1:
        image = image[..., 0]
    if image.ndim == 2:
        return cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_GRAY2RGB)
    return image[..., :3]


def _scan(d: Canvas, ov: Overlay, layout: Layout) -> None:
    if ov.scanning is None:
        return
    fx = ov.scan_sparkles
    # gold sparkles only while nothing is selectable (ROLE_SCAN; docs/STYLE_GUIDE.md)
    if fx and ov.countdown is None and not any(b.selected for b in ov.boxes):
        fx = ScanSparkles() if fx is True else fx
        replace(fx, phase=ov.scanning).draw(d, layout)  # reads the image: before the line
    d.scan_line(ov.scanning, layout)


def _boxes(d: Canvas, ov: Overlay, layout: Layout) -> None:
    # labels placed together so none overlap or leave the image area (boxes.place_labels); the
    # selected box drawn last, on top. No dimming and no off-screen arrow: boxes.Boxes has those.
    if ov.boxes:
        items = [Item(b.xyxy, b.label, b.selected) for b in ov.boxes]
        draw_items(d, layout, items, outline="rect", dim=False, offscreen=False)


def _bands(d: Canvas, ov: Overlay, layout: Layout) -> None:
    H = layout.height
    if layout.title_h:
        d.band(0, layout.title_h)
        title = ov.title or (ov.scan_text if ov.scanning is not None else "")
        if title:
            px = d.fit_px(title, d.px(40), d.w - d.px(56))
            d.text_line(title, d.px(28), layout.title_h, px, WHITE)
    if layout.info_h:
        y0 = H - layout.info_h
        d.band(y0, H)
        if ov.countdown is not None:
            d.countdown(ov.countdown.text, ov.countdown.fraction, y0, H)
        elif ov.hints:
            d.hints(ov.hints, y0, H)
        elif ov.message:
            d.centred(ov.message, y0, H)


def _message(d: Canvas, ov: Overlay, layout: Layout) -> None:
    in_band = layout.info_h and ov.countdown is None and not ov.hints
    if ov.message and not in_band:
        d.message_pill(ov.message, layout)
