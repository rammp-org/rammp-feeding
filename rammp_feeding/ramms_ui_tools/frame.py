"""The frame's geometry: where the bands, the image area and the shown image are, and the map
between source pixels and frame pixels both ways.

    +---------------------------+  y = 0
    | title band                |  title_h px
    +---------------------------+  area[1]
    |  letterbox                |
    |  +---------------------+  |  shown: where the source region lands, scaled to fit the
    |  | source region       |  |  area (its shape widened to the area's first, as far as
    |  | (the crop, widened) |  |  the source allows: fit_region), centred; the rest of the
    |  +---------------------+  |  area is letterbox
    |                           |
    +---------------------------+  area[3]
    | info band                 |  info_h px
    +---------------------------+  y = height

Coordinates are continuous pixel coordinates with the origin at the top-left corner of the top-
left pixel (a pixel's centre is at +0.5), x right, y down: the convention of box xyxy, cv2.resize
and RammpUI's `tap_point`. The mapping is exactly the one the image is drawn with (the integer
slice of the source that is resized into `shown`), so a box mapped with to_frame lands on the
pixels it covers in the drawn image, and a tap mapped with to_source lands on the source pixel the
user saw under their finger.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

XY = tuple[float, float]
XYXY = tuple[float, float, float, float]


def frame_size(src_h: int, src_w: int, aspect=None, height=None) -> tuple[int, int]:
    """(height, width) of the frame: `height` (default the source's) by height x `aspect` (width /
    height; default the source's aspect)."""
    h = int(height or src_h)
    w = int(round(h * float(aspect))) if aspect else int(round(h * src_w / float(src_h)))
    return h, max(w, 1)


def fit_region(crop, src_w: int, src_h: int, area_w: int, area_h: int) -> XYXY:
    """The source region (x0, y0, x1, y1) shown in an area_w x area_h area for `crop` (None: the
    whole image): the crop widened (or heightened) about its centre to the area's shape as far as
    the image allows, kept inside it. Whatever still differs in shape is letterboxed."""
    x0, y0, x1, y1 = (0.0, 0.0, float(src_w), float(src_h)) if crop is None else map(float, crop)
    x0, x1 = max(0.0, min(x0, x1)), min(float(src_w), max(x0, x1))
    y0, y1 = max(0.0, min(y0, y1)), min(float(src_h), max(y0, y1))
    cw, ch = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    a = area_w / float(area_h)
    if cw / ch > a:
        ch = min(cw / a, float(src_h))
    else:
        cw = min(ch * a, float(src_w))
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    rx0 = min(max(cx - cw / 2.0, 0.0), src_w - cw)
    ry0 = min(max(cy - ch / 2.0, 0.0), src_h - ch)
    return rx0, ry0, rx0 + cw, ry0 + ch


@dataclass(frozen=True)
class Layout:
    """One frame's geometry. Make it with compute_layout() (or render.layout_for()); it is cheap,
    pure and picklable, so the engine can compute the layout of the frame it last published
    without the renderer's help."""

    width: int  # the frame
    height: int
    title_h: int  # the title band's height, px (0: none)
    info_h: int  # the info band's height, px (0: none)
    area: tuple[int, int, int, int]  # the image area between the bands, frame px (x0, y0, x1, y1)
    shown: tuple[int, int, int, int]  # where the source region is drawn, inside `area`
    region: tuple[int, int, int, int]  # the source pixels drawn there (an integer slice)
    src_size: tuple[int, int]  # the source image's (width, height)

    # ------------------------------------------------------------ scale

    @property
    def scale(self) -> tuple[float, float]:
        """(sx, sy): frame px per source px (equal up to rounding)."""
        sx0, sy0, sx1, sy1 = self.shown
        rx0, ry0, rx1, ry1 = self.region
        return (sx1 - sx0) / float(rx1 - rx0), (sy1 - sy0) / float(ry1 - ry0)

    @property
    def s(self) -> float:
        """The size scale for drawing: frame height / 720 (style.NOMINAL_H)."""
        from .style import NOMINAL_H

        return self.height / NOMINAL_H

    # ------------------------------------------------------------ source <-> frame

    def to_frame(self, xy: XY) -> XY:
        """A source point in frame pixels (may lie outside `shown` when the point is cropped
        away)."""
        sx, sy = self.scale
        return (
            self.shown[0] + (float(xy[0]) - self.region[0]) * sx,
            self.shown[1] + (float(xy[1]) - self.region[1]) * sy,
        )

    def box_to_frame(self, xyxy: XYXY) -> XYXY:
        """A source box (x0, y0, x1, y1) in frame pixels."""
        a = self.to_frame((xyxy[0], xyxy[1]))
        b = self.to_frame((xyxy[2], xyxy[3]))
        return a[0], a[1], b[0], b[1]

    def to_source(self, xy: XY, image_size=None) -> XY | None:
        """The source point under frame point `xy`, or None when `xy` is on a band, the letterbox
        or off the frame. `image_size` (w, h): the frame size the point was measured in (RammpUI's
        `image_size` of a tap); the point is rescaled to this layout's frame first when it
        differs. A RammpUI tap: layout.to_source(event["tap_point"], event["image_size"])."""
        x, y = float(xy[0]), float(xy[1])
        if image_size is not None:
            iw, ih = float(image_size[0]), float(image_size[1])
            if iw > 0 and ih > 0 and (iw, ih) != (self.width, self.height):
                x, y = x * self.width / iw, y * self.height / ih
        if not self.in_image((x, y)):
            return None
        sx, sy = self.scale
        return (
            self.region[0] + (x - self.shown[0]) / sx,
            self.region[1] + (y - self.shown[1]) / sy,
        )

    def in_image(self, xy: XY) -> bool:
        """Whether frame point `xy` is on the drawn source image (not a band, not letterbox)."""
        x0, y0, x1, y1 = self.shown
        return x0 <= xy[0] < x1 and y0 <= xy[1] < y1

    def where(self, xy: XY, image_size=None) -> str:
        """What frame point `xy` is on: "title", "info", "image", "letterbox" or "outside"."""
        x, y = float(xy[0]), float(xy[1])
        if image_size is not None and image_size[0] and image_size[1]:
            x, y = x * self.width / float(image_size[0]), y * self.height / float(image_size[1])
        if not (0 <= x < self.width and 0 <= y < self.height):
            return "outside"
        if y < self.area[1]:
            return "title"
        if y >= self.area[3]:
            return "info"
        return "image" if self.in_image((x, y)) else "letterbox"

    # ------------------------------------------------------------ pixels

    def resample(self, src: np.ndarray, interpolation=None) -> np.ndarray:
        """`src` (the source image, or anything the source's size: a mask, a depth map) cut to
        `region` and resized to `shown`'s size: what the frame shows of it, ready to place at
        shown[:2]. The image itself is drawn with this; draw a mask with
        interpolation=cv2.INTER_NEAREST so its labels stay labels."""
        rx0, ry0, rx1, ry1 = self.region
        x0, y0, x1, y1 = self.shown
        part = src[ry0:ry1, rx0:rx1]
        if interpolation is None:
            interpolation = cv2.INTER_LINEAR if (x1 - x0) >= (rx1 - rx0) else cv2.INTER_AREA
        if part.dtype == bool:
            part = part.view(np.uint8)
            out = cv2.resize(part, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
            return out.astype(bool)
        return cv2.resize(part, (x1 - x0, y1 - y0), interpolation=interpolation)


def compute_layout(
    src_w: int,
    src_h: int,
    *,
    crop=None,
    aspect=None,
    height=None,
    title_band: float = 78.0,
    info_band: float = 78.0,
) -> Layout:
    """The Layout of a frame drawn from a src_w x src_h source: frame_size(aspect, height), bands
    title_band and info_band px tall at 720 px (scaled with the frame's height; 0 for none), the
    source's `crop` (None: all of it) widened by fit_region and scaled into the area between."""
    from .style import NOMINAL_H

    H, W = frame_size(src_h, src_w, aspect, height)
    s = H / NOMINAL_H
    tb = max(1, int(round(title_band * s))) if title_band > 0 else 0
    bb = max(1, int(round(info_band * s))) if info_band > 0 else 0
    ax0, ay0, ax1, ay1 = 0, tb, W, max(tb + 1, H - bb)
    aw, ah = ax1 - ax0, ay1 - ay0
    rx0, ry0, rx1, ry1 = fit_region(crop, src_w, src_h, aw, ah)
    k = min(aw / (rx1 - rx0), ah / (ry1 - ry0))
    dw, dh = max(1, int(round((rx1 - rx0) * k))), max(1, int(round((ry1 - ry0) * k)))
    ox, oy = ax0 + (aw - dw) // 2, ay0 + (ah - dh) // 2
    ix0, iy0 = int(rx0), int(ry0)
    ix1 = min(src_w, max(ix0 + 1, int(round(rx1))))
    iy1 = min(src_h, max(iy0 + 1, int(round(ry1))))
    return Layout(
        width=W,
        height=H,
        title_h=tb,
        info_h=H - ay1,
        area=(ax0, ay0, ax1, ay1),
        shown=(ox, oy, ox + dw, oy + dh),
        region=(ix0, iy0, ix1, iy1),
        src_size=(int(src_w), int(src_h)),
    )
