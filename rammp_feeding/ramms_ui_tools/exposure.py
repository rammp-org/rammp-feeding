"""A dim interior made legible: an exposure lift of the camera image only, never the bands, the
boxes or any text, measured on the part of the image that matters (a microwave's cavity, a fridge
shelf) so the bright room round it does not fool it.

    Levels        black point, white point and gamma: one lookup table for the image
    levels_of     Levels measured on an image, or on a region of it (a box, a mask, a Shape)
    LevelsFollow  Levels eased over time with a deadband, so the lift neither pumps as the
                  camera moves nor breathes with drifting steam
    lut_distance  how far apart two Levels' curves are, in grey levels
    Lift          the layer: Levels applied to the shown image (inside `region` when given) and
                  the rest of the image shaded, so the lifted part is where the eye goes

The lift is drawn at Z_IMAGE + 1: after the image, before the scan line, the boxes, the bands and
every label, so it changes the camera's pixels and nothing the engine draws. Camera colours stay
the camera's (one curve for all three channels), only brighter and with more contrast.

Measure on the engine side (levels_of on the newest frame, a few times a second; LevelsFollow on
the feed's thread), draw on the worker side: Lift is a frozen dataclass and a pure function of its
fields. Pure numpy + cv2: no ROS.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .render import Z_IMAGE
from .style import ROLE_BACKDROP
from .taps import Shape, _shapes_mask

_SHIFT = 3  # sub-pixel bits for cv2 polygons
Z_LIFT = Z_IMAGE + 1.0  # on the image, under the scan line, the boxes and the bands

# levels_of's defaults
LOW_PCT, HIGH_PCT = 1.0, 99.0  # the black and white points: these percentiles of luminance
TARGET = 0.42  # the region's median luminance is lifted to this (0..1); a lit room is ~0.4
MAX_GAIN = 3.0  # at most this much contrast stretch: more only amplifies the sensor's noise
MIN_GAMMA = 0.5  # at most this much midtone lift (gamma < 1 brightens)
DEADBAND = 3.0  # LevelsFollow: a new measurement is taken when its curve differs by this much
INSET = 2  # levels_of measures this many px inside a region's edge (a mask's edge is uncertain)
OUTSIDE = 0.45  # Lift: how much of ROLE_BACKDROP shades the image outside the region


@dataclass(frozen=True)
class Levels:
    """v -> ((v - black) / (white - black)) ** gamma, clipped to 0..255: a contrast stretch
    (black and white points, 0..255) and a midtone lift (gamma < 1 brightens)."""

    black: float = 0.0
    white: float = 255.0
    gamma: float = 1.0

    @property
    def identity(self) -> bool:
        return (
            abs(self.black) < 0.5 and abs(self.white - 255.0) < 0.5 and abs(self.gamma - 1) < 1e-3
        )

    def lut(self) -> np.ndarray:
        """The 256-entry uint8 lookup table."""
        span = max(float(self.white) - float(self.black), 1.0)
        v = np.clip((np.arange(256, dtype=np.float32) - float(self.black)) / span, 0.0, 1.0)
        return np.round(255.0 * v ** float(self.gamma)).astype(np.uint8)

    def apply(self, image: np.ndarray) -> np.ndarray:
        """A new uint8 image with these levels (all channels alike)."""
        return image.copy() if self.identity else cv2.LUT(image, self.lut())

    def mix(self, other: Levels, a: float) -> Levels:
        """These levels moved fraction `a` (0..1) toward `other`."""
        a = min(max(float(a), 0.0), 1.0)
        return Levels(
            self.black + (other.black - self.black) * a,
            self.white + (other.white - self.white) * a,
            self.gamma + (other.gamma - self.gamma) * a,
        )


def _region_mask(region, h: int, w: int, inset: int = 0) -> np.ndarray | None:
    """`region` as a bool (h, w) mask: None (the whole image), a box (x0, y0, x1, y1), a bool or
    uint8 mask the image's size, or a taps.Shape (polygons in source px); `inset` px taken off
    its edge."""
    m = _region(region, h, w)
    if m is None or inset <= 0:
        return m
    kernel = np.ones((3, 3), np.uint8)
    return cv2.erode(m.astype(np.uint8), kernel, iterations=int(inset)).astype(bool)


def _region(region, h: int, w: int) -> np.ndarray | None:
    if region is None:
        return None
    if isinstance(region, Shape):  # vertices in continuous px: pixel i's centre is i + 0.5
        m = np.zeros((h, w), np.uint8)
        k = 1 << _SHIFT
        polys = [np.round((c - 0.5) * k).astype(np.int32) for c in region.contours if len(c)]
        if polys:
            cv2.fillPoly(m, polys, 1, cv2.LINE_8, _SHIFT)
        return m.astype(bool)
    arr = np.asarray(region)
    if arr.ndim == 2:
        if arr.shape != (h, w):
            raise ValueError(f"a region mask is {arr.shape}, the image is {(h, w)}")
        return arr.astype(bool, copy=False)
    if arr.shape == (4,):
        x0, y0, x1, y1 = (int(round(float(v))) for v in arr)
        m = np.zeros((h, w), bool)
        m[max(y0, 0) : max(min(y1, h), 0), max(x0, 0) : max(min(x1, w), 0)] = True
        return m
    raise ValueError("region: None, a box (x0, y0, x1, y1), a mask or a taps.Shape")


def levels_of(
    image: np.ndarray,
    region=None,
    *,
    bgr: bool = False,
    low: float = LOW_PCT,
    high: float = HIGH_PCT,
    target: float = TARGET,
    max_gain: float = MAX_GAIN,
    min_gamma: float = MIN_GAMMA,
    step: int = 4,
    inset: int = INSET,
) -> Levels:
    """The Levels that make `region` of `image` (uint8, grey or 3-channel) legible: its `low` and
    `high` luminance percentiles become black and white (stretched at most `max_gain` times, so a
    near-black image is not turned into noise), then a gamma (at least `min_gamma`, never above 1:
    never darker) lifts its median to `target`. A region that is already bright and full-range
    gets the identity. `region`: see _region_mask, measured `inset` px inside its edge; every
    `step`th pixel is measured."""
    img = np.asarray(image)
    if img.ndim == 3:
        img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY if bgr else cv2.COLOR_RGB2GRAY)
    h, w = img.shape[:2]
    mask = _region_mask(region, h, w, inset)
    s = max(int(step), 1)
    lum = img[::s, ::s]
    if mask is not None:
        lum = lum[mask[::s, ::s]]
    lum = lum.ravel()
    if lum.size < 16:
        return Levels()
    lo, med, hi = np.percentile(lum.astype(np.float32), (low, 50.0, high))
    span_min = 255.0 / max(float(max_gain), 1.0)
    black, white = float(lo), float(max(hi, lo + 1.0))
    if white - black < span_min:  # too little range: keep the black point, stretch less
        white = min(black + span_min, 255.0)
        black = min(black, white - span_min)
    m = (float(med) - black) / (white - black)
    gamma = 1.0
    if 0.0 < m < float(target):
        gamma = math.log(float(target)) / math.log(m)
    gamma = min(max(gamma, float(min_gamma)), 1.0)
    return Levels(black, white, gamma)


def lut_distance(a: Levels, b: Levels) -> float:
    """How far apart two Levels are: the mean difference of their curves, in grey levels (the
    largest would be ruled by gamma's steep start: a black point one level off moves the darkest
    outputs by 20)."""
    return float(np.abs(a.lut().astype(np.int16) - b.lut().astype(np.int16)).mean())


class LevelsFollow:
    """The Levels drawn, following the measurements: a new measurement becomes the goal only when
    its curve differs from the current goal's by more than `deadband` grey levels (lut_distance;
    steam that
    drifts, noise in the percentiles: the image does not breathe), and the shown levels ease
    toward the goal with time constant `tau` s (~95% in 3 tau), snapping to it once within half a
    grey level, so a still scene draws the same frame. A new `key` jumps. Not thread-safe: call it
    from one thread (the feed's overlay function)."""

    def __init__(self, tau: float = 0.1, deadband: float = DEADBAND):
        self.tau, self.deadband = float(tau), float(deadband)
        self.reset()

    def reset(self) -> None:
        self._key, self._goal, self._shown, self._t = None, None, None, 0.0

    def at(self, levels: Levels, now: float, key=None) -> Levels:
        if self._shown is None or key != self._key:
            self._key, self._goal, self._shown = key, levels, levels
        else:
            if lut_distance(levels, self._goal) > self.deadband:
                self._goal = levels
            if self._shown is not self._goal:
                dt = max(0.0, float(now) - self._t)
                a = 1.0 - math.exp(-dt / self.tau) if self.tau > 0 else 1.0
                shown = self._shown.mix(self._goal, a)
                self._shown = self._goal if lut_distance(shown, self._goal) <= 0.5 else shown
        self._t = float(now)
        return self._shown


@dataclass(frozen=True, eq=False)
class Lift:
    """A layer: `levels` applied to the shown camera image, inside `region` (a taps.Shape in
    source px: the cavity seen through the door, from SAM 3's "inside of microwave") when given,
    and the image outside it shaded `outside` toward ROLE_BACKDROP so the lifted part stands out.
    `region` None: the whole image is lifted, nothing shaded. Never touches the bands: it is drawn
    before them and only inside layout.shown."""

    levels: Levels = Levels()
    region: Shape | None = None
    outside: float = OUTSIDE
    z: float = Z_LIFT

    def draw(self, canvas, layout) -> None:
        x0, y0, x1, y1 = layout.shown
        if x1 <= x0 or y1 <= y0:
            return
        roi = canvas.img[y0:y1, x0:x1]
        if self.region is None:
            if not self.levels.identity:
                cv2.LUT(roi, self.levels.lut(), dst=roi)
            return
        inside = np.zeros(roi.shape[:2], bool)
        got = _shapes_mask(layout, [self.region], "fill")
        if got is not None:
            m, mx, my = got
            inside[my - y0 : my - y0 + m.shape[0], mx - x0 : mx - x0 + m.shape[1]] = m >= 128
        out = roi.copy()
        if self.outside > 0:
            solid = np.empty_like(roi)
            solid[:] = canvas.c(ROLE_BACKDROP)
            a = min(max(float(self.outside), 0.0), 1.0)
            cv2.addWeighted(solid, a, roi, 1.0 - a, 0.0, dst=out)
        if not self.levels.identity and inside.any():
            lifted = cv2.LUT(roi, self.levels.lut())
            np.copyto(out, lifted, where=inside[..., None])
        else:
            np.copyto(out, roi, where=inside[..., None])
        roi[:] = out
