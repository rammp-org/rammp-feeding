"""A digital pan: which part of the source image to show (Overlay.crop), and moving it smoothly.

    crop        the crop that frames a set of boxes (with a margin, room for a label above the
                top one, at most max_zoom times zoomed in), centred on a focus box
    CropTween   the shown crop eased from the old target to a new one over a fixed time
                (a selection that jumps from item to item)
    CropFollow  the shown crop following a target that moves every frame (boxes reprojected
                on a live camera): a deadband against noise, then an exponential approach

All crops are (x0, y0, x1, y1) source pixels with the source's aspect; None is the whole image.
render() widens a crop to the frame's image area itself (frame.fit_region). Pure (math only).
"""

from __future__ import annotations

import math

LABEL_FRAC = 0.07  # a label pill's height, as a fraction of the image's height (unzoomed)


def crop(boxes, focus, width: int, height: int, max_zoom: float = 2.0, margin: float = 0.05):
    """(x0, y0, x1, y1) integer pixels of the part of a width x height image to show: the image's
    aspect; `boxes` (xyxy; None entries ignored) with `margin` (a fraction of the image's width)
    round them and room above for a label, if that is at most `max_zoom` times zoomed in; never
    narrower than the `focus` box (or None) with its margin; centred on `focus` (else on the
    boxes); inside the image. None when the whole image would be shown."""
    boxes = [b for b in boxes if b is not None]
    if focus is not None:
        boxes.append(focus)
    if not boxes:
        return None
    pad = margin * width
    aspect = height / float(width)
    x0, y0 = min(b[0] for b in boxes) - pad, min(b[1] for b in boxes) - pad - LABEL_FRAC * height
    x1, y1 = max(b[2] for b in boxes) + pad, max(b[3] for b in boxes) + pad
    cw = max(x1 - x0, (y1 - y0) / aspect, width / max(1.0, float(max_zoom)))
    if focus is not None:  # the focus is never cut
        f = focus
        cw = max(cw, f[2] - f[0] + 2 * pad, (f[3] - f[1] + 2 * pad + LABEL_FRAC * height) / aspect)
    cw = min(cw, float(width), height / aspect)
    ch = cw * aspect
    if cw >= width - 0.5:
        return None
    ref = focus if focus is not None else (x0, y0, x1, y1)
    cx = (ref[0] + ref[2]) / 2
    cy = (min(b[1] for b in boxes) + max(b[3] for b in boxes)) / 2  # the boxes' middle height
    if focus is not None and ch < y1 - y0:  # too short for all of them: on the focus
        cy = (focus[1] + focus[3]) / 2
    left = min(max(cx - cw / 2, 0.0), width - cw)
    top = min(max(cy - ch / 2, 0.0), height - ch)
    return (int(round(left)), int(round(top)), int(round(left + cw)), int(round(top + ch)))


def ease_in_out(u: float) -> float:
    """Sine ease-in-out on [0, 1]: moves from the first frame (6.7% at a sixth), stops smooth."""
    u = min(max(float(u), 0.0), 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * u)


class CropTween:
    """The crop shown, eased from the old one to a new target over `duration` s (centre and zoom
    together: both crops have the image's aspect). A new target mid-way starts from where the
    shown crop is. `lead` (s): how far into the tween its first frame is, so the first frame after
    a change already moves (one frame period is a good lead). A new image (`key`) jumps."""

    def __init__(self, duration: float = 0.25, lead: float = 0.0):
        self.duration, self.lead = float(duration), float(lead)
        self._key = None
        self._from = self._to = None
        self._t0 = 0.0

    def at(self, target, full, key, now: float):
        """The crop (x0, y0, x1, y1) to draw at time `now` (s, any monotonic clock), or None for
        the whole image. `full`: the whole image as a crop, (0, 0, width, height). `key`:
        anything that changes when the image does (a new image jumps, no tween)."""
        goal = tuple(float(v) for v in (full if target is None else target))
        if key != self._key or self._to is None:
            self._key, self._from, self._to = key, goal, goal
        elif goal != self._to:
            self._from, self._to, self._t0 = self.shown(now), goal, now - self.lead
        out = self.shown(now)
        if all(abs(a - b) < 0.5 for a, b in zip(out, full, strict=True)):
            return None
        return tuple(int(round(v)) for v in out)

    def shown(self, now: float):
        if self._from is None:
            return self._to
        e = ease_in_out((now - self._t0) / self.duration if self.duration > 0 else 1.0)
        return tuple(a + (b - a) * e for a, b in zip(self._from, self._to, strict=True))

    def moving(self, now: float) -> bool:
        return self._from != self._to and now - self._t0 < self.duration


class CropFollow:
    """The crop shown, following a target that moves every frame: the target is taken only when
    it has moved more than `deadband` px from the last one taken (noise does not jitter the view),
    and the shown crop approaches it exponentially with time constant `tau` s (~95% there in
    3 tau). A new `key` (the frame's size) or reset() jumps."""

    def __init__(self, tau: float = 0.08, deadband: float = 2.0):
        self.tau, self.deadband = float(tau), float(deadband)
        self.reset()

    def reset(self) -> None:
        self._key = self._goal = self._shown = None
        self._t = 0.0

    def at(self, target, full, key, now: float):
        """The crop (x0, y0, x1, y1) to draw at `now`, or None for the whole frame. `full`: the
        whole frame as a crop, (0, 0, width, height)."""
        goal = tuple(float(v) for v in (full if target is None else target))
        if key != self._key or self._shown is None:
            self._key, self._goal, self._shown = key, goal, goal
        else:
            if max(abs(a - b) for a, b in zip(goal, self._goal, strict=True)) > self.deadband:
                self._goal = goal
            dt = max(0.0, float(now) - self._t)
            a = 1.0 - math.exp(-dt / self.tau) if self.tau > 0 else 1.0
            self._shown = tuple(
                s + (g - s) * a for s, g in zip(self._shown, self._goal, strict=True)
            )
        self._t = float(now)
        if all(abs(a - b) < 0.5 for a, b in zip(self._shown, full, strict=True)):
            return None
        return tuple(int(round(v)) for v in self._shown)
