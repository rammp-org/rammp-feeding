"""The meal's pictures in RAMMS's look (rammp_feeding.ramms_ui_tools, vendored): items outlined, not tinted -- the
camera's own texture and colour stay readable -- in sparkling blue, the selected one glowing gold.

  Outlines   a layer (frozen, picklable, pure: the toolkit's rules, so the worker process draws it): each selectable
             item's mask outlined in ITEM_BLUE on a dark edge, a few light-blue glints travelling round it and
             twinkling (about 1 Hz: never a flash); the selected one in ROLE_SELECTED (the one yellow thing) on a
             dark edge, a soft gold glow round it that breathes slowly; a plain item (the fork's holder: not a
             choice) a thin quiet outline. Labels as the toolkit's pills (the selected 32 px dark on yellow, the rest
             28 px white on blue, a plain one 28 px on the backdrop), placed so none collide (boxes.place_labels)
  menu       the meal menu's frame: the look's picture cropped round its items in RammpUI's square panel (720 px),
             the title band, the stick's hints or a hold's countdown in the info band (render())
  Renderer   frames drawn in a worker process (ProcessRenderer, made once for the node, started on first use): the
             toolkit measured ~380 ms a frame in the engine's own process on the Jetson. Not up (or dead): drawn here,
             and then still (no animation), never more often than the state changes

Gaps in the toolkit, composed here rather than changed in the vendored copy (candidates upstream): a public glint
stamp (the glints use sparkles._stamp, the scan sparkles' own sprite), and an outline layer whose others sparkle and
whose selection glows (taps.MaskLayer fills the picked mask and outlines the others plainly).

Pure numpy + cv2 + the toolkit: no ROS, no config (the worker imports this module to unpickle the layer).
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import cv2
import numpy as np

from rammp_feeding.ramms_ui_tools import style
from rammp_feeding.ramms_ui_tools.boxes import LABEL_GAP, leader_line, place_labels
from rammp_feeding.ramms_ui_tools.render import Countdown, Overlay, Z_LAYER, layout_for, render
from rammp_feeding.ramms_ui_tools.sparkles import Sparkles, _stamp
from rammp_feeding.ramms_ui_tools.taps import Shape, TapRipple, shape_of

ITEM, PLAIN = "item", "plain"
GLINT_BLUE = style.ACCENT_HOVER          # the glints' halo: RammpUI's lighter blue, a white core
SIZE = 720                               # the menu frame (square: RammpUI's camera panel), px
NOTE_PX = 28


def shape_for(mask, box, label: str = "") -> Shape:
    """An item's outline as a Shape (source px): its mask's contours, or its box's rectangle where it has no mask."""
    if mask is not None and np.asarray(mask).any():
        return shape_of(np.asarray(mask, bool), label=label, box=tuple(float(v) for v in box) if box else None,
                        tolerance=1.0)
    x0, y0, x1, y1 = (float(v) for v in box)
    rect = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
    return Shape((rect,), (x0, y0, x1, y1), label)


def _frame_pts(layout, pts: np.ndarray) -> np.ndarray:
    sx, sy = layout.scale
    out = np.empty_like(pts, dtype=np.float32)
    out[:, 0] = layout.shown[0] + (pts[:, 0] - layout.region[0]) * sx
    out[:, 1] = layout.shown[1] + (pts[:, 1] - layout.region[1]) * sy
    return out


_SHIFT = 3


def _coverage(layout, polys, thickness: int, pad: int = 0):
    """Anti-aliased coverage (uint8) of polygon outlines `thickness` px wide, cut to the shown image: (m, x0, y0)."""
    if not polys:
        return None
    allp = np.concatenate(polys)
    pad = thickness + pad + 2
    ax0, ay0, ax1, ay1 = layout.shown
    x0 = max(int(allp[:, 0].min()) - pad, int(ax0))
    y0 = max(int(allp[:, 1].min()) - pad, int(ay0))
    x1 = min(int(allp[:, 0].max()) + pad + 1, int(ax1))
    y1 = min(int(allp[:, 1].max()) + pad + 1, int(ay1))
    if x1 <= x0 or y1 <= y0:
        return None
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    k = float(1 << _SHIFT)
    ip = [np.round((p - (x0, y0)) * k).astype(np.int32) for p in polys]
    cv2.polylines(m, ip, True, 255, max(1, int(thickness)), cv2.LINE_AA, _SHIFT)
    return m, x0, y0


def _along(poly: np.ndarray, fractions) -> np.ndarray:
    """Points at `fractions` (0..1) of a closed polygon's length."""
    p = np.vstack([poly, poly[:1]]).astype(np.float64)
    seg = np.hypot(*np.diff(p, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    L = cum[-1]
    if L <= 0:
        return np.repeat(p[:1], len(fractions), 0)
    s = (np.asarray(fractions, float) % 1.0) * L
    i = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1)
    f = (s - cum[i]) / np.maximum(seg[i], 1e-9)
    return p[i] + (p[i + 1] - p[i]) * f[:, None]


def _hash01(a: int, b: int) -> float:
    return ((a * 73856093) ^ (b * 19349663) ^ 0x5BD1E995) % 1000 / 1000.0


@dataclass(frozen=True, eq=False)
class Outlines:
    """Items outlined on the image (see the module note). shapes: taps.Shape (source px); labels: one each ("" none);
    kinds: ITEM (a choice) or PLAIN; selected: an index or None; t: seconds (the glints' and the glow's clock: set it
    where the Overlay is built); sparkle False: still outlines (reduced motion, or drawn in the engine's process)."""

    shapes: tuple = ()
    labels: tuple = ()
    kinds: tuple = ()
    selected: int | None = None
    t: float = 0.0
    sparkle: bool = True
    keep_out: tuple = ()
    width: float = 5.0                   # the outline, px at 720 (the selected one 1.4x)
    show_labels: bool = True
    z: float = Z_LAYER

    def _kind(self, i: int) -> str:
        return self.kinds[i] if i < len(self.kinds) else ITEM

    def draw(self, canvas, layout) -> None:
        polys = [[_frame_pts(layout, c) for c in s.contours if len(c) >= 3] for s in self.shapes]
        w = max(1, canvas.px(self.width))
        for i, ps in enumerate(polys):                       # plain ones: thin and quiet, no glints
            if i != self.selected and self._kind(i) == PLAIN and ps:
                self._stroke(canvas, layout, ps, max(1, canvas.px(2.5)), style.TEXT_SECONDARY, 0.8, edge=0.45)
        for i, ps in enumerate(polys):
            if i != self.selected and self._kind(i) != PLAIN and ps:
                self._stroke(canvas, layout, ps, w, style.ITEM_BLUE, 1.0, edge=0.6)
                if self.sparkle:
                    self._glints(canvas, layout, ps, i)
        sel = self.selected
        if sel is not None and 0 <= sel < len(polys) and polys[sel]:
            self._glow(canvas, layout, polys[sel])
            self._stroke(canvas, layout, polys[sel], max(1, int(round(w * 1.4))), style.ROLE_SELECTED, 1.0, edge=0.8)
        if self.show_labels:
            self._labels(canvas, layout)

    @staticmethod
    def _stroke(canvas, layout, ps, w: int, rgb, alpha: float, edge: float) -> None:
        dark = _coverage(layout, ps, w + max(2, canvas.px(4)))
        if dark is not None and edge > 0:                    # a dark edge: the line reads on a white table
            canvas.tint(dark[0], dark[1], dark[2], style.DARK_TEXT, edge)
        got = _coverage(layout, ps, w)
        if got is not None:
            canvas.tint(got[0], got[1], got[2], rgb, alpha)

    def _glow(self, canvas, layout, ps) -> None:
        """A soft gold glow round the selected outline, breathing slowly (0.5 Hz, 0.45-0.75): RAMMS's golden
        highlight. Gaussian of a thick stroke, over the image only."""
        sigma = max(2.0, canvas.px(9))
        got = _coverage(layout, ps, max(2, canvas.px(10)), pad=int(3 * sigma))
        if got is None:
            return
        m, x0, y0 = got
        soft = cv2.convertScaleAbs(cv2.GaussianBlur(m, (0, 0), sigma), alpha=2.2)   # (a halo, full near the line)
        a = 0.7 + 0.12 * math.sin(2 * math.pi * 0.5 * float(self.t))
        canvas.tint(soft, x0, y0, style.SCAN_GOLD, a)

    def _glints(self, canvas, layout, ps, i: int) -> None:
        """A few light-blue glints riding round the outline (one per ~85 px of it, 2-10), each twinkling with its
        own phase about once a second: the sparkle on the blue."""
        poly = max(ps, key=lambda p: cv2.arcLength(p.reshape(-1, 1, 2), True))
        L = float(cv2.arcLength(poly.reshape(-1, 1, 2), True))
        n = int(min(10, max(2, round(L / max(canvas.px(85), 1)))))
        t = float(self.t)
        drift = 0.035 * t                                    # (once round in ~30 s: alive, never busy)
        fr = (np.arange(n) + np.array([_hash01(i, k) * 0.6 for k in range(n)])) / n + drift
        pts = _along(poly, fr)
        tw = np.array([0.5 + 0.5 * math.sin(2 * math.pi * (1.0 * t + _hash01(k, i + 7))) for k in range(n)])
        a = np.clip(0.3 + 0.7 * tw, 0.0, 1.0)
        x0, y0, x1, y1 = (int(v) for v in layout.shown)
        roi = canvas.img[y0:y1, x0:x1]
        sp = Sparkles(x=pts[:, 0] - x0, y=pts[:, 1] - y0, a=a, cell=np.arange(n))
        _stamp(layout.s).draw(roi, sp, canvas.c(GLINT_BLUE), canvas.c(style.WHITE))

    def _labels(self, canvas, layout) -> None:
        idx = [i for i, s in enumerate(self.shapes) if i < len(self.labels) and self.labels[i] and s.box is not None]
        if not idx:
            return
        anchors, sizes, looks = [], [], []
        for i in idx:
            b = layout.box_to_frame(self.shapes[i].box)
            anchors.append((min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])))
            if i == self.selected:
                px, fill, ink = canvas.px(style.TEXT_LABEL_SELECTED), style.ROLE_SELECTED, style.DARK_TEXT
            elif self._kind(i) == PLAIN:
                px, fill, ink = canvas.px(style.TEXT_LABEL), style.LETTERBOX, style.TEXT_SECONDARY
            else:
                px, fill, ink = canvas.px(style.TEXT_LABEL), style.ITEM_BLUE, style.WHITE
            tw, th = canvas.text_size(self.labels[i], px)
            sizes.append([(tw + 2 * canvas.px(14), th + 2 * canvas.px(5))])
            looks.append((px, fill, ink))
        order = sorted(range(len(idx)), key=lambda k: (idx[k] != self.selected, self._kind(idx[k]) == PLAIN, k))
        keep = tuple(r for r in (k.rect(canvas, layout) for k in self.keep_out) if r is not None)
        placed = place_labels(anchors, sizes, layout.shown, order=order, gap=canvas.px(LABEL_GAP), scale=layout.s,
                              keep_out=keep)
        for k in order:                                      # leaders first, then the pills over them
            if placed[k] is None:
                continue
            line = leader_line(placed[k][0], anchors[k], canvas.px(10))
            if line is not None:
                p, q = ((int(round(x)), int(round(y))) for x, y in line)
                cv2.line(canvas.img, p, q, canvas.c(style.DARK_TEXT), canvas.px(5), cv2.LINE_AA)
                cv2.line(canvas.img, p, q, canvas.c(looks[k][1]), canvas.px(3), cv2.LINE_AA)
        for k in order:
            if placed[k] is None:
                continue
            x0, y0 = placed[k][0][:2]
            px, fill, ink = looks[k]
            canvas.pill(self.labels[idx[k]], x0, y0, px, fill, ink)


@dataclass(frozen=True)
class FootBand:
    """A slate band along the image's foot (the wrist view: no info band of its own) with the stick's hints, or a
    hold's countdown filling it yellow: (text, fraction), as the menu's info band draws them."""

    hints: tuple = ()
    countdown: tuple | None = None
    z: float = Z_LAYER + 1

    def draw(self, canvas, layout) -> None:
        if not self.hints and self.countdown is None:
            return
        x0, y0, x1, y1 = layout.area
        h = canvas.px(60)
        canvas.fill(x0, y1 - h, x1, y1, style.BAND)
        if self.countdown is not None:
            canvas.countdown(str(self.countdown[0]), float(self.countdown[1]), y1 - h, y1, px=30)
        else:
            canvas.hints(tuple(self.hints), y1 - h, y1, px=30)


def crop_round(boxes, w: int, h: int, margin: float = 0.15, min_px: float = 40.0):
    """The source region round every box, grown by margin of its size (at least min_px each way): the picture zoomed
    onto the meal's items (render() widens it to the panel's shape)."""
    if not boxes:
        return None
    b = np.asarray(boxes, float).reshape(-1, 4)
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    mx, my = max(margin * (x1 - x0), min_px), max(margin * (y1 - y0), min_px)
    return (max(0.0, x0 - mx), max(0.0, y0 - 1.6 * my), min(float(w), x1 + mx), min(float(h), y1 + my))


def menu_overlay(outlines: Outlines, title: str, hints=(), message: str = "", countdown=None, crop=None,
                 ripple=None) -> Overlay:
    """The meal menu's Overlay: title, the outlines, the stick's hints (or a hold's countdown: (text, fraction)), a
    note in the info band where there are no hints, a tap's ripple."""
    layers = (outlines,) + ((ripple,) if ripple is not None else ())
    cd = Countdown(float(countdown[1]), str(countdown[0])) if countdown is not None else None
    return Overlay(title=title, hints=tuple(hints), message=message, countdown=cd, crop=crop, layers=layers)


def layout_of(rgb_shape, overlay: Overlay, height: int = SIZE):
    """The frame's geometry (taps map through it): the same render() draws with."""
    return layout_for(rgb_shape, overlay, aspect=1.0, height=height)


def ripple_at(xy_source, phase: float, hit: bool) -> TapRipple:
    return TapRipple(tuple(float(v) for v in xy_source), float(phase), hit=bool(hit))


class Renderer:
    """render() in the toolkit's worker process for the node's life (started in the background at the first use),
    else in the calling thread. in_worker: whether frames are drawn off the engine's process now."""

    _one = None
    _lock = threading.Lock()

    def __init__(self):
        self._r = None
        self.why = "starting"
        self._ready = threading.Event()
        threading.Thread(target=self._start, name="meal_view_renderer", daemon=True).start()

    @classmethod
    def get(cls) -> Renderer:
        with cls._lock:
            if cls._one is None:
                cls._one = cls()
            return cls._one

    def _start(self) -> None:
        try:
            from rammp_feeding.ramms_ui_tools import ProcessRenderer
            r = ProcessRenderer(fallback=True, timeout_s=2.0)
            if r.alive:
                self._r, self.why = r, ""
            else:
                self.why = "the render worker did not start: %s" % r.fallback_reason
        except Exception as e:  # noqa: BLE001
            self.why = "the render worker did not start: %r" % (e,)
        finally:
            self._ready.set()

    @property
    def in_worker(self) -> bool:
        r = self._r
        return r is not None and r.alive

    def wait(self, timeout_s: float) -> bool:
        self._ready.wait(timeout_s)
        return self.in_worker

    def render(self, image, overlay, height: int = SIZE) -> np.ndarray:
        r = self._r
        if r is not None and r.alive:
            return r.render(image, overlay, bgr=False, aspect=1.0, height=height)
        return render(image, overlay, bgr=False, aspect=1.0, height=height)
