"""Peering into a cavity (a microwave, an oven, a cupboard): a few items seen through an opening,
one chosen by a joystick flick or a tap on the feed, the view following the choice, and what the
opening cuts off.

    Found        one item seen inside: its box, label and mask (source px)
    cut_sides    the sides of an item's box that the opening (the door frame) or the image cuts
    CutMarks     a layer: the selected box's edges continued, dashed, past a side that is cut
    EdgeTabs     a layer: a blue tab at the image's edge for every item out of view ("< mug"),
                 tappable; edge_tabs() gives their rectangles
    Choice       the engine's state: the items left to right, the one selected, a flick steps, a
                 tap picks (on a tab, or taps.pick_mask on the image), the crop that frames the
                 selection and its neighbours (pan.crop), the layers (boxes.Boxes, the tabs, the
                 cut marks, the tap's ripple)
    title_for, panel_for
                 the words: the title band; the panel's sentences and their style

Warnings follow docs/STYLE_GUIDE.md: a caution the user must read ("it may be hot") is a panel
sentence with style "warning", beside the Grab button it is about. The feed carries no warning and
no message pill while the user chooses: nothing in the image is yellow but the selection, and the
top of the image (the cavity's empty ceiling) stays free for the stick dial; a pill there would
push the dial down onto the items.

Pure: numpy, cv2 and the package's own geometry, no ROS, no clock (times are passed in).
"""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from .boxes import Boxes, Item
from .gestures import ARROW, DOWN, LEFT, RIGHT, UP
from .pan import crop
from .render import Z_BOXES
from .style import (
    DARK_TEXT,
    ROLE_ITEM,
    ROLE_SELECTED,
    ROLE_TEXT,
    TEXT_LABEL,
    TEXT_LABEL_SELECTED,
    text_alpha,
)
from .taps import RIPPLE_S, Mask, Pick, _Mark, frame_point, pick_mask, source_radius

XYXY = tuple[float, float, float, float]

CUT_MARGIN_PX = 6.0  # a box side this close to the opening's edge (source px) counts as cut
MAX_ZOOM = 1.6  # the crop never zooms in further than this (one item: some cavity round it)
MARGIN = 0.05  # round the framed boxes, a fraction of the image's width (pan.crop)
TAB_GAP, TAB_CLEAR = 8, 14  # px at 720: between tabs; between a tab and a box (or its label)
TAB_PAD = (12, 5)  # px at 720: a tab's padding, as a label pill's
TAP_MIN = 64  # px at 720: a tab's tap target is at least this tall and wide (the style guide)
DIAL_ZONE = (250, 120)  # px at 720: a corner where guides.StickDial may sit (its card, a margin)

NOTHING_INSIDE = "Nothing inside"
WARNING = "warning"  # RunUI.send(style=...): the panel shows the sentence as a warning
LOOK_AGAIN = "Look again"


@dataclass(frozen=True, eq=False)
class Found:
    """One item seen inside. `box`: source px. `mask`: the item's pixels (bool, the source's
    size) for picking by tap; None: its box is used. `key`: its identity (SAM 3's instance_id)."""

    box: XYXY
    label: str
    mask: np.ndarray | None = field(default=None, repr=False)
    key: str = ""

    @property
    def centre(self) -> tuple[float, float]:
        return (self.box[0] + self.box[2]) / 2.0, (self.box[1] + self.box[3]) / 2.0


def cut_sides(box: XYXY, opening: XYXY, margin: float = CUT_MARGIN_PX, sides=None) -> tuple:
    """The sides (gestures.LEFT, RIGHT, UP, DOWN) of `box` that reach within `margin` source px of
    the edge of `opening` (the cavity as the camera sees it through the door, clipped to the
    image), or past it: there the door frame, the cavity's lip or the image's edge cuts the item
    off and part of it is hidden. `sides`: the ones to check (default all four)."""
    x0, y0, x1, y1 = box
    ox0, oy0, ox1, oy1 = opening
    hit = {
        LEFT: x0 <= ox0 + margin,
        RIGHT: x1 >= ox1 - margin,
        UP: y0 <= oy0 + margin,
        DOWN: y1 >= oy1 - margin,
    }
    return tuple(d for d in (sides or (LEFT, RIGHT, UP, DOWN)) if hit[d])


def _clip(box, w: int, h: int) -> XYXY:
    return max(box[0], 0.0), max(box[1], 0.0), min(box[2], float(w)), min(box[3], float(h))


# ---------------------------------------------------------------- tabs for items out of view


def _px(v: float, layout) -> int:
    return max(1, int(round(v * layout.s)))  # as Canvas.px


@dataclass(frozen=True)
class Tab:
    """One edge tab: the item's index, the side it is off, its drawn rectangle and its tap target
    (frame px), whether it is the selected item's, and its text size (frame px)."""

    index: int
    side: str
    rect: tuple[int, int, int, int]
    target: tuple[int, int, int, int]
    selected: bool = False
    px: int = 0


def edge_tabs(layout, items: Sequence[tuple[XYXY, str]], selected: int | None = None) -> list[Tab]:
    """A tab for every item (box in source px, label) wholly off the shown image, `selected` (an
    index) marked: on the side it is off (left or right, else up or down), as near its
    height (or across position) as it can be while it keeps off the boxes on the image (and the
    room above each for its label), out of the corners where guides.StickDial may sit when it
    can, clear of the other tabs and on the image. Deterministic geometry: the EdgeTabs layer
    draws exactly these, and Choice.tap_at hits exactly these."""
    sx0, sy0, sx1, sy1 = layout.shown
    px = _px(TEXT_LABEL, layout)
    px_sel = _px(TEXT_LABEL_SELECTED, layout)
    padx, pady = _px(TAB_PAD[0], layout), _px(TAB_PAD[1], layout)
    gap, clear, step = _px(TAB_GAP, layout), _px(TAB_CLEAR, layout), _px(4, layout)
    inset = 0  # flush with the image's edge: a tab, not a label
    arrow = int(px * 0.62)
    lift = text_alpha("Ag", px).shape[0] + 2 * pady + gap  # a label's room above its box
    per_side: dict[str, list] = {LEFT: [], RIGHT: [], UP: [], DOWN: []}
    boxes = []  # what is on the image: the boxes, each with its label's room above
    for i, (box, label) in enumerate(items):
        fx0, fy0, fx1, fy1 = layout.box_to_frame(box)
        if fx1 >= sx0 and fx0 <= sx1 - 1 and fy1 >= sy0 and fy0 <= sy1 - 1:
            boxes.append((max(fx0, sx0), max(fy0 - lift, sy0), min(fx1, sx1), min(fy1, sy1)))
            continue
        side = LEFT if fx1 < sx0 else RIGHT if fx0 > sx1 - 1 else UP if fy1 < sy0 else DOWN
        tpx = px_sel if i == selected else px
        th, tw = text_alpha(label, tpx).shape if label else (tpx, 0)
        w = padx + arrow + (padx // 2 + tw if label else 0) + padx
        h = th + 2 * pady
        per_side[side].append((i, w, h, (fx0 + fx1) / 2.0, (fy0 + fy1) / 2.0, tpx))
    dw, dh = _px(DIAL_ZONE[0], layout), _px(DIAL_ZONE[1], layout)
    corners = [
        (sx0, sy0, sx0 + dw, sy0 + dh),
        (sx1 - dw, sy0, sx1, sy0 + dh),
        (sx0, sy1 - dh, sx0 + dw, sy1),
        (sx1 - dw, sy1 - dh, sx1, sy1),
    ]
    out = []
    for side, tabs in per_side.items():
        vertical = side in (LEFT, RIGHT)
        tabs.sort(key=lambda t: (t[0] != selected, t[4] if vertical else t[3]))  # selected first
        lo = sy0 + inset if vertical else sx0 + inset
        hi = sy1 - inset if vertical else sx1 - inset
        placed = []

        def rect_at(a, w, h, side=side, vertical=vertical):
            if vertical:
                x = sx0 + inset if side == LEFT else sx1 - inset - w
                return (int(x), int(round(a)), int(x + w), int(round(a)) + h)
            y = sy0 + inset if side == UP else sy1 - inset - h
            return (int(round(a)), int(y), int(round(a)) + w, int(y + h))

        for i, w, h, cx, cy, tpx in tabs:
            size = h if vertical else w
            ideal = (cy if vertical else cx) - size / 2.0
            best, best_cost = None, math.inf
            for a in range(int(lo), int(hi - size) + 1, step):
                r = rect_at(a, w, h)
                if any(_overlap(r, q, gap) for q in placed):
                    continue
                area = float(w * h)
                cost = (
                    10.0 * sum(_overlap(r, b, clear) for b in boxes) / area
                    + sum(_overlap(r, c) for c in corners) / area
                    + 0.5 * abs(a - ideal) / max(hi - lo, 1)
                )
                if cost < best_cost:
                    best, best_cost = r, cost
            if best is None:  # no room left on this side: overlap the last one
                best = rect_at(min(max(ideal, lo), hi - size), w, h)
            placed.append(best)
            out.append(Tab(i, side, best, _target(best, _px(TAP_MIN, layout)), i == selected, tpx))
    return out


def _overlap(a, b, grow: float = 0.0) -> float:
    """The area two rectangles share, `grow` px added round `b`."""
    ox = min(a[2], b[2] + grow) - max(a[0], b[0] - grow)
    oy = min(a[3], b[3] + grow) - max(a[1], b[1] - grow)
    return ox * oy if ox > 0 and oy > 0 else 0.0


def _target(rect, least: int):
    x0, y0, x1, y1 = rect
    gx, gy = max(0, least - (x1 - x0)) // 2 + 1, max(0, least - (y1 - y0)) // 2 + 1
    return x0 - gx, y0 - gy, x1 + gx, y1 + gy


@dataclass(frozen=True)
class EdgeTabs:
    """A layer: a tab at the image's edge for every item out of view (edge_tabs), flush with the
    edge it is off, an arrow pointing out beside that edge and the item's label: blue
    (ROLE_ITEM) with white text at 28 px; the selected item's (out of view while the view pans to
    it, or when it cannot) yellow with dark text at 32 px, as its box would be. A tap on a tab
    selects its item (Choice.tap_at). Use it with boxes.Boxes(offscreen=False): every indicator
    of an item out of view is a tab, never a label set over another item's box."""

    items: tuple[tuple[XYXY, str], ...] = ()
    selected: int | None = None
    z: float = Z_BOXES + 1

    def draw(self, canvas, layout) -> None:
        padx = canvas.px(TAB_PAD[0])
        for tab in edge_tabs(layout, self.items, self.selected):
            x0, y0, x1, y1 = tab.rect
            fill, ink = (ROLE_SELECTED, DARK_TEXT) if tab.selected else (ROLE_ITEM, ROLE_TEXT)
            r = min(y1 - y0, x1 - x0) // 2
            canvas.round_rect(x0, y0, x1, y1, r, fill)
            flat = {  # square on the edge it sits on: a tab pulled out of the edge
                LEFT: (x0, y0, x0 + r, y1),
                RIGHT: (x1 - r, y0, x1, y1),
                UP: (x0, y0, x1, y0 + r),
                DOWN: (x0, y1 - r, x1, y1),
            }[tab.side]
            canvas.fill(*flat, fill)
            a = int(tab.px * 0.62)
            label = self.items[tab.index][1]
            alpha = text_alpha(label, tab.px) if label else None
            tw = alpha.shape[1] + padx // 2 if alpha is not None else 0
            ym = (y0 + y1) // 2
            ax = x1 - padx - a if tab.side == RIGHT else x0 + padx  # the arrow by its edge
            tx = x0 + padx if tab.side == RIGHT else x0 + padx + a + padx // 2
            canvas.arrow(ARROW[tab.side], ax, ym, a, ink)
            if alpha is not None and tw:
                canvas.blit(alpha, tx, ym - alpha.shape[0] / 2.0, ink)


# ---------------------------------------------------------------- an item the opening cuts


DASH, DASH_GAP, DASH_W = 12, 8, 5  # px at 720: a cut mark's dashes and their width
CUT_REACH = 0.45  # how far a cut mark reaches past the box: this much of its size, ...
CUT_REACH_MAX = 70  # ... at most this many px at 720


@dataclass(frozen=True)
class CutMarks:
    """A layer: the selected box's edges continued, dashed, past each side the opening cuts
    (`sides`, from cut_sides): the item goes on behind the door frame. In the selection's colour
    (it is part of the selected box) with a dark edge, as leader lines are; drawn over the boxes,
    clipped to the shown image (a side cut by the image's own edge has no room, and no mark)."""

    box: XYXY
    sides: tuple[str, ...] = ()
    z: float = Z_BOXES + 0.5

    def draw(self, canvas, layout) -> None:
        if not self.sides:
            return
        x0, y0, x1, y1 = layout.box_to_frame(self.box)
        sx0, sy0, sx1, sy1 = layout.shown
        rect = (sx0, sy0, sx1 - sx0, sy1 - sy0)
        t, edge = canvas.px(DASH_W), canvas.px(2)
        dash, space = canvas.px(DASH), canvas.px(DASH_GAP)
        segs = []
        for side in self.sides:
            n = min(
                CUT_REACH * ((x1 - x0) if side in (LEFT, RIGHT) else (y1 - y0)),
                canvas.px(CUT_REACH_MAX),
            )
            if side == RIGHT:
                segs += [((x1, y), (x1 + n, y)) for y in (y0, y1)]
            elif side == LEFT:
                segs += [((x0, y), (x0 - n, y)) for y in (y0, y1)]
            elif side == DOWN:
                segs += [((x, y1), (x, y1 + n)) for x in (x0, x1)]
            else:
                segs += [((x, y0), (x, y0 - n)) for x in (x0, x1)]
        for rgb, extra in ((DARK_TEXT, edge), (ROLE_SELECTED, 0)):
            for (ax, ay), (bx, by) in segs:
                length = math.hypot(bx - ax, by - ay)
                d = space  # the first dash starts a gap away from the box's corner
                while d < length:
                    e = min(d + dash, length)
                    p = (
                        int(round(ax + (bx - ax) * d / length)),
                        int(round(ay + (by - ay) * d / length)),
                    )
                    q = (
                        int(round(ax + (bx - ax) * e / length)),
                        int(round(ay + (by - ay) * e / length)),
                    )
                    ok, p, q = cv2.clipLine(rect, p, q)
                    if ok:
                        cv2.line(canvas.img, p, q, canvas.c(rgb), t + extra, cv2.LINE_AA)
                    d = e + space


# ---------------------------------------------------------------- the choice


class Choice:
    """The choice among `items` (Found) seen in a `size` (w, h) source image through `opening`
    (the cavity's box, source px; default the whole image). Items are ordered left to right (by
    box centre): a flick left or right steps through them. The first selected is the one nearest
    the opening's centre (the front of the turntable). Call step() / tap_at() from the engine's
    loop and crop_target() / layers() from the feed's overlay function (any thread)."""

    def __init__(
        self,
        items: Sequence[Found],
        size: tuple[int, int],
        *,
        opening: XYXY | None = None,
        max_zoom: float = MAX_ZOOM,
        margin: float = MARGIN,
        ripple_s: float = RIPPLE_S,
        cut_margin: float = CUT_MARGIN_PX,
    ):
        self.w, self.h = int(size[0]), int(size[1])
        self.items = tuple(sorted(items, key=lambda f: f.centre[0]))
        whole = (0, 0, self.w, self.h)
        self.opening = _clip(opening if opening is not None else whole, self.w, self.h)
        self.max_zoom, self.margin = float(max_zoom), float(margin)
        self.ripple_s, self.cut_margin = float(ripple_s), float(cut_margin)
        self.masks = [self._mask_of(f) for f in self.items]
        self._lock = threading.Lock()
        self._mark = None
        self.k: int | None = None
        if self.items:
            ox = (self.opening[0] + self.opening[2]) / 2
            oy = (self.opening[1] + self.opening[3]) / 2
            d = [(f.centre[0] - ox) ** 2 + (f.centre[1] - oy) ** 2 for f in self.items]
            self.k = int(np.argmin(d))

    def _mask_of(self, f: Found) -> Mask:
        if f.mask is not None:
            return Mask(f.mask, f.label, f.key, box=f.box)
        m = np.zeros((self.h, self.w), bool)
        x0, y0, x1, y1 = (int(round(v)) for v in _clip(f.box, self.w, self.h))
        m[y0:y1, x0:x1] = True
        return Mask(m, f.label, f.key, box=f.box)

    # ---------------------------------------------------------------- what is selected

    @property
    def selected(self) -> Found | None:
        k = self.k
        return None if k is None else self.items[k]

    def select(self, k: int) -> None:
        if not 0 <= k < len(self.items):
            raise IndexError(f"no item {k} of {len(self.items)}")
        with self._lock:
            self.k = int(k)

    def steps(self) -> dict:
        """{direction: "item"} for a flick that steps from here, for guides.Phase.press; the
        other directions exit when held (R4). One item: nothing steps, every direction exits."""
        k, n = self.k, len(self.items)
        out = {}
        if k is not None and k > 0:
            out[LEFT] = "item"
        if k is not None and k < n - 1:
            out[RIGHT] = "item"
        return out

    def step(self, direction: str) -> bool:
        """A flick: the next item that way. False when there is none (the selection stays)."""
        with self._lock:
            if self.k is None:
                return False
            k = self.k + (-1 if direction == LEFT else 1 if direction == RIGHT else 0)
            if k == self.k or not 0 <= k < len(self.items):
                return False
            self.k = k
            return True

    def tap(self, xy, now: float, radius: float = 0.0) -> Pick:
        """A tap at source point `xy` (radius: taps.source_radius(layout)): the item under it, or
        the nearest within `radius`, is selected. A miss keeps the selection."""
        p = pick_mask(self.masks, xy, radius)
        with self._lock:
            if p.index is not None:
                self.k = p.index
            self._mark = _Mark(tuple(map(float, xy)), now, p.index is not None)
        return p

    def tap_at(self, layout, tap_point, image_size=None, now: float = 0.0) -> Pick:
        """A tap from RammpUI (`tap_point` in pixels of a frame `image_size` big; ros.tap_of)
        on the frame drawn with `layout` (feed.layout): on an edge tab, its item; on the image,
        tap(); elsewhere nothing. Pick.how is "tab", "inside", "near", "none" or "off"."""
        fx, fy = frame_point(layout, tap_point, image_size)
        for tab in edge_tabs(layout, self._boxes(), self.k):
            x0, y0, x1, y1 = tab.target
            if x0 <= fx < x1 and y0 <= fy < y1:
                with self._lock:
                    self.k = tab.index
                    self._mark = _Mark((fx, fy), now, True, True)
                return Pick(tab.index, "tab")
        xy = layout.to_source((fx, fy))
        if xy is None:
            with self._lock:
                self._mark = _Mark((fx, fy), now, False, True)
            return Pick(None, "off")
        return self.tap(xy, now, source_radius(layout))

    def cut(self) -> tuple:
        """The sides of the selected item that the opening cuts (cut_sides), () when none."""
        f = self.selected
        return () if f is None else cut_sides(f.box, self.opening, self.cut_margin)

    # ---------------------------------------------------------------- what to show

    def crop_target(self):
        """The crop (pan.crop) that frames the selected item and its neighbours in flick order,
        at most max_zoom; with nothing selected, the opening. None: the whole image. Feed it to a
        pan.CropTween so the view eases while the selection jumps."""
        k = self.k
        if k is None:
            return crop([self.opening], None, self.w, self.h, self.max_zoom, self.margin)
        near = [f.box for f in self.items[max(k - 1, 0) : k + 2]]
        x0, y0, x1, y1 = self.items[k].box
        reach = CUT_REACH * max(x1 - x0, y1 - y0)
        for side in self.cut():  # room past a cut side: the door frame and the cut marks show
            near.append(
                {
                    LEFT: (x0 - reach, y0, x0, y1),
                    RIGHT: (x1, y0, x1 + reach, y1),
                    UP: (x0, y0 - reach, x1, y0),
                    DOWN: (x0, y1, x1, y1 + reach),
                }[side]
            )
        return crop(near, self.items[k].box, self.w, self.h, self.max_zoom, self.margin)

    def _boxes(self):
        return tuple((f.box, f.label) for f in self.items)

    def layers(self, now: float) -> tuple:
        """The items as a boxes.Boxes layer (the selected one yellow, the rest blue and not
        dimmed: the user is choosing among them), a tab at the edge for each one out of view,
        cut marks where the opening cuts the selected one, and for RIPPLE_S after a tap, its
        white ripple."""
        with self._lock:
            k, mark = self.k, self._mark
        items = tuple(Item(f.box, f.label, i == k, key=f.key) for i, f in enumerate(self.items))
        out = [Boxes(items, dim=False, offscreen=False), EdgeTabs(self._boxes(), k)]
        if k is not None:
            sides = cut_sides(self.items[k].box, self.opening, self.cut_margin)
            if sides:
                out.append(CutMarks(self.items[k].box, sides))
        ripple = mark.layer(now, self.ripple_s) if mark else None
        return tuple(out + ([ripple] if ripple else []))


# ---------------------------------------------------------------- words


def title_for(choice: Choice) -> str:
    """The title band: the selected item and where it is in the order ("Bowl · 2 of 3"), the
    item alone when it is the only one, "Nothing inside" when there is none."""
    f = choice.selected
    if f is None:
        return NOTHING_INSIDE
    name = f.label[:1].upper() + f.label[1:]
    n = len(choice.items)
    return name if n == 1 else f"{name} · {choice.k + 1} of {n}"


def panel_for(choice: Choice, hot: bool) -> tuple[str, str | None]:
    """The panel's sentences for the choice and their style, for RunUI.send(message, buttons,
    style=...): "warning" while the food may be hot, so the caution sits in the panel beside the
    Grab button it is about, never as a yellow thing in the image."""
    f = choice.selected
    if f is None:
        return f"Nothing inside the microwave. Press {LOOK_AGAIN}, or Exit.", None
    n = len(choice.items)
    if n == 1:
        say = [f"One item inside: the {f.label}. Press Grab to take it out."]
    else:
        say = [f"{n} items inside. Choose one with the joystick or tap it, then press Grab."]
    if choice.cut():
        say.append(f"The {f.label} is partly hidden: {LOOK_AGAIN} moves the camera to see it.")
    if hot:
        say.append("It may be hot: the arm holds it by the rim and keeps it level.")
    say.append("Hold the joystick up or down to exit.")
    return " ".join(say), (WARNING if hot else None)
