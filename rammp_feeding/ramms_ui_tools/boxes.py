"""Bounding boxes on the overlay frame: labels that never collide, selected / other / dimmed
styles, and boxes that come from 3D so they stay on objects while the camera moves.

    Item            one box to draw: source px, label, selected, optional score, mask, wireframe
    Boxes           a layer drawing Items (rectangles or corner brackets, dimming, an edge arrow
                    for a selected item off the shown image)
    draw_items      the same, called directly (render()'s built-in boxes use it)
    place_labels    the label placement alone: greedy over candidate positions, pure geometry

    Box3D           an object's 3D box (centre, size, rotation) in a fixed frame S
    box3d_corners, project_box3d, cuboid_edges, reproject
                    the 3D box on a camera image, given T_cam_S (S -> the camera's optical frame)
                    and K; corners behind the camera are clipped at a near plane, not dropped
    BoxFollow       per-object smoothing of 2D boxes (deadband + exponential approach)
    LiveOrStill     each frame: draw on the live frame (its own pose) or fall back to the photo
    FramePicker     the newest frame the camera's pose is known for at its own stamp, or the photo

Label placement: each label is a pill. The selected item's is placed first, then the others top to
bottom, left to right. Each takes the cheapest free position among: above the box (left, right or
centred), below it, just inside its top, beside it, and those positions nudged sideways or stacked
next to labels already placed. A position must lie inside the image area (between the bands, so
never under the title) and must not touch a placed label; overlapping other boxes costs extra (the
selected box most). With no free position the label is tried smaller, then left off (the box is
still drawn). A label set away from its box gets a thin leader line to it.

Pure numpy + cv2 + PIL (through Canvas): no ROS. Items and Boxes are frozen and pickle, so they
render the same in a worker process.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from .canvas import Canvas
from .frame import Layout
from .style import DARK_TEXT, ITEM_BLUE, ROLE_SELECTED, WHITE, text_alpha

Z_BOXES = 20.0  # render.Z_BOXES: the default z of a Boxes layer (render imports this module)

# sizes, px at 720 (Canvas.px scales them)
LABEL_PX, LABEL_PX_SELECTED = 28, 32  # pill text: as render()'s built-in boxes
LINE, LINE_SELECTED, LINE_DIMMED = 4, 6, 3  # outline thickness
LABEL_GAP = 4  # between a pill and its box, and between pills
SHRINK = 0.85  # a label with no free position is tried this much smaller, then left off
DIM_ALPHA = 0.45  # how much of a dimmed item's outline shows over the image
DIM_LABEL_ALPHA = 0.8  # ... and of its label: faded, still readable from the seat
AUTO_CORNERS = 6  # outline="auto": corner brackets above this many boxes on screen
LEADER_PX = 10  # a pill further than this from its box gets a leader line

# placement costs, px at 720: a family's rank, then the distance from its ideal spot
_RANK = {"above": 0.0, "below": 35.0, "inside": 45.0, "right": 55.0, "left": 60.0}
_OVER_BOX = 60.0  # per unit of pill area over another box
_OVER_SELECTED = 400.0  # ... over the selected item's box


# ================================================================ items and the layer


@dataclass(frozen=True)
class Item:
    """One box to draw. `xyxy`: source image pixels (may extend past the image or be wholly
    outside it). `key`: the object's identity (for BoxFollow and logs; not drawn)."""

    xyxy: tuple[float, float, float, float]
    label: str = ""
    selected: bool = False
    score: float | None = None  # drawn after the label ("cup 87%") when the layer shows scores
    # an outline of the object: a source-sized mask (bool or uint8). Pickled with every frame sent
    # to a worker (a 640 x 360 bool mask is 230 kB): give one to the selected item, not all.
    mask: np.ndarray | None = field(default=None, compare=False, repr=False)
    wire: tuple = ()  # a cuboid's edges, ((u0, v0, u1, v1), ...) source px: cuboid_edges()
    key: str = ""


@dataclass(frozen=True)
class Boxes:
    """A layer: `items` drawn with labels placed so none overlap. Use it in Overlay.layers in
    place of Overlay.boxes when you want more than the built-in look."""

    items: tuple[Item, ...] = ()
    outline: str = "rect"  # "rect", "corners" (brackets: busy scenes) or "auto" (corners above
    # AUTO_CORNERS boxes on screen)
    dim: bool = True  # when an item is selected, the others fade
    scores: bool = False  # the score after each label
    offscreen: bool = True  # a selected item off the shown image: an arrow at the edge toward it
    # things drawn over the image that labels must keep clear of: objects with
    # rect(canvas, layout) -> (x0, y0, x1, y1) frame px or None (guides.StickDial's card)
    keep_out: tuple = ()
    z: float = Z_BOXES

    def draw(self, canvas: Canvas, layout: Layout) -> None:
        rects = (k.rect(canvas, layout) for k in self.keep_out)
        draw_items(
            canvas,
            layout,
            self.items,
            outline=self.outline,
            dim=self.dim,
            scores=self.scores,
            offscreen=self.offscreen,
            keep_out=tuple(r for r in rects if r is not None),
        )


# ================================================================ drawing


def draw_items(
    canvas: Canvas,
    layout: Layout,
    items: Sequence[Item],
    *,
    outline: str = "rect",
    dim: bool = True,
    scores: bool = False,
    offscreen: bool = True,
    keep_out: Sequence = (),
) -> list:
    """Draw `items` (see Boxes); no label touches a `keep_out` rectangle (frame px). Returns
    each item's label pill rectangle (frame px) or None (no label, off the shown image with no
    arrow, or no free room), in `items`' order."""
    sx0, sy0, sx1, sy1 = layout.shown
    on, arrows = [], {}  # indices drawn as boxes; index -> arrow (tip, direction)
    frame_boxes = []
    for k, it in enumerate(items):
        x0, y0, x1, y1 = layout.box_to_frame(it.xyxy)
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        frame_boxes.append((x0, y0, x1, y1))
        if x1 < sx0 or y1 < sy0 or x0 > sx1 - 1 or y0 > sy1 - 1:
            if offscreen and it.selected and all(map(math.isfinite, (x0, y0, x1, y1))):
                arrows[k] = _edge_arrow(canvas, layout, ((x0 + x1) / 2, (y0 + y1) / 2))
            continue
        on.append(k)
    any_selected = any(items[k].selected for k in (*on, *arrows))  # shown: others dim
    if outline == "auto":
        outline = "corners" if len(on) > AUTO_CORNERS else "rect"

    def look(it):  # (colour, ink, line px@720, label px@720, alpha)
        if it.selected:
            return ROLE_SELECTED, DARK_TEXT, LINE_SELECTED, LABEL_PX_SELECTED, 1.0
        if dim and any_selected:
            return ITEM_BLUE, WHITE, LINE_DIMMED, LABEL_PX, DIM_ALPHA
        return ITEM_BLUE, WHITE, LINE, LABEL_PX, 1.0

    # the outlines, clamped inside the shown image as render()'s boxes are
    anchors = {}
    for k in on:
        t = canvas.px(look(items[k])[2])
        e = t // 2 + 1
        x0, y0, x1, y1 = frame_boxes[k]
        x0, x1 = (min(max(v, sx0 + e), sx1 - 1 - e) for v in (x0, x1))
        y0, y1 = (min(max(v, sy0 + e), sy1 - 1 - e) for v in (y0, y1))
        anchors[k] = (x0 - e, y0 - e, x1 + e, y1 + e)
    for k, (tip, d) in arrows.items():
        a = canvas.px(36)
        pts = _arrow_points(tip, d, a)
        anchors[k] = (*pts.min(axis=0), *pts.max(axis=0))

    # the labels: placed all together, the selected first
    texts = {}
    for k in anchors:
        it = items[k]
        text = it.label
        if scores and it.score is not None:
            text = f"{text} {round(100 * float(it.score))}%".strip()
        if text:
            texts[k] = text
    pad = (canvas.px(14), canvas.px(5))
    bounds = layout.area
    max_w = (bounds[2] - bounds[0]) - 2 * canvas.px(LABEL_GAP)
    sizes = {}
    for k, text in texts.items():
        px = canvas.fit_px(text, canvas.px(look(items[k])[3]), max_w - 2 * pad[0])
        alts = []
        for p in (px, max(8, int(px * SHRINK))):
            tw, th = canvas.text_size(text, p)
            alts.append((tw + 2 * pad[0], th + 2 * pad[1], p))
        sizes[k] = alts
    keys = list(anchors)
    order = sorted(
        range(len(keys)),
        key=lambda j: (not items[keys[j]].selected, anchors[keys[j]][1], anchors[keys[j]][0]),
    )
    weights = [_OVER_SELECTED if items[k].selected else _OVER_BOX for k in keys]
    own_blocks = [k in arrows for k in keys]  # an arrow's own label must not cover it
    got = place_labels(
        [anchors[k] for k in keys],
        [[(w, h) for w, h, _ in sizes[k]] if k in sizes else None for k in keys],
        bounds,
        order=order,
        gap=canvas.px(LABEL_GAP),
        scale=layout.s,
        weights=weights,
        own_blocks=own_blocks,
        keep_out=keep_out,
    )
    pills = [None] * len(items)
    placed = {}
    for j, k in enumerate(keys):
        if got[j] is not None:
            rect, alt = got[j]
            placed[k] = (rect, sizes[k][alt][2])
            pills[k] = rect

    # draw: every outline, then every label (no outline crosses a label); in each, the dimmed
    # items blended in together, then the others, the selected last (on top)
    def shapes(c: Canvas, ks) -> None:
        for k in ks:
            it = items[k]
            colour, _, line, _, _ = look(it)
            t = c.px(line)
            if k in arrows:
                pts = _arrow_points(*arrows[k], c.px(36)).astype(np.int32)
                cv2.fillConvexPoly(c.img, pts, c.c(colour), cv2.LINE_AA)
                cv2.polylines(c.img, [pts], True, c.c(DARK_TEXT), c.px(2), cv2.LINE_AA)
                continue
            e = t // 2 + 1
            ax0, ay0, ax1, ay1 = anchors[k]
            box = (ax0 + e, ay0 + e, ax1 - e, ay1 - e)
            if outline == "corners":
                _brackets(c, box, colour, t)
            else:
                c.round_rect(*box, c.px(10), colour, t)
            if it.mask is not None:
                _mask_outline(c, layout, it.mask, colour, c.px(2))
            if it.wire:
                _wire(c, layout, it.wire, colour, c.px(2))

    def leaders(c: Canvas, ks) -> None:
        for k in ks:
            if k in placed:
                _leader(c, placed[k][0], anchors[k], look(items[k])[0], c.px(LEADER_PX))

    def labels(c: Canvas, ks) -> None:
        for k in ks:
            if k in placed:
                colour, ink = look(items[k])[:2]
                rect, px = placed[k]
                c.round_rect(*rect, (rect[3] - rect[1]) // 2, colour)
                c.blit(text_alpha(texts[k], px), rect[0] + pad[0], rect[1] + pad[1], ink)

    drawn = list(anchors)
    faded = [k for k in drawn if look(items[k])[4] < 1.0]
    plain = [k for k in drawn if look(items[k])[4] >= 1.0 and not items[k].selected]
    chosen = [k for k in drawn if items[k].selected]
    steps = ((shapes, DIM_ALPHA), (leaders, DIM_LABEL_ALPHA), (labels, DIM_LABEL_ALPHA))
    for step, alpha in steps:  # every leader is under every label
        if faded:
            _blended(canvas, layout.area, alpha, lambda c, f=step: f(c, faded))
        step(canvas, plain)
        step(canvas, chosen)
    return pills


def _blended(canvas: Canvas, rect, alpha: float, paint) -> None:
    """`paint(c)` drawn on a copy of the frame, blended back over `rect` with opacity alpha."""
    top = canvas.img.copy()
    paint(Canvas(top, canvas.bgr))
    x0, y0, x1, y1 = rect
    roi = canvas.img[y0:y1, x0:x1]
    cv2.addWeighted(top[y0:y1, x0:x1], alpha, roi, 1.0 - alpha, 0.0, dst=roi)


def _brackets(c: Canvas, box, rgb, t: int) -> None:
    """Corner brackets on `box` (frame px): an L at each corner, a fifth of the shorter side
    long (at least 10 px, at most 26 px at 720)."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    n = int(min(max(min(x1 - x0, y1 - y0) / 5.0, c.px(10)), c.px(26), (x1 - x0) / 2, (y1 - y0) / 2))
    col = c.c(rgb)
    for cx, cy, dx, dy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        pts = np.array([(cx, cy + dy * n), (cx, cy), (cx + dx * n, cy)], np.int32)
        cv2.polylines(c.img, [pts], False, col, t + 1, cv2.LINE_AA)


def _mask_outline(c: Canvas, layout: Layout, mask: np.ndarray, rgb, t: int) -> None:
    """The outline of a source-sized mask, cut and scaled as the image is drawn."""
    m = layout.resample(np.asarray(mask) > 0, cv2.INTER_NEAREST).view(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        x0, y0 = layout.shown[:2]
        cv2.drawContours(c.img, contours, -1, c.c(rgb), t, cv2.LINE_AA, offset=(x0, y0))


def _wire(c: Canvas, layout: Layout, edges, rgb, t: int) -> None:
    """Line segments in source px (a cuboid's edges), drawn clipped to the shown image."""
    x0, y0, x1, y1 = layout.shown
    rect = (x0, y0, x1 - x0, y1 - y0)
    col = c.c(rgb)
    lim = 1e6  # projected points near the camera's plane may be huge: keep them int-safe
    for u0, v0, u1, v1 in edges:
        a = np.clip(layout.to_frame((u0, v0)), -lim, lim)
        b = np.clip(layout.to_frame((u1, v1)), -lim, lim)
        ok, p, q = cv2.clipLine(
            rect, tuple(int(round(v)) for v in a), tuple(int(round(v)) for v in b)
        )
        if ok:
            cv2.line(c.img, p, q, col, t, cv2.LINE_AA)


def leader_line(pill, box, far: float):
    """The leader from a pill to its box ((x, y) on the pill's edge, (x, y) on the box's edge),
    or None when the gap between them is at most `far` px (adjacent: no line needed). Frame px.
    The line meets the box's edge facing the pill, away from its corners (the middle half of
    that edge), so it doesn't end where two boxes meet."""
    dx = max(box[0] - pill[2], pill[0] - box[2], 0.0)
    dy = max(box[1] - pill[3], pill[1] - box[3], 0.0)
    if math.hypot(dx, dy) <= far:
        return None
    pcx, pcy = (pill[0] + pill[2]) / 2, (pill[1] + pill[3]) / 2
    qx, qy = (box[2] - box[0]) / 4, (box[3] - box[1]) / 4
    bx = min(max(pcx, box[0] + qx), box[2] - qx)
    by = min(max(pcy, box[1] + qy), box[3] - qy)
    if dy >= dx:  # above or below: the top or bottom edge
        by = box[3] if pill[1] >= box[3] else box[1]
    else:  # beside: the left or right edge
        bx = box[2] if pill[0] >= box[2] else box[0]
    px_ = min(max(bx, pill[0]), pill[2])
    py_ = min(max(by, pill[1]), pill[3])
    return (px_, py_), (bx, by)


def _leader(c: Canvas, pill, box, rgb, far: int) -> None:
    """A thin line in the label's colour from a pill set away from its box to the box, ending
    in a dot on the box, with a dark edge so it reads over any image. Drawn under every label."""
    got = leader_line(pill, box, far)
    if got is None:
        return
    p, q = ((int(round(x)), int(round(y))) for x, y in got)
    t, r = c.px(3), c.px(5)
    for rgb_, extra in ((DARK_TEXT, c.px(2)), (rgb, 0)):
        cv2.line(c.img, p, q, c.c(rgb_), t + extra, cv2.LINE_AA)
        cv2.circle(c.img, q, r + extra // 2, c.c(rgb_), -1, cv2.LINE_AA)


def _edge_arrow(c: Canvas, layout: Layout, target):
    """(tip, unit direction) of an arrow inside the shown image's edge, pointing from its centre
    toward `target` (frame px, off the shown image)."""
    x0, y0, x1, y1 = layout.shown
    m = c.px(22)
    ox, oy = (x0 + x1) / 2, (y0 + y1) / 2
    dx, dy = target[0] - ox, target[1] - oy
    n = math.hypot(dx, dy) or 1.0
    dx, dy = dx / n, dy / n
    hx, hy = max((x1 - x0) / 2 - m, 1.0), max((y1 - y0) / 2 - m, 1.0)
    s = min(hx / abs(dx) if dx else math.inf, hy / abs(dy) if dy else math.inf)
    return (ox + dx * s, oy + dy * s), (dx, dy)


def _arrow_points(tip, d, a) -> np.ndarray:
    """A triangle `a` px long with its point at `tip`, pointing along unit `d`."""
    (tx, ty), (dx, dy) = tip, d
    bx, by = tx - dx * a, ty - dy * a
    w = 0.6 * a
    return np.array([(tx, ty), (bx - dy * w, by + dx * w), (bx + dy * w, by - dx * w)], np.float64)


# ================================================================ label placement


def place_labels(
    anchors,
    sizes,
    bounds,
    *,
    order=None,
    gap: float = 4.0,
    scale: float = 1.0,
    weights=None,
    own_blocks=None,
    keep_out=(),
) -> list:
    """Label pill positions, no two touching (`gap` px apart), all inside `bounds`.

    anchors     each label's box, (x0, y0, x1, y1) frame px
    sizes       for each, None (no label) or the pill's (w, h) alternatives, largest first
    bounds      (x0, y0, x1, y1): where pills may go (the image area)
    order       the order to place them in (indices; default as given): the first gets first pick
    scale       frame px per px at 720 (costs are in px at 720)
    weights     for each anchor, the cost per unit of pill area over it (default _OVER_BOX)
    own_blocks  for each, whether its own anchor counts as an obstacle too (an arrow's label)
    keep_out    rectangles no pill may touch, as if already placed (a control guide's card)

    Returns, for each, ((x0, y0, x1, y1), alternative index) or None. Greedy and deterministic.
    """
    n = len(anchors)
    A = np.asarray(anchors, np.float64).reshape(n, 4)
    W = np.full(n, _OVER_BOX) if weights is None else np.asarray(weights, np.float64)
    own = np.zeros(n, bool) if own_blocks is None else np.asarray(own_blocks, bool)
    bx0, by0, bx1, by1 = (float(v) for v in bounds)
    placed = np.asarray(keep_out, np.float64).reshape(-1, 4)
    out: list = [None] * n
    for i in range(n) if order is None else order:
        if not sizes[i]:
            continue
        for alt, (w, h) in enumerate(sizes[i]):
            if w > bx1 - bx0 or h > by1 - by0:
                continue
            cand, cost = _candidates(A[i], w, h, gap, scale, placed)
            cand[:, 0] = np.clip(cand[:, 0], bx0, bx1 - w)
            cand[:, 1] = np.clip(cand[:, 1], by0, by1 - h)
            rects = np.column_stack([cand[:, 0], cand[:, 1], cand[:, 0] + w, cand[:, 1] + h])
            ok = ~_hits(rects, placed, gap)
            if not ok.any():
                continue
            others = np.ones(n, bool)
            others[i] = own[i]
            area = (_overlap(rects, A[others]) * W[others]).sum(axis=1) / (w * h)
            # a candidate clamped away from where it was made costs the distance it moved
            cost = cost + area + np.abs(rects[:, 0] - cand[:, 2]) / scale
            cost = cost + np.abs(rects[:, 1] - cand[:, 3]) / scale
            j = int(np.argmin(np.where(ok, cost, np.inf)))
            r = rects[j]
            out[i] = ((float(r[0]), float(r[1]), float(r[2]), float(r[3])), alt)
            placed = np.vstack([placed, r[None]])
            break
    return out


def _candidates(a, w, h, g, scale, placed):
    """Candidate top-lefts round anchor `a` for a w x h pill: (N x 4 [x, y, x as made, y as
    made]), and each one's cost (its family's rank plus its distance from the family's ideal)."""
    x0, y0, x1, y1 = a
    fams = {  # family: (ideal (x, y), the other x or y positions it may take)
        "above": ((x0, y0 - h - g), [x1 - w, (x0 + x1 - w) / 2]),
        "inside": ((x0 + g, y0 + g), [x1 - w - g]),
        "below": ((x0, y1 + g), [x1 - w]),
        "right": ((x1 + g, y0), [(y0 + y1 - h) / 2]),
        "left": ((x0 - w - g, y0), [(y0 + y1 - h) / 2]),
    }
    xs, ys, costs = [], [], []

    def add(fam, x, y):
        ix, iy = fams[fam][0]
        xs.append(x)
        ys.append(y)
        costs.append(_RANK[fam] + (0.5 * abs(x - ix) + abs(y - iy)) / scale)

    for fam, ((ix, iy), alts) in fams.items():
        add(fam, ix, iy)
        for v in alts:
            add(fam, *((ix, v) if fam in ("right", "left") else (v, iy)))
        for p in placed:  # beside or stacked on the labels already placed
            if fam in ("right", "left"):
                add(fam, ix, p[3] + g)
                add(fam, ix, p[1] - g - h)
            else:
                add(fam, p[2] + g, iy)
                add(fam, p[0] - g - w, iy)
                if fam == "above":
                    add(fam, ix, p[1] - g - h)
                elif fam == "below":
                    add(fam, ix, p[3] + g)
    xs, ys = np.asarray(xs), np.asarray(ys)
    return np.column_stack([xs, ys, xs, ys]), np.asarray(costs)


def _hits(rects, placed, gap) -> np.ndarray:
    """Whether each rect comes within `gap` of any placed rect."""
    if len(placed) == 0:
        return np.zeros(len(rects), bool)
    r, p = rects[:, None, :], placed[None, :, :]
    return (
        (r[..., 0] < p[..., 2] + gap)
        & (r[..., 2] > p[..., 0] - gap)
        & (r[..., 1] < p[..., 3] + gap)
        & (r[..., 3] > p[..., 1] - gap)
    ).any(axis=1)


def _overlap(rects, boxes) -> np.ndarray:
    """N x M overlap areas of rects with boxes."""
    if len(boxes) == 0:
        return np.zeros((len(rects), 0))
    r, b = rects[:, None, :], boxes[None, :, :]
    w = np.clip(np.minimum(r[..., 2], b[..., 2]) - np.maximum(r[..., 0], b[..., 0]), 0, None)
    h = np.clip(np.minimum(r[..., 3], b[..., 3]) - np.maximum(r[..., 1], b[..., 1]), 0, None)
    return w * h


def overlaps(rects, gap: float = 0.0) -> list:
    """The index pairs of rects (None skipped) closer than `gap`: [] when none touch."""
    out = []
    idx = [i for i, r in enumerate(rects) if r is not None]
    for a, i in enumerate(idx):
        for j in idx[a + 1 :]:
            r, p = rects[i], rects[j]
            if r[0] < p[2] + gap and r[2] > p[0] - gap and r[1] < p[3] + gap and r[3] > p[1] - gap:
                out.append((i, j))
    return out


# ================================================================ 3D boxes on an image


@dataclass(frozen=True)
class Box3D:
    """An object's 3D box in a fixed frame S (the robot's base, the fridge front, ...): `center`
    (m), `size` (extents along its own axes, m), `R` (3 x 3, its axes as columns in S, row-major
    nested tuples; None: S's axes)."""

    key: str
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    R: tuple | None = None
    label: str = ""
    score: float | None = None


_SIGNS = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], np.float64)
# a cuboid's 12 edges: corner pairs that differ in one sign (corner index = 4i + 2j + k)
CUBOID_EDGES = tuple((a, a | b) for a in range(8) for b in (1, 2, 4) if not a & b)  # not a colour


def box3d_corners(center, size, R=None) -> np.ndarray:
    """The 8 corners (8 x 3) of a box: `center`, extents `size` along the columns of `R`."""
    h = np.asarray(size, np.float64) / 2.0
    R = np.eye(3) if R is None else np.asarray(R, np.float64)
    return np.asarray(center, np.float64) + (_SIGNS * h) @ R.T


def _to_cam(P_S, T_cam_S) -> np.ndarray:
    T = np.asarray(T_cam_S, np.float64)
    return np.asarray(P_S, np.float64) @ T[:3, :3].T + T[:3, 3]


def _pix(P, K) -> np.ndarray:
    K = np.asarray(K, np.float64)
    z = P[:, 2]
    return np.column_stack([K[0, 0] * P[:, 0] / z + K[0, 2], K[1, 1] * P[:, 1] / z + K[1, 2]])


def _clipped_edges(P, min_z: float):
    """The cuboid's edges (camera frame), each cut where it crosses the plane z = min_z; edges
    wholly behind it dropped. A list of (p, q) 3-vectors."""
    out = []
    for a, b in CUBOID_EDGES:
        p, q = P[a], P[b]
        if p[2] < min_z and q[2] < min_z:
            continue
        if p[2] < min_z or q[2] < min_z:
            s = (min_z - p[2]) / (q[2] - p[2])
            cut = p + s * (q - p)
            p, q = (cut, q) if p[2] < min_z else (p, cut)
        out.append((p, q))
    return out


def project_box3d(center, size, R, T_cam_S, K, *, min_z: float = 0.02):
    """The box's outline on the image, (x0, y0, x1, y1) px: the bounding rectangle of its
    projection. T_cam_S (4 x 4) takes points in S to the camera's optical frame (x right, y down,
    z forward), K the 3 x 3 intrinsics of the image drawn on. Corners behind the camera (or
    within min_z m of its plane) are not dropped: each edge is cut where it crosses z = min_z, so
    a box the camera is partly inside still gets the right side of the image. None only when the
    whole box is behind. Not clipped to the image: off-image boxes keep their direction."""
    P = _to_cam(box3d_corners(center, size, R), T_cam_S)
    if (P[:, 2] >= min_z).all():
        uv = _pix(P, K)
    else:
        edges = _clipped_edges(P, min_z)
        if not edges:
            return None
        uv = _pix(np.array([v for e in edges for v in e]), K)
    return (
        float(uv[:, 0].min()),
        float(uv[:, 1].min()),
        float(uv[:, 0].max()),
        float(uv[:, 1].max()),
    )


def cuboid_edges(center, size, R, T_cam_S, K, *, min_z: float = 0.02) -> tuple:
    """The box's 12 edges on the image, ((u0, v0, u1, v1), ...) px, cut at the near plane as in
    project_box3d (edges wholly behind left out): Item.wire."""
    P = _to_cam(box3d_corners(center, size, R), T_cam_S)
    out = []
    for p, q in _clipped_edges(P, min_z):
        (u0, v0), (u1, v1) = _pix(np.array([p, q]), K)
        out.append((float(u0), float(v0), float(u1), float(v1)))
    return tuple(out)


def reproject(objects: Sequence[Box3D], T_cam_S, K, *, min_z: float = 0.02) -> dict:
    """{key: xyxy or None} of `objects` on the image whose camera pose is T_cam_S: called per
    frame with the pose at THAT frame's stamp, the boxes stay on the objects while the camera
    moves, with no detection per frame."""
    return {o.key: project_box3d(o.center, o.size, o.R, T_cam_S, K, min_z=min_z) for o in objects}


def scale_K(K, image_size, info_size) -> np.ndarray:
    """K for an image of `image_size` (w, h) from a camera_info of `info_size` (w, h): the
    stream may be resized from the calibration."""
    K = np.array(K, np.float64).reshape(3, 3)
    iw, ih = image_size
    cw, ch = info_size
    K[0, :] *= iw / float(cw or iw)
    K[1, :] *= ih / float(ch or ih)
    return K


# ================================================================ over time


class BoxFollow:
    """2D boxes smoothed per object (by key), against jitter: like pan.CropFollow, a target is
    taken only when it moved more than `deadband` px from the last taken, and the shown box
    approaches it exponentially (time constant `tau` s). A box that moved more than `jump` times
    its size (a new detection, another object) or a new key jumps; a key that is gone (or None)
    is forgotten.

    Reprojected boxes move with the image exactly; any lag puts them beside the object while the
    camera moves. Keep tau about one frame (0.04 s at 24 Hz) for those; use more (0.1 to 0.2 s)
    for boxes from a detector run every frame, whose noise is larger than TF's."""

    def __init__(self, tau: float = 0.04, deadband: float = 1.5, jump: float = 0.5):
        self.tau, self.deadband, self.jump = float(tau), float(deadband), float(jump)
        self.reset()

    def reset(self) -> None:
        self._goal: dict = {}
        self._shown: dict = {}
        self._t = None

    def at(self, boxes: dict, now: float) -> dict:
        """{key: xyxy} to draw at `now` (s) for targets {key: xyxy or None}."""
        dt = 0.0 if self._t is None else max(0.0, float(now) - self._t)
        a = 1.0 - math.exp(-dt / self.tau) if self.tau > 0 else 1.0
        self._t = float(now)
        out = {}
        for k, b in boxes.items():
            if b is None:
                continue
            b = np.asarray(b, np.float64)
            shown = self._shown.get(k)
            if shown is None or self._jumped(shown, b):
                self._goal[k] = self._shown[k] = b
            else:
                if np.max(np.abs(b - self._goal[k])) > self.deadband:
                    self._goal[k] = b
                self._shown[k] = shown + (self._goal[k] - shown) * a
            out[k] = tuple(float(v) for v in self._shown[k])
        for k in [k for k in self._shown if k not in out]:
            del self._shown[k], self._goal[k]
        return out

    def _jumped(self, shown, b) -> bool:
        size = max(shown[2] - shown[0], shown[3] - shown[1], 1.0)
        c0, c1 = (shown[:2] + shown[2:]) / 2, (b[:2] + b[2:]) / 2
        return float(np.hypot(*(c1 - c0))) > self.jump * size


class LiveOrStill:
    """Each frame, whether to draw the boxes on the live frame or on the stored photo they were
    detected in (fridge_peering_mode's shelf view, 12-08):

    - live when the frame is at most `max_age_s` old and TF has the camera's pose at the frame's
      own stamp (never the latest pose: that puts the boxes where the camera is now, not where it
      was when the frame was taken, and they swing off the objects while the arm moves);
    - after falling back to the photo, live again only after `resume_frames` fresh frames in a
      row, so a flaky stream does not flip the view back and forth.

    max_age_s: shelf view started at 0.3 s; the twin's wrist stream had 400 to 500 ms gaps and
    the view flipped to the photo 5 times in one run, each a jump by the arm's turn. A live frame
    drawn with its own pose is self-consistent even when old, so it holds 1.0 s now."""

    def __init__(self, max_age_s: float = 1.0, resume_frames: int = 2):
        self.max_age_s, self.resume_frames = float(max_age_s), int(resume_frames)
        self.live: bool | None = None  # None until the first frame
        self.why = ""
        self._fresh: list = []

    def choose(self, *, now: float, stamp: float, has_pose: bool, whole: bool = True) -> bool:
        """True: draw this frame live. `now`, `stamp`: s on one clock (the node's, not wall
        time); `has_pose`: TF had T_cam_S at `stamp`; `whole`: every box shown whole on the photo
        is still whole on this frame (else the live view would cut one off)."""
        age = now - stamp
        why = ""
        if age > self.max_age_s:
            why = f"the live frame is {age:.2f} s old"
        elif not has_pose:
            why = "no camera pose at the frame's stamp"
        elif not whole:
            why = "a box left the live frame"
        if why:
            self._fresh = []
            self.live, self.why = False, why
            return False
        if self.live is False:
            if stamp not in self._fresh:
                self._fresh.append(stamp)
            if len(self._fresh) < self.resume_frames:
                self.why = "waiting for fresh live frames"
                return False
        self._fresh = []
        self.live, self.why = True, ""
        return True


@dataclass(frozen=True)
class Picked:
    """FramePicker.pick(): the image to draw this tick and the camera pose to project with."""

    image: object  # as given to add() / set_still() (a numpy array, an Image message, ...)
    T_cam_S: np.ndarray
    stamp: float
    live: bool  # False: the still photo
    why: str = ""  # why not live


class FramePicker:
    """The reprojection pattern's frame choice, without ROS (fridge_peering_mode's ShelfFeed):
    keep the newest few camera frames; each tick draw the newest one whose camera pose
    `pose_at(stamp)` knows (TF at that frame's own stamp: never the latest pose), at most
    `max_age_s` old; else the still photo (the one the objects were detected in, with its own
    pose), going live again only after `resume_frames` fresh frames (LiveOrStill).

    TF usually lags the camera by a few ms to tens of ms, so the newest frame often has no pose
    yet: that is why several frames are kept and searched newest first.

    add() is cheap and thread-safe (a camera callback); pick() runs where the frame is drawn."""

    def __init__(self, pose_at, *, keep: int = 4, max_age_s: float = 1.0, resume_frames: int = 2):
        import threading
        from collections import deque

        self._pose_at = pose_at
        self._frames: deque = deque(maxlen=int(keep))
        self._lock = threading.Lock()
        self._still = None
        self.choice = LiveOrStill(max_age_s, resume_frames)

    def add(self, stamp: float, image) -> None:
        with self._lock:
            self._frames.append((float(stamp), image))

    def set_still(self, image, T_cam_S, stamp: float = 0.0) -> None:
        """The photo to fall back to, with the camera pose it was taken at (None: no fallback)."""
        self._still = None if image is None else (image, np.asarray(T_cam_S, np.float64), stamp)

    def pick(self, now: float) -> Picked | None:
        """The frame to draw at `now` (s, the same clock as the stamps), or None (no frame with a
        pose and no still)."""
        with self._lock:
            frames = list(self._frames)
        got = None
        for stamp, image in reversed(frames):
            if now - stamp > self.choice.max_age_s:
                break
            T = self._pose_at(stamp)
            if T is not None:
                got = (stamp, image, np.asarray(T, np.float64))
                break
        if got is not None:
            live = self.choice.choose(now=now, stamp=got[0], has_pose=True)
        else:
            newest = frames[-1][0] if frames else -math.inf
            live = self.choice.choose(now=now, stamp=newest, has_pose=False)
        if live:
            return Picked(got[1], got[2], got[0], True)
        if self._still is not None:
            image, T, stamp = self._still
            return Picked(image, T, stamp, False, self.choice.why)
        if got is not None:  # no still to fall back to: live anyway
            return Picked(got[1], got[2], got[0], True, self.choice.why)
        return None
