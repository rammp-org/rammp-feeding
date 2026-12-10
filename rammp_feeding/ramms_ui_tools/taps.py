"""Taps on the overlay feed: pick the mask under a finger, mark a box with two taps, and the layers
that show both. Pure numpy + cv2: no ROS (ROS messages are read by duck typing).

A tap arrives in pixels of the frame we streamed; `feed.to_source(*ros.tap_of(event))` maps it to
source (camera) pixels, or None on a band or the letterbox. Everything here works in source pixels,
the same space as SAM 3's boxes and its label image.

    detect_on_frame, SAM3_SERVICE           SAM 3's Detect on exactly the frame shown
    Mask, masks_from_labels, plane_array    SAM 3's answer (ObjectDetections) as masks
    pick_mask, source_radius                the mask under a tap (smallest containing, else nearest)
    TwoCorners                              two taps -> a box; a third starts again
    box_matches, best_in_box, depth_cut     the mask a drawn box means: SAM 3's best, or a depth cut
    MaskPicker, BoxPicker                   the state of examples 01 and 02, for an engine's loop
    Shape, shape_of                         a mask as polygons: small to pickle to the worker
    MaskLayer, TapRipple, CornerBox, Finger the layers (frozen, picklable, pure)

Layers carry masks as polygons (Shape), not as source-sized arrays: an Overlay is pickled to the
worker process every frame, and a 640 x 480 bool mask is 300 kB where its outline is a few hundred
bytes.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .boxes import LABEL_GAP, LEADER_PX, Item, _leader, place_labels
from .render import Z_BANDS, Z_LAYER
from .style import (
    BAND,
    DARK_TEXT,
    ITEM_BLUE,
    LETTERBOX,
    ROLE_SELECTED,
    TEXT_LABEL_SELECTED,
    WHITE,
)

XY = tuple[float, float]
XYXY = tuple[float, float, float, float]

RIPPLE_S = 0.5  # how long a tap's ripple lasts
TAP_RADIUS_PX = 32.0  # a tap this close to a mask (px at 720 of the frame) still picks it
MIN_BOX_PX = 8.0  # a two-tap box narrower than this (source px) moves the first corner instead
NEIGHBOUR_WEIGHT = 400.0  # the picked label's cost per unit of its area over a mask's box

# ------------------------------------------------------------------ SAM 3 on the frame shown

SAM3_SERVICE = "/perception/sam3/detect"  # rammp_perception_interfaces/srv/Detect


def detect_on_frame(
    client,
    publisher,
    frame,
    prompts,
    *,
    score_threshold: float = 0.3,
    cancelled=lambda: False,
    timeout_s: float = 10.0,
    wait_s: float = 2.0,
    hz: float = 10.0,
    attempts: int = 2,
):
    """SAM 3's Detect on exactly `frame` (a sensor_msgs/Image): `frame` is published on
    `publisher` (the request's image_topic) until SAM 3 answers. SAM 3 detects the first frame on
    image_topic after it starts on a request, so the masks belong to this frame and line up with
    the feed when it is frozen on it. `client`: an rclpy Client for Detect (SAM3_SERVICE).
    Returns (ObjectDetections, "") or (None, why). Blocks for one detect (0.4 to 0.9 s on the
    Orin, plus queueing); `cancelled()` ends the wait. "no image" (SAM 3's first subscription to
    the topic missed the frame) is asked again. After fridge_peering_mode's arm_views.Scanner.
    Duck-typed: no ROS import."""
    if not client.wait_for_service(timeout_sec=wait_s):
        return None, f"no SAM 3 service {getattr(client, 'srv_name', SAM3_SERVICE)}"
    topic = getattr(publisher, "topic_name", None) or publisher.topic
    resp = None
    for _ in range(max(1, attempts)):
        req = client.srv_type.Request(
            prompts=list(prompts), image_topic=topic, score_threshold=float(score_threshold)
        )
        done = threading.Event()
        future = client.call_async(req)
        future.add_done_callback(lambda _, done=done: done.set())
        deadline = time.monotonic() + timeout_s
        while not done.is_set():
            publisher.publish(frame)
            if cancelled():
                return None, "cancelled while SAM 3 detected"
            if time.monotonic() > deadline:
                return None, f"SAM 3 did not answer in {timeout_s:g} s"
            done.wait(1.0 / hz)
        resp = future.result()
        if resp.success:
            return resp.detections, ""
        if "no image" not in str(resp.message):
            break
    return None, f"SAM 3: {resp.message}"


# ------------------------------------------------------------------ masks from SAM 3


@dataclass(frozen=True, eq=False)
class Mask:
    """One object's mask in source pixels (bool, the source image's h x w) and what it is.
    `box` defaults to the mask's pixel extent; `area` is its pixel count."""

    mask: np.ndarray
    label: str = ""
    instance_id: str = ""
    score: float = 0.0
    box: XYXY | None = None
    from_box: bool = False  # SAM 3 sent no mask pixels: the mask is its box
    area: int = field(init=False, default=0)

    def __post_init__(self):
        m = np.asarray(self.mask).astype(bool, copy=False)
        object.__setattr__(self, "mask", m)
        object.__setattr__(self, "area", int(np.count_nonzero(m)))
        if self.box is None:
            object.__setattr__(self, "box", bbox_of(m))
        else:
            object.__setattr__(self, "box", tuple(float(v) for v in self.box))


def bbox_of(mask: np.ndarray) -> XYXY | None:
    """The pixel extent (x0, y0, x1, y1) of a bool mask, pixel-corner coordinates, or None."""
    ys = np.flatnonzero(mask.any(axis=1))
    xs = np.flatnonzero(mask.any(axis=0))
    if not len(xs):
        return None
    return float(xs[0]), float(ys[0]), float(xs[-1] + 1), float(ys[-1] + 1)


def plane_array(msg) -> np.ndarray:
    """A one-channel sensor_msgs/Image as a 2-D array, without importing ROS: mono16 / 16UC1 ->
    uint16 (a label image; depth in mm), 32FC1 -> float32 (depth in m), mono8 / 8UC1 -> uint8.
    Honours `step` and `is_bigendian`. (After fridge_peering_mode's items.image_array.)"""
    enc = msg.encoding.lower()
    big = bool(msg.is_bigendian)
    dt = {
        "mono16": "u2",
        "16uc1": "u2",
        "32fc1": "f4",
        "mono8": "u1",
        "8uc1": "u1",
    }.get(enc)
    if dt is None:
        raise ValueError(f"unsupported encoding {msg.encoding!r} (mono16, 16UC1, 32FC1, mono8)")
    dt = np.dtype((">" if big else "<") + dt)
    h, w = int(msg.height), int(msg.width)
    if h == 0 or w == 0:
        return np.zeros((0, 0), dt.newbyteorder("="))
    a = np.frombuffer(bytes(msg.data), dtype=dt).reshape(h, int(msg.step) // dt.itemsize)[:, :w]
    return a.astype(dt.newbyteorder("="))


def _get(o, name, default=None):
    return o.get(name, default) if isinstance(o, dict) else getattr(o, name, default)


def masks_from_labels(label_image: np.ndarray, objects, shape=None, *, box_fallback=True):
    """SAM 3's answer as Masks. `label_image`: ObjectDetections.label_image as an array
    (plane_array), each pixel the mask_id of the object covering it. `objects`: DetectedObject-
    likes (attributes or dict keys instance_id, perception_class, score, box, mask_id).
    `shape` (h, w): the source image's; the label image is resampled (nearest) when it differs.

    An object with mask_id 0, or whose mask lost every pixel to a higher-scoring overlap, gets its
    box as its mask when `box_fallback` (from_box=True), else is left out."""
    li = np.asarray(label_image)
    if shape is None and not li.size:
        raise ValueError("an empty label image needs the source's shape")
    h, w = (int(shape[0]), int(shape[1])) if shape is not None else li.shape[:2]
    k = w / float(li.shape[1]) if li.size else 1.0  # boxes are in the label image's px
    if li.size and li.shape[:2] != (h, w):
        li = cv2.resize(li, (w, h), interpolation=cv2.INTER_NEAREST)
    out = []
    for o in objects:
        box = tuple(float(v) * k for v in _get(o, "box", (0, 0, 0, 0)))
        mid = int(_get(o, "mask_id", 0) or 0)
        m = (li == mid) if (mid and li.size) else None
        from_box = m is None or not m.any()
        if from_box:
            if not box_fallback or box[2] <= box[0] or box[3] <= box[1]:
                continue
            m = np.zeros((h, w), bool)
            x0, y0, x1, y1 = _clip_box(box, w, h)
            m[y0:y1, x0:x1] = True
        out.append(
            Mask(
                m,
                label=str(_get(o, "perception_class", "") or ""),
                instance_id=str(_get(o, "instance_id", "") or ""),
                score=float(_get(o, "score", 0.0) or 0.0),
                box=box if any(box) else None,
                from_box=from_box,
            )
        )
    return out


# ------------------------------------------------------------------ picking under a tap


@dataclass(frozen=True)
class Pick:
    """What a tap picked: `index` into the masks (None: nothing), `how` ("inside": the tap is on
    the mask; "near": the nearest mask within the radius; "none") and the distance (source px)."""

    index: int | None
    how: str
    distance: float = 0.0


def pick_mask(masks, xy: XY, radius: float = 0.0) -> Pick:
    """The mask under source point `xy`: the smallest one containing it (a can in front of a shelf
    region wins over the shelf), else the one with a pixel nearest it within `radius` source px,
    else Pick(None, "none")."""
    x, y = float(xy[0]), float(xy[1])
    ix, iy = int(math.floor(x)), int(math.floor(y))
    inside = []
    for i, m in enumerate(masks):
        h, w = m.mask.shape[:2]
        if 0 <= ix < w and 0 <= iy < h and m.mask[iy, ix]:
            inside.append((m.area, i))
    if inside:
        return Pick(min(inside)[1], "inside", 0.0)
    best, best_d = None, float("inf")
    r = int(math.ceil(radius))
    if r <= 0:
        return Pick(None, "none", 0.0)
    for i, m in enumerate(masks):
        h, w = m.mask.shape[:2]
        x0, y0, x1, y1 = max(ix - r, 0), max(iy - r, 0), min(ix + r + 1, w), min(iy + r + 1, h)
        if x1 <= x0 or y1 <= y0:
            continue
        ys, xs = np.nonzero(m.mask[y0:y1, x0:x1])
        if not len(xs):
            continue
        d = np.hypot(xs + x0 + 0.5 - x, ys + y0 + 0.5 - y).min()
        if d <= radius and (d < best_d or (d == best_d and m.area < masks[best].area)):
            best, best_d = i, float(d)
    return Pick(best, "near", best_d) if best is not None else Pick(None, "none", 0.0)


def source_radius(layout, frame_px: float = TAP_RADIUS_PX) -> float:
    """`frame_px` (px at 720 of the frame: a fingertip's slack) in source px, for pick_mask. It
    grows as the frame zooms out, so a tap is as forgiving on screen whatever the crop."""
    return frame_px * layout.s / max(layout.scale[0], 1e-9)


def frame_point(layout, tap_point: XY, image_size=None) -> XY:
    """A tap's point in this layout's frame px (RammpUI's image_size may differ from ours)."""
    x, y = float(tap_point[0]), float(tap_point[1])
    if image_size is not None and image_size[0] and image_size[1]:
        x, y = x * layout.width / float(image_size[0]), y * layout.height / float(image_size[1])
    return x, y


# ------------------------------------------------------------------ two taps make a box


class TwoCorners:
    """Two taps mark opposite corners of a box (source px). tap() returns the state after it:
    "first" (one corner down; also when a tap lands within `min_size` of the first corner in x or
    y, which moves that corner) or "box" (`box` is set). A tap after a box starts a new one."""

    def __init__(self, min_size: float = MIN_BOX_PX):
        self.min_size = float(min_size)
        self.first: XY | None = None
        self.box: XYXY | None = None

    @property
    def state(self) -> str:
        """ "empty", "first" or "box"."""
        return "box" if self.box is not None else ("first" if self.first is not None else "empty")

    def tap(self, xy: XY) -> str:
        xy = (float(xy[0]), float(xy[1]))
        if self.box is not None or self.first is None:
            self.first, self.box = xy, None
            return "first"
        (ax, ay), (bx, by) = self.first, xy
        if abs(bx - ax) < self.min_size or abs(by - ay) < self.min_size:
            self.first = xy
            return "first"
        self.box = (min(ax, bx), min(ay, by), max(ax, bx), max(ay, by))
        return "box"

    def clear(self) -> None:
        self.first, self.box = None, None


# ------------------------------------------------------------------ a box -> a mask


@dataclass(frozen=True)
class BoxMatch:
    """How well mask `index` fits a drawn box: `inside` (its share of pixels inside the box),
    `iou` (its extent's IoU with the box) and `score` = inside x iou."""

    index: int
    score: float
    inside: float
    iou: float


def box_iou(a: XYXY, b: XYXY) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _clip_box(box: XYXY, w: int, h: int) -> tuple[int, int, int, int]:
    x0, y0 = int(math.floor(max(box[0], 0))), int(math.floor(max(box[1], 0)))
    x1, y1 = int(math.ceil(min(box[2], w))), int(math.ceil(min(box[3], h)))
    return x0, y0, max(x0, x1), max(y0, y1)


def box_matches(masks, box: XYXY) -> list[BoxMatch]:
    """Every mask scored against a drawn box, best first. A mask the box cuts through (a shelf,
    the fridge) scores low on `inside`; a small mask in a big box scores low on `iou`."""
    out = []
    for i, m in enumerate(masks):
        if not m.area or m.box is None:
            continue
        h, w = m.mask.shape[:2]
        x0, y0, x1, y1 = _clip_box(box, w, h)
        inside = np.count_nonzero(m.mask[y0:y1, x0:x1]) / float(m.area)
        extent = bbox_of(m.mask) or m.box
        iou = box_iou(extent, box)
        out.append(BoxMatch(i, inside * iou, inside, iou))
    return sorted(out, key=lambda b: -b.score)


def best_in_box(masks, box: XYXY, *, min_score=0.3, min_inside=0.6) -> BoxMatch | None:
    """The mask the box most likely means, or None when none fits (then try depth_cut). With
    taps 10 px off on each side of a 60 x 90 px object it still scores about 0.6."""
    for b in box_matches(masks, box):
        if b.score >= min_score and b.inside >= min_inside:
            return b
    return None


def _middle(n: int, frac: float) -> tuple[int, int]:
    """The middle `frac` of range(n), at least one element."""
    a = int(n * (1 - frac) / 2)
    return a, max(int(n * (1 + frac) / 2), a + 1)


def depth_cut(
    depth: np.ndarray,
    box: XYXY,
    *,
    band_m: float = 0.04,
    centre: float = 0.35,
    scale: float | None = None,
    shape=None,
    min_px: int = 30,
) -> np.ndarray | None:
    """A mask for whatever is at the box's centre, from depth ALIGNED to the source image: the
    pixels inside `box` within `band_m` of the median depth of its centre region (the middle
    `centre` of its width and height), the connected part of them that covers that region most,
    small holes closed. Source-sized bool, or None (no valid depth there, or fewer than `min_px`
    pixels).

    `depth`: uint16 mm or float m (`scale`: to metres; default 0.001 for integers, else 1); 0 and
    NaN are invalid. `shape` (h, w): the source image's, when the depth is another size (it is
    resampled, nearest; it must still be aligned to the colour camera)."""
    d = np.asarray(depth)
    if shape is not None and d.shape[:2] != tuple(shape[:2]):
        d = cv2.resize(d, (int(shape[1]), int(shape[0])), interpolation=cv2.INTER_NEAREST)
    if scale is None:
        scale = 0.001 if np.issubdtype(d.dtype, np.integer) else 1.0
    h, w = d.shape[:2]
    x0, y0, x1, y1 = _clip_box(box, w, h)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    roi = d[y0:y1, x0:x1].astype(np.float32) * float(scale)
    valid = np.isfinite(roi) & (roi > 0)
    bw, bh = x1 - x0, y1 - y0
    cx0, cx1 = _middle(bw, centre)
    cy0, cy1 = _middle(bh, centre)
    core = roi[cy0:cy1, cx0:cx1][valid[cy0:cy1, cx0:cx1]]
    if core.size < 5:
        core = roi[valid]
    if core.size == 0:
        return None
    z = float(np.median(core))
    sel = (valid & (np.abs(roi - z) <= band_m)).astype(np.uint8)
    n, labels = cv2.connectedComponents(sel, connectivity=8)
    if n <= 1:
        return None
    counts = np.bincount(labels[cy0:cy1, cx0:cx1].ravel(), minlength=n)
    counts[0] = 0
    if counts.max() == 0:  # nothing in the centre: the biggest part
        counts = np.bincount(labels.ravel(), minlength=n)
        counts[0] = 0
    part = (labels == int(counts.argmax())).astype(np.uint8)
    k = max(3, (min(bw, bh) // 20) | 1)
    part = cv2.morphologyEx(
        part, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    )
    if int(part.sum()) < min_px:
        return None
    out = np.zeros((h, w), bool)
    out[y0:y1, x0:x1] = part.astype(bool)
    return out


# ------------------------------------------------------------------ shapes: masks as polygons


@dataclass(frozen=True, eq=False)
class Shape:
    """A mask as polygons in source px (pixel-corner coordinates; holes included): what a layer
    carries to the worker instead of the mask itself."""

    contours: tuple  # of float32 (N, 2) arrays
    box: XYXY | None = None
    label: str = ""


def shape_of(mask: np.ndarray, label: str = "", box=None, tolerance: float = 0.8) -> Shape:
    """`mask` (bool, source px) as a Shape: its outer and hole contours, simplified to within
    `tolerance` source px. Make it once per mask, not per frame."""
    m = np.ascontiguousarray(mask, dtype=np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in cs:
        if tolerance > 0 and len(c) > 8:
            c = cv2.approxPolyDP(c, tolerance, True)
        if len(c) >= 3:
            polys.append(c.reshape(-1, 2).astype(np.float32) + 0.5)
    if box is None:
        box = bbox_of(mask.astype(bool, copy=False))
    return Shape(tuple(polys), None if box is None else tuple(float(v) for v in box), label)


def _to_frame(layout, pts: np.ndarray) -> np.ndarray:
    sx, sy = layout.scale
    out = np.empty_like(pts, dtype=np.float32)
    out[:, 0] = layout.shown[0] + (pts[:, 0] - layout.region[0]) * sx
    out[:, 1] = layout.shown[1] + (pts[:, 1] - layout.region[1]) * sy
    return out


_SHIFT = 3  # sub-pixel bits for cv2 polygons


def _shapes_mask(layout, shapes, mode: str, thickness: int = 1):
    """Coverage (uint8) of `shapes` filled or outlined, cut to the shown image: (mask, x0, y0) or
    None when nothing lands on it."""
    polys = [_to_frame(layout, c) for s in shapes for c in s.contours if len(c)]
    if not polys:
        return None
    allp = np.concatenate(polys)
    pad = thickness + 2
    ax0, ay0, ax1, ay1 = layout.shown
    x0 = max(int(allp[:, 0].min()) - pad, ax0)
    y0 = max(int(allp[:, 1].min()) - pad, ay0)
    x1 = min(int(allp[:, 0].max()) + pad + 1, ax1)
    y1 = min(int(allp[:, 1].max()) + pad + 1, ay1)
    if x1 <= x0 or y1 <= y0:
        return None
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    k = float(1 << _SHIFT)
    ip = [np.round((p - (x0, y0)) * k).astype(np.int32) for p in polys]
    if mode == "fill":
        cv2.fillPoly(m, ip, 255, cv2.LINE_AA, _SHIFT)
    else:
        cv2.polylines(m, ip, True, 255, thickness, cv2.LINE_AA, _SHIFT)
    return m, x0, y0


def _label_pill(canvas, layout, box_frame, text, fill, ink, px=32):
    """A label pill above a frame box (inside its top when there is no room), kept on the image."""
    ax0, ay0, ax1, ay1 = layout.shown
    px = canvas.px(px)
    tw, th = canvas.text_size(text, px)
    pw, ph = tw + 2 * canvas.px(14), th + 2 * canvas.px(5)
    x = min(max(box_frame[0], ax0), max(ax1 - pw, ax0))
    y = box_frame[1] - ph - canvas.px(8)
    if y < ay0:
        y = box_frame[1] + canvas.px(8)
    y = min(y, max(ay1 - ph, ay0))
    canvas.pill(text, x, y, px, fill, ink)


# ------------------------------------------------------------------ layers


@dataclass(frozen=True, eq=False)
class MaskLayer:
    """Masks on the image: the picked one (`picked`: an index into `shapes`) filled yellow
    (ROLE_SELECTED) with a yellow outline on a dark edge and its label pill; the rest outlined
    thin in blue (`others`: False to hide them). The pill keeps off the other masks' boxes:
    beside the picked one when there is room, else above or below the whole group with a leader
    line to it (a crowded bowl). It never touches a `keep_out` rectangle (objects with
    rect(canvas, layout), as boxes.Boxes takes: guides.Guide.apply adds the stick dial)."""

    shapes: tuple = ()  # Shape
    picked: int | None = None
    others: bool = True
    fill_alpha: float = 0.35
    keep_out: tuple = ()
    z: float = Z_LAYER

    @property
    def items(self) -> tuple:
        """The masks' boxes as boxes.Item (the picked one selected): what guides.avoid_boxes reads,
        so a control guide's dial keeps off the masks as it does off boxes."""
        return tuple(
            Item(s.box, s.label, i == self.picked)
            for i, s in enumerate(self.shapes)
            if s.box is not None
        )

    def draw(self, canvas, layout) -> None:
        rest = [s for i, s in enumerate(self.shapes) if i != self.picked]
        if self.others and rest:
            got = _shapes_mask(layout, rest, "line", canvas.px(2))
            if got:
                canvas.tint(got[0], got[1], got[2], ITEM_BLUE, 0.85)
        if self.picked is None or not 0 <= self.picked < len(self.shapes):
            return
        s = self.shapes[self.picked]
        got = _shapes_mask(layout, [s], "fill")
        if not got:
            return  # cropped away: no outline, no label
        canvas.tint(got[0], got[1], got[2], ROLE_SELECTED, self.fill_alpha)
        for width, rgb in ((9, DARK_TEXT), (5, ROLE_SELECTED)):  # a dark edge: shows on white
            got = _shapes_mask(layout, [s], "line", canvas.px(width))
            if got:
                canvas.tint(got[0], got[1], got[2], rgb, 1.0)
        rect = self.label_rect(canvas, layout)
        if rect is not None:
            _leader(canvas, rect, _frame_box(layout, s.box), ROLE_SELECTED, canvas.px(LEADER_PX))
            canvas.pill(
                s.label, rect[0], rect[1], canvas.px(TEXT_LABEL_SELECTED), ROLE_SELECTED, DARK_TEXT
            )

    def label_rect(self, canvas, layout):
        """The picked mask's label pill (x0, y0, x1, y1), frame px, or None (no label, or no
        room): placed by boxes.place_labels clear of the other masks' boxes and `keep_out`."""
        if self.picked is None or not 0 <= self.picked < len(self.shapes):
            return None
        s = self.shapes[self.picked]
        if not s.label or s.box is None:
            return None
        px = canvas.px(TEXT_LABEL_SELECTED)
        tw, th = canvas.text_size(s.label, px)
        size = (tw + 2 * canvas.px(14), th + 2 * canvas.px(5))
        own = _frame_box(layout, s.box)
        rest = [
            _frame_box(layout, x.box)
            for i, x in enumerate(self.shapes)
            if i != self.picked and x.box is not None
        ]
        keep = tuple(r for r in (k.rect(canvas, layout) for k in self.keep_out) if r is not None)
        gap = canvas.px(LABEL_GAP)

        def place(anchor):
            got = place_labels(
                [anchor, *rest],
                [[size], *([None] * len(rest))],
                layout.shown,
                gap=gap,
                scale=layout.s,
                weights=[NEIGHBOUR_WEIGHT] * (1 + len(rest)),
                own_blocks=[True] + [False] * len(rest),
                keep_out=keep,
            )[0]
            return None if got is None else got[0]

        def covered(rect) -> float:
            return sum(_overlap_area(rect, b) for b in [own, *rest])

        rect = place(own)
        if rect is not None and covered(rect) > 0 and rest:  # crowded: past the whole group
            top = min(b[1] for b in [own, *rest])
            bottom = max(b[3] for b in [own, *rest])
            alt = place((own[0], top, own[2], bottom))  # its column through the group
            if alt is not None and covered(alt) < covered(rect):
                rect = alt
        return rect


def _frame_box(layout, box) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = layout.box_to_frame(box)
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


def _overlap_area(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0


def _ease_out(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return 1.0 - (1.0 - t) ** 3


def _circle_tint(canvas, cx, cy, r, thickness, rgb, alpha):
    """A circle (filled when thickness < 0) blended with opacity alpha."""
    pad = int(r + max(thickness, 0) + 3)
    x0, y0 = int(cx) - pad, int(cy) - pad
    m = np.zeros((2 * pad + 1, 2 * pad + 1), np.uint8)
    k = float(1 << _SHIFT)
    c = (int(round((cx - x0) * k)), int(round((cy - y0) * k)))
    cv2.circle(m, c, int(round(r * k)), 255, int(thickness), cv2.LINE_AA, _SHIFT)
    canvas.tint(m, x0, y0, rgb, alpha)


@dataclass(frozen=True)
class TapRipple:
    """Instant feedback where a tap landed: a dot and a ring that grows and fades over `phase`
    0 -> 1 (set phase = (now - tap time) / RIPPLE_S where the Overlay is built; drop it at 1).
    `xy` in source px, or frame px when `in_frame` (a tap on a band or the letterbox). White
    either way (yellow is the picked mask's alone); `hit`: a dot at the centre too, else the
    ring only (nothing there)."""

    xy: XY
    phase: float
    hit: bool = True
    in_frame: bool = False
    z: float = Z_LAYER + 2

    def draw(self, canvas, layout) -> None:
        if not 0.0 <= self.phase < 1.0:
            return
        x, y = self.xy if self.in_frame else layout.to_frame(self.xy)
        e = _ease_out(self.phase)
        fade = 1.0 - self.phase
        r = canvas.px(12) + canvas.px(44) * e
        _circle_tint(canvas, x, y, r, canvas.px(5) * fade + 1, WHITE, 0.9 * fade)
        if self.hit and self.phase < 0.5:
            _circle_tint(canvas, x, y, canvas.px(9), -1, WHITE, 0.9 * (1.0 - 2 * self.phase))


@dataclass(frozen=True)
class CornerBox:
    """Two-tap box marking, source px. `first` alone: a corner marker (a ring and a cross) at
    the first tap. `box`: the rest of the image dimmed, the box outlined with corner brackets.
    White with a dark edge: the box is the user's tool; what it finds (a MaskLayer) is the
    selection, and the only yellow."""

    first: XY | None = None
    box: XYXY | None = None
    dim: float = 0.45
    z: float = Z_LAYER - 1  # under the masks drawn in it

    def draw(self, canvas, layout) -> None:
        if self.box is not None:
            self._box(canvas, layout)
        elif self.first is not None:
            x, y = layout.to_frame(self.first)
            r, arm = canvas.px(13), canvas.px(30)
            t = canvas.px(4)
            for rgb, extra in ((DARK_TEXT, canvas.px(3)), (WHITE, 0)):
                c = canvas.c(rgb)
                cv2.circle(canvas.img, (int(x), int(y)), r, c, t + extra, cv2.LINE_AA)
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    p0 = (int(x + dx * (r + canvas.px(5))), int(y + dy * (r + canvas.px(5))))
                    p1 = (int(x + dx * arm), int(y + dy * arm))
                    cv2.line(canvas.img, p0, p1, c, t + extra, cv2.LINE_AA)
            _circle_tint(canvas, x, y, canvas.px(4), -1, WHITE, 1.0)

    def _box(self, canvas, layout) -> None:
        ax0, ay0, ax1, ay1 = layout.shown
        fx0, fy0, fx1, fy1 = layout.box_to_frame(self.box)
        bx0, by0 = int(round(max(fx0, ax0))), int(round(max(fy0, ay0)))
        bx1, by1 = int(round(min(fx1, ax1))), int(round(min(fy1, ay1)))
        if self.dim > 0:
            for r in (
                (ax0, ay0, ax1, by0),
                (ax0, by1, ax1, ay1),
                (ax0, by0, bx0, by1),
                (bx1, by0, ax1, by1),
            ):
                canvas.shade(*r, LETTERBOX, self.dim)
        if bx1 <= bx0 or by1 <= by0:
            return
        arm = min(canvas.px(26), (bx1 - bx0) // 2, (by1 - by0) // 2)
        t = canvas.px(8)
        for rgb, extra in ((DARK_TEXT, canvas.px(3)), (WHITE, 0)):  # a dark edge, then white
            canvas.round_rect(bx0, by0, bx1, by1, canvas.px(6), rgb, canvas.px(3) + extra)
            c = canvas.c(rgb)
            for cx, cy, sx, sy in (
                (bx0, by0, 1, 1),
                (bx1, by0, -1, 1),
                (bx0, by1, 1, -1),
                (bx1, by1, -1, -1),
            ):
                cv2.line(canvas.img, (cx, cy), (cx + sx * arm, cy), c, t + extra, cv2.LINE_AA)
                cv2.line(canvas.img, (cx, cy), (cx, cy + sy * arm), c, t + extra, cv2.LINE_AA)


@dataclass(frozen=True)
class Finger:
    """A fingertip for previews of simulated taps (never on the robot): a translucent capsule
    whose tip is at `xy` (source px), coming from the lower right; `pressed` flattens the tip and
    adds a contact ring; `alpha` fades it in and out. Drawn under the bands (they clip it), so
    a preview's prop never covers the band's words."""

    xy: XY
    pressed: bool = False
    alpha: float = 1.0
    z: float = Z_BANDS - 1

    def draw(self, canvas, layout) -> None:
        if self.alpha <= 0:
            return
        x, y = layout.to_frame(self.xy)
        r = canvas.px(26 if self.pressed else 24)
        lift = 0 if self.pressed else canvas.px(10)
        dx, dy = 0.45, 0.89  # towards the lower right, like a right hand's index finger
        tx, ty = x + dx * (r + lift), y + dy * (r + lift)  # the tip's centre
        length = canvas.px(150)
        ex, ey = dx * length, dy * length
        x0, y0 = int(tx) - r - 4, int(ty) - r - 4
        m = np.zeros((int(ey) + 2 * r + 9, int(ex) + 2 * r + 9), np.uint8)
        p0 = (int(tx) - x0, int(ty) - y0)
        cv2.line(m, p0, (p0[0] + int(ex), p0[1] + int(ey)), 255, 2 * r, cv2.LINE_AA)
        edge = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        canvas.tint(m, x0, y0, WHITE, 0.55 * self.alpha)
        canvas.tint(edge, x0, y0, BAND, 0.9 * self.alpha)
        if self.pressed:
            _circle_tint(canvas, x, y, canvas.px(30), canvas.px(3), WHITE, 0.8 * self.alpha)


# ------------------------------------------------------------------ the examples' state


@dataclass(frozen=True)
class _Mark:
    xy: XY
    t: float
    hit: bool
    in_frame: bool = False

    def layer(self, now: float, duration: float):
        phase = (now - self.t) / duration
        if not 0.0 <= phase < 1.0:
            return None
        return TapRipple(self.xy, phase, self.hit, self.in_frame)


class MaskPicker:
    """Example 01's state: SAM 3's masks, the one picked and the last tap's ripple. Call tap() /
    off_image() / clear() from the engine's loop and layers() from the feed's overlay function
    (any thread). A miss keeps the current pick: Clear drops it."""

    def __init__(self, masks, *, ripple_s: float = RIPPLE_S, tolerance: float = 0.8):
        self.masks = list(masks)
        self.shapes = tuple(shape_of(m.mask, m.label, m.box, tolerance) for m in self.masks)
        self.ripple_s = float(ripple_s)
        self._lock = threading.Lock()
        self.picked: int | None = None
        self.last: Pick | None = None  # the last tap's Pick (None: no tap yet, or cleared)
        self._mark: _Mark | None = None

    def tap(self, xy: XY, now: float, radius: float = 0.0) -> Pick:
        """A tap at source point `xy` (radius: source_radius(layout))."""
        p = pick_mask(self.masks, xy, radius)
        with self._lock:
            self.last = p
            if p.index is not None:
                self.picked = p.index
            self._mark = _Mark(tuple(map(float, xy)), now, p.index is not None)
        return p

    def off_image(self, frame_xy: XY, now: float) -> None:
        """A tap that landed on a band or the letterbox (frame px): a white ripple there."""
        with self._lock:
            self.last = Pick(None, "off", 0.0)
            self._mark = _Mark(tuple(map(float, frame_xy)), now, False, True)

    def clear(self) -> None:
        with self._lock:
            self.picked, self.last, self._mark = None, None, None

    @property
    def choice(self) -> Mask | None:
        i = self.picked
        return None if i is None else self.masks[i]

    def message(self) -> str:
        """A line for the panel and the frame: what to do next."""
        with self._lock:
            last, i = self.last, self.picked
        if last is not None and last.index is None:
            if last.how == "off":
                return "Tap on the picture"
            return "Nothing there: tap an object"
        if i is None:
            return "Tap an object"
        return f"{self.masks[i].label or 'Object'}: Confirm, or tap another"

    def layers(self, now: float) -> tuple:
        with self._lock:
            picked, mark = self.picked, self._mark
        out = [MaskLayer(self.shapes, picked)]
        ripple = mark.layer(now, self.ripple_s) if mark else None
        return tuple(out + ([ripple] if ripple else []))


class BoxPicker:
    """Example 02's state: two taps make a box (TwoCorners); the box resolves to SAM 3's best mask
    in it (best_in_box), else a depth cut (depth_cut, when an aligned `depth` is given), else
    nothing. Call tap() / clear() from the engine's loop, layers() from the overlay function."""

    def __init__(
        self,
        masks=(),
        depth: np.ndarray | None = None,
        *,
        shape=None,
        min_size: float = MIN_BOX_PX,
        min_score: float = 0.3,
        band_m: float = 0.04,
        ripple_s: float = RIPPLE_S,
    ):
        self.masks = list(masks)
        self.depth = depth
        self.shape = shape
        self.min_score, self.band_m = float(min_score), float(band_m)
        self.ripple_s = float(ripple_s)
        self.corners = TwoCorners(min_size)
        self._lock = threading.Lock()
        self.result: Mask | None = None  # what the box resolved to
        self.how: str = ""  # "sam3", "depth" or "none" once a box is down
        self.match: BoxMatch | None = None
        self._shape: Shape | None = None
        self._mark: _Mark | None = None

    def tap(self, xy: XY, now: float) -> str:
        """A tap at source point `xy`; returns the corners' state ("first" or "box")."""
        with self._lock:
            state = self.corners.tap(xy)
            self._mark = _Mark(tuple(map(float, xy)), now, True)
            self.result, self.how, self.match, self._shape = None, "", None, None
            box = self.corners.box
        if state == "box":
            result, how, match = self._resolve(box)
            shape = None if result is None else shape_of(result.mask, result.label, result.box)
            with self._lock:
                if self.corners.box == box:  # no tap in between
                    self.result, self.how, self.match, self._shape = result, how, match, shape
        return state

    def _resolve(self, box):
        b = best_in_box(self.masks, box, min_score=self.min_score) if self.masks else None
        if b is not None:
            m = self.masks[b.index]
            return m, "sam3", b
        if self.depth is not None:
            shape = self.shape or (self.masks[0].mask.shape if self.masks else None)
            cut = depth_cut(self.depth, box, band_m=self.band_m, shape=shape)
            if cut is not None:
                return Mask(cut, label="depth cut"), "depth", None
        return None, "none", None

    def clear(self) -> None:
        with self._lock:
            self.corners.clear()
            self.result, self.how, self.match, self._shape, self._mark = None, "", None, None, None

    def message(self) -> str:
        with self._lock:
            state, how, result = self.corners.state, self.how, self.result
        if state == "empty":
            return "Tap one corner round the object"
        if state == "first":
            return "Tap the opposite corner"
        if how == "none" or result is None:
            return "Nothing found in the box: tap to start again"
        return f"{result.label}: Confirm, or tap to start again"

    def layers(self, now: float) -> tuple:
        with self._lock:
            first, box, shape, mark = self.corners.first, self.corners.box, self._shape, self._mark
        out = [CornerBox(first=first, box=box)]
        if shape is not None:
            out.append(MaskLayer((shape,), 0))
        ripple = mark.layer(now, self.ripple_s) if mark else None
        return tuple(out + ([ripple] if ripple else []))
