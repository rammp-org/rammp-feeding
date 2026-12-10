"""What the robot thinks: the world model the arm plans around, drawn over the camera image, and
how far that model is from what the camera measured (example 12). Display only: nothing here
holds, stops or gates the arm, and nothing picks a tolerance (`warn_above_m` is None unless the
engine sets one after testing).

    Cuboid                  one box of the model in S (arm.frame): the fridge's carcass, its
                            cabinet, the door slab (FIXED), an item (ITEM), the selected item
                            (SELECTED)
    rpy_matrix              set_obstacles' rpy_deg (extrinsic x-y-z, scipy's from_euler("xyz"))
                            as a rotation matrix
    cuboids_from_obstacles  boxes in self.arm.set_obstacles' dict form (name, position, rpy_deg,
                            dims), as the engine sends them to cuRobo; also a cuRobo layer file
                            loaded with yaml ({"obstacles": [...]}, no rpy_deg)
    Front                   a front plane as a rectangle in S; Front.of(d) takes fridge_front's and
                            front_measure's dicts (origin, R or normal, width, height)
    Gap, front_gap          the model's front against the camera's: toward the robot, left, up
                            and the distance (m)
    Target                  the gripper's pose at Grab: the top view's ghost
    Scene                   all of the above with the chair, the user's keep-out and the arm;
                            Scene.layers(T_cam_S, K, image_size, top_view=, warn_above_m=)
    FollowCamera            a feedproc program: the scene's layers on every camera frame, the
                            camera's pose from TF at that frame's stamp, in the feed process

Layers (frozen dataclasses: they pickle, and draw the same in a worker process):

    ModelWire      Z_MODEL 19     the cuboids' edges on the image: fixed boxes TEXT_SECONDARY,
                                  items ROLE_ITEM, the selected one ROLE_SELECTED (on top, thicker),
                                  each over a dark edge so it reads on any image
    MeasuredFront  Z_FRONT 19.5   the front the camera measured: a white outline, its word
    GapPill        Z_GAP 27       "Model vs camera · 0.31 m" on slate; past warn_above_m (when set)
                                  "Model off · 0.31 m" on ROLE_DANGER: a word, never colour alone
    TopView        Z_TOP_VIEW 26  the plan in S on a card in a corner away from the selected item:
                                  the model's boxes, the measured front, items, the chair, the
                                  user's keep-out, the arm, the wrist camera's view, the grab ghost

Projection. T_cam_S (4 x 4) takes points in S to the camera's optical frame (x right, y down, z
forward); K is the 3 x 3 intrinsics of the image drawn on (boxes.scale_K when the stream is resized
from its camera_info). Every edge is cut where it crosses the plane z = min_z in front of the
camera (boxes.cuboid_edges; segments() for the front's outline), so an edge running behind the
camera keeps its visible part; an edge wholly behind is not drawn. The image points are mapped to
frame px with the layout and clipped to the shown image (cv2.clipLine).

Pure numpy + cv2 + PIL (through Canvas). FollowCamera imports rclpy inside at(), in the feed
process only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import ClassVar

import cv2
import numpy as np

from .boxes import _pix, _to_cam, box3d_corners, cuboid_edges, project_box3d
from .canvas import Canvas
from .frame import Layout
from .render import Z_BOXES, Z_LAYER, Overlay
from .style import (
    BAND,
    DARK_TEXT,
    ITEM_BLUE,
    LETTERBOX,
    ROLE_DANGER,
    ROLE_SELECTED,
    TEXT_LABEL,
    TEXT_MESSAGE,
    TEXT_SECONDARY,
    WHITE,
)

FIXED, ITEM, SELECTED = "fixed", "item", "selected"
KINDS = (FIXED, ITEM, SELECTED)  # drawing order: the selected item last, on top

Z_MODEL = Z_BOXES - 1.0  # over the scan line, under boxes and their labels
Z_FRONT = Z_BOXES - 0.5
Z_TOP_VIEW = Z_LAYER + 1.0
Z_GAP = Z_LAYER + 2.0

# sizes, px at 720 (Canvas.px scales them)
LINE = {FIXED: 2, ITEM: 2, SELECTED: 3}  # a model edge
EDGE = 1  # the dark edge each side of a line
FRONT_LINE = 3  # the measured front's outline
CARD_W, CARD_H = (
    250,
    330,
)  # the top view's card (portrait: the plan runs from the chair to the fridge)
CARD_HEAD = 46  # its "Top view" row
CARD_MARGIN = 12  # from the image area's edge
CARD_PAD = 12  # round the plan inside the card
TOP_VIEW_WORDS = "Top view"
PILL_TEXT = "Model vs camera"
PILL_WARN = "Model off"
PILL_NONE = "Model unchecked"  # no measured front yet
FRONT_WORD = "camera"  # beside the measured front's outline: the pill's word for it
SELECTED_WEIGHT = 8.0  # the top view's corner: covering the selected item costs this per px
GRIPPER_OPEN_M = 0.085  # the Robotiq 2F-85's stroke: the ghost's fingertips this far apart
GRIPPER_FINGER_M = 0.055  # fingertip to the palm, along the approach
GRIPPER_PALM_M = 0.04  # the palm back to the wrist
KEEP_OUT_SHOWN_M = 0.3  # the top view fits this much of the user, from their front edge
CONE_MAX_M = 2.0  # the wrist camera's view on the plan reaches the far side of the model, at most


def _mat(a, shape) -> tuple:
    """A matrix as nested tuples of floats: frozen dataclass fields compare and hash."""
    return tuple(tuple(float(v) for v in row) for row in np.asarray(a, np.float64).reshape(shape))


def _vec(a) -> tuple:
    return tuple(float(v) for v in np.asarray(a, np.float64).reshape(-1))


def _arr(a) -> np.ndarray | None:
    return None if a is None else np.asarray(a, np.float64)


# ================================================================ the model


@dataclass(frozen=True)
class Cuboid:
    """One box of the model in S: `center` (m), `size` (extents along its own axes), `R` (its axes
    as the columns of a 3 x 3 in S, nested tuples; None: S's axes), `kind` FIXED, ITEM or
    SELECTED. As boxes.Box3D, with what it is."""

    key: str
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    R: tuple | None = None
    kind: str = FIXED

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")

    def corners(self) -> np.ndarray:
        return box3d_corners(self.center, self.size, self.R)

    def moved(self, d) -> Cuboid:
        """The same box shifted by `d` (m, in S)."""
        return replace(self, center=_vec(np.asarray(self.center) + np.asarray(d, np.float64)))

    def plan(self) -> np.ndarray:
        """Its outline seen from above: the convex hull of its corners' (x, y), M x 2."""
        xy = self.corners()[:, :2].astype(np.float32)
        return cv2.convexHull(xy).reshape(-1, 2).astype(np.float64)


def rpy_matrix(rpy_deg) -> np.ndarray:
    """R of set_obstacles' rpy_deg: extrinsic rotations about x, then y, then z (degrees), as
    scipy's from_euler("xyz") and fridge_peering_mode obstacles.rpy_deg: R = Rz Ry Rx."""
    r, p, y = (math.radians(float(v)) for v in rpy_deg)
    cr, sr, cp, sp, cy, sy = (
        math.cos(r),
        math.sin(r),
        math.cos(p),
        math.sin(p),
        math.cos(y),
        math.sin(y),
    )
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ Ry @ Rx


def cuboids_from_obstacles(d, *, kind: str = FIXED, prefix: str = "") -> tuple[Cuboid, ...]:
    """Cuboids from self.arm.set_obstacles' boxes: a list of {"name", "position", "rpy_deg",
    "dims"} dicts (what the engine sends the planner), one such dict, or a cuRobo layer file loaded
    with yaml ({"obstacles": [...]}: no rpy_deg, axis-aligned). `prefix` is taken off the names
    ("fridge_peering_")."""
    if isinstance(d, dict):
        d = d["obstacles"] if "obstacles" in d else [d]
    out = []
    for o in d:
        name = str(o.get("name", ""))
        if prefix and name.startswith(prefix):
            name = name[len(prefix) :]
        rpy = o.get("rpy_deg")
        R = None if rpy is None or not any(float(v) for v in rpy) else _mat(rpy_matrix(rpy), (3, 3))
        out.append(Cuboid(name, _vec(o["position"]), _vec(o["dims"]), R, kind))
    return tuple(out)


@dataclass(frozen=True)
class Front:
    """A front plane as a rectangle in S: `origin` its centre, `normal` level and INTO the object,
    `right` across it as seen from the robot, `width` along right, `height` up."""

    origin: tuple[float, float, float]
    normal: tuple[float, float, float]
    right: tuple[float, float, float]
    width: float
    height: float

    @property
    def up(self) -> np.ndarray:
        return np.cross(np.asarray(self.right), np.asarray(self.normal))

    @staticmethod
    def of(front) -> Front:
        """A Front from fridge_front's or front_measure's dict: origin, R (the plane detector's
        axes as columns: x right, y down, z the normal) or normal (+ "up", default S's z), width,
        height. A Front is returned as it is."""
        if isinstance(front, Front):
            return front
        o = np.asarray(front["origin"], np.float64)
        if front.get("R") is not None:
            R = np.asarray(front["R"], np.float64)
            right, n = R[:, 0], np.asarray(front.get("normal", R[:, 2]), np.float64)
        else:
            n = np.asarray(front["normal"], np.float64)
            up = np.asarray(front.get("up", (0.0, 0.0, 1.0)), np.float64)
            right = np.cross(n, up)  # = down x n
        right = right / np.linalg.norm(right)
        n = n / np.linalg.norm(n)
        return Front(_vec(o), _vec(n), _vec(right), float(front["width"]), float(front["height"]))

    def corners(self) -> np.ndarray:
        """Its four corners (4 x 3): top left, top right, bottom right, bottom left, as seen from
        the robot."""
        o, r, u = np.asarray(self.origin), np.asarray(self.right), self.up
        w, h = self.width / 2.0, self.height / 2.0
        return np.array(
            [o - r * w + u * h, o + r * w + u * h, o + r * w - u * h, o - r * w - u * h]
        )

    def moved(self, d) -> Front:
        return replace(self, origin=_vec(np.asarray(self.origin) + np.asarray(d, np.float64)))


@dataclass(frozen=True)
class Gap:
    """The model's front from the camera's (m), along the camera's axes: `toward_robot` (+: the
    model is nearer the robot than the fridge really is), `left` (as seen from the robot), `up`."""

    toward_robot: float
    left: float
    up: float

    @property
    def distance(self) -> float:
        return math.sqrt(self.toward_robot**2 + self.left**2 + self.up**2)


def front_gap(model, measured) -> Gap:
    """How far the front the model was built on (`model`) is from the one the camera measured
    (`measured`): Fronts or their dicts. The centres' difference, so a model shifted toward the
    hinge counts as well as one shifted toward the robot."""
    m, c = Front.of(model), Front.of(measured)
    d = np.asarray(m.origin) - np.asarray(c.origin)
    return Gap(-float(d @ np.asarray(c.normal)), -float(d @ np.asarray(c.right)), float(d @ c.up))


@dataclass(frozen=True)
class Target:
    """The gripper's pose at Grab, for the top view: `position` the point between the fingertips
    (S), `approach` the direction it moves in to grab (the tool's z, S)."""

    position: tuple[float, float, float]
    approach: tuple[float, float, float] = (1.0, 0.0, 0.0)

    def plan(self) -> tuple[np.ndarray, ...]:
        """The open gripper from above as polylines (x, y): two fingers, the palm, the wrist."""
        p = np.asarray(self.position[:2], np.float64)
        a = np.asarray(self.approach[:2], np.float64)
        n = float(np.linalg.norm(a))
        a = np.array([1.0, 0.0]) if n < 1e-6 else a / n
        s = np.array([-a[1], a[0]])  # across, to the left of the approach
        h = GRIPPER_OPEN_M / 2.0
        palm = p - a * GRIPPER_FINGER_M
        return (
            np.array([p + s * h, palm + s * h, palm - s * h, p - s * h]),
            np.array([palm, palm - a * GRIPPER_PALM_M]),
        )


# ================================================================ projection


def segments(P0, P1, T_cam_S, K, *, min_z: float = 0.02) -> tuple:
    """Line segments (N x 3 ends in S) on the image: ((u0, v0, u1, v1), ...) px, each cut where it
    crosses z = min_z in front of the camera (as boxes.cuboid_edges cuts a box's edges); one
    wholly behind is left out."""
    A = _to_cam(np.asarray(P0, np.float64).reshape(-1, 3), T_cam_S)
    B = _to_cam(np.asarray(P1, np.float64).reshape(-1, 3), T_cam_S)
    out = []
    for p, q in zip(A, B, strict=True):
        if p[2] < min_z and q[2] < min_z:
            continue
        if p[2] < min_z or q[2] < min_z:
            s = (min_z - p[2]) / (q[2] - p[2])
            cut = p + s * (q - p)
            p, q = (cut, q) if p[2] < min_z else (p, cut)
        (u0, v0), (u1, v1) = _pix(np.array([p, q]), K)
        out.append((float(u0), float(v0), float(u1), float(v1)))
    return tuple(out)


def _frame_lines(layout: Layout, segs, k: int = 16) -> list:
    """Source-px segments as frame px x k, clipped to the shown image: (p, q) int pairs for cv2
    with shift log2(k)."""
    if not segs:
        return []
    x0, y0, x1, y1 = layout.shown
    rect = (x0 * k, y0 * k, (x1 - x0) * k, (y1 - y0) * k)
    (sx, sy), (rx, ry) = layout.scale, layout.region[:2]
    S = np.asarray(segs, np.float64).reshape(-1, 2, 2)
    F = np.empty_like(S)
    F[..., 0] = x0 + (S[..., 0] - rx) * sx
    F[..., 1] = y0 + (S[..., 1] - ry) * sy
    lim = 1e6 * k  # points near the camera's plane may be huge: keep them int-safe
    F = np.round(np.clip(F * k, -lim, lim)).astype(np.int64)
    out = []
    for (a0, a1), (b0, b1) in F.tolist():
        ok, p, q = cv2.clipLine(rect, (a0, a1), (b0, b1))
        if ok:
            out.append((p, q))
    return out


def _colour(kind: str):
    return {FIXED: TEXT_SECONDARY, ITEM: ITEM_BLUE, SELECTED: ROLE_SELECTED}[kind]


# ================================================================ layers on the image


@dataclass(frozen=True)
class ModelWire:
    """The model's cuboids drawn on the image through the camera at T_cam_S with intrinsics K
    (both nested tuples: Scene.layers makes them). Every edge over a dark edge; the fixed boxes
    first, then the items, the selected item last and thicker."""

    cuboids: tuple[Cuboid, ...]
    T_cam_S: tuple
    K: tuple
    min_z: float = 0.02
    z: float = Z_MODEL

    def lines(self, layout: Layout) -> dict:
        """{kind: [(p, q), ...]}: each kind's edges in frame px x 16, clipped to the shown image."""
        segs = {k: [] for k in KINDS}
        for c in self.cuboids:
            segs[c.kind] += cuboid_edges(
                c.center, c.size, c.R, self.T_cam_S, self.K, min_z=self.min_z
            )
        return {k: _frame_lines(layout, s) for k, s in segs.items()}

    def draw(self, canvas: Canvas, layout: Layout) -> None:
        lines = self.lines(layout)
        dark = canvas.c(DARK_TEXT)
        for kind in KINDS:
            t = canvas.px(LINE[kind]) + 2 * canvas.px(EDGE)
            for p, q in lines[kind]:
                cv2.line(canvas.img, p, q, dark, t, cv2.LINE_AA, shift=4)
        for kind in KINDS:
            col, t = canvas.c(_colour(kind)), canvas.px(LINE[kind])
            for p, q in lines[kind]:
                cv2.line(canvas.img, p, q, col, t, cv2.LINE_AA, shift=4)


@dataclass(frozen=True)
class MeasuredFront:
    """The front the camera measured: its outline (4 corners in S) white over a dark edge, and
    `label` in a slate pill by one of its corners: the first of under the lower right, above the
    upper right, inside the upper right, upper left, lower right, lower left that lies on the
    shown image and covers none of `avoid` (source px rectangles: the items) nor the rectangles of
    `keep_out` (objects with rect(canvas, layout): the GapPill, the TopView's card); else the
    first on the image."""

    corners: tuple
    T_cam_S: tuple
    K: tuple
    label: str = FRONT_WORD
    avoid: tuple = ()
    keep_out: tuple = ()
    min_z: float = 0.02
    z: float = Z_FRONT

    def label_rect(self, canvas: Canvas, layout: Layout):
        """Where the label goes (x0, y0, x1, y1 frame px), or None: no label, or a corner behind
        the camera."""
        if not self.label:
            return None
        cam = _to_cam(np.asarray(self.corners, np.float64), self.T_cam_S)
        if (cam[:, 2] < self.min_z).any():
            return None
        tl, tr, br, bl = (layout.to_frame(p) for p in _pix(cam, self.K))
        sx0, sy0, sx1, sy1 = layout.shown
        px = canvas.px(TEXT_LABEL)
        tw, th = canvas.text_size(self.label, px)
        pw, ph = tw + 2 * canvas.px(14), th + 2 * canvas.px(5)
        g = canvas.px(8)
        spots = [
            (br[0] - pw, br[1] + g),  # under the lower right corner
            (tr[0] - pw, tr[1] - g - ph),  # above the upper right
            (tr[0] - pw - g, tr[1] + g),  # inside: upper right, upper left, lower right, left
            (tl[0] + g, tl[1] + g),
            (br[0] - pw - g, br[1] - g - ph),
            (bl[0] + g, bl[1] - g - ph),
        ]
        blocks = [layout.box_to_frame(a[:4]) for a in self.avoid]
        blocks += [r for r in (k.rect(canvas, layout) for k in self.keep_out) if r is not None]

        def hits(r):
            return any(
                min(r[2], max(b[0], b[2])) > max(r[0], min(b[0], b[2]))
                and min(r[3], max(b[1], b[3])) > max(r[1], min(b[1], b[3]))
                for b in blocks
            )

        rects = [(x, y, x + pw, y + ph) for x, y in spots]
        on = [r for r in rects if r[0] >= sx0 and r[1] >= sy0 and r[2] <= sx1 and r[3] <= sy1]
        free = [r for r in on if not hits(r)]
        return (free or on or [None])[0]

    def draw(self, canvas: Canvas, layout: Layout) -> None:
        P = np.asarray(self.corners, np.float64)
        segs = segments(P, np.roll(P, -1, axis=0), self.T_cam_S, self.K, min_z=self.min_z)
        lines = _frame_lines(layout, segs)
        t = canvas.px(FRONT_LINE)
        for col, w in ((DARK_TEXT, t + 2 * canvas.px(EDGE)), (WHITE, t)):
            for p, q in lines:
                cv2.line(canvas.img, p, q, canvas.c(col), w, cv2.LINE_AA, shift=4)
        r = self.label_rect(canvas, layout) if lines else None
        if r is not None:
            canvas.pill(self.label, r[0], r[1], canvas.px(TEXT_LABEL), BAND, WHITE)


def metres(d: float) -> str:
    """A distance as the pill says it: "0.31 m"."""
    return f"{abs(float(d)):.2f} m"


@dataclass(frozen=True)
class GapPill:
    """How far the model is from what the camera measured, at the top left of the image area:
    "Model vs camera · 0.31 m" on slate. With `warn_above_m` set and exceeded: "Model off · 0.31 m"
    on ROLE_DANGER (the word says it; the colour only agrees). `distance_m` None: "Model
    unchecked". Never a pass colour: no tolerance is known yet."""

    distance_m: float | None
    warn_above_m: float | None = None
    z: float = Z_GAP

    @property
    def warn(self) -> bool:
        return (
            self.warn_above_m is not None
            and self.distance_m is not None
            and self.distance_m > self.warn_above_m
        )

    @property
    def text(self) -> str:
        if self.distance_m is None:
            return PILL_NONE
        return f"{PILL_WARN if self.warn else PILL_TEXT} · {metres(self.distance_m)}"

    def rect(self, canvas: Canvas, layout: Layout) -> tuple:
        px = canvas.px(TEXT_MESSAGE)
        tw, th = canvas.text_size(self.text, px)
        x, y = layout.area[0] + canvas.px(CARD_MARGIN), layout.area[1] + canvas.px(CARD_MARGIN)
        return x, y, x + tw + 2 * canvas.px(22), y + th + 2 * canvas.px(10)

    def draw(self, canvas: Canvas, layout: Layout) -> None:
        x, y, _, _ = self.rect(canvas, layout)
        fill = ROLE_DANGER if self.warn else BAND
        canvas.pill(self.text, x, y, canvas.px(TEXT_MESSAGE), fill, WHITE, pad=(22, 10))


# ================================================================ the top view


def _ipts(pts, ox: float, oy: float) -> np.ndarray:
    a = (np.asarray(pts, np.float64).reshape(-1, 2) - (ox, oy)) * 16
    return np.round(a).astype(np.int32).reshape(-1, 1, 2)


def _ipt(p, ox: float = 0.0, oy: float = 0.0) -> tuple[int, int]:
    """One point as cv2 takes it with shift=4."""
    a = _ipts(p, ox, oy)[0, 0]
    return int(a[0]), int(a[1])


def _dashed(img, pts, col, t: int, dash: float, gap: float) -> None:
    """A dashed polyline (frame px, float), dash and gap in px."""
    pts = np.asarray(pts, np.float64)
    for a, b in zip(pts[:-1], pts[1:], strict=True):
        n = float(np.linalg.norm(b - a))
        s = 0.0
        while s < n:
            e = min(s + dash, n)
            p, q = a + (b - a) * (s / n), a + (b - a) * (e / n)
            cv2.line(img, _ipt(p), _ipt(q), col, t, cv2.LINE_AA, shift=4)
            s = e + gap


@dataclass(frozen=True)
class TopView:
    """The scene from above, in S, x (forward) up the card and y (left) to its left, fitted to a
    card of CARD_W x CARD_H px at 720 with "Top view" in its head. The card takes the bottom right
    corner of the image area unless the bottom left or the top right covers clearly less of the
    selected item (then of the other items); never the top left, where the GapPill is."""

    scene: Scene
    T_cam_S: tuple | None = None  # the wrist camera, for its view on the plan
    K: tuple | None = None
    image_size: tuple[int, int] | None = None
    z: float = Z_TOP_VIEW

    # ---------------------------------------------------------------- where

    def avoid(self) -> tuple:
        """(x0, y0, x1, y1, weight) source px: the items as the camera sees them."""
        if self.T_cam_S is None or self.K is None:
            return ()
        out = []
        for c in self.scene.cuboids:
            if c.kind == FIXED:
                continue
            box = project_box3d(c.center, c.size, c.R, self.T_cam_S, self.K)
            if box is not None:
                out.append((*box, SELECTED_WEIGHT if c.kind == SELECTED else 1.0))
        return tuple(out)

    def rect(self, canvas: Canvas, layout: Layout):
        """The card (x0, y0, x1, y1 frame px), or None: what labels keep clear of."""
        spot = self.place(canvas, layout)
        if spot is None:
            return None
        return (*spot, spot[0] + canvas.px(CARD_W), spot[1] + canvas.px(CARD_H))

    def place(self, canvas: Canvas, layout: Layout) -> tuple[int, int] | None:
        """The card's top left (frame px), or None when the image area is too small for it."""
        W, H, m = canvas.px(CARD_W), canvas.px(CARD_H), canvas.px(CARD_MARGIN)
        ax0, ay0, ax1, ay1 = layout.area
        if ax1 - ax0 < W + 2 * m or ay1 - ay0 < H + 2 * m:
            return None
        spots = [(ax1 - m - W, ay1 - m - H), (ax0 + m, ay1 - m - H), (ax1 - m - W, ay0 + m)]
        rects = []
        for x0, y0, x1, y1, w in self.avoid():
            fx0, fy0, fx1, fy1 = layout.box_to_frame((x0, y0, x1, y1))
            rects.append((min(fx0, fx1), min(fy0, fy1), max(fx0, fx1), max(fy0, fy1), w))

        def cost(spot):
            x, y = spot
            total = 0.0
            for x0, y0, x1, y1, w in rects:
                ox, oy = min(x + W, x1) - max(x, x0), min(y + H, y1) - max(y, y0)
                if ox > 0 and oy > 0:
                    total += w * ox * oy
            return total

        costs = [cost(p) for p in spots]
        best = min(costs) + 0.05 * W * H  # leave the default only for clearly less
        return next(p for p, c in zip(spots, costs, strict=True) if c <= best)

    # ---------------------------------------------------------------- what

    def _camera(self):
        """(centre xy, [left edge xy, right edge xy] unit directions) of the wrist camera's view on
        the plan, or None."""
        if self.T_cam_S is None or self.K is None:
            return None
        T, K = np.asarray(self.T_cam_S), np.asarray(self.K)
        R, t = T[:3, :3], T[:3, 3]
        c = -R.T @ t
        w = self.image_size[0] if self.image_size else 2.0 * K[0, 2]
        dirs = []
        for u in (0.0, float(w)):
            r = R.T @ np.array([(u - K[0, 2]) / K[0, 0], 0.0, 1.0])
            d = r[:2]
            n = float(np.linalg.norm(d))
            if n < 1e-6:
                return None  # looking straight down: no view to draw on the plan
            dirs.append(d / n)
        return c[:2], dirs

    def _points(self, cam) -> np.ndarray:
        """Everything on the plan, for the fit."""
        s = self.scene
        pts = [c.plan() for c in s.cuboids]
        if s.keep_out:  # the user's front, KEEP_OUT_SHOWN_M of it; the rest and the chair clipped
            P = np.vstack([c.plan() for c in s.keep_out])
            front = float(P[:, 0].max())
            P[:, 0] = np.maximum(P[:, 0], front - KEEP_OUT_SHOWN_M)
            pts.append(P)
        if s.measured_front is not None:
            pts.append(s.measured_front.corners()[:, :2])
        if s.arm:
            pts.append(np.asarray(s.arm, np.float64)[:, :2])
        if s.target is not None:
            pts += list(s.target.plan())
        if cam is not None:
            pts.append(cam[0][None, :])
        return np.vstack(pts) if pts else np.zeros((1, 2))

    def draw(self, canvas: Canvas, layout: Layout) -> None:
        spot = self.place(canvas, layout)
        if spot is None:
            return
        W, H = canvas.px(CARD_W), canvas.px(CARD_H)
        x0, y0 = spot
        r = canvas.px(18)
        canvas.round_rect(x0, y0, x0 + W, y0 + H, r, LETTERBOX)
        s, cam = self.scene, self._camera()
        pad, head = canvas.px(CARD_PAD), canvas.px(CARD_HEAD)
        px0, py0, px1, py1 = x0 + pad, y0 + head, x0 + W - pad, y0 + H - pad  # the plan's box
        P = self._points(cam)
        lo, hi = P.min(axis=0), P.max(axis=0)
        span_x, span_y = max(hi[0] - lo[0], 0.1), max(hi[1] - lo[1], 0.1)
        k = min((py1 - py0) / span_x, (px1 - px0) / span_y)  # px per m
        mx, my = (lo + hi) / 2.0
        cu, cv = (px0 + px1) / 2.0, (py0 + py1) / 2.0

        def card(xy):  # S (x forward, y left) -> frame px: forward up the card, left to its left
            p = np.asarray(xy, np.float64).reshape(-1, 2)
            return np.column_stack([cu - (p[:, 1] - my) * k, cv - (p[:, 0] - mx) * k])

        img = canvas.img
        cx0, cy0 = int(x0), int(y0 + head - canvas.px(4))
        cx1, cy1 = int(x0 + W), int(y0 + H)
        cx0, cy0, cx1, cy1 = max(cx0, 0), max(cy0, 0), min(cx1, canvas.w), min(cy1, canvas.h)
        if cx1 <= cx0 or cy1 <= cy0:
            return
        roi = np.ascontiguousarray(img[cy0:cy1, cx0:cx1])
        sub = Canvas(roi, canvas.bgr)

        def poly(xy):
            return _ipts(card(xy), cx0, cy0)

        def union(cuboids):
            """The cuboids' plan outlines as one shape: slate, outlined TEXT_SECONDARY; its mask."""
            if not cuboids:
                return None
            polys = [poly(c.plan()) for c in cuboids]
            mask = np.zeros(roi.shape[:2], np.uint8)
            for q in polys:  # one at a time: fillPoly with several would leave their overlaps
                cv2.fillPoly(mask, [q], 255, cv2.LINE_8, shift=4)
                cv2.fillPoly(roi, [q], canvas.c(BAND), cv2.LINE_AA, shift=4)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(roi, contours, -1, canvas.c(TEXT_SECONDARY), canvas.px(2), cv2.LINE_AA)
            return mask

        # the wrist camera's view, faint, under everything
        if cam is not None:
            c, (dl, dr) = cam
            reach = float(np.max(np.linalg.norm(P - c, axis=1))) if len(P) else 1.0
            reach = min(reach, CONE_MAX_M)
            tri = card(np.array([c, c + dl * reach, c + dr * reach]))
            mask = np.zeros(roi.shape[:2], np.uint8)
            cv2.fillConvexPoly(mask, _ipts(tri, cx0, cy0), 255, cv2.LINE_AA, shift=4)
            sub.tint(mask, 0, 0, WHITE, 0.14)
        # the chair, and the user: kept out of (hatched)
        union(s.chair)
        keep = union(s.keep_out)
        if keep is not None:
            hatch = np.zeros_like(keep)
            step = canvas.px(9)
            h, w = hatch.shape
            for o in range(-h, w, step):
                cv2.line(hatch, (o, h), (o + h, 0), 255, max(1, canvas.px(2)), cv2.LINE_8)
            roi[(hatch > 0) & (keep > 0)] = canvas.c(TEXT_SECONDARY)
        # the model's fixed boxes: slate, outlined
        for c in s.cuboids:
            if c.kind == FIXED:
                pts = poly(c.plan())
                cv2.fillPoly(roi, [pts], canvas.c(BAND), cv2.LINE_AA, shift=4)
                cv2.polylines(
                    roi, [pts], True, canvas.c(TEXT_SECONDARY), canvas.px(2), cv2.LINE_AA, shift=4
                )
        # what the camera measured: the front, white
        if s.measured_front is not None:
            f = s.measured_front.corners()
            line = poly(np.array([f[0, :2], f[1, :2]]))
            cv2.polylines(
                roi, [line], False, canvas.c(DARK_TEXT), canvas.px(7), cv2.LINE_AA, shift=4
            )
            cv2.polylines(roi, [line], False, canvas.c(WHITE), canvas.px(3), cv2.LINE_AA, shift=4)
        # the items, at least a few px across; the selected one last
        least = canvas.px(7)
        for kind in (ITEM, SELECTED):
            for c in s.cuboids:
                if c.kind != kind:
                    continue
                q = card(c.plan())
                mid = q.mean(axis=0)
                half = np.maximum((q.max(axis=0) - q.min(axis=0)) / 2.0, least / 2.0)
                cv2.rectangle(
                    roi,
                    _ipt(mid - half, cx0, cy0),
                    _ipt(mid + half, cx0, cy0),
                    canvas.c(_colour(kind)),
                    -1,
                    cv2.LINE_AA,
                    shift=4,
                )
        # the arm: links and joints, white over a dark edge
        if len(s.arm) >= 2:
            a = poly(np.asarray(s.arm, np.float64)[:, :2])
            cv2.polylines(roi, [a], False, canvas.c(DARK_TEXT), canvas.px(8), cv2.LINE_AA, shift=4)
            cv2.polylines(roi, [a], False, canvas.c(WHITE), canvas.px(4), cv2.LINE_AA, shift=4)
            for u, v in a.reshape(-1, 2):
                cv2.circle(
                    roi, (int(u), int(v)), canvas.px(4) * 16, canvas.c(WHITE), -1, cv2.LINE_AA, 4
                )
        # the grab: the open gripper where it will be, dashed white
        if s.target is not None:
            for line in s.target.plan():
                q = card(line) - (cx0, cy0)
                _dashed(roi, q, canvas.c(WHITE), canvas.px(2), canvas.px(5), canvas.px(4))
        # only inside the card's rounded corners: what ran off it is the card's edge
        inside = np.zeros(roi.shape[:2], np.uint8)
        cv2.rectangle(inside, (r, 0), (inside.shape[1] - 1 - r, inside.shape[0] - 1), 255, -1)
        cv2.rectangle(inside, (0, 0), (inside.shape[1] - 1, inside.shape[0] - 1 - r), 255, -1)
        for qx in (r, inside.shape[1] - 1 - r):
            cv2.circle(inside, (qx, inside.shape[0] - 1 - r), r, 255, -1)
        keep = inside > 0
        img[cy0:cy1, cx0:cx1][keep] = roi[keep]
        canvas.round_rect(x0, y0, x0 + W, y0 + H, r, BAND, canvas.px(3))
        canvas.text(
            TOP_VIEW_WORDS, x0 + canvas.px(16), y0 + canvas.px(8), canvas.px(TEXT_LABEL), WHITE
        )


# ================================================================ the scene


@dataclass(frozen=True)
class Scene:
    """What the robot believes, in S (arm.frame), and what the camera measured:

    cuboids         the model: the boxes sent to the planner (FIXED) and the items (ITEM, one
                    SELECTED)
    model_front     the front those boxes were built on (Front)
    measured_front  the front the camera measured (Front), or None
    chair           the chair's boxes (cuRobo's seat layer), for the top view
    keep_out        the user's boxes (cuRobo's person layer): kept out of
    arm             the arm's joint positions (x, y, z), base to tool
    target          the gripper's pose at Grab (Target), or None
    """

    cuboids: tuple[Cuboid, ...] = ()
    model_front: Front | None = None
    measured_front: Front | None = None
    chair: tuple[Cuboid, ...] = ()
    keep_out: tuple[Cuboid, ...] = ()
    arm: tuple = ()
    target: Target | None = None

    def gap(self) -> Gap | None:
        if self.model_front is None or self.measured_front is None:
            return None
        return front_gap(self.model_front, self.measured_front)

    def layers(
        self,
        T_cam_S,
        K,
        image_size=None,
        *,
        top_view: bool = False,
        warn_above_m: float | None = None,
        min_z: float = 0.02,
    ) -> tuple:
        """The layers for one camera image: the model's wireframe, the measured front, the gap
        pill, and the top view when `top_view`. T_cam_S: S to the camera's optical frame at that
        image's stamp; K: the intrinsics of the image drawn on; image_size (w, h): its size (the
        top view's camera view; default from K)."""
        T, Km = _mat(T_cam_S, (4, 4)), _mat(K, (3, 3))
        gap = self.gap()
        pill = GapPill(None if gap is None else round(gap.distance, 4), warn_above_m)
        top = None
        if top_view:
            size = None if image_size is None else (int(image_size[0]), int(image_size[1]))
            top = TopView(self, T, Km, size)
        out = [ModelWire(self.cuboids, T, Km, min_z)]
        if self.measured_front is not None:
            items = (c for c in self.cuboids if c.kind != FIXED)
            boxes = (project_box3d(c.center, c.size, c.R, T, Km, min_z=min_z) for c in items)
            out.append(
                MeasuredFront(
                    _mat(self.measured_front.corners(), (4, 3)),
                    T,
                    Km,
                    avoid=tuple(tuple(round(v, 2) for v in b) for b in boxes if b is not None),
                    keep_out=(pill,) if top is None else (pill, top),
                    min_z=min_z,
                )
            )
        out.append(pill)
        if top is not None:
            out.append(top)
        return tuple(out)


# ================================================================ in the feed process


def tf_matrix(tf) -> np.ndarray:
    """A geometry_msgs/TransformStamped as 4 x 4."""
    t, q = tf.transform.translation, tf.transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    T = np.eye(4)
    T[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    T[:3, 3] = (t.x, t.y, t.z)
    return T


def camera_pose(frame, S: str):
    """T_cam_S (4 x 4) of a feedproc FrameInfo's camera image: TF S -> the image's frame_id at its
    stamp, else the latest (the arm still; as fridge_peering_mode's feed does), else None."""
    header, tf = getattr(frame, "header", None), getattr(frame, "tf", None)
    if header is None or tf is None:
        return None
    from rclpy.time import Time
    from tf2_ros import TransformException

    for t in (Time.from_msg(header.stamp), Time()):
        try:
            return tf_matrix(tf.lookup_transform(header.frame_id, S, t))
        except TransformException:
            continue
    return None


@dataclass(frozen=True)
class FollowCamera:
    """A feedproc program (FeedProcess(RosTransport(camera, tf=True))): `overlay` with the scene's
    layers for every camera frame, projected with the camera's pose at that frame's stamp, looked
    up in the feed process. No pose: the overlay without the model (never a model at a guessed
    pose). Send a new one when the scene, the top view or the overlay changes."""

    uses_frame: ClassVar[bool] = True

    overlay: Overlay
    scene: Scene
    K: tuple
    image_size: tuple[int, int] | None = None
    frame: str = "arm_mount"  # S: rammp_arm.FRAME
    top_view: bool = False
    warn_above_m: float | None = None

    def at(self, now: float, frame=None) -> Overlay:
        T = camera_pose(frame, self.frame)
        if T is None:
            return self.overlay
        extra = self.scene.layers(
            T, self.K, self.image_size, top_view=self.top_view, warn_above_m=self.warn_above_m
        )
        return replace(self.overlay, layers=(*self.overlay.layers, *extra))


__all__ = [
    "FIXED",
    "ITEM",
    "KINDS",
    "SELECTED",
    "Cuboid",
    "FollowCamera",
    "Front",
    "Gap",
    "GapPill",
    "MeasuredFront",
    "ModelWire",
    "Scene",
    "Target",
    "TopView",
    "Z_FRONT",
    "Z_GAP",
    "Z_MODEL",
    "Z_TOP_VIEW",
    "camera_pose",
    "cuboids_from_obstacles",
    "front_gap",
    "metres",
    "rpy_matrix",
    "segments",
    "tf_matrix",
]
