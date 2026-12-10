"""Lining the chair up with an appliance, on the region its tasks' data gives (placement.py):
the camera ghost, the "From above" card, the gauges and the words, in the look of the
microwave line-up already on the robot (rammp-kitchen-capability-engines PR #173,
capabilities/microwave/microwave/line_up.py): where the front is (blue), where it must be
(yellow, dashed), a "Lined up" pill and "Press Open the door on the panel".

Two designs on the same model (DESIGNS):

    zone     the ghost shows the target front and its slack: a soft yellow band on the counter
             where the door's bottom edge may land and still work; the "From above" card shows
             the good zone as a shaded area where the handle may be (at the door's current
             angle), the door now (blue) and the target (yellow), green once inside
    gauges   the ghost, and three bars (distance, side, angle) whose green band is the data's
             slack at the target: wide where the task doesn't care, narrow where it does; the
             marker is the chair

Both: the words in the band are the region's moves only (parking.ParkModel(region=...)), then
"Lined up" and the press prompt. With no zone (no cell works for every task) nothing is drawn
as a target: the band says which task is the problem and the panel offers the rest.

Geometry: a FrontShape is the appliance's front round the data's reference point (the handle
bar's front at mid-bar height) for a placement (x, y, yaw deg in arm_mount, placement.py); the
camera is place.Camera with arm_mount as its frame S (place.look_at for a stand-in). Layers are
frozen dataclasses of source pixels and metres: they pickle and draw the same in a worker
process. Colours: the target is the one yellow thing; inside is a word ("Lined up") and a tick,
the green only agrees.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .canvas import Canvas
from .guides import CHAIR as DRIVING
from .guides import RIGHT, OwnerChip, PressBand
from .parking import (
    BACK,
    FAR,
    FORWARD,
    NEAR,
    NO_POSE,
    PARKED,
    SETTLING,
    TURN_LEFT,
    TURN_RIGHT,
    FloorZone,
    Parking,
    StatusPill,
    floor_zone,
    turn_level,
)
from .place import Camera
from .placement import GEN15, ChairMount, Explanation
from .render import Z_LAYER, Overlay
from .style import (
    ITEM_BLUE,
    LETTERBOX,
    PANEL_NAVY,
    ROLE_SELECTED,
    SUCCESS,
    TEXT_MIN,
    WHITE,
)

DESIGNS = ("zone", "gauges")  # the wrist camera's designs (lineup_overlay)
FLOORBOX = "floorbox"  # the scene camera's box on the floor (floorbox_overlay)
ALL_DESIGNS = (FLOORBOX, *DESIGNS)
HANDOFF_M = 0.30  # a tight task hands off to the wrist camera within this of its target
TIGHT_M, TIGHT_DEG = 0.03, 2.0  # tight: the box's slack under this on a side of some axis
BAND_MAX_M = 0.15  # the slack band is drawn at most this far either way

# ================================================================ geometry


@dataclass(frozen=True)
class FrontShape:
    """An appliance's front round the data's reference point (the handle bar's front, mid
    height), in arm_mount: the door runs `past` m beyond the handle on its free side and `width`
    m to the hinge (on the left of the handle seen from the chair when `hinge_left`), between
    heights `z` (m, arm_mount); the bar is `bar_half` m either side of `bar_z`."""

    width: float
    z: tuple[float, float]
    bar_z: float
    bar_half: float = 0.075
    past: float = 0.03
    hinge_left: bool = True
    label: str = ""

    def axes(self, q):
        """(the handle point (x, y), the tangent toward the hinge, the inward normal)."""
        yaw = math.radians(q[2])
        n = np.array([math.cos(yaw), math.sin(yaw)])
        t = np.array([-n[1], n[0]]) * (1.0 if self.hinge_left else -1.0)
        return np.array(q[:2], float), t, n

    def ends(self, q) -> np.ndarray:
        """The door's two ends on the floor plan (2 x 2, arm_mount): free edge, hinge."""
        h, t, _ = self.axes(q)
        return np.array([h - t * self.past, h + t * self.width])

    def lines(self, q) -> list[np.ndarray]:
        """The door's outline and the handle bar as 3D polylines in arm_mount."""
        (a, b), (z0, z1) = self.ends(q), self.z
        door = np.array([[*a, z0], [*b, z0], [*b, z1], [*a, z1], [*a, z0]])
        h = np.array(q[:2], float)
        bar = np.array([[*h, self.bar_z - self.bar_half], [*h, self.bar_z + self.bar_half]])
        return [door, bar]

    def band(self, q, slack, mount_yaw: float = 0.0) -> np.ndarray:
        """Where the door's bottom edge may be (3D polygon, arm_mount) as the chair moves
        within the slack's forward / back and sideways ranges (each capped at BAND_MAX_M)."""
        a, b = self.ends(q)
        c, s = math.cos(mount_yaw), math.sin(mount_yaw)
        pts = []
        for d in slack.ahead:
            for e in slack.left:
                d_, e_ = (max(-BAND_MAX_M, min(BAND_MAX_M, v)) for v in (d, e))
                # the chair moving (d, e) in its own frame moves the door by -(d, e) in it
                shift = -np.array([c * d_ - s * e_, s * d_ + c * e_])
                pts += [a + shift, b + shift]
        hull = cv2.convexHull(np.asarray(pts, np.float32)).reshape(-1, 2)
        return np.column_stack([hull, np.full(len(hull), self.z[0])])


# The microwave's front as the line-up measured it (start_placement.json, 2026-12-08: the door's
# hinge 30.3 cm left of the handle, the door 0.238 to 0.442 m up in arm_mount, the handle 0.32).
MICROWAVE = FrontShape(width=0.303, z=(0.238, 0.442), bar_z=0.3215, label="microwave")
# A stand-in for the fridge: the twin's bar 0.368 above arm_mount and 0.365 m from the hinge
# (kitchen placement grids' twin_frame.py); the door's height is a guess.
FRIDGE = FrontShape(
    width=0.365, z=(-0.30, 0.62), bar_z=0.368, bar_half=0.15, past=0.04, label="fridge"
)


def _project(camera: Camera, pts) -> np.ndarray | None:
    """3D points (camera's frame S: here arm_mount) to pixels; None when any is behind it."""
    uv, z = camera.project(np.asarray(pts, float).reshape(-1, 3))
    return None if np.any(z < 0.05) else uv


def _bbox(lines) -> tuple:
    pts = np.concatenate([np.asarray(line, float) for line in lines])
    return tuple(float(v) for v in (*pts.min(axis=0), *pts.max(axis=0)))


def _px(uv) -> tuple:
    return tuple((round(float(u), 1), round(float(v), 1)) for u, v in uv)


# ================================================================ layers


def _dashed(img, pts, colour, thick, dash):
    pts = [np.asarray(p, float) for p in pts]
    for a, b in zip(pts, pts[1:], strict=False):
        d = float(np.linalg.norm(b - a))
        n = max(1, int(d // dash))
        for i in range(0, n, 2):
            p0, p1 = a + (b - a) * (i / n), a + (b - a) * (min(i + 1, n) / n)
            q0, q1 = tuple(np.round(p0).astype(int)), tuple(np.round(p1).astype(int))
            cv2.line(img, q0, q1, colour, thick, cv2.LINE_AA)


@dataclass(frozen=True)
class Outline:
    """Polylines in source pixels on the camera image in a colour token, solid or dashed, with a
    dark halo so they read on a bright door (line_up.py's Outline)."""

    lines: tuple
    rgb: tuple
    dashed: bool = False
    width: int = 6
    z: float = Z_LAYER

    def draw(self, canvas, layout) -> None:
        w, halo = canvas.px(self.width), canvas.c(LETTERBOX)
        x0, y0, x1, y1 = layout.area
        roi = canvas.img[y0:y1, x0:x1]
        for line in self.lines:
            pts = [np.asarray(layout.to_frame(p)) - (x0, y0) for p in line]
            for colour, thick in ((halo, w + canvas.px(4)), (canvas.c(self.rgb), w)):
                if self.dashed:
                    _dashed(roi, pts, colour, thick, canvas.px(22))
                else:
                    a = np.round(np.asarray(pts)).astype(np.int32)
                    cv2.polylines(roi, [a], False, colour, thick, cv2.LINE_AA)


@dataclass(frozen=True)
class SlackBand:
    """The target's slack on the camera image: a soft yellow area (source px polygon) where the
    door's bottom edge may land and still work, with a thin yellow edge."""

    polygon: tuple
    alpha: float = 0.28
    z: float = Z_LAYER - 0.5

    def draw(self, canvas, layout) -> None:
        if len(self.polygon) < 3:
            return
        x0, y0, x1, y1 = layout.area
        roi = np.ascontiguousarray(canvas.img[y0:y1, x0:x1])
        P = np.array([layout.to_frame(p) for p in self.polygon]) - (x0, y0)
        poly = np.round(P * 16).astype(np.int32).reshape(-1, 1, 2)
        mask = np.zeros(roi.shape[:2], np.uint8)
        cv2.fillPoly(mask, [poly], 255, cv2.LINE_AA, shift=4)
        Canvas(roi, canvas.bgr).tint(mask, 0, 0, ROLE_SELECTED, self.alpha)
        cv2.polylines(roi, [poly], True, canvas.c(ROLE_SELECTED), canvas.px(2), cv2.LINE_AA, 4)
        canvas.img[y0:y1, x0:x1] = roi


def _card_at(layout, canvas, w, h, prefer, avoid):
    """The card's top-left in a bottom corner of the image area: `prefer` ("left" / "right")
    unless the other hides clearly less (a tenth of the card) of `avoid` (source px boxes)."""
    m = canvas.px(14)
    ax0, ay0, ax1, ay1 = layout.area
    y = ay1 - m - h
    spots = {"right": ax1 - m - w, "left": ax0 + m}
    rects = []
    for box in avoid:
        fx0, fy0, fx1, fy1 = layout.box_to_frame(box)
        rects.append((min(fx0, fx1), min(fy0, fy1), max(fx0, fx1), max(fy0, fy1)))

    def cost(x):
        total = 0.0
        for x0, y0, x1, y1 in rects:
            ox, oy = min(x + w, x1) - max(x, x0), min(y + h, y1) - max(y, y0)
            total += max(ox, 0) * max(oy, 0)
        return total

    other = "left" if prefer == "right" else "right"
    if cost(spots[other]) < cost(spots[prefer]) - 0.1 * w * h:
        return spots[other], y
    return spots[prefer], y


def _chevron(canvas, img, bx, by):
    k = canvas.px(16)
    chev = np.array([[bx - k, by], [bx, by - k], [bx + k, by]])
    cv2.polylines(
        img, [np.round(chev).astype(np.int32)], False, canvas.c(WHITE), canvas.px(4), cv2.LINE_AA
    )


@dataclass(frozen=True)
class ZoneTopView:
    """The "From above" card (bottom right), chair-fixed, the chair's forward up: the good zone
    as a shaded area where the handle may be (`zone`: polygons, m in base_link), the target door
    (yellow, dashed) and the door now (blue), each with a dot at its handle; green once `ok`.
    Points are (x forward, y left) m in base_link; `centre` is the card's middle."""

    target: tuple  # ((x, y), (x, y)): the door's ends (free edge, hinge)
    target_ref: tuple
    live: tuple | None
    live_ref: tuple | None
    zone: tuple
    centre: tuple
    span_m: float = 0.5
    ok: bool = False
    corner: str = "right"
    avoid: tuple = ()  # source px boxes to keep clear of (the ghost): the corner may change
    z: float = Z_LAYER + 1

    def draw(self, canvas, layout) -> None:
        S = canvas.px(230)
        cx0, cy0 = _card_at(layout, canvas, S, S, self.corner, self.avoid)
        canvas.round_rect(cx0, cy0, cx0 + S, cy0 + S, canvas.px(18), PANEL_NAVY)
        scale = S / self.span_m
        mid = np.asarray(self.centre, float)

        def px(p):
            d = np.asarray(p, float) - mid
            return np.stack([S / 2 - d[..., 1] * scale, S / 2 - d[..., 0] * scale], -1)

        x0, y0 = int(cx0), int(cy0)
        img = np.ascontiguousarray(canvas.img[y0 : y0 + S, x0 : x0 + S])
        before = img.copy()
        good = SUCCESS if self.ok else ROLE_SELECTED
        if self.zone:
            mask = np.zeros(img.shape[:2], np.uint8)
            polys = [np.round(px(np.asarray(p)) * 16).astype(np.int32) for p in self.zone]
            cv2.fillPoly(mask, polys, 255, cv2.LINE_AA, shift=4)
            Canvas(img, canvas.bgr).tint(mask, 0, 0, good, 0.35)
            cv2.polylines(img, polys, True, canvas.c(good), canvas.px(2), cv2.LINE_AA, 4)

        def door(ends, ref, rgb, dashed):
            a, b = px(np.asarray(ends, float))
            thick = canvas.px(7)
            if dashed:
                _dashed(img, [a, b], canvas.c(rgb), thick, canvas.px(14))
            else:
                cv2.line(
                    img,
                    tuple(np.round(a).astype(int)),
                    tuple(np.round(b).astype(int)),
                    canvas.c(rgb),
                    thick,
                    cv2.LINE_AA,
                )
            r = px(np.asarray(ref, float))
            cv2.circle(
                img, tuple(np.round(r).astype(int)), canvas.px(8), canvas.c(rgb), -1, cv2.LINE_AA
            )

        if not self.ok:
            door(self.target, self.target_ref, ROLE_SELECTED, True)
        if self.live is not None:
            door(self.live, self.live_ref, SUCCESS if self.ok else ITEM_BLUE, False)
        _chevron(canvas, img, S / 2, S - canvas.px(16))
        r = canvas.px(18)  # keep the card's rounded corners
        corner = np.zeros(img.shape[:2], np.uint8)
        cv2.rectangle(corner, (r, 0), (S - 1 - r, S - 1), 255, -1)
        cv2.rectangle(corner, (0, r), (S - 1, S - 1 - r), 255, -1)
        for qx, qy in ((r, r), (S - 1 - r, r), (r, S - 1 - r), (S - 1 - r, S - 1 - r)):
            cv2.circle(corner, (qx, qy), r, 255, -1)
        keep = corner.astype(bool)
        img[~keep] = before[~keep]
        canvas.img[y0 : y0 + S, x0 : x0 + S] = img
        canvas.text(
            "From above", cx0 + canvas.px(14), cy0 + canvas.px(10), canvas.px(TEXT_MIN), WHITE
        )


@dataclass(frozen=True)
class Gauge:
    """One bar: `label`, `value` words, the good band (lo, hi) and the chair's `marker`, all in
    the bar's units, which run -`half` (left end) to +`half` (right end); `ok` when the marker is
    in the band."""

    label: str
    value: str
    lo: float
    hi: float
    marker: float
    half: float
    ok: bool


@dataclass(frozen=True)
class SlackGauges:
    """A card (bottom left) with one bar per axis (line_up.py's Gauges, with the band from the
    data): the good band in green (SUCCESS on the card), the chair a white disc ringed blue,
    the words saying the same ("ok", "12 cm far")."""

    rows: tuple
    corner: str = "left"
    avoid: tuple = ()  # source px boxes to keep clear of (the ghost): the corner may change
    z: float = Z_LAYER + 1

    def draw(self, canvas, layout) -> None:
        W, rh = canvas.px(330), canvas.px(74)
        H = rh * len(self.rows) + canvas.px(16)
        x0, y0 = _card_at(layout, canvas, W, H, self.corner, self.avoid)
        canvas.round_rect(x0, y0, x0 + W, y0 + H, canvas.px(18), PANEL_NAVY)
        px = canvas.px(TEXT_MIN)
        for i, g in enumerate(self.rows):
            ty = y0 + canvas.px(10) + i * rh
            canvas.text(g.label, x0 + canvas.px(16), ty, px, WHITE)
            tw, _ = canvas.text_size(g.value, px)
            canvas.text(g.value, x0 + W - canvas.px(16) - tw, ty, px, WHITE)
            bx0, bx1 = x0 + canvas.px(16), x0 + W - canvas.px(16)
            by = ty + canvas.px(46)
            h = canvas.px(12)
            canvas.round_rect(bx0, by - h / 2, bx1, by + h / 2, h // 2, LETTERBOX)

            def at(v, g=g, bx0=bx0, bx1=bx1):
                f = max(-1.0, min(1.0, float(v) / g.half))
                return (bx0 + bx1) / 2.0 + f * (bx1 - bx0) / 2.0

            lo, hi = at(g.lo), at(g.hi)
            if hi - lo < h:  # a narrow band still shows
                c = (lo + hi) / 2.0
                lo, hi = c - h / 2.0, c + h / 2.0
            canvas.round_rect(lo, by - h / 2, hi, by + h / 2, h // 2, SUCCESS)
            r = canvas.px(13)
            mx = int(at(g.marker))
            cv2.circle(canvas.img, (mx, int(by)), r, canvas.c(WHITE), -1, cv2.LINE_AA)
            cv2.circle(canvas.img, (mx, int(by)), r, canvas.c(ITEM_BLUE), canvas.px(5), cv2.LINE_AA)


# ================================================================ words


def hint(step, off=None) -> str:
    """One move as the band says it, the arrow first (line_up.py's words): "^ 5 cm forward",
    "< turn a little left"; a drive under 3.5 cm (by the offset `off`) is "a little"."""
    if step.kind in (FORWARD, BACK):
        arrow, word = ("^", "forward") if step.kind == FORWARD else ("v", "back")
        if off is not None and abs(off.ahead) < 0.035 and step.amount <= 0.05 + 1e-9:
            return f"{arrow} a little {word}"
        cm = max(1, round(step.amount * 100))
        amount = f"{cm} cm" if cm < 100 else f"{step.amount:.1f} m"
        return f"{arrow} {amount} {word}"
    side, arrow = ("left", "<") if step.kind == TURN_LEFT else ("right", ">")
    lv = turn_level(math.degrees(step.amount))
    return (
        f"{arrow} turn a little {side}",
        f"{arrow} turn {side}",
        f"{arrow} quarter turn {side}",
        f"{arrow} turn round",
    )[lv]


def sentence(parking: Parking, appliance: str, button: str, anyway: str = "") -> tuple[str, tuple]:
    """The panel's sentence and its key (re-send when the key changes), as line_up.py says it:
    the state and the next move's kind, never its amount (the band has that, live)."""
    if parking.state == NO_POSE:
        return f"Looking for the {appliance}. Keep the chair still for a moment.", (NO_POSE,)
    if parking.state == PARKED:
        return f"Lined up with the {appliance}. Press {button}.", (PARKED,)
    if parking.state == SETTLING:
        return "Nearly lined up. Hold still.", (SETTLING,)
    first = parking.steps[0] if parking.steps else None
    move = {
        FORWARD: "drive forward",
        BACK: "back up",
        TURN_LEFT: "turn left",
        TURN_RIGHT: "turn right",
    }.get(getattr(first, "kind", None), "line up")
    more = f" Or press {anyway}." if anyway else ""
    return (
        f"Line the chair up with the {appliance}: {move}, following the arrows under the "
        f"camera.{more}",
        ("move", move),
    )


# ================================================================ the view


@dataclass(frozen=True)
class LineUpView:
    """Everything one frame needs, in source pixels and base_link metres (LineUp.view)."""

    parking: Parking | None
    target_px: tuple = ()
    live_px: tuple | None = None
    band_px: tuple = ()
    top: ZoneTopView | None = None
    gauges: tuple = ()
    crop: tuple | None = None
    explanation: Explanation | None = None
    avoid: tuple = ()  # the ghost's bounding boxes (source px): the cards keep clear of them


def crop_round(lines_px, src_w, src_h, aspect=720 / (720 - 2 * 78)):
    """The source region to show: full height, centred on these lines, the image area's shape
    (line_up.py's crop_round)."""
    pts = np.concatenate([np.asarray(line) for line in lines_px])
    cx = float(np.clip(pts[:, 0].mean(), 0, src_w))
    w = min(src_w, src_h * aspect)
    x0 = float(np.clip(cx - w / 2, 0, src_w - w))
    return (x0, 0.0, x0 + w, float(src_h))


class LineUp:
    """Turns a Parking (from ParkModel(region=...)) into a LineUpView: the front's shape, the
    camera, and the chair (arm_mount in base_link). `span_m`: the From above card's width.
    `crop_on`: the placement to centre the crop on (default the first target seen)."""

    def __init__(
        self,
        front: FrontShape,
        camera: Camera,
        chair: ChairMount = GEN15,
        *,
        span_m: float = 0.5,
        crop_on=None,
    ):
        self.front, self.camera, self.chair = front, camera, chair
        self.span_m = span_m
        self._crop = None if crop_on is None else self._crop_for(crop_on)

    def _lines_px(self, q) -> tuple | None:
        uvs = [_project(self.camera, L) for L in self.front.lines(q)]
        out = tuple(_px(uv) for uv in uvs if uv is not None)
        return out or None

    def _crop_for(self, q):
        lines = self._lines_px(q)
        return None if lines is None else crop_round(lines, *self.camera.size)

    def _base(self, pts) -> np.ndarray:
        M = self.chair.mount
        return M.points(np.asarray(pts, float).reshape(-1, 2))

    def view(self, parking: Parking) -> LineUpView:
        fix = parking.zone
        if parking.state == NO_POSE or fix is None:
            return LineUpView(parking, crop=self._crop)
        here, target = fix.here, fix.target
        if self._crop is None:
            self._crop = self._crop_for(target)
        target_px = self._lines_px(target) or ()
        live_px = self._lines_px(here)
        band_slack = fix.band or fix.slack
        uv = _project(self.camera, self.front.band(target, band_slack, self.chair.mount.yaw))
        band = _px(uv) if uv is not None else ()
        t_ends = self._base(self.front.ends(target))
        l_ends = self._base(self.front.ends(here))
        t_ref = self._base(target[:2])[0]
        l_ref = self._base(here[:2])[0]
        zone = tuple(tuple(map(tuple, np.round(self._base(p), 4))) for p in fix.zone_xy)
        centre = (t_ref + t_ends.mean(axis=0)) / 2.0
        top = ZoneTopView(
            tuple(map(tuple, np.round(t_ends, 4))),
            tuple(np.round(t_ref, 4)),
            tuple(map(tuple, np.round(l_ends, 4))),
            tuple(np.round(l_ref, 4)),
            zone,
            tuple(np.round(centre, 4)),
            self.span_m,
            parking.state == PARKED,
        )
        avoid = tuple(_bbox(lines) for lines in (target_px, live_px) if lines)
        top = replace(top, avoid=avoid)
        return LineUpView(
            parking,
            target_px,
            live_px,
            band,
            top,
            gauges(fix, parking.steps),
            self._crop,
            None,
            avoid,
        )

    def empty_view(self, explanation: Explanation, here=None) -> LineUpView:
        """No zone: the front where it is (blue), if known, and no target."""
        live = None if here is None else self._lines_px(here)
        crop = self._crop or (None if here is None else self._crop_for(here))
        return LineUpView(None, live_px=live, crop=crop, explanation=explanation)


def gauges(fix, steps=()) -> tuple:
    """The three bars for a ZoneFix: the chair off the target (the marker) and the target's
    slack (the band), one axis at a time. Inside, every bar reads "ok". The distance's words
    are the band's (`steps`: Parking.steps), so the two never say different amounts."""
    off, sl = fix.offset, fix.band or fix.slack
    drive = next((st for st in steps if st.kind in (FORWARD, BACK)), None)
    ahead, left, yaw = off.ahead, off.left, math.degrees(off.yaw)

    def row(label, v, band, half, unit, pos, neg, flip):
        ok = fix.inside or band[0] - 1e-6 <= v <= band[1] + 1e-6
        if ok:
            words = "ok"
        elif unit == "cm" and label == "Distance" and drive is not None:
            amount = hint(drive, off).split(" ", 1)[1].rsplit(" ", 1)[0]  # "10 cm", "a little"
            words = f"{amount} {pos if v > 0 else neg}"
        elif unit == "cm":
            words = f"{abs(v) * 100:.0f} cm {pos if v > 0 else neg}"
        else:
            words = f"{abs(v):.0f}° {pos if v > 0 else neg}"
        if flip:  # the bar's left is the chair's left
            return Gauge(label, words, -band[1], -band[0], -v, half, ok)
        return Gauge(label, words, band[0], band[1], v, half, ok)

    return (
        row("Distance", ahead, sl.ahead, 0.15, "cm", "close", "far", False),
        row("Side", left, sl.left, 0.20, "cm", "left", "right", True),
        row("Angle", yaw, sl.yaw, 20.0, "deg", "left", "right", True),
    )


def lineup_overlay(
    view: LineUpView,
    design: str = "zone",
    *,
    title: str = "",
    button: str = "Open the door",
    panel_side: str = RIGHT,
) -> Overlay:
    """The frame for `view` in `design` (DESIGNS): the chip and title, the ghost, the design's
    card, the words, "Lined up" and the press prompt."""
    if design not in DESIGNS:
        raise ValueError(f"design {design!r}: one of {DESIGNS}")
    layers = [OwnerChip(DRIVING, "", title=title)]
    if view.explanation is not None:  # no zone: no target, the reason in words
        if view.live_px:
            layers.append(Outline(view.live_px, ITEM_BLUE, width=4))
        return Overlay(message=view.explanation.short(), crop=view.crop, layers=tuple(layers))
    p = view.parking
    if p is None or p.state == NO_POSE:
        name = getattr(p, "label", "")
        return Overlay(
            message=f"Looking for the {name}" if name else "Looking",
            crop=view.crop,
            layers=tuple(layers),
        )
    lined = p.state == PARKED
    if design == "zone" and view.band_px and not lined:
        layers.append(SlackBand(view.band_px))
    if view.target_px and not lined:
        layers.append(Outline(view.target_px, ROLE_SELECTED, dashed=True))
    if view.live_px:
        layers.append(Outline(view.live_px, SUCCESS if lined else ITEM_BLUE, width=4))
    if design == "zone" and view.top is not None:
        layers.append(view.top)
    if design == "gauges" and view.gauges:
        layers.append(SlackGauges(view.gauges, avoid=view.avoid))
    hints = ()
    if lined:
        layers += [StatusPill("Lined up"), PressBand(button, panel_side)]
    elif p.state == SETTLING:
        hints = ("Hold still",)
    else:
        off = p.offset
        hints = tuple(hint(s, off) for s in p.steps[:2]) or ("Hold still",)
    return Overlay(hints=hints, crop=view.crop, layers=tuple(layers))


# ================================================================ the floor box (scene camera)


def is_tight(spot, tight_m: float = TIGHT_M, tight_deg: float = TIGHT_DEG) -> bool:
    """Whether a RegionSpot's box is too snug to finish on the scene camera: on some axis a side
    of its slack is under tight_m / tight_deg. Then the guide hands off to the wrist camera's
    ghost (the zone design) at the view pose for the last centimetres."""
    s = spot.box_slack
    return (
        min(-s.ahead[0], s.ahead[1], -s.left[0], s.left[1]) < tight_m
        or min(-s.yaw[0], s.yaw[1]) < tight_deg
    )


def hand_off_now(parking: Parking, handoff_m: float = HANDOFF_M) -> bool:
    """For a tight task: time to stop the chair and take the arm to the view pose (the chair
    within handoff_m of the target and not yet in the zone)."""
    return parking.state in (NEAR, FAR) and parking.distance <= handoff_m


def box_zone(box, T_cam_W, K, *, label: str = "park inside") -> FloorZone:
    """The floor box (a parking.ParkBox in W) on a camera image: parking.floor_zone with the
    box's outline (its front edge, where the footrests stop, drawn thicker)."""
    return floor_zone(box.goal, T_cam_W, K, box.footprint, label=label)


def box_sentence(
    parking: Parking | None, appliance: str, button: str, anyway: str = ""
) -> tuple[str, tuple]:
    """The panel's sentence for the floor box and its key (re-send when the key changes)."""
    more = f" Or press {anyway}." if anyway else ""
    if parking is None or parking.state == NO_POSE:
        return f"Looking for the {appliance}. Keep the chair still for a moment.", (NO_POSE,)
    if parking.state == PARKED:
        return f"Parked at the {appliance}. Press {button}.", (PARKED,)
    if parking.state == SETTLING:
        return "Stop here.", (SETTLING,)
    if parking.state == FAR:
        return (
            f"Drive the chair into the yellow box in front of the {appliance}.{more}",
            (FAR,),
        )
    return (
        "Nearly there. Get the whole chair inside the box: the map in the corner shows it, "
        f"and the words under the camera.{more}",
        (NEAR,),
    )


def floorbox_overlay(
    parking: Parking | None,
    zone: FloorZone | None = None,
    *,
    appliance: str = "",
    button: str = "Open the door",
    panel_side: str = RIGHT,
    message: str = "",
    stop: str = "",
) -> Overlay:
    """The scene camera's frame for the floor box: the chip and title ("Drive to the fridge",
    "Parked at the fridge"), the box on the floor with "park inside", the From above map with the
    same box, the words, then "Parked" and the press prompt (Parking.apply, example 10's look).
    `message`: a pill instead (no zone, the arm moving); `stop`: the band's words instead of
    the moves (a tight task's hand-off: "Stop here")."""
    name = f"the {appliance}" if appliance else "it"
    parked = parking is not None and parking.state == PARKED
    title = f"Parked at {name}" if parked else f"Drive to {name}"
    ov = Overlay(layers=(OwnerChip(DRIVING, "", title=title),))
    if message or parking is None or parking.state == NO_POSE:
        text = message or (f"Looking for {name}" if appliance else "Looking")
        return replace(ov, message=text)
    ov = parking.apply(ov, zone, button=button, panel_side=panel_side)
    if stop and not parked:
        ov = replace(ov, hints=(stop,))
    return ov


__all__ = [
    "ALL_DESIGNS",
    "DESIGNS",
    "FLOORBOX",
    "HANDOFF_M",
    "FRIDGE",
    "MICROWAVE",
    "FrontShape",
    "Gauge",
    "LineUp",
    "LineUpView",
    "Outline",
    "SlackBand",
    "SlackGauges",
    "ZoneTopView",
    "box_sentence",
    "box_zone",
    "crop_round",
    "floorbox_overlay",
    "gauges",
    "hand_off_now",
    "hint",
    "is_tight",
    "lineup_overlay",
    "sentence",
]
