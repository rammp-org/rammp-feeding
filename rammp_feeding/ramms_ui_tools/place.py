"""Where on a table the item in the hand goes: a tap (or the joystick) picks a spot, the spot is
checked in words, and the item's footprint is drawn on the camera image in perspective.

    Plane, look_at, Camera   the table plane z = a x + b y + c in a fixed frame S (arm_mount), and
                             a camera's pixels <-> S: a pixel's ray, where it meets the table, the
                             point under it from aligned depth, the table's screen directions
    Footprint, Obstacle      the item's outline on the table; what stands on the table (a plate,
                             a cup), each named, so a refusal can say "too close to the plate"
    PlaceMap, Verdict        the top-view grid of where the item's centre can go, and the answer
                             for one spot: ok, or why not in words ("Out of reach")
    PlacePicker              the example's state for an engine loop: tap(), step() (the stick),
                             nudge(), refuse(), message(), sentence(), layers()
    FreeArea, SpotDots, Ghost  the layers (frozen, picklable, pure)

Conventions are place_container's (rammp-kitchen-capability-engines, capabilities/place_container,
spots.py and table_view.py), so its `view.plane`, `view.lo`, `view.cell`, `view.table` and
`view.obstacles` go straight into PlaceMap.from_grid: S is arm_mount (z up, the arm's base axis at
the origin), the plane is (a, b, c) with z = a x + b y + c, a grid is indexed [i, j] with i along x
and j along y from `lo` at `cell` m, and a camera pose is T_S_cam (S <- the colour optical frame,
x right, y down, z forward; tf's arm_mount -> camera optical frame). boxes.project_box3d takes the
inverse, T_cam_S.

What is checked, per grid cell, in this order (the first that fails is the reason given):
  1. on the table (or on something standing on it);
  2. within `reach` (m from the arm's base axis): "Out of reach" / "Too close to the chair";
  3. on something: "On the plate"; else the item's footprint plus `clearance` clear of everything
     on the table: "Too close to the cup";
  4. the footprint plus `edge_margin` on the table: "Too near the edge".
The footprint is checked as its bounding circle (a rectangle's half diagonal): conservative.

Pure numpy + cv2: no ROS.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import cv2
import numpy as np

from .gestures import DOWN, LEFT, RIGHT, UP
from .render import Z_LAYER
from .style import (
    BAND,
    DARK_TEXT,
    ROLE_ITEM,
    ROLE_SELECTED,
    ROLE_TEXT,
    ROLE_TEXT_ON_ACCENT,
    TEXT_LABEL_SELECTED,
    TEXT_MESSAGE,
)
from .taps import RIPPLE_S, Shape, TapRipple, _label_pill, _shapes_mask

XY = tuple[float, float]

TAP_SNAP_M = 0.03  # a tap this close to where the item fits takes the nearest place it fits
NUDGE_M = 0.03  # one flick of the stick moves the spot this far on the table
ON_TOL_M = 0.02  # aligned depth this far above the table: the tap is on something
LIFT_M = 0.002  # outlines are drawn this far above the table (no z-fighting with its edge)
MOVE_TEXT = "Tap or flick to move it"  # the band while the spot does not fit

# ------------------------------------------------------------------ the table plane and a camera


@dataclass(frozen=True)
class Plane:
    """The table's plane in S: z = a x + b y + c (place_container's spots.fit_plane form)."""

    a: float = 0.0
    b: float = 0.0
    c: float = 0.0

    def z(self, x, y):
        return self.a * np.asarray(x, float) + self.b * np.asarray(y, float) + self.c

    def height(self, P) -> np.ndarray:
        """How far points P (N x 3 or 3) are above the plane, measured vertically (m)."""
        P = np.asarray(P, float)
        return P[..., 2] - self.z(P[..., 0], P[..., 1])

    @property
    def normal(self) -> np.ndarray:
        n = np.array([-self.a, -self.b, 1.0])
        return n / np.linalg.norm(n)

    @classmethod
    def fit(cls, points) -> Plane:
        """The least-squares plane through points (N x 3, N >= 3). For a table seen by depth use
        place_container's RANSAC (spots.fit_plane) and pass its (a, b, c) here."""
        P = np.asarray(points, float)
        if len(P) < 3:
            raise ValueError("a plane needs at least three points")
        A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]
        coef, *_ = np.linalg.lstsq(A, P[:, 2], rcond=None)
        return cls(*(float(v) for v in coef))


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """T_S_cam (4 x 4) of a camera (optical frame) at `eye` looking at `target`, image x level:
    for mock scenes and tests (place_container's spots.look_at)."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, np.asarray(up, float))
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
    T[:3, 3] = eye
    return T


def ray_plane(origin, direction, plane: Plane):
    """(point, s) where origin + s * direction meets the plane with s > 0, or None (parallel,
    or the plane is behind)."""
    o, d = np.asarray(origin, float), np.asarray(direction, float)
    denom = d[2] - plane.a * d[0] - plane.b * d[1]
    if abs(denom) < 1e-12:
        return None
    s = (plane.a * o[0] + plane.b * o[1] + plane.c - o[2]) / denom
    if s <= 0:
        return None
    return o + s * d, float(s)


@dataclass(frozen=True, eq=False)
class Camera:
    """A camera on S: intrinsics K (3 x 3) of the image the user sees, its pose T_S_cam (4 x 4,
    S <- optical frame) at that image's stamp, and the image's (width, height). A pixel (u, v) is
    K's: the same as boxes.project_box3d and place_container's spots.project, so all three agree
    to the pixel."""

    K: np.ndarray
    T_S_cam: np.ndarray
    size: tuple[int, int]

    def __post_init__(self):
        object.__setattr__(self, "K", np.asarray(self.K, float).reshape(3, 3))
        object.__setattr__(self, "T_S_cam", np.asarray(self.T_S_cam, float).reshape(4, 4))
        object.__setattr__(self, "size", (int(self.size[0]), int(self.size[1])))

    @property
    def eye(self) -> np.ndarray:
        return self.T_S_cam[:3, 3].copy()

    def ray(self, uv) -> tuple[np.ndarray, np.ndarray]:
        """(origin, direction) in S of the ray through pixel `uv`; the direction is per metre of
        camera depth (its optical z component is 1), so origin + z * direction is the point at
        depth z."""
        K = self.K
        u, v = float(uv[0]), float(uv[1])
        d_cam = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
        return self.eye, self.T_S_cam[:3, :3] @ d_cam

    def project(self, P) -> tuple[np.ndarray, np.ndarray]:
        """Pixels (N x 2) and camera depth (N,) of points P (N x 3) in S."""
        P = np.atleast_2d(np.asarray(P, float))
        R, t = self.T_S_cam[:3, :3], self.T_S_cam[:3, 3]
        pc = np.einsum("nk,kj->nj", P - t, R)  # R^T (P - t) per row; einsum: no BLAS FP flags
        z = pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = np.stack(
                [
                    self.K[0, 0] * pc[:, 0] / z + self.K[0, 2],
                    self.K[1, 1] * pc[:, 1] / z + self.K[1, 2],
                ],
                axis=1,
            )
        return uv, z

    def on_plane(self, uv, plane: Plane):
        """The point (3,) of the table under pixel `uv`: the pixel's ray meets the plane. None
        when the ray misses it (above the horizon)."""
        hit = ray_plane(*self.ray(uv), plane)
        return None if hit is None else hit[0]

    def depth_point(self, uv, depth: np.ndarray, *, scale=None, window: int = 2):
        """The point (3,) in S under pixel `uv` from depth ALIGNED to this image: the median of
        the valid depths in a (2 window + 1)^2 patch round it (0 and NaN are invalid). `depth`:
        uint16 mm or float m (`scale`: to metres; default 0.001 for integers, else 1), resampled
        (nearest) when its size differs from the image's. None with no valid depth there."""
        d = np.asarray(depth)
        w, h = self.size
        if d.shape[:2] != (h, w):
            d = cv2.resize(d, (w, h), interpolation=cv2.INTER_NEAREST)
        if scale is None:
            scale = 0.001 if np.issubdtype(d.dtype, np.integer) else 1.0
        x, y = int(math.floor(uv[0])), int(math.floor(uv[1]))
        patch = d[max(y - window, 0) : y + window + 1, max(x - window, 0) : x + window + 1]
        z = patch.astype(np.float64).ravel() * float(scale)
        z = z[np.isfinite(z) & (z > 0)]
        if not len(z):
            return None
        o, ray = self.ray(uv)
        return o + float(np.median(z)) * ray

    def table_axes(self, plane: Plane, xy: XY, px: float = 4.0):
        """(right, away): unit vectors in S's x-y plane along which the table point `xy` moves when
        its image point moves right, and up (away from the camera), at that point. For nudging
        the spot with the stick in the directions the user sees. None if they can't be found
        (the point is off the image's ground)."""
        p = np.array([xy[0], xy[1], float(plane.z(*xy))])
        (uv,), (z,) = self.project(p[None])
        if not z > 0:
            return None
        out = []
        for du, dv in ((px, 0.0), (0.0, -px)):
            q = self.on_plane((uv[0] + du, uv[1] + dv), plane)
            if q is None:
                return None
            d = q[:2] - p[:2]
            n = np.hypot(*d)
            if n < 1e-9:
                return None
            out.append(d / n)
        return out[0], out[1]


# ------------------------------------------------------------------ the item, what's on the table


@dataclass(frozen=True)
class Footprint:
    """The item's outline on the table: a circle of `radius` m (a cup, a round container), or a
    rectangle `size` (w, d) m turned `yaw` rad about the vertical (in S). `label` names it on the
    screen ("food container")."""

    label: str = "item"
    radius: float | None = None
    size: tuple[float, float] | None = None
    yaw: float = 0.0

    def __post_init__(self):
        if (self.radius is None) == (self.size is None):
            raise ValueError("a Footprint is a circle (radius) or a rectangle (size), not both")

    @property
    def bound_r(self) -> float:
        """The radius of the circle round it: what the clearance checks use."""
        if self.radius is not None:
            return float(self.radius)
        return 0.5 * float(math.hypot(*self.size))

    def outline_xy(self, xy: XY, n: int = 64) -> np.ndarray:
        """Its outline (N x 2) on the table round centre `xy`."""
        x, y = float(xy[0]), float(xy[1])
        if self.radius is not None:
            a = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
            return np.stack([x + self.radius * np.cos(a), y + self.radius * np.sin(a)], axis=1)
        w, d = (0.5 * float(v) for v in self.size)
        # each side sampled, so a long side stays straight when clipped near the camera
        k = max(2, n // 4)
        t = np.linspace(-1.0, 1.0, k, endpoint=False)
        local = np.concatenate(
            [
                np.stack([t * w, np.full(k, -d)], 1),
                np.stack([np.full(k, w), t * d], 1),
                np.stack([-t * w, np.full(k, d)], 1),
                np.stack([np.full(k, -w), -t * d], 1),
            ]
        )
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return local @ np.array([[c, s], [-s, c]]) + (x, y)

    def outline(self, xy: XY, plane: Plane, n: int = 64, lift: float = LIFT_M) -> np.ndarray:
        """Its outline (N x 3) in S, on the plane (lifted `lift` m)."""
        p = self.outline_xy(xy, n)
        return np.column_stack([p, plane.z(p[:, 0], p[:, 1]) + lift])


@dataclass(frozen=True)
class Obstacle:
    """Something standing on the table: its `label` (as the user says it: "plate", "cup"), its
    footprint `outline` ((x, y), ...) in S, and its `height` above the table (m; a plate 0.02).
    The height lets a tap on its side or top be told from a tap on the table behind it."""

    label: str
    outline: tuple
    height: float = 0.0

    @classmethod
    def circle(cls, label: str, xy: XY, radius: float, height: float = 0.0, n: int = 32):
        a = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
        pts = np.stack([xy[0] + radius * np.cos(a), xy[1] + radius * np.sin(a)], 1)
        return cls(label, tuple(map(tuple, pts.tolist())), float(height))

    @classmethod
    def from_box3d(cls, box, plane: Plane):
        """An object's 3D box (boxes.Box3D in S: odom3d's boxes, say) as its footprint (the
        convex hull of its corners seen from above) and its top's height above the plane."""
        from .boxes import box3d_corners

        P = box3d_corners(box.center, box.size, box.R)
        hull = cv2.convexHull(P[:, :2].astype(np.float32)).reshape(-1, 2).astype(float)
        cx, cy = float(np.mean(P[:, 0])), float(np.mean(P[:, 1]))
        top = float(P[:, 2].max() - plane.z(cx, cy))
        return cls(box.label or box.key, tuple(map(tuple, hull.tolist())), max(top, 0.0))


# ------------------------------------------------------------------ the verdict for one spot

OK = "ok"
OFF_TABLE = "off_table"
TOO_FAR = "too_far"
TOO_NEAR = "too_near"
ON_OBJECT = "on_object"
NEAR_OBJECT = "near_object"
EDGE = "edge"
REFUSED = "refused"  # the engine's own check (a plan) said no: refuse(words)
CODES = (OK, OFF_TABLE, TOO_FAR, TOO_NEAR, ON_OBJECT, NEAR_OBJECT, EDGE)  # grid codes, by index


def reason_words(code: str, obstacle: str = "") -> str:
    """The few words the feed shows for a spot (sentence case, no full stop)."""
    thing = f"the {obstacle}" if obstacle and obstacle != "something" else "something"
    return {
        OK: "Fits here",
        OFF_TABLE: "Not on the table",
        TOO_FAR: "Out of reach",
        TOO_NEAR: "Too close to the chair",
        ON_OBJECT: f"On {thing}",
        NEAR_OBJECT: f"Too close to {thing}",
        EDGE: "Too near the edge",
    }.get(code, "Can't go there")


@dataclass(frozen=True)
class Verdict:
    """Whether the item can go at (x, y) on the table (S, m; z the table there): `ok`, else
    `code` and the `obstacle` it names. `snapped`: a tap just outside where it fits moved here.
    `words`: what the feed says; `why`: the engine's own words for a REFUSED spot."""

    ok: bool
    code: str
    x: float | None = None
    y: float | None = None
    z: float | None = None
    obstacle: str = ""
    snapped: bool = False
    why: str = ""

    @property
    def xy(self) -> XY | None:
        return None if self.x is None else (self.x, self.y)

    @property
    def words(self) -> str:
        return (
            self.why
            if (self.code == REFUSED and self.why)
            else reason_words(self.code, self.obstacle)
        )


# ------------------------------------------------------------------ the map: where it can go


def _cv_points(xy, lo, cell) -> np.ndarray:
    """Points in S's x-y as continuous (col, row) = (j, i) grid coordinates for cv2 drawing,
    cell centres at integers."""
    p = (np.asarray(xy, float) - lo) / cell - 0.5
    return p[:, ::-1]


_SHIFT = 3


def _raster(poly_xy, lo, cell, shape) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    pts = np.round(_cv_points(poly_xy, lo, cell) * (1 << _SHIFT)).astype(np.int32)
    cv2.fillPoly(m, [pts], 1, cv2.LINE_8, _SHIFT)
    return m.astype(bool)


def _dist(mask: np.ndarray) -> np.ndarray:
    """For every cell, the distance (cells) to the nearest True cell of `mask` (0 on it)."""
    if not mask.any():
        return np.full(mask.shape, np.inf)
    src = np.ascontiguousarray((~mask).astype(np.uint8))
    return cv2.distanceTransform(src, cv2.DIST_L2, cv2.DIST_MASK_PRECISE).astype(np.float64)


class PlaceMap:
    """Where on the table the item's centre can go: a top-view grid over S's x-y (indexed [i, j],
    i along x, from `lo` at `cell` m) of the table (`table`, bool), with a code per cell (CODES)
    saying why not. Build it from a polygon (from_polygon) or from place_container's table_view
    grids (from_grid). `obstacles` are named; `blocked` (a bool grid: place_container's
    view.obstacles, depth above the table) is "something". Cheap to query: check() is a lookup."""

    def __init__(
        self,
        plane,
        footprint: Footprint,
        lo,
        cell: float,
        table,
        *,
        obstacles=(),
        blocked=None,
        blocked_label: str = "something",
        reach=(0.5, 1.05),
        base_xy: XY = (0.0, 0.0),
        edge_margin: float = 0.02,
        clearance: float = 0.03,
    ):
        self.plane = plane if isinstance(plane, Plane) else Plane(*plane)
        self.footprint = footprint
        self.lo, self.cell = np.asarray(lo, float).reshape(2), float(cell)
        self.table = np.asarray(table, bool)
        self.shape = self.table.shape
        self.reach = (float(reach[0]), float(reach[1]))
        self.base_xy = (float(base_xy[0]), float(base_xy[1]))
        self.edge_margin, self.clearance = float(edge_margin), float(clearance)
        nx, ny = self.shape
        self.gx, self.gy = np.meshgrid(
            self.lo[0] + (np.arange(nx) + 0.5) * cell,
            self.lo[1] + (np.arange(ny) + 0.5) * cell,
            indexing="ij",
        )

        # what stands on the table: per cell the nearest one's index and distance, the tallest top
        masks, labels, tops = [], [], []
        for ob in obstacles:
            masks.append(_raster(ob.outline, self.lo, cell, self.shape))
            labels.append(ob.label)
            tops.append(float(ob.height))
        if blocked is not None and np.asarray(blocked, bool).any():
            masks.append(np.asarray(blocked, bool))
            labels.append(blocked_label)
            tops.append(0.0)
        self.labels = tuple(labels)
        self.top = np.zeros(self.shape)  # the tallest obstacle's height over each cell
        self.which = np.full(self.shape, -1, np.int16)  # ... and its index
        on_any = np.zeros(self.shape, bool)
        if masks:
            d = np.stack([_dist(m) for m in masks])
            near = np.argmin(d, axis=0)
            dmin = np.take_along_axis(d, near[None], 0)[0]
            for k, m in enumerate(masks):
                taller = m & (self.which < 0) | m & (tops[k] > self.top)
                self.top[taller] = tops[k]
                self.which[taller] = k
                on_any |= m
            # cell centre to the obstacle's edge: half a cell nearer than to its cells' centres
            self.obstacle_d = np.where(dmin > 0, dmin * cell - 0.5 * cell, 0.0)
            self.nearest = near.astype(np.int16)
        else:
            self.obstacle_d = np.full(self.shape, np.inf)
            self.nearest = np.full(self.shape, -1, np.int16)
        self.on_object = on_any

        # the table's edge (the grid's border counts as an edge)
        pad = np.pad(self.table, 1).astype(np.uint8)
        dt = cv2.distanceTransform(pad, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
        self.edge_d = np.maximum(dt * cell - 0.5 * cell, 0.0)

        r = np.hypot(self.gx - self.base_xy[0], self.gy - self.base_xy[1])
        R = footprint.bound_r
        code = np.zeros(self.shape, np.uint8)  # least first: later ones win
        code[self.edge_d < R + edge_margin] = CODES.index(EDGE)
        code[self.obstacle_d < R + clearance] = CODES.index(NEAR_OBJECT)
        code[on_any] = CODES.index(ON_OBJECT)
        code[r < self.reach[0]] = CODES.index(TOO_NEAR)
        code[r > self.reach[1]] = CODES.index(TOO_FAR)
        code[~self.table & ~on_any] = CODES.index(OFF_TABLE)
        self.code = code
        self.free = code == CODES.index(OK)

    # ------------------------------------------------------------ builders

    @classmethod
    def from_polygon(cls, plane, footprint, table_xy, *, cell=0.01, pad=0.05, **kw) -> PlaceMap:
        """The table as a polygon ((x, y), ...) in S: a table top seen as a quad, odom3d's
        table box, a measured outline."""
        P = np.asarray(table_xy, float)
        lo = P.min(axis=0) - pad
        hi = P.max(axis=0) + pad
        shape = tuple(int(n) for n in np.ceil((hi - lo) / cell).astype(int))
        return cls(plane, footprint, lo, cell, _raster(P, lo, cell, shape), **kw)

    @classmethod
    def from_grid(cls, plane, footprint, lo, cell, table, **kw) -> PlaceMap:
        """From place_container's table_view.fuse grids: PlaceMap.from_grid(view.plane,
        footprint, view.lo, view.cell, view.table, blocked=view.obstacles, obstacles=...)."""
        return cls(plane, footprint, lo, cell, table, **kw)

    # ------------------------------------------------------------ queries

    def index(self, xy: XY):
        """The (i, j) cell of `xy`, or None off the grid."""
        i = int(math.floor((float(xy[0]) - self.lo[0]) / self.cell))
        j = int(math.floor((float(xy[1]) - self.lo[1]) / self.cell))
        if 0 <= i < self.shape[0] and 0 <= j < self.shape[1]:
            return i, j
        return None

    def centre(self, i: int, j: int) -> XY:
        return float(self.gx[i, j]), float(self.gy[i, j])

    def check(self, xy: XY, snap: float = 0.0) -> Verdict:
        """The verdict for the item's centre at `xy`. With `snap` (m), a spot where it doesn't fit
        takes the nearest cell within `snap` where it does (snapped=True)."""
        x, y = float(xy[0]), float(xy[1])
        z = float(self.plane.z(x, y))
        ij = self.index((x, y))
        if ij is None:
            return Verdict(False, OFF_TABLE, x, y, z)
        i, j = ij
        code = CODES[int(self.code[i, j])]
        if code == OK:
            return Verdict(True, OK, x, y, z)
        if snap > 0:
            r = int(math.ceil(snap / self.cell))
            i0, j0 = max(i - r, 0), max(j - r, 0)
            win = self.free[i0 : i + r + 1, j0 : j + r + 1]
            if win.any():
                ii, jj = np.nonzero(win)
                cx, cy = self.gx[ii + i0, jj + j0], self.gy[ii + i0, jj + j0]
                d = np.hypot(cx - x, cy - y)
                k = int(np.argmin(d))
                if d[k] <= snap:
                    sx, sy = float(cx[k]), float(cy[k])
                    return Verdict(True, OK, sx, sy, float(self.plane.z(sx, sy)), snapped=True)
        name = ""
        if code == ON_OBJECT and self.which[i, j] >= 0:
            name = self.labels[int(self.which[i, j])]
        elif code == NEAR_OBJECT and self.nearest[i, j] >= 0:
            name = self.labels[int(self.nearest[i, j])]
        return Verdict(False, code, x, y, z, name)

    def first_object(self, origin, direction, s_max: float, n: int = 240):
        """Where the ray origin + s direction (0 < s <= s_max) first enters something standing on
        the table (below its top): (label, point) or None."""
        s = np.linspace(s_max / n, s_max, n)
        P = np.asarray(origin, float) + s[:, None] * np.asarray(direction, float)
        h = self.plane.height(P)
        i = np.floor((P[:, 0] - self.lo[0]) / self.cell).astype(int)
        j = np.floor((P[:, 1] - self.lo[1]) / self.cell).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < self.shape[0]) & (j < self.shape[1])
        top = np.zeros(n)
        top[ok] = self.top[i[ok], j[ok]]
        hit = ok & (top > 0) & (h <= top) & (h >= -0.005)
        if not hit.any():
            return None
        k = int(np.argmax(hit))
        return self.labels[int(self.which[i[k], j[k]])], P[k]

    def tap(self, camera: Camera, uv, *, depth=None, snap: float = TAP_SNAP_M) -> Verdict:
        """The verdict for a tap at source pixel `uv` of `camera`'s image: its ray meets the
        table (Camera.on_plane), unless it meets something standing on the table first (from the
        obstacles' heights, or from `depth` aligned to the image when given): "On the cup"."""
        origin, ray = camera.ray(uv)
        hit = ray_plane(origin, ray, self.plane)
        if depth is not None:
            p = camera.depth_point(uv, depth)
            if p is not None and float(self.plane.height(p)) > ON_TOL_M:
                ij = self.index(p[:2])
                name = ""
                if ij is not None and self.obstacle_d[ij] <= 0.03 and self.nearest[ij] >= 0:
                    name = self.labels[int(self.nearest[ij])]
                return Verdict(False, ON_OBJECT, float(p[0]), float(p[1]), float(p[2]), name)
        s_max = hit[1] if hit is not None else 5.0
        first = self.first_object(origin, ray, s_max)
        if first is not None:
            name, p = first
            return Verdict(False, ON_OBJECT, float(p[0]), float(p[1]), float(p[2]), name)
        if hit is None:
            return Verdict(False, OFF_TABLE)
        return self.check(hit[0][:2], snap)

    def visible(self, camera: Camera, mask=None, n: int = 40) -> np.ndarray:
        """The cells of `mask` (default: free) whose centre is in `camera`'s image and not hidden
        behind something standing on the table (from the obstacles' heights)."""
        mask = self.free if mask is None else np.asarray(mask, bool)
        out = np.zeros(self.shape, bool)
        ii, jj = np.nonzero(mask)
        if not len(ii):
            return out
        P = np.column_stack(
            [self.gx[ii, jj], self.gy[ii, jj], self.plane.z(self.gx[ii, jj], self.gy[ii, jj])]
        )
        uv, z = camera.project(P)
        w, h = camera.size
        seen = (z > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        if (self.top > 0).any() and seen.any():
            eye = camera.eye
            t = np.linspace(0.0, 0.97, n)[1:]
            Q = P[seen]
            S = eye + t[None, :, None] * (Q[:, None, :] - eye)  # (N, n-1, 3)
            hs = S[..., 2] - self.plane.z(S[..., 0], S[..., 1])
            si = np.floor((S[..., 0] - self.lo[0]) / self.cell).astype(int)
            sj = np.floor((S[..., 1] - self.lo[1]) / self.cell).astype(int)
            ok = (si >= 0) & (sj >= 0) & (si < self.shape[0]) & (sj < self.shape[1])
            top = np.zeros(si.shape)
            top[ok] = self.top[si[ok], sj[ok]]
            hidden = (ok & (top > 0) & (hs <= top) & (hs >= -0.005)).any(axis=1)
            idx = np.flatnonzero(seen)
            seen[idx[hidden]] = False
        out[ii[seen], jj[seen]] = True
        return out

    def candidates(
        self, camera: Camera, n: int = 6, gap: float = 0.12, inset: float = 0.03, mask=None
    ) -> list:
        """Up to `n` spots for the joystick to cycle through: free cells in view (`mask`, default
        visible()) at least `inset` m inside the free area where there are any (so a nudge from
        one stays free), the first with the most room round it, each next one the farthest from
        those already chosen, none closer than `gap` m to another; sorted left to right as the
        camera sees them. [(x, y), ...]"""
        free = self.visible(camera) if mask is None else np.asarray(mask, bool)
        ii, jj = np.nonzero(free)
        if not len(ii):
            return []
        room = cv2.distanceTransform(
            np.pad(free, 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )[1:-1, 1:-1][ii, jj]
        deep = room * self.cell >= inset
        if deep.any():
            ii, jj, room = ii[deep], jj[deep], room[deep]
        xs, ys = self.gx[ii, jj], self.gy[ii, jj]
        order = [int(np.argmax(room))]
        d = np.hypot(xs - xs[order[0]], ys - ys[order[0]])
        while len(order) < n:
            k = int(np.argmax(d))
            if d[k] < gap:
                break
            order.append(k)
            d = np.minimum(d, np.hypot(xs - xs[k], ys - ys[k]))
        pts = [(float(xs[k]), float(ys[k])) for k in order]
        P = np.array([(x, y, float(self.plane.z(x, y))) for x, y in pts])
        uv, _ = camera.project(P)
        return [pts[k] for k in np.argsort(uv[:, 0], kind="stable")]

    def outline_px(self, camera: Camera, xy: XY, footprint: Footprint | None = None):
        """The footprint's outline at `xy` on `camera`'s image: float32 (N x 2) source px, the
        points behind the camera left out."""
        fp = footprint or self.footprint
        uv, z = camera.project(fp.outline(xy, self.plane))
        return uv[z > 0.02].astype(np.float32)

    def region_px(self, camera: Camera, mask, tolerance: float = 0.7) -> tuple:
        """`mask` (a grid, e.g. visible free cells) as polygons in `camera`'s source px (holes
        included): what FreeArea draws. Straight lines on the table stay straight on the image,
        so projecting the outline's corners is exact."""
        m = np.ascontiguousarray(np.asarray(mask, np.uint8))
        cs, _ = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in cs:
            if tolerance > 0 and len(c) > 8:
                c = cv2.approxPolyDP(c, tolerance, True)
            if len(c) < 3:
                continue
            ji = c.reshape(-1, 2).astype(float)  # (col j, row i): cell indices
            x = self.lo[0] + (ji[:, 1] + 0.5) * self.cell
            y = self.lo[1] + (ji[:, 0] + 0.5) * self.cell
            P = np.column_stack([x, y, self.plane.z(x, y) + LIFT_M])
            uv, z = camera.project(P)
            if (z > 0.02).all():
                out.append(uv.astype(np.float32))
        return tuple(out)


# ------------------------------------------------------------------ layers


def _dashed(canvas, pts, rgb, thickness: int, dash: int, gap: int) -> None:
    """A closed polyline (frame px) drawn dashed."""
    if len(pts) < 2:
        return
    P = np.vstack([pts, pts[:1]]).astype(np.float64)
    seg = np.hypot(*np.diff(P, axis=0).T)
    total = float(seg.sum())
    if total <= 0:
        return
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    c = canvas.c(rgb)
    period = dash + gap
    s = 0.0
    while s < total:
        a, b = s, min(s + dash, total)
        ts = np.concatenate([[a], cum[(cum > a) & (cum < b)], [b]])
        xs = np.interp(ts, cum, P[:, 0])
        ys = np.interp(ts, cum, P[:, 1])
        q = np.round(np.stack([xs, ys], 1) * (1 << _SHIFT)).astype(np.int32)
        cv2.polylines(canvas.img, [q], False, c, thickness, cv2.LINE_AA, _SHIFT)
        s += period


def _poly_frame(layout, pts) -> np.ndarray:
    sx, sy = layout.scale
    out = np.empty((len(pts), 2), np.float32)
    out[:, 0] = layout.shown[0] + (pts[:, 0] - layout.region[0]) * sx
    out[:, 1] = layout.shown[1] + (pts[:, 1] - layout.region[1]) * sy
    return out


@dataclass(frozen=True)
class _Spot:
    """A box for guides.avoid_boxes (it reads `xyxy` and `selected`)."""

    xyxy: tuple
    selected: bool = False


@dataclass(frozen=True, eq=False)
class FreeArea:
    """Where the item can go, on the image: the polygons (source px; PlaceMap.region_px) filled
    translucent blue (ROLE_ITEM: the user can choose any spot in it) with a blue edge. What is
    not free (round the plate, out of reach, near the edge) is simply not shaded."""

    polys: tuple = ()
    alpha: float = 0.4
    z: float = Z_LAYER - 2

    def draw(self, canvas, layout) -> None:
        if not self.polys:
            return
        shapes = (Shape(self.polys),)
        got = _shapes_mask(layout, shapes, "fill")
        if got:
            canvas.tint(got[0], got[1], got[2], ROLE_ITEM, self.alpha)
        got = _shapes_mask(layout, shapes, "line", canvas.px(3))
        if got:
            canvas.tint(got[0], got[1], got[2], ROLE_ITEM, 1.0)


@dataclass(frozen=True, eq=False)
class SpotDots:
    """The joystick's other spots (source px): small blue dots with a white ring, so the user
    sees where a flick goes next. The current spot is the Ghost, not a dot."""

    points: tuple = ()
    z: float = Z_LAYER - 1

    @property
    def items(self) -> tuple:
        """The dots as boxes (source px), for guides.avoid_boxes: the stick dial keeps off them."""
        return tuple(_Spot((x - 12.0, y - 12.0, x + 12.0, y + 12.0)) for x, y in self.points)

    def draw(self, canvas, layout) -> None:
        r, ring = canvas.px(10), canvas.px(3)
        for p in self.points:
            if not layout.in_image(layout.to_frame(p)):
                continue
            x, y = (int(round(v)) for v in layout.to_frame(p))
            cv2.circle(canvas.img, (x, y), r + ring, canvas.c(DARK_TEXT), -1, cv2.LINE_AA)
            cv2.circle(canvas.img, (x, y), r + ring - 1, canvas.c(ROLE_TEXT), -1, cv2.LINE_AA)
            cv2.circle(canvas.img, (x, y), r - 1, canvas.c(ROLE_ITEM), -1, cv2.LINE_AA)


CHOOSING, PLACING, PLACED = "choosing", "placing", "placed"


@dataclass(frozen=True, eq=False)
class Ghost:
    """The item's footprint at the spot, drawn in perspective (`outline`, source px).

    ok, choosing: filled and outlined yellow (ROLE_SELECTED: the one thing the user's input acts
    on) with the item's name in a yellow pill. Not ok: a dashed white outline (no fill, never
    yellow) and the reason in words in a slate pill: colour is never the only signal. With no
    outline (a tap on the cup, off the table) the reason pill sits at `at` (source px).
    placing: the yellow outline alone (no pill over the item coming down). placed: a thin white
    outline."""

    outline: np.ndarray | None = None
    ok: bool = True
    label: str = ""
    words: str = ""
    at: XY | None = None
    state: str = CHOOSING
    z: float = Z_LAYER + 1

    @property
    def items(self) -> tuple:
        """The ghost's extent as the selected box (source px), for guides.avoid_boxes: the stick
        dial keeps off the spot."""
        if self.outline is not None and len(self.outline):
            o = np.asarray(self.outline, float)
            box = (o[:, 0].min(), o[:, 1].min(), o[:, 0].max(), o[:, 1].max())
        elif self.at is not None:
            box = (self.at[0] - 20.0, self.at[1] - 20.0, self.at[0] + 20.0, self.at[1] + 20.0)
        else:
            return ()
        return (_Spot(tuple(float(v) for v in box), True),)

    def draw(self, canvas, layout) -> None:
        pts = None
        if self.outline is not None and len(self.outline) >= 3:
            pts = _poly_frame(layout, np.asarray(self.outline, np.float32))
        box = None
        if pts is not None:
            box = (float(pts[:, 0].min()), float(pts[:, 1].min()))
            box += (float(pts[:, 0].max()), float(pts[:, 1].max()))
            shape = (Shape((np.asarray(self.outline, np.float32),)),)
            if self.ok and self.state == CHOOSING:
                got = _shapes_mask(layout, shape, "fill")
                if got:
                    canvas.tint(got[0], got[1], got[2], ROLE_SELECTED, 0.4)
            if self.ok and self.state in (CHOOSING, PLACING):
                for rgb, t in ((DARK_TEXT, 8), (ROLE_SELECTED, 5)):
                    got = _shapes_mask(layout, shape, "line", canvas.px(t))
                    if got:
                        canvas.tint(got[0], got[1], got[2], rgb, 1.0 if t == 5 else 0.6)
            elif self.state == PLACED:
                got = _shapes_mask(layout, shape, "line", canvas.px(3))
                if got:
                    canvas.tint(got[0], got[1], got[2], ROLE_TEXT, 0.9)
            else:  # not ok: dashed, white on a dark edge
                _dashed(canvas, pts, DARK_TEXT, canvas.px(8), canvas.px(16), canvas.px(10))
                _dashed(canvas, pts, ROLE_TEXT, canvas.px(4), canvas.px(16), canvas.px(10))
        elif self.at is not None:
            x, y = layout.to_frame(self.at)
            box = (x - canvas.px(20), y - canvas.px(20), x + canvas.px(20), y + canvas.px(20))
        if box is None or self.state != CHOOSING:  # placing: keep the item in view
            return
        if self.ok and self.label:
            _label_pill(
                canvas,
                layout,
                box,
                self.label,
                ROLE_SELECTED,
                ROLE_TEXT_ON_ACCENT,
                TEXT_LABEL_SELECTED,
            )
        elif not self.ok and self.words:
            _label_pill(canvas, layout, box, self.words, BAND, ROLE_TEXT, TEXT_MESSAGE)


# ------------------------------------------------------------------ the example's state


@dataclass(frozen=True)
class _Mark:
    xy: XY
    t: float
    hit: bool


class PlacePicker:
    """Example 09's state for an engine loop: where the item goes, chosen by a tap or the stick.

    It starts on a suggestion (the free spot with the most room) and offers up to `n` spots for
    the stick ("spots" mode: < > step through them, left to right on the screen). A tap anywhere
    on the image checks that spot (`tap`): fits, or why not; after a tap the stick nudges it
    `nudge_m` m in the directions the user sees ("tap" mode: < > move it). clear() goes back to
    the suggestion. refuse(words) marks the current spot as refused by the engine's own check
    (the place's plan). Call tap / step / nudge / clear / refuse / set_state from the engine's
    loop and layers() / message() from the feed's overlay function (any thread)."""

    def __init__(
        self,
        place_map: PlaceMap,
        camera: Camera,
        *,
        n: int = 6,
        gap: float = 0.12,
        snap: float = TAP_SNAP_M,
        nudge_m: float = NUDGE_M,
        ripple_s: float = RIPPLE_S,
    ):
        self.map, self.camera = place_map, camera
        self.snap, self.nudge_m, self.ripple_s = float(snap), float(nudge_m), float(ripple_s)
        self.label = place_map.footprint.label
        seen = place_map.visible(camera)
        self.free_px = place_map.region_px(camera, seen)
        self.spots = place_map.candidates(camera, n=n, gap=gap, mask=seen)
        P = [(x, y, float(place_map.plane.z(x, y))) for x, y in self.spots]
        self.spots_px = tuple(map(tuple, camera.project(P)[0].tolist())) if P else ()
        self._lock = threading.Lock()
        self.mode = "spots"
        self.state = CHOOSING
        self._mark: _Mark | None = None
        self._tap_uv: XY | None = None
        self.k = self._roomiest()
        self.verdict: Verdict | None = None
        self._ghost: Ghost | None = None
        self._set(self._spot_verdict())

    def _roomiest(self):
        if not self.spots:
            return None
        seen = self.map.visible(self.camera)
        room = cv2.distanceTransform(np.pad(seen, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1]
        r = [room[self.map.index(p)] if self.map.index(p) else 0.0 for p in self.spots]
        return int(np.argmax(r))

    def _spot_verdict(self):
        return None if self.k is None else self.map.check(self.spots[self.k])

    def _set(self, v: Verdict | None, at: XY | None = None) -> None:
        """The current verdict and its ghost (projected once here, not per frame)."""
        ghost = None
        if v is not None:
            outline = None
            if v.xy is not None and v.code != ON_OBJECT:
                outline = self.map.outline_px(self.camera, v.xy)
            ghost = Ghost(outline, v.ok, self.label, v.words, at, self.state)
        with self._lock:
            self.verdict, self._ghost = v, ghost

    # ------------------------------------------------------------ inputs

    def tap(self, uv: XY, now: float, depth=None) -> Verdict:
        """A tap at source pixel `uv` (feed.to_source of the event): checks that spot."""
        v = self.map.tap(self.camera, uv, depth=depth, snap=self.snap)
        with self._lock:
            self.mode = "tap"
            self._tap_uv = (float(uv[0]), float(uv[1]))
            self._mark = _Mark(self._tap_uv, now, True)
        at = self._tap_uv if v.code in (ON_OBJECT, OFF_TABLE) else None
        self._set(v, at)
        return v

    def step(self, direction: str) -> Verdict | None:
        """A flick: in "spots" mode < > go to the previous / next spot (as steps() offers them);
        in "tap" mode any direction nudges (nudge)."""
        if self.mode == "tap":
            return self.nudge(direction)
        if self.k is None or direction not in (LEFT, RIGHT):
            return self.verdict
        k = self.k + (-1 if direction == LEFT else 1)
        if 0 <= k < len(self.spots):
            self.k = k
            self._set(self._spot_verdict())
        return self.verdict

    def nudge(self, direction: str) -> Verdict | None:
        """Move the spot `nudge_m` m on the table in a screen direction (< > ^ v: left, right, away,
        nearer). From a spot that doesn't fit too: a nudge may bring it where it does (no snap)."""
        v = self.verdict
        if v is None or v.xy is None or v.code == ON_OBJECT:
            return v
        axes = self.camera.table_axes(self.map.plane, v.xy)
        if axes is None:
            return v
        right, away = axes
        d = {RIGHT: right, LEFT: -right, UP: away, DOWN: -away}.get(direction)
        if d is None:
            return v
        x, y = v.x + self.nudge_m * d[0], v.y + self.nudge_m * d[1]
        with self._lock:
            self.mode = "tap"
        self._set(self.map.check((x, y)))
        return self.verdict

    def steps(self) -> dict:
        """The stick's steps for guides.Phase now: {direction: label}. "spots" mode: < > "spot"
        where there is a next one (an end exits, as in example 05); "tap" mode: < > "move"."""
        if self.mode == "tap":
            return {LEFT: "move", RIGHT: "move"}
        out = {}
        if self.k is not None and self.k > 0:
            out[LEFT] = "spot"
        if self.k is not None and self.k < len(self.spots) - 1:
            out[RIGHT] = "spot"
        return out

    def phase(self, button: str = "Place here"):
        """The guide's phase now (guides.Phase): waiting for `button` on the panel while the spot
        fits; else a selector whose band says what to do instead ("Place here" is not offered
        then). Either way < > step or nudge (steps()) and the other directions exit (R4)."""
        from .guides import Phase

        if self.choice is not None:
            return Phase.press(button, self.steps())
        return Phase.select(self.steps(), text=MOVE_TEXT)

    def clear(self) -> None:
        """Back to the suggestion and the stick's spots."""
        with self._lock:
            self.mode, self._mark, self._tap_uv = "spots", None, None
        self.k = self._roomiest()
        self._set(self._spot_verdict())

    def refuse(self, words: str) -> None:
        """The engine's own check refused the current spot (the place didn't plan): it shows as a
        spot that doesn't fit, with `words` ("The arm can't reach it")."""
        v = self.verdict
        if v is None:
            return
        self._set(Verdict(False, REFUSED, v.x, v.y, v.z, v.obstacle, why=words), self._at())

    def set_state(self, state: str) -> None:
        """CHOOSING, PLACING (the arm is moving: the outline stays, no fill) or PLACED."""
        with self._lock:
            self.state = state
        self._set(self.verdict, self._at())

    def _at(self):
        """Where a reason pill goes when the spot has no outline: the tap."""
        v = self.verdict
        return self._tap_uv if v is not None and (v.xy is None or v.code == ON_OBJECT) else None

    # ------------------------------------------------------------ outputs

    @property
    def choice(self) -> Verdict | None:
        """The spot to place at, when it fits."""
        v = self.verdict
        return v if v is not None and v.ok else None

    def message(self) -> str:
        """The feed's few words: what the user can do next (the info band, or the pill)."""
        v = self.verdict
        if self.state == PLACING:
            return "Placing"
        if self.state == PLACED:
            return "On the table"
        if not self.spots and (v is None or not v.ok):
            return "No free space"
        if v is None or not v.ok:
            return "Tap the shaded area"
        if self.mode == "spots" and self.k is not None:
            return f"Spot {self.k + 1} of {len(self.spots)}"
        return "Tap to move it"

    def sentence(self) -> str:
        """The panel's sentence (RunUI.send), naming the buttons."""
        v = self.verdict
        if self.state == PLACING:
            return f"Placing the {self.label}. Press Stop to stop the arm."
        if self.state == PLACED:
            return f"The {self.label} is on the table."
        if not self.spots and (v is None or not v.ok):
            return (
                "There is no free space on the table within the arm's reach. Clear a space, then "
                "press Look again."
            )
        if v is None:
            return "Tap where it goes, in the shaded area."
        if not v.ok:
            return f"{v.words}. Tap a spot in the shaded area, or press Clear for the suggestion."
        how = "the spot you chose" if self.mode == "tap" else "the suggested spot"
        return (
            f"The {self.label} goes in the outline, {how}. Press Place here, tap another spot, "
            "or move it with the joystick."
        )

    def layers(self, now: float) -> tuple:
        with self._lock:
            ghost, mark, mode, state, k = self._ghost, self._mark, self.mode, self.state, self.k
        out = []
        if state == CHOOSING:
            out.append(FreeArea(self.free_px))
            if mode == "spots":
                out.append(SpotDots(tuple(p for i, p in enumerate(self.spots_px) if i != k)))
        if ghost is not None:
            out.append(ghost)
        if mark is not None and state == CHOOSING:
            phase = (now - mark.t) / self.ripple_s
            if 0.0 <= phase < 1.0:
                out.append(TapRipple(mark.xy, phase, mark.hit))
        return tuple(out)


__all__ = [
    "CHOOSING",
    "MOVE_TEXT",
    "CODES",
    "EDGE",
    "NEAR_OBJECT",
    "NUDGE_M",
    "OFF_TABLE",
    "OK",
    "ON_OBJECT",
    "PLACED",
    "PLACING",
    "REFUSED",
    "TAP_SNAP_M",
    "TOO_FAR",
    "TOO_NEAR",
    "Camera",
    "Footprint",
    "FreeArea",
    "Ghost",
    "Obstacle",
    "PlaceMap",
    "PlacePicker",
    "Plane",
    "SpotDots",
    "Verdict",
    "look_at",
    "ray_plane",
    "reason_words",
]
