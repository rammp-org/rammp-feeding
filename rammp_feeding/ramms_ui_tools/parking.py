"""Drive to a spot: show the seated driver where to park the chair so a task starts from a good
place, while they drive it there with the joystick. The engine never drives: it guides.

The engine knows the target (an object's front face, from perception, in a fixed frame W such
as odom) and where the chair should stand relative to it (a Spot: standoff, sideways offset,
heading, and a tolerance). Each loop it passes the chair's pose (base_link in W, from TF) to a
ParkModel and gets back a Parking: what to say ("0.4 m forward", "turn a little left"), whether
the chair is parked (with hysteresis, so the success state doesn't flicker), and what is limiting
the task if the driver stops short ("Too far to reach"). Parking.apply(overlay) draws it:

    the floor zone   the goal footprint drawn on the floor in perspective on the scene camera
                     (FloorZone, from floor_zone(): projected with the camera's pose)
    the mini-map     a top-down card in a corner, the chair fixed and pointing up, the zone and
                     the object round it (MiniMap)
    the info band    the next one or two moves in words with arrows; parked: "Press Start on
                     the panel" (guides.PressBand)
    a pill           "Parked" with a tick once parked (StatusPill), or the limit's short words

Frames and conventions: W is fixed (odom: z up, the floor at z = 0, as base_link is on the
floor). A Pose2D is (x, y, yaw) on the floor. The chair's frame is base_link: x forward, y left.
Errors are measured at the footprint's centre (about the drive axle on a mid-wheel-drive chair),
so turning on the spot changes only the heading error. A Face is an object's front on the floor:
its centre and the heading of its outward normal (out of the object, into the room).

Pure: numpy and OpenCV, no ROS, no clock. ParkModel keeps the hysteresis state; call it from
one thread. The layers are frozen, picklable and pure functions of their fields, so they draw the
same in a worker process. Colours follow docs/STYLE_GUIDE.md: the zone is the one yellow thing
(what the driver is steering for, the same target in the image and on the map); the parked state
is a word and a tick (a SUCCESS mark on slate), never a colour alone.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from .canvas import Canvas
from .guides import PressBand
from .render import Z_LAYER, Z_MESSAGE, Overlay
from .style import (
    BAND,
    DARK_TEXT,
    ITEM_BLUE,
    ROLE_BACKDROP,
    ROLE_SELECTED,
    ROLE_SURFACE,
    SUCCESS,
    TEXT_LABEL,
    TEXT_LABEL_SELECTED,
    TEXT_MESSAGE,
    WHITE,
)

# ================================================================ poses on the floor


def wrap(a: float) -> float:
    """An angle in (-pi, pi]."""
    a = math.fmod(float(a) + math.pi, 2.0 * math.pi)
    if a <= 0.0:
        a += 2.0 * math.pi
    return a - math.pi


@dataclass(frozen=True)
class Pose2D:
    """A pose on the floor: (x, y) m and yaw rad (counter-clockwise from x), of a child frame in
    its parent. `a * b` is b (given in a's frame) in a's parent; `a.to(b)` is b in a's frame."""

    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0

    def __mul__(self, o: Pose2D) -> Pose2D:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return Pose2D(
            self.x + c * o.x - s * o.y, self.y + s * o.x + c * o.y, wrap(self.yaw + o.yaw)
        )

    def inverse(self) -> Pose2D:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return Pose2D(-(c * self.x + s * self.y), s * self.x - c * self.y, wrap(-self.yaw))

    def to(self, other: Pose2D) -> Pose2D:
        """`other` (a pose in the same parent) in this pose's frame."""
        return self.inverse() * other

    def points(self, xy) -> np.ndarray:
        """Points (N x 2) given in this pose's frame, in its parent."""
        p = np.asarray(xy, np.float64).reshape(-1, 2)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.column_stack(
            [self.x + c * p[:, 0] - s * p[:, 1], self.y + s * p[:, 0] + c * p[:, 1]]
        )

    def matrix(self) -> np.ndarray:
        """As a 4 x 4 transform (z up, on the floor)."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        T = np.eye(4)
        T[:2, :2] = [[c, -s], [s, c]]
        T[:2, 3] = (self.x, self.y)
        return T

    @staticmethod
    def from_matrix(T) -> Pose2D:
        """A 4 x 4 transform (base_link in odom, from TF) flattened onto the floor: its x, y and
        the heading of its x axis."""
        T = np.asarray(T, np.float64)
        return Pose2D(float(T[0, 3]), float(T[1, 3]), math.atan2(T[1, 0], T[0, 0]))


@dataclass(frozen=True)
class Footprint:
    """The chair's outline on the floor in base_link (m: x forward, y left), footrests
    included. The default is a stand-in for the Gen1.5 (base_link 0.49 m behind the drive axle,
    rammp-deployments gen_1_5/transforms/world.yaml); measure the real chair."""

    back: float = -0.10
    front: float = 1.10
    right: float = -0.34
    left: float = 0.34

    @property
    def centre(self) -> tuple[float, float]:
        return (self.back + self.front) / 2.0, (self.left + self.right) / 2.0

    def corners(self) -> np.ndarray:
        """4 x 2, counter-clockwise from above: back right, front right, front left, back left."""
        b, f, r, lf = self.back, self.front, self.right, self.left
        return np.array([[b, r], [f, r], [f, lf], [b, lf]], np.float64)


CHAIR = Footprint()


@dataclass(frozen=True)
class ParkBox:
    """A box on the floor to park the whole chair inside: `footprint` (an outline in a base_link
    frame, as a Footprint) at `goal` (that base_link's pose: in W from placement.RegionSpot.box,
    in the chair's frame in Parking.box). floor_zone(box.goal, T, K, box.footprint) draws it on a
    camera image; the mini-map draws the same box."""

    goal: Pose2D
    footprint: Footprint

    def corners(self) -> np.ndarray:
        """4 x 2 in the goal's parent frame: back right, front right, front left, back left."""
        return self.goal.points(self.footprint.corners())

    def contains(self, pose: Pose2D, footprint: Footprint, slop: float = 1e-9) -> bool:
        """Whether a chair (`footprint`, base_link at `pose`, same frame as goal) is wholly
        inside the box."""
        p = self.goal.inverse() * pose
        c = p.points(footprint.corners())
        b = self.footprint
        return bool(
            np.all(c[:, 0] >= b.back - slop)
            and np.all(c[:, 0] <= b.front + slop)
            and np.all(c[:, 1] >= b.right - slop)
            and np.all(c[:, 1] <= b.left + slop)
        )

    def moved(self, pose: Pose2D) -> ParkBox:
        """The box seen from `pose` (pose.inverse() applied: W -> that frame)."""
        return ParkBox(pose * self.goal, self.footprint)


@dataclass(frozen=True)
class Face:
    """An object's front on the floor, in W: its centre (x, y), the heading `yaw` of its outward
    normal (out of the object, toward the room), its `width` and the object's `depth` behind it
    (for the mini-map), and its name."""

    x: float
    y: float
    yaw: float
    width: float
    depth: float = 0.6
    label: str = ""

    @property
    def frame(self) -> Pose2D:
        """x out of the face, y to the left of that (seen from the object), origin the centre."""
        return Pose2D(self.x, self.y, self.yaw)

    def outline(self) -> np.ndarray:
        """The object's outline (4 x 2, in W): the face and `depth` behind it."""
        h = self.width / 2.0
        return self.frame.points([[0, -h], [0, h], [-self.depth, h], [-self.depth, -h]])

    def edge(self) -> np.ndarray:
        """The face's two ends (2 x 2, in W)."""
        h = self.width / 2.0
        return self.frame.points([[0, -h], [0, h]])

    def moved(self, pose: Pose2D) -> Face:
        """This face given in `pose`'s frame, in its parent (or, with pose.inverse(), in a frame
        `pose`: the face seen from the chair)."""
        f = pose * self.frame
        return replace(self, x=f.x, y=f.y, yaw=f.yaw)


def face_from_front(
    origin, normal, width: float, *, into: bool = True, depth: float = 0.6, label=""
):
    """A Face from a measured front plane in W (z up): its `origin` (3D, any height), its
    `normal` (into the object when `into`, as fridge_peering_mode's front dicts give it) and
    width. The normal is levelled."""
    n = np.asarray(normal, np.float64)[:2]
    if not into:
        n = -n
    if float(np.hypot(*n)) < 1e-6:
        raise ValueError("the front's normal is vertical")
    o = np.asarray(origin, np.float64)
    return Face(float(o[0]), float(o[1]), math.atan2(-n[1], -n[0]), float(width), depth, label)


def face_from_box(center, size, R, toward, *, label="") -> Face:
    """A Face from an object's 3D box in W (center, full `size` along the columns of `R`,
    z up): the box's vertical side whose outward normal points most toward `toward` (x, y: the
    chair). odom3d's boxes are in the camera's optical frame: move them to W first. Its front is
    biased toward the robot when a door is open (the door counts as the object): prefer a
    measured front (face_from_front) for anything that needs centimetres."""
    c = np.asarray(center, np.float64)
    R = np.eye(3) if R is None else np.asarray(R, np.float64).reshape(3, 3)
    half = np.asarray(size, np.float64) / 2.0
    to = np.asarray(toward, np.float64)[:2] - c[:2]
    best = None
    for i in range(3):
        a = R[:, i]
        if abs(a[2]) > 0.5:
            continue  # the vertical axis
        lv = a[:2] / max(float(np.hypot(*a[:2])), 1e-9)
        for sgn in (1.0, -1.0):
            score = float(sgn * lv @ to)
            if best is None or score > best[0]:
                best = (score, i, sgn * lv)
    if best is None:
        raise ValueError("the box has no vertical side")
    _, i, out = best
    j = next(k for k in range(3) if k != i and abs(R[2, k]) <= 0.5)
    p = c[:2] + out * half[i]
    return Face(
        float(p[0]), float(p[1]), math.atan2(out[1], out[0]), 2 * half[j], 2 * half[i], label
    )


# ================================================================ the spot


@dataclass(frozen=True)
class Tolerance:
    """How far off the spot still counts as parked: `along` (m, toward or away from the
    object), `across` (m, sideways), `yaw_deg`. Once parked, the chair stays parked until one
    error passes `exit` times its tolerance (hysteresis: no flicker at the edge)."""

    along: float = 0.10
    across: float = 0.08
    yaw_deg: float = 8.0
    exit: float = 1.5

    def ratio(self, off: Offset) -> float:
        """The largest error as a fraction of its tolerance: <= 1 is within."""
        return max(
            abs(off.ahead) / self.along,
            abs(off.left) / self.across,
            abs(math.degrees(off.yaw)) / self.yaw_deg,
        )


@dataclass(frozen=True)
class Reason:
    """What goes wrong if the chair stays off the spot one way: `short` for the feed (a state, 1
    to 4 words: "Too far to reach"), `sentence` for the panel."""

    short: str
    sentence: str


@dataclass(frozen=True)
class Reasons:
    """The task's limits, per way of being off the spot (None: nothing to say). `far`: short
    of the spot, `close`: past it, `left` / `right`: the chair to that side of it, `turned`."""

    far: Reason | None = None
    close: Reason | None = None
    left: Reason | None = None
    right: Reason | None = None
    turned: Reason | None = None


@dataclass(frozen=True)
class Spot:
    """Where the chair should stand for a task, relative to an object's Face:

    standoff     the chair's front edge (Footprint.front, the footrests) from the face, m
    left         the chair's centreline from the face's centre, m; + = the chair to the left
                 of it as the driver sees it, facing the object (a left-mounted arm reaches the
                 middle from a spot to the right: left < 0)
    heading_deg  + = the chair turned left of facing the face square"""

    standoff: float
    left: float = 0.0
    heading_deg: float = 0.0
    tolerance: Tolerance = field(default_factory=Tolerance)
    reasons: Reasons = field(default_factory=Reasons)

    def goal(self, face: Face, footprint: Footprint = CHAIR) -> Pose2D:
        """The goal: base_link's pose in W when the chair stands on this spot."""
        yaw = math.pi + math.radians(self.heading_deg)  # facing the object, in the face's frame
        c, s = math.cos(yaw), math.sin(yaw)
        fx, fy = footprint.front, footprint.centre[1]  # the front edge's middle, in base_link
        bx = self.standoff - (c * fx - s * fy)
        by = -self.left - (s * fx + c * fy)  # the driver's left is the face frame's -y
        return face.frame * Pose2D(bx, by, yaw)


@dataclass(frozen=True)
class Offset:
    """The chair off its spot, in the spot's own frame, at the footprint's centre: `ahead` m
    (+ past the spot, toward the object; - short of it), `left` m (+ the chair is left of it),
    `yaw` rad (+ turned left of the spot's heading)."""

    ahead: float
    left: float
    yaw: float

    @property
    def distance(self) -> float:
        return math.hypot(self.ahead, self.left)


def offset(pose: Pose2D, goal: Pose2D, footprint: Footprint = CHAIR) -> Offset:
    """The chair at `pose` (base_link in W) off the goal (base_link in W)."""
    ref = Pose2D(*footprint.centre)
    d = (goal * ref).to(pose * ref)
    return Offset(d.x, d.y, d.yaw)


def toward(pose: Pose2D, goal: Pose2D, footprint: Footprint = CHAIR) -> Pose2D:
    """The goal's footprint centre seen from the chair's (x forward, y left, yaw: the turn
    still to make, + left)."""
    ref = Pose2D(*footprint.centre)
    return (pose * ref).to(goal * ref)


# ================================================================ words

FORWARD, BACK, TURN_LEFT, TURN_RIGHT = "forward", "back", "turn_left", "turn_right"
LEFT, RIGHT = "left", "right"  # sides (no sideways step: a chair can't drive sideways)
_ARROW = {FORWARD: "^", BACK: "v", TURN_LEFT: "<", TURN_RIGHT: ">"}
_TURN_LEVELS = (12.0, 50.0, 135.0)  # deg: a little / plain / a quarter turn / round
_TURN_HYST = 3.0  # deg either side of a level's edge before the words change


@dataclass(frozen=True)
class Step:
    """One move toward the spot: `kind` (FORWARD, BACK, TURN_LEFT, TURN_RIGHT) and `amount` (m,
    as the words round it, or rad for a turn)."""

    kind: str
    amount: float


def metres_step(a: float) -> float:
    """The rounding for a distance of `a` m: 5 cm under 0.3 m, 10 cm under 1 m, else 0.5 m."""
    a = abs(a)
    return 0.05 if a < 0.3 else 0.1 if a < 1.0 else 0.5


def metres(a: float) -> str:
    """`a` m as the band says it: "0.15 m", "0.4 m", "1.5 m", "2 m"."""
    step = metres_step(a)
    v = max(step, round(abs(a) / step) * step)
    text = f"{v:.2f}".rstrip("0").rstrip(".")
    return f"{text} m"


def turn_level(deg: float, last: int | None = None) -> int:
    """0 a little, 1 plain, 2 a quarter turn, 3 round; `last` holds within _TURN_HYST deg."""
    d = abs(deg)
    level = sum(d >= t for t in _TURN_LEVELS)
    if last is not None and last != level:
        lo = _TURN_LEVELS[last - 1] if last > 0 else 0.0
        hi = _TURN_LEVELS[last] if last < len(_TURN_LEVELS) else math.inf
        if lo - _TURN_HYST <= d <= hi + _TURN_HYST:
            return last
    return level


def words(step: Step, level: int | None = None) -> str:
    """A step as hint words, an arrow first: "^ 0.4 m forward", "< turn a little left"."""
    a = _ARROW[step.kind]
    if step.kind == FORWARD:
        return f"{a} {metres(step.amount)} forward"
    if step.kind == BACK:
        return f"{a} {metres(step.amount)} back"
    side = "left" if step.kind == TURN_LEFT else "right"
    lv = turn_level(math.degrees(step.amount)) if level is None else level
    return (
        f"{a} turn a little {side}",
        f"{a} turn {side}",
        f"{a} quarter turn {side}",
        f"{a} turn round",
    )[lv]


def plain(hint: str) -> str:
    """Hint words without their arrows, for a sentence."""
    return " ".join(t for t in hint.split() if t not in ("^", "v", "<", ">"))


# ================================================================ the model

NO_POSE, FAR, NEAR, SETTLING, PARKED = "no_pose", "far", "near", "settling", "parked"
SPANS = (2.5, 4.0, 7.0)  # the mini-map's zoom: m from the chair's centre to the card's top


@dataclass(frozen=True)
class Parking:
    """What the guide shows now (ParkModel.update's result). `apply(overlay, zone=...)` draws it.

    state      NO_POSE, FAR (aiming for the spot), NEAR (lining up), SETTLING (inside, not yet
               still long enough), PARKED
    steps      the moves still to make, most important first (words: `hints`)
    limit      what stopping here costs, once the chair has stopped short (Reason), else None
    sentence   the panel's sentence; `say` changes only when it should be re-sent"""

    state: str
    hints: tuple[str, ...] = ()
    steps: tuple[Step, ...] = ()
    limit: Reason | None = None
    sentence: str = ""
    say: tuple = ()
    offset: Offset | None = None
    distance: float = math.inf
    goal: Pose2D | None = None  # the goal, in the chair's frame (base_link)
    face: Face | None = None  # the object's face, in the chair's frame
    footprint: Footprint = CHAIR
    span: float = SPANS[-1]
    stopped: bool = False
    label: str = ""  # the object's name
    zone: object = None  # with ParkModel(region=...): the region's placement.ZoneFix
    box: ParkBox | None = None  # with a region: the box to park inside, in the chair's frame

    @property
    def parked(self) -> bool:
        return self.state == PARKED

    def layers(
        self, zone: FloorZone | None = None, *, corner: str = "right", top: bool = True
    ) -> tuple:
        """The zone (when given), the mini-map, and the parked pill."""
        out = []
        if zone is not None:
            out.append(replace(zone, label="" if self.parked else zone.label))
        if self.goal is not None:
            avoid = () if zone is None else zone.avoid()
            out.append(
                MiniMap(
                    self.footprint,
                    self.goal,
                    self.face,
                    self.span,
                    corner,
                    avoid,
                    top,
                    box=self.box,
                )
            )
        if self.parked:
            out.append(StatusPill("Parked"))
        return tuple(out)

    def apply(
        self,
        overlay: Overlay | None = None,
        zone: FloorZone | None = None,
        *,
        button: str = "Start",
        panel_side: str = "right",
        corner: str = "right",
    ) -> Overlay:
        """`overlay` with the guide: the hints in the info band (or "Press [button] on the
        panel" once parked), the limit as the message pill, the zone, the mini-map, the parked
        pill. Compose with the control guide's chip: guide.apply(parking.apply(...))."""
        ov = overlay or Overlay()
        if self.state == NO_POSE:
            return replace(ov, hints=(), message=self.sentence.rstrip("."))
        message = self.limit.short if self.limit is not None else ov.message
        top = not (self.parked or message)
        extra = self.layers(zone, corner=corner, top=top)
        if self.parked:
            extra += (PressBand(button, panel_side),)
            return replace(ov, hints=(), message="", countdown=None, layers=ov.layers + extra)
        hints = self.hints or ("Stop here",)
        return replace(ov, hints=hints, message=message, layers=ov.layers + extra)


class _Sticky:
    """A distance as shown: it changes only once the true value is 3/4 of a rounding step away
    from it, so "0.4 m" doesn't flicker with "0.3 m" on odometry noise."""

    def __init__(self):
        self.shown = None

    def __call__(self, a: float) -> float:
        a = abs(a)
        if self.shown is None or abs(a - self.shown) > 0.75 * metres_step(self.shown):
            step = metres_step(a)
            self.shown = max(step, round(a / step) * step)
        return self.shown


class ParkModel:
    """The driver's guide to a Spot by an object's Face: call update(pose, t) every loop with
    the chair's pose (base_link in W, None when TF has none) and monotonic seconds; it returns
    the Parking to draw and say. It never commands the chair.

    The words, for a chair that drives forward and back and turns on the spot, never sideways:
      - still to go: aim along the spot's centreline, at a point `lead` m ahead of the chair
        (between lead_min and lead_max, half the distance left), never past the spot. A chair
        within half the sideways tolerance of the centreline aims straight down it. Turn toward
        the aim point first when it is more than `aim_deg` off ("> turn right", "^ 2 m
        forward"), else drive, steering a little when it is more than half that off.
      - too far sideways to fix in the distance left (under `back_ratio` times the sideways
        error, a way in steeper than 45 deg): square up to the object (turn on the spot until
        within half the heading tolerance), back up straight until there is `room_ratio` times
        it (27 deg), then come in again ("v 0.4 m back"). Backing up while still turned would
        undo what the way in gained sideways.
      - past the spot: back up. In place but turned: turn on the spot.
    Errors are at the footprint's centre, where a mid-wheel-drive chair turns, so turning on the
    spot never undoes the position.

    Hysteresis, so nothing flickers:
      - PARKED once every error is within the tolerance for `settle_s`; left only when one error
        passes tolerance.exit times its tolerance.
      - FAR becomes NEAR within `approach_m` (the sentence and when the limit may show), and
        goes back past approach_m + `approach_hyst`.
      - the turn-first advice starts past aim_deg (half that when NEAR) and stops under 0.6 of
        it, the steer-a-little advice past half of it and stops under 0.3 of it; backing up, once
        advised, goes on until there is room_ratio times the sideways error.
      - distances in the words change only 3/4 of a rounding step away from what they say;
        turn words hold 3 deg past their level's edge.
      - the limit shows once the chair has been still `stop_s` short of the spot (still: under
        3 cm/s and 3 deg/s), and goes when it moves again (over twice that).

    With `region` (placement.RegionSpot: where the task's data says it works) instead of a fixed
    spot: `spot` may be None; each update the goal is the region's target (the nearest robust
    point from where the chair is, or where it is once inside), the words' tolerance is the
    region's slack there, and parked means inside the region (its own hysteresis, then
    `settle_s`). Outside it, a move is always said, even one within the tolerance."""

    def __init__(
        self,
        spot: Spot | None,
        face: Face,
        footprint: Footprint = CHAIR,
        *,
        region=None,
        task: str = "start",
        settle_s: float = 0.4,
        stop_s: float = 1.0,
        approach_m: float = 0.6,
        approach_hyst: float = 0.2,
        aim_deg: float = 20.0,
        lead_min: float = 0.3,
        lead_max: float = 0.8,
        back_ratio: float = 1.0,
        room_ratio: float = 2.0,
        spans: Sequence[float] = SPANS,
    ):
        if spot is None and region is None:
            raise ValueError("ParkModel needs a spot or a region")
        self.spot, self.face, self.footprint = spot, face, footprint
        self.region = region
        self.goal = spot.goal(face, footprint) if region is None else region.default_goal(face)
        self._tol = spot.tolerance if spot is not None else Tolerance()
        self.task = task
        self.settle_s, self.stop_s = float(settle_s), float(stop_s)
        self.approach_m, self.approach_hyst = float(approach_m), float(approach_hyst)
        self.aim = math.radians(aim_deg)
        self.lead_min, self.lead_max = float(lead_min), float(lead_max)
        self.back_ratio, self.room_ratio = float(back_ratio), float(room_ratio)
        self.spans = tuple(sorted(spans))
        self.reset()

    def reset(self) -> None:
        self._near = False
        self._parked = False
        self._inside_since = None
        self._aiming = False
        self._steer = False
        self._squaring = False
        self._backing = None  # the side to come in again on ("left" / "right") while backing up
        self._sticky = {}
        self._levels = {}
        self._last = None  # (ref pose, t)
        self._speed = (0.0, 0.0)  # m/s, rad/s, smoothed
        self._still_since = None
        self._moving = True
        self._span = self.spans[-1]

    # ------------------------------------------------------------ the parts

    def _motion(self, pose: Pose2D, t: float) -> bool:
        """Whether the chair has been still for stop_s (speeds smoothed over ~0.3 s)."""
        ref = pose * Pose2D(*self.footprint.centre)
        if self._last is not None:
            p0, t0 = self._last
            dt = t - t0
            if dt > 1e-3:
                v = math.hypot(ref.x - p0.x, ref.y - p0.y) / dt
                w = abs(wrap(ref.yaw - p0.yaw)) / dt
                k = min(1.0, dt / 0.3)
                sv, sw = self._speed
                self._speed = (sv + k * (v - sv), sw + k * (w - sw))
        self._last = (ref, t)
        v, w = self._speed
        if self._moving:
            if v < 0.03 and w < math.radians(3.0):
                self._moving, self._still_since = False, t
        elif v > 0.06 or w > math.radians(6.0):
            self._moving, self._still_since = True, None
        return not self._moving and t - self._still_since >= self.stop_s

    def _amount(self, key: str, a: float) -> float:
        return self._sticky.setdefault(key, _Sticky())(a)

    def _turn(self, rad: float) -> Step:
        kind = TURN_LEFT if rad > 0 else TURN_RIGHT
        self._levels["turn"] = turn_level(math.degrees(rad), self._levels.get("turn"))
        return Step(kind, abs(rad))

    def _steps(self, pose: Pose2D, off: Offset) -> list[Step]:
        """The moves still to make, most important first (see the class's docstring)."""
        tol = self._tol
        short, side = -off.ahead, off.left  # m still to go; m the chair is left of the spot
        # too far sideways for the distance left: back up, then come in again
        room = self.room_ratio * abs(side) + 0.05  # what backing up makes
        if abs(side) <= tol.across:
            self._backing = None
        elif self._backing is not None:
            self._backing = self._backing if short < room else None
        elif short < self.back_ratio * abs(side):
            self._backing = RIGHT if side > 0 else LEFT
        if self._backing is not None:  # square up first: backing turned undoes the way in
            self._aiming = False
            back = Step(BACK, self._amount("back", room - short))
            yaw = abs(math.degrees(off.yaw))
            self._squaring = yaw > (0.5 if self._squaring else 1.5) * tol.yaw_deg
            if self._squaring:
                return [self._turn(-off.yaw), back]
            return [back]
        self._squaring = False
        # still to go: aim down the centreline
        if short > tol.along or abs(side) > tol.across:
            lead = min(self.lead_max, max(self.lead_min, 0.5 * off.distance))
            band = 0.5 * tol.across  # within it, aim straight down the line
            target = max(-band, min(band, side))  # the nearest point of the band
            ref = Pose2D(*self.footprint.centre)
            aim_at = self.goal * ref * Pose2D(min(off.ahead + lead, 0.0), target, 0.0)
            a = (pose * ref).to(aim_at)
            bearing = math.atan2(a.y, a.x)
            if abs(bearing) > math.radians(110.0):  # the spot is behind: back up to it
                return [Step(BACK, self._amount("along", off.distance))]
            aim = self.aim * (0.5 if self._near else 1.0)  # close in, drift costs more
            self._aiming = abs(bearing) > (0.6 if self._aiming else 1.0) * aim
            fwd = Step(FORWARD, self._amount("along", off.distance))
            if self._aiming:
                return [self._turn(bearing), fwd]
            self._steer = abs(bearing) > (0.3 if self._steer else 0.5) * aim
            if self._steer:
                return [fwd, self._turn(bearing)]
            return [fwd]
        self._aiming = False
        if off.ahead > tol.along:  # past it
            return [Step(BACK, self._amount("along", off.ahead))]
        if abs(math.degrees(off.yaw)) > tol.yaw_deg:  # in place, turned: turn on the spot
            return [self._turn(-off.yaw)]
        return []

    def _span_for(self, goal_c: Pose2D, face_c: Face, box: ParkBox | None = None) -> float:
        """The smallest zoom showing the goal's footprint (or the box) and the face, held until
        the next smaller one fits with a tenth to spare."""
        fp = self.footprint
        goal_pts = goal_c.points(fp.corners()) if box is None else box.corners()
        pts = np.vstack([goal_pts, face_c.edge()])
        cx, cy = fp.centre
        need = float(np.max(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy))) + 0.45  # its name too
        if need > self._span:  # out at once
            self._span = next((s for s in self.spans if s >= need), self.spans[-1])
        else:  # in only with room to spare
            self._span = min([s for s in self.spans if need <= 0.9 * s] + [self._span])
        return self._span

    def _limit(self, off: Offset) -> Reason | None:
        if self.spot is None:
            return None
        r, tol = self.spot.reasons, self._tol
        ways = [
            (-off.ahead / tol.along, r.far),
            (off.ahead / tol.along, r.close),
            (off.left / tol.across, r.left),
            (-off.left / tol.across, r.right),
            (abs(math.degrees(off.yaw)) / tol.yaw_deg, r.turned),
        ]
        for ratio, reason in sorted(ways, key=lambda w: -w[0]):
            if ratio > 1.0 and reason is not None:
                return reason
        return None

    # ------------------------------------------------------------ update

    def update(self, pose: Pose2D | None, t: float) -> Parking:
        label = self.face.label
        if pose is None:
            self._last = None
            return Parking(
                NO_POSE,
                sentence="Waiting for the chair's position.",
                say=(NO_POSE,),
                footprint=self.footprint,
                label=label,
            )
        fix = None
        if self.region is not None:
            fix = self.region.fix(pose, self.face)
            self.goal, self._tol = fix.goal, fix.tolerance
        off = offset(pose, self.goal, self.footprint)
        dist = off.distance
        tol = self._tol
        ratio = tol.ratio(off)
        if fix is not None:  # the region decides, with its own hysteresis
            ratio = 0.0 if fix.inside else math.inf
        still = self._motion(pose, t)

        # parked, with hysteresis
        if self._parked:
            self._parked = ratio <= tol.exit
            self._inside_since = None if not self._parked else self._inside_since
        if not self._parked:
            if ratio <= 1.0:
                self._inside_since = t if self._inside_since is None else self._inside_since
                self._parked = t - self._inside_since >= self.settle_s
            else:
                self._inside_since = None

        # far or near, with hysteresis
        reach = self.approach_m + (self.approach_hyst if self._near else 0.0)
        self._near = dist <= reach

        if self._parked:
            state, steps = PARKED, []
        elif ratio <= 1.0:
            state, steps = SETTLING, []
        else:
            state, steps = (NEAR if self._near else FAR), self._steps(pose, off)
            if not steps and fix is not None:  # outside, yet within the words' tolerance
                steps = [self._nudge(off)]
        if not steps:
            self._aiming, self._steer, self._backing = False, False, None
        hints = tuple(words(s, self._levels.get("turn")) for s in steps[:2])
        limit = None
        if state in (NEAR, FAR) and still and self._near:
            limit = self._limit(off)

        inv = pose.inverse()
        face_c = self.face.moved(inv)
        goal_c = inv * self.goal
        box_c = None
        if fix is not None and getattr(fix, "box", None) is not None:
            box_c = fix.box.moved(inv)
        sentence, say = self._sentence(state, limit, steps)
        return Parking(
            state,
            hints,
            tuple(steps),
            limit,
            sentence,
            say,
            off,
            dist,
            goal_c,
            face_c,
            self.footprint,
            self._span_for(goal_c, face_c, box_c),
            still,
            label,
            fix,
            box_c,
        )

    def _nudge(self, off: Offset) -> Step:
        """The one move that matters most when the region says out but every error is within the
        words' tolerance: the largest error as a fraction of its tolerance."""
        tol = self._tol
        a = abs(off.ahead) / tol.along
        w = abs(math.degrees(off.yaw)) / tol.yaw_deg
        if w > a:
            return self._turn(-off.yaw)
        return Step(BACK if off.ahead > 0 else FORWARD, self._amount("along", abs(off.ahead)))

    def _sentence(self, state, limit, steps) -> tuple[str, tuple]:
        """The panel's sentence and its key: send it again only when the key changes. It follows
        the state, not every move: the band under the camera has the moves, live."""
        name = self.face.label or "the target"
        if state == PARKED:
            return f"Parked. Press Start to {self.task}.", (PARKED,)
        if state == SETTLING:
            return "Stop here.", (SETTLING,)
        if self._backing is not None:
            again = f"Back up, then come in again further {self._backing}."
            if limit is not None:
                return f"{limit.sentence} {again}", (state, limit, self._backing)
            return f"Nearly there. {again}", (NEAR, self._backing)
        if limit is not None:
            move = _SAY[steps[0].kind] if steps else "line up"
            return f"{limit.sentence} {move.capitalize()}.", (state, limit)
        if state == FAR:
            return f"Drive to the yellow spot in front of the {name}.", (FAR,)
        return f"Nearly there. Line up with the yellow spot in front of the {name}.", (NEAR,)


_SAY = {
    FORWARD: "drive forward",
    BACK: "back up",
    TURN_LEFT: "turn left",
    TURN_RIGHT: "turn right",
}


# ================================================================ the camera

# The optical frame (x right, y down, z forward) in a body frame (x forward, y left, z up): the
# fixed rotation between e.g. scene_camera and scene_camera_color_optical_frame.
R_BODY_OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def optical(T_base_body) -> np.ndarray:
    """A camera's x-forward body frame (in base_link) turned into its optical frame."""
    T = np.array(T_base_body, np.float64)
    T[:3, :3] = T[:3, :3] @ R_BODY_OPTICAL
    return T


def camera_from_world(pose: Pose2D, T_base_cam) -> np.ndarray:
    """T_cam_W: points in W to the camera's optical frame, for the chair at `pose` (base_link in
    W) and the camera's optical frame at T_base_cam (4 x 4, in base_link). On the robot, look up
    odom -> the optical frame at the image's stamp instead: it is the same thing, timed right."""
    return np.linalg.inv(pose.matrix() @ np.asarray(T_base_cam, np.float64))


def project_polygon(P_W, T_cam_W, K, *, min_z: float = 0.1) -> np.ndarray | None:
    """A planar polygon (N x 3, in W) on the image (M x 2 px), cut where it crosses the plane
    min_z m in front of the camera (Sutherland-Hodgman), so a zone that runs under the camera
    keeps its visible part. None when it is wholly behind. Not clipped to the image."""
    T = np.asarray(T_cam_W, np.float64)
    P = np.asarray(P_W, np.float64).reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]
    out = []
    n = len(P)
    for i in range(n):
        p, q = P[i], P[(i + 1) % n]
        pin, qin = p[2] >= min_z, q[2] >= min_z
        if pin:
            out.append(p)
        if pin != qin:
            s = (min_z - p[2]) / (q[2] - p[2])
            out.append(p + s * (q - p))
    if len(out) < 2:
        return None
    C = np.array(out)
    K = np.asarray(K, np.float64).reshape(3, 3)
    return np.column_stack(
        [K[0, 0] * C[:, 0] / C[:, 2] + K[0, 2], K[1, 1] * C[:, 1] / C[:, 2] + K[1, 2]]
    )


def project_floor(xy, T_cam_W, K, *, min_z: float = 0.1) -> np.ndarray | None:
    """A polygon on the floor (N x 2, in W, z = 0) on the image; see project_polygon."""
    p = np.asarray(xy, np.float64).reshape(-1, 2)
    return project_polygon(np.column_stack([p, np.zeros(len(p))]), T_cam_W, K, min_z=min_z)


def _pts(a) -> tuple:
    return tuple((round(float(u), 2), round(float(v), 2)) for u, v in a)


def floor_zone(
    goal: Pose2D,
    T_cam_W,
    K,
    footprint: Footprint = CHAIR,
    *,
    label: str = "park here",
    min_z: float = 0.1,
) -> FloorZone:
    """The goal's footprint and its front edge (where the footrests stop) on the image of a
    camera at T_cam_W with intrinsics K (of the image drawn on: boxes.scale_K when it is resized
    from its camera_info). Empty when it is behind the camera."""
    corners = goal.points(footprint.corners())
    outline = project_floor(corners, T_cam_W, K, min_z=min_z)
    front = project_floor(corners[1:3], T_cam_W, K, min_z=min_z)
    return FloorZone(
        () if outline is None or len(outline) < 3 else _pts(outline),
        () if front is None or len(front) < 2 else _pts(front[:2]),
        label,
    )


# ================================================================ layers

Z_ZONE = Z_LAYER - 1  # on the floor: under boxes' layers and the map
Z_MAP = Z_LAYER + 1
MAP_PX = 236  # the mini-map card's side, px at 720
MAP_CHAIR_AT = 0.78  # the chair's centre, down the card from its top
MAP_TOLERANCE = 0.1  # it leaves its corner only for one hiding this much less (of its area)


def _roi_draw(canvas, rect, fn) -> None:
    """Draw with fn(img, ox, oy) on a copy of `rect` of the frame, then put back only that
    rectangle: whatever fn draws is clipped to it (cv2 can't draw on a non-contiguous view)."""
    x0, y0, x1, y1 = (int(round(v)) for v in rect)
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, canvas.w), min(y1, canvas.h)
    if x1 <= x0 or y1 <= y0:
        return
    roi = np.ascontiguousarray(canvas.img[y0:y1, x0:x1])
    fn(roi, x0, y0)
    canvas.img[y0:y1, x0:x1] = roi


def _ipts(pts, ox=0.0, oy=0.0, shift=4) -> np.ndarray:
    k = 1 << shift
    a = (np.asarray(pts, np.float64) - (ox, oy)) * k
    return np.round(a).astype(np.int32).reshape(-1, 1, 2)


@dataclass(frozen=True)
class FloorZone:
    """The parking zone on the camera image: the goal footprint's `outline` and its `front`
    edge (source px; floor_zone() makes them), a translucent yellow floor patch with a yellow
    outline on a dark edge, the front edge drawn thicker (the stop line), and `label` in the
    selected item's pill ("park here"). Clipped to the shown image; nothing when off it."""

    outline: tuple = ()
    front: tuple = ()
    label: str = "park here"
    z: float = Z_ZONE

    def avoid(self) -> tuple:
        """The zone's bounding box as (x0, y0, x1, y1, weight), source px: what the map avoids."""
        if not self.outline:
            return ()
        a = np.array(self.outline)
        return ((*a.min(axis=0).tolist(), *a.max(axis=0).tolist(), 1.0),)

    def draw(self, canvas, layout) -> None:
        if not self.outline:
            return
        F = np.array([layout.to_frame(p) for p in self.outline])
        t = canvas.px(4)
        sx0, sy0, sx1, sy1 = layout.shown

        def paint(roi, ox, oy):
            poly = _ipts(F, ox, oy)
            mask = np.zeros(roi.shape[:2], np.uint8)
            cv2.fillPoly(mask, [poly], 255, cv2.LINE_AA, shift=4)
            Canvas(roi, canvas.bgr).tint(mask, 0, 0, ROLE_SELECTED, 0.28)
            dark, yellow = canvas.c(DARK_TEXT), canvas.c(ROLE_SELECTED)
            cv2.polylines(roi, [poly], True, dark, t + canvas.px(4), cv2.LINE_AA, shift=4)
            cv2.polylines(roi, [poly], True, yellow, t, cv2.LINE_AA, shift=4)
            if self.front:
                fr = _ipts([layout.to_frame(p) for p in self.front], ox, oy)
                cv2.polylines(roi, [fr], False, dark, 2 * t + canvas.px(4), cv2.LINE_AA, shift=4)
                cv2.polylines(roi, [fr], False, yellow, 2 * t, cv2.LINE_AA, shift=4)

        pad = 2 * t + canvas.px(8)  # the stop line's half width and its edge
        lo, hi = F.min(axis=0) - pad, F.max(axis=0) + pad
        rect = (max(lo[0], sx0), max(lo[1], sy0), min(hi[0], sx1), min(hi[1], sy1))
        _roi_draw(canvas, rect, paint)  # only round the zone: tinting the whole image costs ms
        if not self.label:
            return
        inside = F[(F[:, 0] >= sx0) & (F[:, 0] < sx1) & (F[:, 1] >= sy0) & (F[:, 1] < sy1)]
        if len(inside) == 0:
            return
        cx, cy = F.mean(axis=0)
        px = canvas.px(TEXT_LABEL_SELECTED)
        tw, th = canvas.text_size(self.label, px)
        pw, ph = tw + 2 * canvas.px(14), th + 2 * canvas.px(5)
        x = min(max(cx - pw / 2, sx0 + canvas.px(8)), sx1 - pw - canvas.px(8))
        y = min(max(cy - ph / 2, sy0 + canvas.px(8)), sy1 - ph - canvas.px(8))
        canvas.pill(self.label, x, y, px, ROLE_SELECTED, DARK_TEXT)


def _tick(img, cx, cy, size, colour, t) -> None:
    s = size / 2.0
    pts = np.array(
        [[cx - 0.8 * s, cy], [cx - 0.25 * s, cy + 0.55 * s], [cx + 0.8 * s, cy - 0.6 * s]]
    )
    cv2.polylines(img, [_ipts(pts)], False, colour, t, cv2.LINE_AA, shift=4)


@dataclass(frozen=True)
class StatusPill:
    """A state at the top of the image: a slate pill with a SUCCESS tick and white words
    ("Parked"): the word says it, the tick shows it, the colour only agrees."""

    text: str
    z: float = Z_MESSAGE

    def draw(self, canvas, layout) -> None:
        x0, y0, x1, _ = layout.shown
        px = canvas.px(TEXT_MESSAGE)
        tw, th = canvas.text_size(self.text, px)
        icon, gap, padx, pady = canvas.px(30), canvas.px(12), canvas.px(22), canvas.px(10)
        pw, ph = padx + icon + gap + tw + padx, th + 2 * pady
        x = (x0 + x1 - pw) / 2.0
        y = y0 + canvas.px(16)
        canvas.round_rect(x, y, x + pw, y + ph, ph // 2, ROLE_SURFACE)
        _tick(canvas.img, x + padx + icon / 2, y + ph / 2, icon, canvas.c(SUCCESS), canvas.px(6))
        canvas.text(self.text, x + padx + icon + gap, y + pady, px, WHITE)


@dataclass(frozen=True)
class MiniMap:
    """A top-down map on a card in a corner of the image: the chair (white outline, a chevron at
    its front) fixed near the bottom, pointing up, as the joystick drives it; the goal footprint
    in yellow with its front edge thicker; the object (slate, white outline, its face thicker)
    and its name in a blue pill. `goal` and `face` are in the chair's frame (Parking has them);
    `span` m fit between the chair's centre and the card's top.

    The card takes the bottom `corner` unless another hides clearly less of `avoid`
    ((x0, y0, x1, y1, weight) source px: the floor zone), then the top corners when `top`.
    With `box` (a ParkBox in the chair's frame) the yellow target is that box, not the goal's
    footprint: the same box as on the floor."""

    footprint: Footprint
    goal: Pose2D
    face: Face | None
    span: float = SPANS[-1]
    corner: str = "right"
    avoid: tuple = ()
    top: bool = True
    z: float = Z_MAP
    box: ParkBox | None = None

    def place(self, canvas, layout) -> tuple[int, int] | None:
        S = canvas.px(MAP_PX)
        ax0, ay0, ax1, ay1 = layout.area
        m = canvas.px(12)
        if ax1 - ax0 < S + 2 * m or ay1 - ay0 < S + 2 * m:
            return None
        near = ax1 - m - S if self.corner == "right" else ax0 + m
        far = ax0 + m if self.corner == "right" else ax1 - m - S
        spots = [(near, ay1 - m - S), (far, ay1 - m - S)]
        if self.top:
            spots += [(near, ay0 + m), (far, ay0 + m)]
        rects = []
        for x0, y0, x1, y1, w in self.avoid:
            fx0, fy0, fx1, fy1 = layout.box_to_frame((x0, y0, x1, y1))
            rects.append((min(fx0, fx1), min(fy0, fy1), max(fx0, fx1), max(fy0, fy1), w))

        def cost(spot):
            x, y = spot
            total = 0.0
            for x0, y0, x1, y1, w in rects:
                ox = min(x + S, x1) - max(x, x0)
                oy = min(y + S, y1) - max(y, y0)
                if ox > 0 and oy > 0:
                    total += w * ox * oy
            return total

        costs = [cost(p) for p in spots]
        best = min(costs) + MAP_TOLERANCE * S * S
        return next(p for p, c in zip(spots, costs, strict=True) if c <= best)

    def draw(self, canvas, layout) -> None:
        spot = self.place(canvas, layout)
        if spot is None:
            return
        S = canvas.px(MAP_PX)
        x0, y0 = spot
        r = canvas.px(18)
        canvas.round_rect(x0, y0, x0 + S, y0 + S, r, ROLE_BACKDROP)
        fp = self.footprint
        cx, cy = fp.centre
        ux, uy = x0 + S / 2.0, y0 + MAP_CHAIR_AT * S  # the chair's centre on the card
        k = (MAP_CHAIR_AT * S - canvas.px(10)) / max(self.span, 0.1)  # px per m

        def to_card(xy):  # chair frame (x forward, y left) -> frame px
            p = np.asarray(xy, np.float64).reshape(-1, 2)
            return np.column_stack([ux - (p[:, 1] - cy) * k, uy - (p[:, 0] - cx) * k])

        mask = np.zeros((S, S), np.uint8)
        cv2.rectangle(mask, (r, 0), (S - 1 - r, S - 1), 255, -1)
        cv2.rectangle(mask, (0, r), (S - 1, S - 1 - r), 255, -1)
        for qx, qy in ((r, r), (S - 1 - r, r), (r, S - 1 - r), (S - 1 - r, S - 1 - r)):
            cv2.circle(mask, (qx, qy), r, 255, -1)
        lw, thick = canvas.px(3), canvas.px(5)
        label_at = None

        def paint(roi, ox, oy):
            nonlocal label_at
            before = roi.copy()
            white, yellow = canvas.c(WHITE), canvas.c(ROLE_SELECTED)
            if self.face is not None:
                body = _ipts(to_card(self.face.outline()), ox, oy)
                cv2.fillPoly(roi, [body], canvas.c(BAND), cv2.LINE_AA, shift=4)
                cv2.polylines(roi, [body], True, white, max(1, canvas.px(2)), cv2.LINE_AA, shift=4)
                edge = _ipts(to_card(self.face.edge()), ox, oy)
                cv2.polylines(roi, [edge], False, white, thick, cv2.LINE_AA, shift=4)
                o = to_card(self.face.outline())  # the name goes past the object's far side
                label_at = (o[:, 0].mean(), o[:, 1].min())
            g = to_card(
                self.box.corners() if self.box is not None else self.goal.points(fp.corners())
            )
            gm = np.zeros(roi.shape[:2], np.uint8)
            cv2.fillPoly(gm, [_ipts(g, ox, oy)], 255, cv2.LINE_AA, shift=4)
            Canvas(roi, canvas.bgr).tint(gm, 0, 0, ROLE_SELECTED, 0.22)
            cv2.polylines(roi, [_ipts(g, ox, oy)], True, yellow, lw, cv2.LINE_AA, shift=4)
            cv2.polylines(roi, [_ipts(g[1:3], ox, oy)], False, yellow, thick, cv2.LINE_AA, shift=4)
            c = to_card(fp.corners())
            cv2.polylines(roi, [_ipts(c, ox, oy)], True, white, lw, cv2.LINE_AA, shift=4)
            w = (fp.left - fp.right) * 0.3
            chev = to_card(
                [[fp.front - 0.05, cy - w], [fp.front + 0.12, cy], [fp.front - 0.05, cy + w]]
            )
            cv2.fillConvexPoly(roi, _ipts(chev, ox, oy), white, cv2.LINE_AA, shift=4)
            keep = mask.astype(bool)
            roi[~keep] = before[~keep]

        _roi_draw(canvas, (x0, y0, x0 + S, y0 + S), paint)
        canvas.round_rect(x0, y0, x0 + S, y0 + S, r, ROLE_SURFACE, canvas.px(3))
        if self.face is not None and self.face.label and label_at is not None:
            px = canvas.px(TEXT_LABEL)
            tw, th = canvas.text_size(self.face.label, px)
            pw, ph = tw + 2 * canvas.px(14), th + 2 * canvas.px(5)
            pad = canvas.px(8)
            lx = min(max(label_at[0] - pw / 2, x0 + pad), x0 + S - pw - pad)
            ly = min(max(label_at[1] - ph - pad, y0 + pad), y0 + S - ph - pad)
            canvas.pill(self.face.label, lx, ly, px, ITEM_BLUE, WHITE)


__all__ = [
    "BACK",
    "CHAIR",
    "FAR",
    "FORWARD",
    "Face",
    "FloorZone",
    "Footprint",
    "LEFT",
    "MiniMap",
    "NEAR",
    "NO_POSE",
    "Offset",
    "PARKED",
    "ParkBox",
    "ParkModel",
    "Parking",
    "Pose2D",
    "RIGHT",
    "R_BODY_OPTICAL",
    "Reason",
    "Reasons",
    "SETTLING",
    "SPANS",
    "Spot",
    "StatusPill",
    "Step",
    "TURN_LEFT",
    "TURN_RIGHT",
    "Tolerance",
    "camera_from_world",
    "face_from_box",
    "face_from_front",
    "floor_zone",
    "metres",
    "offset",
    "optical",
    "plain",
    "project_floor",
    "project_polygon",
    "toward",
    "turn_level",
    "words",
    "wrap",
]
