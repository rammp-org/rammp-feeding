"""The fork on its stand (utensil.pick): it hangs tines down, a block on its handle with a rectangular opening on top.
The fingers go into the opening closed and open there, holding the block from inside; lifting it lifts the fork off
the stand. The gripper is commanded here and nowhere else. Two kinds of holder (utensil.pick.holder): side -- the fork
leaves and comes back through an open side, its seat kept against a taped strip on the stand; top -- straight up out of
it and straight back down into the same opening.

The pick (rammp pick-fork), from feeding_start with the gripper empty, step by step (--stop-after / --start-at):
  look      the fingers closed; a planned path to fork_look (the wrist camera over the stand, pointing down)
  hover     the opening found (find); the fingers pointing straight down, the axis they open along
            (fingers_open_along_tool) along the opening's long side (refused past max_turn_deg from fork_look's; of the
            two ways round, the one whose way in keeps the joints furthest from their limits); a planned path to that
            pose above_m over the rim, the way in and up checked from the arm shape it ends in (min_room_deg)
  in        straight down into the opening, insert_m under the rim
  hold      the fingers opened: where the arm node serves their position, refused unless the opening's end walls stopped
            them lock_margin short of open (else not in it: closed again)
  lift      straight up lift_m, the block off its seat
  out       a side holder: straight out through its open side (slide_m, the way open_side points), then fork_look again,
            the empty stand's strip found (strip) and the seat kept in its frame, with where the fork hangs in the
            camera's frame (fork_px). Both: the fingers' firm hold for the meal (hold_force). Then a planned path home
The put-back (rammp put-fork), holding the fork:
  back      the fingers soft again. A top holder: a planned path back to the joints the lift ended at. A side holder: a
            planned path to fork_look, the strip found and the seat placed from it (refused when the stand moved more
            than max_stand_move_m or turned more than max_stand_turn_deg, or the fork hangs more than grip_shift_tol_m
            from where it hung at the pick), a planned path beside the open side, straight in through it
  lower     straight down onto the seat (the guard's stop within seat_tol_m of its depth: seated, the holder taking the
            fork's weight)
  release   the fingers closed: refused unless they moved lock_margin from where the walls held them
  up        straight up out of the opening, above_m over the rim. Then a planned path home
recover   after a stop with the fingers in the opening: straight up out of it (holding the fork: to where the lift ends;
          empty: above_m over the rim) -- the first thing a pick or put-back from its first step does

find      from fork_look: one colour frame and a depth median from frames after the arm stopped; SAM3 on
          utensil.pick.prompts (the opening, whatever colour the block is); for the best-scored mask, the rim -- the
          block's top: the median height of the depth points in a ring just outside the mask (rim_ring_px), those within
          inlier_m of it -- or, where the depth cannot read the block, the height that gives the mask the opening's
          ruler size (opening_m); the mask's pixels laid on the rim's height: their centroid the opening's centre, their
          principal axis its long side, their extent its size (outside min_opening_m .. max_opening_m: the next mask);
          refused when the finger ends, insert_m under the rim, would come within floor_clear_m of the opening's floor.
          The centre shifted by look_offset_m and the long side turned by look_turn_deg: the site's correction for the
          camera's mount as seen from fork_look, where every find is made
strip     the stand's marker, from fork_look: SAM3 on stand_prompts (the tape along the stand's arm to its seat); its
          depth points between the table and the fingers' ends, outside the utensil's image region; the best-scored
          with stand_min_points: its post end and its direction toward the seat, on the base's level; the median of
          stand_reads readings (looked at again while they spread)

The utensil's state (state_dir/utensil_state.json): holding (the fork in the gripper), in_holder (the fingers in the
opening: written before going in, cleared once out), the opening and the fingers' orientation (hole, R: what a later
step and recover need), where the walls held the fingers (held_at), the joints where the lift ended (lifted_joints),
the seat in the strip's frame (seat) and where the stand was last seen (stand: the collision world keeps its block).
With utensil.pick.use false the fork is put in by hand and is always held.

While the routine runs the arm holds AtStand: the empty gripper (its fingertips the tip) or the fork (its measured
tip), kept above the table but in the stand's own column. The planner's world is the meal's without the stand's block
and with the table at its own height (the gripper goes down to the stand: our checks keep the fingertips and the fork
over the table); the moves into and out of the holder are ours.
"""

from __future__ import annotations

import json
import logging
import math
import time
from concurrent.futures import wait
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from rammp_feeding import force, record, scene, sensing
from rammp_feeding.arm import Arm, Held, MoveError, PlanError
from rammp_feeding.config import cfg, read_json, state_dir
from rammp_feeding.geometry import max_step
from rammp_feeding.reach import OutOfReach

log = logging.getLogger("rammp")
Step = Callable[[str, float, str], None]
DOWN = np.array([0.0, 0.0, -1.0])
TORQUE_BOTTOMED_WITHIN_M = 0.008   # utensil.pick.torque_bottomed_within_m's default (an older config file without it)
BOTTOMED_RISE_M = 0.0035           # utensil.pick.bottomed_rise_m's default (an older config file without it)


def P():
    return cfg.utensil.pick


def used() -> bool:
    """A stand to pick the fork from (utensil.pick.use), read live."""
    return bool(cfg.get("utensil.pick.use", False))


def top() -> bool:
    """The holder lets the fork out straight up (utensil.pick.holder top), not through an open side (side)."""
    return str(P().get("holder", "side")) == "top"


# ------------------------------------------------------------------ the utensil's state
def _state_file() -> Path:
    return state_dir() / "utensil_state.json"


def state() -> dict:
    """utensil_state.json ({} when there is none: the fork on its stand)."""
    f = _state_file()
    return read_json(f) if f.exists() else {}


def save_state(s: dict) -> None:
    _state_file().write_text(json.dumps(dict(s, t=time.time()), indent=1))


def holding() -> bool:
    """The fork in the gripper, as the utensil's state says."""
    return bool(state().get("holding"))


def need() -> None:
    """The routine's own values set (RuntimeError naming what is not): a stand (utensil.pick.use), the table it keeps
    above (workspace.table_height_m), the finger ends' ruler and the wrist camera's mount (fingertips_in_tool)."""
    missing = [k for k in ("workspace.table_height_m", "utensil.pick.glass_to_fingertips_m") +
               (() if top() else ("utensil.pick.open_side",)) if cfg.get(k, None) is None]
    if not used():
        missing.insert(0, "utensil.pick.use (no stand to pick the fork from here)")
    if scene.cam_in_tool() is None:
        missing.append("the wrist camera's mount (rammp calibrate-wrist)")
    if missing:
        raise RuntimeError("the fork's stand: not set up on this robot yet (not measured: %s; docs/porting.md)"
                           % ", ".join(missing))


def fingertips_in_tool() -> np.ndarray:
    """The closed fingers' ends in the tool frame: on the tool's axis (the 2F-85 closes them on it), as far along the
    wrist camera's axis from its glass as utensil.pick.glass_to_fingertips_m says (glass_to_tip_m's ruler: the camera's
    glass_to_optical_m added, through the camera's mount)."""
    need()
    d = float(P().glass_to_fingertips_m) + float(cfg.camera.get("glass_to_optical_m", 0.0))
    a = scene.cam_rot()[:, 2]                           # the camera's axis, tool frame
    return np.array([0.0, 0.0, (d + float(scene.cam_in_tool() @ a)) / a[2]])


# ------------------------------------------------------------------ what the arm holds here
class AtStand(Held):
    """The empty gripper (tip None: the closed fingertips lead, any tilt) or the fork (tip: its measured tip in the tool
    frame; its tilt the fork's rule) during the stand routine: kept above the table (motion.free_space's floor over
    workspace.table_extent_m) but in the stand's own column round the opening (at), where the fingers go in and the fork
    hangs; the planner's world the meal's but the stand, the table at its own height (the gripper goes down to the
    stand: these checks keep its fingertips and the fork above the table)."""
    camera = True

    def __init__(self, at=None, tip=None):
        self.at = None if at is None else np.asarray(at, float)
        self.fork = tip is not None
        self.name = "the fork" if self.fork else "the gripper"
        self.tip_in_tool = fingertips_in_tool() if tip is None else np.asarray(tip, float)
        self.max_tilt_deg = float(cfg.motion.max_tilt_deg) if self.fork else 180.0

    def floor(self, x: float, y: float) -> float:
        th, ext = cfg.workspace.get("table_height_m", None), cfg.workspace.table_extent_m
        if self.at is not None and math.hypot(x - self.at[0], y - self.at[1]) < float(P().stand_radius_m):
            return -math.inf
        if th is not None and ext.x[0] <= x <= ext.x[1] and ext.y[0] <= y <= ext.y[1]:
            return float(th) + float(cfg.motion.free_space.min_tip_above_table_m)
        return -math.inf

    def push_world(self, robot) -> None:
        scene.write_world(robot, stand_world())


def stand_world() -> dict:
    """The planner's world while the routine runs (AtStand): the meal's without the stand's block, the table at its own
    height."""
    return scene.world(stand=False, raise_table=False)


def _fork(arm: Arm, at) -> AtStand:
    from rammp_feeding.scene import tip_in_tool
    return AtStand(at, tip_in_tool(arm.cam))


# ------------------------------------------------------------------ the gripper
@dataclass
class Gripper:
    """The gripper as the routine uses it: move(position, speed, force) the fingers there (0 open .. 1 closed; speed a
    fraction of the fastest, force a fraction: a current ceiling), back once they stop; position() where they are now,
    None where the arm node serves none."""
    move: Callable[[float, float, float], None]
    position: Callable[[], Optional[float]]


def settled_fingers(read: Callable[[], Optional[float]], window_s: float, band: float, timeout_s: float,
                    poll_s: float = 0.05) -> tuple[Optional[float], bool]:
    """Where the fingers came to rest: (position, True) once read() has stayed within band for window_s; (the last
    reading, False) when it still moves at timeout_s -- the engine library's gripper loop ends on 0.3 s without a 0.002
    step, so fingers creeping open in stick-slip (a cup pivoting off them) can end it mid-way. (None, True): not served."""
    t0, got = time.time(), []
    while True:
        p = read()
        if p is None:
            return None, True
        now = time.time()
        got.append((now, float(p)))
        recent = [v for t, v in got if t >= now - float(window_s)]
        if now - got[0][0] >= float(window_s) and max(recent) - min(recent) <= float(band):
            return float(p), True
        if now - t0 > float(timeout_s):
            return float(p), False
        time.sleep(poll_s)


_CLOSED: dict = {}    # utensil.pick.closed_by_stall's measurement for this process (in memory only, never a file)


def closed() -> float:
    """The fingers' closed position (into the opening, letting go): this process's measured one
    (utensil.pick.closed_by_stall, measure_closed) where on and taken, else utensil.pick.gripper_closed."""
    S = P().get("closed_by_stall", None) or {}
    if bool(S.get("use", False)) and "at" in _CLOSED:
        return float(_CLOSED["at"])
    return float(P().gripper_closed)


def measure_closed(g: Gripper) -> Optional[float]:
    """utensil.pick.closed_by_stall (off by default): the fingers empty, in free air, closed toward 1.0 at the least
    current ceiling (force) and slow (speed) until the foam pads stop them (the driver has no contact flag: they stall
    where the pads push back at the ceiling, past where they first meet), and closed = that stall less back_off (the
    site's measured squeeze), for every close of this process. Taken once a process (a restart takes it again).
    MoveError where it reads no pads (the stall at the travel's end, at_end) or closed would fall outside band: the
    pads worn, missing or something between the fingers -- said, nothing else moved. None where off or no position is
    served (gripper_closed, as before)."""
    S = P().get("closed_by_stall", None) or {}
    if not bool(S.get("use", False)):
        return None
    if "at" in _CLOSED:
        return float(_CLOSED["at"])
    if S.get("back_off", None) is None:
        raise MoveError("utensil.pick.closed_by_stall.back_off is not set: measure it once (the stall reading less "
                        "where the pads just meet, by eye) or turn closed_by_stall off")
    g.move(1.0, float(S.get("speed", 0.1)), float(S.get("force", 0.0)))
    p, still = settled_fingers(g.position, 0.3, 0.01, 3.0)
    if p is None:
        log.info("    the fingers' closed position not measured (no position served): utensil.pick.gripper_closed %.2f",
                 float(P().gripper_closed))
        return None
    lo, hi = (float(v) for v in S.get("band", (0.85, 0.97)))
    at = p - float(S.get("back_off"))
    record.event("closed_by_stall", stall=float(p), still=bool(still), closed=float(at), band=[lo, hi],
                 configured=float(P().gripper_closed))
    if p >= float(S.get("at_end", 0.99)):
        raise MoveError("the fingers closed to %.2f, the end of their travel, at the %.2f current ceiling: the pads "
                        "never pushed back -- worn, missing or off a finger? Check them; meanwhile set "
                        "utensil.pick.gripper_closed by eye with closed_by_stall off" % (p, float(S.get("force", 0.0))))
    if not lo <= at <= hi or not still:
        raise MoveError("the fingers' closed position measured %.2f (the pads stalled them at %.2f, less %.2f): "
                        "outside %.2f..%.2f%s -- the pads worn or something between the fingers? Check them; "
                        "nothing else moved" % (at, p, float(S.get("back_off")), lo, hi, "" if still else ", still moving"))
    _CLOSED["at"] = at
    log.info("    the fingers' closed position: %.2f (the pads stalled them at %.2f at the %.2f ceiling, less %.2f; "
             "utensil.pick.gripper_closed %.2f)", at, p, float(S.get("force", 0.0)), float(S.get("back_off")),
             float(P().gripper_closed))
    return at


def _grip(g: Gripper, position: float, force: float | None = None) -> Optional[float]:
    """The fingers to position, slow and soft (gripper_speed, gripper_force: the stand is light; force: another
    ceiling), settle_s for the block to settle round them; where they stopped (None: not served)."""
    g.move(float(position), float(P().gripper_speed), float(P().gripper_force if force is None else force))
    time.sleep(float(P().settle_s))
    return g.position()


def _straight(arm: Arm, T, R, mps: float, label: str, check: str, away: bool = False,
              impedance: str | None = None, guard=None) -> None:
    """A straight move at the stand, slow, our contact guard at guards.torque_step_nm.fork (low: the stand is light);
    a stop says what to check. Its IK steps short enough that a turn about the vertical (the fingers' other way round)
    stays a continuous path. away: backing out after a stop, the guard off -- the press a stop leaves on the stand
    lets go as it rises, and reads as a new contact. impedance: a motion.impedance entry, the move run compliant."""
    from rammp_feeding.geometry import rot_log
    T0, R0 = arm.tool()
    turn = math.degrees(float(np.linalg.norm(rot_log(np.asarray(R) @ R0.T))))
    L = float(np.linalg.norm(np.asarray(T) - T0))
    step = max(1e-4, min(0.005, L / max(1, math.ceil(turn / 6.0))))
    try:
        arm.straight(T, R, mps, label, step_m=step, inside=("stand",), torque_stop=not away,
                     torque_limit=float(cfg.guards.torque_step_nm.fork), impedance=impedance, check=guard)
    except MoveError as e:
        if "torque" in str(e):
            raise MoveError("%s -- %s; nothing else moved" % (e, check))
        raise


# ------------------------------------------------------------------ the opening
@dataclass
class Hole:
    centre: np.ndarray                  # the opening's centre at the rim's height (base frame)
    long_axis: np.ndarray               # level, unit: along its long side
    size_m: tuple[float, float]         # its short side, its long side
    depth_m: float = float("nan")       # the rim down to its floor, as the depth reads it
    notch: Optional[np.ndarray] = None  # level, unit: across it toward the block's notch (the blue finder, where seen)

    def to_json(self) -> dict:
        return dict(centre=[float(v) for v in self.centre], long_axis=[float(v) for v in self.long_axis],
                    size_m=[round(float(v), 4) for v in self.size_m], depth_m=round(float(self.depth_m), 4),
                    **({} if self.notch is None else {"notch": [float(v) for v in self.notch]}))

    @classmethod
    def from_json(cls, d: dict) -> "Hole":
        return cls(np.array(d["centre"], float), np.array(d["long_axis"], float), tuple(d["size_m"]),
                   float(d.get("depth_m", float("nan"))),
                   None if d.get("notch") is None else np.array(d["notch"], float))


def opening(mask: np.ndarray, rim_z: float, cam, arm, q) -> Hole:
    """The opening from its mask: each mask pixel's ray laid on the rim's height; their centroid, principal axis and
    extent."""
    o, Rc = scene.camera_pose(arm, q)
    v, u = np.nonzero(mask)
    c = cam.colour
    d = np.stack([(u - c.cx) / c.fx, (v - c.cy) / c.fy, np.ones(len(u))], 1) @ Rc.T
    pts = o[:2] + d[:, :2] * ((rim_z - o[2]) / d[:, 2])[:, None]
    centre = pts.mean(0)
    w, V = np.linalg.eigh(np.cov((pts - centre).T))
    long = V[:, 1] / np.linalg.norm(V[:, 1])
    short = np.array([-long[1], long[0]])
    a, b = (pts - centre) @ long, (pts - centre) @ short
    return Hole(np.array([*centre, rim_z]), np.array([*long, 0.0]), (float(np.ptp(b)), float(np.ptp(a))))


FINDERS = ("sam3", "blue", "blue_sam3")


def find(robot, arm: Arm, out: Path | None = None) -> Hole:
    """The opening on the fork's block, as the wrist camera sees it from here (the arm still), by utensil.pick.finder:
    sam3 (the default: SAM3's mask, find_sam3), blue (the block's blue top fitted to its CAD outline, find_blue), or
    blue_sam3 (blue, and SAM3's where blue refuses)."""
    how = str(P().get("finder", "sam3"))
    if how == "sam3":
        return find_sam3(robot, arm, out)
    if how not in FINDERS:
        raise RuntimeError("utensil.pick.finder: %s is none of %s" % (how, ", ".join(FINDERS)))
    try:
        return find_blue(robot, arm, out)
    except MoveError as e:
        if how == "blue" or "deep" in str(e):
            raise
        log.info("    the blue finder refused (%s): SAM3's instead (utensil.pick.finder blue_sam3)", e)
        return find_sam3(robot, arm, out)


def _colour_depth(cam, D: np.ndarray) -> np.ndarray:
    """The depth median (D, mm) on the colour image's pixels: metres along the colour camera's axis, nan where none (each
    depth pixel to its colour pixel, the nearest kept)."""
    c = cam.colour
    out = np.full((c.height, c.width), np.inf)
    p = cam.depth_points(np.asarray(D))
    if len(p):
        u, v = (np.round(np.asarray(a)).astype(int) for a in cam.pixel(p.T))
        ok = (u >= 0) & (u < c.width) & (v >= 0) & (v < c.height) & (p[:, 2] > 0)
        np.minimum.at(out, (v[ok], u[ok]), p[ok, 2])
    out[~np.isfinite(out)] = np.nan
    return out


def _blue_frame(robot, arm: Arm, out: Path | None, prefix: str = ""):
    """One colour frame and a depth median from frames after now (the arm still), saved; (rgb, colour-aligned depth m,
    K, the camera's pose (o, Rc), joints)."""
    p = P()
    q = arm.q()
    cam = robot.cameras["camera"]
    since = time.time()
    _, rgb = cam.frame(after=since)
    D = cam.depth_median(int(p.depth_frames), since, wait_s=float(p.depth_wait_s))
    record.save_image(out, prefix + "colour.jpg", rgb, quality=95)
    record.save_npy(out, prefix + "depth.npy", D)
    c = arm.cam.colour
    K = np.array([[c.fx, 0.0, c.cx], [0.0, c.fy, c.cy], [0.0, 0.0, 1.0]])
    Dc, (o, Rc) = _colour_depth(arm.cam, D), scene.camera_pose(arm, q)
    record.save_npy(out, prefix + "depth_colour.npy", Dc.astype(np.float32))   # (rammp kit replay: the finder offline)
    record.save_json(out, prefix + "camera.json", dict(K=K, o=o, Rc=Rc, joints=q, size=[c.width, c.height]))
    return rgb, Dc, K, (o, Rc), q


def rim_from_table() -> float | None:
    """utensil.pick.rim_z_from_table: the holder's rim at the table's height (workspace.table_height_m: a touch-off)
    + rim_above_table_m (a ruler, the CAD), for the finders to lay what they see on (the camera's rays keep where across
    the table it is, and which way it turns); None when off."""
    p = P()
    if not bool(p.get("rim_z_from_table", False)):
        return None
    th, up = cfg.workspace.get("table_height_m", None), p.get("rim_above_table_m", None)
    if th is None or up is None:
        raise MoveError("utensil.pick.rim_z_from_table needs workspace.table_height_m (rammp kit calc touch-off) and "
                        "utensil.pick.rim_above_table_m (a ruler: the block's top above the table)")
    return float(th) + float(up)


def blue_settings(**more) -> dict:
    """utensil.pick.blue's finder settings (rammp_feeding/blue_rim.py DEFAULTS where not set), and more."""
    from rammp_feeding.blue_rim import DEFAULTS
    b = P().get("blue", None) or {}
    return dict({k: b[k] for k in DEFAULTS if k in b and b[k] is not None}, **more)


def find_blue(robot, arm: Arm, out: Path | None = None) -> Hole:
    """The opening on the fork's block from its blue top (rammp_feeding/blue_rim.py find_opening): the mouth's CAD
    outline fitted to the blue's edges, the rim's height from the depth (from the outline's size where the depth reads
    too little of the block), refused by its shape, size and whether it is whole in the image. The centre shifted by
    utensil.pick.blue.look_offset_m (null: look_offset_m) and the long side turned by look_turn_deg, as find_sam3's."""
    from rammp_feeding import blue_rim
    p = P()
    rgb, Dc, K, (o, Rc), q = _blue_frame(robot, arm, out)
    f = blue_rim.find_opening(rgb, Dc, K, Rc.T @ np.array([0.0, 0.0, 1.0]), **blue_settings())
    b = p.get("blue", None) or {}
    js = dict(f.to_json(), finder="blue", tried=f.tried[:6])
    if not f.ok or f.confidence < float(b.get("min_confidence", 0.0) or 0.0):
        why = f.why or "its confidence %.2f is under utensil.pick.blue.min_confidence" % f.confidence
        record.save_json(out, "opening.json", dict(js, centre=None, why=why))
        raise MoveError("the blue finder found no opening: %s" % why)
    off = b.get("look_offset_m", None)
    known = p.get("opening_m", None)
    long = _level(Rc @ f.long_axis)
    c = o + Rc @ f.centre
    rz = rim_from_table()
    if rz is not None:                                 # (the rim's height from the table: along the camera's ray to it)
        log.info("  the rim's height from the table: %.3f (the finder's %.3f)", rz, c[2])
        c = o + (c - o) * (rz - o[2]) / (c[2] - o[2])
    h = Hole(c + np.asarray(p.look_offset_m if off is None else off, float),
             _turn(long, float(p.get("look_turn_deg", 0.0))), (blue_rim.MOUTH_TOP[1], blue_rim.MOUTH_TOP[0]),
             float(known[2]) if known is not None else blue_rim.SOCKET_DEPTH)
    side = _level(Rc @ f.y_axis) if f.direction_known else None
    h.notch = side
    record.save_json(out, "opening.json", dict(js, **h.to_json(), notch_side=None if side is None else side.tolist()))
    log.info("  the opening at (%.3f %.3f %.3f), its long side %.0f deg round from x (blue: confidence %.2f, %.2f mm rms "
             "off the CAD's outline, the rim %.0f mm away by %s -- by depth %.0f, by size %.0f; %.0f ms)", *h.centre,
             math.degrees(math.atan2(h.long_axis[1], h.long_axis[0])), f.confidence, f.rms_mm, 1000 * f.height_m,
             f.height_from, 1000 * f.height_depth_m, 1000 * f.height_size_m, 1000 * f.time_s)
    need = float(p.insert_m) + float(p.floor_clear_m)
    if not h.depth_m >= need and not bool(cfg.force.stand.get("datum", False)):   # (datum: the floor is the target)
        raise MoveError("the opening reads %.0f mm deep: the finger ends would reach %.0f mm under the rim, and need "
                        "%.0f mm clear of its floor (utensil.pick.insert_m, floor_clear_m)"
                        % (1000 * h.depth_m, 1000 * float(p.insert_m), 1000 * float(p.floor_clear_m)))
    return h


def find_sam3(robot, arm: Arm, out: Path | None = None) -> Hole:
    """The opening on the fork's block, as the wrist camera sees it from here (the arm still): SAM3's mask (below)."""
    from scipy.ndimage import binary_dilation
    from rammp_feeding.perception import _in, world_points
    p = P()
    q = arm.q()
    cam = robot.cameras["camera"]
    since = time.time()
    _, rgb = cam.frame(after=since)
    D = cam.depth_median(int(p.depth_frames), since, wait_s=float(p.depth_wait_s))
    record.save_image(out, "colour.jpg", rgb, quality=95)
    record.save_npy(out, "depth.npy", D)
    dets = robot.detect("camera", [str(w) for w in p.prompts], float(p.score_threshold))
    W, uv, _ = world_points(arm.cam, arm, D, q)
    lo, hi = (int(v) for v in p.rim_ring_px)
    why = "SAM3 found no opening (%s)" % ", ".join(str(w) for w in p.prompts)
    for d in sorted(dets, key=lambda d: -d.score):
        ring = binary_dilation(d.mask, iterations=hi) & ~binary_dilation(d.mask, iterations=lo)
        z = W[_in(ring, uv), 2]
        if len(z):
            z = z[np.abs(z - np.median(z)) < float(p.inlier_m)]
        if len(z) < int(p.min_points):
            why = "the rim round the opening has %d depth points (at least %d)" % (len(z), int(p.min_points))
            continue
        h = opening(d.mask, float(np.median(z)), arm.cam, arm, q)
        known = p.get("opening_m", None)               # [short, long, deep] by ruler: the rim's height from its size
        if known is not None:                           # in the image (a stereo camera too near the block misreads it)
            o = scene.camera_pose(arm, q)[0]
            h = opening(d.mask, float(o[2] - (o[2] - h.centre[2]) * float(known[1]) / h.size_m[1]), arm.cam, arm, q)
        rz = rim_from_table()
        if rz is not None:                              # (the rim's height from the table: the mask laid on it)
            log.info("  the rim's height from the table: %.3f (the finder's %.3f)", rz, h.centre[2])
            h = opening(d.mask, rz, arm.cam, arm, q)
        h.centre = h.centre + np.asarray(p.look_offset_m, float)
        h.long_axis = _turn(h.long_axis, float(p.get("look_turn_deg", 0.0)))
        inside = W[_in(d.mask, uv), 2]
        h.depth_m = (float(known[2]) if known is not None else
                     float(h.centre[2] - np.median(inside)) if len(inside) >= int(p.min_points) else float("nan"))
        record.save_json(out, "opening.json", dict(h.to_json(), rim_points=len(z), inside_points=len(inside),
                                                   score=d.score, label=d.label, box=d.box))
        log.info("  the opening at (%.3f %.3f %.3f), %.1f x %.1f mm, %.0f mm deep, its long side %.0f deg round from "
                 "x; the rim %d points, SAM3 %.2f (%s)", *h.centre, *(1000 * np.array(h.size_m)), 1000 * h.depth_m,
                 math.degrees(math.atan2(h.long_axis[1], h.long_axis[0])), len(z), d.score, d.label)
        lo_m, hi_m = (np.asarray(v, float) for v in (p.min_opening_m, p.max_opening_m))
        if np.any(np.asarray(h.size_m) < lo_m) or np.any(np.asarray(h.size_m) > hi_m):
            why = ("the opening reads %.1f x %.1f mm, not within %.0f x %.0f .. %.0f x %.0f mm (utensil.pick."
                   "min_opening_m .. max_opening_m): not the holder's, or the closed fingers do not fit"
                   % (*(1000 * np.array(h.size_m)), *(1000 * lo_m), *(1000 * hi_m)))
            continue                                    # (a mask of the whole block: the next one)
        need = float(p.insert_m) + float(p.floor_clear_m)
        if not h.depth_m >= need and not bool(cfg.force.stand.get("datum", False)):   # (datum: the floor, the target)
            deep = "no depth inside it: not known how" if math.isnan(h.depth_m) else "%.0f mm" % (1000 * h.depth_m)
            raise MoveError("the opening reads %s deep: the finger ends would reach %.0f mm under the rim, and need "
                            "%.0f mm clear of its floor (utensil.pick.insert_m, floor_clear_m)"
                            % (deep, 1000 * float(p.insert_m), 1000 * float(p.floor_clear_m)))
        return h
    record.save_json(out, "opening.json", dict(centre=None, why=why, detections=[
        dict(label=d.label, score=d.score, box=d.box) for d in dets]))
    raise MoveError(why)


def insertion(arm: Arm, R_look: np.ndarray, h: Hole) -> tuple[np.ndarray, list]:
    """(R, the joints over the opening): the fingers pointing straight down (tool z down), the tool axis they open along
    (fingers_open_along_tool, x or y) along the opening's long side; MoveError when that turns them more than
    max_turn_deg from fork_look's (R_look), either way round. The gripper is the same turned 180 deg about its axis: of
    the two, the one whose way in (over the opening -- by IK from the arm's joints, home's and a fixed spread -- then
    the straight lines in and up, as they run) keeps every joint furthest from its limit, of the arm shapes within
    near_shape_deg of the arm's own where there is one (the planner has no wrist to turn over on the way); the arm is planned to it over the opening (a stand beside the
    table can be out of a straight line's reach from fork_look). utensil.pick.quick_way_in: the first that will do
    (_quick_way_in)."""
    k = {"x": 0, "y": 1}[str(P().fingers_open_along_tool)]
    a = np.array([R_look[0, k], R_look[1, k], 0.0])
    a /= max(np.linalg.norm(a), 1e-9)
    turn = math.degrees(math.acos(min(1.0, abs(float(h.long_axis @ a)))))
    if turn > float(P().max_turn_deg):
        raise MoveError("the opening's long side is %.0f deg round from fork_look's fingers (at most %.0f): the stand "
                        "turned, or not the holder's opening -- capture fork_look again"
                        % (turn, float(P().max_turn_deg)))
    longs = [h.long_axis, -h.long_axis]
    pref = _notch_way(h, k)
    if pref is not None:                               # (utensil.pick.grip_notch_side: that way round, if it has a way in)
        try:
            got = _search(arm, a, h, k, [longs[pref]])
            record.event("grip_way", notch_side=str(P().grip_notch_side), preferred=True)
            return got
        except MoveError as e:
            if str(e) != NO_WAY_IN:
                raise
            log.info("    the fingers' way round with %s toward the notch: no way in -- the other way round",
                     P().grip_notch_side)
            record.event("grip_way", notch_side=str(P().grip_notch_side), preferred=False)
            return _search(arm, a, h, k, [longs[1 - pref]])
    return _search(arm, a, h, k, longs)


def _notch_way(h: Hole, k: int) -> int | None:
    """utensil.pick.grip_notch_side (null: no preference, None): which of insertion's two ways round (0: the fingers'
    opening axis along h.long_axis, 1: against it) puts that tool axis (+y / -y with the fingers opening along x, +x /
    -x along y) toward the block's notch; None where the finder saw no notch (logged)."""
    side = P().get("grip_notch_side", None)
    if side is None:
        return None
    side = str(side)
    across = "y" if k == 0 else "x"
    if side not in ("+" + across, "-" + across):
        raise MoveError("utensil.pick.grip_notch_side: %s -- with the fingers opening along tool %s, +%s or -%s"
                        % (side, "xy"[k], across, across))
    if h.notch is None:
        log.info("    the block's notch not seen: the fingers' way round as without grip_notch_side")
        return None
    R = _down(h.long_axis, k)
    toward = float(R[:, 1 - k] @ np.asarray(h.notch, float)) >= 0     # (that axis of way 0, against the notch)
    return 0 if toward == side.startswith("+") else 1


def _search(arm: Arm, a: np.ndarray, h: Hole, k: int, longs: list) -> tuple[np.ndarray, list]:
    """insertion's search over the ways round in longs (each the opening axis the fingers open along)."""
    if P().get("quick_way_in", False):                 # (off by default: the full search below, as it always was)
        return _quick_way_in(arm, a, h, k, longs)
    best, why = None, NO_WAY_IN
    t0, tried = time.monotonic(), 0
    for long in longs:
        R = _down(long, k)
        seeds = _seeds(arm)
        for over in (v for v in (arm.ik(tool_at(h, R, float(P().above_m)), R, sd) for sd in seeds) if v is not None):
            m = _way_in(arm, h, R, over)               # (each arm shape over it: in and up from there along the
            tried += 1
            if m is not None:                          # straight lines run)
                near = max_step(over, arm.q()) <= float(P().near_shape_deg)
                if best is None or (near, m) > (best[3], best[0]):
                    best = (m, R, over, near)
            if _out_of_time(t0, tried):
                break
        else:
            continue
        break
    if best is None:
        raise MoveError(why)
    return best[1], best[2]


NO_WAY_IN = "no arm shape reaches over, into and up out of the opening either way round"


class HolderOutOfReach(OutOfReach):
    """The fork's holder found out of the arm's reach from where the chair is (holder_reach): nothing moved; `told`,
    which way and about how far to move the chair (rammp_feeding.reach's words)."""


def _quick_margin(arm: Arm, h: Hole, seeds, ends_deg: float = 0.0) -> float | None:
    """The best least margin (deg) of the way in (_way_in) over the opening h from these seeds, both ways round, of
    those whose two planned ends (over the opening, the lift's end) keep ends_deg; None where none runs."""
    k = {"x": 0, "y": 1}[str(P().fingers_open_along_tool)]
    best = None
    for sd in seeds:
        for long in (h.long_axis, -h.long_axis):
            R = _down(long, k)
            over = arm.ik(tool_at(h, R, float(P().above_m)), R, sd)
            ends: list = []
            m = None if over is None else _way_in(arm, h, R, over, ends)
            if m is not None and min(ends) >= ends_deg - 1e-9 and (best is None or m > best):
                best = m
    return best


def holder_reach(arm: Arm, h: Hole) -> None:
    """utensil.pick.reach (on by default): the opening just found checked before the way in's search and before
    anything moves -- the way in and up (_way_in, as the search runs it) from the arm's own joints and home's, both
    ways round, keeping every joint margin_deg from its limit. Where none does, the opening moved toward the arm's
    base in steps of step_m (the chair driven closer; each from the arm's own joints) until it does, for search_s at
    most, and HolderOutOfReach with the move in the user's words (rammp_feeding.reach.advise: reach.margin_m past the
    smallest that goes). Snorlax 2026-12-07 05:53: the holder at x 0.678 (fast picks 0.50-0.65), the search 20-22 s
    to the least margin 2.5-2.6 deg, the lift stopped by joint 2's torque guard, the meal's bowl then out of reach."""
    from rammp_feeding import reach
    RC = P().get("reach", None) or {}
    if not bool(RC.get("use", True)):
        return
    t0 = time.monotonic()
    need = float(RC.get("margin_deg", 4.0))
    ends = reach.planner_margin_deg() + 0.1          # (the lift's end is where the next planned move starts: inside the
    home = scene.captured("home")                    # planner's joint-limit margin, START_IN_LIMIT_MARGIN and no planned
                                                     # way on or back -- 2026-12-07 campaign r0011, r0022: the fork held
                                                     # over its holder with every move refused)
    m = _quick_margin(arm, h, [arm.q(), home], ends)
    xy = (float(h.centre[0]), float(h.centre[1]))
    if m is not None and m >= need - 1e-9:
        log.info("  reach: the fork's holder at (%.3f, %.3f) is in the arm's reach: its way in keeps %.1f deg (at least "
                 "%.1f; %.1f s)", *xy, m, need, time.monotonic() - t0)
        record.event("holder_reach", xy=list(xy), goes=True, margin_deg=round(m, 2))
        return
    why = ("no way in from the arm's or home's arm shape with its ends %.1f deg from every joint's limit (the "
           "planner's joint-limit margin)" % ends if m is None else
           "its way in keeps %.1f deg from a joint's limit (at least %.1f, utensil.pick.reach.margin_deg)" % (m, need))
    u = -np.asarray(xy) / max(float(np.hypot(*xy)), 1e-9)          # (toward the arm's base: the chair driven closer)
    step, top, budget = float(RC.get("step_m", 0.025)), float(RC.get("max_m", 0.20)), float(RC.get("search_s", 1.5))
    move, d = None, step
    while d <= top + 1e-9 and time.monotonic() - t0 <= budget:
        moved = Hole(np.array([xy[0] + u[0] * d, xy[1] + u[1] * d, float(h.centre[2])]), h.long_axis, h.size_m,
                     h.depth_m)
        mm = _quick_margin(arm, moved, [arm.q()], ends)
        if mm is not None and mm >= need:
            move = (float(u[0] * d), float(u[1] * d))
            break
        d += step
    short = reach.advise(xy, why, move)
    log.info("  reach: the fork's holder at (%.3f, %.3f) is out of the arm's reach (%s): %s (%.1f s)", *xy, why,
             short.message, time.monotonic() - t0)
    record.event("holder_reach", xy=list(xy), goes=False, why=why, margin_deg=None if m is None else round(m, 2),
                 to_zone=None if short.to_zone is None else [round(v, 3) for v in short.to_zone], message=short.message)
    raise HolderOutOfReach("REFUSED, nothing moved toward the fork: its holder at (%.3f, %.3f) is out of the arm's "
                           "reach (%s): %s" % (*xy, why, short.message), short.message)


def _out_of_time(t0: float, tried: int) -> bool:
    """utensil.pick.way_in_search_s (0: no limit) passed since t0: the search stops with what it has (logged)."""
    cap = float(P().get("way_in_search_s", 0.0) or 0.0)
    if cap > 0 and time.monotonic() - t0 > cap:
        log.info("    the way in: the search stopped after %.1f s (utensil.pick.way_in_search_s), %d tried", cap, tried)
        return True
    return False


def _seeds(arm: Arm) -> list[list[float]]:
    """The IK seeds over the opening, in the order tried: the arm's joints and home's, each with the last joint turned
    half round either way, then a fixed spread (a stand at the edge of reach)."""
    seeds = []
    for q0 in (arm.q(), scene.captured("home")):
        seeds += [list(q0)] + [list(np.asarray(q0) + [0, 0, 0, 0, 0, 0, t]) for t in (180.0, -180.0)]
    return seeds + [list(v) for v in np.random.default_rng(0).uniform(-170.0, 170.0, (60, 7))]


def _down(long: np.ndarray, k: int) -> np.ndarray:
    """The fingers pointing straight down, their opening axis (tool x: k 0, y: 1) along long."""
    x, y = (long, np.cross(DOWN, long)) if k == 0 else (np.cross(long, DOWN), long)
    return np.stack([x, y, DOWN], 1)


def _way_in(arm: Arm, h: Hole, R: np.ndarray, over, ends: list | None = None) -> float | None:
    """From an arm shape over the opening (over), the straight lines in and up as they run: the least margin any joint
    keeps from its limit on the way (deg), or None where the lines cannot be run (IK fails, a joint jumps). ends: a
    list, given the margins at the two ends a planned move meets (over: its goal; the lift's end: the next one's
    start)."""
    q, m = over, arm.margin(over)
    for a_, b_ in ((P().above_m, -P().insert_m), (-P().insert_m, P().lift_m - P().insert_m)):
        A_, B_ = tool_at(h, R, float(a_)), tool_at(h, R, float(b_))
        n = max(4, int(math.ceil(float(np.linalg.norm(B_ - A_)) / 0.005)))
        path, _ = arm.homotopy(q, lambda s, A_=A_, B_=B_: (A_ + (B_ - A_) * s, R), n)
        if path is None:
            return None
        q, m = path[-1], min(m, min(arm.margin(p) for p in path))
    if ends is not None:
        ends[:] = [arm.margin(over), arm.margin(q)]
    return m


def _quick_way_in(arm: Arm, a: np.ndarray, h: Hole, k: int, longs: list | None = None) -> tuple[np.ndarray, list]:
    """utensil.pick.quick_way_in: the full search's own seeds in its own order (the arm's joints first, then home's,
    then the spread), each tried the fingers' own way round (a: fork_look's opening axis) and then turned half round,
    and the first arm shape taken that passes the full search's checks -- IK reaches it, the straight lines in and up
    run from it (_way_in), within near_shape_deg of the arm's joints -- keeping every joint quick_margin_deg from its
    limit all the way in and up. None does: every seed tried, and the full search's own pick of them (the same arm
    shape, the same MoveError). Logged either way, with how many it tried. (The arm is then planned to the pose over
    the opening, in the planner's own shape: what is chosen here is the way round.)"""
    p, q_now = P(), arm.q()
    need_m = float(p.get("quick_margin_deg", 6.0))
    near_deg = float(p.near_shape_deg)
    own = 0 if float(h.long_axis @ a) >= 0 else 1      # (0: h.long_axis, the full search's first way round)
    ways = [(o, _down(h.long_axis if o == 0 else -h.long_axis, k)) for o in (own, 1 - own)]
    if longs is not None and len(longs) == 1:          # (grip_notch_side: the one way round asked for)
        ways = [(o, R) for o, R in ways if float(R[:, k] @ longs[0]) > 0]
    best, tried, t0 = None, 0, time.monotonic()
    for i, sd in enumerate(_seeds(arm)):
        if _out_of_time(t0, tried):
            break
        for o, R in ways:
            tried += 1
            over = arm.ik(tool_at(h, R, float(p.above_m)), R, sd)
            m = None if over is None else _way_in(arm, h, R, over)
            if m is None:
                continue
            near = max_step(over, q_now) <= near_deg
            if near and m >= need_m:
                log.info("    the way in: the first fit, seed %d %s, every joint %.1f deg or more from its limit "
                         "(quick_margin_deg %.1f; %d of %d tried)", i + 1,
                         "the fingers' own way round" if o == own else "turned half round", m, need_m, tried,
                         len(ways) * len(_seeds(arm)))
                record.event("way_in", search="first_fit", seed=i + 1, own_way=o == own, margin_deg=round(m, 2),
                             tried=tried, of=len(ways) * len(_seeds(arm)))
                return R, over
            key = (near, m, -o, -i)                    # (the full search: the best (near, m); a tie, its first found)
            if best is None or key > best[0]:
                best = (key, R, over)
    log.info("    the way in: no arm shape keeps %.1f deg (quick_margin_deg) -- the full search's pick (%d of %d tried)",
             need_m, tried, len(ways) * len(_seeds(arm)))
    record.event("way_in", search="full_after_first_fit", tried=tried,
                 margin_deg=None if best is None else round(best[0][1], 2))
    if best is None:
        raise MoveError(NO_WAY_IN)
    return best[1], best[2]


def room_in(arm: Arm, h: Hole, R: np.ndarray) -> None:
    """From the arm's own joints over the opening (the planner may end in its own shape there): the straight lines in
    and up as they will run keep every joint min_room_deg from its limit, else MoveError (nothing moved): a line run to
    a joint's limit leaves the arm where the driver refuses any move."""
    q, worst = arm.q(), math.inf
    for a_, b_ in ((P().above_m, -P().insert_m), (-P().insert_m, P().lift_m - P().insert_m)):
        A_, B_ = tool_at(h, R, float(a_)), tool_at(h, R, float(b_))
        n = max(4, int(math.ceil(float(np.linalg.norm(B_ - A_)) / 0.005)))
        path, why = arm.homotopy(q, lambda s, A_=A_, B_=B_: (A_ + (B_ - A_) * s, R), n)
        if path is None:
            raise MoveError("the way into the opening from this arm shape: %s -- not going in" % why)
        q, worst = path[-1], min(worst, min(arm.margin(p) for p in path))
    if worst < float(P().min_room_deg):
        raise MoveError("the way into the opening from this arm shape takes a joint %.1f deg from its limit (at least "
                        "%.1f) -- not going in" % (worst, float(P().min_room_deg)))


def _level(v) -> np.ndarray:
    v = np.array([v[0], v[1], 0.0], float)
    return v / max(np.linalg.norm(v), 1e-9)


def _yaw(v) -> float:
    return math.degrees(math.atan2(v[1], v[0]))


def _turn(v, deg: float) -> np.ndarray:
    c, s_ = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([c * v[0] - s_ * v[1], s_ * v[0] + c * v[1], 0.0])


def open_side(h: Hole) -> np.ndarray:
    """Out through the holder's open side: across the opening's long side, the way utensil.pick.open_side (the site's
    direction, base frame) points -- the stand turned a little turns it with it."""
    short = _turn(h.long_axis, 90.0)
    return short if float(short[:2] @ np.asarray(P().open_side, float)[:2]) >= 0 else -short


def _strip_once(dets, W, uv, lo: float, hi: float, toward=None, like=None):
    """One reading of the strip from SAM3's detections and the base-frame points: (its post end, its direction toward
    its seat end, level; points, score, label), or (None, why)."""
    from rammp_feeding.perception import _in
    p = P()
    x0, y0, x1, y1 = (int(v) for v in cfg.utensil.image_region_px)
    why = "SAM3 found no strip on the stand (%s)" % ", ".join(str(w) for w in p.stand_prompts)
    for d in sorted(dets, key=lambda d: -d.score):
        mask = d.mask.copy()
        mask[y0:y1 + 1, x0:x1 + 1] = False             # (not the utensil's own pixels)
        P3 = W[_in(mask, uv)]
        P3 = P3[np.isfinite(P3).all(1) & (P3[:, 2] > lo) & (P3[:, 2] < hi)]   # (not the table's, not the gripper's)
        if len(P3):
            P3 = P3[np.abs(P3[:, 2] - np.median(P3[:, 2])) < float(p.inlier_m)]
        if len(P3) < int(p.stand_min_points):
            why = "the strip on the stand has %d depth points (at least %d)" % (len(P3), int(p.stand_min_points))
            continue
        c = P3[:, :2].mean(0)
        a = np.linalg.eigh(np.cov((P3[:, :2] - c).T))[1][:, 1]
        if (toward is not None and float((np.asarray(toward)[:2] - c) @ a) < 0) or \
                (like is not None and float(np.asarray(like)[:2] @ a) < 0):
            a = -a
        # its post end, on its centreline: the tape's clean cut (at the seat it wraps round, the fork hangs beside it)
        s_ = (P3[:, :2] - c) @ a
        E = np.array([*(c + a * np.percentile(s_, 2)), float(np.median(P3[:, 2]))])
        return (E + np.asarray(p.look_offset_m, float), _level(a), len(P3), d.score, d.label), None
    return None, why


def fork_px(robot) -> tuple[float, float] | None:
    """Where the fork hangs in the wrist camera's frame now (from fork_look): the centre of SAM3's best fork mask
    (pick.fork_prompts) on the fork's box (utensil.image_region_px), in pixels; None when none is seen. The camera
    rides on the gripper: its place in the frame is its place in the fingers."""
    x0, y0, x1, y1 = (int(v) for v in cfg.utensil.image_region_px)
    best = None
    for d in robot.detect("camera", [str(w) for w in P().fork_prompts], float(P().score_threshold)):
        m = np.asarray(d.mask, bool)
        on = m[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
        if on.sum() >= int(P().min_points) and (best is None or d.score > best[0]):
            best = (d.score, m)
    if best is None:
        return None
    v, u = np.nonzero(best[1])
    return float(u.mean()), float(v.mean())


def strip(robot, arm: Arm, out: Path | None = None, toward=None, like=None) -> tuple[np.ndarray, np.ndarray]:
    """The stand's strip as the wrist camera sees it from here (the arm still): (its post end, its direction toward
    its seat end, level), the median of stand_reads readings (each SAM3 on a new colour frame, one depth median) that
    agree to stand_spread_m -- most of them must (a stray one dropped), else read again, up to stand_looks times. toward: a point the seat end is nearer
    (the opening, at the pick); like: a direction it keeps (the pick's, at the put-back)."""
    from rammp_feeding.perception import world_points
    p = P()
    q = arm.q()
    cam = robot.cameras["camera"]
    T, R = arm.tool(q)
    lo, hi = float(cfg.workspace.table_height_m) + 0.03, (T + R @ fingertips_in_tool())[2] - 0.02
    why = "no look at the strip"
    for look in range(int(p.stand_looks)):
        since = time.time()
        _, rgb = cam.frame(after=since)
        D = cam.depth_median(int(p.depth_frames), since, wait_s=float(p.depth_wait_s))
        record.save_image(out, "strip%d.jpg" % look, rgb, quality=95)
        W, uv, _ = world_points(arm.cam, arm, D, q)
        reads = []
        for _ in range(int(p.stand_reads)):
            r, why = _strip_once(robot.detect("camera", [str(w) for w in p.stand_prompts], float(p.score_threshold)),
                                 W, uv, lo, hi, toward, like)
            if r is not None:
                reads.append(r)
        if len(reads) < max(2, int(p.stand_reads) - 1):
            why = "the strip read in %d of %d (%s)" % (len(reads), int(p.stand_reads), why)
            continue
        Es = np.array([r[0] for r in reads])
        off = np.linalg.norm(Es[:, :2] - np.median(Es, axis=0)[:2], axis=1)
        ok = off <= float(p.stand_spread_m)            # a stray reading dropped; most must agree
        if ok.sum() < len(reads) // 2 + 1:
            why = "the strip's readings spread %.1f mm (at most %.1f)" % (1000 * float(off.max()),
                                                                          1000 * float(p.stand_spread_m))
            log.info("    %s: looking again", why)
            continue
        E = np.median(Es[ok], axis=0)
        a = _level(np.median([r[1] for r, k in zip(reads, ok) if k], axis=0))
        spread = float(off[ok].max())
        reads = [r for r, k in zip(reads, ok) if k]
        log.info("  the stand's strip: its post end (%.3f %.3f %.3f), toward its seat %.0f deg; %d readings within "
                 "%.1f mm, %d points, SAM3 %.2f (%s)", *E, _yaw(a), len(reads), 1000 * spread, reads[0][2],
                 reads[0][3], reads[0][4])
        return E, a
    raise MoveError("the stand's strip: %s -- put the fork back by hand" % why)


def seat_record(h: Hole, R: np.ndarray, E: np.ndarray, a: np.ndarray) -> dict:
    """The seat in the strip's frame: the opening's centre from the strip's post end (along it, across it, up), and
    the fingers' turn and the open side's, from the strip's direction."""
    n = _turn(a, 90.0)
    d = h.centre - E
    return dict(E=[float(v) for v in E], a=[float(v) for v in a], along=float(d[:2] @ a[:2]),
                across=float(d[:2] @ n[:2]), up=float(d[2]), fingers_deg=_yaw(R[:, 0]) - _yaw(a),
                open_deg=_yaw(open_side(h)) - _yaw(a), hole=h.to_json())


def seat_now(rec: dict, E: np.ndarray, a: np.ndarray) -> tuple[Hole, np.ndarray, np.ndarray]:
    """The seat placed from the strip as found now: (the opening where it is now, the fingers' orientation, the open
    side's direction); MoveError when the stand moved or turned past max_stand_move_m / max_stand_turn_deg."""
    p = P()
    moved = float(np.linalg.norm(np.asarray(E)[:2] - np.asarray(rec["E"])[:2]))
    turned = (_yaw(a) - _yaw(rec["a"]) + 180.0) % 360.0 - 180.0
    log.info("  the stand moved %.1f mm and turned %.1f deg since the pick", 1000 * moved, turned)
    if moved > float(p.max_stand_move_m) or abs(turned) > float(p.max_stand_turn_deg):
        raise MoveError("the stand moved %.0f mm and turned %.0f deg since the pick (at most %.0f mm, %.0f deg): "
                        "put the fork back by hand" % (1000 * moved, turned, 1000 * float(p.max_stand_move_m),
                                               float(p.max_stand_turn_deg)))
    n = _turn(a, 90.0)
    off = seat_in_strip(rec)
    c = np.asarray(E) + off[0] * a + off[1] * n + np.array([0.0, 0.0, off[2]])
    h0 = Hole.from_json(rec["hole"])
    long = _turn(h0.long_axis, turned)
    x = _turn(a, rec["fingers_deg"])
    k = {"x": 0, "y": 1}[str(p.fingers_open_along_tool)]
    R = np.stack([x, np.cross(DOWN, x), DOWN], 1) if k == 0 else np.stack([np.cross(x, DOWN), x, DOWN], 1)
    return Hole(c, long, h0.size_m, h0.depth_m), R, _turn(a, rec["open_deg"])


# ------------------------------------------------------------------ a top holder: the look at the empty holder
def back_look() -> dict:
    """utensil.pick.back_look ({} where the site has none)."""
    return dict(P().get("back_look", None) or {})


def back_look_on() -> bool:
    """utensil.pick.back_look.use (off by default), for a top holder: after the pick and before the put-back the arm
    looks at the empty holder from back_look.pose, and the put-back goes where it is seen now."""
    return top() and bool(back_look().get("use", False))


def rim(robot, arm: Arm, out: Path | None = None, like=None) -> tuple[np.ndarray, np.ndarray, bool]:
    """The empty holder's blue lip as the wrist camera sees it from here (the arm still; blue_rim.find_rim, the image's
    lowest back_look.occluded_rows left out: the held block's): (its centre on its top, base frame; its long side,
    level, the way round that puts the notch at its left seen from above -- where the notch is seen; else the way
    nearer like; whether the notch was seen). back_look.frames looks (1: one, as before), each its own colour frame and
    depth median: the centres' median (across, along and up: the depth's noise is mostly along the view), the long
    sides averaged once turned the same way round (the notch's where any look saw it, else like's, else the first's);
    refused where fewer than back_look.min_found (null: more than half) find it. MoveError where it is not found."""
    from rammp_feeding import blue_rim
    bl = back_look()
    n = max(1, int(bl.get("frames", 1) or 1))
    need_n = int(bl.get("min_found", None) or n // 2 + 1)
    t0, got, why = time.time(), [], ""
    for i in range(n):
        rgb, Dc, K, (o, Rc), q = _blue_frame(robot, arm, out, "rim_" if i == 0 else "rim%d_" % i)
        f = blue_rim.find_rim(rgb, Dc, K, Rc.T @ np.array([0.0, 0.0, 1.0]),
                              **blue_settings(occluded_rows=int(bl.get("occluded_rows", 0) or 0)))
        js = dict(f.to_json(), finder="blue_rim", tried=f.tried[:6], joints=[float(v) for v in q])
        name = "rim.json" if i == 0 else "rim%d.json" % i
        if not f.ok:
            record.save_json(out, name, dict(js, centre=None))
            why = f.why
            continue
        E, a = o + Rc @ f.centre, _level(Rc @ f.long_axis)   # (+y, the notch, is up x a: its left seen from above)
        got.append((E, a, bool(f.direction_known), f, name, js))
    took = time.time() - t0
    if len(got) < need_n or not got:
        raise MoveError("the empty holder's blue rim not found (%s%s) -- put the fork back by hand (rammp gripper close)"
                        % (why, "" if n == 1 else "; found in %d of %d looks, at least %d" % (len(got), n, need_n)))
    known = [g[1] for g in got if g[2]]
    ref = (known[0] if known else np.asarray(like, float) if like is not None else got[0][1])
    axes = [g[1] if float(g[1] @ ref) >= 0 else -g[1] for g in got]
    for g, a in zip(got, axes):
        record.save_json(out, g[4], dict(g[5], centre_base=g[0].tolist(), long_base=a.tolist()))
    centres = np.array([g[0] for g in got])
    E = np.median(centres, axis=0)
    a = _level(np.mean(axes, axis=0))
    f = got[0][3]
    if n > 1:
        spread = float(np.max(np.linalg.norm(centres - E, axis=1)))
        log.info("  the empty holder from %d looks (%d found it): its centres within %.1f mm of their median; %.1f s",
                 n, len(got), 1000 * spread, took)
        record.save_json(out, "rim_looks.json", dict(looks=n, found=len(got), centre_base=E.tolist(),
                                                     long_base=a.tolist(), spread_m=spread, seconds=took))
        record.event("rim_looks", looks=n, found=len(got), spread_m=spread, seconds=round(took, 2))
    log.info("  the empty holder's rim at (%.3f %.3f %.3f), its long side %.0f deg round from x, the notch %s "
             "(confidence %.2f, %.2f mm rms off the CAD's outline, %.0f mm away by %s; %.0f ms)", *E, _yaw(a),
             "seen" if known else "not seen", f.confidence, f.rms_mm, 1000 * f.height_m, f.height_from,
             1000 * f.time_s)
    return E, a, bool(known)


def rim_record(h: Hole, R: np.ndarray, E, a, known: bool) -> dict:
    """The opening (where the fork came out) in the empty holder's lip's frame: along its long side, across it toward
    the notch, up; and the opening's and the fingers' turn from its long side."""
    n = _turn(a, 90.0)
    d = h.centre - np.asarray(E, float)
    return dict(E=[float(v) for v in E], a=[float(v) for v in a], notch=bool(known), along=float(d[:2] @ a[:2]),
                across=float(d[:2] @ n[:2]), up=float(d[2]), long_deg=_yaw(h.long_axis) - _yaw(a),
                fingers_deg=_yaw(R[:, 0]) - _yaw(a), hole=h.to_json())


def seat_at_rim(rec: dict, E, a, R: np.ndarray) -> tuple[Hole, np.ndarray]:
    """The opening placed from the lip as seen now (rec: rim_record at the pick): (where it is now, the fingers turned
    with the holder); MoveError when the holder moved more than back_look.max_move_m or turned more than
    max_turn_deg since the pick."""
    bl = back_look()
    moved = float(np.linalg.norm(np.asarray(E)[:2] - np.asarray(rec["E"])[:2]))
    turned = (_yaw(a) - _yaw(rec["a"]) + 180.0) % 360.0 - 180.0
    lim_m, lim_deg = float(bl.get("max_move_m", 0.03)), float(bl.get("max_turn_deg", 15.0))
    log.info("  the holder moved %.1f mm and turned %.1f deg since the pick", 1000 * moved, turned)
    if moved > lim_m or abs(turned) > lim_deg:
        raise MoveError("the holder moved %.0f mm and turned %.0f deg since the pick (at most %.0f mm, %.0f deg: "
                        "utensil.pick.back_look.max_move_m, max_turn_deg) -- put the fork back by hand"
                        % (1000 * moved, turned, 1000 * lim_m, lim_deg))
    n = _turn(a, 90.0)
    c = np.asarray(E, float) + rec["along"] * a + rec["across"] * n + np.array([0.0, 0.0, rec["up"]])
    h0 = Hole.from_json(rec["hole"])
    t = math.radians(turned)
    Rz = np.array([[math.cos(t), -math.sin(t), 0.0], [math.sin(t), math.cos(t), 0.0], [0.0, 0.0, 1.0]])
    return Hole(c, _turn(a, rec["long_deg"]), h0.size_m, h0.depth_m), Rz @ np.asarray(R, float)


def seat_from_cad(h_pick: Hole, R: np.ndarray, E, a) -> tuple[Hole, np.ndarray]:
    """With no look at the empty holder from the pick (rim_record): the opening placed from the lip by the CAD (its
    centre RIM_Y from the lip's toward the notch, the block's top RIM_Z over the lip's), the pick's look_offset_m added;
    refused past back_look's limits from where the pick found it. The offset was set for fork_look: from another pose
    the mount's error is not the same, so this is the weaker of the two."""
    from rammp_feeding.blue_rim import RIM_Y, RIM_Z
    off = (P().get("blue", None) or {}).get("look_offset_m", None)
    c = (np.asarray(E, float) - RIM_Y * _turn(a, 90.0) - np.array([0.0, 0.0, RIM_Z]) +
         np.asarray(P().look_offset_m if off is None else off, float))
    long = _level(h_pick.long_axis)                    # (the opening's long side is the lip's: compared the way nearer)
    rec = dict(E=list(h_pick.centre), a=list(long if float(long @ a) >= 0 else -long), along=0.0, across=0.0, up=0.0,
               long_deg=0.0, hole=h_pick.to_json())
    return seat_at_rim(rec, c, a, R)


def _rim_reading(r: "Run", like=None):
    """The empty holder from back_look.pose (the arm planned there first): (E, a, notch seen)."""
    pose = str(back_look().get("pose", "fork_back_look"))
    _back(r.arm, scene.captured(pose), "to %s" % pose)
    see = sensing.now().rim or rim
    return see(r.robot, r.arm, record_dir("put_fork") if r.out is None else r.out, like)


def seat_in_strip(rec: dict) -> np.ndarray:
    """The seat from the strip's post end (along, across, up): the stand's own (utensil.pick.seat_in_strip_m, the site's
    when set: the stand is rigid), else the pick's reading of it; the pick's logged against the stand's."""
    mine = np.array([rec["along"], rec["across"], rec["up"]])
    site = P().get("seat_in_strip_m", None)
    if site is None:
        return mine
    site = np.asarray(site, float)
    off = float(np.linalg.norm((mine - site)[:2]))
    (log.warning if off > float(P().seat_check_m) else log.info)(
        "    the pick read the seat %.1f mm from the stand's own (utensil.pick.seat_in_strip_m): the stand's taken",
        1000 * off)
    return site


def look(robot, arm: Arm, out: Path | None = None) -> None:
    """rammp find-fork: the opening from here, and the way in (never moves)."""
    need()
    h = sensing.now().opening(robot, arm, out)
    bowl_from_here(robot, arm, h, out)                 # (the meal's first look's bowl, from here: said, not kept)
    R, _ = insertion(arm, arm.tool()[1], h)
    for k, dz in (("over", float(P().above_m)), ("in", -float(P().insert_m)),
                  ("lifted", float(P().lift_m) - float(P().insert_m))):
        q = arm.ik(tool_at(h, R, dz), R, arm.q())
        log.info("    %-7s tool (%.3f %.3f %.3f)%s", k, *tool_at(h, R, dz),
                 "" if q is None else "  joints %.0f deg from their limits" % arm.margin(q))


def tool_at(h: Hole, R: np.ndarray, dz: float) -> np.ndarray:
    """The tool point that puts the fingertips dz above the opening's centre at the rim (negative: into it),
    orientation R."""
    return h.centre + np.array([0.0, 0.0, dz]) - R @ fingertips_in_tool()


# ------------------------------------------------------------------ the routine, step by step
PICK_STEPS = ("look", "hover", "in", "hold", "lift", "out")   # rammp pick-fork [--start-at S] [--stop-after S]
PUT_STEPS = ("back", "lower", "release", "up")                # rammp put-fork [--start-at S] [--stop-after S]


def _no_step(name: str, fraction: float, message: str) -> None:
    log.info("  [%s] %s", name, message)


def _recorded(step: Step) -> Step:
    """The progress callback, each step also an event in the run record (rammp kit eval: the time per step)."""
    def each(name: str, fraction: float, message: str) -> None:
        record.event("step", name=name, message=message)
        step(name, fraction, message)
    return each


def _home(robot, arm: Arm) -> None:
    from rammp_feeding.cli import home
    home(robot, arm)


def record_dir(name: str) -> Path | None:
    """name/ in this session's record (None with the record off)."""
    s = record.session(name)
    if s is None:
        return None
    (s / name).mkdir(parents=True, exist_ok=True)
    return s / name


def by_hand(g: Gripper, hold: bool) -> None:
    """rammp gripper open|close: open -- the fork held; close -- not held. With the fingers in the opening (in_holder:
    a pick or put-back stopped there) a step taken by hand, its place kept (pick-fork / put-fork --start-at go on from
    it); elsewhere, for setting up (the block hung on the closed fingers by hand, or taken off), where it stood is not
    known: put-fork refuses it."""
    at = _grip(g, float(P().gripper_open) if hold else closed())
    log.info("    the fingers %s: at %s", "opened" if hold else "closed", "?" if at is None else "%.2f" % at)
    s = state()
    if s.get("in_holder"):
        save_state(dict(s, holding=hold, **({"held_at": at} if hold else {})))
        return
    stand = s.get("stand") or s.get("hole")             # (where the stand was last seen: the world keeps it)
    save_state(dict(holding=hold, **({"stand": stand} if stand else {})))


@dataclass
class Run:
    """What the steps share: the robot, the arm, the gripper, the record, the progress callback, and the opening and
    the fingers' orientation once found (from the utensil's state when a run starts at a later step)."""
    robot: object
    arm: Arm
    g: Gripper
    out: Optional[Path]
    step: Step
    h: Optional[Hole] = None
    R: Optional[np.ndarray] = None
    bowl: Optional[dict] = None                         # the bowl seen from fork_look (bowl_from_here), this pick's

    def load(self) -> None:
        s = state()
        if not s.get("hole") or s.get("R") is None:
            raise MoveError("no opening found yet in this pick -- start at look (or hover)")
        self.h, self.R = Hole.from_json(s["hole"]), np.asarray(s["R"], float)

    def save(self, **kw) -> None:
        save_state(dict(state(), hole=self.h.to_json(), R=self.R.round(6).tolist(), stand=self.h.to_json(), **kw))


def bowl_from_here(robot, arm: Arm, h: Hole | None, out: Path | None = None, reading=None) -> dict | None:
    """The food's bowl from fork_look, the arm still there (scene_camera.from_fork_look: perception.fork_look_bowl, on
    with no scene camera), the opening just found kept out of it; None when off. Never stops the pick: a reading that
    fails is dict(none=why). reading: bowl_look_started's future (its camera part taken beside the holder's find)."""
    from rammp_feeding import scene_camera
    if not scene_camera.fork_look_on():
        return None
    try:
        return scene_camera.from_fork_look(robot, arm, None if h is None else h.centre[:2], out,
                                           reading=None if reading is None else reading.result())
    except Exception as e:  # noqa: BLE001              (the bowl's reading is never in the way of the pick)
        log.info("  the bowl from fork_look: none -- the reading failed (%s)", e)
        return dict(none="the reading from fork_look failed (%s)" % e)


def bowl_look_started(robot, arm: Arm, out: Path | None = None):
    """perception.fork_look_bowl.beside_find (on): the bowl's camera part from fork_look (scene_camera.fork_look_reading:
    its frames and SAM3) started on a thread as the holder's find starts, the two reading the same still frames -- the
    arm waits at fork_look for both (hover_step), the opening applied to the bowl's fits after. A future, or None
    (off, or no bowl read from fork_look): bowl_from_here reads it there, as before. 2026-12-05 Snorlax: the find 1.8 s,
    then the bowl 3.2 s, one after the other."""
    from concurrent.futures import ThreadPoolExecutor
    from rammp_feeding import scene_camera
    if not scene_camera.fork_look_on() or not bool(cfg.get("perception.fork_look_bowl.beside_find", True)):
        return None
    ex = ThreadPoolExecutor(1, thread_name_prefix="fork_look_bowl")
    try:
        return ex.submit(scene_camera.fork_look_reading, robot, arm, out)
    finally:
        ex.shutdown(wait=False)                        # (its one job runs on; the thread ends with it)


def look_step(r: Run) -> None:
    """The fingers closed (they go into the opening closed: closed()); a planned path to fork_look."""
    r.arm.hold(AtStand())
    r.step("look", 0.05, "Looking for the fork")
    measure_closed(r.g)                                # (utensil.pick.closed_by_stall: once a process, off by default)
    _grip(r.g, closed())
    from rammp_feeding import fork_gaze
    if fork_gaze.on():                                 # (utensil.pick.look_from_selection: aimed from the tracker)
        g = fork_gaze.plan(r.robot, r.arm)
        if "q" in g:
            try:
                r.arm.travel(g["q"], "to the fork look, aimed from the tracker")
                return
            except PlanError as e:
                fork_gaze._fallback("the planner refused the computed look (%s)" % str(e)[:200])
        r.step("look", 0.05, fork_gaze.SAVED)          # (the fallback said on the screen)
    r.arm.travel(scene.captured("fork_look"), "to fork_look")


def second_look(r: Run, first: MoveError):
    """utensil.pick.second_look: the opening not found from the first look (`first`), one more look with the holder's
    place at the view's centre (fork_gaze.holder_look) and the find again there; no such look (off, no known holder,
    no reachable look, the planner refusing it): `first` raised, as before."""
    from rammp_feeding import fork_gaze
    if not fork_gaze.second_look_on():
        raise first
    g = fork_gaze.holder_look(r.robot, r.arm)
    if "q" not in g:
        log.info("  the second look at the fork's holder: none -- %s", g["none"])
        raise first
    log.info("  the opening not found from the first look (%s): a second look, the holder's place (%.3f, %.3f) at "
             "the view's centre; %s", first, *g["aim"], g["how"])
    r.step("find", 0.2, "Looking again for the fork's holder")
    try:
        r.arm.travel(g["q"], "to a second look at the fork's holder")
    except PlanError as e:
        log.info("  the second look refused by the planner (%s)", e)
        raise first
    return sensing.now().opening(r.robot, r.arm, r.out)


def hover_step(r: Run) -> None:
    """The opening found from here; a planned path to its pose above_m over it (the planner's arm shape, inside its
    margins), the way in checked from the shape it ends in (room_in)."""
    r.step("find", 0.2, "Finding the fork's holder")
    bowl = bowl_look_started(r.robot, r.arm, r.out)   # (beside the find: the same still frames)
    try:
        try:
            r.h = sensing.now().opening(r.robot, r.arm, r.out)
        except MoveError as first:
            if bowl is not None:                       # (the bowl's frames and SAM3 done before the arm moves on)
                wait([bowl])
            r.h = second_look(r, first)                # (utensil.pick.second_look, off by default: `first` raised)
        holder_reach(r.arm, r.h)                       # (too far: said now, before the search and any motion)
    finally:
        if bowl is not None:                           # the arm never leaves fork_look before the bowl's frames and
            wait([bowl])                               # SAM3 are done (a find that fails waits for them too)
    r.bowl = bowl_from_here(r.robot, r.arm, r.h, r.out, reading=bowl)
    r.R, over = insertion(r.arm, r.arm.tool()[1], r.h)
    r.arm.hold(AtStand(r.h.centre))
    r.step("grasp", 0.35, "Over the fork")
    r.arm.travel(over, "over the fork", pose=True)
    room_in(r.arm, r.h, r.R)
    tips = r.arm.tool()[0] + r.R @ fingertips_in_tool()
    log.info("    the opening's centre (%.4f %.4f %.4f); the finger ends at (%.4f %.4f %.4f), %.1f mm off it across, "
             "going in %.0f mm under the rim", *r.h.centre, *tips, 1000 * math.hypot(*(tips[:2] - r.h.centre[:2])),
             1000 * float(P().insert_m))
    save_state(dict(holding=False, in_holder=False, hole=r.h.to_json(), R=r.R.round(6).tolist(), stand=r.h.to_json()))


def _into(arm: Arm, T, R, label: str, check: str, within_m: float, done: str) -> bool:
    """Straight down to T at insert_mps (the moves into the opening and onto the seat), with force.stand: the force
    back up the way in, within_m of T, is `done` (bottomed out, seated: it ends there, True); higher, or across the
    way in (against a wall), a miss -- stopped there and reported, never pushed. False: it ran to T."""
    p = P()
    g = None
    if force.on("force.stand.use"):
        g = force.ForceGuard(arm.robot, label, axis=np.asarray(T, float) - arm.tool()[0],
                             along_n=float(cfg.force.stand.along_n), across_n=float(cfg.force.stand.across_n),
                             settle=False).start()                 # (table-side: the holder, the stand)
    try:
        _straight(arm, T, R, float(p.insert_mps), label, check, impedance=p.get("impedance", None), guard=g)
        return False
    except MoveError as e:
        if g is None or g.hit is None:
            raise
        short = float((arm.tool()[0] - np.asarray(T, float)) @ -g.axis)       # (still to go, along the way in)
        if g.hit["kind"] == "along" and short <= within_m:
            log.info("    %s %.0f mm above its depth (%.1f N back up the way in)", done, 1000 * short, g.hit["along_n"])
            record.event("stop_meant", label=label, done=done, short_m=short,
                         along_n=float(g.hit["along_n"]))     # (the move's end by contact: kit eval's move row passes)
            return True
        raise MoveError("%s STOPPED: %.1f N %s the way in, %.0f mm above its depth -- %s; stopped, nothing pushed" % (
            label, g.hit["along_n"] if g.hit["kind"] == "along" else g.hit["across_n"],
            "back up" if g.hit["kind"] == "along" else "across", 1000 * short, check)) from e
    finally:
        if g is not None:
            g.save()


def in_step(r: Run) -> None:
    """Straight down into the opening, insert_m under its rim (written first: a stop from here comes back out). With
    force.stand.datum: by touch onto the opening's floor instead (_onto_floor)."""
    r.save(in_holder=True)
    miss = "the fingers met the block: off its opening? check the stand and the opening's centre (find-fork)"
    if bool(cfg.force.stand.get("datum", False)):
        _onto_floor(r, miss)
        return
    T = tool_at(r.h, r.R, -float(P().insert_m))
    try:
        bottomed = _into(r.arm, T, r.R, "into the opening", miss, float(cfg.force.stand.bottomed_within_m),
                         "the fingers bottomed out")
    except MoveError as e:
        # utensil.pick.torque_bottomed_within_m: the joint-torque guard's stop this close to the depth is the fingers
        # on the opening's floor, as force.stand's along stop within bottomed_within_m is (and the put-back's seated
        # by torque). Snorlax 2026-12-05..07: 6 picks stopped 0.6-1.5 mm short of a 40 mm insert, 38.8-39.7 mm under
        # the rim (the floor), each a failed pick before. Higher up: a miss, as before. null: every torque stop fails.
        within = P().get("torque_bottomed_within_m", TORQUE_BOTTOMED_WITHIN_M)
        short = float((r.arm.tool()[0] - np.asarray(T, float)) @ np.array([0.0, 0.0, 1.0]))
        if within is None or "torque stepped" not in str(e) or short > float(within):
            raise
        log.info("    the fingers bottomed out %.1f mm above its depth (the joint torques: %s)", 1000 * short,
                 str(e).split("STOPPED: ", 1)[-1].split(" -- ")[0])
        record.event("stop_meant", label="into the opening", done="bottomed (torque)", short_m=short)
        bottomed = True
    if bottomed:
        _off_the_floor(r, miss)


def _off_the_floor(r: Run, miss: str) -> None:
    """utensil.pick.bottomed_rise_m: after the fingers bottomed out (a stop on the opening's floor, by force or by the
    joint torques), straight up this far before they open, the torque guard off (away: backing off a contact). The
    stop leaves the arm pressed on the floor -- joint 2 unloaded ~3.5 N.m, the arm 1.6-2.0 mm past where the floor
    was first felt at 25 mm/s -- and the lift's first millimetres let that go as a 4-5 N.m step the lift's torque
    guard (guards.torque_step_nm.fork, 3.0) reads as contact: Snorlax 2026-12-04 06:43 (force-bottomed) and 12-07
    20:38/20:39 (torque-bottomed), each lift stopped 4-5 mm up, and the recovery's way back down stopped on the floor
    too. Lifts that started free (12-04 06:20-06:34 at insert_m 0.032, 12-07 20:40) never stepped 3 N.m. The default
    is that run-past plus the CAD's 2 mm floor gap (force.stand.floor_gap_m: the tips' ridge in the socket's groove).
    0: none (as before 0.8.43)."""
    rise = float(P().get("bottomed_rise_m", BOTTOMED_RISE_M) or 0.0)
    if rise <= 0:
        return
    T0 = np.asarray(r.arm.tool()[0], float)
    _straight(r.arm, T0 + rise * np.array([0.0, 0.0, 1.0]), r.R, float(P().insert_mps), "off the opening's floor",
              miss, away=True)
    log.info("    up %.1f mm off the opening's floor before the fingers open (the stop's press let go)", 1000 * rise)
    record.event("off_the_floor", rise_m=rise)


def _onto_floor(r: Run, miss: str) -> None:
    """force.stand.datum: down into the opening by touch (force.touch, its moving baseline) onto its floor. Fast
    (datum_fast_mps, against a short baseline) to slow_last_m above the floor the finder implies (its rim less the
    opening's depth), then slow (datum_mps) to extra_m past it: the floor where the force back up first changes by
    force.touch.along_n. Met in the fast part (more than slow_last_m above the floor: the block's top, or the walls),
    or across the way (jammed): a miss, backed off, refused. Then up floor_gap_m from where the force first rose: the
    fingers open there, their tips floor_gap_m over the floor (the CAD's SOCK_FLOOR_GAP, 2 mm: 36 mm under the block's
    top, where the tips' ridge seats in the socket's groove).
    The floor (the fingertips where the force first rose, not where the arm stopped) and the hold's height kept in
    utensil_state.json: socket_floor, held_tool_z (the put-back seats the block there). Nothing met by extra_m past:
    refused (datum_fallback: back up to insert_m under the rim, as without the datum, reported)."""
    S, p = cfg.force.stand, P()
    z0 = float(r.arm.tool()[0][2])
    depth = float(r.h.depth_m)
    if not math.isfinite(depth):                        # (SAM3 with no depth inside: the ruler's, else the CAD's)
        from rammp_feeding.blue_rim import SOCKET_DEPTH
        known = p.get("opening_m", None)
        depth = float(known[2]) if known is not None else SOCKET_DEPTH
    floor = float(tool_at(r.h, r.R, -depth)[2])
    to_floor = z0 - floor
    slow = min(float(S.slow_last_m), to_floor)
    fast_mps = S.get("datum_fast_mps", None)
    kw = dict(across_n=float(S.across_n), inside=("stand",), impedance=p.get("impedance", None),
              torque_limit=float(cfg.guards.torque_step_nm.fork))
    try:
        if fast_mps is not None and to_floor - slow > 0.001:
            far = to_floor - slow                       # (any contact here is early: min_travel past its end)
            force.touch(r.arm, DOWN, far, "into the opening", mps=float(fast_mps), along_n=float(cfg.force.touch.along_n),
                        min_travel_m=far + 1.0, back_off_m=float(S.floor_gap_m), baseline_s=S.get("fast_baseline_s"),
                        **kw)
            go, least = slow + float(S.extra_m), 0.0
        else:
            go, least = to_floor + float(S.extra_m), to_floor - slow
        t = force.touch(r.arm, DOWN, go, "onto the opening's floor", mps=float(S.get("datum_mps", None) or
                                                                              p.insert_mps),
                        along_n=float(cfg.force.touch.along_n), min_travel_m=least, back_off_m=float(S.floor_gap_m),
                        **kw)
    except MoveError as e:
        raise MoveError("%s -- %s; nothing pushed" % (e, miss)) from e
    if t is None:
        if not bool(S.get("datum_fallback", False)):
            raise MoveError("the fingers met no floor %.0f mm past where the finder puts it (z %.4f): the rim read high, "
                            "or the opening deeper than %.0f mm -- stopped there, nothing pushed; check the stand "
                            "(force.stand.datum_fallback: the computed depth instead)" % (
                                1000 * float(S.extra_m), floor, 1000 * depth))
        log.warning("    the fingers met no floor %.0f mm past where the finder puts it: back up to insert_m under "
                    "the rim (force.stand.datum_fallback), nothing kept", 1000 * float(S.extra_m))
        _straight(r.arm, tool_at(r.h, r.R, -float(p.insert_m)), r.R, float(p.insert_mps), "up to the computed depth",
                  miss, away=True)
        return
    finder = float(r.h.centre[2] - depth)
    under = float(r.h.centre[2] - t.tip_at[2])
    log.info("    the opening's floor at z %.4f, %.1f mm under the rim, %+.1f mm from the finder's (its rim %.4f less "
             "%.0f mm); up %.1f mm", t.tip_at[2], 1000 * under, 1000 * (t.tip_at[2] - finder), r.h.centre[2],
             1000 * depth, 1000 * float(S.floor_gap_m))
    from rammp_feeding.config import persist
    persist("utensil_state.json", socket_floor=dict(z=round(float(t.tip_at[2]), 5), xy=[round(float(v), 5) for v in
                                                    t.tip_at[:2]], finder_z=round(finder, 5),
                                                    depth_m=round(under, 5), overtravel_m=round(t.overtravel_m, 5),
                                                    t=time.time()),
            held_tool_z=round(float(r.arm.tool()[0][2]), 5))
    record.event("socket_floor", z=float(t.tip_at[2]), finder_z=finder, depth_m=under,   # (under the rim as found:
                 overtravel_m=t.overtravel_m)                                         # Snorlax 41 mm, the CAD 38)


def hold_step(r: Run) -> None:
    """The fingers opened in the opening: its walls stop them -- the hold (where the arm node serves their position,
    refused unless they stopped lock_margin short of open: else nothing held them, closed again first)."""
    p = P()
    at = _grip(r.g, float(p.gripper_open))
    S = p.get("hold_settle", None)
    if at is not None and S is not None and float(S.window_s) > 0:
        first = at
        at, still = settled_fingers(r.g.position, float(S.window_s), float(S.band), float(S.timeout_s))
        at = first if at is None else at                     # (no re-read served: the one reading, as before)
        if not still:
            _grip(r.g, closed())
            raise MoveError("the fingers still moving %.1f s after they first stopped (%.2f, now %.2f): not held by the "
                            "opening's walls; closed again, the arm where it is" % (float(S.timeout_s), first, at))
    if at is None:
        log.info("    the arm node serves no gripper position: the hold is not checked")
    elif at < float(p.gripper_open) + float(p.lock_margin):
        _grip(r.g, closed())
        raise MoveError("the fingers opened fully (%.2f): nothing held them -- not in the opening; closed again, the "
                        "arm where it is (the next pick or put comes straight back up first)" % at)
    else:
        log.info("    the fingers stopped at %.2f (open: %.2f): held by the opening's walls", at, float(p.gripper_open))
    save_state(dict(state(), holding=True, held_at=at))


class LiftRecovered(MoveError):
    """The lift stopped with the block still in its stand, and the engine let go by itself: back down onto the seat,
    the fingers closed, out of the opening (utensil.pick.lift_recover). The fork is on its stand: a pick may retry."""


def lift_step(r: Run) -> None:
    """Straight up lift_m from where the fingers held it: the block off its seat. A stop (the drag guard,
    force.stand.lift_n, or the joint-torque guard) under lift_recover.max_risen_m up: _lift_back."""
    p = P()
    r.arm.hold(_fork(r.arm, r.h.centre))
    T_hold = r.arm.tool()[0]
    lim = cfg.force.stand.get("lift_n", None)
    g = None if lim is None else force.ForceGuard(r.arm.robot, "lift the fork", limit_n=float(lim),   # (a change:
                                                  baseline_s=cfg.force.touch.get("baseline_s", None)).start()   # drift)
    try:
        _straight(r.arm, tool_at(r.h, r.R, float(p.lift_m) - float(p.insert_m)), r.R, float(p.lift_mps),
                  "lift the fork", "the block snug in the stand, or the lift dragging the stand: check it", guard=g)
    except MoveError as e:
        drag = g is not None and g.hit is not None
        if g is not None:
            g.save()
            g = None
        _lift_back(r, T_hold, e)                       # (raises LiftRecovered once let go; returns where it could not)
        if not drag:
            raise
        raise MoveError("%s -- the block snug in the stand, dragging it? Stopped, the fingers still in the block: check "
                        "the stand" % e) from e
    finally:
        if g is not None:
            g.save()
    save_state(dict(state(), holding=True, in_holder=False, lifted_joints=[float(v) for v in r.arm.q()]))


def _lift_back(r: Run, T_hold, why: MoveError) -> None:
    """utensil.pick.lift_recover (on): the lift stopped -- the drag guard or the joint-torque guard -- under
    max_risen_m above the hold, the block still in its stand: back down to where the fingers held it (the put-back's
    seat move, _into), the fingers closed and checked let go (the put-back's release_step), out of the opening (its
    up_step); then LiftRecovered (a pick may retry). Returns (today's stop and message) when off, risen further, or
    the recovery itself stopped or the fingers did not read as let go -- the arm where that left it."""
    L = P().get("lift_recover", None)
    if L is None or not bool(L.get("use", False)):
        return
    if "torque" not in str(why) and "STOPPED" not in str(why):
        return                                         # (a planner or driver failure: not a stop on the stand)
    risen = float(r.arm.tool()[0][2] - T_hold[2])
    if risen > float(L.max_risen_m):
        log.info("    the lift stopped %.0f mm up: past lift_recover.max_risen_m (%.0f) -- not let go by itself",
                 1000 * risen, 1000 * float(L.max_risen_m))
        return
    log.info("    the lift stopped %.1f mm up, the block in its stand: back down, let go, out (utensil.pick.lift_recover)",
             1000 * risen)
    try:
        r.arm.hold(_fork(r.arm, r.h.centre))
        try:
            _into(r.arm, np.asarray(T_hold, float), r.R, "back onto the seat", "the block met the stand on the way "
                  "back down", float(P().seat_tol_m), "seated")
        except MoveError as e3:                        # (the put-back's rule, lower_step: the holder took the weight)
            short = float(r.arm.tool()[0][2] - T_hold[2])
            if "torque" not in str(e3) or short > float(P().seat_tol_m):
                raise
            log.info("    seated %.1f mm above the hold (the joint torques: the holder took the fork's weight)",
                     1000 * short)
            record.event("stop_meant", label="back onto the seat", done="seated (torque)", short_m=short)
        release_step(r)
        up_step(r)
    except MoveError as e2:
        log.warning("    the lift's recovery stopped: %s", e2)
        record.event("lift_recovered", ok=False, risen_m=risen, why=str(why)[:300], stopped=str(e2)[:300])
        return
    record.event("lift_recovered", ok=True, risen_m=risen, why=str(why)[:300])
    raise LiftRecovered("the lift stopped %.0f mm up (%s); the fork was put back on its stand and let go, the fingers "
                        "out of the opening -- retry pick_up_fork (check the stand first if it stops again)"
                        % (1000 * risen, str(why)[:160]))


def out_step(r: Run) -> None:
    """Clear of the holder, a firm hold for the meal (hold_force). A side holder: first straight out through its open
    side (slide_m), then fork_look again and the seat kept in its strip's frame (and where the fork hangs in the
    camera's frame), for the put-back to find wherever the stand is then. A top holder keeps the opening it was
    picked from as its seat."""
    p = P()
    if not top():
        _straight(r.arm, r.arm.tool()[0] + float(p.slide_m) * open_side(r.h), r.R, float(p.lift_mps),
                  "out of the holder's open side", "the fork caught on the holder: check the stand")
    at = _grip(r.g, float(p.gripper_open), float(p.hold_force))   # a firm hold: the meal's moves don't shift it
    save_state(dict(state(), held_meal_at=at))         # (where it put the fingers: feed's held_check compares with it)
    _rise_clear(r)
    if top():
        if back_look_on():                             # (the empty holder seen from the put-back's look pose: the
            r.step("seat", 0.7, "Looking at the empty holder")     # put-back compares with it, the pose's own error out)
            try:
                E, a, known = _rim_reading(r, like=r.h.long_axis)
                rec = rim_record(r.h, r.R, E, a, known)
                log.info("    the opening from the lip: along %.1f, across %.1f, up %.1f mm (the CAD: 0, -12.0, 1.5)",
                         *(1000 * np.array([rec["along"], rec["across"], rec["up"]])))
                save_state(dict(state(), rim=rec))
            except MoveError as e:
                log.warning("    the empty holder not seen after the pick (%s): the put-back will place the fork from "
                            "the CAD's offset", e)
        return
    r.step("seat", 0.7, "Looking at the empty holder")
    r.arm.travel(scene.captured("fork_look"), "to fork_look")
    E, a = sensing.now().strip(r.robot, r.arm, r.out, toward=r.h.centre)
    rec = seat_record(r.h, r.R, E, a)
    log.info("    the seat from the strip's post end: along %.1f, across %.1f, up %.1f mm (as utensil.pick."
             "seat_in_strip_m)", *(1000 * np.array([rec["along"], rec["across"], rec["up"]])))
    px = sensing.now().fork_px(r.robot)
    if px is None:
        log.info("    the fork in the fingers: not seen (%s) -- the put-back cannot check it", ", ".join(P().fork_prompts))
    save_state(dict(state(), seat=dict(rec, fork_px=px)))


def _rise_clear(r: Run) -> None:
    """utensil.pick.home_rise_m (0: none, as before): the fork held and clear of the holder, straight up this much more
    (home_rise_mps, null: lift_mps) before the first planned move -- a plan that starts with the block just over the
    holder can drag it or be refused."""
    p = P()
    up = float(p.get("home_rise_m", 0.0) or 0.0)
    if up <= 0.0:
        return
    mps = float(p.get("home_rise_mps", None) or p.lift_mps)
    T, R = r.arm.tool()
    t0 = time.time()
    _straight(r.arm, T + np.array([0.0, 0.0, up]), R, mps, "rise clear of the holder",
              "the fork caught on the holder: check the stand")
    record.event("home_rise", m=up, mps=mps, seconds=round(time.time() - t0, 2))


class ForkLost(MoveError):
    """utensil.pick.held_check: the fingers no longer where the hold put them -- the fork not in them."""


def held_check_on() -> bool:
    """utensil.pick.held_check.use (off by default), with the fork picked from its stand (utensil.pick.use)."""
    return used() and bool((P().get("held_check", None) or {}).get("use", False))


HOW_ON = ("pick the fork up (pick_up_fork, rammp pick-fork); or, with the fork placed in the fingers by hand, "
          "rammp gripper open (the fingers opened on its block: the fork held)")


def check_held(read: Callable[[], Optional[float]] | None, where: str, on: bool | None = None,
               then: str = "stopped, nothing taken to the face") -> None:
    """utensil.pick.held_check: the fork still in the fingers -- before the plunge, the swing and the approach, and
    after the bite (the block can slide off open fingers in the scoop, or as the arm leaves the mouth); and, with
    held_check.put_down (on by default), before the put-back moves toward the holder. The fingers' position now (read)
    against where the firm hold put them after the pick (utensil_state.json held_meal_at, else the hold's held_at):
    more than held_check.tol off, or open within lock_margin of gripper_open (the hold's own rule: nothing holds them;
    judged with no position kept from the pick too), ForkLost (kept in the state: lost); then: what was done about it,
    for the message. on: the switch (None: held_check.use). Off, the fork put in by hand (utensil.pick.use false), no
    position served: not checked (logged). Each check an event (fork_held)."""
    if not (held_check_on() if on is None else (used() and on)):
        return
    p, s = P(), state()
    tol = float((p.get("held_check", None) or {}).get("tol", 0.05))
    if not s.get("holding"):
        record.event("fork_held", where=where, ok=False, why="not holding")
        raise ForkLost("%s: the utensil's state says the fork is not in the gripper (utensil.pick.held_check) -- %s; "
                       "%s" % (where, then, HOW_ON))
    ref = s.get("held_meal_at", s.get("held_at"))
    at = None if read is None else read()
    if at is None:
        log.info("    the fork in the fingers %s: not checked (no position served now)", where)
        record.event("fork_held", where=where, ok=None, at=None, ref=ref)
        return
    open_ = float(at) < float(p.gripper_open) + float(p.lock_margin)
    off = None if ref is None else abs(float(at) - float(ref))
    ok = not open_ and (off is None or off <= tol)
    record.event("fork_held", where=where, ok=ok, at=float(at), ref=ref, tol=tol)
    if ok:
        log.info("    the fork in the fingers %s: at %.2f (%s)", where, at,
                 "no position kept from the pick: not open" if ref is None else "held at %.2f" % ref)
        return
    save_state(dict(s, lost=dict(where=where, at=float(at), ref=ref, t=time.time())))   # (holding kept: a false
    # alarm must not have the next pick close the fingers on the fork; rammp gripper close marks it gone)
    raise ForkLost("%s: the fingers are at %.2f%s%s: the fork is not in them -- %s; find the fork: %s" % (
        where, at, "" if ref is None else ", held at %.2f after the pick (at most %.2f off, utensil.pick.held_check."
        "tol)" % (ref, tol), "; open: nothing holds them" if open_ else "", then, HOW_ON))


def put_down_check_on() -> bool:
    """utensil.pick.held_check.put_down (on by default): the put-back refused, before it moves, where the fingers read
    as not holding the fork."""
    return bool((P().get("held_check", None) or {}).get("put_down", True))


def back_step(r: Run) -> None:
    """Over the seat at the lift's height, the fingers soft again (a firm hold drags the holder). A top holder: the
    planned path back to where the lift ended over the opening it was picked from. A side holder: fork_look, the
    strip found and the seat placed from it (refused when the stand moved or turned past max_stand_move_m /
    max_stand_turn_deg, or the fork hangs more than grip_shift_tol_m from where it hung at the pick), a planned path
    beside the open side, straight in through it."""
    p, s = P(), state()
    if s.get("lifted_joints") and max_step(r.arm.q(), s["lifted_joints"]) <= float(cfg.motion.near_pose_deg):
        r.load()                                       # (lifted, never moved on: straight back down)
        r.arm.hold(_fork(r.arm, r.h.centre))
        _grip(r.g, float(p.gripper_open))
        return
    if top():
        if not s.get("lifted_joints"):
            raise MoveError("where the fork was picked from is not known -- put it back by hand (rammp gripper close)")
        r.load()
        r.arm.hold(_fork(r.arm, r.h.centre))
        if back_look_on():
            _back_to_seen_holder(r, s)
            return
        r.step("place", 0.2, "Taking the fork back to its holder")
        _or_via_look(r.arm, lambda: _back(r.arm, s["lifted_joints"], "back over the holder"))
        _grip(r.g, float(p.gripper_open))
        return
    if not s.get("seat"):
        raise MoveError("where the fork's seat is on its stand is not known -- put it back by hand "
                        "(rammp gripper close)")
    r.arm.hold(_fork(r.arm, Hole.from_json(s["seat"]["hole"]).centre))
    r.step("place", 0.1, "Finding the fork's stand")
    from rammp_feeding.cli import home_tilt_cap
    _back(r.arm, scene.captured("fork_look"), "to fork_look", tilt_cap=home_tilt_cap(r.arm.q()))
    E, a = sensing.now().strip(r.robot, r.arm, record_dir("put_fork"), like=s["seat"]["a"])
    then, now = s["seat"].get("fork_px"), sensing.now().fork_px(r.robot)
    if then is None or now is None:
        log.info("    the fork in the fingers: not seen %s -- not checked", "at the pick" if then is None else "now")
    else:
        moved = (math.hypot(now[0] - then[0], now[1] - then[1])               # (pixels, at the tines' depth)
                 * float(cfg.utensil.glass_to_tip_m) / float(r.arm.cam.colour.fx))
        log.info("    the fork in the fingers: %.1f mm from where it hung at the pick (its tines' depth)", 1000 * moved)
        if moved > float(p.grip_shift_tol_m):
            raise MoveError("the fork has moved %.1f mm in the fingers since the pick (its tines, at most %.1f): the "
                            "block would land off its seat -- seat the fork in the fingers by hand, or put it back by "
                            "hand (rammp gripper close)" % (1000 * moved, 1000 * float(p.grip_shift_tol_m)))
    r.h, r.R, open_dir = seat_now(s["seat"], E, a)
    r.arm.hold(_fork(r.arm, r.h.centre))
    over = tool_at(r.h, r.R, float(p.lift_m) - float(p.insert_m))
    q0 = r.arm.q()
    seeds = [s.get("lifted_joints", q0), q0] + [list(np.asarray(q0) + [0, 0, 0, 0, 0, 0, t]) for t in (180.0, -180.0)]
    q_in = max((v for v in (r.arm.ik(over + float(p.slide_m) * open_dir, r.R, sd) for sd in seeds) if v is not None),
               key=r.arm.margin, default=None)
    if q_in is None:
        raise MoveError("beside the holder's open side is out of the arm's reach -- put the fork back by hand")
    r.step("place", 0.3, "Taking the fork back to its stand")
    r.arm.travel(q_in, "beside the holder's open side")
    _grip(r.g, float(p.gripper_open))
    _straight(r.arm, over, r.R, float(p.lift_mps), "in through the open side",
              "the fork met the holder: check the stand")
    log.info("    over the seat: the opening's centre (%.4f %.4f %.4f)", *r.h.centre)
    r.save(lifted_joints=[float(v) for v in r.arm.q()])


def _back_to_seen_holder(r: Run, s: dict) -> None:
    """utensil.pick.back_look: a planned path to back_look.pose, the empty holder's lip found, the opening placed from
    it (from the pick's look at it, else the CAD's offset) and refused when the holder moved or turned past back_look's
    limits; then a planned path to over it at the lift's height, the fingers soft again."""
    p = P()
    r.step("place", 0.1, "Looking at the fork's holder")
    E, a, known = _rim_reading(r, like=(s.get("rim") or {}).get("a", r.h.long_axis))
    rec = s.get("rim")
    if rec and not (known and rec.get("notch")) and float(np.asarray(a) @ np.asarray(rec["a"])) < 0:
        a = -a                                         # (the notch not seen at one of the looks: the way round nearer)
    if rec and not (known and rec.get("notch")):
        log.info("    the notch not seen %s: the lip's long side taken the way round nearer the pick's",
                 "now" if not known else "at the pick")
    if rec:
        r.h, r.R = seat_at_rim(rec, E, a, r.R)
    elif known:
        log.warning("    no look at the empty holder from the pick: the opening placed from the lip by the CAD's offset")
        r.h, r.R = seat_from_cad(r.h, r.R, E, a)
    else:
        raise MoveError("the empty holder's notch is not seen and there is no look at it from the pick: which way round "
                        "it stands is not known -- put the fork back by hand (rammp gripper close)")
    r.arm.hold(_fork(r.arm, r.h.centre))
    over = tool_at(r.h, r.R, float(p.lift_m) - float(p.insert_m))
    q0 = r.arm.q()
    seeds = [s["lifted_joints"], q0] + [list(np.asarray(q0) + [0, 0, 0, 0, 0, 0, t]) for t in (180.0, -180.0)]
    q_over = max((v for v in (r.arm.ik(over, r.R, sd) for sd in seeds) if v is not None), key=r.arm.margin, default=None)
    if q_over is None:
        raise MoveError("over the holder where it is now is out of the arm's reach -- put the fork back by hand")
    r.step("place", 0.3, "Taking the fork back to its holder")
    _or_via_look(r.arm, lambda: r.arm.travel(q_over, "back over the holder"))
    _grip(r.g, float(p.gripper_open))
    log.info("    over the holder: the opening's centre (%.4f %.4f %.4f)", *r.h.centre)
    r.save(lifted_joints=[float(v) for v in r.arm.q()])


def lower_step(r: Run) -> None:
    """Straight down onto the seat: the guard's stop within seat_tol_m of the seat's depth is the holder taking the
    fork's weight (seated); higher, the block is on something else."""
    p = P()
    r.save(in_holder=True)
    seat = tool_at(r.h, r.R, -float(p.insert_m))
    held = state().get("held_tool_z")
    if bool(cfg.force.stand.get("datum", False)) and held is not None:   # (where the hold was: the block on its seat)
        log.info("    the seat where the pick held the block: z %.4f (the finder's %.4f)", float(held), seat[2])
        seat[2] = float(held)
    try:
        _into(r.arm, seat, r.R, "into the stand", "the block met the stand: off its place? check the stand",
              float(p.seat_tol_m), "seated")
    except MoveError as e:
        short = float(r.arm.tool()[0][2] - seat[2])
        if "torque" not in str(e) or short > float(p.seat_tol_m):
            raise
        log.info("    seated %.0f mm above the seat's depth (the holder took the fork's weight)", 1000 * short)
        record.event("stop_meant", label="into the stand", done="seated (torque)", short_m=short)


def release_step(r: Run) -> None:
    """The fingers closed: they let go -- refused unless they closed at least lock_margin from where the walls held
    them (held_at; or from open): in some blocks the fork's handle between them stops them short of closed."""
    p = P()
    at = _grip(r.g, closed())
    S = p.get("hold_settle", None)
    if at is not None and S is not None and float(S.window_s) > 0:   # (closed and still before the arm rises: closing
        first = at                                                   # yet, the tips' ridge lifts the block with them)
        at, still = settled_fingers(r.g.position, float(S.window_s), float(S.band), float(S.timeout_s))
        at = first if at is None else at
        if not still:
            raise MoveError("the fingers still closing %.1f s after the gripper stopped (%.2f, now %.2f): not risen, "
                            "the ridge would lift the block -- the arm where it is" % (float(S.timeout_s), first, at))
    held_at = state().get("held_at")
    least = (float(p.gripper_open) if held_at is None else float(held_at)) + float(p.lock_margin)
    if at is None:
        log.info("    the arm node serves no gripper position: the release is not checked")
    elif at < least:
        raise MoveError("the fingers did not close (%.2f, at least %.2f): still in the block -- the arm where it is"
                        % (at, least))
    else:
        log.info("    the fingers closed to %.2f: let go", at)
    save_state(dict(state(), holding=False))
    r.arm.hold(AtStand(r.h.centre))


class BaseMoved(MoveError):
    """The chair driven since the fork's pick (utensil.pick.base_moved, ros.mib_status): the put-back, which goes to
    where the pick was in the arm's base frame, refused before it moves."""


def _bm():
    return P().get("base_moved", None) or {}


def base_moved_on() -> bool:
    """utensil.pick.base_moved.use (on by default)."""
    return bool(_bm().get("use", True))


class DriveWatch:
    """How far the chair has been driven, from the MIB's ground speed (MibStatus.speed, about 2 Hz): a sample counts
    only once the speed has stayed at least min_speed_mps for more than min_s (the run's distance from its start then
    added);
    parked it reads 0 and nothing adds up. total() is the distance so far (None: no status seen, or none for stale_s);
    a caller keeps total() at the pick and compares it at the put-back. feed() from the node's subscription; thread
    safe; never the odometry's pose (parked, /base/odom wanders centimetres and degrees: 2026-12-08)."""

    def __init__(self, min_speed_mps: float = 0.03, min_s: float = 0.5, stale_s: float = 3.0):
        import threading
        self.min_speed, self.min_s, self.stale_s = float(min_speed_mps), float(min_s), float(stale_s)
        self._lock = threading.Lock()
        self._total, self._run_s, self._pending, self._last = 0.0, 0.0, 0.0, None

    def feed(self, speed: float, t: float) -> None:
        with self._lock:
            dt = 0.0 if self._last is None else max(0.0, min(float(t) - self._last, 1.0))
            self._last = float(t)
            v = abs(float(speed))
            if v >= self.min_speed:
                self._run_s += dt
                self._pending += v * dt
                if self._run_s > self.min_s:              # (more than min_s: at 2 Hz, two statuses in a row)
                    self._total += self._pending
                    self._pending = 0.0
            else:
                self._run_s, self._pending = 0.0, 0.0

    def total(self, now: float | None = None) -> float | None:
        with self._lock:
            if self._last is None or (now if now is not None else time.monotonic()) - self._last > self.stale_s:
                return None
            return self._total


def driven_why(at_pick: float | None, now: float | None) -> str | None:
    """Why the put-back must not go blind: the chair driven further than utensil.pick.base_moved.max_m since the pick
    (DriveWatch.total() then and now); None where it was not, where either is not known, or the check is off."""
    if not base_moved_on() or at_pick is None or now is None:
        return None
    d, top = float(now) - float(at_pick), float(_bm().get("max_m", 0.02))
    if d <= top:
        return None
    return ("the chair was driven %.0f mm since the fork was picked (the MIB's ground speed; at most %.0f mm: "
            "utensil.pick.base_moved) -- its holder is not where the put-back would go; the put-back refused before it "
            "moved" % (1000 * d, 1000 * top))


def release_by_hand(g: Gripper) -> Optional[float]:
    """The screen's Release the fork (a put-back that cannot go where the pick was): the fingers to the closed position
    (closed(), as the put-back's own release) at the stand's low force (utensil.pick.gripper_force, never more), and
    nothing else moves; the fork's state cleared (not held, no stand kept: the next pick finds the holder anew). The
    person holds the fork and puts it in its holder by hand. Where the fingers stopped (None: not served)."""
    at = _grip(g, closed())
    save_state(dict(holding=False))
    record.event("fork_released_by_hand", at=at, closed=closed(), force=float(P().gripper_force))
    log.info("    the fingers closed to %s at force %.2f: the fork let go, to be put back by hand",
             "?" if at is None else "%.2f" % at, float(P().gripper_force))
    return at


def up_step(r: Run) -> None:
    """Straight up out of the opening, above_m over the rim (the guard off: away from the stand)."""
    _straight(r.arm, tool_at(r.h, r.R, float(P().above_m)), r.R, float(P().lift_mps), "out of the opening",
              "the fingers caught the block: check the stand", away=True)
    save_state(dict(holding=False, stand=r.h.to_json()))   # (back on its stand: the next pick finds it anew; the
    record.event("fork_put_down", hole=r.h.to_json())     # world keeps the stand where it was seen)


PICK = dict(look=look_step, hover=hover_step, **{"in": in_step}, hold=hold_step, lift=lift_step, out=out_step)
PUT = dict(back=back_step, lower=lower_step, release=release_step, up=up_step)


def _steps(r: Run, steps: dict, order: tuple, start_at: str, stop_after: str) -> str:
    """Run order's steps from start_at, up to and including stop_after: the last one run."""
    run = order[order.index(start_at or order[0]):]
    if stop_after and stop_after not in run:
        raise ValueError("--stop-after %s comes before --start-at %s" % (stop_after, start_at))
    for name in run:
        steps[name](r)
        if name == stop_after:
            return name
    return run[-1]


def then_home() -> bool:
    """utensil.pick.then_home (on by default): the meal's pick ends at feeding_start. Off: where the fork was lifted
    clear of the holder, the meal's first move planned on from there."""
    return bool(P().get("then_home", True))


def pick_up(robot, arm: Arm, g: Gripper, step: Step = _no_step, out: Path | None = None, stop_after: str = "",
            start_at: str = "", home: bool = True) -> dict:
    """The fork picked up: PICK_STEPS from start_at to stop_after (the whole routine: then home). home False (the
    meal's, with utensil.pick.then_home off): the whole routine ends where the fork was lifted clear of the holder, the
    arm still holding the stand routine's fork (AtStand: the stand's column, its world), so the caller's next planned
    move leaves the holder as the move home does; no way home kept (the put-back plans)."""
    need()
    r = Run(robot, arm, g, out, _recorded(step))
    if start_at in ("", "look", "hover"):
        if holding():
            raise MoveError("the gripper already holds the fork -- rammp put-fork, or rammp gripper close to take it "
                            "off")
        recover(robot, arm)
        arm.hold(AtStand())
    else:                                              # (on from a step that stopped: its opening and orientation)
        r.load()
        arm.hold(_fork(arm, r.h.centre) if holding() else AtStand(r.h.centre))
    last = _steps(r, PICK, PICK_STEPS, start_at, stop_after)
    if stop_after:
        return dict(stopped_after=last, **({"opening_m": [round(float(v), 4) for v in r.h.centre]} if r.h else {}),
                    **({"bowl": r.bowl} if r.bowl is not None else {}))
    seen = {"bowl": r.bowl} if r.bowl is not None else {}   # (start_meal's first look: scene_camera.locate)
    record.event("fork_picked_up", hole=r.h.to_json(), then_home=bool(home))
    if not home:
        save_state({k: v for k, v in state().items() if k != "way_home"})   # (none this pick: never an older one's)
        log.info("    the fork held clear of its holder: on from here, not home (utensil.pick.then_home false)")
        return dict(holding=True, opening_m=[round(float(v), 3) for v in r.h.centre], home=False, **seen)
    step("home", 0.8, "Going home with the fork")
    _home(robot, arm)                                  # (the arm holding AtStand's fork: start_meal sets the meal's
                                                       # once the bowl is found)
    if retrace_on():
        keep_way_home(arm)
    return dict(holding=True, opening_m=[round(float(v), 3) for v in r.h.centre], **seen)


def put_down(robot, arm: Arm, g: Gripper, step: Step = _no_step, stop_after: str = "", start_at: str = "") -> dict:
    """The fork hung back on its stand: PUT_STEPS from start_at to stop_after (the whole routine: then home)."""
    need()
    r = Run(robot, arm, g, None, _recorded(step))
    if start_at in ("", "back"):
        if not holding():
            raise MoveError("the fork is not in the gripper")
        check_held(g.position, "before the put-back", on=put_down_check_on(),   # (open, empty fingers into the
                   then="not put back, nothing moved")                          # holder: never)
        recover(robot, arm)                            # (a pick stopped in the opening: its lift finished first)
    else:                                              # (on from a step that stopped: its opening and orientation)
        r.load()
        arm.hold(_fork(arm, r.h.centre) if holding() else AtStand(r.h.centre))
    last = _steps(r, PUT, PUT_STEPS, start_at, stop_after)
    if stop_after:
        return dict(stopped_after=last, opening_m=[round(float(v), 4) for v in r.h.centre])
    step("home", 0.8, "Going home")
    _home(robot, arm)
    return dict(put_down=True)


# ------------------------------------------------------------------ the put-back the way the pick came home
def retrace_on() -> bool:
    """utensil.pick.retrace_put_back (off by default): the pick's way home kept, and the put-back's first planned move
    (to fork_look, or a top holder's back over it) run as that way reversed where it still holds."""
    return bool(P().get("retrace_put_back", False))


def keep_way_home(arm: Arm) -> None:
    """The pick's planned path home (its last travel, as it ran) into the utensil's state (way_home: the joints and
    durations, the tilt cap and the world it was planned in): it outlives this Arm and a restart of the engine."""
    way = arm.last_travel
    s = {k: v for k, v in state().items() if k != "way_home"}
    if not way:
        log.info("    the way home: none to keep (no planned path ran) -- the put-back will plan")
        save_state(s)
        return
    pts, durs, tilt_cap, carrying = way[:4]
    save_state(dict(s, way_home=dict(points=[[round(float(v), 4) for v in p] for p in pts],
                                     durations=[round(float(d), 5) for d in durs], tilt_cap=tilt_cap,
                                     carrying=bool(carrying), world=stand_world()["obstacles"])))
    log.info("    the way home kept: %d points, %.1f s (utensil.pick.retrace_put_back)", len(pts), sum(durs))


def _or_via_look(arm: Arm, move: Callable[[], None]) -> None:
    """The way back over the holder (move); every plan of it refused by our tip floor (the planner keeps the arm, not
    the fork, off its boxes: 2026-12-07 campaign zf05 r0095, from food_detect_start every replan took the tip 2-6 mm
    under, 11 of 20 runs, the fork left held): up to fork_look first -- the pick's own look, high over the holder, as
    the seat's put-back goes -- and that move once more (utensil.pick.back_via_look; event fork_way_back)."""
    try:
        move()
    except PlanError as e:
        if "under the floor" not in str(e) or not P().get("back_via_look", True):
            raise
        from rammp_feeding.cli import home_tilt_cap
        log.info("    every way back over the holder under our tip floor (%s): up to fork_look first", e)
        record.event("fork_way_back", route="via fork_look", why=str(e)[:300])
        arm.travel(scene.captured("fork_look"), "up to fork_look first", tilt_cap=home_tilt_cap(arm.q()))
        move()


def _back(arm: Arm, goal, label: str, **kw) -> None:
    """The put-back's first planned move, to goal: with retrace_put_back, the pick's way home reversed (retraced) where
    it leads from here to goal, else (or with it off) the planner's path as always. Which, and why, logged and
    recorded (fork_way_back)."""
    if not retrace_on():
        arm.travel(goal, label, **kw)
        return
    why = _retraced(arm, state().get("way_home"), goal, label)
    record.event("fork_way_back", label=label, route="retraced" if why is None else "planned", why=why or "")
    if why is None:
        log.info("    %-28s the pick's own way home, reversed", label)
        return
    log.info("    %-28s planned instead: %s", label, why)
    arm.travel(goal, label, **kw)


def _retraced(arm: Arm, way: dict | None, goal, label: str) -> str | None:
    """The kept way home run reversed (Arm.retrace, its check with the fork as it is held now), then settled onto goal:
    None once run; else why not, nothing moved -- none kept; it did not start within retrace_within_deg of goal (a
    pose captured again, another stand), or the arm is not within that of where it ended; a box in the planner's world
    new or moved since the pick within retrace_clear_m of the arm along it (the planner checked the arm's links
    against the world it was planned in, not against this one); or the retrace's own check refuses it."""
    if not way:
        return "no way home kept from the pick (picked with utensil.pick.retrace_put_back off, or the state reset)"
    p = P()
    tol = float(p.get("retrace_within_deg", 5.0))
    pts = way["points"]
    if max_step(pts[0], goal) > tol:
        return "the pick's way home began %.1f deg from this move's goal (at most %.1f)" % (max_step(pts[0], goal), tol)
    if max_step(arm.q(), pts[-1]) > tol:
        return "the arm is %.1f deg from where the pick's way home ended (at most %.1f)" % (max_step(arm.q(), pts[-1]),
                                                                                           tol)
    near = _near_way(arm, pts, _new_boxes(way.get("world") or [], stand_world()["obstacles"]),
                     float(p.get("retrace_clear_m", 0.15)))
    if near:
        return near
    if not arm.retrace((pts, way["durations"], way.get("tilt_cap"), way.get("carrying", False)), label):
        return "the retrace's check refused it (logged above)"
    arm.settle(goal, label)
    return None


def _new_boxes(then: list[dict], now: list[dict]) -> list[dict]:
    """The planner's boxes now that were not in its world then, or have moved or grown since (1 mm, 0.5 deg)."""
    def same(a, b):
        return (a["name"] == b["name"] and np.allclose(a["position"], b["position"], atol=1e-3)
                and np.allclose(a["dims"], b["dims"], atol=1e-3)
                and np.allclose(a.get("rpy_deg", [0, 0, 0]), b.get("rpy_deg", [0, 0, 0]), atol=0.5))
    return [o for o in now if not any(same(o, t) for t in then)]


def _near_way(arm: Arm, pts, boxes: list[dict], clear_m: float) -> str | None:
    """Why not, where any of boxes comes within clear_m of the arm along the path pts (the arm as the line through its
    joints' frames on to the tool and its tip, a tube of that radius round it: coarse, and on the safe side of the
    links' own shape); None where none does."""
    from rammp_feeding.geometry import densify, rpy_matrix, sphere_box_clearance
    if not boxes:
        return None
    c = np.array([o["position"] for o in boxes], float)
    Rb = np.array([rpy_matrix(*np.radians(o.get("rpy_deg", [0.0, 0.0, 0.0]))) for o in boxes])
    hd = np.array([np.asarray(o["dims"], float) / 2 for o in boxes])
    thin = [pts[0]]
    for q in pts[1:]:
        if max_step(q, thin[-1]) >= 2.0:
            thin.append(q)
    for q in densify(thin + [pts[-1]], 2.0):
        poses = arm.kin.link_poses(q)
        line = [poses[j.child][:3, 3] for j in arm.kin.chain if j.child in poses] + [arm.tool(q)[0], arm.tip(q)]
        dots = np.concatenate([np.linspace(a, b, max(2, int(np.ceil(np.linalg.norm(b - a) / 0.03)) + 1))
                               for a, b in zip(line, line[1:])])
        gap = sphere_box_clearance(dots, np.full(len(dots), clear_m), c, Rb, hd)
        if gap.min() < 0:
            b = int(np.unravel_index(int(np.argmin(gap)), gap.shape)[1])
            return ("%s is new or moved since the pick, and within %.0f mm of the arm along the way (utensil.pick."
                    "retrace_clear_m)" % (boxes[b]["name"], 1000 * clear_m))
    return None


def recover(robot, arm: Arm) -> None:
    """The fingers in the opening after a stop (in_holder): straight up out of it, holding the fork to where the lift
    ends, empty to above_m over the rim (the guard off: away from the stand)."""
    s = state()
    if not s.get("in_holder"):
        return
    p = P()
    h, R = Hole.from_json(s["hole"]), np.asarray(s["R"], float)
    held = bool(s.get("holding"))
    arm.hold(_fork(arm, h.centre) if held else AtStand(h.centre))
    T, Rn = arm.tool()
    up = tool_at(h, R, float(p.lift_m) - float(p.insert_m) if held else float(p.above_m))
    if up[2] - T[2] > float(cfg.motion.arrived_m):
        _straight(arm, np.array([T[0], T[1], up[2]]), Rn, float(p.lift_mps), "lift the fork" if held else
                  "out of the opening", "check the stand", away=True)
    save_state(dict(s, in_holder=False, **({"lifted_joints": [float(v) for v in arm.q()]} if held else {})))
    arm.hold(_fork(arm, h.centre) if held else AtStand(h.centre))
