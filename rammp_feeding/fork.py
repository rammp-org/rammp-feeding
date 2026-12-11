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
        f = -math.inf
        if th is not None and ext.x[0] <= x <= ext.x[1] and ext.y[0] <= y <= ext.y[1]:
            f = float(th) + float(cfg.motion.free_space.min_tip_above_table_m)
        if self.fork:
            try:
                f = max(f, scene.tip_floor(x, y))
            except (FileNotFoundError, KeyError, ValueError):
                pass
        return f

    def push_world(self, robot) -> None:
        scene.write_world(robot, stand_world(at=self.at, raise_table=self.fork))


def stand_world(at=None, raise_table: bool = False) -> dict:
    """The planner's world while the routine runs (AtStand): the meal's without the stand's block, excluding any stale
    bowl or cup overlapping the holder at `at`. Keeps the table at its own height while empty (so fingers can descend
    to the stand) and raises it to min_tip_above_table_m while holding the fork (so holder <-> bowl transit clears
    all containers at the unified safety height)."""
    ex = None if at is None else (float(at[0]), float(at[1]), float(P().stand_radius_m))
    return scene.world(stand=False, raise_table=raise_table, exclude_near=ex)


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


def closed() -> float:
    """The fingers' closed position (into the opening, letting go): utensil.pick.gripper_closed."""
    return float(P().gripper_closed)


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
    notch: Optional[np.ndarray] = None  # level, unit: across it toward the block's notch (where seen)
    holder_offset_m: Optional[tuple[float, float]] = None  # [d_long, d_short] of opening from holder center (m)

    def to_json(self) -> dict:
        return dict(centre=[float(v) for v in self.centre], long_axis=[float(v) for v in self.long_axis],
                    size_m=[round(float(v), 4) for v in self.size_m], depth_m=round(float(self.depth_m), 4),
                    **({} if self.notch is None else {"notch": [float(v) for v in self.notch]}),
                    **({} if self.holder_offset_m is None else {"holder_offset_m": [round(float(v), 4) for v in self.holder_offset_m]}))

    @classmethod
    def from_json(cls, d: dict) -> "Hole":
        return cls(np.array(d["centre"], float), np.array(d["long_axis"], float), tuple(d["size_m"]),
                   float(d.get("depth_m", float("nan"))),
                   None if d.get("notch") is None else np.array(d["notch"], float),
                   None if d.get("holder_offset_m") is None else tuple(float(v) for v in d["holder_offset_m"]))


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


FINDERS = ("sam3", "blue", "blue_sam3", "model", "model_sam3")


def find(robot, arm: Arm, out: Path | None = None) -> Hole:
    """The opening on the fork's block, as the wrist camera sees it from here (the arm still), by utensil.pick.finder:
    sam3, blue, blue_sam3, model (learned YOLO11n-seg TensorRT), or model_sam3 (model first -> SAM3, skipping HSV blue)."""
    how = str(P().get("finder", "sam3"))
    if how == "sam3":
        return find_sam3(robot, arm, out)
    if how not in FINDERS:
        raise RuntimeError("utensil.pick.finder: %s is none of %s" % (how, ", ".join(FINDERS)))
    if how in ("model", "model_sam3"):
        try:
            return find_model(robot, arm, out)
        except (MoveError, ImportError, OSError) as e:
            if how == "model" or "deep" in str(e) or getattr(e, "hint_xy", None) is not None:
                raise
            log.info("    the learned fork-holder model refused (%s): SAM3's instead", e)
            return find_sam3(robot, arm, out)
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
    D = cam.depth_median(_depth_frames(), since, wait_s=float(p.depth_wait_s))
    record.save_image(out, prefix + "colour.jpg", rgb, quality=95)
    record.save_npy(out, prefix + "depth.npy", D)
    c = arm.cam.colour
    K = np.array([[c.fx, 0.0, c.cx], [0.0, c.fy, c.cy], [0.0, 0.0, 1.0]])
    Dc, (o, Rc) = _colour_depth(arm.cam, D), scene.camera_pose(arm, q)
    record.save_npy(out, prefix + "depth_colour.npy", Dc.astype(np.float32))   # (rammp kit replay: the finder offline)
    record.save_json(out, prefix + "camera.json", dict(K=K, o=o, Rc=Rc, joints=q, size=[c.width, c.height]))
    return rgb, Dc, K, (o, Rc), q


_FRAMES: dict = {"n": None}       # the opening finders' depth median: utensil.pick.depth_frames, or the close look's


def _depth_frames() -> int:
    """How many depth frames the opening's finders take a median of: utensil.pick.depth_frames, or near_look's while
    the meal's close look finds it (_near_find)."""
    return int(_FRAMES["n"] if _FRAMES["n"] is not None else P().depth_frames)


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
    return h


def _hole_from_dets(dets, W: np.ndarray, uv: np.ndarray, arm: Arm, q, out: Path | None, why: str,
                    rim_mask: np.ndarray | None = None, scale_z_to_opening: bool = True,
                    source: str = "SAM3") -> Hole:
    """Shared mask -> 3D Hole geometry used by both find_model() and find_sam3()."""
    from scipy.ndimage import binary_dilation
    from rammp_feeding.perception import _in
    p = P()
    lo, hi = (int(v) for v in p.rim_ring_px)
    for d in sorted(dets, key=lambda d: -d.score):
        ring = rim_mask if rim_mask is not None else (binary_dilation(d.mask, iterations=hi) & ~binary_dilation(d.mask, iterations=lo))
        z = W[_in(ring, uv), 2]
        if len(z) < int(p.min_points) and rim_mask is not None:
            ring = binary_dilation(d.mask, iterations=hi) & ~binary_dilation(d.mask, iterations=lo)
            z = W[_in(ring, uv), 2]
        if len(z):
            z = z[np.abs(z - np.median(z)) < float(p.inlier_m)]
        if len(z) < int(p.min_points):
            why = "the rim round the opening has %d depth points (at least %d)" % (len(z), int(p.min_points))
            continue
        rim_z = float(np.median(z))
        h = opening(d.mask, rim_z, arm.cam, arm, q)
        known = p.get("opening_m", None)
        if known is not None and scale_z_to_opening:
            o = scene.camera_pose(arm, q)[0]
            h = opening(d.mask, float(o[2] - (o[2] - h.centre[2]) * float(known[1]) / h.size_m[1]), arm.cam, arm, q)
        rz = rim_from_table()
        if rz is not None:
            log.info("  the rim's height from the table: %.3f (the finder's %.3f)", rz, h.centre[2])
            h = opening(d.mask, rz, arm.cam, arm, q)
        if rim_mask is not None and np.count_nonzero(rim_mask) >= 50:
            import cv2
            ft = opening(rim_mask, float(h.centre[2]), arm.cam, arm, q)
            if ft.size_m[1] >= 1.2 * max(ft.size_m[0], 1e-6):
                h.long_axis = ft.long_axis if float(ft.long_axis @ h.long_axis) >= 0.0 else -ft.long_axis
            # Record rigid opening-from-holder-center eccentricity (Fjork socket sits ~14 mm off-center away from notch)
            o_c, Rc_c = scene.camera_pose(arm, q)
            fv, fu = np.nonzero(rim_mask)
            cc = arm.cam.colour
            fd = np.stack([(fu - cc.cx) / cc.fx, (fv - cc.cy) / cc.fy, np.ones(len(fu))], 1) @ Rc_c.T
            ft_xy = o_c[:2] + fd[:, :2] * ((float(h.centre[2]) - o_c[2]) / fd[:, 2])[:, None]
            (fcx, fcy), _, _ = cv2.minAreaRect((ft_xy * 1000.0).astype(np.float32))
            c_ft = np.array([fcx, fcy], float) / 1000.0
            long2 = h.long_axis[:2] / max(float(np.linalg.norm(h.long_axis[:2])), 1e-9)
            short2 = np.array([-long2[1], long2[0]])
            diff2 = h.centre[:2] - c_ft
            d_long, d_short = float(diff2 @ long2), float(diff2 @ short2)
            if 0.005 <= abs(d_short) <= 0.025:
                h.holder_offset_m = (d_long, d_short)
                notch2 = -math.copysign(1.0, d_short) * short2
                h.notch = np.array([notch2[0], notch2[1], 0.0])
        h.centre = h.centre + np.asarray(p.look_offset_m, float)
        h.long_axis = _turn(h.long_axis, float(p.get("look_turn_deg", 0.0)))
        inside = W[_in(d.mask, uv), 2]
        h.depth_m = (float(known[2]) if known is not None else
                     float(h.centre[2] - np.median(inside)) if len(inside) >= int(p.min_points) else float("nan"))
        record.save_json(out, "opening.json", dict(h.to_json(), rim_points=len(z), inside_points=len(inside),
                                                   score=d.score, label=d.label, box=d.box, finder=source))
        log.info("  the opening at (%.3f %.3f %.3f), %.1f x %.1f mm, %.0f mm deep, its long side %.0f deg round from "
                 "x; the rim %d points, %s %.2f (%s)", *h.centre, *(1000 * np.array(h.size_m)), 1000 * h.depth_m,
                 math.degrees(math.atan2(h.long_axis[1], h.long_axis[0])), len(z), source, d.score, d.label)
        lo_m, hi_m = (np.asarray(v, float) for v in (p.min_opening_m, p.max_opening_m))
        if np.any(np.asarray(h.size_m) < lo_m) or np.any(np.asarray(h.size_m) > hi_m):
            why = ("the opening reads %.1f x %.1f mm, not within %.0f x %.0f .. %.0f x %.0f mm (utensil.pick."
                   "min_opening_m .. max_opening_m): not the holder's, or the closed fingers do not fit"
                   % (*(1000 * np.array(h.size_m)), *(1000 * lo_m), *(1000 * hi_m)))
            continue
        return h
    record.save_json(out, "opening.json", dict(centre=None, why=why, finder=source, detections=[
        dict(label=d.label, score=d.score, box=d.box) for d in dets]))
    raise MoveError(why)


def _holder_hint_xy(found: dict, W: np.ndarray, uv: np.ndarray, arm: Arm, q) -> np.ndarray | None:
    """Rough base-frame (x, y) of the fork holder from fjork_top or holder mask so hover_step can re-center over it."""
    from rammp_feeding.perception import _in
    for key in ("fjork_top", "holder"):
        if key not in found:
            continue
        mask = found[key][1]
        pts = W[_in(mask, uv)]
        if len(pts) >= 10:
            return np.median(pts[:, :2], axis=0)
        z_est = float(cfg.workspace.get("table_height_m", 0.163) or 0.163) + (0.105 if key == "fjork_top" else 0.06)
        o, Rc = scene.camera_pose(arm, q)
        v, u = np.nonzero(mask)
        if not len(u):
            continue
        c = arm.cam.colour
        d = Rc @ np.array([(float(u.mean()) - c.cx) / c.fx, (float(v.mean()) - c.cy) / c.fy, 1.0])
        if d[2] < -0.1:
            return o[:2] + d[:2] * ((z_est - o[2]) / d[2])
    return None


def find_model(robot, arm: Arm, out: Path | None = None) -> Hole:
    """Learned YOLO11n-seg fork-holder detector (fork_holder_model.py, TensorRT FP16 when built)."""
    from types import SimpleNamespace
    from rammp_feeding import fork_holder_model
    from rammp_feeding.perception import world_points
    p = P()
    q = arm.q()
    cam = robot.cameras["camera"]
    since = time.time()
    _, rgb = cam.frame(after=since)
    D = cam.depth_median(_depth_frames(), since, wait_s=float(p.depth_wait_s))
    record.save_image(out, "colour.jpg", rgb, quality=95)
    record.save_npy(out, "depth.npy", D)
    c = arm.cam.colour
    K = np.array([[c.fx, 0.0, c.cx], [0.0, c.fy, c.cy], [0.0, 0.0, 1.0]])
    o, Rc = scene.camera_pose(arm, q)
    record.save_json(out, "camera.json", dict(K=K, o=o, Rc=Rc, joints=q, size=[c.width, c.height]))
    found, said = fork_holder_model.masks(rgb, log=lambda m: log.info("  %s", m))
    log.info("  fork_holder_model: %s", said)
    W, uv, _ = world_points(arm.cam, arm, D, q)
    hint_xy = _holder_hint_xy(found, W, uv, arm, q)
    if "opening" not in found:
        err = MoveError("fork_holder_model found no opening (%s)" % said)
        if hint_xy is not None:
            err.hint_xy = hint_xy
        raise err
    sc, mask = found["opening"]
    ys, xs = np.nonzero(mask)
    box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())] if len(xs) else [0.0, 0.0, 0.0, 0.0]
    dets = [SimpleNamespace(label="opening", score=float(sc), box=box, mask=mask)]
    rim_mask = found["fjork_top"][1] if "fjork_top" in found else None
    try:
        return _hole_from_dets(dets, W, uv, arm, q, out, "fork_holder_model found no valid opening",
                               rim_mask=rim_mask, scale_z_to_opening=False, source="fork_holder_model")
    except MoveError as e:
        if hint_xy is not None:
            e.hint_xy = hint_xy
        raise


def find_sam3(robot, arm: Arm, out: Path | None = None) -> Hole:
    """The opening on the fork's block, as the wrist camera sees it from here (the arm still): SAM3's mask (below)."""
    from rammp_feeding.perception import world_points
    p = P()
    q = arm.q()
    cam = robot.cameras["camera"]
    since = time.time()
    _, rgb = cam.frame(after=since)
    D = cam.depth_median(_depth_frames(), since, wait_s=float(p.depth_wait_s))
    record.save_image(out, "colour.jpg", rgb, quality=95)
    record.save_npy(out, "depth.npy", D)
    dets = robot.detect("camera", [str(w) for w in p.prompts], float(p.score_threshold))
    W, uv, _ = world_points(arm.cam, arm, D, q)
    why = "SAM3 found no opening (%s)" % ", ".join(str(w) for w in p.prompts)
    return _hole_from_dets(dets, W, uv, arm, q, out, why, source="SAM3")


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
        seeds = _seeds(arm, hole=h)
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


def _out_of_time(t0: float, tried: int) -> bool:
    """utensil.pick.way_in_search_s (0: no limit) passed since t0: the search stops with what it has (logged)."""
    cap = float(P().get("way_in_search_s", 0.0) or 0.0)
    if cap > 0 and time.monotonic() - t0 > cap:
        log.info("    the way in: the search stopped after %.1f s (utensil.pick.way_in_search_s), %d tried", cap, tried)
        return True
    return False


def _teacher_holder_seeds(hole: Hole | None, k: int = 6) -> list[list[float]]:
    """Sim-mined high-margin Fjork holder IK seeds nearest hole (empty list when teacher_seeds.json is absent)."""
    if hole is None:
        return []
    try:
        from rammp_feeding import seeds as teacher_seeds
        yaw = _yaw(hole.long_axis)
        return teacher_seeds.nearest_seeds("fjork_holder_seeds", "fjork_hover", hole.centre[:2], yaw_deg=yaw, k=k)
    except Exception:  # noqa: BLE001
        return []


def _seeds(arm: Arm, hole: Hole | None = None) -> list[list[float]]:
    """The IK seeds over the opening, in the order tried: the arm's joints, sim-mined teacher seeds nearest the holder
    (when teacher_seeds.json is present), home's, each with the last joint turned half round either way, then a fixed
    spread (a stand at the edge of reach)."""
    seeds = []
    q_now = arm.q()
    seeds += [list(q_now)] + [list(np.asarray(q_now) + [0, 0, 0, 0, 0, 0, t]) for t in (180.0, -180.0)]
    for tq in _teacher_holder_seeds(hole, k=6):
        seeds.append(tq)
    q_home = scene.captured("home")
    seeds += [list(q_home)] + [list(np.asarray(q_home) + [0, 0, 0, 0, 0, 0, t]) for t in (180.0, -180.0)]
    return seeds + [list(v) for v in np.random.default_rng(0).uniform(-170.0, 170.0, (60, 7))]


def _down(long: np.ndarray, k: int) -> np.ndarray:
    """The fingers pointing straight down, their opening axis (tool x: k 0, y: 1) along long."""
    x, y = (long, np.cross(DOWN, long)) if k == 0 else (np.cross(long, DOWN), long)
    return np.stack([x, y, DOWN], 1)


_LINE_STEP = {"m": 0.005}          # _way_in's IK step along the lines (the search sets way_in_step_m for its own calls)


def _way_in(arm: Arm, h: Hole, R: np.ndarray, over, ends: list | None = None) -> float | None:
    """From an arm shape over the opening (over), the straight lines in and up as they run: the least margin any joint
    keeps from its limit on the way (deg), or None where the lines cannot be run (IK fails, a joint jumps). ends: a
    list, given the margins at the two ends a planned move meets (over: its goal; the lift's end: the next one's
    start). Its IK step: 5 mm, or the search's utensil.pick.way_in_step_m while _quick_way_in runs (room_in, the check
    that gates going in, always 5 mm)."""
    step_m = float(_LINE_STEP["m"])
    q, m = over, arm.margin(over)
    for a_, b_ in ((P().above_m, -P().insert_m), (-P().insert_m, P().lift_m - P().insert_m)):
        A_, B_ = tool_at(h, R, float(a_)), tool_at(h, R, float(b_))
        n = max(4, int(math.ceil(float(np.linalg.norm(B_ - A_)) / float(step_m))))
        path, _ = arm.homotopy(q, lambda s, A_=A_, B_=B_: (A_ + (B_ - A_) * s, R), n)
        if path is None:
            return None
        q, m = path[-1], min(m, min(arm.margin(p) for p in path))
    if ends is not None:
        ends[:] = [arm.margin(over), arm.margin(q)]
    return m


WAY_IN_FILE = "fork_way_in.json"   # state_dir: the last pick's way in that ran (remember_way_in)


def remember_way_in(h: Hole, R: np.ndarray, q_over, margin_deg: float) -> None:
    """The way in a pick just ran -- over the opening in this arm shape (q_over: the arm's joints there, the planner's
    shape that room_in passed), in, held, lifted -- kept with where the opening was, for the next pick's search to try
    first (way_in_seed). Its own file: the utensil's state is rewritten whole at each step. Never in the way."""
    try:
        (state_dir() / WAY_IN_FILE).write_text(json.dumps(dict(
            centre=[float(v) for v in h.centre], long_axis=[float(v) for v in h.long_axis],
            R=np.asarray(R, float).round(6).tolist(), over=[float(v) for v in q_over],
            margin_deg=round(float(margin_deg), 2), t=time.time()), indent=1))
    except OSError as e:
        log.info("    the way in not kept (%s)", e)


def way_in_seed(h: Hole, memory: dict | None = None) -> dict | None:
    """The last pick's way in (remember_way_in) where the opening now is within way_in_reuse_m of where it was then and
    its long side within way_in_reuse_deg (either way along it: the fingers' two ways round), else None
    (utensil.pick.way_in_reuse false, none kept, unreadable, or the holder moved)."""
    p = P()
    if not bool(p.get("way_in_reuse", True)):
        return None
    if memory is None:
        try:
            memory = read_json(state_dir() / WAY_IN_FILE)
        except (FileNotFoundError, ValueError):
            return None
    try:
        c, la = np.asarray(memory["centre"], float), np.asarray(memory["long_axis"], float)
        moved = float(np.linalg.norm(c[:2] - np.asarray(h.centre[:2], float)))
        turned = abs((_yaw(la) - _yaw(h.long_axis) + 90.0) % 180.0 - 90.0)
        if moved > float(p.get("way_in_reuse_m", 0.02)) or turned > float(p.get("way_in_reuse_deg", 10.0)):
            return None
        return dict(memory, over=[float(v) for v in memory["over"]], R=np.asarray(memory["R"], float))
    except (KeyError, TypeError, ValueError):
        return None


def _quick_way_in(arm: Arm, a: np.ndarray, h: Hole, k: int, longs: list | None = None) -> tuple[np.ndarray, list]:
    """utensil.pick.quick_way_in: the full search's own seeds in its own order (the arm's joints first, then home's,
    then the spread) -- after the last pick's way in where the holder has not moved (way_in_seed) -- each tried the
    fingers' own way round (a: fork_look's opening axis) and then turned half round, and the first arm shape taken that
    passes the full search's checks -- IK reaches it, the straight lines in and up run from it (_way_in), within
    near_shape_deg of the arm's joints -- keeping every joint quick_margin_deg from its limit all the way in and up, or
    quick_accept_deg (the last pick's way in: its own margin then, less 1 deg). None does: every seed tried (or
    way_in_search_s), and the full search's own pick of them (the same arm shape, the same MoveError). Logged either
    way, with how many it tried. (The arm is then planned to the pose over the opening, in the planner's own shape,
    and room_in checks the lines from there at 5 mm steps before anything goes in: what is chosen here is the way
    round.)

    Why quick_accept_deg: the margin on the way is the lift's end's (lift_m straight up, the fingers straight down: J6
    bends as the hand rises), set by where the holder is and lift_m much more than by the arm shape -- on Snorlax's
    model at its 2026-12-10 holder every one of the 30 distinct shapes kept 5.0-5.4 deg, so quick_margin_deg 6 was never
    met and every pick ran to the 8 s cap (26 tried on the robot, the best 3.08 deg). A shape past min_room_deg by a
    degree is as good as the search finds."""
    p, q_now = P(), arm.q()
    need_m = float(p.get("quick_margin_deg", 6.0))
    accept_m = min(need_m, float(p.get("quick_accept_deg", need_m) or need_m))
    near_deg = float(p.near_shape_deg)
    step_m = float(p.get("way_in_step_m", 0.005) or 0.005)
    own = 0 if float(h.long_axis @ a) >= 0 else 1      # (0: h.long_axis, the full search's first way round)
    ways = [(o, _down(h.long_axis if o == 0 else -h.long_axis, k)) for o in (own, 1 - own)]
    if longs is not None and len(longs) == 1:          # (grip_notch_side: the one way round asked for)
        ways = [(o, R) for o, R in ways if float(R[:, k] @ longs[0]) > 0]
    best, tried, t0 = None, 0, time.monotonic()
    seed_list = _seeds(arm, hole=h)
    mem = way_in_seed(h)
    firsts = []                                        # (seed index, its ways, the margin that takes it)
    if mem is not None:
        mways = [(o, R) for o, R in ways if float(R[:, k] @ mem["R"][:, k]) > 0]
        if mways:
            seed_list = [mem["over"]] + seed_list
            firsts = [(0, mways, max(float(p.min_room_deg) + 0.5, min(accept_m, float(mem["margin_deg"]) - 1.0)))]
    of = len(ways) * len(seed_list)
    for i, sd in enumerate(seed_list):
        if _out_of_time(t0, tried):
            break
        mine = next((f for f in firsts if f[0] == i), None)
        for o, R in (mine[1] if mine else ways):
            tried += 1
            over = arm.ik(tool_at(h, R, float(p.above_m)), R, sd)
            if over is None:
                continue
            if best is not None:                       # (the lift's end bounds the way's margin: one IK, not the lines)
                up = arm.ik(tool_at(h, R, float(p.lift_m) - float(p.insert_m)), R, over)
                near0 = max_step(over, q_now) <= near_deg
                if up is None or (near0, min(arm.margin(over), arm.margin(up))) <= best[0][:2]:
                    continue
            _LINE_STEP["m"] = step_m
            try:
                m = _way_in(arm, h, R, over)
            finally:
                _LINE_STEP["m"] = 0.005
            if m is None:
                continue
            near = max_step(over, q_now) <= near_deg
            take = mine[2] if mine else accept_m
            if near and m >= take:
                what = ("the last pick's way in" if mine else "seed %d %s" % (
                    i + 1 - (1 if firsts else 0), "the fingers' own way round" if o == own else "turned half round"))
                log.info("    the way in: the first fit, %s, every joint %.1f deg or more from its limit (takes %.1f; "
                         "quick_margin_deg %.1f; %d of %d tried, %.2f s)", what, m, take, need_m, tried, of,
                         time.monotonic() - t0)
                record.event("way_in", search="remembered" if mine else "first_fit", seed=i + 1, own_way=o == own,
                             margin_deg=round(m, 2), tried=tried, of=of, seconds=round(time.monotonic() - t0, 3))
                return R, over
            key = (near, m, -o, -i)                    # (the full search: the best (near, m); a tie, its first found)
            if best is None or key > best[0]:
                best = (key, R, over)
    log.info("    the way in: no arm shape keeps %.1f deg (quick_accept_deg) -- the full search's pick (%d of %d tried, "
             "%.2f s)", accept_m, tried, of, time.monotonic() - t0)
    record.event("way_in", search="full_after_first_fit", tried=tried,
                 margin_deg=None if best is None else round(best[0][1], 2), seconds=round(time.monotonic() - t0, 3))
    if best is None:
        raise MoveError(NO_WAY_IN)
    return best[1], best[2]


def room_in(arm: Arm, h: Hole, R: np.ndarray) -> float:
    """From the arm's own joints over the opening (the planner may end in its own shape there): the straight lines in
    and up as they will run keep every joint min_room_deg from its limit, else MoveError (nothing moved): a line run to
    a joint's limit leaves the arm where the driver refuses any move. Returns that least margin (deg)."""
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
    return worst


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
    check_bowl: Optional[Callable[[dict | None], None]] = None   # optional empty-gripper bowl reachability check
    visual: bool = False                                # put_down: visually re-localize the empty holder first
    near: Optional[np.ndarray] = None                   # the meal's look's holder (x, y, its top z): the close look
    near_ok: bool = False                               # ... the arm at the close look over it (near_look_step)
    near_aim: Optional[np.ndarray] = None               # ... and where that look aims (the opening must be near it)
    q_over: Optional[list] = None                       # the arm's joints over the opening, room_in passed (the pick)
    way_in_m: Optional[float] = None                    # ... and the least margin room_in found on the way in and up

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


def _bowl_from_look(r) -> bool:
    """The meal's pick (r.near: the meal's look placed the holder) with meal.bowl_from_look on: the bowl is the meal
    look's, and its reach was checked on the menu -- so a pick that falls back to fork_look reads no bowl there (about
    3 s of SAM3) and runs no pre-pick reach check on it (check_bowl(None)), as the close look does not."""
    return getattr(r, "near", None) is not None and bool(cfg.get("meal.bowl_from_look", True))


def _bowl_started(r):
    """bowl_look_started for hover_step's finds; None where the bowl comes from the meal's look (_bowl_from_look)."""
    return None if _bowl_from_look(r) else bowl_look_started(r.robot, r.arm, r.out)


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


def _close_fingers(g: Gripper) -> None:
    """The fingers closed for the opening (closed()); utensil.pick.skip_close_when_closed (on): not commanded again
    where they already read closed (within 0.03: the meal's look closed them, a put-back's release left them so).
    Not served: closed, as before."""
    if bool(P().get("skip_close_when_closed", True)):
        at = g.position()
        if at is not None and abs(float(at) - closed()) <= 0.03:
            log.info("    the fingers already closed (%.2f): not closed again", float(at))
            return
    _grip(g, closed())


def look_step(r: Run) -> None:
    """The fingers closed (they go into the opening closed: closed()); a planned path to fork_look -- or, with the meal's
    look's holder (r.near, utensil.pick.near_look), to the close look over it (near_look_step), fork_look only where
    that is out of reach or refused."""
    from rammp_feeding import acquire
    st = state()
    stand_at = (st.get("stand") or st.get("hole") or {}).get("centre")
    r.arm.hold(AtStand(stand_at))
    r.step("look", 0.05, "Looking for the fork")
    _close_fingers(r.g)
    if r.near is not None and near_look_step(r):
        return
    acquire.travel_clear(r.arm, scene.captured("fork_look"), "to fork_look", carrying=False)


def _NL() -> dict:
    d = dict(use=True, camera_above_rim_m=0.30, depth_frames=3, holder_near_m=0.08, max_off_m=0.08,
             wider_above_rim_m=0.45)
    d.update({k: v for k, v in dict(P().get("near_look", None) or {}).items() if v is not None})
    return d


def near_target(look_xyz) -> np.ndarray:
    """Where the close look aims: the opening where the last pick or put-back left it (utensil_state.json's stand) when
    the meal's look sees the holder within near_look.holder_near_m of it -- the look's own place is its outline's
    middle, 19-31 mm off the opening on Snorlax 2026-12-10 -- else the look's holder (x, y, its top)."""
    look = np.asarray(look_xyz, float)
    c = (state().get("stand") or {}).get("centre")
    if c is not None and math.hypot(float(c[0]) - look[0], float(c[1]) - look[1]) <= float(_NL()["holder_near_m"]):
        return np.asarray(c, float)
    return look


def near_look_pose(R_look: np.ndarray, target, camera_above_m: float) -> np.ndarray:
    """The tool point of the close look: fork_look's orientation (R_look: the finders' look_offset_m and look_turn_deg
    were set from it, as _center_camera_over keeps it), the wrist camera camera_above_m over target's height with its
    optical axis through target -- the opening in the middle of the image."""
    t = np.asarray(target, float)
    cam_off = R_look @ scene.cam_in_tool()
    ray = (R_look @ scene.cam_rot())[:, 2]
    if float(ray[2]) > -0.2:
        raise MoveError("fork_look's camera does not look down (its axis %.0f deg off vertical)"
                        % math.degrees(math.acos(max(-1.0, min(1.0, -float(ray[2]))))))
    o = np.array([0.0, 0.0, t[2] + float(camera_above_m)])
    o[:2] = t[:2] - ray[:2] * ((t[2] - o[2]) / float(ray[2]))
    return o - cam_off


def near_look_step(r: Run, above_m: float | None = None, label: str = "to look over the fork's holder") -> bool:
    """The meal's pick (utensil.pick.near_look.use): from wherever the arm is (the meal's look), a planned path straight
    to a close look over the holder as the meal's look placed it (near_target; near_look_pose: fork_look's orientation,
    the camera camera_above_rim_m over it, or above_m: _wider_look's) -- not up to fork_look and back down. True: there
    (r.near_ok, r.near_aim: where it aims); False: no arm shape keeps the planner's joint-limit margin there, or the
    planner refused it -- nothing moved, the caller goes to fork_look as before."""
    if not bool(_NL()["use"]):
        return False
    from rammp_feeding.arm import PlanError
    above = float(_NL()["camera_above_rim_m"]) if above_m is None else float(above_m)
    try:
        target = near_target(r.near)
        R_look = r.arm.tool(scene.captured("fork_look"))[1]
        T = near_look_pose(R_look, target, above)
    except (MoveError, FileNotFoundError, KeyError, ValueError) as e:
        log.info("    the close look over the holder: not computed (%s) -- fork_look", e)
        return False
    need = math.degrees(float(cfg.get("planner.joint_limit_margin_rad", 0.1) or 0.0)) + 1.0
    seeds = [scene.captured("fork_look"), r.arm.q()] + _teacher_holder_seeds(Hole(target, np.array([1.0, 0.0, 0.0]),
                                                                                  (0.0, 0.0)), k=2)
    qs = [q for q in (r.arm.ik(T, R_look, sd) for sd in seeds) if q is not None and r.arm.margin(q) >= need]
    if not qs:
        log.info("    the close look over the holder at (%.3f, %.3f): no arm shape %.1f deg from the joint limits -- "
                 "fork_look", *target[:2], need)
        record.event("near_look", ok=False, why="no arm shape", target=[round(float(v), 4) for v in target])
        return False
    q = max(qs, key=r.arm.margin)   # (the clearest: Snorlax's model, fork_look's seed 28 deg, meal_look's 9 deg)
    log.info("    the close look over the holder at (%.3f, %.3f, %.3f) (%s): the camera %.2f m over it",
             *target, "the meal's look" if np.allclose(target, r.near) else "the last pick's opening", above)
    try:
        r.arm.travel(q, label)
    except PlanError as e:
        log.info("    the close look over the holder refused (%s) -- fork_look", e)
        record.event("near_look", ok=False, why=str(e)[:300], target=[round(float(v), 4) for v in target])
        return False
    record.event("near_look", ok=True, target=[round(float(v), 4) for v in target],
                 joints=[round(float(v), 3) for v in q], above_m=round(above, 3))
    r.near_ok = True
    r.near_aim = np.asarray(target, float)
    return True


def _not_the_holder(r: Run, h: Hole) -> str | None:
    """Why an opening found from the close look is not the meal's holder, or None: the look is aimed at the place the
    meal's look gave the holder (r.near_aim), and an opening more than near_look.max_off_m from it is another thing
    (rammp_feeding/aimed_look.py) -- never picked from."""
    from rammp_feeding import aimed_look
    aim = getattr(r, "near_aim", None)
    if aim is None:
        return None
    d = aimed_look.off_m(h.centre[:2], aim[:2])
    if d <= float(_NL()["max_off_m"]):
        return None
    return "an opening at (%.3f, %.3f), %.0f mm from where the meal's look placed the holder (over %.0f): not it" % (
        float(h.centre[0]), float(h.centre[1]), 1000 * d, 1000 * float(_NL()["max_off_m"]))


def _wider_look(r: Run) -> bool:
    """The close look found no opening: before the captured fork_look (which faces where the holder stood when it was
    captured, not where it stands now), the same look from higher (near_look.wider_above_rim_m: more of the table in
    the picture, about fork_look's own distance from the holder) over the place the meal's look gave the holder --
    still aimed at the holder. True: the opening found from there (r.h). False: off (0), no higher than the close
    look, no such pose (no arm shape, the planner's refusal), or nothing found."""
    above = float(_NL()["wider_above_rim_m"] or 0.0)
    if above < float(_NL()["camera_above_rim_m"]) + 0.05:
        return False
    log.info("    a wider look over the holder's place, the camera %.2f m over it", float(above))
    r.near_ok = False
    if not near_look_step(r, above_m=float(above), label="to a wider look over the fork's holder"):
        return False
    found = _near_find(r)
    record.event("near_look_wider", ok=bool(found), above_m=round(float(above), 3))
    return found


def _near_find(r: Run) -> bool:
    """The opening from the close look (near_look_step): near_look.depth_frames for the rim's height (its median over
    a few thousand rim points: a few frames are plenty), no bowl read here (the meal's look placed it), and where the
    model sees the holder but not its opening, the camera re-centred over it once (_center_camera_over, as
    hover_step's). False: not found -- the caller goes to fork_look and finds it there as before."""
    T_look, R_look = r.arm.tool()
    _FRAMES["n"] = int(_NL()["depth_frames"])
    try:
        hint = None
        try:
            r.h = sensing.now().opening(r.robot, r.arm, r.out)
            why = _not_the_holder(r, r.h)
            if why is None:
                return True
        except RuntimeError as e:
            if type(e).__name__ == "Cancelled":
                raise
            hint, why = getattr(e, "hint_xy", None), e
        if hint is not None and _center_camera_over(r.arm, hint, T_look, R_look, "center over the fork holder"):
            try:
                r.h = sensing.now().opening(r.robot, r.arm, r.out)
                why = _not_the_holder(r, r.h)
                if why is None:
                    return True
            except RuntimeError as e2:
                if type(e2).__name__ == "Cancelled":
                    raise
                why = e2
        log.info("    no opening from the close look (%s) -- to fork_look, as before", why)
        record.event("near_look_find", ok=False, why=str(why)[:300])
        r.h = None
        return False
    finally:
        _FRAMES["n"] = None


def _center_camera_over(arm: Arm, xy: np.ndarray, T_ref: np.ndarray, R_ref: np.ndarray, label: str,
                        nadir: bool = False, z_target: float | None = None) -> bool:
    """Aim the wrist camera directly at base-frame `xy` on the holder rim plane (`z_target`).
    When `nadir=False` (pick): keeps `fork_look`'s orientation `R_ref` (preserving `look_offset_m`) and accounts for
    `R_ref`'s ~30-deg tilt so the tilted optical ray hits `xy` squarely instead of overshooting by ~20 cm.
    When `nadir=True` (empty-holder put-back): points tool straight down (`0 deg` tilt) directly over `xy` to
    eliminate tall black side-wall parallax."""
    cam_in_t = scene.cam_in_tool()
    if z_target is None:
        z_target = float(cfg.workspace.get("table_height_m", 0.163) or 0.163) + 0.105
    if nadir:
        x_h = np.array([float(R_ref[0, 0]), float(R_ref[1, 0]), 0.0])
        if float(np.linalg.norm(x_h)) < 1e-6:
            x_h = np.array([1.0, 0.0, 0.0])
        x_h /= float(np.linalg.norm(x_h))
        R_goal = np.column_stack([x_h, np.cross(DOWN, x_h), DOWN])
        z_goal = max(float(T_ref[2]), float(cfg.workspace.get("table_height_m", 0.163) or 0.163) + 0.36)
    else:
        R_goal = R_ref
        z_goal = float(T_ref[2])
    cam_off = (R_goal @ cam_in_t) if cam_in_t is not None else np.zeros(3)
    ray = (R_goal @ scene.cam_rot())[:, 2] if cam_in_t is not None else DOWN
    z_cam = z_goal + float(cam_off[2])
    # Place camera lens so `o + t * ray = [xy[0], xy[1], z_target]`
    if float(ray[2]) < -0.2:
        o_xy = np.asarray(xy, float)[:2] - ray[:2] * ((float(z_target) - z_cam) / float(ray[2]))
    else:
        o_xy = np.asarray(xy, float)[:2]
    T_goal = np.array([float(o_xy[0]) - float(cam_off[0]), float(o_xy[1]) - float(cam_off[1]), z_goal])
    T_now = arm.tool()[0]
    for frac in (1.0, 0.65, 0.4):
        T_try = T_now + frac * (T_goal - T_now)
        T_try[2] = z_goal
        if float(np.linalg.norm(T_try - T_now)) < 0.015 and not nadir:
            return False
        try:
            arm.straight(T_try, R_goal, float(cfg.acquisition.over_speed_mps), label)
            return True
        except MoveError:
            continue
    return False


def hover_step(r: Run) -> None:
    """The opening found from here; a planned path to its pose above_m over it (the planner's arm shape, inside its
    margins), the way in checked from the shape it ends in (room_in). From the meal's close look (r.near_ok): found
    there (_near_find), else up to fork_look and found there as before."""
    r.step("find", 0.2, "Finding the fork's holder")
    if r.near_ok:
        if _near_find(r) or _wider_look(r):
            _over_the_fork(r)
            return
        r.near_ok = False
        log.info("    the holder not found from the looks aimed at its place: the captured fork_look, as before")
        r.arm.travel(scene.captured("fork_look"), "to fork_look")
    T_look, R_look = r.arm.tool()
    bowl = _bowl_started(r)   # (beside the find: the same still frames)
    try:
        r.h = sensing.now().opening(r.robot, r.arm, r.out)
    except RuntimeError as e:
        if type(e).__name__ == "Cancelled":
            raise
        if bowl is not None:
            wait([bowl])
            bowl = None
        last_err = e
        hint = getattr(e, "hint_xy", None)
        if hint is not None:
            log.info("  holder seen off-center at (%.3f %.3f) (%s): centering camera directly above it",
                     hint[0], hint[1], last_err)
            if _center_camera_over(r.arm, hint, T_look, R_look, "center over the fork holder"):
                bowl = _bowl_started(r)
                try:
                    r.h = sensing.now().opening(r.robot, r.arm, r.out)
                except RuntimeError as e2:
                    if type(e2).__name__ == "Cancelled":
                        raise
                    last_err = e2
                finally:
                    if bowl is not None:
                        wait([bowl])
                        if r.h is None:
                            bowl = None
        if r.h is None:
            shifts = (
                ([0.0, 0.0, 0.08], "higher look for the fork"),
                ([-0.08, 0.0, 0.06], "closer higher look for the fork"),
                ([0.08, 0.0, 0.06], "farther higher look for the fork"),
                ([0.0, -0.08, 0.06], "right look for the fork"),
                ([0.0, 0.08, 0.06], "left look for the fork"),
            )
            for shift, lbl in shifts:
                try:
                    log.info("  no fork holder in view (%s): shifting %s for a wider view", last_err, shift)
                    r.arm.straight(T_look + np.array(shift, float), R_look, float(cfg.acquisition.over_speed_mps), lbl)
                except MoveError:
                    continue
                bowl = _bowl_started(r)
                try:
                    r.h = sensing.now().opening(r.robot, r.arm, r.out)
                    break
                except RuntimeError as e2:
                    if type(e2).__name__ == "Cancelled":
                        raise
                    last_err = e2
                    h2 = getattr(e2, "hint_xy", None)
                    if h2 is not None:
                        if bowl is not None:
                            wait([bowl])
                            bowl = None
                        log.info("  holder spotted at (%.3f %.3f) from wider view: centering directly above it",
                                 h2[0], h2[1])
                        if _center_camera_over(r.arm, h2, T_look, R_look, "center over the fork holder"):
                            bowl = _bowl_started(r)
                            try:
                                r.h = sensing.now().opening(r.robot, r.arm, r.out)
                                break
                            except RuntimeError as e3:
                                if type(e3).__name__ == "Cancelled":
                                    raise
                                last_err = e3
                finally:
                    if bowl is not None:
                        wait([bowl])
                        if r.h is None:
                            bowl = None
            else:
                raise last_err from None
    finally:
        if bowl is not None:                           # the arm never leaves fork_look before the bowl's frames and
            wait([bowl])                               # SAM3 are done (a find that fails waits for them too)
    r.bowl = None if _bowl_from_look(r) else bowl_from_here(r.robot, r.arm, r.h, r.out, reading=bowl)
    # If the first read was at an extreme oblique angle (>28 cm off-axis), center directly above once for a nadir read
    if not cfg.get("fakes.holder", None):
        cam_o = scene.camera_pose(r.arm, r.arm.q())[0]
        off_m = float(math.hypot(cam_o[0] - r.h.centre[0], cam_o[1] - r.h.centre[1]))
        if off_m > 0.28:
            log.info("  opening seen %.0f mm off-axis: re-centering directly above for clean top-down read", 1000.0 * off_m)
            if _center_camera_over(r.arm, r.h.centre[:2], T_look, R_look, "top-down look over the fork"):
                try:
                    r.h = sensing.now().opening(r.robot, r.arm, r.out)
                except RuntimeError as e:
                    if type(e).__name__ == "Cancelled":
                        raise
                    log.info("  top-down re-read refused (%s): keeping initial opening reading", e)
    _over_the_fork(r)


def _over_the_fork(r: Run) -> None:
    """The opening found (r.h): the bowl's check (check_bowl), the way in (insertion), a planned path to above_m over
    the opening, room_in from the arm's own joints there."""
    if r.check_bowl is not None:
        r.check_bowl(r.bowl)
    r.R, over = insertion(r.arm, r.arm.tool()[1], r.h)
    r.arm.hold(AtStand(r.h.centre))
    r.step("grasp", 0.35, "Over the fork")
    try:
        r.arm.travel(over, "over the fork", pose=True)
    except PlanError as e:
        log.info("    over the fork (pose): %s -- retrying to verified hover joints", e)
        r.arm.travel(over, "over the fork", pose=False)
    r.way_in_m = room_in(r.arm, r.h, r.R)
    r.q_over = [float(v) for v in r.arm.q()]
    tips = r.arm.tool()[0] + r.R @ fingertips_in_tool()
    log.info("    the opening's centre (%.4f %.4f %.4f); the finger ends at (%.4f %.4f %.4f), %.1f mm off it across, "
             "going in %.0f mm under the rim", *r.h.centre, *tips, 1000 * math.hypot(*(tips[:2] - r.h.centre[:2])),
             1000 * float(P().insert_m))
    save_state(dict(holding=False, in_holder=False, hole=r.h.to_json(), R=r.R.round(6).tolist(), stand=r.h.to_json()))


def _into(arm: Arm, T, R, label: str, check: str, within_m: float, done: str, mps: float | None = None) -> bool:
    """Straight down to T at insert_mps (mps: another speed; the moves into the opening and onto the seat), with
    force.stand: the force back up the way in, within_m of T, is `done` (bottomed out, seated: it ends there, True);
    higher, or across the way in (against a wall), a miss -- stopped there and reported, never pushed (within_m < 0:
    every stop a miss). False: it ran to T."""
    p = P()
    g = None
    if force.on("force.stand.use"):
        g = force.ForceGuard(arm.robot, label, axis=np.asarray(T, float) - arm.tool()[0],
                             along_n=float(cfg.force.stand.along_n), across_n=float(cfg.force.stand.across_n),
                             settle=False).start()                 # (table-side: the holder, the stand)
    try:
        _straight(arm, T, R, float(p.insert_mps if mps is None else mps), label, check,
                  impedance=p.get("impedance", None), guard=g)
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
    """Straight down into the opening, insert_m under its rim (written first: a stop from here comes back out)."""
    r.save(in_holder=True)
    miss = "the fingers met the block: off its opening? check the stand and the opening's centre (find-fork)"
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
    if r.q_over is not None:                           # (the whole way in and up ran: the next pick tries it first)
        remember_way_in(r.h, r.R, r.q_over, r.way_in_m if r.way_in_m is not None else r.arm.margin(r.q_over))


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


HOW_ON = ("pick the fork up (pick_up_fork, rammp pick-fork); or, with the fork placed in the fingers by hand, "
          "rammp gripper open (the fingers opened on its block: the fork held)")


def check_held(read: Callable[[], Optional[float]] | None, where: str, on: bool = True,
               then: str = "not put back, nothing moved") -> None:
    """utensil.pick.held_check.put_down: verify the fork is still in the fingers before the put-back moves toward the
    holder (open, empty fingers never go into the holder)."""
    if not (used() and on):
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


def visual_put_back_on() -> bool:
    """Whether put-back may visually re-localize the empty holder with fork_holder_seg.pt (on when finder uses model)."""
    return str(P().get("finder", "sam3")) in ("model", "model_sam3")


def find_empty_holder(robot, arm: Arm, out: Path | None = None, ref_hole: Hole | None = None) -> Hole:
    """Locate the empty fork holder using fork_holder_seg.pt's `holder` class, centering nadir over it first to
    eliminate side-wall parallax, then projecting the nadir mask onto rim_z and fitting minAreaRect."""
    import cv2
    from rammp_feeding import fork_holder_model
    from rammp_feeding.perception import world_points
    p = P()
    T_look, R_look = arm.tool()
    cam = robot.cameras["camera"]

    def _capture():
        q = arm.q()
        since = time.time()
        _, rgb = cam.frame(after=since)
        D = cam.depth_median(int(p.depth_frames), since, wait_s=float(p.depth_wait_s))
        found, said = fork_holder_model.masks(rgb, log=lambda m: log.info("  %s", m))
        log.info("  empty holder look: %s", said)
        W, uv, _ = world_points(arm.cam, arm, D, q)
        return rgb, D, found, said, W, uv, q

    rgb, D, found, said, W, uv, q = _capture()
    if "holder" not in found:
        for shift, lbl in (([0.0, 0.0, 0.08], "higher look for empty holder"),
                           ([-0.08, 0.0, 0.06], "closer look for empty holder"),
                           ([0.08, 0.0, 0.06], "farther look for empty holder"),
                           ([0.0, -0.08, 0.06], "right look for empty holder"),
                           ([0.0, 0.08, 0.06], "left look for empty holder")):
            try:
                arm.straight(T_look + np.array(shift, float), R_look, float(cfg.acquisition.over_speed_mps), lbl)
            except MoveError:
                continue
            rgb, D, found, said, W, uv, q = _capture()
            if "holder" in found:
                break
        if "holder" not in found:
            raise MoveError("could not see the empty fork holder (%s)" % said)

    # Center TRUE NADIR (0 deg tilt) directly above the empty holder so tall side walls don't shift centroid or yaw
    hint_xy = _holder_hint_xy({"holder": found["holder"]}, W, uv, arm, q)
    if hint_xy is not None:
        cam_o, cam_R = scene.camera_pose(arm, q)
        tilt_now = math.degrees(math.acos(max(-1.0, min(1.0, float(-cam_R[2, 2])))))
        if tilt_now > 8.0 or float(math.hypot(cam_o[0] - hint_xy[0], cam_o[1] - hint_xy[1])) > 0.06:
            log.info("  empty holder at (%.3f %.3f): moving true-nadir directly above it", hint_xy[0], hint_xy[1])
            if _center_camera_over(arm, hint_xy, T_look, R_look, "nadir look over empty holder", nadir=True):
                rgb2, D2, found2, said2, W2, uv2, q2 = _capture()
                if "holder" in found2:
                    rgb, D, found, said, W, uv, q = rgb2, D2, found2, said2, W2, uv2, q2

    record.save_image(out, "empty_holder.jpg", rgb, quality=95)
    sc, hmask = found["holder"]
    off = np.asarray(p.look_offset_m, float)
    tz = float(cfg.workspace.get("table_height_m", 0.163) or 0.163)
    if ref_hole is not None:
        rim_z = float(ref_hole.centre[2]) - float(off[2])
    else:
        rz = rim_from_table()
        if rz is not None:
            rim_z = float(rz)
        else:
            from rammp_feeding.perception import _in
            zs = W[_in(hmask, uv), 2]
            band = zs[(zs >= tz + 0.06) & (zs <= tz + 0.14)]
            rim_z = float(np.percentile(band, 90)) if len(band) >= 20 else tz + 0.105

    o, Rc = scene.camera_pose(arm, q)
    v, u = np.nonzero(hmask)
    c = arm.cam.colour
    d = np.stack([(u - c.cx) / c.fx, (v - c.cy) / c.fy, np.ones(len(u))], 1) @ Rc.T
    pts_xy = o[:2] + d[:, :2] * ((rim_z - o[2]) / d[:, 2])[:, None]
    med = np.median(pts_xy, axis=0)
    pts_xy = pts_xy[np.linalg.norm(pts_xy - med, axis=1) < 0.075]
    if len(pts_xy) < 20:
        raise MoveError("empty holder mask has too few valid pixels")
    (rcx, rcy), (rw, rh), angle = cv2.minAreaRect((pts_xy * 1000.0).astype(np.float32))
    centre_xy = np.array([rcx, rcy], float) / 1000.0
    box = cv2.boxPoints(((rcx, rcy), (rw, rh), angle))
    e0, e1 = box[1] - box[0], box[2] - box[1]
    l0, l1 = float(np.linalg.norm(e0)), float(np.linalg.norm(e1))
    aspect = max(l0, l1) / max(min(l0, l1), 1e-6)
    if aspect >= 1.15:
        long2 = (e0 / l0) if l0 >= l1 else (e1 / l1)
        long_axis = _turn(np.array([long2[0], long2[1], 0.0]), float(p.get("look_turn_deg", 0.0)))
    elif ref_hole is not None:
        long_axis = np.array(ref_hole.long_axis, float)
    else:
        long_axis = np.array([1.0, 0.0, 0.0])
    if ref_hole is not None and float(long_axis @ ref_hole.long_axis) < 0.0:
        long_axis = -long_axis
    # Apply Fjork socket eccentricity (~14.2 mm off holder center, away from the fork-neck notch)
    long2 = long_axis[:2] / max(float(np.linalg.norm(long_axis[:2])), 1e-9)
    short2 = np.array([-long2[1], long2[0]])
    d_long, d_short = (0.0, 0.0142)
    if ref_hole is not None and ref_hole.holder_offset_m is not None:
        d_long, d_short = float(ref_hole.holder_offset_m[0]), float(ref_hole.holder_offset_m[1])
    elif ref_hole is not None and ref_hole.notch is not None:
        d_short = -abs(d_short) if float(ref_hole.notch[:2] @ short2) >= 0.0 else abs(d_short)
    # Cross-check socket side (+short2 vs -short2) directly on the empty holder's continuous blue rim vs black notch
    def _edge_blue(sign: float) -> float:
        vals = []
        for t in np.linspace(-0.025, 0.025, 15):
            p2 = centre_xy + t * long2 + sign * (min(rw, rh) / 2000.0 * 0.90) * short2
            pc = Rc.T @ (np.array([p2[0], p2[1], rim_z]) - o)
            px, py = int(round(c.fx * pc[0] / pc[2] + c.cx)), int(round(c.fy * pc[1] / pc[2] + c.cy))
            if 2 <= py < rgb.shape[0] - 2 and 2 <= px < rgb.shape[1] - 2:
                patch = rgb[py - 2:py + 3, px - 2:px + 3].astype(float)
                vals.append(float((patch[:, :, 2] - patch[:, :, 0]).mean()))  # B - R (RGB order)
        return float(np.mean(vals)) if vals else 0.0
    bp, bn = _edge_blue(+1.0), _edge_blue(-1.0)
    if abs(bp - bn) > 15.0:
        d_short = abs(d_short) if bp > bn else -abs(d_short)
    socket_xy = centre_xy + d_long * long2 + d_short * short2
    known = p.get("opening_m", None)
    depth_m = float(known[2]) if known is not None else 0.046
    h = Hole(np.array([socket_xy[0], socket_xy[1], rim_z]) + off, long_axis,
             (min(rw, rh) / 1000.0, max(rw, rh) / 1000.0), depth_m,
             notch=np.array([*( -math.copysign(1.0, d_short) * short2 ), 0.0]),
             holder_offset_m=(d_long, d_short))
    log.info("  empty holder visually aligned at (%.3f %.3f %.3f), yaw %.0f deg (rect %.0fx%.0f mm, ecc %+.1f/%+.1f mm, sc %.2f)",
             *h.centre, _yaw(h.long_axis), min(rw, rh), max(rw, rh), d_long * 1000, d_short * 1000, sc)
    record.event("empty_holder_visual", hole=h.to_json(), score=round(float(sc), 3), rect_mm=[round(rw, 1), round(rh, 1)])
    return h


def back_step(r: Run) -> None:
    """Over the seat at the lift's height, the fingers soft again (a firm hold drags the holder). A top holder: the
    planned path back to where the lift ended over the opening it was picked from, OR when r.visual / lifted_joints is
    missing (e.g. chair moved or holder nudged), visually re-localizes the empty holder with fork_holder_seg.pt."""
    p, s = P(), state()
    if not r.visual and s.get("lifted_joints") and max_step(r.arm.q(), s["lifted_joints"]) <= float(cfg.motion.near_pose_deg):
        r.load()                                       # (lifted, never moved on: straight back down)
        r.arm.hold(_fork(r.arm, r.h.centre))
        _grip(r.g, float(p.gripper_open))
        return
    if top():
        use_visual = r.visual or (not s.get("lifted_joints") and visual_put_back_on())
        if use_visual and visual_put_back_on():
            ref_h = Hole.from_json(s["hole"]) if s.get("hole") else None
            ref_R = np.asarray(s["R"], float) if s.get("R") is not None else None
            r.arm.hold(_fork(r.arm, None if ref_h is None else ref_h.centre))
            r.step("place", 0.15, "Finding the empty fork holder")
            from rammp_feeding.cli import home_tilt_cap
            _or_via_look(r.arm, lambda: _back(r.arm, scene.captured("fork_look"), "to fork_look (empty holder)",
                                              tilt_cap=max(float(home_tilt_cap(r.arm.q()) or 0.0), 90.0)))
            r.h = find_empty_holder(r.robot, r.arm, record_dir("put_fork"), ref_hole=ref_h)
            R_ref = ref_R if ref_R is not None else r.arm.tool()[1]
            r.R, _ = insertion(r.arm, R_ref, r.h)
            # Keep the fork tines on the holder's notch side (never seat the Fjork 180-deg backwards into the wall!)
            flip_needed = False
            if ref_R is not None and ref_h is not None and ref_h.notch is not None and r.h.notch is not None:
                ref_sign = float(ref_R[:, 1] @ ref_h.notch)
                cur_sign = float(r.R[:, 1] @ r.h.notch)
                flip_needed = (ref_sign * cur_sign) < 0.0
            elif ref_R is not None and float(r.R[:, 0] @ ref_R[:, 0]) < 0.0:
                flip_needed = True
            if flip_needed:
                R_alt = np.column_stack([-r.R[:, 0], -r.R[:, 1], r.R[:, 2]])
                q_try = r.arm.ik(tool_at(r.h, R_alt, float(p.lift_m) - float(p.insert_m)), R_alt, r.arm.q())
                if q_try is not None:
                    r.R = R_alt
            over_T = tool_at(r.h, r.R, float(p.lift_m) - float(p.insert_m))
            q_now = r.arm.q()
            # The arm shapes over the holder, nearest the arm's own first among those keeping quick_accept_deg (the way
            # in's own bar): the one with the most margin can be another shape, every path to it swinging the held fork
            # past its tilt cap (Snorlax 2026-12-10: 0.2 deg more margin, 139 deg away, 83-91 deg tilts every re-plan)
            need_m = float(p.get("quick_margin_deg", 6.0))
            accept_m = min(need_m, float(p.get("quick_accept_deg", need_m) or need_m))
            shapes = []
            for v in (r.arm.ik(over_T, r.R, sd) for sd in _seeds(r.arm, hole=r.h)):
                if v is not None and all(max_step(v, u) >= 1.0 for u in shapes):
                    shapes.append(v)
            if not shapes:
                raise MoveError("the empty fork holder at (%.3f, %.3f) is out of the arm's reach" % (*r.h.centre[:2],))
            shapes.sort(key=lambda v: (r.arm.margin(v) < accept_m, max_step(v, q_now)))
            shapes = shapes[:3]                              # (each refusal costs its re-plans, the fork in the fingers)
            r.arm.hold(_fork(r.arm, r.h.centre))
            r.step("place", 0.35, "Aligning over the fork holder")

            def _over_the_holder() -> None:
                last = None
                for n, q_over in enumerate(shapes):
                    log.info("    over the empty holder: arm shape %d of %d, %.0f deg from the arm's (its largest joint "
                             "turn), every joint %.1f deg from its limit (%s; quick_accept_deg %.1f)", n + 1,
                             len(shapes), max_step(q_over, q_now), r.arm.margin(q_over),
                             "the nearest that keeps it" if n == 0 and r.arm.margin(q_over) >= accept_m else
                             "the next, the last refused for its tilt" if n else "none keeps it: the nearest", accept_m)
                    try:
                        _back(r.arm, q_over, "over the empty holder")
                        return
                    except PlanError as e:
                        if "tilts" not in str(e):
                            raise
                        last = e
                raise last
            _or_via_look(r.arm, _over_the_holder)
            _grip(r.g, float(p.gripper_open))
            r.save(lifted_joints=[float(v) for v in r.arm.q()])
            return
        if not s.get("lifted_joints"):
            raise MoveError("where the fork was picked from is not known -- put it back by hand (rammp gripper close)")
        r.load()
        r.arm.hold(_fork(r.arm, r.h.centre))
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


def lowering(start_z: float, seat_z: float, insert_mps: float, fast_mps: float | None, slow_last_m: float,
             seat_tol_m: float) -> list[tuple[float, float]]:
    """The put-back's way down as [(tool z it ends at, m/s)]: fast_mps down to slow_last_m over the seat's depth, then
    insert_mps for that last part (never shorter than seat_tol_m + 5 mm: a stop in the fast part is always higher
    than "seated"). One part at insert_mps, as before, where fast_mps is not faster or the way is that short."""
    slow = max(float(slow_last_m), float(seat_tol_m) + 0.005)
    if fast_mps is None or float(fast_mps) <= float(insert_mps) or float(start_z) - float(seat_z) <= slow + 0.005:
        return [(float(seat_z), float(insert_mps))]
    return [(float(seat_z) + slow, float(fast_mps)), (float(seat_z), float(insert_mps))]


def lower_step(r: Run) -> None:
    """Straight down onto the seat: the guard's stop within seat_tol_m of the seat's depth is the holder taking the
    fork's weight (seated); higher, the block is on something else. utensil.pick.lower_fast_mps (null: lift_mps, the
    speed the fork came up this same line at): down to lower_slow_last_m over the seat's depth at that speed, the same
    guards, any stop there a miss; then insert_mps for the last part, where the block meets the holder (Snorlax
    2026-12-10: 165 mm at 0.025 m/s, 6.76 s). 0: insert_mps all the way, as before."""
    p = P()
    r.save(in_holder=True)
    seat = tool_at(r.h, r.R, -float(p.insert_m))
    fast = p.get("lower_fast_mps", None)
    fast = float(p.lift_mps) if fast is None else float(fast)
    parts = lowering(float(r.arm.tool()[0][2]), float(seat[2]), float(p.insert_mps), fast,
                     float(p.get("lower_slow_last_m", 0.04) or 0.0), float(p.seat_tol_m))
    try:
        for z, mps in parts[:-1]:                      # (fast: no "seated" up here -- a stop is a miss)
            _into(r.arm, np.array([seat[0], seat[1], z]), r.R, "down to the stand",
                  "the block met something above the stand: check the stand", -1.0, "seated", mps=mps)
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
    nothing else moves; the fork's state cleared (not held, no stand kept: the next pick finds the holder anew) -- but
    for in_holder and its opening where the fingers are still in the block, for the next recover. The person holds the
    fork and puts it in its holder by hand. Where the fingers stopped (None: not served)."""
    at = _grip(g, closed())
    s = state()
    keep = {k: s[k] for k in ("in_holder", "hole", "R") if s.get("in_holder") and k in s}
    save_state(dict(holding=False, **keep))           # (the fingers still in the block: the next recover lifts them)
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
            start_at: str = "", home: bool = True,
            check_bowl: Optional[Callable[[dict | None], None]] = None, near=None) -> dict:
    """The fork picked up: PICK_STEPS from start_at to stop_after (the whole routine: then home). home False (the
    meal's, with utensil.pick.then_home off): the whole routine ends where the fork was lifted clear of the holder, the
    arm still holding the stand routine's fork (AtStand: the stand's column, its world), so the caller's next planned
    move leaves the holder as the move home does; no way home kept (the put-back plans)."""
    need()
    r = Run(robot, arm, g, out, _recorded(step), check_bowl=check_bowl,
            near=None if near is None else np.asarray(near, float))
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
    return dict(holding=True, opening_m=[round(float(v), 3) for v in r.h.centre], **seen)


def put_down(robot, arm: Arm, g: Gripper, step: Step = _no_step, stop_after: str = "", start_at: str = "",
             visual: bool = False, home: bool = True) -> dict:
    """The fork hung back on its stand: PUT_STEPS from start_at to stop_after (the whole routine: then home). home
    False (the meal's, meal.direct_moves): it ends above_m over the empty opening, the fingers closed (release_step); the caller's next
    planned move (Meal.look: to meal_look) leaves the stand as the move home does."""
    need()
    r = Run(robot, arm, g, None, _recorded(step), visual=visual)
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
    if not home:
        log.info("    the fork back on its stand: on from here, not home (the meal's look next)")
        return dict(put_down=True, home=False)
    step("home", 0.8, "Going home")
    _home(robot, arm)
    return dict(put_down=True)


def _or_via_look(arm: Arm, move: Callable[[], None]) -> None:
    """The way back over the holder (move); if refused by our tip floor or a start collision, first back off straight
    up clear of the bowl/table and retry directly; if still refused, go up to fork_look with relaxed empty-fork tilt."""
    try:
        move()
        return
    except PlanError as e:
        msg = str(e)
        if ("under the floor" not in msg and "collides" not in msg) or not P().get("back_via_look", True):
            raise
        T, R = arm.tool()
        backed = False
        for dz in (0.07, 0.04):
            try:
                log.info("    back over the holder refused (%s): backing straight up %.0f mm first", msg, 1000 * dz)
                arm.straight(T + np.array([0.0, 0.0, dz]), R, float(P().lift_mps), "back off clear of bowl",
                             inside=("bowl", "stand", "table"), torque_stop=False)
                backed = True
                break
            except MoveError:
                continue
        if backed:
            try:
                move()
                return
            except PlanError as e2:
                e = e2
        from rammp_feeding.cli import home_tilt_cap
        log.info("    still blocked back over the holder (%s): up to fork_look first", e)
        record.event("fork_way_back", route="via fork_look", why=str(e)[:300])
        cap = max(float(home_tilt_cap(arm.q()) or 0.0), 90.0)
        arm.travel(scene.captured("fork_look"), "up to fork_look first", tilt_cap=cap)
        move()


def _back(arm: Arm, goal, label: str, **kw) -> None:
    """The put-back's first planned move, to goal (empty fork: allow relaxed tilt so put-back never stalls)."""
    kw.setdefault("tilt_cap", max(float(cfg.motion.max_tilt_deg), 60.0))
    arm.travel(goal, label, **kw)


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
