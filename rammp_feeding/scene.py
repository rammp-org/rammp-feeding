"""Where things are: the wrist camera and the utensil on the arm, the table and the bowl, the user, and the poses that
follow from them (base frame, m).

  the wrist camera   its driver's intrinsics; its mount in the tool frame (rammp calibrate-wrist), pixel mappings
  the utensil tip    camera + camera_to_tip along the axis + the tip's sideways offset read off the image (tip_px)
  the workspace      the bowl and the table (state_dir/scene_state.json: rammp locate-scene, the scene camera's reading
                     -- with no scene camera, the site's own bowl -- once per rammp feed; the bowl's centre and radius
                     and the table then the wrist camera's, rammp detect), trusted to what read them
                     (scene_camera.error_m or workspace.bowl_centre_error_m, then perception.wrist_bowl_error_m; the
                     bowl's top stays the first look's), which the planner's world and our tip floor keep as extra
                     clearance
  the user           where the wrist camera measures the mouth from the delivery look, on every delivery: in the
                     planner's world from then on (none before)
  food_detect_start  computed: the wrist camera overlook_camera_height_m above the table, the bowl's centre on its
                     optical axis (the middle of its image), in the captured overlook's orientation, by continuous IK
                     from it -- first on the scene camera's coarse reading, then on the wrist camera's own (rammp
                     detect); "at" it by the tool's pose
  the world          the table (raised to our tip floor), a hollow bowl, the user round the measured mouth, the fork's
                     stand where it is known, the pedestal -- RAMMP-CuRobo's world schema, cuboids only: the planner
                     keeps the arm's links off it, and our check (Arm.check_world) the utensil on every path
"""

from __future__ import annotations

import logging
import math
import time

import numpy as np
import yaml

from rammp_feeding.config import calibration, cfg, read_json, state_dir
from rammp_feeding.geometry import quat_matrix, rot, rpy_matrix

log = logging.getLogger("rammp")

# ------------------------------------------------------------------ the wrist camera on the arm
# Its intrinsics and depth -> colour transform are its driver's (camera_info, /tf_static: rammp_feeding.camera); where
# it sits on the arm is ours (the camera profile's mount: the colour optical frame in the tool frame; CAM_ROT: the optical
# axes in tool coordinates). None until it is measured (config.unmeasured: the arm is not built without it).
_MOUNT = cfg.camera.mount
CAM_IN_TOOL = None if _MOUNT.camera_in_tool_m is None else np.array(_MOUNT.camera_in_tool_m, float)
CAM_ROT = None if _MOUNT.rotation_quat_xyzw is None else np.round(quat_matrix(_MOUNT.rotation_quat_xyzw), 12) + 0.0


def cam_in_tool() -> np.ndarray | None:
    """Live camera origin in tool frame (falls back to module snapshot if cfg was not reloaded)."""
    v = cfg.camera.mount.get("camera_in_tool_m", None)
    return CAM_IN_TOOL if v is None else np.array(v, float)


def cam_rot() -> np.ndarray | None:
    """Live camera optical rotation in tool frame."""
    q = cfg.camera.mount.get("rotation_quat_xyzw", None)
    return CAM_ROT if q is None else np.round(quat_matrix(q), 12) + 0.0


def refresh_mount() -> None:
    """Sync module-level CAM_IN_TOOL / CAM_ROT after config.reload()."""
    global CAM_IN_TOOL, CAM_ROT
    CAM_IN_TOOL, CAM_ROT = cam_in_tool(), cam_rot()


def cam_to_tool(p_cam) -> np.ndarray:
    """A point in the colour camera's optical frame (x right, y down, z out of the lens) -> the tool frame."""
    return cam_in_tool() + cam_rot() @ np.asarray(p_cam, float)


def tip_in_tool(cam) -> np.ndarray:
    """The utensil tip in the tool frame, from calibration: the point camera_to_tip_m out along the camera's axis that
    images at tip_px."""
    u, v = (float(x) for x in cfg.utensil.tip_px)
    return cam_to_tool(cam.ray(u, v, float(cfg.utensil.camera_to_tip_m)))


def shifted_tip_px(arm, shift_m) -> tuple[float, float]:
    """The tip pixel (tip_px) that moves the tip model by shift_m [dx, dy] (base frame, level) at the arm's pose now: a
    correction from where the tip is seen to be against where the model puts it (camera_to_tip_m, the ruler's, kept)."""
    T, R = arm.tool()
    want = T + R @ arm.tip_tool + np.array([float(shift_m[0]), float(shift_m[1]), 0.0])
    o, Rc = camera_pose(arm)
    u, v = arm.cam.pixel(Rc.T @ (want - o))
    return float(u), float(v)


def camera_pose(arm, q=None) -> tuple[np.ndarray, np.ndarray]:
    """The colour camera in the base frame: (its optical centre, R base <- optical frame)."""
    T, R = arm.tool(q)
    return T + R @ cam_in_tool(), R @ cam_rot()


def user_y_sign() -> float | None:
    """+1.0 when the user sits on +y (arm on user's right), -1.0 on -y (arm on user's left, flatbot), or None."""
    side = cfg.workspace.get("user_side", None)
    if side is None:
        return None
    s = str(side).strip().lower()
    if s in ("+y", "left", "left_of_arm"):
        return 1.0
    if s in ("-y", "right", "right_of_arm"):
        return -1.0
    raise ValueError("workspace.user_side must be '+y' or '-y' (got %r)" % (side,))


# ------------------------------------------------------------------ the workspace
def workspace() -> dict:
    """The bowl and the table: bowl_xy, table_z, bowl_top_z, bowl_radius, when; error_m, how far the bowl's place and
    the table's height may be off (the first look's, the wrist camera's once rammp detect has read them), and
    scene_error_m, how far the bowl's top may be (always the first look's reading): the scene camera's error_m; with
    no scene camera the top is the site's ruler, off as far as the bowl's place -- workspace.bowl_centre_error_m until
    the wrist camera has placed it, its own error from then on. table_z is the site's workspace.table_height_m where
    it is set (one table, every module on the robot), else the reading."""
    f = state_dir() / "scene_state.json"
    if not f.exists():
        raise FileNotFoundError("no reading of the bowl (%s) -- rammp locate-scene" % f)
    st = read_json(f)
    wrist_e = float(cfg.perception.wrist_bowl_error_m)
    scene_e = (float(cfg.scene_camera.error_m) if st.get("source") not in ("site", "fork_look", "selection") else
               wrist_e if st.get("refined_by") else
               float(cfg.get("perception.bowl_from_selection.error_m", 0.04) or 0.04) if st.get("source") == "selection"
               else float(cfg.workspace.bowl_centre_error_m))
    th = cfg.workspace.get("table_height_m", None)
    return dict(bowl_xy=[float(v) for v in st["bowl_xy"]], table_z=float(st["table_z"] if th is None else th),
                bowl_top_z=float(st["bowl_top_z"]),
                bowl_radius=float(st["rim_radius_m"]), scene_error_m=scene_e,
                error_m=wrist_e if st.get("refined_by") else scene_e, source=str(st.get("source", "scene camera")),
                when=time.strftime("%Y-%m-%d %H:%M", time.localtime(st["t"])))


_MOUTH: dict = {"at": None, "axis": None}


def user_mouth() -> np.ndarray | None:
    """The user's mouth as the wrist camera measured it from the delivery look in this command (None before: the
    planner's world has no user until then)."""
    return _MOUTH["at"]


def measured_mouth(m, approach_axis=None) -> None:
    _MOUTH["at"] = None if m is None else np.asarray(m, float)
    _MOUTH["axis"] = None if m is None or approach_axis is None else np.asarray(approach_axis, float)


def tip_floor(x: float, y: float) -> float:
    """The lowest the utensil tip may pass at (x, y) on a free-space move: above the bowl's top over the bowl (and a
    margin round it), above the table over its footprint -- each plus how far that reading may be off; elsewhere none
    of ours. With no reading of the bowl yet: above the site's table (workspace.table_height_m)."""
    fs, ext = cfg.motion.free_space, cfg.workspace.table_extent_m
    try:
        w = workspace()
    except FileNotFoundError:
        th = cfg.workspace.get("table_height_m", None)
        on = th is not None and ext.x[0] <= x <= ext.x[1] and ext.y[0] <= y <= ext.y[1]
        return float(th) + float(fs.min_tip_above_table_m) if on else -math.inf
    e = w["error_m"]
    if math.hypot(x - w["bowl_xy"][0], y - w["bowl_xy"][1]) < w["bowl_radius"] + float(fs.bowl_margin_m) + e:
        return w["bowl_top_z"] + float(fs.min_tip_above_bowl_m) + w["scene_error_m"]
    if ext.x[0] <= x <= ext.x[1] and ext.y[0] <= y <= ext.y[1]:
        return w["table_z"] + float(fs.min_tip_above_table_m) + e
    return -math.inf


# ------------------------------------------------------------------ poses
def captured(name: str) -> list[float]:
    return [float(v) for v in calibration(name)["joints_deg"]]


def deliver_joints() -> list[float]:
    """The delivery look: rammp capture deliver's joints, with acquisition.scoop.roll_deg added to joint 7 when scoop is
    enabled -- the utensil rolled about its own axis as the scoop left it (the tool's z is joint 7's axis), the same
    look otherwise."""
    q = captured("deliver")
    if bool(cfg.get("acquisition.scoop.use", True)):
        q[6] += float(cfg.get("acquisition.scoop.roll_deg", 0.0) or 0.0)
    return q


def tilt_deg() -> float:
    """workspace.overlook_tilt_deg: food_detect_start's wrist camera axis this far off vertical (0: straight down, the
    captured overlook's orientation, as before)."""
    return float(cfg.get("workspace.overlook_tilt_deg", 0.0) or 0.0)


def from_capture() -> bool:
    """workspace.overlook_from_capture: food_detect_start is the captured overlook's own view -- its tool pose shifted
    with the bowl (captured_goal) -- not a straight-down look nor the tilted search's."""
    return bool(cfg.get("workspace.overlook_from_capture", False))


def tilted_look() -> bool:
    """food_detect_start is not straight down (a captured view, or overlook_tilt_deg): OVER turns the fork back down,
    perception reads the pieces' top faces."""
    return from_capture() or tilt_deg() > 0.0


def straight_down(R) -> np.ndarray:
    """R turned the least that points the utensil (tool +z) straight down: its roll about its own axis kept."""
    from rammp_feeding.geometry import rodrigues
    a = np.asarray(R, float)[:, 2]
    w = np.cross(a, [0.0, 0.0, -1.0])
    s, c = float(np.linalg.norm(w)), float(-a[2])
    if s < 1e-12:
        return np.asarray(R, float)
    return rodrigues(w / s * math.atan2(s, c)) @ np.asarray(R, float)


def capture_ref() -> tuple[tuple[float, float], float]:
    """The bowl's centre and the table's height the captured overlook was posed over (overlook.json bowl_xy,
    table_z): from_capture's reference."""
    from rammp_feeding.config import calibration
    c = calibration("overlook")
    if c.get("bowl_xy") is None or c.get("table_z") is None:
        raise RuntimeError("workspace.overlook_from_capture: overlook.json has no bowl_xy and table_z (where the bowl "
                           "and the table were when it was posed) -- add them")
    return (float(c["bowl_xy"][0]), float(c["bowl_xy"][1])), float(c["table_z"])


def captured_goal(arm, bowl_xy=None, azimuth_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """from_capture's look: the captured overlook's tool pose moved with the bowl (x, y) and the table (z) from where
    they were when it was posed, so the bowl sits where it sat in that view; azimuth_deg (the fallback): the whole
    view turned this far about the vertical through the bowl's centre."""
    (cx, cy), cz = capture_ref()
    T, R = arm.tool(captured("overlook"))
    ws = workspace()
    bx, by = ws["bowl_xy"] if bowl_xy is None else (float(bowl_xy[0]), float(bowl_xy[1]))
    if azimuth_deg:
        Rz = rot("z", float(azimuth_deg))
        T = np.array([cx, cy, 0.0]) + Rz @ (T - np.array([cx, cy, 0.0]))
        R = Rz @ R
    return T + np.array([bx - cx, by - cy, ws["table_z"] - cz]), R


def vertical_goal(arm, bowl_xy=None) -> tuple[np.ndarray, np.ndarray]:
    """The straight-down look's tool pose: the captured overlook's orientation, the wrist camera
    overlook_camera_height_m above the table with the bowl's centre on its optical axis -- the whole bowl in the middle
    of its image, which a bowl reading a few cm off still leaves in view (the tip over the bowl instead left it at the
    image's edge). food_detect_start itself with overlook_tilt_deg 0; with a tilt, the orientation and the height OVER
    (and the rise and the lift after the stab) keep the utensil at. bowl_xy: the bowl's centre there instead of the
    reading's (rammp_feeding/reach.py: a place the bowl might be)."""
    from rammp_feeding.arm import MoveError
    _, R = arm.tool(captured("overlook"))
    if from_capture():                                          # (the captured view is tilted: its fork turned down)
        R = straight_down(R)
    ws = workspace()
    h = float(cfg.workspace.overlook_camera_height_m)
    cam, a = R @ cam_in_tool(), R @ cam_rot()[:, 2]             # the camera, and its optical axis, base frame
    if -a[2] < 0.5:
        raise MoveError("the wrist camera does not look down from the overlook (its axis %.0f deg off vertical)"
                        % np.degrees(np.arccos(min(1.0, -a[2]))))
    off = cam[:2] + a[:2] * h / -a[2]                           # where the axis meets the table, from the tool point
    bx, by = ws["bowl_xy"] if bowl_xy is None else (float(bowl_xy[0]), float(bowl_xy[1]))
    return np.array([bx - off[0], by - off[1], ws["table_z"] + h - cam[2]]), R


def tilted_goal(arm, bowl_xy, azimuth_deg: float, tilt: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """food_detect_start's tool pose with overlook_tilt_deg: the wrist camera's optical axis `tilt` deg off vertical
    through the bowl's centre on the table, the camera overlook_camera_height_m from that point along its axis (the
    straight-down look's range), seen from azimuth_deg (the camera's side of the bowl, deg from the base's +x toward
    +y). Its orientation: the captured overlook's, turned the least that tilts the camera's axis so (the image's roll
    as the straight-down look's)."""
    from rammp_feeding.geometry import rodrigues
    tilt = tilt_deg() if tilt is None else float(tilt)
    _, R0 = arm.tool(captured("overlook"))
    ws = workspace()
    bx, by = ws["bowl_xy"] if bowl_xy is None else (float(bowl_xy[0]), float(bowl_xy[1]))
    t, p = math.radians(tilt), math.radians(float(azimuth_deg))
    a = np.array([-math.sin(t) * math.cos(p), -math.sin(t) * math.sin(p), -math.cos(t)])   # the axis, camera -> bowl
    a0 = R0 @ cam_rot()[:, 2]
    w = np.cross(a0, a)
    ang = math.atan2(float(np.linalg.norm(w)), float(a0 @ a))
    R = (rodrigues(w / np.linalg.norm(w) * ang) if np.linalg.norm(w) > 1e-12 else np.eye(3)) @ R0
    cam = np.array([bx, by, ws["table_z"]]) - a * float(cfg.workspace.overlook_camera_height_m)
    return cam - R @ cam_in_tool(), R


def overlook_goal(arm, bowl_xy=None) -> tuple[np.ndarray, np.ndarray]:
    """food_detect_start's tool pose: the straight-down look (vertical_goal), or with workspace.overlook_tilt_deg the
    tilted look the arm-shape search chose for the bowl there (overlook_joints)."""
    if not tilted_look():
        return vertical_goal(arm, bowl_xy)
    return arm.tool(overlook_joints(arm, bowl_xy))


def over_goal(arm, xy, bowl_xy=None) -> tuple[np.ndarray, np.ndarray]:
    """OVER a piece at xy: the tool pose with the utensil straight down (the straight-down look's orientation) and its
    tip over xy, at the straight-down look's height -- from the straight-down look a pure slide, as before."""
    T, R = vertical_goal(arm, bowl_xy)
    tip = R @ arm.tip_tool
    return np.array([float(xy[0]) - tip[0], float(xy[1]) - tip[1], float(T[2])]), R


def target_goal(arm, q, xy) -> dict:
    """perceive's goal for OVER a piece at xy from food_detect_start (joints q): tool_goal, and with
    overlook_tilt_deg tool_goal_rot (the straight-down orientation OVER turns back to). Straight down: the slide that
    puts the tip over xy, the orientation and height held, as before."""
    T, R = arm.tool(q)
    if not tilted_look():
        tip = arm.tip(q)
        return dict(tool_goal=[float(T[0] + xy[0] - tip[0]), float(T[1] + xy[1] - tip[1]), float(T[2])])
    Tg, Rg = over_goal(arm, xy)
    return dict(tool_goal=[float(v) for v in Tg], tool_goal_rot=np.asarray(Rg, float).round(9).tolist())


def rise_top(arm) -> float:
    """The height (tool z) the rise and the lift after the stab go straight up to: the straight-down look's."""
    return float(vertical_goal(arm)[0][2])


_RESOLVED: dict[tuple, list[float]] = {}


def overlook_joints(arm, bowl_xy=None) -> list[float]:
    """food_detect_start's joints. Straight down (overlook_tilt_deg 0): continuous IK from the captured overlook, its
    orientation held (one seeded IK can land on another arm shape). Tilted: overlook_search's arm shape and azimuth
    for the bowl there. bowl_xy: over a bowl there instead of the reading's."""
    from rammp_feeding.arm import MoveError
    if from_capture():
        return capture_look(arm, bowl_xy)["q"]
    if tilt_deg() > 0.0:
        return overlook_search(arm, bowl_xy)["q"]
    T1, R = overlook_goal(arm, bowl_xy)
    name = "food_detect_start"
    seed = captured("overlook")
    key = tuple(np.round(T1, 5)) + tuple(np.round(seed, 3))      # (a new capture is a new shape)
    if key not in _RESOLVED:
        T0, _ = arm.tool(seed)
        n = max(4, int(math.ceil(np.linalg.norm(T1 - T0) / 0.015)))
        path, why = arm.homotopy(seed, lambda s: (T0 + (T1 - T0) * s, R), n)
        if path is None:
            raise MoveError("%s over the bowl at (%.3f, %.3f) is not reachable from the captured overlook without "
                            "changing the arm's shape (%s)" % (name, *(workspace()["bowl_xy"] if bowl_xy is None
                                                                        else bowl_xy), why))
        _RESOLVED[key] = path[-1]
    return list(_RESOLVED[key])


_CAPTURED: dict[tuple, dict] = {}
FALLBACK_STEP_DEG = 15.0            # from_capture's fallback: the view turned about the bowl this far, either way, once
LIFT_MARGIN_M = 0.005               # a look lifted for our tip floor: this far over it
MAX_LIFT_M = 0.15                   # ... and lifted at most this far along the camera's axis


def lifted(arm, T, R, aim) -> tuple[np.ndarray, float]:
    """The look (T, R) backed off along the wrist camera's line of sight to aim (the bowl's centre on the table), away
    from it, just enough that the utensil's tip is LIFT_MARGIN_M over our tip floor there (scene.tip_floor: over the
    bowl its top + min_tip_above_bowl_m + the reading's error) -- the bowl stays on the same pixel, a little smaller.
    (T, how far, m; 0: as it was)."""
    a = np.asarray(aim, float) - (T + R @ cam_in_tool())
    a = a / np.linalg.norm(a)                                   # (camera -> the bowl)
    if a[2] > -0.2:
        return T, 0.0
    d = 0.0
    for _ in range(3):                                          # (the floor under the tip moves as it backs off)
        tip = T - a * d + R @ arm.tip_tool
        short = tip_floor(tip[0], tip[1]) + LIFT_MARGIN_M - tip[2]
        if short <= 1e-4:
            break
        d += short / -a[2]
    return T - a * d, d


def capture_look(arm, bowl_xy=None) -> dict:
    """from_capture's food_detect_start for the bowl there, by IK alone (no chains: under a second on the robot):
    captured_goal backed off along the camera's line of sight to the bowl just enough for our tip floor with the fork held (lifted), by
    continuous IK from the captured joints (the same arm family, no seed search), its joints the planner's margin from
    their limits and the wrist and gripper clear of our boxes. Where that does not go, the view turned
    FALLBACK_STEP_DEG about the bowl's vertical either way (the nearer that goes), logged (event overlook_fallback).
    Cached per bowl position and reading. -> dict(q, azimuth_deg, lifted_m). MoveError: none of the three goes."""
    from rammp_feeding import record
    from rammp_feeding.arm import MoveError
    ws = workspace()
    xy = tuple(ws["bowl_xy"]) if bowl_xy is None else (float(bowl_xy[0]), float(bowl_xy[1]))
    seed = captured("overlook")
    key = (round(xy[0], 4), round(xy[1], 4), round(ws["table_z"], 4), round(ws["bowl_top_z"], 4),
           round(ws["error_m"], 4), tuple(np.round(seed, 3)), capture_ref())
    if key in _CAPTURED:
        return dict(_CAPTURED[key])
    need = math.degrees(float(cfg.get("planner.joint_limit_margin_rad", 0.1) or 0.0))
    T0, R0 = arm.tool(seed)
    boxes = arm.world_boxes(("bowl",))
    whys = []
    for az in (0.0, FALLBACK_STEP_DEG, -FALLBACK_STEP_DEG):
        T1, R1 = captured_goal(arm, xy, az)
        T1, up = lifted(arm, T1, R1, [xy[0], xy[1], ws["table_z"]])
        if up > MAX_LIFT_M:
            whys.append("%+.0f deg: the tip under our floor even %.0f mm further from the bowl" % (az, 1000 * up))
            continue
        n = max(4, int(math.ceil(max(np.linalg.norm(T1 - T0) / 0.015, abs(az) / 3.0))))
        path, why = arm.homotopy(seed, lambda s: (T0 + (T1 - T0) * s, rot("z", az * s) @ R0), n)
        if path is None:
            whys.append("%+.0f deg: %s" % (az, why))
            continue
        q = path[-1]
        if arm.margin(q) < need - 1e-6:
            whys.append("%+.0f deg: joints %.1f deg from their limits" % (az, arm.margin(q)))
            continue
        gaps = arm.link_gaps([q], boxes)
        if gaps is not None and float(gaps[0].min()) < 0.0:
            whys.append("%+.0f deg: the arm in %s" % (az, boxes[3][int(np.argmin(gaps[0].min(axis=0)))]))
            continue
        got = dict(q=list(q), azimuth_deg=az, lifted_m=round(up, 4))
        if up > 0.0005:
            log.info("  the captured view of the bowl at (%.3f, %.3f): %.0f mm further back from it, the fork's tip "
                     "%.0f mm over our floor there", *xy, 1000 * up, 1000 * LIFT_MARGIN_M)
        if az:
            log.warning("  the captured view of the bowl at (%.3f, %.3f) does not go (%s): turned %+.0f deg about the "
                        "bowl instead", *xy, "; ".join(whys), az)
            record.event("overlook_fallback", xy=list(xy), turned_deg=az, why=whys)
        _CAPTURED[key] = got
        return dict(got)
    raise MoveError("no view of the bowl at (%.3f, %.3f) like the captured overlook's (turned up to %.0f deg about it) "
                    "is reachable from the captured joints: %s" % (*xy, FALLBACK_STEP_DEG, "; ".join(whys)))


_SEARCHED: dict[tuple, dict] = {}
SEARCH_KEEP = 2                     # the arm shapes that run the whole chain compared (the best of them taken) ...
SEARCH_MAX = 40                     # ... of at most this many tried, in order of their own joint margin at the look


LOOK_SPREAD = 20                    # of the fork pick's fixed spread of seeds, this many (each costs an IK per azimuth)


def look_seeds(arm) -> list[list[float]]:
    """The tilted look's IK seeds: sim-mined teacher seeds nearest the current bowl (teacher_seeds.json, when present),
    then the captured overlook's, then the fork pick's own (fork._seeds: the arm's joints and home's, each with joint 7
    half round either way, then the first LOOK_SPREAD of its fixed spread)."""
    from rammp_feeding import fork, seeds as teacher_seeds
    t_seeds: list[list[float]] = []
    try:
        ws = workspace()
        t_seeds = teacher_seeds.nearest_seeds("feeding_bowl_seeds", "bowl_over", ws["bowl_xy"], k=5)
    except FileNotFoundError:
        pass
    q0 = captured("overlook")
    pick = fork._seeds(arm)
    return (t_seeds + [list(q0)] + [list(np.asarray(q0) + [0, 0, 0, 0, 0, 0, t]) for t in (180.0, -180.0)] + pick[:6]
            + pick[6:6 + LOOK_SPREAD])


_LAST_LOOK: dict = {}               # the last tilted look chosen: its bowl and azimuth (overlook_search's stickiness)
STICK_M = 0.03                      # a bowl read again within this of the last: that look's azimuth first


def overlook_search(arm, bowl_xy=None) -> dict:
    """overlook_search_at, the last look's azimuth tried alone first when the bowl is read again within STICK_M of it
    (the wrist camera's second reading moves it a few mm: the arm keeps looking from the same side, not swung round
    for a fraction of a degree of margin)."""
    ws = workspace()
    xy = tuple(ws["bowl_xy"]) if bowl_xy is None else (float(bowl_xy[0]), float(bowl_xy[1]))
    last = _LAST_LOOK.get("xy")
    same = _LAST_LOOK.get("settings") == _look_settings()
    if same and last is not None and math.hypot(xy[0] - last[0], xy[1] - last[1]) <= 1e-4:
        return dict(_LAST_LOOK["got"])
    if same and last is not None and math.hypot(xy[0] - last[0], xy[1] - last[1]) <= STICK_M:
        got = _slid(arm, xy)                    # (the last look slid onto the bowl read again: no second search)
        if got is not None:
            _LAST_LOOK.update(xy=xy, q=list(got["q"]), got=dict(got))
            return got
    got = overlook_search_at(arm, xy)
    _LAST_LOOK.update(xy=xy, azimuth_deg=got["azimuth_deg"], q=list(got["q"]), got=dict(got),
                      settings=_look_settings())
    return got


def _look_settings() -> tuple:
    """What a tilted look depends on besides the bowl's place: a change of any, searched again."""
    return (tilt_deg(), round(float(cfg.workspace.overlook_camera_height_m), 4), tuple(np.round(captured("overlook"), 3)),
            round(workspace()["table_z"], 4), bool(cfg.get("workspace.overlook_keep_shape", True)),
            str(cfg.get("workspace.overlook_azimuths_deg", None)))


def _slid(arm, xy) -> dict | None:
    """The last tilted look (_LAST_LOOK) moved onto a bowl read STICK_M or less from it: continuous IK from its joints
    to the same azimuth's look there, its joints the planner's margin from their limits; None where it does not go
    (then the search). 2026-12-07: the wrist camera's second reading moved the bowl 15 mm and the search ran again
    with its chains, 22 s on the Jetson."""
    need = math.degrees(float(cfg.get("planner.joint_limit_margin_rad", 0.1) or 0.0))
    q0 = _LAST_LOOK["q"]
    T0, R0 = arm.tool(q0)
    T1, R1 = tilted_goal(arm, xy, _LAST_LOOK["azimuth_deg"])
    from rammp_feeding.geometry import rodrigues, rot_log
    w = rot_log(R1 @ R0.T)
    n = max(4, int(math.ceil(np.linalg.norm(T1 - T0) / 0.01)))
    path, _ = arm.homotopy(q0, lambda s: (T0 + (T1 - T0) * s, rodrigues(w * s) @ R0), n)
    if path is None or arm.margin(path[-1]) < need - 1e-6:
        return None
    return dict(_LAST_LOOK["got"], q=list(path[-1]), margin_deg=arm.margin(path[-1]), slid=True)


def _search_file():
    return state_dir() / "overlook_search.json"


def _disk_get(key) -> dict | None:
    """overlook_search_at's result for key from state_dir/overlook_search.json (it outlives a restart), or None."""
    try:
        got = read_json(_search_file()).get(repr(key))
    except Exception:  # noqa: BLE001      (none yet, or unreadable: searched again)
        return None
    return None if not got else dict(got)


def _disk_put(key, got: dict) -> None:
    import json
    try:
        try:
            d = read_json(_search_file())
        except Exception:  # noqa: BLE001
            d = {}
        d[repr(key)] = {k: (list(map(float, v)) if k == "q" else v) for k, v in got.items()}
        if len(d) > 200:                         # (a small file: the oldest dropped)
            d = dict(list(d.items())[-200:])
        _search_file().write_text(json.dumps(d))
    except Exception as e:  # noqa: BLE001      (never in the way of the meal)
        log.warning("  the tilted look's search not kept on disk (%s)", e)


def overlook_search_at(arm, xy, azimuths=None) -> dict:
    """workspace.overlook_tilt_deg: food_detect_start chosen per bowl position, as the fork pick chooses its way in
    (fork.insertion: every seed, the shape that keeps the joints furthest from their limits): over the azimuths
    (workspace.overlook_azimuths_deg, the camera's side of the bowl) and the IK seeds (look_seeds), the shapes that
    keep every joint planner.joint_limit_margin_rad from its limit with the tines above our tip floor there; of those,
    in order of how far their joints are from their limits, up to SEARCH_KEEP that pass (of SEARCH_MAX tried) are run on to OVER the bowl's centre (the move with the turn back to
    straight down, as acquire.over runs it), down to the bowl's floor and through the stab after it (the break, the
    straight rise, the turn to level and the lift, as acquire plans them: the arm shape the look leaves is the one
    they run in), at the bowl's centre and then at four pieces by its wall, and the one whose worst joint over all of
    them stays furthest from its limit wins (the wrist and gripper clear of our boxes -- the fork's stand, the user -- at
    the look: a shape inside one is not taken). Cached per bowl position and settings. MoveError: none."""
    from rammp_feeding import acquire as acq
    from rammp_feeding.arm import MoveError
    from rammp_feeding.geometry import densify
    ws = workspace()
    azs = [float(v) for v in (azimuths or cfg.get("workspace.overlook_azimuths_deg", None) or range(0, 360, 30))]
    key = (round(xy[0], 4), round(xy[1], 4), tilt_deg(), round(float(cfg.workspace.overlook_camera_height_m), 4),
           tuple(np.round(captured("overlook"), 3)), round(ws["table_z"], 4), tuple(azs),
           bool(cfg.get("workspace.overlook_keep_shape", True)), SEARCH_KEEP)
    if key in _SEARCHED:
        return dict(_SEARCHED[key])
    kept = _disk_get(key)
    if kept is not None:
        log.info("  the tilted look for the bowl at (%.3f, %.3f): as searched before (%s)", *xy, _search_file().name)
        _SEARCHED[key] = kept
        return dict(kept)
    t_search = time.monotonic()
    need = math.degrees(float(cfg.get("planner.joint_limit_margin_rad", 0.1) or 0.0))
    seeds = look_seeds(arm)
    found = []
    for az in azs:
        T, R = tilted_goal(arm, xy, az)
        tip = T + R @ arm.tip_tool
        if tip[2] < tip_floor(tip[0], tip[1]):
            continue
        for sd in seeds:
            q = arm.ik(T, R, sd)
            if q is None or arm.margin(q) < need:
                continue
            q = list(np.asarray(sd) + ((np.asarray(q) - np.asarray(sd) + 180.0) % 360.0 - 180.0))  # (near its seed)
            if all(max(abs((a - b + 180.0) % 360.0 - 180.0) for a, b in zip(q, f["q"])) > 3.0 for f in found):
                found.append(dict(q=q, azimuth_deg=az, margin_deg=arm.margin(q)))
    if not found:
        raise MoveError("no arm shape looks at the bowl at (%.3f, %.3f) %.0f deg off vertical from any azimuth with "
                        "its joints %.1f deg from their limits" % (*xy, tilt_deg(), need))
    found.sort(key=lambda f: -f["margin_deg"])
    if bool(cfg.get("workspace.overlook_keep_shape", True)):   # the captured overlook's elbow and wrist (the signs of
        q0 = captured("overlook")                              # joints 4 and 6): the stab, its lift and the swing to the
        same = [f for f in found if all(np.sign(f["q"][j]) == np.sign(q0[j]) for j in (3, 5))]   # user as before
        found = same + [f for f in found if f not in same]
    boxes = arm.world_boxes(("bowl",))
    best = None
    floor = ws["table_z"] + float(cfg.bowl.floor_above_table_m) + float(cfg.utensil.punch_floor_margin_m)
    food = acq.Food(float(cfg.get("fakes.piece_height_m", 0.02) or 0.02), float(cfg.utensil.punch_floor_margin_m))

    def chain(q_look, at) -> float | None:
        """The worst joint margin from the look over a piece at `at` through OVER, the plunge and the stab (None: it
        does not run)."""
        Tc, Rc = over_goal(arm, at, xy)
        over, _, _ = arm.line(q_look, Tc, Rc)
        if over is None:
            return None
        down = float((Tc + Rc @ arm.tip_tool)[2]) - floor
        plunge, _ = arm.homotopy(over[-1], lambda s: (Tc - np.array([0.0, 0.0, down * s]), Rc),
                                 max(2, int(math.ceil(down / 0.006))))
        if plunge is None:
            return None
        try:                                               # (the stab after it, as acquire plans it: the arm shape
            Tb = Tc - np.array([0.0, 0.0, down])           # the look leaves is the one the turn to level runs in)
            brk = acq.plan_break(arm, plunge[-1], Tb, Rc, food) if acq.break_on() else None
            start = brk["end"] if brk is not None else (plunge[-1], Tb, Rc)
            after_plan = acq.plan_scoop(arm, *start, food) if acq.scoop_on() else acq.plan_vertical_retract(arm, *start, food)
            rest = [q for _, p_ in acq.after_parts(arm, brk, after_plan) for q in p_]
        except MoveError:
            return None
        return min(arm.margin(q) for q in densify(over + plunge[1:] + rest, 1.0))
    q_cap = captured("overlook")

    def keep(f) -> bool:
        """In the captured overlook's arm family (workspace.overlook_keep_shape): preferred over any margin elsewhere."""
        return bool(cfg.get("workspace.overlook_keep_shape", True)) and all(
            np.sign(f["q"][j]) == np.sign(q_cap[j]) for j in (3, 5))
    r = max(0.0, float(ws["bowl_radius"]) - 0.015)             # (a piece by the wall: the chain's far reaches)
    pieces = [(xy[0] + dx, xy[1] + dy) for dx, dy in ((r, 0.0), (-r, 0.0), (0.0, r), (0.0, -r))]
    passed = tried = 0
    for f in found:
        if passed >= SEARCH_KEEP or tried >= SEARCH_MAX:
            break
        gaps = arm.link_gaps([f["q"]], boxes)
        if gaps is not None and float(gaps[0].min()) < 0.0:
            continue
        tried += 1
        m = chain(f["q"], xy)
        if m is None:
            continue
        passed += 1
        for at in pieces:                                  # (only for those that pass at the centre: the wall's pieces)
            mp = chain(f["q"], at)
            m = -1.0 if mp is None else min(m, mp)
        if best is None or (keep(f), m) > (keep(best), best["chain_margin_deg"]):
            best = dict(f, chain_margin_deg=m)
    if best is None:
        raise MoveError("no tilted look at the bowl at (%.3f, %.3f) runs on to OVER its centre and down (%d arm shapes "
                        "tried)" % (*xy, len(found)))
    _SEARCHED[key] = best
    _disk_put(key, best)
    log.info("  the tilted look for the bowl at (%.3f, %.3f): azimuth %.0f deg, chain margin %.1f deg (searched in %.1f s, "
             "%d arm shapes run on)", *xy, best["azimuth_deg"], best["chain_margin_deg"], time.monotonic() - t_search,
             tried)
    return dict(best)


def off_pose(arm, q, goal) -> tuple[float, float]:
    """How far the tool at joints q is from where it is at joints goal: (m, deg), whatever the arm's shape."""
    from rammp_feeding.geometry import rot_log
    (T, R), (Tg, Rg) = arm.tool(q), arm.tool(goal)
    return float(np.linalg.norm(Tg - T)), float(np.degrees(np.linalg.norm(rot_log(Rg @ R.T))))


def is_at_food_detect_start(arm, q=None) -> bool:
    """The tool at food_detect_start's pose (within motion.near_pose_m and near_pose_deg), in any arm shape."""
    m, deg = off_pose(arm, arm.q() if q is None else q, overlook_joints(arm))
    return m <= float(cfg.motion.near_pose_m) and deg <= float(cfg.motion.near_pose_deg)


def at_food_detect_start(arm, q=None) -> None:
    """MoveError unless the tool is at food_detect_start's pose: where a target is read and aimed from."""
    from rammp_feeding.arm import MoveError
    q = arm.q() if q is None else q
    if not is_at_food_detect_start(arm, q):
        m, deg = off_pose(arm, q, overlook_joints(arm))
        raise MoveError("not at food_detect_start (the tool %.0f mm, %.1f deg from it) -- rammp detect"
                        % (1000 * m, deg))


# ------------------------------------------------------------------ the planner's world
def user_obstacles(m, approach_axis=None) -> list[dict]:
    """The user's head and torso round their measured mouth m, oriented behind the mouth along approach_axis (horizontal
    unit vector pointing into the mouth; defaults to [-1, 0, 0] when omitted or within 5 deg of -x)."""
    ax = (np.array([-1.0, 0.0, 0.0]) if approach_axis is None
          else np.array([float(approach_axis[0]), float(approach_axis[1]), 0.0]))
    n = float(np.linalg.norm(ax[:2]))
    ax = np.array([-1.0, 0.0, 0.0]) if n < 1e-6 else ax / n
    if ax[0] < 0.0 and abs(ax[1]) < 0.09:
        ax = np.array([-1.0, 0.0, 0.0])
    yaw = math.degrees(math.atan2(ax[1], ax[0])) - 180.0
    m = np.asarray(m, float)
    return [dict(name="user_head", position=(m + ax * 0.09 + np.array([0.0, 0.0, 0.05])).tolist(),
                 dims=[0.20, 0.18, 0.26], rpy_deg=[0.0, 0.0, yaw]),
            dict(name="user_torso", position=(m + ax * 0.12 + np.array([0.0, 0.0, -0.30])).tolist(),
                 dims=[0.28, 0.42, 0.45], rpy_deg=[0.0, 0.0, yaw])]


def exempt(inside) -> tuple[list[tuple[float, float, float]], tuple[str, ...]]:
    """Feeding's contact-zone exemptions for Arm.check_world: (floor columns [(cx, cy, r)], box name prefixes)."""
    cols = []
    if "bowl" in inside:
        try:
            ws = workspace()
            cols.append((*ws["bowl_xy"], ws["bowl_radius"] + float(cfg.motion.free_space.bowl_margin_m) + ws["error_m"]))
        except FileNotFoundError:
            pass
    if "stand" in inside:
        st = stand_box()
        if st is not None:
            cols.append((st["position"][0], st["position"][1], float(cfg.utensil.pick.stand_radius_m)))
    if "table" in inside:                               # (a touch onto the table: the floor nowhere, its guard instead)
        cols.append((0.0, 0.0, math.inf))
    skip = tuple({"bowl": "bowl_", "stand": "fork_stand", "cup": "drink_cup", "user": "user_"}[k]
                 for k in inside if k != "table")
    return cols, skip


def table_x(error_m: float) -> list[float]:
    """The planner's table along x (workspace.table_extent_m.x): its near edge (toward the arm) moved back by error_m,
    and never nearer the arm's base than motion.free_space.table_clear_of_base_m (the planner's padded table clear of
    the arm's own links at any pose, whatever the site's edge and the camera's error)."""
    near, far = [float(v) for v in cfg.workspace.table_extent_m.x]
    return [max(near + float(error_m), float(cfg.motion.free_space.table_clear_of_base_m)), far]


def stand_box() -> dict | None:
    """The fork's stand as the collision world takes it (stand_outline about its opening, its top at the rim), where the
    stand is known -- the fake holder's (fakes.holder), else where the utensil's state last placed it (the pick's
    opening, or the seat it went back to); None without one."""
    if not cfg.get("utensil.pick.use", False):
        return None
    from rammp_feeding import fakes, fork
    h = fakes.holder() if fakes.on("holder") else None
    if h is None:
        s = fork.state()
        known = s.get("hole") or s.get("stand")
        if not known:
            return None
        h = fork.Hole.from_json(known)
    return stand_outline(h)


def stand_outline(h) -> dict:
    """The stand's box about its opening h (fork.Hole): utensil.pick.block_m centred on the opening (null
    holder_outline_m: as before), or the holder's own outline (holder_outline_m: notch_side_m across toward the
    block's notch, far_side_m across the other way, along_m each way along the opening's long side, down_m from the
    rim) -- its long side toward the notch where the blue finder saw it (h.notch), else far_side_m taken as the larger
    of the two (the way round not known); never inside the block's box."""
    across, along, down = (float(v) for v in cfg.utensil.pick.block_m)
    out = cfg.get("utensil.pick.holder_outline_m", None)
    a = np.array([h.long_axis[0], h.long_axis[1], 0.0], float)
    a /= np.linalg.norm(a)
    lo, hi, dn = np.array([-along / 2, -across / 2]), np.array([along / 2, across / 2]), down
    if out is not None:
        toward, away, half = float(out["notch_side_m"]), float(out["far_side_m"]), float(out["along_m"])
        n = getattr(h, "notch", None)
        if n is None:                                     # (the way round not known: both sides as the larger)
            toward = away = max(toward, away)
        else:                                             # (its frame from the notch: y toward it, x = y x up)
            a = np.cross(np.array([float(n[0]), float(n[1]), 0.0]), [0.0, 0.0, 1.0])
            a /= np.linalg.norm(a)
        lo = np.minimum(lo, [-half, -away])               # (never inside the block's own box)
        hi = np.maximum(hi, [half, toward])
        dn = max(float(out.get("down_m", down)), down)
    c, d = (lo + hi) / 2, hi - lo
    y = np.cross([0.0, 0.0, 1.0], a)
    at = np.asarray(h.centre, float) + c[0] * a + c[1] * y
    yaw = math.degrees(math.atan2(a[1], a[0]))
    return dict(name="fork_stand", position=[float(at[0]), float(at[1]), float(h.centre[2] - dn / 2)],
                dims=[float(d[0]), float(d[1]), float(dn)], rpy_deg=[0.0, 0.0, yaw])


def cup_box(table_z: float | None = None) -> dict | None:
    """The drink cup on the table as the 3rd table obstacle cuboid in RAMMP-CuRobo's world (alongside food container
    bowl_* and fork_stand). Resolves cup [x, y] in arm_mount frame from (1) scene_state.json['cup_xy'],
    (2) drink_state.json when the cup is resting on the table (not currently held), or (3) workspace.drink_cup.centre_m.
    Returns None when workspace.drink_cup.use is false or no cup location is known."""
    C = cfg.get("workspace.drink_cup", None) or {}
    if not bool(C.get("use", True)):
        return None
    xy = None
    st_path = state_dir() / "scene_state.json"
    if st_path.exists():
        try:
            st = read_json(st_path)
            if st.get("cup_xy") is not None and len(st["cup_xy"]) >= 2:
                xy = [float(st["cup_xy"][0]), float(st["cup_xy"][1])]
        except Exception:  # noqa: BLE001
            pass
    if xy is None:
        for fname in ("drink_state.json", "last_cup.json"):
            ds_path = state_dir() / fname
            if not ds_path.exists():
                continue
            try:
                ds = read_json(ds_path)
                if ds.get("holding", False):
                    return None  # cup is currently held in the gripper, not sitting on the table
                if ds.get("cup_xy") is not None and len(ds["cup_xy"]) >= 2:
                    xy = [float(ds["cup_xy"][0]), float(ds["cup_xy"][1])]
                    break
                if isinstance(ds.get("handle"), dict) and ds["handle"].get("p") is not None:
                    p = ds["handle"]["p"]
                    xy = [float(p[0]), float(p[1])]
                    break
            except Exception:  # noqa: BLE001
                pass
    if xy is None and C.get("centre_m") is not None:
        xy = [float(C["centre_m"][0]), float(C["centre_m"][1])]
    if xy is None:
        return None
    if table_z is None:
        try:
            table_z = float(workspace()["table_z"])
        except FileNotFoundError:
            th = cfg.workspace.get("table_height_m", None)
            if th is None:
                return None
            table_z = float(th)
    r = float(C.get("radius_m", 0.068))
    h = float(C.get("height_m", 0.220))
    e = float(C.get("error_m", 0.025))
    return dict(
        name="drink_cup",
        position=[xy[0], xy[1], float(table_z) + (h + e) / 2.0],
        dims=[2.0 * (r + e), 2.0 * (r + e), h + e],
        rpy_deg=[0.0, 0.0, 0.0],
    )


def world(stand: bool = True, raise_table: bool = True, cup: bool = True) -> dict:
    """RAMMP-CuRobo's world (arm.base_frame): the table raised to our tip floor, a hollow bowl (a floor up to
    bowl.floor_above_table_m and 12 wall boxes: a solid box would put the utensil over its opening inside it), the
    user's head and torso round the measured mouth (once measured), the fork's stand (once known: stand_box), the
    pedestal. The bowl grows by the workspace's error_m and its top by scene_error_m; the table's top rises by error_m,
    and its near edge (toward the arm) moves back by scene_error_m, at least table_clear_of_base_m from the base
    (table_x). With no reading of the bowl yet (the fork's routine before a meal): the site's table, its edge moved back
    as a meal's first look has it, and no bowl. The fork's stand routine (AtStand) takes it without the stand and with
    the table at its own height (stand, raise_table False): the gripper goes down to the stand, and our checks keep
    its fingertips and the fork above the table but in the stand's column."""
    from rammp_feeding.scene_camera import in_use
    try:
        ws = workspace()
    except FileNotFoundError:
        ws = None
    floor = float(cfg.motion.free_space.min_tip_above_table_m) if raise_table else 0.0
    ty = [float(v) for v in cfg.workspace.table_extent_m.y]
    obs = [dict(name="pedestal", position=[0.0, 0.0, -0.05], dims=[0.14, 0.14, 0.04])]   # (the planner's own: unpadded)
    if ws is None:
        th = cfg.workspace.get("table_height_m", None)
        if th is not None:
            tx = table_x(cfg.scene_camera.error_m if in_use() else cfg.workspace.bowl_centre_error_m)
            obs.append(dict(name="table", position=[sum(tx) / 2, sum(ty) / 2, float(th) + floor - 0.025],
                            dims=[tx[1] - tx[0], ty[1] - ty[0], 0.05]))
    else:
        e, es = float(ws["error_m"]), float(ws["scene_error_m"])
        tz, top = ws["table_z"] + e, ws["bowl_top_z"] + es
        bx, by = ws["bowl_xy"]
        r = float(ws["bowl_radius"])
        tx = table_x(es)
        f = float(cfg.bowl.floor_above_table_m)         # the bowl's floor: the same height the plunge stops above
        obs += [dict(name="table", position=[sum(tx) / 2, sum(ty) / 2, tz + floor - 0.025],
                     dims=[tx[1] - tx[0], ty[1] - ty[0], 0.05]),
                dict(name="bowl_floor", position=[bx, by, tz + f / 2], dims=[2 * (r + e), 2 * (r + e), f])]
        for k in range(12):
            a = 2 * math.pi * k / 12
            obs.append(dict(name="bowl_wall_%d" % k,
                            position=[bx + r * math.cos(a), by + r * math.sin(a), (tz + top) / 2],
                            dims=[0.006 + 2 * e, 2 * (r + e) * math.tan(math.pi / 12) + 0.004, top - tz],
                            rpy_deg=[0.0, 0.0, math.degrees(a)]))
    m = user_mouth()
    if m is not None:
        obs += user_obstacles(m, _MOUTH.get("axis"))
    box = stand_box() if stand else None
    if box is not None:
        obs.append(box)
    if cup:
        tz_cup = (ws["table_z"] if ws is not None else cfg.workspace.get("table_height_m", None))
        cbox = cup_box(None if tz_cup is None else float(tz_cup))
        if cbox is not None:
            obs.append(cbox)
    for o in obs:
        o["position"], o["dims"] = [float(v) for v in o["position"]], [float(v) for v in o["dims"]]
        o["rpy_deg"] = [float(v) for v in o.get("rpy_deg", [0.0, 0.0, 0.0])]
    return dict(base_frame=str(cfg.arm.base_frame), obstacles=obs, objects=[], targets=[])


def utensil_spheres(arm, food: bool = False) -> list[list[float]]:
    """The utensil (and, carrying, the piece on it) as spheres [x, y, z, r] in the tool frame, as the utensil check takes
    them: evenly from the gripper's pads to the tip, the last one round the tines larger."""
    U = cfg.planner.utensil_spheres
    a, tip, n = np.array(U.from_tool_m, float), np.asarray(arm.tip_tool, float), int(U.count)
    out = [[*(a + s * (tip - a)), float(U.tip_radius_m if k == n - 1 else U.radius_m)]
           for k, s in enumerate(np.linspace(0.0, 1.0, n))]
    if food:
        out.append([*(tip - [0.0, 0.0, float(U.food_back_m)]), float(U.food_radius_m)])
    return [[float(v) for v in s] for s in out]


def push_world(robot) -> None:
    """The latest workspace and mouth into the shared planner (write_world). Done before each planned move
    (Arm.travel), and undone when the command ends (restore_world: the planner's /reset): other clients plan against
    the planner's own world."""
    write_world(robot, world())


WORLD_VIA = ("file", "update_scene")


def world_via() -> str:
    """planner.world_via: how our boxes reach the planner (file: a world file and set_world; update_scene: the
    planner's UpdateScene, no file). Anything else is refused before anything is sent."""
    via = str(cfg.planner.get("world_via", "update_scene") or "update_scene")
    if via not in WORLD_VIA:
        raise ValueError("planner.world_via is %r: one of %s" % (via, ", ".join(WORLD_VIA)))
    return via


def planner_boxes(obstacles: list[dict], prefix: str | None = None, own=None) -> list[dict]:
    """Our boxes as UpdateScene adds them beside the robot's own world (#38's, kept whole): each name prefixed
    (planner.update_scene.prefix: the planner refuses a name its world already has) but those in own_names, sent under
    their own (the pedestal: the planner leaves exactly that name unpadded, as in the world file). Position, dims and
    rpy as the world file has them; every box goes, one with a dim <= 0 (a bad reading) to be refused."""
    U = cfg.planner.get("update_scene", None) or {}
    prefix = str(U.get("prefix", "feeding_") if prefix is None else prefix)
    own = set(U.get("own_names", ["pedestal"]) if own is None else own)
    return [dict(o, name=o["name"] if o["name"] in own else prefix + o["name"]) for o in obstacles]


def rpy_quat(rpy_deg) -> tuple[float, float, float]:
    """roll/pitch/yaw (deg, fixed axes) -> (x, y, z, w): RAMMP-CuRobo's own geometry.euler_deg_to_quat_xyzw, the
    conversion its world-file loader makes, so a box sent as a quaternion turns as the file's rpy_deg does."""
    r, p, y = (math.radians(float(a)) for a in rpy_deg)
    cr, sr, cp, sp, cy, sy = math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2), math.cos(y / 2), \
        math.sin(y / 2)
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy)


def write_world(robot, w: dict) -> None:
    """A world into the shared planner (planner.world_via). file: a YAML file both containers see, then set_world
    (padded as the planner pads every box). update_scene: its boxes (planner_boxes) as the planner's whole pool of added
    boxes, beside its own boot world; world_pushed is set before the call, so a refused or timed-out one is still
    reset when the command ends."""
    if world_via() == "update_scene":
        robot.world_pushed = True
        robot.set_obstacles(planner_boxes(w["obstacles"]))
        return
    from pathlib import Path
    p = Path(str(cfg.planner.world_file)).expanduser()
    layers = [str(v) for v in (cfg.planner.get("base_layers", None) or [])]
    if layers and "layers" not in w:                     # the robot world's own layers, listed again (a pushed world
        w = dict(w, layers=layers)                       # replaces the planner's world.yaml and its floor with it)
    text = yaml.safe_dump(w)
    if not p.exists() or p.read_text() != text:          # (written only when it changes: a planned move is frequent)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    robot.set_world(str(cfg.planner.world_file_in_planner or p))
    robot.world_pushed = True


def restore_world(robot) -> None:
    """The planner's own world back (its boot world and configured layers)."""
    robot.reset_world()
    robot.world_pushed = False


def utensil_boxes() -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Our boxes as the utensil check takes them (centres, rotations base <- box, half extents, names): world() but the
    pedestal and the table (raised for the planner, which does not see the utensil; the tip floor keeps the utensil
    above the real one), the bowl's pieces exact, the fork's stand grown by utensil.pick.holder_padding_m (null:
    utensil_padding_m) and the user by utensil_padding_m per side."""
    pad = float(cfg.motion.free_space.utensil_padding_m)
    hp = cfg.get("utensil.pick.holder_padding_m", None)       # (the stand's own: null, the same)
    boxes = [o for o in world()["obstacles"] if o["name"] not in ("pedestal", "table")]
    grow = [0.0 if o["name"].startswith("bowl_") else float(hp) if hp is not None and o["name"] == "fork_stand" else pad
            for o in boxes]
    return (np.array([o["position"] for o in boxes]),
            np.array([rpy_matrix(*np.radians(o["rpy_deg"])) for o in boxes]),
            np.array([np.asarray(o["dims"]) / 2 + g for o, g in zip(boxes, grow)]),
            [o["name"] for o in boxes])
