"""The fixed scene camera: the COARSE bowl and table (to its error_m: it only places food_detect_start; the wrist
camera aims), and the camera's own pose, measured through a ChArUco board both cameras see.

The camera's model -- its intrinsics, depth -> colour, and where its optical frames sit in its link frame -- is its
driver's (camera_info, /tf_static); where its link frame sits on the robot is ours: state_dir/scene_extrinsic.json
(rammp calibrate-scene), published as the static transform arm_mount -> <its link frame> for everyone on the graph.

locate     the bowl: SAM3 with perception.scene.bowl_prompts (boxes and masks); its points in the base frame; the
           table round it (a plane fit to the dominant flat surface), its centre and radius (a circle through its rim)
           and its top -> state_dir/scene_state.json, the bowl nearest workspace.bowl_centre_m (where the operator
           lays it). With no scene camera (perception.scene.use false): the site's own bowl instead -- at
           bowl_centre_m, its profile's size, on the site's table, to workspace.bowl_centre_error_m
refine     the same fit on the wrist camera's view from food_detect_start (rammp detect), the utensil's own pixels
           (utensil.image_region_px) left out: the bowl it finds nearest this one's, however far from it, replaces its
           centre, radius and the table's height
calibrate  through the ChArUco board on the table (perception.wrist_calibration's, as rammp calibrate-wrist uses it):
           this camera sees it from where it is; the wrist camera, through its measured mount, sees it from the route
           over it and so places it in the base frame; this camera's pose follows. Neither the arm nor a guess needs to
           be in its view (the print's scale is the wrist camera's to check, face-on, on the route). Coarse is
           enough: the wrist camera refines
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from rammp_feeding import record
from rammp_feeding.config import Unreadable, cfg, read_json, state_dir
from rammp_feeding.geometry import matrix_quat, quat_matrix
from rammp_feeding.perception import _in

log = logging.getLogger("rammp")
SC, PS = cfg.scene_camera, cfg.perception.scene


def in_use() -> bool:
    """Whether there is a scene camera to read the bowl at each meal's start (perception.scene.use)."""
    return bool(cfg.get("perception.scene.use", True))


def from_platform() -> bool:
    """Whether the robot's own /tf_static places this camera (scene_camera.pose_from: platform), not our calibration."""
    return str(SC.get("pose_from", "calibration")) == "platform"


def extrinsic(robot=None) -> tuple[np.ndarray, str]:
    """arm.base_frame <- the camera's link frame (4 x 4): the robot's own mount on /tf_static (pose_from: platform), or
    our calibration (state_dir/scene_extrinsic.json)."""
    if from_platform():
        return robot.transform(str(cfg.arm.base_frame), str(SC.link_frame)), "the robot's /tf_static"
    f = state_dir() / "scene_extrinsic.json"
    if not f.exists():
        raise RuntimeError("the scene camera is not calibrated (%s): rammp calibrate-scene, the ChArUco board where it "
                           "sees it" % f)
    d = read_json(f)
    T = np.eye(4)
    try:
        T[:3, :3], T[:3, 3] = quat_matrix(d["quat_xyzw"]), d["xyz"]
    except (KeyError, TypeError, ValueError, IndexError) as e:
        raise Unreadable("unreadable %s (%r) -- rammp calibrate-scene" % (f, e))
    return T, str(f)


def publish(robot) -> None:
    """Our measured pose of the camera on /tf_static, arm.base_frame -> its link frame, if there is one (never when the
    robot's own /tf_static places the camera)."""
    if not from_platform() and (state_dir() / "scene_extrinsic.json").exists():
        robot.publish_static(str(cfg.arm.base_frame), str(SC.link_frame), extrinsic()[0])


def _points(robot, D: np.ndarray, base_from_link: np.ndarray):
    """The depth frame's points in the base frame, and their colour pixels."""
    cam = robot.camera_model("scene_camera")
    p = cam.depth_points(D)                                          # the colour optical frame
    T = base_from_link @ robot.transform(str(SC.link_frame), robot.cameras["scene_camera"].colour_frame)
    return p @ T[:3, :3].T + T[:3, 3], np.round(np.stack(cam.pixel(p.T), 1)).astype(int)


def table_height(p: np.ndarray, at_xy) -> float:
    """The dominant flat surface (the most common height, 1 cm bins), fitted as a plane and read at at_xy."""
    z = p[:, 2]
    lo = np.floor(z.min() * 100) / 100
    peak = lo + (int(np.argmax(np.bincount(((z - lo) * 100).astype(int)))) + 0.5) / 100
    q = p[np.abs(z - peak) < 0.03]
    for _ in range(4):
        A = np.c_[q[:, 0], q[:, 1], np.ones(len(q))]
        c, *_ = np.linalg.lstsq(A, q[:, 2], rcond=None)
        r = q[:, 2] - A @ c
        q = q[np.abs(r) < 2.5 * r.std() + 1e-4]
    return float(c[0] * at_xy[0] + c[1] * at_xy[1] + c[2])


def bowl_at(mask: np.ndarray, box, uv: np.ndarray, p: np.ndarray, leave_out: np.ndarray | None = None) -> dict:
    """One candidate -> the bowl it is (centre, top, the table round it), or why not; the points flagged in leave_out
    (the utensil's own, in the wrist camera's view) are neither bowl nor table."""
    keep = np.ones(len(uv), bool) if leave_out is None else ~leave_out
    inside = _in(mask, uv) & keep
    w, h = box[2] - box[0], box[3] - box[1]
    ring = ((uv[:, 0] >= box[0] - 0.6 * w) & (uv[:, 0] <= box[2] + 0.6 * w) & (uv[:, 1] >= box[1] - 0.3 * h)
            & (uv[:, 1] <= box[3] + 0.6 * h) & ~_in(mask, uv) & keep)
    res = dict(box=[round(float(v), 1) for v in box])
    if inside.sum() < 50 or ring.sum() < 50:
        return dict(res, rejected="too little depth at or round it")
    b = p[inside]
    tz = table_height(p[ring], np.median(b[:, :2], axis=0))
    above = b[(b[:, 2] > tz + 0.010) & (b[:, 2] < tz + float(PS.max_bowl_height_m))]
    if len(above) < 30:
        return dict(res, rejected="nothing bowl-sized on the table")
    top = float(np.percentile(above[:, 2], 95))
    rim = above[above[:, 2] > top - 0.015][:, :2]
    if len(rim) < 20:
        return dict(res, rejected="too little of its rim in depth")
    A = np.column_stack([2 * rim[:, 0], 2 * rim[:, 1], np.ones(len(rim))])   # a circle through the rim: the near and
    cx, cy, c = np.linalg.lstsq(A, (rim ** 2).sum(1), rcond=None)[0]         # the far edge alike
    radius = float(np.sqrt(max(c + cx * cx + cy * cy, 0.0)))
    if not 0.03 < radius < float(PS.max_bowl_radius_m):
        return dict(res, rejected="its rim is no bowl's (radius %.0f mm)" % (1000 * radius))
    return dict(res, bowl_xy=[float(cx), float(cy)], table_z=tz, bowl_top_z=top, rim_radius_m=round(radius, 3))


def _fb(key: str, default):
    v = cfg.get("perception.fork_look_bowl.%s" % key, default)
    return default if v is None else v


def fork_look_on() -> bool:
    """Whether each meal's bowl is measured fresh from the fork pick's look at fork_look (perception.fork_look_bowl.use,
    on): only with no scene camera (perception.scene.use false); where there is one, its reading is the first look's."""
    return not in_use() and bool(_fb("use", True))


def not_the_bowl(fit: dict, holder_xy=None, tapped: bool = False) -> str | None:
    """Why a rim fit (bowl_at's) is not this site's bowl, or None: on the table (workspace.table_extent_m, widened by
    extent_margin_m), table height near workspace.table_height_m, bowl height near bowl.height_m, and not the fork's
    holder (min_from_holder_m). When tapped=False (unprompted fork_look candidate), also checks rim_radius_tol_m and
    max_from_laid_m."""
    x, y = fit["bowl_xy"]
    if tapped:
        if float(np.hypot(x, y)) > 1.15:
            return "(%.3f, %.3f) is off the table (%.2f m from arm base)" % (x, y, float(np.hypot(x, y)))
    else:
        ext, e = cfg.workspace.get("table_extent_m", None), float(_fb("extent_margin_m", 0.10))
        if ext is not None and not (min(ext["x"]) - e <= x <= max(ext["x"]) + e and min(ext["y"]) - e <= y <= max(ext["y"]) + e):
            return "(%.3f, %.3f) is off the table (workspace.table_extent_m, +-%.2f)" % (x, y, e)
    r0, h0 = cfg.bowl.get("rim_radius_m", None), cfg.bowl.get("height_m", None)
    if not tapped and r0 is not None and abs(fit["rim_radius_m"] - float(r0)) > float(_fb("rim_radius_tol_m", 0.02)):
        return "its rim radius %.3f m is not the bowl's %.3f (+-%.3f)" % (fit["rim_radius_m"], float(r0),
                                                                        float(_fb("rim_radius_tol_m", 0.02)))
    th = cfg.workspace.get("table_height_m", None)
    if not tapped and th is not None and abs(fit["table_z"] - float(th)) > float(_fb("table_tol_m", 0.05)):
        return "the table round it reads z %.3f, not the site's %.3f (+-%.3f)" % (fit["table_z"], float(th),
                                                                                 float(_fb("table_tol_m", 0.05)))
    if h0 is not None and abs(fit["bowl_top_z"] - fit["table_z"] - float(h0)) > float(_fb("height_tol_m", 0.04)):
        return "it stands %.3f m over the table, not the bowl's %.3f (+-%.3f)" % (
            fit["bowl_top_z"] - fit["table_z"], float(h0), float(_fb("height_tol_m", 0.04)))
    laid = cfg.workspace.get("bowl_centre_m", None)
    if not tapped and laid is not None and np.hypot(x - laid[0], y - laid[1]) > float(_fb("max_from_laid_m", 0.30)):
        return "%.0f mm from where it is laid (%.3f, %.3f), more than %.0f" % (
            1000 * np.hypot(x - laid[0], y - laid[1]), *laid, 1000 * float(_fb("max_from_laid_m", 0.30)))
    min_h = float(_fb("min_from_holder_m", 0.08))
    if holder_xy is not None and np.hypot(x - holder_xy[0], y - holder_xy[1]) < min_h:
        return "%.0f mm from the fork's holder: the holder" % (1000 * np.hypot(x - holder_xy[0], y - holder_xy[1]))
    return None


def choose(fits: list, holder_xy=None) -> tuple[dict | None, list]:
    """Of the rim fits, the bowl: those within the sanity limits (not_the_bowl), the one whose rim radius is nearest the
    bowl profile's (a fit round the lid the tub stands on reads 0.075-0.081 for a 0.053 rim), else nearest where it is
    laid. (the bowl or None, every fit with why it was not taken)."""
    for m in fits:
        if "bowl_xy" in m:
            why = not_the_bowl(m, holder_xy)
            if why:
                m["rejected"] = why
    ok = [m for m in fits if not m.get("rejected")]
    if not ok:
        return None, fits
    r0, laid = cfg.bowl.get("rim_radius_m", None), cfg.workspace.get("bowl_centre_m", None) or [0.0, 0.0]
    return min(ok, key=lambda m: (abs(m["rim_radius_m"] - float(r0)) if r0 is not None else 0.0,
                                  np.hypot(m["bowl_xy"][0] - laid[0], m["bowl_xy"][1] - laid[1]))), fits


def _detect_bowls(robot, cam_name: str, rgb: np.ndarray, prompts, threshold: float):
    """Fast learned bowl_seg.pt (TRT/torch, ~5-25 ms) primary finder with automatic SAM3 fallback."""
    bm = cfg.get("perception.bowl_model", None) or {}
    if bool(bm.get("use", True)):
        try:
            from rammp_feeding import bowl_model
            dets, said = bowl_model.detect(rgb, conf=float(bm.get("conf", bowl_model.CONF)),
                                           log=lambda m: log.info("  %s", m))
            log.info("  bowl_model (%s): %s", cam_name, said)
            if dets:
                return dets
            log.info("  bowl_model found no bowl on %s -- falling back to SAM3", cam_name)
        except Exception as e:  # noqa: BLE001
            log.info("  bowl_model unavailable (%s: %s) -- falling back to SAM3", type(e).__name__, e)
    dets = robot.detect(cam_name, list(prompts), float(threshold))
    if dets and cam_name == "camera":
        try:
            from rammp_feeding import fork_holder_model
            fh, _ = fork_holder_model.masks(rgb, log=lambda m: log.debug("  %s", m))
            hm = fh["holder"][1] if "holder" in fh else (fh["fjork_top"][1] if "fjork_top" in fh else None)
            if hm is not None:
                kept = [d for d in dets
                        if float(np.logical_and(d.mask, hm).sum()) / max(1, int(np.count_nonzero(d.mask))) < 0.30]
                if len(kept) < len(dets):
                    log.info("  filtered %d SAM3 bowl candidate(s) overlapping fork holder mask", len(dets) - len(kept))
                dets = kept
        except Exception:  # noqa: BLE001
            pass
    return dets


def fork_look_reading(robot, arm, out: Path | None = None) -> dict:
    """from_fork_look's camera part, the arm still at fork_look: a colour frame, the depth median, SAM3 with
    perception.bowl_prompts and each mask's rim fit (the utensil's image region left out) -> dict(fits, o, q). Needs
    no opening: the pick runs it beside the holder's find (fork.hover_step), the opening applied after (from_fork_look)."""
    from rammp_feeding.scene import camera_pose
    q = arm.q()
    cam, model = robot.cameras["camera"], robot.camera_model("camera")
    since = time.time()
    _, rgb = cam.frame(after=since)
    D = cam.depth_median(int(cfg.perception.depth_frames), since, wait_s=float(cfg.perception.depth_wait_s))
    record.save_image(out, "bowl_look.jpg", rgb)
    o, Rc = camera_pose(arm, q)
    pc = model.depth_points(D)
    uv = np.round(np.stack(model.pixel(pc.T), 1)).astype(int)
    dets = _detect_bowls(robot, "camera", rgb, cfg.perception.bowl_prompts, float(cfg.perception.bowl_score_threshold))
    ute = np.zeros(rgb.shape[:2], bool)
    x1, y1, x2, y2 = (int(v) for v in cfg.utensil.image_region_px)
    ute[y1:y2, x1:x2] = True
    H, W = rgb.shape[:2]
    fits = []
    for d in dets:
        m = dict(bowl_at(d.mask, d.box, uv, pc @ Rc.T + o, leave_out=_in(ute, uv)),
                 label=d.label, score=round(float(d.score), 2))
        x1, y1, x2, y2 = d.box
        m["edge_clipped"] = bool(min(x1, y1, W - x2, H - y2) < 6)
        fits.append(m)
    return dict(fits=fits, o=o, q=q)


def from_fork_look(robot, arm, holder_xy=None, out: Path | None = None, reading: dict | None = None) -> dict:
    """The bowl as the wrist camera sees it from where the arm is now (fork_look, at the fork pick: the container beside
    the holder, about 0.35-0.5 m away): SAM3 with perception.bowl_prompts, its depth through the measured mount, locate's
    own rim fit, the utensil's image region left out (as refine), held to the sanity limits (choose). Never moves.
    reading: fork_look_reading's, taken already (beside the holder's find); None: taken here.
    -> dict(bowl_xy, rim_radius_m, table_z, bowl_top_z, range_m, t), or dict(none=why)."""
    if reading is None:
        reading = fork_look_reading(robot, arm, out)
    o, q = reading["o"], reading["q"]
    best, fits = choose(reading["fits"], holder_xy)
    for m in fits:
        log.info("    fork_look: %s %.2f %s", m["label"], m["score"], "the bowl" if m is best else m.get("rejected"))
    if best is None:
        why = "the wrist camera sees no bowl from fork_look (%d candidates: %s)" % (
            len(fits), "; ".join(m["rejected"] for m in fits) or "none")
        record.event("fork_look_bowl", none=why, fits=fits)
        log.info("  the bowl from fork_look: none -- %s", why)
        return dict(none=why)
    res = dict({k: best[k] for k in ("bowl_xy", "rim_radius_m", "table_z", "bowl_top_z")}, t=time.time(),
               range_m=round(float(np.linalg.norm(np.r_[best["bowl_xy"], best["bowl_top_z"]] - o)), 3),
               label=best["label"], score=best["score"], edge_clipped=bool(best.get("edge_clipped", False)),
               joints=[round(float(v), 3) for v in q])
    laid = cfg.workspace.get("bowl_centre_m", None)
    log.info("  the bowl from fork_look: (%.3f, %.3f), rim radius %.3f m, table z %.3f, top z %.3f, %.2f m from the "
             "camera%s%s", *res["bowl_xy"], res["rim_radius_m"], res["table_z"], res["bowl_top_z"], res["range_m"],
             " [edge-clipped: will refine over bowl]" if res["edge_clipped"] else "",
             "" if laid is None else "; %.0f mm from where it is laid (%.3f, %.3f)" % (
                 1000 * np.hypot(res["bowl_xy"][0] - laid[0], res["bowl_xy"][1] - laid[1]), *laid))
    record.event("fork_look_bowl", **res, fits=fits)
    return res


def _sel(key: str, default):
    v = cfg.get("perception.bowl_from_selection.%s" % key, default)
    return default if v is None else v


def meal_selected() -> bool:
    """The kept selection is meal_mode's own look's (rammp_feeding.meal_look: an item the wrist camera measured from
    over the table, id meal_<role>_<n>), not the stack's tracker's."""
    from rammp_feeding import selection
    return str(selection.kept().get("instance_id", "")).startswith("meal_")


def selection_on() -> bool:
    """Whether the first look's bowl may come from the food container the user tapped, as the stack's tracker placed it
    (perception.bowl_from_selection.use); only with no scene camera of our own (perception.scene.use false) -- or
    where the selection is meal_mode's own look's (meal_selected, meal.bowl_from_look): the wrist camera's own
    measurement from the meal's look, in place of the scene camera's and whatever bowl_from_selection.use says (that
    key is about the stack's tracker, which Snorlax turns off; 2026-12-10 16:29 it turned the meal's look off too and
    the eat leg took fork_look's bowl instead)."""
    if meal_selected() and bool(cfg.get("meal.bowl_from_look", True)):
        return True
    return bool(_sel("use", True)) and not in_use()


def _meal_look_top(got: dict, tz: float) -> float | None:
    """The top the meal's look measured for the selected bowl (its record's box: centre z + half its height, as
    meal_look.world writes it), or None when it is not one of the look's or reads off the table (tz + 0.02 .. 0.14,
    site_bowl's limits for fork_look's)."""
    if not str(got.get("instance_id", "")).startswith("meal_"):
        return None
    raw, size = got.get("raw_xyz"), got.get("size_m")
    try:
        top = float(raw[2]) + 0.5 * float(size[2])
    except (TypeError, IndexError, ValueError):
        return None
    return top if np.isfinite(top) and tz + 0.02 <= top <= tz + 0.14 else None


def _holder_xy():
    """The fork's opening where the last pick found it (utensil_state.json's stand), or None."""
    try:
        from rammp_feeding import fork
        c = (fork.state().get("stand") or {}).get("centre")
        return None if c is None else [float(c[0]), float(c[1])]
    except Exception:  # noqa: BLE001
        return None


def from_selection(robot) -> dict:
    """The bowl as the tapped food container (rammp_feeding.selection: the orchestrator's world state at the activate
    before this goal, the stack's tracker's box): its x/y in the arm's base frame, the box's front-surface bias taken off
    (front_bias_frac), held to fork_look's sanity limits (not_the_bowl: on the table, its radius the bowl's, near where
    it is laid, off the fork's holder), its height the site's table and the bowl's profile. Never moves, never raises
    -> dict(bowl_xy, rim_radius_m, table_z, bowl_top_z, t, selected=...) or dict(none=why[, selected=...])."""
    from rammp_feeding import selection
    if not selection_on():
        return dict(none="perception.bowl_from_selection.use false" if not in_use() else "a scene camera of our own")
    got = selection.locate(robot, str(cfg.arm.base_frame), list(_sel("classes", ["food container"])),
                           float(_sel("max_age_s", 3.0)), float(_sel("nearest_m", 0.10)),
                           float(_sel("front_bias_frac", 0.5)))
    if "none" in got:
        log.info("  the bowl from the tapped food container: none -- %s", got["none"])
        record.event("selection_bowl", **got)
        return got
    try:
        h = float(cfg.bowl.height_m)
    except (TypeError, ValueError, KeyError, AttributeError) as e:
        return dict(none="the bowl height unset (%s)" % e)
    tz_site = cfg.workspace.get("table_height_m", None)
    raw = got.get("raw_xyz")
    z_trk = float(raw[2]) - 0.5 * h if raw is not None and len(raw) >= 3 and np.isfinite(raw[2]) else None
    if tz_site is None:
        if z_trk is None:
            return dict(none="the site's table height unset")
        tz = z_trk
    else:
        tz = float(tz_site)
        if z_trk is not None and abs(z_trk - tz) > 0.06:
            tz = z_trk
    fit = dict(bowl_xy=list(got["xy"]), rim_radius_m=float(got["radius_m"]), table_z=tz, bowl_top_z=tz + h)
    why = not_the_bowl(fit, _holder_xy(), tapped=True)
    sel = {k: got[k] for k in ("instance_id", "tapped", "how", "age_s", "raw_xyz", "shift_m", "radius_m", "size_m",
                               "range_m", "perception_class")}
    if why:
        why = "the tracked %s at (%.3f, %.3f) is refused: %s" % (got["instance_id"], *got["xy"], why)
        log.info("  the bowl from the tapped food container: none -- %s", why)
        record.event("selection_bowl", none=why, selected=sel)
        return dict(none=why, selected=sel)
    log.info("  the bowl from the tapped food container: %s; the tracker's box centre (%.3f, %.3f, z %.3f), %.2f m from "
             "the scene camera, moved %.0f mm away from it (its front-surface bias: %.2f x radius %.3f m) -> (%.3f, "
             "%.3f); its height the site's table's, not the tracker's (its centre %+.0f mm off the profile's)",
             got["how"], *got["raw_xyz"], got["range_m"], 1000 * got["shift_m"], float(_sel("front_bias_frac", 0.5)),
             got["radius_m"], *got["xy"], 1000 * (got["raw_xyz"][2] - (tz + 0.5 * h)))
    res = dict(fit, t=time.time(), selected=sel)
    top = _meal_look_top(got, tz)
    if top is not None:                                 # (the meal's look: the wrist camera measured its top -- never
        r0, tol = cfg.bowl.get("rim_radius_m", None), float(_fb("rim_radius_tol_m", 0.02))   # lower than the profile's)
        r = float(got["radius_m"]) if r0 is None else float(np.clip(got["radius_m"], float(r0) - tol, float(r0) + tol))
        res.update(bowl_top_z=max(fit["bowl_top_z"], top),
                   meal_look=dict(rim_radius_m=round(r, 3), table_z=tz, bowl_top_z=max(fit["bowl_top_z"], top),
                                  range_m=round(float(got["range_m"]), 3)))
        log.info("  the bowl's top as the meal's look measured it: z %.3f (the profile's %.3f): taken", top,
                 fit["bowl_top_z"])
    record.event("selection_bowl", **res)
    return res


def cup_from_selection(robot, bowl_xy: list[float] | None = None) -> dict | None:
    """Extract any fresh drink cup / mug from the orchestrator's world snapshot (selection.kept()) so feeding's
    RAMMP-CuRobo 3-obstacle world knows the drink cup location even on the first meal before drinking runs."""
    from rammp_feeding import selection
    C = cfg.get("workspace.drink_cup", None) or {}
    if not bool(C.get("use", True)):
        return None
    classes = list(C.get("classes", ["drink cup", "cup", "mug"]))
    got = selection.locate_any(robot, str(cfg.arm.base_frame), classes,
                               max_age_s=float(C.get("max_age_s", 10.0)),
                               front_bias_frac=float(_sel("front_bias_frac", 0.5)))
    if got is None:
        return None
    xy = [float(got["xy"][0]), float(got["xy"][1])]
    # Sanity check: must sit inside padded table extent and not overlap the bowl itself
    ext = cfg.workspace.get("table_extent_m", None)
    if ext is not None:
        m = 0.12
        if not (float(ext["x"][0]) - m <= xy[0] <= float(ext["x"][1]) + m and
                float(ext["y"][0]) - m <= xy[1] <= float(ext["y"][1]) + m):
            return None
    if bowl_xy is not None and float(np.hypot(xy[0] - float(bowl_xy[0]), xy[1] - float(bowl_xy[1]))) < 0.08:
        return None
    log.info("  the drink cup from the scene tracker (%s, %.1f s old): (%.3f, %.3f) -- added to cuRobo 3-obstacle world",
             got["instance_id"], got["age_s"], xy[0], xy[1])
    return dict(cup_xy=xy, instance_id=got["instance_id"], age_s=round(float(got["age_s"]), 2),
                perception_class=got.get("perception_class"))


def from_scene_fallback(robot, out: Path | None = None, holder_xy=None) -> dict | None:
    """Fast 1-shot coarse bowl fallback from the wide-angle scene camera using learned bowl_seg.pt (~20 ms) when
    fork_look missed the bowl completely. Completely non-fatal: returns None if scene_camera or TF is unavailable."""
    if robot is None or "scene_camera" not in getattr(robot, "cameras", {}):
        return None
    try:
        from rammp_feeding import bowl_model
        T, _ = extrinsic(robot)
        cam = robot.cameras["scene_camera"]
        since = time.time()
        _, rgb = cam.frame(after=since - 0.5)
        D = cam.depth_median(3, since - 0.5, wait_s=1.0, min_frames=1)
        record.save_image(out, "scene_fallback.jpg", rgb)
        p, uv = _points(robot, D, T)
        bm = cfg.get("perception.bowl_model", None) or {}
        dets, said = bowl_model.detect(rgb, conf=float(bm.get("conf", bowl_model.CONF)),
                                       log=lambda m: log.info("  %s", m))
        log.info("  scene_camera fallback: %s", said)
        if not dets:
            return None
        fits = [dict(bowl_at(d.mask, d.box, uv, p), label=d.label, score=round(float(d.score), 2)) for d in dets]
        best, _ = choose(fits, holder_xy)
        if best is None:
            return None
        log.info("  coarse bowl from scene_camera fallback: (%.3f, %.3f), rim %.3f m (will refine over bowl)",
                 *best["bowl_xy"], best["rim_radius_m"])
        return dict({k: best[k] for k in ("bowl_xy", "rim_radius_m", "table_z", "bowl_top_z")},
                    t=time.time(), label=best["label"], score=best["score"], source="scene_fallback")
    except Exception as e:  # noqa: BLE001
        log.info("  scene_camera fallback unavailable (%s: %s)", type(e).__name__, e)
        return None


def _right_of_holder_xy() -> list[float] | None:
    """Coarse look target ~18 cm to the right of the fork holder (where the bowl sits relative to the holder),
    clamped inside workspace.table_extent_m, when neither fork_look nor scene_camera saw the bowl."""
    hxy = _holder_xy()
    if hxy is None:
        return None
    sign = 1.0 if str(cfg.workspace.get("user_side", "-y")) == "+y" else -1.0
    x, y = float(hxy[0]), float(hxy[1]) + sign * 0.18
    ext = cfg.workspace.get("table_extent_m", None)
    if ext is not None:
        x = float(np.clip(x, min(ext["x"]), max(ext["x"])))
        y = float(np.clip(y, min(ext["y"]), max(ext["y"])))
    return [x, y]


def site_bowl(out: Path | None, fresh: dict | None = None, tracked: dict | None = None,
              tracked_cup: dict | None = None, scene_fb: dict | None = None) -> dict:
    """The first look's bowl with no scene camera -> state_dir/scene_state.json, the first of: the tapped food container
    as the stack's tracker placed it (tracked: from_selection's, perception.bowl_from_selection); this meal's own reading
    from the fork pick's look (fresh: from_fork_look's, perception.fork_look_bowl); else -- the fallback, said as such
    -- where the operator lays it (workspace.bowl_centre_m). Its size the profile's (bowl.rim_radius_m, bowl.height_m:
    a ruler), on the site's table (workspace.table_height_m), trusted to perception.bowl_from_selection.error_m (the
    tracker's) or workspace.bowl_centre_error_m until the wrist camera measures it from over it. A fork_look reading is
    this meal's only: older than perception.fork_look_bowl.max_age_s, not used."""
    from rammp_feeding.config import unmeasured
    missing = [k for k in unmeasured() if k.startswith(("bowl.", "workspace."))]
    if missing:
        raise RuntimeError("no scene camera (perception.scene.use false): set %s in local.yaml" % ", ".join(missing))
    tz = float(cfg.workspace.table_height_m)
    laid = [float(v) for v in cfg.workspace.bowl_centre_m]
    st = dict(bowl_xy=laid, table_z=tz, bowl_top_z=tz + float(cfg.bowl.height_m),
              rim_radius_m=float(cfg.bowl.rim_radius_m), t=time.time(), extrinsic="the site (no scene camera)",
              source="site", record=str(out) if out is not None else None)
    age = None if not fresh or "bowl_xy" not in fresh else time.time() - float(fresh["t"])
    fresh_ok = age is not None and age <= float(_fb("max_age_s", 300.0))
    if tracked and "bowl_xy" in tracked:
        st.update(bowl_xy=[float(v) for v in tracked["bowl_xy"]], source="selection", selected=tracked["selected"],
                  measured_at=tracked["t"], laid_xy=laid)
        if tracked.get("meal_look"):                    # (meal_mode's look: the wrist camera's own reading -- its top
            st.update(source="meal_look", bowl_top_z=float(tracked["meal_look"]["bowl_top_z"]),   # measured, kept as
                      measured=dict(tracked["meal_look"], laid_xy=laid))    # fork_look's is, for skip_wrist_look)
        also = ""
        if fresh_ok:
            st["fork_look_xy"] = [float(v) for v in fresh["bowl_xy"]]
            also = "; the fork_look reading (%.3f, %.3f) %.0f mm from it" % (
                *fresh["bowl_xy"], 1000 * float(np.hypot(*np.subtract(fresh["bowl_xy"], st["bowl_xy"]))))
            f_top = fresh.get("bowl_top_z")
            if st["source"] == "meal_look" and f_top is not None and np.isfinite(f_top) and \
                    tz + 0.02 <= float(f_top) <= tz + 0.14 and float(f_top) > st["bowl_top_z"]:
                st["bowl_top_z"] = st["measured"]["bowl_top_z"] = float(f_top)   # (two wrist readings: the higher top)
        meal = st["source"] == "meal_look"
        log.info("  the bowl from %s (%s, %s): (%.3f, %.3f) (+-%.2f m), %.0f mm from where it is laid (%.3f, %.3f)%s; "
                 "rim radius %.3f m, table z %.3f, top z %.3f (%s)",
                 "the meal's look" if meal else "the tapped food container", tracked["selected"]["instance_id"],
                 "the wrist camera's" if meal else "the tracker's", *st["bowl_xy"], float(cfg.workspace.bowl_centre_error_m if meal else
                                                         _sel("error_m", 0.04)),
                 1000 * np.hypot(st["bowl_xy"][0] - laid[0], st["bowl_xy"][1] - laid[1]), *laid, also,
                 st["rim_radius_m"], tz, st["bowl_top_z"],
                 "the look's measured top, the site's table" if meal else "the profile's, the site's table")
    elif fresh_ok:
        top_z = st["bowl_top_z"]
        m_top = fresh.get("bowl_top_z")
        if m_top is not None and np.isfinite(m_top) and tz + 0.02 <= float(m_top) <= tz + 0.14:
            top_z = max(top_z, float(m_top))
        m_tz = fresh.get("table_z")
        use_tz = float(m_tz) if (m_tz is not None and np.isfinite(m_tz) and abs(float(m_tz) - tz) <= 0.025) else tz
        st.update(bowl_xy=[float(v) for v in fresh["bowl_xy"]], table_z=use_tz, bowl_top_z=top_z, source="fork_look",
                  measured_at=fresh["t"], edge_clipped=bool(fresh.get("edge_clipped", False)),
                  measured=dict({k: fresh[k] for k in ("rim_radius_m", "table_z", "bowl_top_z", "range_m")},
                                laid_xy=laid))
        if tracked:
            st["selection_none"] = tracked.get("none")
        log.info("  the bowl as the wrist camera saw it from fork_look at this meal's start (%.0f s ago): (%.3f, %.3f) "
                 "(+-%.2f m), %.0f mm from where it is laid (%.3f, %.3f); rim radius %.3f m, table z %.3f, top z %.3f "
                 "(%s)%s%s", age, *st["bowl_xy"], float(cfg.workspace.bowl_centre_error_m),
                 1000 * np.hypot(st["bowl_xy"][0] - laid[0], st["bowl_xy"][1] - laid[1]), *laid,
                 st["rim_radius_m"], use_tz, st["bowl_top_z"],
                 "wrist-measured table" if use_tz != tz else "the profile's, the site's table",
                 " [edge-clipped]" if st["edge_clipped"] else "",
                 "" if not tracked else "; not the tapped food container's: %s" % tracked.get("none"))
    elif scene_fb and "bowl_xy" in scene_fb:
        st.update(bowl_xy=[float(v) for v in scene_fb["bowl_xy"]], source="scene_fallback",
                  measured_at=scene_fb["t"], laid_xy=laid)
        log.info("  the bowl from scene_camera fallback: (%.3f, %.3f), %.0f mm from laid (%.3f, %.3f); will refine "
                 "with wrist camera over bowl", *st["bowl_xy"],
                 1000 * np.hypot(st["bowl_xy"][0] - laid[0], st["bowl_xy"][1] - laid[1]), *laid)
    else:
        why = ("perception.fork_look_bowl.use false" if not fork_look_on() else
               "no look at fork_look this meal (the pick skipped or stopped)" if not fresh else fresh["none"]
               if "none" in fresh else "the reading from fork_look is %.0f s old" % age)
        st["fallback"] = why
        if tracked:
            st["selection_none"] = tracked.get("none")
            why = "%s; not the tapped food container's: %s" % (why, tracked.get("none"))
        roh = _right_of_holder_xy()
        if roh is not None:
            st["bowl_xy"] = roh
            st["source"] = "right_of_holder"
            log.info("  FALLBACK, looking 18 cm right of the fork holder (%s): (%.3f, %.3f); will refine with wrist "
                     "camera over bowl", why, *st["bowl_xy"])
        else:
            log.info("  FALLBACK, the bowl where it is laid (workspace.bowl_centre_m; no scene camera, %s): (%.3f, %.3f) "
                     "(+-%.2f m), rim radius %.3f m, table z %.3f, top z %.3f", why, *st["bowl_xy"],
                     float(cfg.workspace.bowl_centre_error_m), st["rim_radius_m"], tz, st["bowl_top_z"])
    if tracked_cup and "cup_xy" in tracked_cup:
        st["cup_xy"] = [round(float(v), 4) for v in tracked_cup["cup_xy"]]
        st["cup_selected"] = tracked_cup
    (state_dir() / "scene_state.json").write_text(json.dumps(st, indent=1))
    record.event("located", **st)
    return st


def locate(robot, out: Path | None, fresh: dict | None = None) -> dict:
    """The meal's first look's bowl: the scene camera's (perception.scene.use), or with none site_bowl's -- the tapped
    food container as the stack's tracker placed it (from_selection), this meal's from_fork_look reading (fresh) where
    there is one, else where it is laid. Also records any fresh drink cup from the orchestrator's world snapshot into
    scene_state.json['cup_xy'] for RAMMP-CuRobo's 3-obstacle world."""
    from rammp_feeding import fakes
    if fakes.on("food"):                                # (a new meal: every fake piece back in the bowl)
        fakes.refill()
    meal = from_selection(robot) if in_use() and selection_on() else None   # (meal_mode's look, a scene camera or not)
    if not in_use() or (meal and "bowl_xy" in meal):
        tracked = meal if meal is not None else from_selection(robot) if selection_on() else None
        bxy = tracked.get("bowl_xy") if isinstance(tracked, dict) else None
        tracked_cup = cup_from_selection(robot, bowl_xy=bxy)
        fresh_ok = bool(fresh and "bowl_xy" in fresh
                        and (time.time() - float(fresh["t"])) <= float(_fb("max_age_s", 300.0)))
        scene_fb = None if (tracked and "bowl_xy" in tracked) or fresh_ok else from_scene_fallback(robot, out, _holder_xy())
        return site_bowl(out, fresh, tracked, tracked_cup=tracked_cup, scene_fb=scene_fb)
    T, source = extrinsic(robot)
    cam = robot.cameras["scene_camera"]
    since = time.time()
    _, rgb = cam.frame()
    D = cam.depth_median(15, since, wait_s=5.0)
    record.save_image(out, "scene_colour.jpg", rgb)
    record.save_npy(out, "scene_depth.npy", D)
    p, uv = _points(robot, D, T)
    dets = _detect_bowls(robot, "scene_camera", rgb, PS.bowl_prompts, float(PS.score_threshold))
    ref = list(cfg.workspace.bowl_centre_m)                # where the operator lays the bowl
    cands = []
    for d in sorted(dets, key=lambda d: -d.score):
        cands.append(bowl_at(d.mask, d.box, uv, p))
    if out is not None:
        im = Image.fromarray(rgb)
        dr = ImageDraw.Draw(im)
        for m in cands:
            dr.rectangle(m["box"], outline=(239, 68, 68) if m.get("rejected") else (34, 197, 94), width=3)
            dr.text((m["box"][0], m["box"][1] - 14), m.get("rejected") or "(%.3f, %.3f)" % tuple(m["bowl_xy"]),
                    fill=(255, 255, 255))
        record.save_image(out, "scene_detection.jpg", im)
    ok = [m for m in cands if not m.get("rejected")]
    if not ok:
        raise RuntimeError("no bowl in the scene camera's view (%d candidates: %s)"
                           % (len(cands), ", ".join(m["rejected"] for m in cands) or "none"))
    best = min(ok, key=lambda m: np.hypot(m["bowl_xy"][0] - ref[0], m["bowl_xy"][1] - ref[1]))
    st = dict(best, t=time.time(), extrinsic=source, record=str(out) if out is not None else None)
    (state_dir() / "scene_state.json").write_text(json.dumps(st, indent=1))
    log.info("  the bowl at (%.3f, %.3f) (+-%.2f m), rim radius %.3f m, table z %.3f, top z %.3f", *best["bowl_xy"],
             float(SC.error_m), best["rim_radius_m"], best["table_z"], best["bowl_top_z"])
    record.event("located", **st)
    return st


def refine(robot, arm, max_off_m: float | None = None, edge_px: float = 6.0) -> dict:
    """The bowl as the wrist camera sees it from food_detect_start (SAM3 with perception.bowl_prompts, its depth through
    the measured mount, locate's own fit, the utensil's own pixels left out): of its bowls, the one nearest the latest
    reading, however far, gives scene_state.json its centre, radius and the table's height round it. The bowl's top stays
    the first look's (the scene camera's, or the site's ruler). Refused only when the wrist camera sees no bowl.

    max_off_m (meal_mode's look aimed at the place its far look measured, rammp_feeding/aimed_look.py): a bowl further
    than this from the first look's place is another thing, not taken -- with none nearer, "sees no bowl". The state's
    refine_clipped says whether the bowl taken touches the picture's edge (within edge_px): a part of it."""
    from rammp_feeding import aimed_look
    from rammp_feeding.scene import camera_pose
    cam, model = robot.cameras["camera"], robot.camera_model("camera")
    since = time.time()
    _, rgb = cam.frame(after=since)
    D = cam.depth_median(int(cfg.perception.depth_frames), since, wait_s=float(cfg.perception.depth_wait_s))
    record.save_image(record.here(), "wrist_look.jpg", rgb)      # (the run record: what the wrist camera saw)
    o, Rc = camera_pose(arm)
    f = state_dir() / "scene_state.json"
    st = read_json(f)
    ute = np.zeros(rgb.shape[:2], bool)                 # the utensil itself, always in view: neither bowl nor table
    x1, y1, x2, y2 = (int(v) for v in cfg.utensil.image_region_px)
    ute[y1:y2, x1:x2] = True
    pc = model.depth_points(D)
    uv = np.round(np.stack(model.pixel(pc.T), 1)).astype(int)
    dets = _detect_bowls(robot, "camera", rgb, cfg.perception.bowl_prompts, float(cfg.perception.bowl_score_threshold))
    fits = [dict(bowl_at(d.mask, d.box, uv, pc @ Rc.T + o, leave_out=_in(ute, uv)),
                 edge_clipped=aimed_look.clipped(d.box, rgb.shape, edge_px)) for d in dets]
    bowls = [m for m in fits if "bowl_xy" in m]
    placed = st.get("scene_bowl_xy", st["bowl_xy"])       # (the first look's own reading, kept through refinements)
    if max_off_m is not None:
        kept = []
        for m in bowls:
            d = aimed_look.off_m(m["bowl_xy"], placed)
            if d > float(max_off_m):
                m["rejected"] = "%.0f mm from where the first look placed the bowl (over %.0f): another thing" % (
                    1000 * d, 1000 * float(max_off_m))
            else:
                kept.append(m)
        bowls = kept
    hxy = _holder_xy()
    min_h = float(_fb("min_from_holder_m", 0.08))
    if hxy is not None and min_h > 0:
        kept = []
        for m in bowls:
            d = float(np.hypot(m["bowl_xy"][0] - hxy[0], m["bowl_xy"][1] - hxy[1]))
            if d < min_h:
                m["rejected"] = "%.0f mm from the fork's holder: the holder" % (1000 * d)
            else:
                kept.append(m)
        bowls = kept
    if not bowls:
        raise RuntimeError("the wrist camera sees no bowl (%d candidates: %s)" % (len(fits), ", ".join(
            m.get("rejected") for m in fits) or "none"))
    fit = min(bowls, key=lambda m: np.hypot(*np.subtract(m["bowl_xy"], st["bowl_xy"])))
    scene_xy = st.get("scene_bowl_xy", st["bowl_xy"])     # the first look's own reading, kept through refinements
    moved = 1000 * float(np.hypot(*np.subtract(fit["bowl_xy"], scene_xy)))
    log.info("  the wrist camera: the bowl at (%.3f, %.3f), %.0f mm from the first look's (source %s), rim radius %.3f "
             "m; the table z %.3f (%+.0f mm)", *fit["bowl_xy"], moved, st.get("source", "scene camera"),
             fit["rim_radius_m"], fit["table_z"], 1000 * (fit["table_z"] - st["table_z"]))
    if st.get("source") == "selection" and "fork_look_xy" in st:      # (both coarse readings, against the measurement)
        log.info("  the first look's sources against it: the tracker's %.0f mm off, the fork_look reading's %.0f mm",
                 moved, 1000 * float(np.hypot(*np.subtract(fit["bowl_xy"], st["fork_look_xy"]))))
    st["refine_moved_mm"] = round(moved, 1)
    st["refine_clipped"] = bool(fit.get("edge_clipped", False))
    if st["refine_clipped"]:
        log.info("  the wrist camera: that bowl's box %s touches the picture's edge: part of it is out of view", fit["box"])
    tz = float(fit["table_z"])
    tz_site = cfg.workspace.get("table_height_m", None)
    if tz_site is not None and abs(tz - float(tz_site)) > 0.025:
        log.info("  the wrist camera's table z %.3f is %.0f mm off the site's %.3f -- keeping site table_z",
                 tz, 1000 * abs(tz - float(tz_site)), float(tz_site))
        tz = float(tz_site)
    dz_table = tz - float(st["table_z"])
    top_z = float(st["bowl_top_z"]) + (dz_table if abs(dz_table) > 0.015 else 0.0)
    f_top = fit.get("bowl_top_z")
    if f_top is not None and np.isfinite(f_top) and tz + 0.02 <= float(f_top) <= tz + 0.14:
        top_z = max(top_z, float(f_top))
    st.update({k: fit[k] for k in ("bowl_xy", "rim_radius_m") if k in fit},
              table_z=tz, bowl_top_z=top_z, scene_bowl_xy=list(scene_xy), refined_by="the wrist camera")
    f.write_text(json.dumps(st, indent=1))
    record.event("refined", **st)
    return st


def skip_wrist_look() -> str | None:
    """perception.fork_look_bowl.skip_wrist_look (off by default): this meal's bowl read from fork_look (scene_state.json
    source fork_look: fresh, within max_age_s, through choose's limits -- never the laid place's fallback, never a scene
    camera's) taken as the wrist camera's reading from over it, so rammp detect's second look (refine: about 3 s on
    Snorlax, 1-4 mm off fork_look's in the 2026-12-05 runs) is skipped: its rim radius and table as fork_look measured
    them, refined_by said so (scene.workspace's error_m: perception.wrist_bowl_error_m, as after refine). The same for
    meal_mode's look (source meal_look: the wrist camera's own depth from over the table, as fork_look's). Returns why
    it was skipped, or None (refine runs, as before)."""
    if not bool(_fb("skip_wrist_look", False)):
        return None
    f = state_dir() / "scene_state.json"
    st = read_json(f)
    if st.get("source") not in ("fork_look", "meal_look") or "measured" not in st or st.get("fallback") or \
            st.get("edge_clipped"):
        return None
    if st.get("refined_by"):                            # (already taken as the wrist camera's: cli.detect asks before
        return str(st["refined_by"])                    # its first move and again after it)
    m = st["measured"]
    tz = float(m["table_z"])
    tz_site = cfg.workspace.get("table_height_m", None)
    if tz_site is not None and abs(tz - float(tz_site)) > 0.025:
        log.info("  fork_look's table z %.3f is %.0f mm off the site's %.3f -- keeping site table_z",
                 tz, 1000 * abs(tz - float(tz_site)), float(tz_site))
        tz = float(tz_site)
    h_bowl = cfg.bowl.get("height_m", None)
    top_z = tz + float(h_bowl) if h_bowl is not None else float(st["bowl_top_z"])
    m_top = m.get("bowl_top_z")
    if m_top is not None and np.isfinite(m_top) and tz + 0.02 <= float(m_top) <= tz + 0.14:
        top_z = max(top_z, float(m_top))
    st.update(rim_radius_m=float(m["rim_radius_m"]), table_z=tz, bowl_top_z=top_z,
              scene_bowl_xy=list(st.get("scene_bowl_xy", st["bowl_xy"])),
              refined_by="%s (wrist look skipped)" % st["source"])
    f.write_text(json.dumps(st, indent=1))
    record.event("refined", **st)
    why = "the bowl as read from %s %.0f s ago (perception.fork_look_bowl.skip_wrist_look)" % (
        "the meal's look" if st["source"] == "meal_look" else "fork_look",
        time.time() - float(st.get("measured_at", st["t"])))
    log.info("  the wrist camera's look over the bowl skipped: %s; rim radius %.3f m", why, st["rim_radius_m"])
    return why


# ------------------------------------------------------------------ calibration
def camera_in_base(B: np.ndarray, C: np.ndarray, link_from_colour: np.ndarray) -> np.ndarray:
    """base <- the camera's link frame, from the board in the base frame (B), the board in its colour optical frame (C),
    and its link <- colour optical frame (its driver's /tf_static)."""
    return B @ np.linalg.inv(C) @ np.linalg.inv(link_from_colour)


def calibrate(robot, arm) -> dict | None:
    """This camera's pose through the board: what it sees of it here, then the wrist camera's route over it (from
    feeding_start and back; the board kept still); written and published."""
    from rammp_feeding import wrist_calibration as wc
    from rammp_feeding.scene import cam_in_tool, cam_rot
    if not in_use():
        raise RuntimeError("no scene camera in use (perception.scene.use false): nothing to calibrate")
    if from_platform():
        raise RuntimeError("the robot's own /tf_static places the scene camera (scene_camera.pose_from: platform): "
                           "nothing to calibrate")
    model, cam = robot.camera_model("scene_camera"), robot.cameras["scene_camera"]
    _, rgb = cam.frame(after=time.time())
    record.save_image(record.here(), "scene_board.jpg", rgb)
    C, n = wc.board_pose(model, rgb)
    if C is None:
        log.info("  NOT measured: the scene camera sees %d of the board's corners, %d needed: lay it where it sees it",
                 n, int(wc.WC.min_corners))
        return None
    log.info("  the scene camera: the board, %d corners, %.2f m away", n, float(np.linalg.norm(C[:3, 3])))
    caps = wc.board_views(robot, arm)                   # the wrist camera's route over it: MOVES, back to feeding_start
    if caps is None:
        return None
    X = np.eye(4)
    X[:3, :3], X[:3, 3] = cam_rot(), cam_in_tool()
    B, spread_m, _ = wc.board_in_base(caps, X)
    T = camera_in_base(B, C, robot.transform(str(SC.link_frame), cam.colour_frame))
    res = dict(parent_frame=str(cfg.arm.base_frame), child_frame=str(SC.link_frame), xyz=[round(float(v), 5) for v in T[:3, 3]],
               quat_xyzw=[round(v, 6) for v in matrix_quat(T[:3, :3])], board_spread_m=round(spread_m, 4), corners=n,
               method="the ChArUco board, through the wrist camera", t=time.time())
    (state_dir() / "scene_extrinsic.json").write_text(json.dumps(res, indent=1))
    publish(robot)
    record.event("scene_extrinsic", **res)
    log.info("  -> %s (and on /tf_static: %s -> %s)", state_dir() / "scene_extrinsic.json", cfg.arm.base_frame,
             SC.link_frame)
    return res
