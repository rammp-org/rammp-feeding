"""The fork pick's look aimed from where the stack's tracker places things (utensil.pick.look_from_selection, off by
default), the captured fork_look the fallback -- as rammp_drinking.gaze aims the cup's look (the prior art: the
captured pose's orientation moved to the tracked object, IK nearest its joints, the planner's refusal a fall-back).

The owner's direction (2026-12-07): object places from the orchestrator's tracker, a fixed look pose only the fallback,
said when used. On Snorlax 2026-12-08 the captured fork_look looked 146 mm past the holder with the bowl out of frame
(the bowl never read from it; the holder at the frame's edge, one find failed): "look at the general area the food
container is, a bit to the left of it" -- the holder's side.

aim():  the bowl as the wrist camera read it this meal before the pick (0.8.55's look before the pick, the arm empty:
        scene_state.json, fresh), else from the tracker. The kept selection's (rammp_feeding.selection: the orchestrator's world state at the activate) fresh tracks of
        the food container class. The tracker has no class for the fork's holder and labels it "food container"
        (2026-12-08: the tapped food_container_12788 was the holder, 13-38 mm from where the pick found it): a track
        within holder_near_m of the holder's known place (utensil_state.json's stand: where the last pick or put-back
        found it) is the holder; of the others the tapped one, else the one nearest where the bowl is laid, is the
        bowl. The aim: the bowl + from_bowl_m and the holder + from_holder_m (each the point the 2026-12-08 stopgap
        fork_look aims at, (0.52, -0.16), from that night's bowl and holder), their mean where both are known.
pose:   the captured fork_look's tool moved level by how far the aim is from where its camera axis meets the table
        (its orientation kept: the fingers' turn to the opening, max_turn_deg, and the look's mount offset,
        look_offset_m, as captured), refused past max_from_captured_m; IK seeded from fork_look and the arm's joints,
        every joint min_limit_margin_deg from its limit, nearest fork_look's joints. The planner's refusal: fork_look.
second look (utensil.pick.second_look, off by default): the opening not found from the first look, one more look with
        the holder's place (its track, else where it was last found) at the view's centre, the same way -- then the
        failure as before.
Every choice logged and recorded (fork_look_source); a fallback is said on the screen too (the step's words).
"""

from __future__ import annotations

import logging
import math

import numpy as np

from rammp_feeding import record
from rammp_feeding.config import cfg
from rammp_feeding.geometry import max_step

log = logging.getLogger("rammp")

SAVED = "Looking for the fork (from its saved look)"      # the step's words where the captured fork_look is used


def _g(key: str, default):
    v = cfg.get("utensil.pick.look_from_selection.%s" % key, default)
    return default if v is None else v


def on() -> bool:
    return bool(_g("use", False))


def second_look_on() -> bool:
    return bool(cfg.get("utensil.pick.second_look", False))


def holder_known():
    """The fork's holder where the last pick or put-back found it (utensil_state.json's stand: x, y, z), or None."""
    try:
        from rammp_feeding import fork
        c = (fork.state().get("stand") or {}).get("centre")
        return None if c is None else [float(v) for v in c]
    except Exception:  # noqa: BLE001
        return None


def tracks(robot, snapshot: dict | None = None) -> tuple[list[dict], str]:
    """The kept selection's fresh tracks of the classes, each selection.point's (xy ...) with instance_id; why none."""
    from rammp_feeding import selection
    k = selection.kept() if snapshot is None else snapshot
    if not k:
        return [], "no selection kept (no activate since the last goal)"
    classes = {str(c) for c in _g("classes", ["food container"])}
    at, out = float(k.get("t", 0.0)), []
    for iid, rec in ((k.get("world") or {}).get("objects") or {}).items():
        if rec.get("perception_class") not in classes or selection._xyz(rec) is None:
            continue
        if selection._age(rec, at) > float(_g("max_age_s", 3.0)):
            continue
        try:
            T = robot.transform(str(cfg.arm.base_frame), str(rec["pose_frame_id"]))
            p = selection.point(rec, T, float(_g("front_bias_frac", 0.5)))
        except Exception as e:  # noqa: BLE001              (tf missing, a malformed record: that track not used)
            log.info("    the tracked %s: not placed (%s: %s)", iid, type(e).__name__, e)
            continue
        out.append(dict(p, instance_id=iid, tapped=iid == k.get("instance_id")))
    return out, "" if out else "no fresh %s track in the world state" % " or ".join(sorted(classes))


def split(found: list[dict], holder) -> tuple[dict | None, dict | None]:
    """(the bowl's track, the holder's track): a track within holder_near_m of the holder's known place is the holder
    (the nearest); of the rest the tapped one, else the nearest where the bowl is laid."""
    near = float(_g("holder_near_m", 0.08))
    hold, rest = [], []
    for t in found:
        d = None if holder is None else math.hypot(t["xy"][0] - holder[0], t["xy"][1] - holder[1])
        (hold if d is not None and d <= near else rest).append((d, t))
    h = min(hold, key=lambda c: c[0])[1] if hold else None
    laid = cfg.workspace.get("bowl_centre_m", None)
    rest = [t for _, t in rest]
    b = next((t for t in rest if t["tapped"]), None)
    if b is None and rest:
        b = min(rest, key=lambda t: 0.0 if laid is None else math.hypot(t["xy"][0] - laid[0], t["xy"][1] - laid[1]))
    return b, h


def wrist_bowl() -> dict | None:
    """The bowl as the wrist camera read it this meal, before the pick (engine._reach_before_pick's look, 0.8.55:
    scene_state.json refined_by the wrist camera), no older than perception.fork_look_bowl.max_age_s: a track-shaped
    dict(xy, instance_id), or None."""
    import os
    import time
    from rammp_feeding.config import read_json, state_dir
    f = state_dir() / "scene_state.json"
    try:
        st = read_json(f)
        age = time.time() - os.path.getmtime(f)
    except Exception:  # noqa: BLE001
        return None
    if st.get("refined_by") != "the wrist camera" or "bowl_xy" not in st:
        return None
    if age > float(cfg.get("perception.fork_look_bowl.max_age_s", 300.0) or 0.0):
        return None
    return dict(xy=[float(v) for v in st["bowl_xy"]][:2], instance_id="(the wrist camera's, %.0f s ago)" % age,
                tapped=False)


def aim(robot, snapshot: dict | None = None) -> dict:
    """dict(aim=[x, y], bowl, holder, how) or dict(none=why). The bowl: the wrist camera's reading before the pick
    where there is one (wrist_bowl), else the tracker's; the holder: its track, else where it was last found. Never
    raises."""
    try:
        known = holder_known()
        if known is None:                                   # (2026-12-08: the tapped "food container" was the holder:
            return dict(none="the holder's place is not known (no stand in utensil_state.json): the bowl's track "
                             "cannot be told from the holder's")       # taken as the bowl, the aim 12 cm off)
        found, why = tracks(robot, snapshot)
        wb = wrist_bowl()
        if not found and wb is None:
            return dict(none=why)
        b, h = split(found, known)
        if wb is not None:
            b = wb
        pts, how = [], []
        if b is not None:
            pts.append(np.asarray(b["xy"]) + np.asarray(_g("from_bowl_m", [0.03, 0.12]), float)[:2])
            how.append("the bowl %s at (%.3f, %.3f)" % (b["instance_id"], *b["xy"]))
        if h is not None or (known is not None and b is not None):
            hxy = h["xy"] if h is not None else known[:2]
            pts.append(np.asarray(hxy) + np.asarray(_g("from_holder_m", [-0.01, -0.09]), float)[:2])
            how.append("the holder %s at (%.3f, %.3f)" % (h["instance_id"] if h is not None else "(where last found)",
                                                          *hxy))
        if not pts:
            return dict(none="no bowl among the tracks (%s: each the holder), no wrist reading of it" % ", ".join(
                t["instance_id"] for t in found))
        a = np.mean(pts, axis=0)
        return dict(aim=[float(v) for v in a], bowl=b, holder=h, how="; ".join(how))
    except Exception as e:  # noqa: BLE001                  (never in the way: the captured look instead)
        return dict(none="the tracked places could not be read (%s: %s)" % (type(e).__name__, e))


def captured_aim(arm, z: float) -> np.ndarray:
    """Where the captured fork_look's wrist camera axis meets the level z (x, y)."""
    from rammp_feeding.scene import camera_pose, captured
    o, Rc = camera_pose(arm, captured("fork_look"))
    a = Rc[:, 2]
    return (o + a * (z - o[2]) / a[2])[:2]


def joints(arm, aim_xy, z: float) -> tuple[list[float] | None, str]:
    """IK for the captured fork_look moved level so its camera axis meets z at aim_xy: (joints, how) or (None, why)."""
    from rammp_feeding.scene import captured
    q0 = captured("fork_look")
    d = np.asarray(aim_xy, float) - captured_aim(arm, z)
    far = float(np.hypot(*d))
    if far > float(_g("max_from_captured_m", 0.15)):
        return None, "%.0f mm from where fork_look looks, more than %.0f (utensil.pick.look_from_selection." \
                     "max_from_captured_m)" % (1000 * far, 1000 * float(_g("max_from_captured_m", 0.15)))
    T, R = arm.tool(q0)
    T = np.asarray(T) + np.array([d[0], d[1], 0.0])
    need = float(_g("min_limit_margin_deg", 8.0))
    sols = [q for q in (arm.ik(T, R, s) for s in (q0, arm.q())) if q is not None]
    roomy = [q for q in sols if arm.margin(q) >= need]
    if not roomy:
        return None, "no IK for the look moved %.0f mm with every joint %.0f deg from its limit%s" % (
            1000 * far, need, "" if not sols else " (best %.1f)" % max(arm.margin(q) for q in sols))
    q = min(roomy, key=lambda q: max_step(q0, q))
    return [float(v) for v in q], "fork_look moved %.0f mm (%+.3f, %+.3f) level, its orientation kept; %.0f deg from " \
        "its joints" % (1000 * far, d[0], d[1], max_step(q0, q))


def plan(robot, arm, snapshot: dict | None = None) -> dict:
    """The computed fork look: dict(q, aim, how) or dict(none=why), logged and recorded either way."""
    a = aim(robot, snapshot)
    if "none" in a:
        return _fallback(a["none"])
    try:
        z = float(cfg.workspace.table_height_m)
        q, how = joints(arm, a["aim"], z)
    except Exception as e:  # noqa: BLE001                  (fork_look unread, the IK, the arm's joints: never in the way)
        return _fallback("the look could not be solved (%s: %s)" % (type(e).__name__, e))
    if q is None:
        return _fallback(how)
    log.info("  the look at the fork's holder, aimed from the tracker: %s -> the view's centre at (%.3f, %.3f) on the "
             "table; %s", a["how"], *a["aim"], how)
    record.event("fork_look_source", source="selection", q=q, aim=a["aim"], how=a["how"] + "; " + how)
    return dict(q=q, aim=a["aim"], how=a["how"])


def _fallback(why: str) -> dict:
    log.info("  the look at the fork's holder: FALLBACK, the captured fork_look -- %s", why)
    record.event("fork_look_source", source="captured", why=why)
    return dict(none=why)


def holder_look(robot, arm, snapshot: dict | None = None) -> dict:
    """The second look: the holder's place (its track, else where last found) at the view's centre -> dict(q, aim) or
    dict(none=why)."""
    try:
        known = holder_known()
        found, _ = tracks(robot, snapshot) if on() else ([], "")
        _, h = split(found, known)
        if h is None and known is None:
            return dict(none="the holder's place is not known (no track of it, never found)")
        xy = h["xy"] if h is not None else known[:2]
        z = float(known[2]) if known is not None else float(cfg.workspace.table_height_m)
        q, how = joints(arm, xy, z)
        if q is None:
            return dict(none=how)
        record.event("fork_look_source", source="second_look", q=q, aim=list(xy), how=how)
        return dict(q=q, aim=[float(v) for v in xy], how=how)
    except Exception as e:  # noqa: BLE001
        return dict(none="the second look could not be aimed (%s: %s)" % (type(e).__name__, e))
