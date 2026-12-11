"""The object the user tapped, where the stack's tracker last saw it: a coarse x/y in the arm's base frame to aim a first
look at, never a measurement (the wrist camera measures from there).

The orchestrator activates an engine with the tapped instance_id and its world state, at the tap and again right before
every goal. keep() holds that snapshot (from availability(): the engine library at our pin drops it after). Its
`objects[instance_id]` is perception's tracked 3D box (rammp-perception odom3d on /perception/object_detections):
`last_pose` the box's centre in `pose_frame_id` (the scene camera's optical frame), `last_size` its extent along its
own axes, `last_seen` when it was last VISIBLE (epoch s; frozen while it is occluded, the pose still predicted).

point() takes it into the arm's base frame by tf (as rammp-kitchen-capability-engines' grab_container,
scene.selected_container / camera.to_base, the prior art) and returns x/y only: on Snorlax the tracker's heights read
4-5 cm high (2026-12-07: the table's top 0.188 against 0.145 touched), so a caller takes its height from the site.

The box is fitted to the depth's points on the object's FRONT (the side the scene camera sees: odom3d takes the 8-92
percentiles of those), so its centre sits toward the camera by about half the object's radius; point() moves it that
much away from the camera, level (front_bias_frac x the radius, the radius half the box's mean footprint).

choose() picks the track: the tapped one if it is of the class and fresh (seen within max_age_s of the snapshot); else
the nearest fresh track of the class within nearest_m of where the tapped one was last (odom3d re-births ids: on
2026-12-07 drink_cup_35048 came back as drink_cup_35098 within two minutes); else none, with why."""

from __future__ import annotations

import copy
import logging
import threading
import time

import numpy as np

log = logging.getLogger("rammp")

_LOCK = threading.Lock()
_KEPT: dict = {}                          # instance_id, world (the snapshot), t (when it came: wall clock)


def keep(instance_id: str, world_state: dict) -> None:
    """The activate's selection and world state (availability()'s arguments), kept for the goal that follows."""
    with _LOCK:
        _KEPT.clear()
        _KEPT.update(instance_id=str(instance_id or ""), world=copy.deepcopy(world_state or {}), t=time.time())


def forget() -> None:
    with _LOCK:
        _KEPT.clear()


def restore(k: dict) -> None:
    """A kept() put back as it was, its time too (meal_mode: the activate's selection, after an eat leg aimed from
    its own look)."""
    with _LOCK:
        _KEPT.clear()
        _KEPT.update(copy.deepcopy(k or {}))


def kept() -> dict:
    """{instance_id, world, t} as kept, or {} (no activate since the last forget)."""
    with _LOCK:
        return copy.deepcopy(_KEPT)


def _age(rec: dict, at: float) -> float:
    seen = rec.get("last_seen")
    return float("inf") if not seen else max(0.0, at - float(seen))


def _xyz(rec: dict) -> np.ndarray | None:
    p = rec.get("last_pose")
    if not p or not rec.get("pose_frame_id"):
        return None
    try:
        return np.array([float(p["x"]), float(p["y"]), float(p["z"])])
    except (KeyError, TypeError, ValueError):
        return None


def choose(world: dict, instance_id: str, classes, at: float, max_age_s: float, nearest_m: float):
    """(instance_id, its record, how) of the track to aim at, or (None, None, why). classes: the perception_class(es)
    the action is for ("food container"); at: when the snapshot was taken (its age's reference)."""
    classes = {str(c) for c in ([classes] if isinstance(classes, str) else classes)}
    objects = world.get("objects") or {}
    if not instance_id:
        return None, None, "no object tapped (a direct goal)"
    rec = objects.get(instance_id)
    if rec is None:
        return None, None, "%s is not in the orchestrator's world state" % instance_id
    cls = rec.get("perception_class")
    if cls not in classes:
        return None, None, "the tapped %s is a %r, not a %s" % (instance_id, cls, " or ".join(sorted(classes)))
    where = _xyz(rec)
    if where is None:
        return None, None, "the tracker gives %s no position (no pose in its record)" % instance_id
    age = _age(rec, at)
    if age <= max_age_s:
        return instance_id, rec, "the tapped %s, seen %.1f s before the goal" % (instance_id, age)
    others = []
    for iid, o in objects.items():
        p = _xyz(o)
        if iid == instance_id or o.get("perception_class") not in classes or p is None:
            continue
        if o.get("pose_frame_id") != rec.get("pose_frame_id") or _age(o, at) > max_age_s:
            continue
        others.append((float(np.linalg.norm(p - where)), iid, o))
    near = [c for c in others if c[0] <= nearest_m]
    if not near:
        return None, None, ("the tapped %s was last seen %.1f s before the goal (> %.1f s) and no fresh %s is within "
                            "%.0f mm of where it was%s" % (
                                instance_id, age, max_age_s, " or ".join(sorted(classes)), 1000 * nearest_m,
                                "" if not others else " (nearest %s at %.0f mm)" % (min(others)[1], 1000 * min(others)[0])))
    d, iid, o = min(near, key=lambda c: c[0])
    return iid, o, "%s, the fresh track nearest the tapped %s (seen %.1f s before the goal, %.0f mm from where the " \
                   "tapped one was last; the tapped one %.1f s stale)" % (iid, instance_id, _age(o, at), 1000 * d, age)


def point(rec: dict, base_from_frame: np.ndarray, front_bias_frac: float) -> dict:
    """The record's box centre in the base frame (base_from_frame: base <- its pose_frame_id, 4 x 4), moved level away
    from the camera by front_bias_frac x its radius -> dict(xy, raw_xyz, radius_m, shift_m, size_m, range_m)."""
    p = _xyz(rec)
    if p is None:
        raise ValueError("no pose in the record")
    T = np.asarray(base_from_frame, float)
    c = T[:3, :3] @ p + T[:3, 3]
    s = rec.get("last_size") or {}
    size = [float(s.get(k, 0.0)) for k in ("x", "y", "z")]
    radius = 0.25 * (size[0] + size[1])                 # half the mean of the box's two level sides
    away = c[:2] - T[:2, 3]                              # the camera to the object, level
    n = float(np.linalg.norm(away))
    shift = float(front_bias_frac) * radius
    xy = c[:2] + (shift * away / n if n > 1e-6 else 0.0)
    return dict(xy=[float(v) for v in xy], raw_xyz=[float(v) for v in c], radius_m=radius, shift_m=shift,
                size_m=size, range_m=float(np.linalg.norm(c - T[:3, 3])))


def locate(robot, base_frame: str, classes, max_age_s: float = 3.0, nearest_m: float = 0.10,
           front_bias_frac: float = 0.5, snapshot: dict | None = None, max_kept_s: float | None = None) -> dict:
    """The kept selection's object, aimed at: dict(xy, raw_xyz, radius_m, shift_m, size_m, range_m, instance_id,
    tapped, how, age_s, class) or dict(none=why). max_kept_s: the snapshot itself no older than this (a goal with no
    activate before it must not take an old one; None: any -- feeding reads it after the fork's pick, a minute in).
    Never raises: anything wrong is a why (the caller falls back)."""
    k = kept() if snapshot is None else snapshot
    if not k:
        return dict(none="no selection kept (no activate since the last goal)")
    if max_kept_s is not None and time.time() - float(k.get("t", 0.0)) > float(max_kept_s):
        return dict(none="the kept selection (%s) is %.0f s old, more than %.0f: no activate before this goal" % (
            k.get("instance_id") or "nothing tapped", time.time() - float(k.get("t", 0.0)), float(max_kept_s)))
    try:
        iid, rec, how = choose(k.get("world") or {}, k.get("instance_id", ""), classes, float(k.get("t", 0.0)),
                               float(max_age_s), float(nearest_m))
        if iid is None:
            return dict(none=how)
        T = robot.transform(base_frame, str(rec["pose_frame_id"]))
        out = point(rec, T, front_bias_frac)
    except Exception as e:  # noqa: BLE001                  (tf missing, a malformed record: never in the way)
        return dict(none="the tracked position could not be read (%s: %s)" % (type(e).__name__, e))
    return dict(out, instance_id=iid, tapped=k.get("instance_id", ""), how=how, age_s=_age(rec, float(k["t"])),
                perception_class=rec.get("perception_class"))


def locate_any(robot, base_frame: str, classes, max_age_s: float = 10.0,
               front_bias_frac: float = 0.5, snapshot: dict | None = None) -> dict | None:
    """Freshest tracked object of any perception_class in `classes` from the kept orchestrator world snapshot,
    transformed into base_frame (arm_mount). Returns dict(xy, raw_xyz, radius_m, instance_id, age_s, perception_class)
    or None if no fresh matching track is present. Never raises."""
    k = kept() if snapshot is None else snapshot
    if not k:
        return None
    classes_set = {str(c).strip().lower() for c in ([classes] if isinstance(classes, str) else classes)}
    objects = (k.get("world") or {}).get("objects") or {}
    at = float(k.get("t", 0.0))
    cands = []
    for iid, rec in objects.items():
        cls = str(rec.get("perception_class") or "").strip().lower()
        if cls not in classes_set or _xyz(rec) is None:
            continue
        age = _age(rec, at)
        if age <= float(max_age_s):
            cands.append((age, iid, rec))
    if not cands:
        return None
    cands.sort(key=lambda t: t[0])
    age, iid, rec = cands[0]
    try:
        T = robot.transform(base_frame, str(rec["pose_frame_id"]))
        out = point(rec, T, front_bias_frac)
    except Exception:  # noqa: BLE001
        return None
    return dict(out, instance_id=iid, age_s=age, perception_class=rec.get("perception_class"))
