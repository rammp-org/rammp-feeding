"""The camera's tilt toward the selected item on the meal's menu (meal.tilt in config/rammp.yaml), as fridge peering's
shelf view twitches the wrist camera toward each item (rammp-kitchen-capability-engines,
capabilities/fridge_peering_mode/fridge_peering_mode/twitch.py): the user sees the robot "look" at what they chose.

  goal     the camera turned about its own optical centre from the look's axis toward the item's top, fraction (0.3)
           of the way and at most max_deg (4 deg); the tool pose that puts it there, by feeding's own IK (Arm.ik, seeded
           at the look's joints). Refused (no move): the IK fails, or a joint would turn more than max_joint_deg
           (15 deg)
  aim      on a selection change: the newest selection is the target (latest wins: never a backlog). A worker thread
           moves there with Arm.goto (a short joint line, smoothly timed, every guard of Arm.run on it) once the move
           in flight has ended
  centre   before the menu returns (a leg starts, or the look is taken again): the worker stopped, the arm back to the
           look's exact joints (the same short move). Not after a cancel: the arm stays where it stopped

A clean no-op: meal.tilt.use false; the arm not within at_look_deg of the look's joints when the menu opens; the IK
refuses; a move fails (logged: no more tilting this menu); a cancel. Every goal is within a few degrees of the look,
high over the table; the straight joint line between two of them stays within that neighbourhood.
"""

from __future__ import annotations

import logging
import math
import threading

import numpy as np

log = logging.getLogger("rammp")

DEFAULTS = dict(use=True, fraction=0.3, max_deg=4.0, max_joint_deg=15.0, at_look_deg=1.5, dps=15.0)


def T() -> dict:
    """meal.tilt, read afresh, over DEFAULTS."""
    from rammp_feeding.config import cfg
    d = dict(DEFAULTS)
    d.update({k: v for k, v in dict(cfg.get("meal.tilt", {}) or {}).items() if v is not None})
    return d


def wrapped(a, b) -> np.ndarray:
    """|a - b| per joint (deg), each the short way round."""
    d = (np.asarray(a, float) - np.asarray(b, float) + 180.0) % 360.0 - 180.0
    return np.abs(d)


def rotation(axis, angle: float) -> np.ndarray:
    """Rodrigues: the rotation by angle (rad) about unit axis."""
    k = np.asarray(axis, float)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def turn(o, Rc, point, fraction: float, max_rad: float) -> tuple[np.ndarray, float]:
    """The rotation (base frame, about the camera's centre o) that turns the camera's axis (Rc's z) toward point,
    fraction of the way and at most max_rad -> (R, the turn in rad)."""
    z0 = np.asarray(Rc, float)[:, 2]
    d = np.asarray(point, float) - np.asarray(o, float)
    n = float(np.linalg.norm(d))
    if n < 1e-6:
        return np.eye(3), 0.0
    d /= n
    full = math.acos(max(-1.0, min(1.0, float(z0 @ d))))
    angle = min(float(fraction) * full, float(max_rad))
    axis = np.cross(z0, d)
    na = float(np.linalg.norm(axis))
    if angle < 1e-4 or na < 1e-9:
        return np.eye(3), 0.0
    return rotation(axis / na, angle), angle


def goal(arm, q_look, point, P: dict, camera_pose=None) -> tuple[list | None, float, str]:
    """The joints that turn the camera toward point (base frame) from the look's joints q_look (deg) -> (joints or
    None, the camera's turn in rad, why not). camera_pose(arm, q) -> (o, Rc): scene.camera_pose."""
    if camera_pose is None:
        from rammp_feeding.scene import camera_pose
    o, Rc = camera_pose(arm, q_look)
    Rot, angle = turn(o, Rc, point, float(P["fraction"]), math.radians(float(P["max_deg"])))
    if angle == 0.0:
        return list(q_look), 0.0, ""
    T0, R0 = arm.tool(q_look)
    c = np.asarray(R0, float).T @ (np.asarray(o, float) - np.asarray(T0, float))   # the camera's centre, tool frame
    R1 = Rot @ np.asarray(R0, float)
    T1 = np.asarray(o, float) - R1 @ c                     # (the camera's centre stays where it is)
    q = arm.ik(T1, R1, list(q_look))
    if q is None:
        return None, angle, "no IK solution"
    turned = float(np.max(wrapped(q, q_look)))
    if turned > float(P["max_joint_deg"]):
        return None, angle, "a joint would turn %.0f deg (more than %.0f)" % (turned, float(P["max_joint_deg"]))
    return [float(v) for v in q], angle, ""


class Tilter:
    """The tilts of one menu. arm: feeding's Arm; q_look: the look's joints (deg); points: item key -> its top (base
    frame); cancelled(): the action's. start() checks the arm is at the look (else every aim() is a no-op)."""

    def __init__(self, arm, q_look, points: dict, P: dict | None = None, cancelled=lambda: False):
        self.arm, self.q_look = arm, [float(v) for v in q_look]
        self.points = dict(points)
        self.P = dict(DEFAULTS, **(P or {}))
        self.cancelled = cancelled
        self.goals: dict = {}                                 # key -> joints, or None (refused)
        self.why = ""
        self.on = False
        self._cond = threading.Condition()
        self._want = None
        self._at = ""                                         # where the arm was last sent ("": the look)
        self._closed = False
        self._thread = None
        self.moves: list = []                                 # (key, camera turn deg): the log, the tests

    def start(self) -> bool:
        """On when the arm stands within at_look_deg of the look's joints (the worker started); else off, said once."""
        try:
            off = float(np.max(wrapped(self.arm.q(), self.q_look)))
        except Exception as e:  # noqa: BLE001
            self.why = "the arm's joints not read (%s)" % e
            return False
        if off > float(self.P["at_look_deg"]):
            self.why = "the arm is %.1f deg from the look's joints" % off
            log.info("  [meal_mode] no tilt toward the items: %s", self.why)
            return False
        self.on = True
        self._thread = threading.Thread(target=self._run, name="meal_tilt", daemon=True)
        self._thread.start()
        return True

    def goal_for(self, key):
        if key not in self.goals:
            p = self.points.get(key)
            if p is None or not np.all(np.isfinite(p)):
                self.goals[key] = None
            else:
                q, angle, why = goal(self.arm, self.q_look, p, self.P)
                self.goals[key] = None if q is None else (q, angle)
                if q is None:
                    log.info("  [meal_mode] no tilt toward %s: %s", key, why)
        return self.goals[key]

    def aim(self, key) -> None:
        """Turn toward key (an item's; unknown or refused: nothing). Never blocks."""
        if not self.on:
            return
        with self._cond:
            if self._closed or self._want == key:
                return
            self._want = key
            self._cond.notify_all()

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._closed and (self._want is None or self._want == self._at):
                    self._cond.wait(0.5)
                if self._closed:
                    return
                want = self._want
            try:
                g = self.goal_for(want)
                if g is None:
                    with self._cond:
                        self._at = want                          # (nothing to do for it: wait for the next)
                    continue
                if self.cancelled():
                    raise RuntimeError("cancelled")
                if float(np.max(wrapped(self.arm.q(), self.q_look))) > 2 * float(self.P["max_joint_deg"]):
                    raise RuntimeError("the arm is not near the look")
                self.arm.goto(g[0], "meal tilt to %s" % want, dps=float(self.P["dps"]))
                with self._cond:
                    self._at = want
                self.moves.append((want, round(math.degrees(g[1]), 2)))
            except BaseException as e:  # noqa: BLE001     (a cancel, a guard: no more tilting this menu)
                log.warning("  [meal_mode] the tilt stopped (%s: %s): no more this menu", type(e).__name__, e)
                with self._cond:
                    self._closed = True
                    self.on = False
                return

    def stop(self) -> None:
        """No tilt after this; waits for the one in flight to end."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=10.0)
            self._thread = None

    def centre(self) -> bool:
        """Stop tilting and bring the arm back to the look's exact joints (blocking) -> True when it is there. Never
        after a cancel (the arm stays where it stopped)."""
        was_on = self._thread is not None
        self.stop()
        if not was_on or self.cancelled():
            return False
        off = float(np.max(wrapped(self.arm.q(), self.q_look)))
        if off > 0.2:
            if off > 2 * float(self.P["max_joint_deg"]):
                log.warning("  [meal_mode] the arm is %.1f deg from the look: not brought back by the tilt", off)
                return False
            self.arm.goto(self.q_look, "meal tilt back to the look", dps=float(self.P["dps"]))
            log.info("  [meal_mode] back to the look's joints after %d tilt(s) (%.1f deg off)", len(self.moves), off)
        return True
