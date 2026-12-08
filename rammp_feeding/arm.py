"""Guarded arm motion on top of the arm driver: every move is a joint path we compute (our IK, a cuRobo plan), timed
here, executed by the driver (/execute_joint_trajectory, position or impedance), and watched while it runs:

  CONTACT   a joint-torque step against recent history (TorqueGuard; limits per move, guards.torque_step_nm)
  TILT      the utensil further off straight down than motion.max_tilt_deg (a move's own cap where it has one), or
            than 5 deg past the move's own start or end where either is further (a move that turns it on purpose);
            anything else the gripper holds (Held), its own axis against its own reference and limit
  CHECKS    a move's own (the plunge's depth zone, the scoop's food path)
  DRIVER    its path tolerance (the arm diverging from the path) and its own refusals
Any of them cancels the goal (the driver halts the arm) and raises MoveError. Free-space moves are cuRobo's paths
(travel): the arm's links checked by the planner against our world (scene.world), and the path, before it runs,
against our tip floor and, for the utensil, our boxes -- the same check every path of ours gets (check_world: the
straight lines, the plunge, the scoop, the approach), but for what that move goes into; a planned path that sweeps a
joint round further than max_joint_travel_deg is planned again.
"""

from __future__ import annotations

import inspect
import logging
import math
import re
import statistics
import time
from collections import deque
from typing import Callable, Sequence

import numpy as np

from rammp_feeding import record
from rammp_feeding import config
from rammp_feeding.config import cfg, unmeasured
from rammp_feeding.geometry import densify, fold, joint_delta, max_step, rot_log, sphere_box_clearance, tilt_deg
from rammp_feeding.kinematics import Chain

log = logging.getLogger("rammp")
M = cfg.motion
Joints = list[float]
PoseAt = Callable[[float], "tuple[np.ndarray, np.ndarray]"]   # s in [0, 1] -> (tool position, R)


from rammp_feeding.ui_text import tag  # noqa: E402  (a failure's source: the failure panel's Source line)

class MoveError(RuntimeError):
    """A move was refused, ignored, or stopped. The arm is stationary."""


class PlanError(MoveError):
    """A planned move refused before anything moved: the planner gave no path, or none passed our checks."""


def chain(robot) -> Chain:
    """The arm's kinematics from the model its description node serves (ros.robot_description), rooted at
    arm.base_frame."""
    urdf = robot.robot_description()
    if urdf is None:
        raise RuntimeError("no arm model on %s -- is the arm's description node (arm_state_publisher) up?"
                           % cfg.ros.robot_description)
    kin = Chain(urdf, cfg.arm.get("tool_from_flange_m", None))
    if kin.base != str(cfg.arm.base_frame):
        raise RuntimeError("the arm's model is rooted at %s, not arm.base_frame (%s)" % (kin.base, cfg.arm.base_frame))
    return kin


class TorqueGuard:
    """Fires when any joint's torque steps away from its own recent history: `gap` samples separate the baseline
    window from the present sample, so a fast-rising contact cannot contaminate the baseline it is compared with."""

    def __init__(self, limit: float, span: int = int(cfg.guards.torque_window.span), gap: int = int(cfg.guards.torque_window.gap)):
        self.hist = [deque(maxlen=span + gap) for _ in range(7)]
        self.span, self.limit = span, limit

    def update(self, tau: Sequence[float]) -> tuple[int, float, float] | None:
        for h, t in zip(self.hist, tau):
            h.append(float(t))
        for i, h in enumerate(self.hist):
            if len(h) == h.maxlen:
                base = statistics.median(list(h)[: self.span])
                if abs(h[-1] - base) > self.limit:
                    return i, h[-1], base
        return None


def time_scale(path: Sequence[Sequence[float]], vmax, amax: float) -> list[float]:
    """Segment durations keeping every joint under vmax (deg/s, per joint or one) and its speed changing by at most
    amax (deg/s^2), from rest and back to rest."""
    D = np.array([joint_delta(p, q) for p, q in zip(path, path[1:])])
    vcap = np.broadcast_to(np.asarray(vmax, float), (7,))
    dt = np.maximum((np.abs(D) / vcap).max(1), 0.02)
    for _ in range(4000):
        V = D / dt[:, None]
        Vp = np.vstack([np.zeros(7), V, np.zeros(7)])
        mid = np.concatenate([[dt[0] / 2], (dt[1:] + dt[:-1]) / 2, [dt[-1] / 2]])
        bad = np.abs(np.diff(Vp, axis=0)).max(1) / mid > amax
        if not bad.any():
            break
        idx = np.nonzero(bad)[0]
        grow = np.zeros(len(D), bool)
        grow[np.clip(idx - 1, 0, len(D) - 1)] = grow[np.clip(idx, 0, len(D) - 1)] = True
        dt[grow] *= 1.03
    return list(dt)


def smooth_timing(path: Sequence[Sequence[float]], vmax: float, amax: float,
                  sample_s: float) -> tuple[list[np.ndarray], list[float]]:
    """A path that is one smooth curve (a planned path, a joint-space line) timed by one speed profile along it, the
    furthest joint's travel the measure -- from rest at amax (deg/s^2) up to vmax (deg/s), cruising, back to rest --
    and sampled every sample_s: (points, durations). Each joint follows a monotone cubic through the waypoints (no
    overshoot), so its speed has no jump at a waypoint: the arm follows timed points directly, and time_scale's speed
    held from one waypoint to the next jumps at each. Where the curve bends more than amax allows at that speed, the
    whole profile is slowed."""
    from scipy.interpolate import PchipInterpolator
    P = [np.asarray(path[0], float)]
    for q in path[1:]:                                     # unwrapped, repeated waypoints dropped
        d = joint_delta(P[-1], q)
        if np.abs(d).max() > 1e-6:
            P.append(P[-1] + d)
    P = np.array(P)
    if len(P) < 2:
        return [P[0], P[0]], [sample_s]
    s = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(P, axis=0)).max(1))])
    curve, S = PchipInterpolator(s, P, axis=0), float(s[-1])
    for _ in range(6):
        vp = min(vmax, math.sqrt(S * amax))
        ta, tc = vp / amax, max(0.0, S / vp - vp / amax)
        T = 2 * ta + tc
        n = max(2, int(math.ceil(T / sample_s)))
        t = np.linspace(0.0, T, n + 1)
        st = np.where(t < ta, 0.5 * amax * t ** 2,
                      np.where(t < ta + tc, 0.5 * vp * ta + vp * (t - ta), S - 0.5 * amax * (T - t) ** 2))
        Q, dt = curve(np.clip(st, 0.0, S)), T / n
        V = np.vstack([np.zeros(P.shape[1]), np.diff(Q, axis=0) / dt, np.zeros(P.shape[1])])
        k = max(float(np.abs(V).max()) / vmax, float(np.abs(np.diff(V, axis=0)).max()) / dt / amax)
        if k <= 1.1:
            break
        vmax, amax = vmax / k, amax / k            # (speed / k and acceleration / k at most: both back under)
    Q[0], Q[-1] = P[0], P[-1]
    return list(Q), [dt] * n


def planner_timing(pos, times, vmax: float, amax: float) -> tuple[list[np.ndarray], list[float]] | None:
    """The planner's own timed path (smooth by construction), stretched evenly until no joint passes vmax (deg/s) or amax
    (deg/s^2): (points, durations); None without usable times. (smooth_timing through a planned path's waypoints stops
    a joint at every small turn back: whole moves slowed to minutes.)"""
    if times is None:                                      # (a straight joint line of ours: no planner timing)
        return None
    P = [np.asarray(pos[0], float)]
    for q in pos[1:]:                                      # unwrapped
        P.append(P[-1] + joint_delta(P[-1], q))
    P, dt = np.array(P), np.diff(np.asarray(times, float))
    if len(P) < 3 or len(dt) != len(P) - 1 or (dt <= 0).any():
        return None
    V = np.diff(P, axis=0) / dt[:, None]
    Vr = np.vstack([np.zeros(P.shape[1]), V, np.zeros(P.shape[1])])     # (from rest, to rest)
    A = np.diff(Vr, axis=0) / np.concatenate([dt[:1], (dt[:-1] + dt[1:]) / 2, dt[-1:]])[:, None]
    k = max(1.0, float(np.abs(V).max()) / vmax, math.sqrt(float(np.abs(A).max()) / amax))
    return list(P), [float(d * k) for d in dt]


def timing_peaks(P, dt) -> tuple[np.ndarray, np.ndarray]:
    """Per joint, the fastest speed (deg/s) and speed change (deg/s^2) of waypoints P (unwrapped, deg) run with segment
    durations dt, from rest and back to rest, as the arm runs them: the speed held over each segment, changing at each
    waypoint over half of each segment beside it -- from rest and to rest too, over half the first and last segment
    (planner_timing's measure, which takes the whole of those two)."""
    P, dt = np.asarray(P, float), np.asarray(dt, float)
    V = np.diff(P, axis=0) / dt[:, None]
    Vr = np.vstack([np.zeros(P.shape[1]), V, np.zeros(P.shape[1])])
    A = np.diff(Vr, axis=0) / (np.concatenate([dt[:1], dt[:-1] + dt[1:], dt[-1:]]) / 2)[:, None]
    return np.abs(V).max(0), np.abs(A).max(0)


def optimal_timing(pos, vmax, amax: float) -> tuple[list[np.ndarray], list[float]] | None:
    """The planner's path re-timed along its own waypoints as fast as every joint's speed (vmax, deg/s, one or per
    joint) and speed change (amax, deg/s^2) allow at each point, from rest and back to rest (motion.free_space.retime):
    (the same waypoints, repeats dropped; durations), or None where it fails numerically (the caller times it as
    before). planner_timing stretches the planner's own timing evenly, so the whole move runs as slow as its single
    worst point needs; here each stretch of the path runs as fast as it itself allows.

    The phase plane of the path's parameter s (its waypoints' cumulative joint-space length, the curve's derivatives
    from a cubic spline through them): x = sdot^2 at each waypoint, capped by the speeds and by the speed change the
    path's bend needs at that x; a forward pass at the most acceleration, a backward pass at the most deceleration; each
    segment's duration from the mean sdot at its ends. The arm runs the waypoints with the speed held over each segment
    (the driver gets positions only), so the result is measured that way (timing_peaks): where a waypoint is over (a
    sharp turn between close waypoints), x is capped lower round it and the passes run again; what is left over after
    that, the whole timing stretched evenly by, at most retime.max_stretch (more: None). Each joint's acceleration
    switches between its limits (as smooth_timing's trapezoid does): neither the engine nor the arm driver limits jerk."""
    try:
        if len(pos) < 3 or not np.all(np.isfinite(np.asarray(pos, float))):
            return None
        P = [np.asarray(pos[0], float)]
        for q in pos[1:]:                                  # unwrapped, repeated waypoints dropped (a zero-length segment
            d = joint_delta(P[-1], q)                      # has no duration)
            if np.abs(d).max() > 1e-6:
                P.append(P[-1] + d)
        P = np.array(P)
        n, nj = P.shape
        if n < 3:
            return None
        vcap = np.broadcast_to(np.asarray(vmax, float), (nj,)).copy()
        amax = float(amax)
        if not (np.all(vcap > 0) and amax > 0):
            return None
        from scipy.interpolate import CubicSpline
        D = np.diff(P, axis=0)
        ds = np.linalg.norm(D, axis=1)
        s = np.concatenate([[0.0], np.cumsum(ds)])
        curve = CubicSpline(s, P, axis=0)                  # dq/ds, d2q/ds2 at each waypoint: from a smooth curve through
        q1, q2 = curve(s, 1), curve(s, 2)                  # them (differences of unevenly spaced points: mostly noise)
        eps = 1e-9
        a1, still = np.abs(q1), np.abs(q1) < eps
        with np.errstate(divide="ignore", invalid="ignore"):
            # joint j: qddot = q1 sddot + q2 x within +-amax  <=>  -c - d x <= sddot <= c - d x
            c = np.where(still, np.inf, amax / np.where(still, 1.0, a1))
            d = np.where(still, 0.0, np.sign(q1) * q2 / np.where(still, 1.0, a1))
            x_speed = np.where(still, np.inf, (vcap / np.where(still, 1.0, a1)) ** 2).min(1)
            x_still = np.where(still & (np.abs(q2) > eps), amax / np.abs(q2), np.inf).min(1)   # a joint not moving, bent
            dd = d[:, :, None] - d[:, None, :]             # every pair's ranges overlapping: (d_j - d_k) x <= c_j + c_k
            x_bend = np.where(dd > eps, (c[:, :, None] + c[:, None, :]) / np.where(dd > eps, dd, 1.0), np.inf).min((1, 2))
        xcap = np.minimum(np.minimum(x_speed, x_still), np.minimum(x_bend, 1e12))
        cl, dl = c.tolist(), d.tolist()
        rest = 2.0 * np.sqrt(np.abs(D).max(1) / amax)       # (a segment stopped at both ends)

        def passes(xcap):
            x = [0.0] * n
            for i in range(n - 1):                         # forward: the most acceleration
                H = min(ci - di * x[i] for ci, di in zip(cl[i], dl[i]))
                x[i + 1] = min(float(xcap[i + 1]), max(0.0, x[i] + 2.0 * ds[i] * H))
            x[-1] = 0.0
            for i in range(n - 1, 0, -1):                  # backward: the most deceleration
                L = max(-ci - di * x[i] for ci, di in zip(cl[i], dl[i]))
                x[i - 1] = min(x[i - 1], max(0.0, x[i] - 2.0 * ds[i - 1] * L))
            return np.array(x)

        for _ in range(40):
            x = passes(xcap)
            v = np.sqrt(x)
            with np.errstate(divide="ignore", invalid="ignore"):
                dt = np.where(v[:-1] + v[1:] > eps, 2.0 * ds / (v[:-1] + v[1:]), rest)
            if not (np.all(np.isfinite(dt)) and np.all(dt > 0)):
                return None
            V = D / dt[:, None]
            Vr = np.vstack([np.zeros(nj), V, np.zeros(nj)])
            mid = np.concatenate([dt[:1], dt[:-1] + dt[1:], dt[-1:]]) / 2
            ra = (np.abs(np.diff(Vr, axis=0)) / mid[:, None]).max(1) / amax      # per waypoint (acceleration ~ x)
            rv = (np.abs(V) / vcap).max(1)                                          # per segment (speed ~ sqrt(x))
            if ra.max() <= 1.0 + 1e-3 and rv.max() <= 1.0 + 1e-3:
                break
            lower = xcap.copy()
            for i in np.nonzero(ra > 1.0 + 1e-3)[0]:
                for m in range(max(0, i - 1), min(n, i + 2)):
                    lower[m] = min(lower[m], 0.98 * x[m] / ra[i])
            for i in np.nonzero(rv > 1.0 + 1e-3)[0]:
                for m in (i, i + 1):
                    lower[m] = min(lower[m], 0.98 * x[m] / rv[i] ** 2)
            xcap = lower
        vp, ap = timing_peaks(P, dt)
        k = max(1.0, float((vp / vcap).max()), math.sqrt(float(ap.max()) / amax))
        if not math.isfinite(k) or k > float(M.free_space.retime.max_stretch):
            log.info("    re-timing: the phase-plane timing x%.2f over the caps as the arm runs it", k)
            return None
        dt = dt * k * (1.0 + 1e-9)
        vp, ap = timing_peaks(P, dt)
        if np.any(vp > vcap * (1 + 1e-6)) or ap.max() > amax * (1 + 1e-6):
            return None
        return list(P), [float(t) for t in dt]
    except Exception as e:  # noqa: BLE001  (any failure here: timed as before, never a move refused)
        log.warning("    re-timing the planned path failed (%s: %s)", type(e).__name__, e)
        return None


class Held:
    """What the gripper holds, as the arm's checks take it. An arm without one holds this module's fork: its tip from the
    wrist camera's calibration, and the scene's floor, boxes and world. A module built on this one subclasses it for
    anything else (Arm(robot, held=...), Arm.hold): its tilt is the angle between R @ tilt_axis_in_tool and tilt_ref."""
    name = "the utensil"                                   # in the checks' messages
    camera = True                                          # the arm takes the wrist camera's model
    tip_in_tool = np.zeros(3)                              # the point that leads, tool frame (the tines, a drink's rim)
    tilt_axis_in_tool = np.array([0.0, 0.0, 1.0])          # its tilt: this tool axis ...
    tilt_ref = np.array([0.0, 0.0, -1.0])                  # ... against this base-frame direction (the fork: straight down)
    max_tilt_deg = 25.0                                    # the most it may tilt on a move (a move's own cap aside)

    def spheres(self, arm, carrying: bool) -> list[list[float]]:
        """Its shape as spheres [x, y, z, r] in the tool frame, kept clear of boxes() along a planned path."""
        return []

    def boxes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
        """What it is kept clear of: (centres, rotations base <- box, half extents, names), as scene.utensil_boxes."""
        return np.zeros((0, 3)), np.zeros((0, 3, 3)), np.zeros((0, 3)), []

    def floor(self, x: float, y: float) -> float:
        """The lowest its tip may pass at (x, y) on a planned move, as scene.tip_floor."""
        return -math.inf

    def push_world(self, robot, goal=None) -> None:
        """Its collision world into the shared planner, before each planned move, as scene.push_world.
        Subclasses that need the move's goal joints (e.g. rammp_drinking.mug.Mug) may accept `goal`."""

    def exempt(self, inside: Sequence[str]) -> tuple[list[tuple[float, float, float]], tuple[str, ...]]:
        """Regions exempt from floor and box checks when moving into `inside`: (floor columns [(cx, cy, r)], box name
        prefixes). Default exempts 'user' -> ('user_',), and 'table' -> the floor nowhere (a touch onto the table: its
        own guard applies); subclasses override for their own contact zones."""
        return [(0.0, 0.0, math.inf)] if "table" in inside else [], tuple("user_" for k in inside if k == "user")


def joint_cap(dps: float) -> float:
    """A cruise speed held under the cap every joint runs under (motion.joint_speed_cap_dps)."""
    return min(float(dps), float(M.joint_speed_cap_dps))


class Arm:
    def __init__(self, robot, kin: Chain | None = None, measured: bool = True, held: Held | None = None):
        """measured=False: without the utensil's tip model, and so without the wrist camera (rammp state, capture,
        home --direct, calibrate-wrist). held: what the gripper holds when not the fork (Held), with its own tip and
        checks: none of the fork's measurements is needed."""
        if held is None and measured and unmeasured():
            raise RuntimeError("not measured on this robot yet: %s (docs/porting.md)" % ", ".join(unmeasured()))
        from rammp_feeding.scene import tip_in_tool       # (the tip model: the wrist camera's intrinsics and mount)
        self.robot, self.kin, self.held = robot, kin or chain(robot), held
        self.fingers = None     # the gripper's position reader the run reads the fingers by (acquire's fingers): else
        #                         the robot's gripper_position
        self.last_run = None                            # the last travel's timed path (points, durations): retrace
        self._settled = None                            # the last planned path's end, reached (start_escape)
        self._lead = 0                                  # (travel: the escape step's points before the plan proper)
        self.last_travel = None                         # the same, kept past the settle that ends it (fork.py: the
                                                        # pick's way home, for utensil.pick.retrace_put_back)
        cal_tff = cfg.camera.mount.get("tool_from_flange_m", None)
        if cal_tff is not None and np.linalg.norm(np.asarray(cal_tff, float) - self.kin.tool_from_flange_m) > 1e-3:
            log.warning("wrist_mount.json was calibrated with tool_from_flange_m=%s, but this URDF has %s -- "
                        "re-run rammp calibrate-wrist", cal_tff, np.round(self.kin.tool_from_flange_m, 4).tolist())
        for f in config.NO_TOOL_FRAME:                  # (nothing is converted: the camera is placed as the file says)
            log.warning("%s does not record which tool frame it was calibrated in (no tool_from_flange_m); this arm's "
                        "tool frame is %.3f m. Verify the camera's place with a touch-off (rammp kit calc touch-off) or "
                        "re-run rammp calibrate-wrist; once verified, add \"tool_from_flange_m\": [0, 0, %.3f] to the file "
                        "to silence this", f, float(np.linalg.norm(self.kin.tool_from_flange_m)),
                        float(np.linalg.norm(self.kin.tool_from_flange_m)))
        if held is None:
            self.cam = robot.camera_model("camera") if measured else None
            self.tip_tool = tip_in_tool(self.cam) if measured else None
        else:
            self.cam = robot.camera_model("camera") if held.camera else None
            self.tip_tool = np.asarray(held.tip_in_tool, float)
        self.limits = {i: min(-lo, hi) for i, (lo, hi) in self.kin.limits.items()}   # J2 / J4 / J6, the model's

    def hold(self, held: Held | None) -> None:
        """What the gripper holds from here on (a grasp, a release): its tip and checks. None: the meal's fork (its tip
        from the wrist camera's calibration; the scene's floor, boxes and world), as an Arm made without one."""
        if held is None:
            from rammp_feeding.scene import tip_in_tool
            self.held, self.tip_tool = None, tip_in_tool(self.cam)
            return
        self.held, self.tip_tool = held, np.asarray(held.tip_in_tool, float)

    @property
    def held_name(self) -> str:
        return "the utensil" if self.held is None else self.held.name

    # ------------------------------------------------------------------ state
    def q(self) -> Joints:
        return self.robot.joints()

    def tool(self, q=None) -> tuple[np.ndarray, np.ndarray]:
        return self.kin.fk(self.q() if q is None else q)

    def tip(self, q=None) -> np.ndarray:
        T, R = self.tool(q)
        return T + R @ self.tip_tool

    def margin(self, q) -> float:
        """Smallest distance (deg) from a limited joint to its limit."""
        return min(lim - abs(q[i]) for i, lim in self.limits.items())

    def ik(self, T, R, seed) -> Joints | None:
        q = self.kin.ik(T, R, seed)
        return None if q is None or self.margin(q) < 0 else q

    def tilt(self, R) -> float:
        """How far the held object is tilted at tool orientation R (deg): the fork's angle off straight down, or a Held's
        axis against its reference."""
        if self.held is None:
            return tilt_deg(R)
        a, b = R @ np.asarray(self.held.tilt_axis_in_tool, float), np.asarray(self.held.tilt_ref, float)
        return math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))))))

    def tilt_limit(self, path, cap: float | None = None) -> float:
        """How far a move may tilt what it holds: cap (motion.max_tilt_deg, or the Held's max_tilt_deg), or 5 deg past
        its own start or end where either is further."""
        if cap is None:
            cap = M.max_tilt_deg if self.held is None else self.held.max_tilt_deg
        return max(float(cap), self.tilt(self.tool(path[0])[1]) + 5.0, self.tilt(self.tool(path[-1])[1]) + 5.0)

    def steered(self, prev: Sequence[float]) -> list[float]:
        """An IK seed from prev with J2 / J4 / J6 nudged off a limit they are within steer_within_deg of: by
        steer_step_deg once steer_ramp_deg into that zone, less on the way in (in proportion), so a path leaving the zone
        does not turn a corner in its joints as the nudge stops (Snorlax 2026-12-07, the sip's approach: J6 6 deg into
        the zone, a full 3 deg nudge for 5 steps, then none -- joints 1, 5 and 7 reversed at once, 14% along, and the
        force estimate jumped 2-3 N against the guard's 2 N, nobody touching). steer_ramp_deg 0: the full nudge at once."""
        g = list(prev)
        ramp = float(M.get("steer_ramp_deg", 0.0) or 0.0)
        for j in (1, 3, 5):
            depth = abs(prev[j]) - (self.limits[j] - float(M.steer_within_deg))
            if depth > 0:
                step = float(M.steer_step_deg) * (min(1.0, depth / ramp) if ramp > 0 else 1.0)
                g[j] = prev[j] - math.copysign(min(step, abs(prev[j])), prev[j])
        return g

    def homotopy(self, q0: Joints, at: PoseAt, n: int, toward: Sequence[float] | None = None,
                 max_jump: float = float(M.max_joint_step_deg)) -> tuple[list[Joints] | None, str | None]:
        """A continuous IK path along at(s), s = 1/n .. 1 (including q0), or (None, why). The IK seed is the last
        point steered off the limits, or blended toward a known arm shape `toward`."""
        prev, path = list(q0), [list(q0)]
        for k in range(1, n + 1):
            s = k / n
            T, R = at(s)
            g = list(np.asarray(q0) + joint_delta(q0, toward) * s) if toward is not None else self.steered(prev)
            q = self.ik(T, R, g)
            if q is None:
                j = min(self.limits, key=lambda i: self.limits[i] - abs(prev[i]))
                return None, "IK fails at %d%% (joint %d at %.1f deg there, %.1f from its limit)" % (
                    100 * s, j + 1, prev[j], self.limits[j] - abs(prev[j]))
            if max_step(q, prev) > max_jump:
                return None, "a joint jump of %.0f deg at %d%%" % (max_step(q, prev), 100 * s)
            prev = q
            path.append(q)
        return path, None

    # ------------------------------------------------------------------ running a path
    @staticmethod
    def _spline_cfg() -> dict:
        return dict(M.get("spline", None) or {})

    def run(self, path: Sequence[Sequence[float]], label: str, dps: float | None = None,
            durations: Sequence[float] | None = None, torque_limit: float | None = None, torque_stop: bool = True,
            tilt_cap: float | None = None, check: Callable | None = None, impedance: str | None = None,
            path_tolerance_deg: float = float(M.path_tolerance_deg), offset_rad=None,
            velocities: Sequence[Sequence[float]] | None = None,
            accelerations: Sequence[Sequence[float]] | None = None,
            carrying: bool = False) -> float:
        """Execute a joint path from where the arm is (path[0] must be within near_pose_deg of it), at a cruise of
        `dps` deg/s on the furthest joint (or at the given segment durations), watched as above. When motion.spline.use
        is enabled, un-timed paths keep their waypoints (a straight line runs the joints check_world checked) and are
        timed by C4 quintic B-spline S-curves, (positions, velocities, accelerations) passed to ExecuteJointTrajectory so
        kinova-gen3-ros2 runs quintic Hermite interpolation.
        check(q, tau, t) -> a reason to stop, or None. impedance: the motion.impedance entry to run it compliant;
        offset_rad: its springs' setpoints this much under the path from its second point on. Returns its seconds."""
        if len(path) < 2:
            return 0.0
        self.last_run = None                            # (a later move: the kept path no longer leads back from here)
        max_tilt = self.tilt_limit(path, tilt_cap)
        t_now, raw, _ = self.robot.joint_sample()
        q_now = fold(np.degrees(raw))
        if max_step(q_now, path[0]) > float(M.near_pose_deg):
            from rammp_feeding import contact_stop
            contact_stop.check(self.robot, label)          # (the driver's stop latched now: said as that)
            off = max_step(q_now, path[0])
            if contact_stop.latched_recently(self.robot):
                # The driver's stop seen latched in the last 30 s (cleared since, or its status gone stale): the arm
                # floated off the path while it was (Snorlax 2026-12-08 02:44, 1.7 deg in 1.1 s at the mouth).
                raise tag(MoveError("%s: the arm is %.1f deg from the path's start -- not moving (it moved by itself "
                                    "since the path was planned: the arm driver's contact stop was latched)" % (label, off)),
                          "arm_driver")
            raise MoveError("%s: the arm is %.1f deg from the path's start -- not moving" % (label, off))
        SP = self._spline_cfg()
        spline_on = bool(SP.get("use", False))
        v_deg = np.asarray(velocities, float) if velocities is not None else None
        a_deg = np.asarray(accelerations, float) if accelerations is not None else None
        if durations is None:
            v_lim = joint_cap(dps or float(M.free_space.dps))
            a_lim = float(M.joint_accel_dps2)
            if spline_on:
                from rammp_feeding import spline
                if carrying:
                    v_lim = min(v_lim, float(SP.get("carrying_dps", 45.0)))
                    a_lim = min(a_lim, float(SP.get("carrying_accel_dps2", 30.0)))
                jmax = float(SP.get("carrying_jerk_dps3", 120.0) if carrying else SP.get("jerk_dps3", 250.0))
                dr = float(SP.get("carrying_decel_ratio", 0.70) if carrying else SP.get("decel_ratio", 0.75))
                if len(path) >= 3:                     # (a straight line, checked as these waypoints: kept exactly,
                    got = spline.spline_retime(        # only timed and given derivatives)
                        path, v_lim, a_lim, jmax=jmax, sample_s=float(M.trajectory_sample_s), decel_ratio=dr,
                        keep_waypoints=True, max_stretch=2.5)
                else:
                    got = spline.spline_timing(path, v_lim, a_lim, jmax=jmax, sample_s=float(M.trajectory_sample_s),
                                               decel_ratio=dr)
                if got is None:
                    log.info("    %-28s spline timing failed: timed as before", label)
                    durations = time_scale(path, v_lim, a_lim)
                else:
                    path, durations, v_deg, a_deg = got
            else:
                durations = time_scale(path, v_lim, a_lim)
        pos, cur = [raw.copy()], raw.copy()            # the arm's own (unwrapped) radians + joint_delta's steps
        for p, q in zip(path, path[1:]):
            cur = cur + np.radians(joint_delta(p, q))
            pos.append(cur.copy())
        if impedance:
            j = self.crosses_180(fold(np.degrees(np.array(pos))))
            if j is not None:
                raise MoveError("%s REFUSED: joint %d would cross +-180 deg in compliant mode, which the arm driver "
                                "runs the long way round -- not moving" % (label, j + 1))
            if offset_rad is not None:
                pos = pos[:1] + [p - np.asarray(offset_rad, float) for p in pos[1:]]
        times = np.concatenate([[0.0], np.cumsum(durations)])
        total = float(times[-1])
        if spline_on and v_deg is None and bool(SP.get("annotate_custom", True)):
            from rammp_feeding import spline
            v_deg, a_deg = spline.annotate_derivatives(
                path, times, joint_cap(dps or float(M.free_space.dps)), float(M.joint_accel_dps2))
        gains = dict(cfg.motion.impedance[impedance]) if impedance else None
        guard = TorqueGuard(float(torque_limit if torque_limit is not None else cfg.guards.torque_step_nm.default))
        tel = dict(t=[], q=[], tau=[])
        exec_kw = dict(impedance=gains,
                       path_tolerance_rad=math.radians(path_tolerance_deg),
                       goal_tolerance_rad=math.radians(float(M.goal_tolerance_deg)))
        if v_deg is not None and len(v_deg) == len(pos):
            params = inspect.signature(self.robot.execute).parameters
            if "velocities_rad_s" in params:
                exec_kw["velocities_rad_s"] = np.radians(v_deg)
            if a_deg is not None and len(a_deg) == len(pos) and "accelerations_rad_s2" in params:
                exec_kw["accelerations_rad_s2"] = np.radians(a_deg)
        traj = self.robot.execute(np.array(pos), list(times), **exec_kw)
        t0, why, last, stop = time.time(), None, 0.0, None
        source = "arm_driver"                                # (why's source; ui_text.SOURCES)
        try:
            while not traj.done():
                if time.time() - t0 > total + float(M.watch_extra_s):
                    why = "not finished %.0f s after its planned %.1f s" % (float(M.watch_extra_s), total)
                    break
                ts, raw_q, tau = self.robot.joint_sample()
                if ts == last:
                    time.sleep(0.005)
                    continue
                last = ts
                q = [float(v) for v in fold(np.degrees(raw_q))]
                tel["t"].append(ts - t0)
                tel["q"].append(q)
                tel["tau"].append(list(tau))
                hit = guard.update(tau)
                tilt = self.tilt(self.kin.fk(q)[1])
                if hit and torque_stop:
                    why = "joint %d torque stepped %.2f -> %.2f N.m -- something is in contact" % (hit[0] + 1, hit[2], hit[1])
                    source = "torque_guard"                  # (ui_text.SOURCES: what the failure panel names)
                elif tilt > max_tilt:
                    why = "%s %.0f deg off vertical (limit %.0f)" % (self.held_name, tilt, max_tilt)
                    source = "engine_check"
                elif self.robot.estopped:
                    why = "the e-stop is engaged"
                    source = "estop"
                elif check is not None:
                    why = check(q, tau, ts - t0)
                    source = "force_guard"                   # (the moves' checks: the /ee_state force guards)
                if why:
                    break
            if why:
                raise tag(MoveError("%s STOPPED: %s" % (label, why)), source)
            code, msg = traj.result()
            if code == -11:                            # the driver's contact stop: it floats the arm (contact_stop)
                from rammp_feeding.contact_stop import ContactStop
                w = getattr(self.robot, "contact", None)
                rec = w.latched() if hasattr(w, "latched") else None
                raise ContactStop("%s (the driver ended it: %d %s)" % (label, code, msg), rec or {})
            if code != 0:
                raise tag(MoveError("%s: the arm driver ended it (%d %s)%s" % (label, code, msg, {
                    -11: " -- its own contact stop tripped, and stays latched until /clear_faults",
                    -9: " -- the arm is not available (faulted or reconnecting)"}.get(code, ""))), "arm_driver")
        except BaseException:                          # a guard, Ctrl-C, sheppy stopping us: the arm halts first
            if not traj.done():
                traj.cancel()
            if why and record.here() is not None:      # (one of our stops: where the arm came to rest, and when --
                try:                                   # kit eval force's overtravel and latency)
                    stop = (time.time(), [float(v) for v in fold(np.degrees(self.robot.joint_sample()[1]))])
                except Exception:  # noqa: BLE001      (never hides what stopped it)
                    stop = None
            raise
        finally:
            more = {} if stop is None else dict(
                stop_t=stop[0], stop_q=np.array(stop[1], float), stop_tool=self.kin.fk(stop[1])[0],
                tool=np.array([self.kin.fk(q)[0] for q in tel["q"]], float).reshape(-1, 3),
                cmd_tool=np.array([self.kin.fk(q)[0] for q in path], float).reshape(-1, 3))
            record.save_arrays("arm_" + "".join(c if c.isalnum() else "_" for c in label)[:40],
                               **{k: np.array(v, float) for k, v in tel.items()}, planned_s=total,
                               cmd_t=np.array(times, float), cmd_q=np.array(path, float),   # (what was sent: tracking)
                               t0=t0, **more)                  # (t0 absolute: the telemetry's t is from it)
            record.event("move", label=label, planned_s=round(total, 2), seconds=round(time.time() - t0, 2),
                         outcome=why or "done")
        log.info("    %-28s done in %.1f s", label, time.time() - t0)
        return time.time() - t0

    def crosses_180(self, path) -> int | None:
        """The first continuous joint (0-based) a joint path (deg) takes across +-180, or None: the driver's compliant
        mode took such a joint the long way round (it spun joint 1; kinova-gen3-driver 2.0.0 #75 fixed it, the rule
        kept for older drivers)."""
        P = np.asarray(path, float)
        return next((i for i in range(7) if i not in self.kin.limits and np.any(np.abs(np.diff(P[:, i])) > 180.0)),
                    None)

    def goto(self, goal: Sequence[float], label: str, dps: float | None = None, **kw) -> None:
        """A joint-space line to a complete 7-joint goal (every joint the short way), refused if the goal is past a
        joint limit."""
        q0 = self.q()
        goal = [float(v) for v in fold(goal)]
        travel = max_step(q0, goal)
        if travel < 0.05:
            return
        if self.margin(goal) < 0:
            raise MoveError("%s REFUSED: the goal is %.1f deg past a joint limit" % (label, -self.margin(goal)))
        n = max(2, int(math.ceil(travel / 2.0)))
        path = [list(np.asarray(q0) + joint_delta(q0, goal) * k / n) for k in range(n + 1)]
        SP = self._spline_cfg()
        if bool(SP.get("use", False)):
            from rammp_feeding import spline
            path, durations, vel, acc = spline.spline_timing(
                [q0, goal], joint_cap(dps or float(M.settle_dps)), float(M.joint_accel_dps2),
                jmax=float(SP.get("jerk_dps3", 250.0)), sample_s=float(M.trajectory_sample_s),
                decel_ratio=float(SP.get("decel_ratio", 0.75)))
            self.run(path, label, durations=durations, velocities=vel, accelerations=acc, **kw)
            return
        path, durations = smooth_timing(path, joint_cap(dps or float(M.settle_dps)), float(M.joint_accel_dps2),
                                        float(M.trajectory_sample_s))
        self.run(path, label, durations=durations, **kw)

    def line(self, q0, Tg, Rg, step_m: float = 0.005) -> tuple[list[Joints] | None, str | None, float]:
        """The joints of a straight tool line from q0 to (Tg, Rg), the orientation turned evenly on the way (a
        continuous IK path): (path, None, its length m), ([q0], None, 0) within motion.arrived_m of it, or (None, why,
        length)."""
        T0, R0 = self.tool(q0)
        from rammp_feeding.geometry import rodrigues, rot_log
        w = rot_log(np.asarray(Rg) @ R0.T)
        L = float(np.linalg.norm(np.asarray(Tg) - T0))
        if L < float(M.arrived_m) and np.linalg.norm(w) < 1e-3:
            return [list(q0)], None, 0.0
        n = max(4, int(math.ceil(L / step_m)))
        path, err = self.homotopy(q0, lambda s: (T0 + (np.asarray(Tg) - T0) * s, rodrigues(w * s) @ R0), n)
        return path, err, L

    def straight(self, Tg, Rg, mps: float, label: str, step_m: float = 0.005, inside: Sequence[str] = (),
                 carrying: bool = False, links: bool = False, **kw) -> list[Joints]:
        """A straight tool line to (Tg, Rg) at mps (line), checked against the world before it runs (check_world:
        inside, what it goes into; links, the arm's own wrist and gripper too); nothing to do within motion.arrived_m
        of it."""
        q0 = self.q()
        path, err, L = self.line(q0, Tg, Rg, step_m)
        if path is None:
            raise MoveError("%s: %s -- not moving" % (label, err))
        if len(path) < 2:
            log.info("    %-28s already there", label)
            return path
        self.check_world(path, label, inside, carrying, kw.get("tilt_cap"), links=links)
        self.run(path, label, dps=dps_for(path, max(L, 1e-4), mps), carrying=carrying, **kw)
        return path

    def check_world(self, path, label: str, inside: Sequence[str] = (), carrying: bool = False,
                    tilt_cap: float | None = None, links: bool = False) -> None:
        """One of our own paths (a straight line, the plunge, the scoop, the approach) against the world a planned path
        is checked against (check_path: our tip floor, and what the gripper holds against our boxes) -- but for what
        the move goes into (inside: "bowl", "stand", "user"): there neither the floor nor those boxes apply, its own
        guards do. The planner checks the arm's links on its paths; on ours only with links (the wrist and the
        gripper, planner.arm_spheres, against the same boxes: check_links). MoveError: refused, nothing moved."""
        floor, spheres, boxes = self._checks(carrying)
        fl, boxes = self._exempt(floor, boxes, inside)
        try:
            self.check_path(path, fl, None, spheres, boxes, tilt_cap, spare_goal=False)
            if links:
                self.check_links(path, boxes)
        except MoveError as e:
            raise MoveError("%s REFUSED: %s -- not moving" % (label, e))

    def _exempt(self, floor, boxes, inside: Sequence[str]):
        """(floor, boxes) as check_world takes them for a move into `inside`: neither applies there."""
        from rammp_feeding import scene
        cols, skip = scene.exempt(inside) if self.held is None else self.held.exempt(inside)
        if boxes is not None and len(boxes[0]) and skip:
            keep = [i for i, n in enumerate(boxes[3]) if not n.startswith(skip)]
            boxes = (boxes[0][keep], boxes[1][keep], boxes[2][keep], [boxes[3][i] for i in keep])

        def fl(x: float, y: float) -> float:
            return -math.inf if any(math.hypot(x - cx, y - cy) < r for cx, cy, r in cols) else floor(x, y)
        return fl, boxes

    def world_boxes(self, inside: Sequence[str] = (), carrying: bool = False):
        """Our boxes as check_world takes them for a move into `inside` (centres, rotations, half extents, names)."""
        floor, _, boxes = self._checks(carrying)
        return self._exempt(floor, boxes, inside)[1]

    def link_spheres(self) -> list[tuple[str, np.ndarray]]:
        """planner.arm_spheres as (the model's link name, or "tool"; spheres [x, y, z, r] in its frame). MoveError for
        a link the arm's model does not have (its wrist or gripper unchecked otherwise)."""
        names = list(self.kin.link_poses([0.0] * 7))
        out = []
        for key, sp in dict(cfg.get("planner.arm_spheres", {}) or {}).items():
            if not sp:
                continue
            name = "tool" if key == "tool" else next((n for n in names if n == key or n.endswith("_" + key)), None)
            if name is None:
                raise MoveError("planner.arm_spheres names %s, which the arm's model does not have" % key)
            out.append((name, np.asarray(sp, float).reshape(-1, 4)))
        return out

    def fingers_unfit(self) -> str | None:
        """Why the gripper's spheres (planner.arm_spheres) do not stand for the fingers now: their positions outside
        planner.arm_spheres_fingers (the fork held), read by the run's reader (self.fingers: the one held_check reads,
        under the engine its own arm's /gripper_state), else the robot's gripper_position; None where they do. A reader
        that serves no position: None, logged (not checked against it)."""
        span = cfg.get("planner.arm_spheres_fingers", None)
        read = self.fingers or getattr(self.robot, "gripper_position", None)
        if not span:
            return None
        at = read() if callable(read) else None
        if at is None:
            log.info("    the gripper's spheres are for the fingers at %.2f..%.2f (the fork held): no position served, "
                     "not checked against it", *span)
            return None
        if not float(span[0]) - 1e-6 <= float(at) <= float(span[1]) + 1e-6:
            return ("the fingers at %.2f, outside %.2f..%.2f, the openings the gripper's spheres cover (the fork held: "
                    "planner.arm_spheres_fingers) -- the arm's links not checked as if they were" % (at, *span))
        return None

    def link_gaps(self, path, boxes, step_deg: float | None = None, planner: bool = False):
        """The arm's wrist and gripper (link_spheres) against boxes along a path as it runs (densify): (gaps m
        (samples, spheres, boxes), per sphere its link's name, the samples' joints); None with no box or no sphere.
        The fork's stand's gaps less acquisition.precheck.holder_padding_m (the arm's own margin there, over the box's
        utensil.pick.holder_padding_m); planner: from the box as the planner pads it (planner.world_padding_m) instead
        -- where a planned move will start (acquire.precheck: the motion's end)."""
        spheres = self.link_spheres()
        if boxes is None or not len(boxes[0]) or not spheres:
            return None
        qs = densify(path, float(step_deg or M.free_space.check_step_deg))
        names = [n for n, sp in spheres for _ in sp]
        radii = np.concatenate([sp[:, 3] for _, sp in spheres])
        centres = []
        for q in qs:
            poses = self.kin.link_poses(q)
            if any(n == "tool" for n, _ in spheres):
                poses["tool"] = self.kin.flange(q) @ self.kin.tool
            centres.append(np.concatenate([sp[:, :3] @ poses[n][:3, :3].T + poses[n][:3, 3] for n, sp in spheres]))
        gap = sphere_box_clearance(np.array(centres), radii, *boxes[:3])
        pad = float(cfg.get("acquisition.precheck.holder_padding_m", 0.0) or 0.0)
        stand = np.array([nm == "fork_stand" for nm in boxes[3]], float)
        if planner:                                   # the stand as the planner pads it (planner.world_padding_m), not
            hp = cfg.get("utensil.pick.holder_padding_m", None)          # as our utensil check grows it
            grown = float(hp if hp is not None else M.free_space.utensil_padding_m)
            pad += float(cfg.get("planner.world_padding_m", 0.02) or 0.0) - grown
        return gap - pad * stand, names, qs

    def planner_gap(self, q, carrying: bool = True):
        """The arm's wrist and gripper (link_spheres) at joints q against every one of our boxes as the planner pads it
        (planner.world_padding_m per side: our boxes are grown by utensil_padding_m, the fork's stand by
        utensil.pick.holder_padding_m, the bowl's pieces not at all), less acquisition.precheck.holder_padding_m at the
        stand: (gap m, link, box) of the nearest, or None (no box or no sphere). Where a planned move starting at q
        would be refused as INVALID_START_STATE_WORLD_COLLISION when the gap is under 0 (cuRobo's spheres differ from
        ours by a few mm: Snorlax 2026-12-07 15:07, ours +2.6 mm, the planner's "collides 1 mm")."""
        boxes = self._checks(carrying)[2]
        got = self.link_gaps([q], boxes)
        if got is None:
            return None
        gap, names, _ = got
        hp = cfg.get("utensil.pick.holder_padding_m", None)
        stand = float(hp if hp is not None else M.free_space.utensil_padding_m)
        grown = np.array([0.0 if n.startswith("bowl_") else stand if n == "fork_stand" else
                          float(M.free_space.utensil_padding_m) for n in boxes[3]])
        g = gap[0] - (float(cfg.get("planner.world_padding_m", 0.02) or 0.0) - grown)
        s, b = np.unravel_index(int(np.argmin(g)), g.shape)
        return float(g[s, b]), names[s], boxes[3][b]

    def check_links(self, path, boxes) -> None:
        """MoveError if a sphere of the arm's wrist or gripper (link_spheres) comes nearer a box than
        utensil_clearance_m -- or than it already is at the path's start, where that is nearer -- or if the fingers are
        not where those spheres stand for them (fingers_unfit)."""
        why = self.fingers_unfit()
        if why:
            raise MoveError(why)
        got = self.link_gaps(path, boxes)
        if got is None:
            return
        gap, names, qs = got
        need = np.minimum(float(M.free_space.utensil_clearance_m), gap[0])
        short = gap - need + 1e-6
        k, s, b = np.unravel_index(int(np.argmin(short)), short.shape)
        if short[k, s, b] < 0:
            raise MoveError("the path takes the arm's %s %.0f mm %s %s, %d%% along" % (
                names[s], 1000 * abs(gap[k, s, b]), "into" if gap[k, s, b] < 0 else "from", boxes[3][b],
                round(100 * k / max(1, len(qs) - 1))))

    # ------------------------------------------------------------------ free space: cuRobo
    def check_path(self, path, floor: Callable[[float, float], float], max_reach_m: float | None = None,
                   spheres=None, boxes=None, tilt_cap: float | None = None,
                   spare_goal: bool = True) -> tuple[float, float]:
        """(lowest, highest) utensil tip z along the path as it runs (sampled every check_step_deg); MoveError if a joint
        passes our limits (from a start already past one: goes further past it), the tip dips under floor(x, y) or
        reaches past max_reach_m, the utensil tilts past tilt_limit, or a sphere ([x, y, z, r], tool frame) comes
        nearer a box (scene.utensil_boxes) than utensil_clearance_m -- or than it already is at the start or
        (spare_goal) will be at the goal, where that is nearer (feeding_start parks the utensil beside the table): the
        planner knows the arm, not what it holds."""
        FS = M.free_space
        qs = densify(path, float(FS.check_step_deg))
        near = min(qs, key=self.margin)
        if self.margin(near) < min(0.0, self.margin(qs[0])) - 1e-6:   # (a start already past one: no further past it)
            raise MoveError("the path takes a joint %.1f deg past its limit (the arm's model): %s"
                            % (-self.margin(near), np.round(near, 1).tolist()))
        poses = [self.tool(q) for q in qs]
        tips = [T + R @ self.tip_tool for T, R in poses]
        max_tilt, worst = self.tilt_limit(path, tilt_cap), max(self.tilt(R) for _, R in poses)
        if worst > max_tilt + 1e-6:
            raise MoveError("the path tilts %s %.1f deg off vertical (limit %.0f)" % (self.held_name, worst, max_tilt))
        for t in tips:
            if t[2] < floor(t[0], t[1]) - 1e-6:
                raise MoveError("the path takes %s tip to z %.3f at (%.3f, %.3f), under the floor there (%.3f)"
                                % (self.held_name, t[2], t[0], t[1], floor(t[0], t[1])))
            if max_reach_m is not None and math.hypot(t[0], t[1]) > max_reach_m + 1e-6:
                raise MoveError("the path swings %s tip %.0f mm out from the arm's base (at most %.0f)"
                                % (self.held_name, 1000 * math.hypot(t[0], t[1]), 1000 * max_reach_m))
        if spheres is not None and boxes is not None and len(boxes[0]):
            sp = np.asarray(spheres, float)
            centres = np.array([T + sp[:, :3] @ R.T for T, R in poses])                 # (samples, spheres, 3)
            gap = sphere_box_clearance(centres, sp[:, 3], *boxes[:3])               # (samples, spheres, boxes)
            need = np.minimum(float(FS.utensil_clearance_m), np.minimum(gap[0], gap[-1]) if spare_goal else gap[0])
            short = gap - need + 1e-6
            k, s, b = np.unravel_index(int(np.argmin(short)), short.shape)
            if short[k, s, b] < 0:
                raise MoveError("the path takes %s within %.0f mm of %s (at least %.0f here): its sphere %d at "
                                "(%.3f, %.3f, %.3f)" % (self.held_name, 1000 * gap[k, s, b], boxes[3][b], 1000 * need[s, b],
                                                        s, *centres[k, s]))
        return min(t[2] for t in tips), max(t[2] for t in tips)

    def travel(self, goal: Sequence[float], label: str, dps: float | None = None, go: bool = True,
               max_reach_m: float | None = None, carrying: bool = False, level: bool = False, pose: bool = False,
               short_way: bool = False, pose_settle: bool = False, **kw) -> list[Joints]:
        """A collision-free path from the shared planner, from here to goal (go=False: plan only), with our world pushed
        to it first; thinned, checked as it will run against our tip floor, the utensil's tilt (tilt_limit) and, for
        the utensil (and, carrying, the piece), against our boxes -- re-planned when it fails any, or when the planner
        refuses its own path for bending the hold (CONSTRAINT_VIOLATED: a hold is a cost to cuRobo) -- run, and
        settled exactly onto goal. pose: planned to goal's tool pose in the arm shape the planner picks (goal's own
        joints may sit inside its joint-limit margin), and not settled onto goal's joints; level: the same, its tilt
        held all the way (the planner's HOLD_LEVEL: something that must stay upright, a cup). short_way: only a path
        taking the tool round the arm's base the short way (some go round the far side, winding the wrist's cable): the
        others planned again. pose_settle: planned to goal's joints, but where the path ends off them (the planner's own
        fall-back to goal's pose, another arm shape), settled onto goal's pose as pose does. PlanError: refused before
        anything moved. The path is timed as motion.free_space.retime says (time_path). The path run is kept (last_run)
        for retrace, and in last_travel past the settle onto goal (a later travel replaces it)."""
        from rammp_feeding.scene import push_world
        FS = M.free_space
        self.last_run = self.last_travel = None
        q = self.q()
        if level or pose:                             # at goal's pose already, in whatever shape: nothing to do
            (T, R), (Tg, Rg) = self.tool(q), self.tool(goal)
            if np.linalg.norm(Tg - T) < float(M.arrived_m) and np.linalg.norm(rot_log(Rg @ R.T)) < 1e-3:
                return [q]
        elif max_step(q, goal) <= float(M.near_pose_deg):
            if go:
                self.goto(goal, "settle " + label)
            return [q, list(goal)]
        H = self.held                                 # (none: the fork, and the scene's floor, boxes and world)
        _push_takes_goal = False
        if H is not None:
            sig = inspect.signature(H.push_world)
            _push_takes_goal = ("goal" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()))

        def _push_now():
            if H is None:
                push_world(self.robot)
            elif _push_takes_goal:
                H.push_world(self.robot, goal=goal)
            else:
                H.push_world(self.robot)
        # Exposed on robot during planning so external planner wrappers (e.g. rammp_drinking.planner_wait) can re-push
        # our world after waiting out another client's plan on the shared cuRobo node; cleared in finally.
        self.robot._repush_world = _push_now
        try:
            _push_now()                               # another client may have changed the planner's world
            floor, spheres, boxes = self._checks(carrying)
            best, why = None, ""
            for k in range(int(FS.replans) + 1):
                self._lead = 0
                try:                                  # to goal's tool pose (level: its tilt held on the way, a cup)
                    pos, times = self._plan(q, goal, label, level, pose)
                except RuntimeError as e:
                    if "CONSTRAINT_VIOLATED" not in str(e):
                        raise PlanError("%s: %s" % (label, e))
                    why = str(e)
                    log.info("    %-28s re-planning (%d): %s", label, k + 1, e)
                    continue
                pos[0] = q
                keep = [0]
                for i in range(1, len(pos) - 1):
                    if max_step(pos[i], pos[keep[-1]]) >= float(FS.path_step_deg):
                        keep.append(i)
                path = [list(map(float, pos[i])) for i in keep + [len(pos) - 1]]
                try:                                  # (the dense path: the one that runs)
                    lo, hi = self.check_path([list(map(float, p)) for p in pos], floor, max_reach_m, spheres, boxes,
                                             kw.get("tilt_cap"))
                except MoveError as e:
                    why = str(e)
                    log.info("    %-28s re-planning (%d): %s", label, k + 1, e)
                    continue
                if short_way and not self._short_way(pos, goal):
                    why = "every path round the far side"
                    log.info("    %-28s re-planning (%d): round the far side", label, k + 1)
                    continue
                swept = sweep(pos)
                j = int(swept.argmax())
                max_travel = float(FS.get("max_joint_travel_level_deg", FS.max_joint_travel_deg)
                                   if level else FS.max_joint_travel_deg)
                if swept[j] > max_travel:
                    why = "every path turns joint %d %.0f deg in all (at most %.0f)" % (j + 1, swept[j], max_travel)
                    log.info("    %-28s re-planning (%d): joint %d turns %.0f deg in all", label, k + 1, j + 1, swept[j])
                    continue
                best = (pos, times, path, lo, hi, self._lead)
                break
        finally:
            if getattr(self.robot, "_repush_world", None) is _push_now:
                delattr(self.robot, "_repush_world")
        if best is None:
            raise PlanError("%s: %s -- not moving" % (label, why))
        pos, times, path, lo, hi, lead = best
        log.info("    %-28s planned: %d waypoints, %s tip z %.3f .. %.3f%s", label, len(path),
                 self.held_name.replace("the ", ""), lo, hi, "" if go else "  (plan only)")
        if go:
            vel = acc = None
            SP = self._spline_cfg()
            if bool(SP.get("use", False)):
                timed, durations, vel, acc = self._time_path_spline(pos, times, path, label, dps, carrying,
                                                                    floor, max_reach_m, spheres, boxes,
                                                                    kw.get("tilt_cap"), goal=goal, short_way=short_way,
                                                                    level=level, lead=lead)
            else:
                timed, durations = self.time_path(pos, times, path, label, dps, carrying)
            self.run(timed, label, durations=durations, velocities=vel, accelerations=acc, carrying=carrying,
                     torque_limit=kw.pop("torque_limit", float(cfg.guards.torque_step_nm.free_space)), **kw)
            self.last_run = self.last_travel = ([[float(v) for v in p] for p in timed], [float(d) for d in durations],
                                                kw.get("tilt_cap"), carrying,
                                                None if vel is None else np.asarray(vel, float).tolist(),
                                                None if acc is None else np.asarray(acc, float).tolist())
            self._settled = [float(v) for v in timed[-1]]
            if level or pose:                         # (a plan to the pose ends there, maybe in other joints: kept)
                self.settle_pose(goal, label, kw.get("tilt_cap"))
            elif pose_settle and max_step(self.q(), goal) > float(M.settle_max_deg):
                log.info("    %-28s ended %.0f deg from its joints: onto its pose", label, max_step(self.q(), goal))
                self.settle_pose(goal, label, kw.get("tilt_cap"))
            else:
                self.settle(goal, label)
        return path

    def _plan(self, q, goal, label: str, level: bool, pose: bool, _from_limit: bool = False):
        """_ask; a start inside the planner's joint-limit margin (START_IN_LIMIT_MARGIN) stepped off it first
        (_limit_escape, limit_escape); and a start the planner refuses for lying a little inside its static chair layers
        (INVALID_START_STATE_WORLD_COLLISION, "start collides with seat/armrest (3 mm)": the arm resting a few tenths
        of a degree off a captured pose, its tracking error) planned from that clear pose instead, a straight joint
        step from here onto it put first (start_escape: at most motion.free_space.start_escape.max_deg away, only for
        the layers in .layers, at most .max_mm deep). The step and the plan run as one path, checked and guarded as
        every path is. Event start_escape; any other refusal, or the plan from the clear pose refused too, raised."""
        try:
            return self._ask(q, goal, label, level, pose)
        except RuntimeError as e:
            if not _from_limit:
                L = self._limit_escape(q, str(e))
                if L is not None:                     # (a start inside the planner's joint-limit margin: off it first)
                    return self._from_limit(q, L, goal, label, level, pose, str(e))
            P = self._escape_to(q, str(e))
            if P is None:
                raise
            log.info("    %-28s the planner refused from here (%s): planned from %s, %.2f deg away, a straight step "
                     "onto it first", label, start_collision(str(e)) or "post-validation", P[0], max_step(q, P[1]))
            record.event("start_escape", label=label, onto=P[0], step_deg=round(float(max_step(q, P[1])), 3),
                         hits=start_collision(str(e)),
                         why="start_collision" if start_collision(str(e)) else "post_validation")
            if not (level or pose) and max_step(P[1], goal) < 1e-6:
                return np.array([list(q), list(goal)], float), None
            pos, times = self._ask(np.asarray(P[1], float), goal, label, level, pose)
            pos = np.vstack([np.asarray(q, float)[None], np.asarray(pos, float)])
            self._lead = 1                            # (the step onto P before the plan: not smoothed, motion.spline)
            if times is None:
                return pos, None
            dt = max(0.2, max_step(q, P[1]) / max(1e-3, 0.25 * float(M.free_space.dps)))
            return pos, np.concatenate([[0.0], np.asarray(times, float) - float(times[0]) + dt])

    def _limit_escape(self, q, message: str) -> list[float] | None:
        """Joints a start the planner refused for lying inside its joint-limit margin (RAMMP-CuRobo's
        START_IN_LIMIT_MARGIN: "arm_joint_6 is 0.098 rad from its position limit [-2.090, 2.090], inside
        joint_limit_margin_rad 0.100") may step straight onto: every limited joint nearer its limit than that margin +
        limit_escape.extra_deg moved away from it to there, nothing else moved -- the margin and the named joint's limit
        the planner's own, from its message. None: another refusal, limit_escape off, or a step past
        limit_escape.max_deg (Snorlax 2026-12-07 20:45: Stop at the poke's rise end, J6 0.098 rad from its limit,
        finish_feeding refused four times, the fork left in the hand)."""
        E = M.free_space.get("limit_escape", None) or {}
        got = start_in_limit_margin(message)
        if got is None or not E.get("use", True):
            return None
        j0, lo, hi, margin_rad = got
        need = math.degrees(margin_rad) + float(E.get("extra_deg", 0.5))
        lims = dict(self.limits)
        if j0 in lims:                                # (the planner's limit for the joint it names)
            lims[j0] = min(lims[j0], math.degrees(min(-lo, hi)))
        to = [float(v) for v in q]
        for j, lim in lims.items():
            if lim - abs(to[j]) < need:
                to[j] = math.copysign(lim - need, to[j])
        step = max_step(q, to)
        if step < 1e-6 or step > float(E.get("max_deg", 5.0)):
            if step > 1e-6:
                log.info("    the planner's joint-limit margin: %.1f deg off it is more than limit_escape.max_deg %.1f",
                         step, float(E.get("max_deg", 5.0)))
            return None
        return to

    def _from_limit(self, q, L, goal, label: str, level: bool, pose: bool, message: str):
        """The plan from L (_limit_escape's joints), with the straight joint step from q onto it first, densified
        (motion.free_space.check_step_deg) so travel checks it as it runs -- our tip floor, the held object against our
        boxes, the tilt -- and guarded as the path is. Event limit_escape."""
        step = float(max_step(q, L))
        moved = [j + 1 for j in range(7) if abs(float(q[j]) - float(L[j])) > 1e-6]
        log.info("    %-28s the planner refused a start inside its joint-limit margin (%s): joint(s) %s stepped %.2f deg "
                 "off it first", label, message.split(" — ")[0][-120:], moved, step)
        record.event("limit_escape", label=label, joints=moved, step_deg=round(step, 3), message=message[:300])
        if not (level or pose) and max_step(L, goal) < 1e-6:
            return np.array([list(q), list(L)], float), None
        pos, times = self._plan(np.asarray(L, float), goal, label, level, pose, _from_limit=True)
        lead = np.asarray(densify([list(map(float, q)), list(map(float, L))],
                                  float(M.free_space.check_step_deg))[:-1], float)
        pos = np.vstack([lead, np.asarray(pos, float)])
        self._lead = len(lead) + int(getattr(self, "_lead", 0) or 0)   # (the step off the limit: not smoothed)
        if times is None:
            return pos, None
        dt = max(0.2, step / max(1e-3, 0.25 * float(M.free_space.dps)))
        lead_t = np.linspace(0.0, dt, len(lead) + 1)[:-1]
        return pos, np.concatenate([lead_t, np.asarray(times, float) - float(times[0]) + dt])

    def _escape_to(self, q, message: str):
        """(name, joints) of the clear pose a refused start may step onto (_plan), or None: the start refused only for
        boxes of start_escape.layers, none deeper than start_escape.max_mm -- or (start_escape.on_validation) the plan
        refused by the planner's post-validation for speed or acceleration alone on every nudged ask (2026-12-07
        campaign, home + 1 deg on every joint: J2 25.8 > 25 rad/s^2 three times, 5 of 89 first moves; from home itself
        it plans) -- and a captured pose of start_escape.poses
        or this arm's last settled goal (planned to and reached: clear as the planner saw it) within
        start_escape.max_deg of q, the nearest."""
        E = M.free_space.get("start_escape", None) or {}
        if not E.get("use", True):
            return None
        hits = start_collision(message)
        layers = tuple(E.get("layers", ("seat", "person")) or ())
        if hits:
            if any(k.split("/")[0] not in layers or mm > float(E.get("max_mm", 10.0)) for k, mm in hits):
                return None
        elif not (post_validation_limits(message) and E.get("on_validation", True)):
            return None                              # (on_validation: every nudged ask refused for a speed or
                                                     # acceleration past its limit, from this start: from the pose)
        poses = []
        for name in E.get("poses", ("home",)) or ():
            try:
                poses.append((str(name), [float(v) for v in config.calibration(str(name))["joints_deg"]]))
            except (FileNotFoundError, KeyError, TypeError, ValueError):
                continue
        if self._settled is not None:
            poses.append(("the last move's end", list(self._settled)))
        near = [(max_step(q, p), n, p) for n, p in poses if 1e-6 < max_step(q, p) <= float(E.get("max_deg", 2.0))]
        if not near:
            return None
        _, n, p = min(near, key=lambda t: t[0])
        return n, p

    def _ask(self, q, goal, label: str, level: bool, pose: bool):
        """One answer from the shared planner (to goal's tool pose with level or pose, else its joints): (positions,
        times). Its post-validation refusing the path only for a joint's speed or acceleration past its limit
        (post_validation_limits): asked again, at most motion.free_space.validation_replans times (0: never), each a
        DIFFERENT request -- the same one gets the same plan back (the planner reseeds per request, reseed_each_plan:
        2026-12-07 campaign, 6 of 6 refusals repeated exactly) -- the goal nudged by validation_nudge_deg (a joint goal;
        travel settles onto the exact joints after) or validation_nudge_m (a pose goal, along its vertical; settle_pose
        after). A move within validation_direct_deg of a joint goal the planner refuses so: a straight joint line
        onto it, checked as our own paths are (short moves: the planner's resampled timing overshoots its acceleration
        limit on every try, 1-3 deg moves home 0 of 20 in the campaign). Each logged and recorded (replan); any other
        refusal raised as it came."""
        FS = M.free_space
        n = int(FS.get("validation_replans", 0) or 0)
        nudge_deg = float(FS.get("validation_nudge_deg", 0.3) or 0.0)
        nudge_m = float(FS.get("validation_nudge_m", 0.003) or 0.0)
        for k in range(n + 1):
            try:
                if level or pose:
                    T, R = self.tool(goal)
                    T = np.asarray(T, float) + np.array([0.0, 0.0, nudge_m * k])
                    return self.robot.plan_pose(q, T, R, float(FS.timeout_s), hold=1 if level else 0)
                g = np.asarray(goal, float) + nudge_deg * k * _NUDGE
                return self.robot.plan_joints(q, list(g), float(FS.timeout_s))
            except RuntimeError as e:
                if not post_validation_limits(str(e)):
                    raise
                direct = float(FS.get("validation_direct_deg", 0.0) or 0.0)
                if not (level or pose) and max_step(q, goal) <= direct:
                    log.info("    %-28s the planner's post-validation refused a %.1f deg move (%s): a straight joint "
                             "line onto it instead", label, max_step(q, goal), e)
                    record.event("replan", label=label, why="post_validation", attempt=k + 1, of=n, message=str(e),
                                 then="direct")
                    return np.array([list(q), list(goal)], float), None
                if k >= n:
                    raise
                log.info("    %-28s asked again (%d of %d), the goal nudged: the planner's post-validation refused its "
                         "path (%s)", label, k + 1, n, e)
                record.event("replan", label=label, why="post_validation", attempt=k + 1, of=n, message=str(e))
        raise AssertionError("unreachable")

    def _time_path_spline(self, pos, times, path, label: str, dps: float | None, carrying: bool,
                          floor, max_reach_m, spheres, boxes, tilt_cap, goal=None, short_way: bool = False,
                          level: bool = False, lead: int = 0):
        """Spline-smoothed timing for a validated planned path: returns (points, durations, vel, acc). The smoothed
        path (bounded deviation, motion.spline.max_dev_deg) is checked again with the checks the planned path passed
        (_recheck); failing them, the exact waypoints (keep_waypoints) are timed and checked the same way; failing
        those too, the path is timed as before (time_path, unsmoothed), logged and recorded (spline_fallback). lead:
        the points of a step put before the plan proper (_from_limit's step off a joint limit, start_escape's onto a
        clear pose): not smoothed with the plan, run first as one segment from rest to rest along its straight joint
        line, the plan smoothed from its end."""
        from rammp_feeding import spline
        FS, SP = M.free_space, self._spline_cfg()
        vmax, amax = joint_cap(dps or float(FS.dps)), float(M.joint_accel_dps2)
        RT = FS.get("retime", None) or {}
        cv, ca = vmax, amax
        if RT.get("dps", None) is not None:
            cv = np.minimum(cv, joint_cap(float(RT.dps)))
        if RT.get("accel_dps2", None) is not None:
            ca = min(ca, float(RT.accel_dps2))
        if carrying:
            cv = np.minimum(cv, float(SP.get("carrying_dps", RT.get("carrying_dps", 45.0))))
            ca = min(ca, float(SP.get("carrying_accel_dps2", RT.get("carrying_accel_dps2", 30.0))))
        dr = float(SP.get("carrying_decel_ratio", 0.70) if carrying else SP.get("decel_ratio", 0.75))
        jmax = float(SP.get("carrying_jerk_dps3", 120.0) if carrying else SP.get("jerk_dps3", 250.0))
        keep_wp = bool(SP.get("keep_waypoints", False))
        max_dev = float(SP.get("max_dev_deg", 0.25))
        max_str = float(SP.get("max_stretch", 1.8))
        lead = int(lead) if 0 < int(lead) < len(pos) - 1 else 0
        rest = pos[lead:]
        why = "no spline timing"
        for keep in ([True] if keep_wp else [False, True]):
            got = spline.spline_retime(
                rest, cv, ca, decel_ratio=dr, jmax=jmax, sample_s=float(M.trajectory_sample_s),
                keep_waypoints=keep, max_dev_deg=max_dev, max_stretch=max_str)
            if got is None:
                continue
            pts, durs, vel, acc = got
            if lead:                                  # (the step first: a quintic from rest at q to rest at its end)
                pts, durs, vel, acc = self._lead_step(pos[0], pos[lead], cv, ca, pts, durs, vel, acc)
            try:
                self._recheck(pts, goal, floor, max_reach_m, spheres, boxes, tilt_cap, short_way, level)
            except MoveError as e:
                why = str(e)
                log.info("    %-28s spline path failed the planned path's checks (%s)%s", label, e,
                         "" if keep else ": its exact waypoints instead")
                record.event("spline_recheck", label=label, keep_waypoints=keep, why=why)
                continue
            before = planner_timing(pos, times, vmax, amax)
            log.info("    %-28s spline: %.1f s (planner stretched: %s)%s", label, sum(durs),
                     "%.1f s" % sum(before[1]) if before else "none", " carrying" if carrying else "")
            record.event("spline_timed", label=label, seconds=round(float(sum(durs)), 3), carrying=carrying,
                         before_s=round(float(sum(before[1])), 3) if before else None,
                         keep_waypoints=keep, lead=lead, caps=[round(float(np.max(cv)), 2), round(float(ca), 2)])
            return pts, durs, vel, acc
        log.warning("    %-28s spline timing not used (%s): the planned path timed as before", label, why)
        record.event("spline_fallback", label=label, why=why)
        pts, durs = self.time_path(pos, times, path, label, dps, carrying)
        return pts, durs, None, None

    @staticmethod
    def _lead_step(q, L, cv, ca, pts, durs, vel, acc):
        """The step q -> L put before a smoothed plan starting at rest at L: one quintic segment with zero velocity
        and acceleration at both ends (it stays on the straight joint line, monotonic: no joint passes q or L), timed
        under the joint caps (peak speed 1.875 d/T, peak acceleration 5.774 d/T^2)."""
        d = np.abs(np.asarray(joint_delta(q, L), float))
        cvj = np.broadcast_to(np.asarray(cv, float), d.shape)
        T = max(0.2, float((1.875 * d / cvj).max()), math.sqrt(5.774 * float(d.max()) / float(ca)))
        z = np.zeros((1, len(d)))
        pts = [np.asarray(q, float)] + [np.asarray(p, float) for p in pts]
        return (pts, [T] + [float(x) for x in durs], np.vstack([z, np.asarray(vel, float)]),
                np.vstack([z, np.asarray(acc, float)]))

    def _recheck(self, pts, goal, floor, max_reach_m, spheres, boxes, tilt_cap, short_way: bool, level: bool):
        """The checks travel gives a planned path, on another path to the same goal (the smoothed one): check_path
        (our tip floor, reach, tilt, the held object against our boxes), the short way round the base (short_way),
        and the joints' summed turn. MoveError for the first that fails. (The planner's own check of the arm's links
        against its world is not repeated: it has no service that checks a given path.)"""
        FS = M.free_space
        P = [list(map(float, p)) for p in pts]
        self.check_path(P, floor, max_reach_m, spheres, boxes, tilt_cap)
        if short_way and goal is not None and not self._short_way(P, goal):
            raise MoveError("the smoothed path goes round the far side")
        swept = sweep(P)
        j = int(swept.argmax())
        cap = float(FS.get("max_joint_travel_level_deg", FS.max_joint_travel_deg) if level else FS.max_joint_travel_deg)
        if swept[j] > cap:
            raise MoveError("the smoothed path turns joint %d %.0f deg in all (at most %.0f)" % (j + 1, swept[j], cap))

    def time_path(self, pos, times, path, label: str, dps: float | None = None,
                  carrying: bool = False) -> tuple[list, list[float]]:
        """A planned path's timing: (points, durations). motion.free_space.retime.use off: the planner's own timing
        stretched evenly under the caps (planner_timing), or without usable times smooth_timing through the thinned
        path. On: its waypoints re-timed under the caps at each point (optimal_timing) -- carrying, under the retime's
        carrying caps where lower -- and timed as off where that fails (logged, recorded: retime_fallback)."""
        FS = M.free_space
        vmax, amax = joint_cap(dps or float(FS.dps)), float(M.joint_accel_dps2)
        RT = FS.get("retime", None) or {}
        if RT.get("use", False):
            cv, ca = vmax, amax                        # (retime.dps / accel_dps2, where set: lower caps for re-timed
            if RT.get("dps", None) is not None:        # paths only -- today's timing and every other move keep theirs)
                cv = np.minimum(cv, joint_cap(float(RT.dps)))
            if RT.get("accel_dps2", None) is not None:
                ca = min(ca, float(RT.accel_dps2))
            if carrying:
                cv, ca = min(cv, float(RT.carrying_dps)), min(ca, float(RT.carrying_accel_dps2))
            got = optimal_timing(pos, cv, ca)
            if got is not None:
                before = planner_timing(pos, times, vmax, amax)
                log.info("    %-28s re-timed: %.1f s (the planner's timing stretched: %s)%s", label, sum(got[1]),
                         "%.1f s" % sum(before[1]) if before else "none", " carrying" if carrying else "")
                record.event("retimed", label=label, seconds=round(float(sum(got[1])), 3), carrying=carrying,
                             before_s=round(float(sum(before[1])), 3) if before else None,
                             caps=[round(float(np.max(cv)), 2), round(float(ca), 2)])
                return got
            log.warning("    %-28s re-timing failed: timed as before", label)
            record.event("retime_fallback", label=label)
        return (planner_timing(pos, times, vmax, amax)
                or smooth_timing(path, vmax, amax, float(M.trajectory_sample_s)))

    def settle(self, goal: Sequence[float], label: str) -> None:
        """After a planned path to goal's joints: a short joint move onto them where it ended within settle_max_deg;
        ended at goal's tool pose in another arm shape (the planner's own pick), kept as it is -- a joint move between
        two shapes swings the wrist round where the tool is; ended anywhere else, MoveError (stopped where it is)."""
        q = self.q()
        off = max_step(q, goal)
        if off <= float(M.settle_max_deg):
            self.goto(goal, "settle " + label)
            return
        (T, R), (Tg, Rg) = self.tool(q), self.tool(goal)
        m, deg = float(np.linalg.norm(Tg - T)), math.degrees(float(np.linalg.norm(rot_log(Rg @ R.T))))
        if m <= float(M.near_pose_m) and deg <= float(M.near_pose_deg):
            log.info("    %-28s at its pose in another arm shape (%.0f deg from the goal's joints): kept", label, off)
            return
        raise MoveError("%s: the planned path ended %.0f mm, %.1f deg from the goal (%.0f deg from its joints) -- "
                        "stopped there" % (label, 1000 * m, deg, off))

    def settle_pose(self, goal: Sequence[float], label: str, tilt_cap: float | None = None) -> None:
        """After a planned path to goal's tool pose: a straight line onto it where it ended within settle_max_m and
        settle_max_deg of it (checked against the world); further, MoveError (stopped where it is)."""
        (T, R), (Tg, Rg) = self.tool(), self.tool(goal)
        m, deg = float(np.linalg.norm(Tg - T)), math.degrees(float(np.linalg.norm(rot_log(Rg @ R.T))))
        if m <= float(M.near_pose_m) and deg <= float(M.near_pose_deg):
            return
        if m > float(M.settle_max_m) or deg > float(M.settle_max_deg):
            raise MoveError("%s: the planned path ended %.0f mm, %.1f deg from the goal's pose -- stopped there"
                            % (label, 1000 * m, deg))
        log.info("    %-28s ended %.1f mm, %.1f deg from its pose: straight onto it", label, 1000 * m, deg)
        self.straight(Tg, Rg, float(M.settle_mps), "settle " + label, tilt_cap=tilt_cap)

    def _short_way(self, pos, goal) -> bool:
        """Whether a path takes the tool round the arm's base the short way (its bearing from the base).
        Samples every point and skips waypoints within 0.10 m of the base z-axis where atan2(y, x) is singular."""
        pts = [self.tool(p)[0] for p in pos] + [self.tool(goal)[0]]
        if math.hypot(pts[0][0], pts[0][1]) < 0.10 or math.hypot(pts[-1][0], pts[-1][1]) < 0.10:
            return True
        bearings = [math.atan2(t[1], t[0]) for t in pts if math.hypot(t[0], t[1]) >= 0.10]
        if len(bearings) < 2:
            return True
        a = np.unwrap(bearings)
        short = (bearings[-1] - bearings[0] + math.pi) % (2 * math.pi) - math.pi
        return abs(a[-1] - a[0] - short) <= math.radians(float(M.free_space.short_way_slack_deg))

    def _checks(self, carrying: bool):
        """(floor, spheres, boxes): what a free-space path is checked against, for what the gripper holds now."""
        from rammp_feeding.scene import tip_floor, utensil_boxes, utensil_spheres
        H = self.held
        if H is None:
            return tip_floor, utensil_spheres(self, carrying), utensil_boxes()
        return H.floor, H.spheres(self, carrying), H.boxes()

    def retrace(self, way, label: str) -> bool:
        """Back along a path a travel ran (its last_run), reversed: every joint turns back the way it turned, so nothing
        winds up as a fresh plan the other way round can. From within free_space.retrace_onto_deg of its end, by a joint
        line onto it first; the whole way checked as it will run against what the gripper holds and the world now.
        False (nothing moved): no path, too far from it, or the check refuses it -- the caller plans instead."""
        if not way:
            return False
        pts, durs = [list(p) for p in way[0]][::-1], list(way[1])[::-1]
        tilt_cap, carrying = (list(way) + [None, False])[2:4]
        vel = (-np.asarray(way[4], float)[::-1]) if len(way) > 4 and way[4] is not None else None
        acc = (np.asarray(way[5], float)[::-1]) if len(way) > 5 and way[5] is not None else None
        q = self.q()
        d = max_step(q, pts[0])
        if d > float(M.free_space.retrace_onto_deg):
            log.info("    %-28s %.1f deg from the way it came: planned instead", label, d)
            return False
        floor, spheres, boxes = self._checks(carrying)
        try:
            self.check_path([list(q)] + pts, floor, None, spheres, boxes, tilt_cap)
        except MoveError as e:
            log.info("    %-28s not back the way it came (%s): planned instead", label, e)
            return False
        if d > float(M.near_pose_deg):
            self.goto(pts[0], "onto " + label, tilt_cap=tilt_cap)
        self.run(pts, label, durations=durs, velocities=vel, accelerations=acc, carrying=carrying,
                 torque_limit=float(cfg.guards.torque_step_nm.free_space), tilt_cap=tilt_cap)
        return True

    # ------------------------------------------------------------------ the tool's force, from the joint torques
    def tool_force(self, tau, q=None) -> np.ndarray:
        """The force at the tool frame that explains joint torques tau (N.m, against a baseline): J^T f = tau. At the
        tool frame, where Kortex's own estimate was, which delivery.bite_n is tuned against."""
        J = self.kin.jacobian(self.q() if q is None else q)[:3]
        return np.linalg.lstsq(J.T, np.asarray(tau, float), rcond=None)[0]


LIMIT_PROBLEM = re.compile(r"^\S+ (velocity|acceleration) [-+0-9.e]+ > limit [-+0-9.e]+ rad/s(\^2)?$")


_NUDGE = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0])  # (each joint a little, alternately: a new request)


_START_HIT = re.compile(r"([\w./-]+) \((\d+(?:\.\d+)?) mm\)")


def start_collision(message: str) -> list[tuple[str, float]]:
    """The planner's start-state refusal's boxes and depths (RAMMP-CuRobo's "[start collides with seat/armrest (3 mm),
    person/lap (1 mm)]"): [(key, mm)], [] for any other refusal or a start refused for no named box. Strips
    planner.update_scene.prefix (feeding_fork_stand -> fork_stand), so the names match under file and update_scene."""
    if "INVALID_START_STATE_WORLD_COLLISION" not in message or "[start collides with " not in message:
        return []
    part = message.split("[start collides with ", 1)[1].split("]", 1)[0]
    prefix = str((cfg.planner.get("update_scene", None) or {}).get("prefix", "feeding_") or "")
    return [(k[len(prefix):] if prefix and k.startswith(prefix) else k, float(mm))
            for k, mm in _START_HIT.findall(part)]


_LIMIT_MARGIN = re.compile(r"START_IN_LIMIT_MARGIN.*?\b\w*?joint_(\d+) is [-+0-9.e]+ rad from its position limit "
                           r"\[([-+0-9.e]+), ([-+0-9.e]+)\], inside joint_limit_margin_rad ([-+0-9.e]+)")


def start_in_limit_margin(message: str) -> tuple[int, float, float, float] | None:
    """The planner's refusal of a start inside its joint-limit margin (RAMMP-CuRobo's START_IN_LIMIT_MARGIN, "start:
    arm_joint_6 is 0.098 rad from its position limit [-2.090, 2.090], inside joint_limit_margin_rad 0.100"): (the joint's
    index from 0, its lower and upper limit rad, the margin rad), or None for any other refusal."""
    m = _LIMIT_MARGIN.search(message)
    if m is None:
        return None
    return int(m.group(1)) - 1, float(m.group(2)), float(m.group(3)), float(m.group(4))


def post_validation_limits(message: str) -> bool:
    """Whether the planner refused its own path in post-validation (RAMMP-CuRobo's LIBRARY_VALIDATION_FAILED, "plan
    rejected by post-validation: ...") for nothing but joints' speeds or accelerations past their limits (its resampled
    timing; the same request is planned again) -- not for a position limit, a discontinuity, a constraint re-check or a
    collision, nor any other refusal."""
    head = "plan rejected by post-validation:"
    if "LIBRARY_VALIDATION_FAILED" not in message or head not in message:
        return False
    rest = message.split(head, 1)[1].replace("(example robot)", "")      # (the planner node's example-mode tag)
    problems = [p.strip() for p in rest.split(";")]
    return bool(problems) and all(LIMIT_PROBLEM.match(p) for p in problems)


def sweep(path) -> np.ndarray:
    """How far each joint turns along a path in all (deg), its turns either way summed."""
    if len(path) < 2:
        return np.zeros(7)
    return np.abs(np.array([joint_delta(p, q) for p, q in zip(path, path[1:])])).sum(0)


def dps_for(path, metres: float, mps: float) -> float:
    """The cruise joint speed (furthest joint) that moves the tool `metres` at `mps`."""
    return sum(max_step(q, p) for p, q in zip(path, path[1:])) / (metres / mps)
