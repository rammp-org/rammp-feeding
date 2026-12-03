"""The force on the tool, as the arm driver estimates it, and what this module does with it: guards that stop a move on
contact, the bite felt by it, the driver's contact thresholds per move, and a compliant hold at the mouth. Every use has
its own switch (config/rammp.yaml: force.*, delivery.guard_approach / guard_back_off / bite_source /
sensitive_contact / hold), all off by default; with every one off nothing here runs and /ee_state is not subscribed.

The estimate (kinova-gen3-ros2 /ee_state, rammp_arm_interfaces/EeState's wrench; kinova-gen3-driver v2.0.0's source):
  what   the wrench the world applies TO the tool: F = (J J^T + 0.05^2 I)^-1 J tau_ext at the flange
         (arm_end_effector_link), [force; torque] in N and N.m, along arm_mount's axes (LOCAL_WORLD_ALIGNED). A force is
         the same vector at any point of the tool; only the torque depends on the point. Pressing the tool down onto
         something, the world pushes up: fz > 0.
  from   tau_ext = the momentum observer's residual while the driver's contact detection runs (enforce or observe, as
         on gen_1_5): a first-order filter of the external torque (K = 25 rad/s, 40 ms, about 25 ms behind) that models
         the arm's own inertia, so it holds while the arm moves; quasi-static g(q) - tau for ~200 ms after the driver
         (re)starts its control loop, and with detection off. 50 Hz, best effort; NaN while the arm reports a fault.
  bias   the driver models the arm and the 2F-85, nothing it holds (no payload or tool setting in v2.0.0): the fork and
         the cup read as force, ~0.5 N and several N, as do its model's errors (joint torque offsets up to ~2 N.m). The
         observer is re-zeroed only when the driver restarts its loop or clears a contact stop -- never per goal, and
         there is no service to tare it. So every guarded move here takes its own zero, the arm still, with whatever it
         holds already in hand (zero()), and works with the change from it. A bite of food (~0.1 N) is far under its
         noise: nothing here senses food on the fork.

The guards plug into Arm.run's per-move check (check(q, tau, t) -> a reason to stop): one reading per new /ee_state
message, tripping on force.trip_samples in a row over the limit; a reading gone stale on the way stops the move. A
stopped move raises MoveError as every stop does; guard.hit says what was felt, for the caller's next step.
"""

from __future__ import annotations

import logging
import math
import time
from contextlib import contextmanager
from typing import Sequence

import numpy as np

from rammp_feeding import record
from rammp_feeding.config import cfg

log = logging.getLogger("rammp")

# the switches that read /ee_state (sensitive_contact does not: it only calls the driver's thresholds service)
EE_SWITCHES = ("force.stand.use", "force.plunge.use", "delivery.guard_approach", "delivery.guard_back_off",
               "delivery.hold.use")


def on(key: str) -> bool:
    """A switch, read live (a module built on this one may layer its own over these)."""
    return bool(cfg.get(key, False))


def in_use() -> bool:
    """Whether any switch here reads /ee_state (the robot subscribes from the start; else only when first asked)."""
    return any(on(k) for k in EE_SWITCHES) or str(cfg.get("delivery.bite_source", "joint_torques")) == "ee_state"


def _err():
    from rammp_feeding.arm import MoveError
    from rammp_feeding.ros import RobotError
    return MoveError, RobotError


def zero(robot, label: str) -> np.ndarray:
    """The wrench now, the arm still: the mean of force.zero_samples fresh readings ([fx fy fz tx ty tz]). MoveError
    (REFUSED, nothing moved) when there are none fresh, or they spread more than force.zero_spread_n."""
    MoveError, RobotError = _err()
    F = cfg.force
    n, got, last = int(F.zero_samples), [], None
    t_end = time.time() + 1.0 + 0.05 * n
    while len(got) < n:
        try:
            t, w = robot.ee_wrench(float(F.max_age_s))
        except RobotError as e:
            raise MoveError("%s REFUSED: %s -- not moving" % (label, e))
        if t != last:
            got.append(w)
            last = t
        elif time.time() > t_end:
            raise MoveError("%s REFUSED: only %d force readings in %.1f s -- not moving" % (label, len(got),
                                                                                        1.0 + 0.05 * n))
        else:
            time.sleep(0.004)
    W = np.array(got)
    spread = float(np.linalg.norm(W[:, :3] - W[:, :3].mean(0), axis=1).max())
    if spread > float(F.zero_spread_n):
        raise MoveError("%s REFUSED: the force on the tool varies %.1f N with the arm still (at most %.1f): someone "
                        "touching it, or the arm still moving -- not moving" % (label, spread, float(F.zero_spread_n)))
    return W.mean(0)


class ForceGuard:
    """A move's check on the tool's force, from its zero (start(), before the move): stops it when the force passes
    limit_n in any direction, or, given the way the move goes (axis), when the force back against it passes along_n or
    the force across it passes across_n. hit: what was felt ({kind: contact / along / across, force_n [3], along_n,
    across_n, magnitude_n}), None until it trips."""

    def __init__(self, robot, label: str, limit_n: float | None = None, axis: Sequence[float] | None = None,
                 along_n: float | None = None, across_n: float | None = None):
        self.robot, self.label = robot, label
        self.limit_n, self.along_n, self.across_n = limit_n, along_n, across_n
        a = None if axis is None else np.asarray(axis, float)
        self.axis = None if a is None or np.linalg.norm(a) < 1e-9 else a / np.linalg.norm(a)
        self.base: np.ndarray | None = None
        self.hit: dict | None = None
        self.trace: list[list[float]] = []
        self._last, self._over = None, 0
        self._recent: list[np.ndarray] = []           # force.smooth_samples' window (1, the default: each reading alone)

    def start(self) -> "ForceGuard":
        self.base = zero(self.robot, self.label)
        self.t0 = time.time()
        return self

    def force(self) -> tuple[float, np.ndarray]:
        """(arrival, the force from the zero, N); RobotError when stale or NaN."""
        t, w = self.robot.ee_wrench(float(cfg.force.max_age_s), wait_s=0.0)
        return t, np.asarray(w[:3], float) - self.base[:3]

    def parts(self, f: np.ndarray) -> tuple[float | None, float | None]:
        """(the force back against the move's way, the force across it); None without an axis."""
        if self.axis is None:
            return None, None
        along = float(f @ self.axis)
        return -along, float(np.linalg.norm(f - along * self.axis))

    def __call__(self, q=None, tau=None, t=None) -> str | None:
        _, RobotError = _err()
        try:
            ts, f = self.force()
        except RobotError as e:
            return "the force estimate is unusable (%s)" % e
        if ts == self._last:                          # (one reading counts once, however often it is polled)
            return None
        self._last = ts
        self.trace.append([ts - self.t0, *f])
        n = int(cfg.force.get("smooth_samples", 1) or 1)
        if n > 1:                                     # the mean of the last n readings judged (noise in motion)
            self._recent = (self._recent + [f])[-n:]
            f = np.mean(self._recent, axis=0)
        back, across = self.parts(f)
        mag = float(np.linalg.norm(f))
        kind = ("across" if self.across_n is not None and across is not None and across > self.across_n else
                "along" if self.along_n is not None and back is not None and back > self.along_n else
                "contact" if self.limit_n is not None and mag > self.limit_n else None)
        self._over = self._over + 1 if kind else 0
        if self._over < int(cfg.force.trip_samples):
            return None
        self.hit = dict(kind=kind, force_n=[round(float(v), 2) for v in f], along_n=back, across_n=across,
                        magnitude_n=mag)
        record.event("force_stop", label=self.label, felt=self.hit)
        if kind == "contact":
            return "%.1f N on the tool (at most %.1f) -- it met something" % (mag, self.limit_n)
        if kind == "along":
            return "%.1f N back against the way it goes (at most %.1f)" % (back, self.along_n)
        return "%.1f N across the way it goes (at most %.1f)" % (across, self.across_n)

    def save(self) -> None:
        if self.trace:
            record.save_arrays("force_" + "".join(c if c.isalnum() else "_" for c in self.label)[:40],
                               trace=np.array(self.trace, float), base=np.asarray(self.base, float),
                               limits=np.array([np.nan if v is None else float(v) for v in
                                                (self.limit_n, self.along_n, self.across_n)]),
                               axis=np.zeros(3) if self.axis is None else self.axis)   # (rammp kit eval force)


def both(*checks):
    """One Arm.run check of several (None ones skipped): the first reason any gives."""
    live = [c for c in checks if c is not None]
    if not live:
        return None
    if len(live) == 1:
        return live[0]

    def check(q, tau, t):
        for c in live:
            why = c(q, tau, t)
            if why:
                return why
        return None
    return check


def wait_clear(guard: ForceGuard, below_n: float, still_s: float, wait_s: float) -> bool:
    """After a guard's stop: whether the force falls under below_n and stays there still_s, within wait_s (the user lets
    go). Polls the action's cancel."""
    _, RobotError = _err()
    t_end, since = time.time() + wait_s, None
    while time.time() < t_end:
        try:
            _, f = guard.force()
        except RobotError:
            return False
        if np.linalg.norm(f) < below_n:
            since = since or time.time()
            if time.time() - since >= still_s:
                return True
        else:
            since = None
        time.sleep(0.02)
    return False


@contextmanager
def contact_profile(robot, label: str):
    """delivery.sensitive_contact: the driver's contact thresholds at SENSITIVE for what runs inside, back to DEFAULT
    after it -- an error or a cancel too (the restore is not interrupted by the cancel). Switched off: nothing.
    Refused (MoveError, before anything moves) when the driver does not take them."""
    if not on("delivery.sensitive_contact"):
        yield
        return
    MoveError, RobotError = _err()
    try:
        _, th = robot.set_contact_profile("sensitive")
    except RobotError as e:
        raise MoveError("%s REFUSED: %s -- not moving" % (label, e))
    log.info("    %-28s the arm's contact thresholds: sensitive %s N.m", label, th)
    try:
        yield
    finally:
        try:
            _, th = robot.set_contact_profile("default", cancellable=False)
            log.info("    %-28s the arm's contact thresholds: back to its default %s N.m", label, th)
        except Exception as e:  # noqa: BLE001        (never hides what ended it; the sensitive ones stop more, not less)
            log.error("    %-28s the arm's contact thresholds NOT back to its default (%s): sensitive until the next "
                      "call", label, e)
            record.event("contact_thresholds_not_restored", label=label, why=str(e))


# ------------------------------------------------------------------ the compliant hold at the mouth (delivery.hold)
def flange_in_tool(kin) -> np.ndarray:
    """The flange's origin (where /ee_state's wrench is taken) in the tool frame."""
    return np.linalg.inv(kin.tool)[:3, 3]


def tool_compliance(kin, q_deg, kq: Sequence[float], point_in_tool=(0.0, 0.0, 0.0)) -> np.ndarray:
    """The joint springs kq (N.m/rad) seen at a point fixed in the tool, at joints q: the 3 x 3 compliance (m/N) a force
    there meets, J K^-1 J^T (each joint's spring in series; the leash and the torque limits aside)."""
    J = kin.jacobian(q_deg, point_in_tool)[:3]
    return J @ np.diag(1.0 / np.asarray(kq, float)) @ J.T


def payload_offset(kin, q_deg, wrench: np.ndarray, kq: Sequence[float]) -> np.ndarray:
    """The joint springs' setpoint offset (rad, to subtract from the joints) that carries a steady wrench on the tool
    (what the driver reads at rest: the fork's or the cup's weight, and its own bias): the spring then gives J^T W itself,
    and the arm does not sag when it goes compliant."""
    J = kin.jacobian(q_deg, flange_in_tool(kin))
    return (J.T @ np.asarray(wrench, float)) / np.asarray(kq, float)


class Hold:
    """The arm held compliant where it is (delivery.hold: its motion.impedance gains), from start() until the next move
    -- the driver keeps an impedance goal's last point and gains after the goal ends, with no time limit and no path
    tolerance. check() -> a reason to stop once the tip has been pushed or pulled further than max_displacement_m from
    where the hold began; end(): position control where the arm is now (it stops giving)."""

    def __init__(self, arm, label: str):
        self.arm, self.robot, self.label = arm, arm.robot, label
        self.trace: list[list[float]] = []
        self.peak = 0.0

    @classmethod
    def start(cls, arm, label: str = "hold at the mouth") -> "Hold":
        MoveError, RobotError = _err()
        from rammp_feeding.geometry import fold
        H = cfg.delivery.hold
        self = cls(arm, label)
        gains = dict(cfg.motion.impedance[str(H.gains)])
        _, raw, _ = self.robot.joint_sample()
        q = [float(v) for v in fold(np.degrees(raw))]
        offset = np.zeros(7)
        if bool(H.get("compensate", True)):
            W = zero(self.robot, label)
            offset = payload_offset(arm.kin, q, W, gains["kq"])
            worst = math.degrees(float(np.abs(offset).max()))
            if worst > float(H.max_offset_deg):
                raise MoveError("%s REFUSED: carrying the %.1f N on the tool would offset joint %d's spring %.1f deg (at "
                                "most %.1f) -- not going compliant" % (label, float(np.linalg.norm(W[:3])),
                                                                      int(np.abs(offset).argmax()) + 1, worst,
                                                                      float(H.max_offset_deg)))
            log.info("    %-28s %.2f N on the tool at rest: the springs offset by up to %.2f deg to carry it", label,
                     float(np.linalg.norm(W[:3])), worst)
        traj = self.robot.execute(np.array([raw, raw - offset]), [0.0, 0.5], impedance=gains)   # (no path tolerance)
        t_end = time.time() + 5.0
        while not traj.done():
            self.robot.joint_sample()                 # (polls the cancel)
            if time.time() > t_end:
                traj.cancel()
                raise MoveError("%s: the arm did not take the hold in 5 s" % label)
            time.sleep(0.01)
        code, msg = traj.result()
        if code != 0:
            raise MoveError("%s: the arm driver refused the compliant hold (%d %s)" % (label, code, msg))
        self.q0, self.tip0 = q, arm.tip(q)
        self.t0 = time.time()
        record.event("hold", label=label, offset_deg=np.degrees(offset).round(3).tolist(), gains=gains)
        log.info("    %-28s compliant (kq %s): the user can push or pull the %s; it springs back here", label,
                 gains["kq"], arm.held_name.replace("the ", ""))
        return self

    def displacement(self, q=None) -> float:
        return float(np.linalg.norm(self.arm.tip(self.arm.q() if q is None else q) - self.tip0))

    def check(self, q=None) -> str | None:
        d = self.displacement(q)
        self.peak = max(self.peak, d)
        self.trace.append([time.time() - self.t0, d])
        lim = float(cfg.delivery.hold.max_displacement_m)
        if d > lim:
            record.event("hold_limit", label=self.label, displacement_m=d)
            return "the %s pushed or pulled %.0f mm from where it presented (at most %.0f)" % (
                self.arm.held_name.replace("the ", ""), 1000 * d, 1000 * lim)
        return None

    def end(self) -> None:
        """Position control where the arm is now: it stops giving (the next move's start)."""
        _, raw, _ = self.robot.joint_sample()
        traj = self.robot.execute(np.array([raw, raw]), [0.0, 0.2])
        t_end = time.time() + 3.0
        while not traj.done() and time.time() < t_end:
            self.robot.joint_sample()
            time.sleep(0.01)
        log.info("    %-28s ended: position control %.0f mm from where it presented", self.label,
                 1000 * self.displacement())

    def save(self) -> None:
        if self.trace:
            record.save_arrays("hold", trace=np.array(self.trace, float), peak_m=self.peak)
