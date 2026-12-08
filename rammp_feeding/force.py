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
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from rammp_feeding import record
from rammp_feeding.arm import MoveError
from rammp_feeding.config import cfg

log = logging.getLogger("rammp")

# the switches that read /ee_state (sensitive_contact does not: it only calls the driver's thresholds service)
EE_SWITCHES = ("force.stand.use", "force.plunge.use", "delivery.guard_approach", "delivery.guard_back_off",
               "delivery.hold.use", "acquisition.plunge.impedance.use")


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


SETTLE_ZERO = False          # force.moving.settle_zero's default (an older config file without it)
# force.moving.no_settle_labels' default: the guards built in other packages (rammp-drinking) whose zero need not wait,
# by label -- table-side moves only, never one toward or at a person. Feeding's own table-side guards pass settle=False.
NO_SETTLE_LABELS = ("into the handle", "re-seat in the handle", "set the cup down")


class Unsettled(MoveError):
    """zero's refusal for the readings' spread (someone touching the tool, the arm still settling), not for missing or
    stale ones: the one refusal that waiting may cure."""


def zero_wait_s() -> float:
    """force.zero_wait_s: how long a guard's zero waits for readings that spread too much to settle before refusing."""
    return float(cfg.force.get("zero_wait_s", 0.0) or 0.0)


def zero(robot, label: str, wait_s: float | None = None) -> np.ndarray:
    """The wrench now, the arm still: the mean of force.zero_samples fresh readings ([fx fy fz tx ty tz]). MoveError
    (REFUSED, nothing moved) when there are none fresh. Readings that spread more than force.zero_spread_n (someone
    touching the tool, the arm still settling): waited on for up to wait_s (None: force.zero_wait_s) for a window of
    zero_samples' length that spreads no more (settled's rule), then Unsettled (a MoveError, REFUSED) if none did."""
    try:
        return _zero(robot, label)
    except Unsettled as first:
        wait = zero_wait_s() if wait_s is None else float(wait_s)
        if wait <= 0:
            raise
        log.info("    %-28s the force on the tool not steady (%s): waiting up to %.1f s for it to settle", label,
                 str(first).split("REFUSED: ", 1)[-1].split(" -- ")[0], wait)
        F = cfg.force
        try:                                         # (a window as long as the zero's: 50 Hz)
            w = settled(robot, label, 0.02 * int(F.zero_samples), float(F.zero_spread_n), wait)
        except MoveError as e:
            if "did not settle" not in str(e):       # (stale or NaN readings: refused as before)
                raise
            raise Unsettled("%s REFUSED: the force on the tool still varies after %.1f s (at most %.1f N): someone "
                            "touching it, or the arm still moving -- not moving" % (label, wait,
                                                                                   float(F.zero_spread_n))) from e
        log.info("    %-28s settled: zeroed", label)
        return w


def fresh(robot, label: str) -> np.ndarray:
    """The wrench now as zero() takes it, its readings' spread not judged: only that fresh readings come (MoveError,
    REFUSED, else) -- a check before a move whose own guard judges against a moving baseline (the poke)."""
    return _zero(robot, label, spread_check=False)


def _zero(robot, label: str, spread_check: bool = True) -> np.ndarray:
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
    if spread_check and spread > float(F.zero_spread_n):
        raise Unsettled("%s REFUSED: the force on the tool varies %.1f N with the arm still (at most %.1f): "
                           "someone touching it, or the arm still moving -- not moving" % (label, spread,
                                                                                           float(F.zero_spread_n)))
    return W.mean(0)


class ForceGuard:
    """A move's check on the tool's force, from its zero (start(), before the move): stops it when the force passes
    limit_n in any direction, or, given the way the move goes (axis), when the force back against it passes along_n or
    the force across it passes across_n (axis_of(q): the way recomputed at each reading from the joints, for a move
    that turns as it goes -- the approach's fork axis). hit: what was felt ({kind: contact / along / across, force_n [3], along_n,
    across_n, magnitude_n}), None until it trips.
    baseline_s (lo, hi): a moving baseline -- the force judged against its own mean from hi to lo seconds earlier, not
    against the zero: a change, not a level. The estimate's bias moves with the arm's pose (Snorlax: ~0.1 N per mm
    on one free-air descent, 0.008-0.017 N per mm between holds in a bag fit; the cause not settled), so a fixed zero false-trips over a long move; a short lag sees only the drift of its own few mm. The
    present is the mean of the last now_samples readings (Snorlax's script: 3); the first blank_s of the move judge
    nothing (the observer's 25-40 ms lag makes the start of motion a spike: "3.1 N across" in free air at the start).
    None: force.moving.use's (baseline_s, now_samples, blank_s) where that switch is on, else the zero, as before."""

    def __init__(self, robot, label: str, limit_n: float | None = None, axis: Sequence[float] | None = None,
                 along_n: float | None = None, across_n: float | None = None,
                 baseline_s: Sequence[float] | None = None, now_samples: int | None = None,
                 blank_s: float | None = None, axis_of=None, settle: bool | None = None):
        self.robot, self.label = robot, label
        self.settle = settle                          # (start()/settles(): False only for a table-side move)
        self.axis_of = axis_of                        # (q, deg) -> the way the move goes there, where it turns on the way
        MV = cfg.force.get("moving", None) or {}
        if baseline_s is None and bool(MV.get("use", False)):           # (every guard on the moving baseline)
            baseline_s = MV.get("baseline_s")
            now_samples = MV.get("now_samples", 3) if now_samples is None else now_samples
            blank_s = MV.get("blank_s", 0.0) if blank_s is None else blank_s
        self.now_samples = int(now_samples or 1)
        self.blank_s = float(blank_s or 0.0) if baseline_s is not None else 0.0
        self.baseline_s = None if baseline_s is None else (float(baseline_s[0]), float(baseline_s[1]))
        self._hist: list[tuple[float, np.ndarray]] = []
        self._t_move: float | None = None
        self.limit_n, self.along_n, self.across_n = limit_n, along_n, across_n
        a = None if axis is None else np.asarray(axis, float)
        self.axis = None if a is None or np.linalg.norm(a) < 1e-9 else a / np.linalg.norm(a)
        self.base: np.ndarray | None = None
        self.hit: dict | None = None
        self.peak_across = 0.0                        # the most across the way judged (a touch it rode through)
        self.trace: list[list[float]] = []
        self._last, self._over = None, 0
        self._onset = None                            # (arrival, joints) of the first reading of the run over a limit
        self._recent: list[np.ndarray] = []           # force.smooth_samples' window (1, the default: each reading alone)

    def start(self, wait_s: float | None = None) -> "ForceGuard":
        """The zero (zero(): waits up to wait_s, None: force.zero_wait_s, for readings that spread too much: someone
        touching the tool, or the arm still settling). A guard on a moving baseline judges each reading against its
        own recent past, never against the zero (it cancels), so a table-side one may take its zero at once whatever
        the readings' spread (fresh ones still needed): only when its caller says settle=False, or (settle None) its
        label is one of force.moving.no_settle_labels (other packages' table-side guards). Every other guard waits:
        the approach, the hold at the mouth, the back-off and any guard not known to be table-side.
        force.moving.settle_zero true: every guard waits. Snorlax
        12-05..07: 49 zero waits, median 0.2-0.3 s, none refused."""
        if not self.settles():
            self.base = _zero(self.robot, self.label, spread_check=False)
            self.t0 = time.time()
            return self
        self.base = zero(self.robot, self.label, wait_s)
        self.t0 = time.time()
        return self

    def settles(self) -> bool:
        """Whether start() waits for the readings to settle (see there)."""
        MV = cfg.force.get("moving", None) or {}
        if self.baseline_s is None or bool(MV.get("settle_zero", SETTLE_ZERO)):
            return True
        if self.settle is not None:
            return bool(self.settle)
        labels = MV.get("no_settle_labels", None)
        return self.label not in (NO_SETTLE_LABELS if labels is None else tuple(labels))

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
        if self.baseline_s is not None:               # the change from hi..lo seconds ago, not the level from the zero
            lo, hi = self.baseline_s
            self._t_move = self._t_move or ts         # (its first reading in Arm.run's loop: the motion's start)
            if ts - self._t_move < self.blank_s:      # (the start of motion: the observer's lag, a spike -- not judged,
                return None                           # nor kept for the baseline)
            self._hist = [h for h in self._hist if h[0] >= ts - hi] + [(ts, f)]
            ref = [v for t_, v in self._hist if t_ <= ts - lo]
            now = np.mean([v for _, v in self._hist[-self.now_samples:]], axis=0)
            if ref:
                f = now - np.mean(ref, axis=0)
            elif self.blank_s > 0:                    # (after the blank, until lo of history: not judged either)
                return None
        n = int(cfg.force.get("smooth_samples", 1) or 1)
        if n > 1:                                     # the mean of the last n readings judged (noise in motion)
            self._recent = (self._recent + [f])[-n:]
            f = np.mean(self._recent, axis=0)
        if self.axis_of is not None and q is not None:          # the way judged turns with the tool (the approach)
            a = np.asarray(self.axis_of(q), float)
            self.axis = a / max(1e-12, float(np.linalg.norm(a)))
        back, across = self.parts(f)
        self.peak_across = max(self.peak_across, across or 0.0)
        mag = float(np.linalg.norm(f))
        kind = ("across" if self.across_n is not None and across is not None and across > self.across_n else
                "along" if self.along_n is not None and back is not None and back > self.along_n else
                "contact" if self.limit_n is not None and mag > self.limit_n else None)
        if kind and self._over == 0:                  # (where the arm was as the force first passed: touch's datum)
            self._onset = (ts, None if q is None else [float(v) for v in q])
        self._over = self._over + 1 if kind else 0
        if self._over < int(cfg.force.trip_samples):
            return None
        self.hit = dict(kind=kind, force_n=[round(float(v), 2) for v in f], along_n=back, across_n=across,
                        magnitude_n=mag, t_onset=self._onset[0], q_onset=self._onset[1], t_trip=ts,
                        q_trip=None if q is None else [float(v) for v in q])
        record.event("force_stop", label=self.label, felt=self.hit)
        if kind == "contact":
            return "%.1f N on the tool (at most %.1f) -- it met something" % (mag, self.limit_n)
        if kind == "along":
            return "%.1f N back against the way it goes (at most %.1f)" % (back, self.along_n)
        return "%.1f N across the way it goes (at most %.1f)" % (across, self.across_n)

    def save(self) -> None:
        if self.trace:
            hit = self.hit or {}
            record.save_arrays("force_" + "".join(c if c.isalnum() else "_" for c in self.label)[:40],
                               trace=np.array(self.trace, float), base=np.asarray(self.base, float),
                               limits=np.array([np.nan if v is None else float(v) for v in
                                                (self.limit_n, self.along_n, self.across_n)]),
                               axis=np.zeros(3) if self.axis is None else self.axis,   # (rammp kit eval force)
                               t0=self.t0,                       # (absolute: the trace's t is from here, as the arm's)
                               baseline_s=np.array(self.baseline_s or (np.nan, np.nan), float),
                               blank_s=self.blank_s, now_samples=self.now_samples,
                               onset_t=hit.get("t_onset", np.nan), trip_t=hit.get("t_trip", np.nan))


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
    from rammp_feeding import contact_stop
    _, RobotError = _err()
    t_end, since = time.time() + wait_s, None
    while time.time() < t_end:
        contact_stop.check(guard.robot, "%s, waiting to be let go" % guard.label)   # (the driver's stop: at once)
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


def settled(robot, label: str, window_s: float, spread_n: float, timeout_s: float) -> np.ndarray:
    """The wrench once it has settled, the arm still: the mean of the readings of the last window_s, as soon as their
    force spreads at most spread_n (what hangs from the tool still swinging, or sliding: not yet). MoveError when it has
    not settled within timeout_s (the spread at the end said), or the readings are stale (zero's refusal)."""
    from rammp_feeding import contact_stop
    MoveError, RobotError = _err()
    got: list[tuple[float, np.ndarray]] = []
    t_end, last, spread = time.time() + float(timeout_s), None, math.inf
    while True:
        contact_stop.check(robot, "%s, waiting for the force to settle" % label)  # (the driver's stop: at once)
        try:
            t, w = robot.ee_wrench(float(cfg.force.max_age_s))
        except RobotError as e:
            raise MoveError("%s REFUSED: %s" % (label, e))
        if t != last:
            last = t
            got.append((t, np.asarray(w, float)))
            got = [g for g in got if g[0] >= t - float(window_s)]
            if got[-1][0] - got[0][0] >= 0.9 * float(window_s):
                W = np.array([g[1] for g in got])
                spread = float(np.linalg.norm(W[:, :3] - W[:, :3].mean(0), axis=1).max())
                if spread <= float(spread_n):
                    return W.mean(0)
        if time.time() > t_end:
            raise MoveError("%s: the force on the tool did not settle in %.1f s (it still varies %.1f N over %.1f s, at "
                            "most %.1f): what the gripper holds still swinging or sliding" % (
                                label, float(timeout_s), spread, float(window_s), float(spread_n)))
        time.sleep(0.004)


# ------------------------------------------------------------------ touch: a straight move that stops on contact
OBSERVER_DAMPING = 0.05     # the driver's damped inverse, (J J^T + 0.05^2 I)^-1 J tau (kinova-gen3-driver v2.0.0)


def observability(kin, q_deg, direction) -> tuple[float, float]:
    """How well the driver's estimate sees a force along `direction` (base frame) on the tool at joints q:
    (gain: the share of it the estimate reports along it, through the driver's own damped inverse -- near 1, or
    shrunk near a singularity; lever_m: the joint torque a newton along it makes, N.m/N -- under the joints' torque
    noise when small)."""
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    J = kin.jacobian(q_deg, flange_in_tool(kin))
    tau = J[:3].T @ d                                   # (the torques a unit force along d makes at the flange)
    est = np.linalg.solve(J @ J.T + OBSERVER_DAMPING ** 2 * np.eye(6), J @ tau)
    return float(est[:3] @ d), float(np.linalg.norm(tau))


@dataclass
class Touch:
    """Where a touch met something: at the onset (the first reading over its limit: the datum) and where it stopped."""
    tip_at: np.ndarray              # what the gripper holds, its tip (Arm.tip), at the onset
    tool_at: np.ndarray             # the tool frame's origin at the onset
    stop_tool: np.ndarray           # ... where the arm stopped
    q_onset: list
    q_stop: list
    travelled_m: float              # from the start to the onset, along the way
    overtravel_m: float             # from the onset to the stop, along the way
    latency_s: float                # the onset reading's arrival to the arm stopped (the observer's own lag not in it)
    force_n: list                   # the force from the zero at the trip
    kind: str                       # along (met), across; torque: the joint-torque guard stopped it first (a contact)


def touch(arm, direction, max_travel_m: float, label: str, *, mps: float | None = None,
          along_n: float | None = None, across_n: float | None = None, min_travel_m: float = 0.0,
          back_off_m: float = 0.0, inside=(), carrying: bool = False, torque_limit: float | None = None,
          impedance: str | None = None, baseline_s=None) -> Touch | None:
    """A straight move of the tool, its orientation kept, along `direction` (base frame) for at most max_travel_m at mps
    (force.touch.mps), that stops when the force back against the way passes along_n (force.touch.along_n) -- the
    contact -- against the force a moment before (force.touch.baseline_s: the estimate drifts with pose; null: from a
    zero taken here, the arm still, with whatever it holds) (ForceGuard). Returns where the force
    first passed (Touch: the datum, the reading's lag aside), then backs off back_off_m from there, back the way it came
    (never further than its start). None: nothing met within max_travel_m (the arm is there). MoveError: refused before
    moving where the estimate sees a force along the way poorly (observability: under force.touch.min_gain or
    min_lever_m, at the start or the end), or stopped by a force across the way past across_n (jammed, against a wall),
    or by contact before min_travel_m (met something early: not what it was meant to meet) -- backed off back_off_m
    first in both; or by anything else Arm.run stops on (the tilt; the e-stop). The joint-torque guard (torque_limit,
    force.touch's own by default; Arm.run checks it before the force) stopping it first is a contact too: kind torque,
    its onset the force's first reading over along_n if one came, else where the arm stopped. baseline_s: (lo, hi) in
    place of force.touch.baseline_s (a contact that builds more slowly than hi; its drift grows with it)."""
    MoveError, _ = _err()
    TC = cfg.force.touch
    # (min_travel_m past max_travel_m: any contact is early -- a pass-through meant to meet nothing, as the fork's fast
    # leg into the opening; its record says so, and kit eval touch passes its "nothing met" and fails a contact)
    expect = "nothing" if float(min_travel_m) > float(max_travel_m) else "contact"
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    mps = float(TC.mps if mps is None else mps)
    along_n = float(TC.along_n if along_n is None else along_n)
    q0 = arm.q()
    T0, R0 = arm.tool(q0)
    end = T0 + d * float(max_travel_m)
    for where, q in (("here", q0), ("at its end", arm.ik(end, R0, q0))):
        if q is None:
            continue
        gain, lever = observability(arm.kin, q, d)
        if gain < float(TC.min_gain) or lever < float(TC.min_lever_m):
            raise MoveError("%s REFUSED: the arm's force estimate sees a force along the way poorly %s (gain %.2f, at "
                            "least %.2f; %.2f N.m per N, at least %.2f: near a singularity) -- not moving" % (
                                label, where, gain, float(TC.min_gain), lever, float(TC.min_lever_m)))
    across_n = TC.get("across_n", None) if across_n is None else across_n
    g = ForceGuard(arm.robot, label, axis=d, along_n=along_n, across_n=across_n,
                   baseline_s=TC.get("baseline_s", None) if baseline_s is None else baseline_s,
                   now_samples=TC.get("now_samples", None), blank_s=TC.get("blank_s", None),
                   settle=False).start()                           # (table-side: the table, the holder's floor)
    try:
        arm.straight(end, R0, mps, label, inside=inside, carrying=carrying, impedance=impedance, check=g,
                     torque_limit=float(TC.torque_limit_nm if torque_limit is None else torque_limit))
    except MoveError as e:
        if g.hit is None:
            if "torque stepped" not in str(e):
                raise
            on = g._onset if g._over > 0 else None          # (the force on its way over: its first reading)
            last = g.trace[-1][1:4] if g.trace else [math.nan] * 3
            g.hit = dict(kind="torque", force_n=[round(float(v), 2) for v in last], along_n=None, across_n=None,
                         t_onset=on[0] if on else time.time(), q_onset=on[1] if on else None)
            log.info("    %-28s the joint-torque guard stopped it before the force did: a contact (%s)", label, e)
        t_stop = time.time()
        q_stop = arm.q()
        q_on = g.hit.get("q_onset") or q_stop
        T_on, T_st = arm.tool(q_on)[0], arm.tool(q_stop)[0]
        t = Touch(arm.tip(q_on), T_on, T_st, list(q_on), list(q_stop), float((T_on - T0) @ d),
                  float((T_st - T_on) @ d), t_stop - float(g.hit["t_onset"]), list(g.hit["force_n"]), g.hit["kind"])
        record.event("touch", label=label, met=t.kind, tip_at=t.tip_at, tool_at=t.tool_at, stop_tool=t.stop_tool,
                     travelled_m=t.travelled_m, overtravel_m=t.overtravel_m, latency_s=t.latency_s, force_n=t.force_n,
                     expect=expect, min_travel_m=float(min_travel_m))
        if t.kind == "across":                         # (not a contact: never said as "met")
            log.info("    %-28s a side force %.0f mm along: %.1f N across it (at most %.1f), not a contact along the "
                     "way; stopped %.1f mm further, %.0f ms after", label, 1000 * t.travelled_m, g.hit["across_n"],
                     float(across_n), 1000 * t.overtravel_m, 1000 * t.latency_s)
        else:
            log.info("    %-28s met %.0f mm along (%s), stopped %.1f mm further, %.0f ms after", label,
                     1000 * t.travelled_m, "the joint torques" if t.kind == "torque" else
                     "%.1f N back against the way" % g.hit["along_n"], 1000 * t.overtravel_m, 1000 * t.latency_s)
        bad = ("%.1f N across the way it goes (at most %.1f): a side force, not a contact -- jammed, against a wall, or "
               "the force estimate drifting sideways" % (g.hit["across_n"], across_n)
               if t.kind == "across" else
               "met something %.0f mm along, before %.0f mm: not what it was meant to meet" % (
                   1000 * t.travelled_m, 1000 * float(min_travel_m)) if t.travelled_m < float(min_travel_m) else None)
        back = min(float(back_off_m), max(0.0, t.travelled_m))
        if back > 0:
            arm.straight(T_on - d * back, R0, mps, label + " back off", inside=inside, carrying=carrying,
                         torque_stop=False)
        if bad:
            raise MoveError("%s STOPPED: %s%s" % (label, bad, " -- backed off %.0f mm" % (1000 * back) if back else ""))
        return t
    finally:
        g.save()
    record.event("touch", label=label, met=None, travelled_m=float(max_travel_m), expect=expect)
    log.info("    %-28s nothing met in %.0f mm", label, 1000 * float(max_travel_m))
    return None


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
