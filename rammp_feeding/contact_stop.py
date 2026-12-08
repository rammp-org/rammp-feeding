"""The arm driver's own contact stop, known here (ros.contact_watch, on by default).

kinova-gen3-ros2 (2.1+, contact_detection enforce) stops the arm itself when its momentum observer's external torque
on a joint passes that joint's threshold: the arm FLOATS (gravity compensated, limp, a weak spring) and the stop stays
latched until /clear_faults -- every goal refused meanwhile. Nothing in its goal results tells a client that is not
moving at the time. It reports the stop on /diagnostics, task "Contact detection", key "phase" = "latched", with the
trip record: last_trip_joint (1-based), last_trip_residual_nm, last_trip_thresholds_nm, last_trip_q_rad (its
docs/interface.md, "Contact stops"; key-values, not the summary's words).

Snorlax 2026-12-08 02:44: a 5.5-6.7 N bite tripped joint 6 (default threshold 4 N.m) with the fork at the user's mouth.
The engine did not know: it waited out the bite's 5 s settle on a force that meant nothing any more, planned the way
back from an arm that was sinking with the fork's weight (the planned path's highest tip 0.637 against 0.725 at the
mouth: about 9 cm down), refused it 1.1 s later (1.7 deg from its start), and the next action's goal was rejected by
the driver.

Watch keeps the last "Contact detection" status (ros.Robot feeds it from /diagnostics, read-only). check() raises
ContactStop while it reads latched and is fresh (ros.contact_watch_max_age_s): ros.Robot.joint_sample calls it, as it
calls the action's cancel, so every move (before it is planned: Arm.travel reads the joints first; while it runs),
every wait at the user that samples the arm (the bite) and the path-start check end on it; the back-off's force waits
(force.wait_clear, force.settled) call it themselves. The engine never clears it: the team supports the arm and clears
it on the arm panel (/clear_faults), then the fork's put-back.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time

log = logging.getLogger("rammp")

TASK = "Contact detection"                  # the driver's /diagnostics task (its name is prefixed "<node>: ")
CODE = "contact_stop"                       # the action's error code (ui_text.WORDS)


class ContactStop(RuntimeError):
    """The arm driver stopped the arm itself on contact: it floats and is not holding its position. Not a MoveError on
    purpose: nothing that recovers from a refused or stopped move (a retract, the way back over the bowl) may move an
    arm the driver has let go -- every goal would be refused, and the arm is sinking."""
    source = "arm_driver"
    error_code = CODE

    def __init__(self, where: str, trip: dict):
        self.where, self.trip = where, dict(trip)
        super().__init__(words(where, trip))


def _floats(text) -> list[float] | None:
    try:
        return [float(v) for v in str(text).strip().strip("[]").split(",") if v.strip()]
    except ValueError:
        return None


def parse(values: dict) -> dict:
    """The task's key-values (str -> str) -> dict(phase, joint (1-based) or None, residual_nm, thresholds_nm, q_rad)."""
    j = values.get("last_trip_joint")
    try:
        j = int(j) if j is not None else None
    except ValueError:
        j = None
    return dict(phase=str(values.get("phase", "")), joint=j, residual_nm=_floats(values.get("last_trip_residual_nm")),
                thresholds_nm=_floats(values.get("last_trip_thresholds_nm")), q_rad=_floats(values.get("last_trip_q_rad")))


def words(where: str, trip: dict) -> str:
    """The raw message: where it was seen, the joint, its residual against its threshold, what the arm is doing."""
    j, r, th = trip.get("joint"), trip.get("residual_nm"), trip.get("thresholds_nm")
    at = ""
    if j is not None:
        at = " (joint %d" % j
        if r and th and 0 < j <= min(len(r), len(th)):
            at += ", |r| %.1f N.m over its %.1f N.m threshold" % (abs(r[j - 1]), th[j - 1])
        at += ")"
    return ("%s: the arm driver stopped the arm on contact%s -- it floats, NOT holding its position (it can sink "
            "slowly), latched until /clear_faults" % (where, at))


class Watch:
    """The last "Contact detection" status the driver published (update: from /diagnostics' callback)."""

    def __init__(self, max_age_s: float = 5.0, first_wait_s: float = 1.5):
        self.max_age_s = float(max_age_s)       # (the driver's diagnostic_updater publishes every status at 1 Hz,
        self.first_wait_s = float(first_wait_s)  # changed or not: a latched stop is re-said each second)
        self._made = time.time()
        self._lock = threading.Lock()
        self._last: dict | None = None           # parse()'s, with t (arrival, time.time())
        self._quiet = 0
        self._latched_t: float | None = None     # the last latched status's arrival

    def update(self, name: str, values: dict, t: float | None = None) -> None:
        if not str(name).endswith(TASK):
            return
        rec = dict(parse(values), t=time.time() if t is None else float(t))
        with self._lock:
            was = self._last is not None and self._last["phase"] == "latched"
            self._last = rec
            if rec["phase"] == "latched":
                self._latched_t = rec["t"]
        if rec["phase"] == "latched" and not was:
            log.warning("  the arm driver reports a contact stop: %s", words("now", rec))
        elif was and rec["phase"] != "latched":
            log.info("  the arm driver's contact stop is cleared (phase %s)", rec["phase"])

    def on_diagnostics(self, msg) -> None:
        """diagnostic_msgs/DiagnosticArray's callback."""
        for s in msg.status:
            if str(s.name).endswith(TASK):
                self.update(s.name, {kv.key: kv.value for kv in s.values})

    def latched(self) -> dict | None:
        """The trip record while the stop is latched (a status within max_age_s), else None."""
        with self._lock:
            rec = self._last
        if rec is None or rec["phase"] != "latched" or time.time() - rec["t"] > self.max_age_s:
            return None
        return rec

    def latched_within(self, s: float) -> bool:
        """A latched status seen in the last s seconds (latched now, or cleared since)."""
        t = self._latched_t
        return t is not None and time.time() - t <= float(s)

    def first(self) -> None:
        """Within first_wait_s of the watch's start, wait for the driver's first status (about 1 Hz): an arm already
        latched when the watch began is known before anything moves. Nothing seen by then: go on (the driver's
        diagnostics not published -- as before the watch)."""
        while self._last is None and time.time() - self._made < self.first_wait_s:
            time.sleep(0.05)

    def check(self, where: str = "the arm") -> None:
        if self._quiet:
            return
        self.first()
        rec = self.latched()
        if rec is not None:
            raise ContactStop(where, rec)

    @contextlib.contextmanager
    def quiet(self):
        """Reads of the arm that must go on while it is latched (the failure panel's: is the arm at the user)."""
        with self._lock:
            self._quiet += 1
        try:
            yield
        finally:
            with self._lock:
                self._quiet -= 1


_IMPORT_SAID = []


def subscribe(create_subscription, topic: str, watch: Watch) -> bool:
    """watch fed from `topic` (diagnostic_msgs/DiagnosticArray, read only) through create_subscription(type, topic,
    callback, qos). No diagnostic_msgs in the image: logged once, False (no watch: the engine as 0.8.55)."""
    try:
        from diagnostic_msgs.msg import DiagnosticArray
    except ImportError as e:
        if not _IMPORT_SAID:
            _IMPORT_SAID.append(True)
            log.warning("  the arm driver's contact stop not watched: diagnostic_msgs not importable (%s)", e)
        return False
    create_subscription(DiagnosticArray, str(topic), watch.on_diagnostics, 10)
    return True


def watch_of(robot) -> Watch | None:
    return getattr(robot, "contact", None) if isinstance(getattr(robot, "contact", None), Watch) else None


def latched_recently(robot, s: float = 30.0) -> bool:
    """The robot's watch saw the driver's stop latched in the last s seconds (no watch: False)."""
    w = watch_of(robot)
    return w is not None and w.latched_within(s)


def check(robot, where: str = "the arm") -> None:
    """ContactStop where the robot's driver has its contact stop latched (a robot with no Watch: nothing)."""
    w = watch_of(robot)
    if w is not None:
        w.check(where)


@contextlib.contextmanager
def quiet(robot):
    w = watch_of(robot)
    if w is None:
        yield
        return
    with w.quiet():
        yield


def near_at_trip(arm, error, held: bool) -> bool | None:
    """With the fork held, whether the arm was at the user's side of a delivery (deliver.at_user) where the driver's
    stop tripped (its last_trip_q_rad): a floating arm sinks and tilts the fork out of at_user's level test, but it is
    still at the user. None: not a ContactStop, no trip pose, or not readable."""
    if not held or arm is None or not isinstance(error, ContactStop):
        return None
    q = (error.trip or {}).get("q_rad")
    if not q or len(q) != 7:
        return None
    try:
        import math
        from rammp_feeding.deliver import at_user
        return bool(at_user(arm, [math.degrees(v) for v in q]))
    except Exception:  # noqa: BLE001                   (only ever for what a panel says)
        return None
