"""The arm driver's own contact stop, known here (ros.contact_watch: rammp_feeding/contact_stop.py), offline, from the
Snorlax 2026-12-08 02:44 record (runs/20261208_024109_meal/bite_07): the fork at the user's mouth after the approach
(the tip 215 mm in front of the delivery look), BITE (1.8 N) felt, then 1.3-1.7 s later /ee_state's force 5.5-6.7 N
and the flange torque -3.4 N.m -- the driver's joint 6 tripped (default 4 N.m), the arm floated and sank (the way back
planned from a tip 88 mm under the mouth's), the way back refused 1.1 s later (1.7 deg from its start) with source
"unknown", the next action's goal rejected (stopped on unexpected contact (joint 6)).
  - Watch: the driver's "Contact detection" key-values as /diagnostics carried them on Snorlax that night (settling:
    not a stop), a latched one (the stop, its joint and residual said), stale, cleared, quieted for the panel's reads
  - the bite: a trip during the wait ends it at once (within a second of the status, not the 5 s settle) with
    ContactStop; nothing planned, nothing run
  - every move: travel refused before anything is planned; the back-off's let-go wait and the force's settle end too
  - the path-start check: latched now, said as the stop; latched in the last 30 s (cleared since), the arm driver's;
    never seen latched, as before (no fault to clear); a goal ended -11, the stop
  - the real wiring: ros.Robot.joint_sample, the first status waited for (an arm latched before the watch began), no
    diagnostic_msgs (logged once, not watched), the engine's one watch for its node's life, _fell_back's re-raise
  - the panel: what happened, Source: arm driver, the joint and its torque, the fork in the gripper and near the user
    (judged at the trip's pose: the sunk arm fails at_user's level test), support the arm, /clear_faults, Put the fork
    back; the engine's code contact_stop, never a retry
(python3 tests/unit_contact_stop.py)"""

from __future__ import annotations

import math
import threading
import time
import unittest

import fixture  # noqa: F401  (the test site: before rammp_feeding is imported)
import numpy as np

from rammp_feeding import contact_stop, scene, ui_text
from rammp_feeding.arm import Arm, MoveError
from rammp_feeding.contact_stop import ContactStop, Watch
from fake_robot import FakeRobot, Scene  # noqa: E402
from unit_force import site  # noqa: E402
from unit_motion import setting  # noqa: E402

# Snorlax 2026-12-08, `ros2 topic echo /diagnostics`, "kinova_gen3_node: Contact detection" (read-only, after the night's
# later stops: its trip record is a later one, on joint 3)
ECHO_SETTLING = {"detection": "enforce", "phase": "settling", "profile": "default",
                 "residual_nm": "[0.00, 0.08, 0.03, -0.02, -0.00, -0.01, -0.01]",
                 "thresholds_nm": "[16.00, 16.00, 12.00, 12.00, 4.00, 4.00, 4.00]", "would_trips": "2",
                 "bad_samples": "0", "last_trip_joint": "3",
                 "last_trip_residual_nm": "[-13.24, 7.28, 12.03, 0.99, 3.97, -1.07, 0.59]",
                 "last_trip_thresholds_nm": "[16.00, 16.00, 12.00, 12.00, 4.00, 4.00, 4.00]",
                 "last_trip_q_rad": "[0.89, -1.48, 2.74, -1.38, -0.97, -1.64, 1.30]",
                 "last_trip_qd_rad_s": "[0.00, -0.00, -0.00, 0.00, -0.00, -0.00, 0.00]"}
NAME = "kinova_gen3_node: Contact detection"


def latched_at(q_deg, j=6, r=-4.3):
    """The status as the driver latches it: joint j (1-based) over its 4 N.m default at the pose q_deg."""
    res = [0.0] * 7
    res[j - 1] = r
    return dict(ECHO_SETTLING, phase="latched", last_trip_joint=str(j),
                last_trip_residual_nm="[%s]" % ", ".join("%.2f" % v for v in res),
                last_trip_q_rad="[%s]" % ", ".join("%.4f" % math.radians(v) for v in q_deg))


class DriverRobot(FakeRobot):
    """FakeRobot with the driver's contact stop as ros.Robot reads it: joint_sample (and joints) raise it."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.contact = Watch(5.0, first_wait_s=0.0)         # (the engine's watch: its first status long arrived)
        self.planned = 0

    def joint_sample(self, wait_s: float = 2.0):
        self.contact.check("the arm")
        return super().joint_sample(wait_s)

    def joints(self):
        self.contact.check("the arm")
        return super().joints()

    def plan_joints(self, *a, **kw):
        self.planned += 1
        return super().plan_joints(*a, **kw)

    def plan_pose(self, *a, **kw):
        self.planned += 1
        return super().plan_pose(*a, **kw)


def at_the_mouth():
    sc = Scene()
    site(sc)
    robot = DriverRobot(sc, scene.captured("deliver"))
    scene.measured_mouth(None)
    return robot, Arm(robot)


class Watching(unittest.TestCase):
    def test_the_drivers_status(self):
        w = Watch(5.0)
        w.update(NAME, ECHO_SETTLING)
        self.assertIsNone(w.latched())                       # (settling after a clear: no stop, its old trip kept)
        w.check()
        w.update("kinova_gen3_node: Arm", {"phase": "latched"})   # (another task's: not this one)
        self.assertIsNone(w.latched())
        w.update(NAME, latched_at([0.0] * 7))
        rec = w.latched()
        self.assertEqual((rec["phase"], rec["joint"]), ("latched", 6))
        with self.assertRaises(ContactStop) as c:
            w.check("the bite")
        e = c.exception
        self.assertNotIsInstance(e, MoveError)               # (no recovery that moves the arm catches it)
        self.assertEqual((e.source, e.error_code), ("arm_driver", "contact_stop"))
        self.assertIn("joint 6, |r| 4.3 N.m over its 4.0 N.m threshold", str(e))
        self.assertIn("NOT holding its position", str(e))
        with w.quiet():
            w.check()                                        # (the panel's reads of where the arm is)
        w.update(NAME, latched_at([0.0] * 7), t=time.time() - 6.0)
        self.assertIsNone(w.latched())                       # (stale: not known)
        w.update(NAME, dict(ECHO_SETTLING, phase="armed"))
        self.assertIsNone(w.latched())                       # (cleared)

    def test_a_diagnostic_array(self):
        class KV:
            def __init__(self, k, v):
                self.key, self.value = k, v

        class St:
            def __init__(self, name, values):
                self.name, self.values = name, [KV(k, v) for k, v in values.items()]

        class Arr:
            status = [St("kinova_gen3_node: Arm", {"fault": "True"}), St(NAME, latched_at([0.0] * 7, j=6))]
        w = Watch(5.0)
        w.on_diagnostics(Arr())
        self.assertEqual(w.latched()["joint"], 6)


class AtTheMouth(unittest.TestCase):
    def test_a_trip_in_the_bite_wait_ends_it_at_once(self):
        """02:44: the bite felt, the trip 1.4 s later: the wait ends within a second of the driver's status, not after
        bite_settle_s, and nothing is planned or run."""
        from rammp_feeding.deliver import take_bite
        robot, arm = at_the_mouth()
        q = arm.q()
        J = robot.kin.jacobian(q)[:3]
        t0 = time.time()
        F = np.array([0.0, 0.0, -6.6])                       # (the night's peak, on the tool from the bite on)
        robot.effort_fn = lambda t: J.T @ F if t - t0 > 0.3 else np.zeros(7)
        trip = {}

        def latch():
            trip["t"] = time.time()
            robot.contact.update(NAME, latched_at(q))
        threading.Timer(1.7, latch).start()                  # (BITE at ~0.35 s; the trip 1.4 s after it)
        with setting({"delivery.bite_settle_s": 5.0, "delivery.bite_source": "joint_torques"}):
            with self.assertRaises(ContactStop) as c:
                take_bite(robot, arm, 25.0)
        self.assertLess(time.time() - trip["t"], 1.0)
        self.assertLess(time.time() - t0, 3.0)
        self.assertIn("the bite", str(c.exception))
        self.assertEqual((robot.planned, robot.moves), (0, []))

    def test_nothing_planned_and_no_wait_goes_on(self):
        from rammp_feeding import force
        robot, arm = at_the_mouth()
        robot.contact.update(NAME, latched_at(arm.q()))
        with self.assertRaises(ContactStop):
            arm.travel(scene.captured("home"), "back to food_detect_start")
        self.assertEqual((robot.planned, robot.moves), (0, []))

        class Guard:                                         # (the back-off's let-go wait: force.wait_clear)
            robot, label = None, "back to the delivery look"

            def force(self):
                return time.time(), np.array([3.0, 0, 0])
        g = Guard()
        g.robot = robot
        t = time.time()
        with self.assertRaises(ContactStop):
            force.wait_clear(g, 1.0, 0.3, 10.0)
        self.assertLess(time.time() - t, 0.5)
        with self.assertRaises(ContactStop):
            force.settled(robot, "the back-off's zero", 0.2, 1.0, 10.0)

    def test_the_path_start_refusal(self):
        """The recorded refusal: 1.7 deg from the path's start. No stop latched: the arm driver's, said why; latched:
        the stop."""
        robot, arm = at_the_mouth()
        q = arm.q()
        path = [q, list(np.asarray(q) + [0, 0, 0, 0, 0, 2.0, 0])]
        robot.raw = np.radians(np.asarray(q) + [0, 0, 0, 0, 0, -1.7, 0])
        with self.assertRaises(MoveError) as c:              # (no stop seen: as before 0.8.56, not the driver's)
            arm.run(path, "back to food_detect_start")
        self.assertEqual(str(c.exception), "back to food_detect_start: the arm is 1.7 deg from the path's start -- not "
                                           "moving")
        self.assertNotEqual(ui_text.source_of("delivery_failed", c.exception, "deliver"), "arm_driver")
        self.assertIn("the arm 1.7 deg off its path's start", ui_text.facts(str(c.exception)))
        robot.contact.update(NAME, latched_at(q))
        with self.assertRaises(ContactStop):                 # (latched now: the stop)
            arm.run(path, "back to food_detect_start")
        robot.contact.update(NAME, dict(ECHO_SETTLING, phase="armed"))
        with self.assertRaises(MoveError) as c:              # (latched in the last 30 s, cleared since: the driver's)
            arm.run(path, "back to food_detect_start")
        self.assertEqual(ui_text.source_of("delivery_failed", c.exception, "deliver"), "arm_driver")
        self.assertIn("contact stop was latched", str(c.exception))
        self.assertEqual(robot.moves, [])

    def test_the_drivers_minus_11_result(self):
        """A goal the driver ended with -11 (its contact stop, the status not yet arrived): ContactStop, not a
        MoveError a recovery would catch."""
        robot, arm = at_the_mouth()
        q = arm.q()
        real = robot.execute

        def execute(*a, **k):
            t = real(*a, **k)
            t.result = lambda: (-11, "CONTACT_STOP")
            return t
        robot.execute = execute
        with self.assertRaises(ContactStop) as c:
            arm.run([q, list(np.asarray(q) + [0, 0, 0, 0, 0, 2.0, 0])], "a small move")
        self.assertIn("the driver ended it: -11 CONTACT_STOP", str(c.exception))


class RealWiring(unittest.TestCase):
    """The wiring itself, not a copy: ros.Robot.joint_sample, the first status's wait, the subscription without
    diagnostic_msgs, the engine's watch for its node's life and _fell_back."""

    def robot(self, contact):
        from rammp_feeding.ros import Robot
        r = object.__new__(Robot)                            # (its state and reads, no rclpy, as tests/unit_test.py)
        r.check, r._lock, r._ee, r._made = (lambda: None), threading.Lock(), None, time.time()
        r._joint = (time.time(), np.zeros(7), np.zeros(7))
        r._joint_stamp = -1.0
        r._subscribe_ee = lambda: None
        if contact is not None:
            r.contact = contact
        return r

    def test_ros_robot_joint_sample_raises_the_latched_stop(self):
        w = Watch(5.0, first_wait_s=0.0)
        r = self.robot(w)
        r._joint = (time.time(), np.zeros(7), np.zeros(7))
        r.joint_sample()
        w.update(NAME, latched_at([0.0] * 7))
        with self.assertRaises(ContactStop):
            r.joint_sample()
        r2 = self.robot(None)                                # (no watch: as 0.8.55)
        r2.joint_sample()

    def test_an_arm_latched_before_the_watch_began_is_known_at_the_first_check(self):
        w = Watch(5.0, first_wait_s=1.5)
        threading.Timer(0.6, lambda: w.update(NAME, latched_at([0.0] * 7))).start()   # (the driver's ~1 Hz status)
        t = time.time()
        with self.assertRaises(ContactStop):
            w.check("the first goal")
        self.assertLess(time.time() - t, 1.2)
        w2 = Watch(5.0, first_wait_s=0.3)                    # (no status at all: on after the wait, as before)
        w2.check()
        w2.check()

    def test_no_diagnostic_msgs_logged_once_and_not_watched(self):
        import sys
        from unittest import mock
        contact_stop._IMPORT_SAID.clear()
        subs = []
        with mock.patch.dict(sys.modules, {"diagnostic_msgs": None, "diagnostic_msgs.msg": None}), \
                self.assertLogs("rammp", "WARNING") as logs:
            self.assertFalse(contact_stop.subscribe(lambda *a: subs.append(a), "/diagnostics", Watch()))
            self.assertFalse(contact_stop.subscribe(lambda *a: subs.append(a), "/diagnostics", Watch()))
        self.assertEqual(len(logs.output), 1)
        self.assertEqual(subs, [])

    def test_the_engine_watches_for_its_nodes_life_and_gives_each_robot_the_same(self):
        import sys
        import types
        from unittest import mock
        import unit_engine  # noqa: F401  (the engine library stubbed)
        from rammp_feeding import engine
        msg = types.ModuleType("diagnostic_msgs.msg")
        msg.DiagnosticArray = type("DiagnosticArray", (), {})
        subs = []
        e = engine.Feeding.__new__(engine.Feeding)
        e.create_subscription = lambda *a: subs.append(a)
        with mock.patch.dict(sys.modules, {"diagnostic_msgs": types.ModuleType("diagnostic_msgs"),
                                           "diagnostic_msgs.msg": msg}):
            e._watch_contact()
        self.assertIsInstance(e._contact, Watch)
        self.assertEqual(subs[0][1], "/diagnostics")
        self.assertEqual(subs[0][2], e._contact.on_diagnostics)
        import inspect
        self.assertIn("contact=", inspect.getsource(engine.Feeding._robot))

    def test_fell_back_reraises_the_stop_without_moving(self):
        import unit_engine  # noqa: F401
        from unittest import mock
        from rammp_feeding import engine
        e = engine.Feeding.__new__(engine.Feeding)
        stop = ContactStop("the plunge", contact_stop.parse(latched_at([0.0] * 7)))
        with mock.patch.object(engine.Feeding, "_back_over_bowl") as back:
            with self.assertRaises(ContactStop) as c:
                e._fell_back("pickup_retry", "level", stop, None, None)
        self.assertIs(c.exception, stop)
        back.assert_not_called()


class ThePanel(unittest.TestCase):
    def test_what_the_screen_says(self):
        import unit_engine  # noqa: F401  (the engine library and its UI stubbed, as there)
        from rammp_feeding.engine import error_code
        robot, arm = at_the_mouth()
        q = arm.q()
        T, R = arm.tool(q)
        Te, Re = arm.tool(scene.deliver_joints())
        q_mouth = arm.ik(T + 0.215 * R[:, 2], R, q) or q      # (in front of the look, as at 02:44)
        robot.contact.update(NAME, latched_at(q_mouth))
        try:
            robot.contact.check("the bite")
        except ContactStop as e:
            err = e
        self.assertEqual(error_code("bite", err), ("contact_stop", False))
        self.assertNotIn("contact_stop", ui_text.BITE_RETRY_CODES)
        with contact_stop.quiet(robot):
            self.assertTrue(contact_stop.near_at_trip(arm, err, True))
            self.assertIsNone(contact_stop.near_at_trip(arm, err, False))
            self.assertIsNone(contact_stop.near_at_trip(arm, MoveError("x"), True))
        text = ui_text.failure("contact_stop", str(err), fork_held=True, near_user=True, stage="bite", error=err)
        lines = text.split("\n")
        self.assertEqual(len(lines), 5)
        self.assertEqual(lines[0], "The arm stopped itself on contact and is NOT holding its position: it can sink "
                                   "slowly.")
        self.assertEqual(lines[1], "Source: arm driver")
        for said in ("During: waiting for the bite.", "can sink slowly", "The arm is near you.",
                     "The fork is still in the gripper."):
            self.assertIn(said, lines[2])
        self.assertIn("joint 6: 4.3 N.m external torque (threshold 4.0 N.m)", lines[3])
        self.assertEqual(lines[4], "Support the arm and the fork, then clear the fault on the arm panel "
                                   "(/clear_faults), then tap Put the fork back.")
        empty = ui_text.failure("contact_stop", str(err), fork_held=False, stage="acquire", error=err)
        self.assertIn("Source: arm driver", empty)
        self.assertIn("/clear_faults", empty.split("\n")[4])


if __name__ == "__main__":
    unittest.main()
