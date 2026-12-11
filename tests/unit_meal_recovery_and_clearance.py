"""Unit tests for 0.8.77 fixes:
1. acquire.travel_clear rising out of INVALID_START_STATE_WORLD_COLLISION (feeding_drink_cup / fork_stand / table)
2. arm.check_path escaping a start tip height slightly below a newly raised tip_floor (<= 35 mm) without dipping lower
3. scene.overlook_joints preserving cached yaw when already at food_detect_start, and acquire.back_over targeting it
4. engine.Feeding._feed_loop delivery/retract failure recovery prompt (Try bite again / Back to bowl / Put fork back)
"""
from __future__ import annotations

import sys
import types
import unittest
from unittest import mock

from fixture import WORK  # noqa: F401,E402  (must precede rammp_feeding imports)
import numpy as np  # noqa: E402


class _Error(Exception):
    def __init__(self, code="", message="", recoverable=False):
        super().__init__(message)
        self.code = self.error_code = code
        self.recoverable = recoverable


for _name, _attrs in (
    ("capability_engine", dict(Action=lambda *a, **k: types.SimpleNamespace(action_id=a[0]),
                               Cancelled=type("Cancelled", (Exception,), {}),
                               CapabilityEngine=object, EngineError=_Error, run=None)),
    ("capability_ui", dict(RunUI=None, cancel_own_run=None)),
    ("rammp_orchestrator_interfaces", {}),
    ("rammp_orchestrator_interfaces.msg", dict(ActionAvailability=None)),
):
    sys.modules.setdefault(_name, types.ModuleType(_name)).__dict__.update(_attrs)

from fake_robot import FakeRobot, Scene  # noqa: E402
from rammp_feeding import acquire, cli, engine, fork, record, scene  # noqa: E402
from rammp_feeding.arm import Arm, MoveError, PlanError  # noqa: E402
from rammp_feeding.config import cfg  # noqa: E402
from unit_test import site  # noqa: E402


class TestMealRecoveryAndClearance(unittest.TestCase):
    def setUp(self):
        self.sc = Scene()
        site(self.sc)
        self.robot = FakeRobot(self.sc, scene.captured("home"))
        self.arm = Arm(self.robot)
        scene._RESOLVED.clear()

    def tearDown(self):
        scene._RESOLVED.clear()

    def test_travel_clear_rises_out_of_drink_cup_start_collision_and_retries(self):
        goal = scene.captured("fork_look")
        calls = []
        err = PlanError("INVALID_START_STATE_WORLD_COLLISION [start collides with feeding_drink_cup (25 mm)]")

        def fake_travel(g, label, **kw):
            calls.append((label, kw))
            if len(calls) == 1:
                raise err
            return [g]

        with mock.patch.object(self.arm, "travel", side_effect=fake_travel), \
                mock.patch.object(acquire, "rise_clear", return_value=0.04) as rc:
            out = acquire.travel_clear(self.arm, goal, "to meal_look", carrying=False)
        self.assertEqual(out, [goal])
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], ("to meal_look", {}))
        rc.assert_called_once()
        self.assertIs(rc.call_args.kwargs["carrying"], False)
        self.assertIn("cup", rc.call_args.kwargs["inside"])

    def test_travel_clear_reraises_non_world_collision_without_rising(self):
        goal = scene.captured("fork_look")
        with mock.patch.object(self.arm, "travel", side_effect=PlanError("IK_FAIL")), \
                mock.patch.object(acquire, "rise_clear") as rc:
            with self.assertRaises(PlanError):
                acquire.travel_clear(self.arm, goal, "to fork_look", carrying=False)
        rc.assert_not_called()

    def test_rise_clear_rises_when_held_has_no_boxes_and_refused_has_mm(self):
        self.arm.hold(fork.AtStand())
        self.robot.raw = np.radians(scene.captured("fork_look"))
        T0, _ = self.arm.tool()
        err = PlanError("INVALID_START_STATE_WORLD_COLLISION [start collides with feeding_drink_cup (0 mm)]")
        up = acquire.rise_clear(self.arm, "up, clear of table obstacle", refused=err,
                                carrying=False, inside=("bowl", "stand", "cup", "table"))
        self.assertGreaterEqual(up, 0.01)
        self.assertGreater(self.arm.tool()[0][2], T0[2] + 0.009)

    def test_check_path_allows_rising_out_of_slightly_raised_floor(self):
        q0 = scene.overlook_joints(self.arm)
        T0, R0 = self.arm.tool(q0)
        q_up = self.arm.ik(T0 + np.array([0.0, 0.0, 0.03]), R0, q0)
        q_dip = self.arm.ik(T0 - np.array([0.0, 0.0, 0.01]), R0, q0)
        self.assertIsNotNone(q_up)
        self.assertIsNotNone(q_dip)
        tip0_z = float((T0 + R0 @ self.arm.tip_tool)[2])

        # Newly raised floor is 15 mm above start tip, goal is 15 mm above floor -> rising path allowed
        fl_raised = lambda x, y: tip0_z + 0.015  # noqa: E731
        lo, hi = self.arm.check_path([q0, q_up], fl_raised)
        self.assertAlmostEqual(lo, tip0_z, places=3)
        self.assertGreater(hi, tip0_z + 0.025)

        # Dipping lower than start_z while rising -> still refused
        with self.assertRaisesRegex(MoveError, "under the floor"):
            self.arm.check_path([q0, q_dip, q_up], fl_raised)

        # Goal still below floor -> still refused
        fl_too_high = lambda x, y: tip0_z + 0.050  # noqa: E731
        with self.assertRaisesRegex(MoveError, "under the floor"):
            self.arm.check_path([q0, q_up], fl_too_high)

        # Start deep (> 35 mm) below floor even if goal is above floor -> still refused
        q_high = self.arm.ik(T0 + np.array([0.0, 0.0, 0.06]), R0, q0)
        self.assertIsNotNone(q_high)
        fl_deep = lambda x, y: tip0_z + 0.045  # noqa: E731
        with self.assertRaisesRegex(MoveError, "under the floor"):
            self.arm.check_path([q0, q_high], fl_deep)

    def test_overlook_joints_keeps_cached_when_at_pose_and_back_over_matches(self):
        q0 = scene.overlook_joints(self.arm)
        self.robot.raw = np.radians(q0)
        # Even if max_step would exceed 90 deg (e.g. a wrapped joint), off_pose == (0, 0) keeps cached joints
        with mock.patch("rammp_feeding.geometry.max_step", return_value=120.0), \
                mock.patch.object(scene, "_adaptive_overlook", side_effect=AssertionError("should not recompute")):
            q1 = scene.overlook_joints(self.arm)
        self.assertEqual(q1, q0)

        # back_over targets arm.tool(overlook_joints(arm)), even when overlook_joints has a rotated yaw
        from rammp_feeding.geometry import rot
        T0, R0 = self.arm.tool(q0)
        q_rot = self.arm.ik(T0, rot("z", 20.0) @ R0, q0)
        self.assertIsNotNone(q_rot)
        q_shift = self.arm.ik(T0 + np.array([0.015, 0.0, 0.01]), R0, q0)
        self.assertIsNotNone(q_shift)
        self.robot.raw = np.radians(q_shift)
        with mock.patch.object(scene, "overlook_joints", return_value=q_rot):
            self.assertTrue(acquire.back_over(self.arm))
            self.assertTrue(scene.is_at_food_detect_start(self.arm))

    def _run_feed_loop_with_error(self, err, taps, over_bowl=True):
        e = engine.Feeding.__new__(engine.Feeding)
        e._meal, e._holding, e._in_meal, e._meal_drink = True, False, False, False
        e._belief, e._prep, e._run_ui = {"ended": None, "food": None}, None, None
        asked = []
        taps_copy = list(taps)

        def ask(message, buttons, timeout_s=60.0, **kw):
            asked.append((kw.get("title", ""), [b["button_id"] for b in buttons]))
            return taps_copy.pop(0) if taps_copy else "finish"

        ui = types.SimpleNamespace(ask=ask, connected=True)
        ctx = types.SimpleNamespace(checkpoint=lambda: None, progress=lambda *a, **k: None)
        feed_calls = []

        def fake_feed(self_, robot, arm, step):
            feed_calls.append(1)
            if len(feed_calls) == 1:
                raise err
            return {"bite_taken": True}

        away_calls = []
        out_calls = []
        with mock.patch.object(engine.Feeding, "_feed", fake_feed), \
                mock.patch.object(engine.Feeding, "_prepare", lambda *a, **k: None), \
                mock.patch.object(engine.Feeding, "_unprepare", lambda *a, **k: None), \
                mock.patch.object(engine.Feeding, "_away_from_user", lambda self_, *a: away_calls.append(1)), \
                mock.patch.object(engine.Feeding, "_out_of_bowl", staticmethod(lambda arm: out_calls.append(1))), \
                mock.patch.object(engine.Feeding, "_back_over_bowl", lambda self_, r, a: over_bowl), \
                mock.patch.object(scene, "is_at_food_detect_start", lambda arm: over_bowl), \
                mock.patch.object(record, "event", lambda *a, **k: None):
            out = e._feed_loop(None, self.arm, ctx, lambda *a: None, ui, first=True)
        return out, asked, away_calls, out_calls, e

    def test_feed_loop_delivery_interrupted_recovery_buttons(self):
        # 1. Try bite again -> retracts away from user, offers Same/New bite, succeeds on retry
        out, asked, away, out_b, e = self._run_feed_loop_with_error(
            MoveError("the arm rejected the trajectory goal"),
            ["feed", "retry_bite", "same", "finish"],
            over_bowl=True,
        )
        self.assertEqual(out["bites"], 1)
        self.assertEqual(len(away), 1)
        self.assertEqual(len(out_b), 1)
        self.assertEqual(asked[1], ("Feeding: interrupted", ["retry_bite", "back_bowl", "back_put_fork"]))

        # 2. Back to bowl when not over bowl -> triggers rescan_bowl=True
        out, asked, away, out_b, e = self._run_feed_loop_with_error(
            MoveError("robot_unavailable"),
            ["feed", "back_bowl"],
            over_bowl=False,
        )
        self.assertTrue(out.get("rescan_bowl"))
        self.assertIs(e._holding, False)

        # 3. Put fork back -> exits feed_loop cleanly so start_meal enters put_back
        out, asked, away, out_b, e = self._run_feed_loop_with_error(
            MoveError("delivery_failed"),
            ["feed", "back_put_fork"],
            over_bowl=False,
        )
        self.assertEqual(out, {"bites": 0})

        # 4. ForkLost -> NEVER offers recovery, re-raises immediately
        with self.assertRaises(fork.ForkLost):
            self._run_feed_loop_with_error(fork.ForkLost("dropped"), ["feed", "retry_bite"])


if __name__ == "__main__":
    unittest.main()
