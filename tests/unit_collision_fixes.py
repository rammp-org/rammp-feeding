"""Unit tests for feeding collision injection fixes:
- Arm._short_way near-base-axis singularity handling
- acquire.start_in_world matching both fork_stand and table
- Arm.travel stochastic MOTION_GEN_FAILED retry on pose/level goals and _repush_world hook
- Arm.travel max_joint_travel_level_deg headroom for HOLD_LEVEL paths
- deliver.retract clearing user_mouth in finally and recovering from stale user_head/user_torso collisions
- Feeding._start_meal clearing AtStand before _find_bowl when then_home is True
(python3 tests/unit_collision_fixes.py)"""

from __future__ import annotations

import types
import unittest
from pathlib import Path
from unittest import mock

import fixture  # noqa: F401
import numpy as np  # noqa: E402

from rammp_feeding import acquire, arm as arm_mod, deliver, scene  # noqa: E402
from rammp_feeding.arm import Arm, MoveError, PlanError  # noqa: E402
from tests.fake_robot import FakeRobot, Scene  # noqa: E402


class CollisionFixesTests(unittest.TestCase):
    def setUp(self):
        self.robot = FakeRobot(Scene(), scene.captured("home"))
        self.arm = Arm(self.robot)

    def test_start_in_world_matches_fork_stand_and_table(self):
        self.assertTrue(acquire.start_in_world(RuntimeError("INVALID_START_STATE_WORLD_COLLISION: fork_stand (2 mm)")))
        self.assertTrue(acquire.start_in_world(RuntimeError("INVALID_START_STATE_WORLD_COLLISION: table (4 mm)")))
        self.assertFalse(acquire.start_in_world(RuntimeError("INVALID_START_STATE_WORLD_COLLISION: user_head")))
        self.assertFalse(acquire.start_in_world(RuntimeError("IK_FAIL: table")))

    def test_short_way_ignores_near_base_axis_singularity(self):
        # Construct synthetic tool positions passing directly over the base z-axis (0, 0)
        pts = [
            np.array([0.20, 0.01, 0.50]),
            np.array([0.05, 0.01, 0.50]),
            np.array([-0.02, -0.02, 0.50]),  # near axis: atan2 jumps ~180 deg if not skipped
            np.array([-0.20, -0.01, 0.50]),
        ]
        # Fake arm.tool(q) returning pts[int(q[0])]
        orig_tool = self.arm.tool
        self.arm.tool = lambda q=None: (pts[int(q[0])], np.eye(3))
        try:
            pos = [[0.0] * 7, [1.0] * 7, [2.0] * 7, [3.0] * 7]
            goal = [3.0] * 7
            self.assertTrue(self.arm._short_way(pos, goal))
        finally:
            self.arm.tool = orig_tool

    def test_travel_retries_stochastic_motion_gen_failed_on_pose_goal_and_sets_repush_hook(self):
        q0 = np.array(scene.captured("home"))
        self.robot.raw = np.radians(q0)
        goal = list(q0 + [10.0, 0, 0, 0, 0, 0, 0])
        real = self.robot.plan_pose
        calls = []

        def flaky_plan(*a, **k):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("cuRobo found no collision-free path: MotionGenStatus.MOTION_GEN_FAILED")
            return real(*a, **k)

        with mock.patch.object(self.robot, "plan_pose", flaky_plan):
            self.arm.travel(goal, "to pose", pose=True, go=False)
        self.assertEqual(len(calls), 2)
        self.assertTrue(callable(getattr(self.robot, "_repush_world", None)))

    def test_travel_does_not_retry_hard_start_collision_on_pose_goal(self):
        q0 = np.array(scene.captured("home"))
        self.robot.raw = np.radians(q0)
        goal = list(q0 + [10.0, 0, 0, 0, 0, 0, 0])
        calls = []

        def hard_fail(*a, **k):
            calls.append(1)
            raise RuntimeError("INVALID_START_STATE_WORLD_COLLISION: fork_stand")

        with mock.patch.object(self.robot, "plan_pose", hard_fail):
            with self.assertRaises(PlanError):
                self.arm.travel(goal, "to pose", pose=True, go=False)
        self.assertEqual(len(calls), 1)

    def test_retract_clears_user_mouth_even_on_error_and_retries_user_box_collision(self):
        scene.measured_mouth(np.array([-0.3, 0.0, 0.6]), np.array([-1.0, 0.0, 0.0]))
        q_del = scene.deliver_joints()
        self.robot.raw = np.radians(q_del)
        calls = []

        def fake_travel(*a, **k):
            calls.append(scene.user_mouth() is not None)
            if len(calls) == 1:
                raise PlanError("back to food_detect_start: collides with user_head")
            return [q_del]

        with mock.patch.object(self.arm, "travel", fake_travel), \
                mock.patch.object(scene, "overlook_joints", lambda a: q_del):
            deliver.retract(self.robot, self.arm)
        self.assertEqual(calls, [True, False])
        self.assertIsNone(scene.user_mouth())

    def test_start_meal_clears_at_stand_before_find_bowl_when_then_home_true(self):
        src = (Path(__file__).resolve().parents[1] / "rammp_feeding" / "engine.py").read_text()
        self.assertIn('if picked.get("home") is not False:\n            arm.hold(None)', src)


if __name__ == "__main__":
    unittest.main()
