"""Behavioral unit tests for feeding collision injection fixes:
- acquire.start_in_world matching both fork_stand and table
- Arm._short_way skipping near-base-axis (<0.10 m) atan2 singularities (fails on main's pos[::4] implementation)
- Arm.travel passing goal=goal to Held.push_world without hiding inner TypeErrors, and exposing robot._repush_world
- Arm.travel max_joint_travel_level_deg headroom for HOLD_LEVEL carries (and respecting lower site overrides)
- Feeding._start_meal clearing AtStand before _find_bowl when picked["home"] is not False
(python3 tests/unit_collision_fixes.py)"""

from __future__ import annotations

import math
import sys
import types
import unittest
from unittest import mock

import fixture  # noqa: F401
import numpy as np  # noqa: E402

from rammp_feeding import acquire, arm as arm_mod, config, deliver, scene  # noqa: E402
from rammp_feeding.arm import Arm, Held, MoveError, PlanError  # noqa: E402
from rammp_feeding.config import cfg  # noqa: E402
from tests.fake_robot import FakeRobot, Scene  # noqa: E402


class CollisionFixesTests(unittest.TestCase):
    def setUp(self):
        self.robot = FakeRobot(Scene(), scene.captured("home"))
        self.arm = Arm(self.robot)

    def test_start_in_world_matches_fork_stand_and_table(self):
        self.assertTrue(acquire.start_in_world(RuntimeError("INVALID_START_STATE_WORLD_COLLISION: fork_stand (2 mm)")))
        self.assertTrue(acquire.start_in_world(RuntimeError(
            "INVALID_START_STATE_WORLD_COLLISION: [start collides with feeding_table (4 mm)]")))
        self.assertTrue(acquire.start_in_world(RuntimeError(
            "INVALID_START_STATE_WORLD_COLLISION: [start collides with seat/armrest (1 mm), fork_stand (2 mm)]")))
        self.assertFalse(acquire.start_in_world(RuntimeError("INVALID_START_STATE_WORLD_COLLISION: user_head")))
        self.assertFalse(acquire.start_in_world(RuntimeError(   # (a table named outside the boxes hit: no rise)
            "INVALID_START_STATE_WORLD_COLLISION: [start collides with seat/armrest (3 mm)] near the table")))
        self.assertFalse(acquire.start_in_world(RuntimeError("INVALID_START_STATE_WORLD_COLLISION: table (4 mm)")))
        self.assertFalse(acquire.start_in_world(RuntimeError("IK_FAIL: table")))

    def test_short_way_ignores_near_base_axis_singularity(self):
        """A path curving from +x to -x through a near-origin point (-0.01, -0.02) at index 4 flips atan2 the wrong
        way under main's pos[::4] sampling (wrapping ~360 deg), while skipping points within 0.10 m of the base axis
        recognizes the short way."""
        # Start at (+0.30, +0.05) (bearing +9.5 deg), goal at (+0.30, -0.05) (bearing -9.5 deg; short = -19 deg).
        # Waypoints pass near origin on the -x side: index 4 sits at (-0.02, -0.01) -> bearing -153 deg!
        # Main's pos[::4] takes [+9.5, -153, +153, -9.5] -> unwrapped delta ~ -379 deg -> REJECTED on main!
        pts = [
            np.array([0.30, 0.05, 0.50]),   # 0: +9.5 deg (r=0.30)
            np.array([0.22, 0.04, 0.50]),   # 1
            np.array([0.14, 0.03, 0.50]),   # 2
            np.array([0.06, 0.02, 0.50]),   # 3 (near axis)
            np.array([-0.02, -0.01, 0.50]), # 4 (near axis, -153 deg -> main's pos[::4] hits this!)
            np.array([-0.03, 0.01, 0.50]),  # 5 (near axis)
            np.array([0.05, -0.02, 0.50]),  # 6 (near axis)
            np.array([0.15, -0.03, 0.50]),  # 7
            np.array([-0.02, 0.01, 0.50]),  # 8 (near axis, +153 deg -> main's pos[::4] hits this!)
            np.array([0.22, -0.04, 0.50]),  # 9
            np.array([0.30, -0.05, 0.50]),  # 10: -9.5 deg (r=0.30)
        ]
        orig_tool = self.arm.tool
        self.arm.tool = lambda q=None: (pts[int(round(q[0]))], np.eye(3))
        try:
            pos = [[float(i)] + [0.0] * 6 for i in range(len(pts))]
            goal = pos[-1]
            # Confirm main's old algorithm rejects this exact path
            old_b = [math.atan2(pts[int(p[0])][1], pts[int(p[0])][0]) for p in pos[::4]] + [math.atan2(pts[-1][1], pts[-1][0])]
            old_a = np.unwrap(old_b)
            old_short = (old_b[-1] - old_b[0] + math.pi) % (2 * math.pi) - math.pi
            self.assertGreater(abs(old_a[-1] - old_a[0] - old_short),
                               math.radians(float(arm_mod.M.free_space.short_way_slack_deg)))
            # Fixed _short_way accepts it
            self.assertTrue(self.arm._short_way(pos, goal))
        finally:
            self.arm.tool = orig_tool

    def test_travel_passes_goal_to_push_world_sets_repush_and_does_not_hide_typeerror(self):
        seen_goals = []

        class GoalHeld(Held):
            max_tilt_deg = 180.0

            def push_world(self, robot, goal=None):
                seen_goals.append(goal)

        q0 = np.array(scene.captured("home"))
        self.robot.raw = np.radians(q0)
        goal = list(q0 + [10.0, 0, 0, 0, 0, 0, 0])
        self.arm.hold(GoalHeld())
        repush_during_plan = []
        orig_plan = self.arm._plan

        def spy_plan(*a, **k):
            fn = getattr(self.robot, "_repush_world", None)
            repush_during_plan.append(callable(fn))
            if callable(fn):
                fn()
            return orig_plan(*a, **k)

        with mock.patch.object(self.arm, "_plan", side_effect=spy_plan):
            self.arm.travel(goal, "to pose", pose=True, go=False)
        self.assertEqual(repush_during_plan, [True])
        self.assertEqual(len(seen_goals), 2)
        self.assertEqual(seen_goals[0], goal)
        self.assertEqual(seen_goals[1], goal)
        # Cleared in finally once planning ends so a stale closure is never reused
        self.assertFalse(hasattr(self.robot, "_repush_world"))

        # An internal TypeError inside push_world(robot, goal=None) MUST propagate, never be swallowed
        class BuggyHeld(Held):
            max_tilt_deg = 180.0

            def push_world(self, robot, goal=None):
                raise TypeError("real bug inside push_world")

        self.arm.hold(BuggyHeld())
        with self.assertRaisesRegex(TypeError, "real bug inside push_world"):
            self.arm.travel(goal, "to pose", pose=True, go=False)
        self.assertFalse(hasattr(self.robot, "_repush_world"))

    def test_travel_uses_max_joint_travel_level_deg_and_respects_site_override(self):
        class FreeHeld(Held):
            max_tilt_deg = 180.0

            def push_world(self, robot, goal=None):
                pass

        q0 = np.array(scene.captured("home"))
        self.robot.raw = np.radians(q0)
        goal = list(q0 + [15.0, 0, 0, 0, 0, 0, 0])
        # Build a synthetic path where joint 7 turns +110 deg then -110 deg (total sweep = 220 deg: >200, <=240)
        mid = q0.copy()
        mid[6] += 110.0
        pos = np.vstack([
            np.linspace(q0, mid, 6),
            np.linspace(mid, np.asarray(goal), 6)[1:],
        ])
        times = np.linspace(0.0, 2.0, len(pos))
        self.arm.hold(FreeHeld())

        with mock.patch.object(self.arm, "_plan", return_value=(pos.copy(), times.copy())):
            # Default feeding config keeps 200 deg for both non-level and level moves
            with self.assertRaisesRegex(PlanError, "turns joint 7 220 deg in all \\(at most 200\\)"):
                self.arm.travel(goal, "non-level", level=False, go=False)
            with self.assertRaisesRegex(PlanError, "turns joint 7 220 deg in all \\(at most 200\\)"):
                self.arm.travel(goal, "level-default", level=True, go=False)
            # Setting max_joint_travel_level_deg (e.g. drinking's 240 deg) allows level carries up to that cap,
            # while a lower site override (180 deg) is respected and never overridden by a hardcoded floor
            fs = cfg.motion.free_space
            had = "max_joint_travel_level_deg" in fs
            old = fs.get("max_joint_travel_level_deg", None)
            try:
                config._set(cfg, "motion.free_space.max_joint_travel_level_deg", 240.0)
                self.arm.travel(goal, "level-carry", level=True, go=False)
                config._set(cfg, "motion.free_space.max_joint_travel_level_deg", 180.0)
                with self.assertRaisesRegex(PlanError, "turns joint 7 220 deg in all \\(at most 180\\)"):
                    self.arm.travel(goal, "level-tight", level=True, go=False)
            finally:
                if had:
                    config._set(cfg, "motion.free_space.max_joint_travel_level_deg", old)
                else:
                    fs.pop("max_joint_travel_level_deg", None)

    def test_start_collision_strips_prefix_and_rise_clear_rises_for_fork_stand_and_table(self):
        # Default feeding_ prefix stripped
        self.assertEqual(
            arm_mod.start_collision(
                "INVALID_START_STATE_WORLD_COLLISION: [start collides with feeding_fork_stand (0 mm)]"),
            [("fork_stand", 0.0)],
        )
        self.assertEqual(
            arm_mod.start_collision(
                "INVALID_START_STATE_WORLD_COLLISION: [start collides with feeding_table (5 mm)]"),
            [("table", 5.0)],
        )
        # Custom prefix (e.g. drinking_) stripped too
        old_prefix = cfg.planner.update_scene.prefix
        try:
            config._set(cfg, "planner.update_scene.prefix", "drinking_")
            self.assertEqual(
                arm_mod.start_collision(
                    "INVALID_START_STATE_WORLD_COLLISION: [start collides with drinking_fork_stand (0 mm)]"),
                [("fork_stand", 0.0)],
            )
        finally:
            config._set(cfg, "planner.update_scene.prefix", old_prefix)

        # rise_clear rises even when arm.planner_gap says clear, for update_scene's feeding_fork_stand (0 mm)
        rises = []
        T0, R0 = self.arm.tool()
        cur_z = [float(T0[2])]

        def fake_tool(q=None):
            t = T0.copy()
            t[2] = cur_z[0]
            return t, R0

        def fake_straight(T, R, mps, label, **kw):
            dz = float(T[2]) - cur_z[0]
            rises.append(dz)
            cur_z[0] = float(T[2])

        with mock.patch.object(self.arm, "planner_gap", return_value=(0.05, "wrist", "fork_stand")), \
             mock.patch.object(self.arm, "tool", side_effect=fake_tool), \
             mock.patch.object(self.arm, "straight", side_effect=fake_straight):
            up = acquire.rise_clear(
                self.arm,
                refused=PlanError("INVALID_START_STATE_WORLD_COLLISION: [start collides with feeding_fork_stand (0 mm)]"),
            )
        self.assertGreaterEqual(up, acquire.planner_margin() - 1e-6)
        self.assertGreater(len(rises), 0)

        # deliver.swing with feeding_table (5 mm) rises by at least 5 mm + planner_margin() and retries cleanly
        rises.clear()
        cur_z[0] = float(T0[2])
        calls = [0]

        def fake_swing(a):
            calls[0] += 1
            if calls[0] == 1:
                raise PlanError("INVALID_START_STATE_WORLD_COLLISION: [start collides with feeding_table (5 mm)]")

        with mock.patch.object(deliver, "_swing", side_effect=fake_swing), \
             mock.patch.object(self.arm, "planner_gap", return_value=(0.05, "wrist", "fork_stand")), \
             mock.patch.object(self.arm, "tool", side_effect=fake_tool), \
             mock.patch.object(self.arm, "straight", side_effect=fake_straight):
            deliver.swing(self.arm)
        self.assertEqual(calls[0], 2)
        self.assertGreaterEqual(sum(rises), 0.005 + acquire.planner_margin() - 1e-6)

    def test_start_meal_clears_at_stand_before_find_bowl_when_then_home_true(self):
        """Behaviorally run Feeding._start_meal: when _fork leaves arm.held = AtStand and returns home=True,
        arm.held must be cleared to None before _find_bowl runs (restoring full meal world)."""
        stubs = {
            "capability_engine": types.SimpleNamespace(
                Action=lambda *a, **k: types.SimpleNamespace(action_id=a[0], label=a[1]),
                Cancelled=Exception, CapabilityEngine=object, EngineError=Exception, run=None),
            "capability_ui": types.SimpleNamespace(RunUI=object, cancel_own_run=None),
            "rammp_orchestrator_interfaces": types.ModuleType("rammp_orchestrator_interfaces"),
            "rammp_orchestrator_interfaces.msg": types.SimpleNamespace(ActionAvailability=None),
            "std_msgs": types.ModuleType("std_msgs"),
            "std_msgs.msg": types.SimpleNamespace(Empty=None),
        }
        saved = {k: sys.modules.get(k) for k in [*stubs, "rammp_feeding.engine"]}
        sys.modules.update(stubs)
        sys.modules.pop("rammp_feeding.engine", None)
        try:
            from rammp_feeding import engine, sensing
            f = engine.Feeding.__new__(engine.Feeding)
            f._fork_id = "fork_1"
            sentinel_stand = Held()
            seen_held = []

            def fake_fork(robot, arm, action_id, ctx, step):
                if action_id == "pick_up_fork":
                    arm.hold(sentinel_stand)
                    return {"holding": True, "home": True}
                return {"put_down": True}

            def fake_find_bowl(robot, arm, step, pct, over=False, seen=None):
                seen_held.append(arm.held)
                return {"bowl_xy": [0.5, 0.0]}

            f._reach_before_pick = lambda *a, **k: None
            f._fork = fake_fork
            f._sync_fork = lambda *a, **k: None
            f._find_bowl = fake_find_bowl
            f._feed_loop = lambda *a, **k: {"bites": 1}
            f._away_from_user = lambda *a, **k: None

            with mock.patch.object(sensing, "warm_face", lambda: None):
                out = f._start_meal(self.robot, self.arm, types.SimpleNamespace(), lambda *a, **k: None, None)
            self.assertEqual(seen_held, [None])
            self.assertEqual(out["bites"], 1)
        finally:
            for k, v in saved.items():
                sys.modules.pop(k, None) if v is None else sys.modules.__setitem__(k, v)


if __name__ == "__main__":
    unittest.main()
