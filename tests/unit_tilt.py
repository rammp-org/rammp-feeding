"""The look at the food tilted (workspace.overlook_tilt_deg), offline, on Snorlax's arm model (RAMMP_TEST_SITE=snorlax)
with 2026-12-06's layout: the table 0.168, the bowl at (0.558, -0.171) (rim radius 0.055, top 56 mm over the table), the
overlook captured as pose A (that day's), the camera 0.35 m from the bowl's centre.
  - overlook_tilt_deg 0: food_detect_start, its joints (continuous IK from the captured overlook), perceive's goal (the
    level slide) and the rise's height exactly as before (the code before this change, inline here)
  - 25: the wrist camera's axis 25 deg off vertical through the bowl's centre on the table, the camera 0.35 m from it,
    the tines over our tip floor, every joint the planner's margin from its limit; "at" food_detect_start there
  - OVER from there turns the fork back to straight down and slides it over the piece in one straight move (acquire.over
    on the fake arm), the tip never under our tip floor on the way (its check_world); then the plunge as before
  - the chain (reach.chain) goes there tilted; the look kept in the captured overlook's arm family
    (workspace.overlook_keep_shape) leaves the stab in the arm shape it had
(RAMMP_TEST_SITE=snorlax python3 tests/unit_tilt.py)"""

from __future__ import annotations

import json
import math
import os
import time
import unittest
from unittest import mock

assert os.environ.get("RAMMP_TEST_SITE") == "snorlax", "RAMMP_TEST_SITE=snorlax python3 tests/unit_tilt.py"
import fixture  # noqa: F401,E402  (the test site: before rammp_feeding is imported)
import numpy as np  # noqa: E402

from fake_robot import FakeRobot, Scene  # noqa: E402
from rammp_feeding import acquire, reach, scene  # noqa: E402
from rammp_feeding.arm import Arm  # noqa: E402
from rammp_feeding.config import cfg, state_dir  # noqa: E402
from rammp_feeding.geometry import densify  # noqa: E402
from unit_motion import setting  # noqa: E402

BOWL = (0.558, -0.171)
TABLE, RIM_R, RIM_H = 0.168, 0.055, 0.056
A = [60.0, 2.587, -179.87, -53.151, -26.87, -106.363, -161.678]       # 2026-12-06's captured overlook
TIP = [0.0087, 0.0014, 0.1211]
DAY = {"workspace.table_height_m": TABLE, "bowl.floor_above_table_m": 0.01, "utensil.punch_floor_margin_m": 0.004,
       "bowl.rim_radius_m": RIM_R, "bowl.height_m": RIM_H, "workspace.overlook_camera_height_m": 0.35}


def read_at(xy):
    (state_dir() / "scene_state.json").write_text(json.dumps(dict(
        bowl_xy=list(xy), table_z=TABLE, bowl_top_z=TABLE + RIM_H, rim_radius_m=RIM_R, t=time.time(), source="site",
        refined_by="the wrist camera")))


def an_arm():
    robot = FakeRobot(Scene(table_z=TABLE, bowl_xy=BOWL, bowl_radius=RIM_R, rim_height=RIM_H, piece_xy=BOWL), A)
    arm = Arm(robot)
    arm.tip_tool = np.asarray(TIP, float)
    return robot, arm


def captured_a():
    real = scene.captured
    return mock.patch.object(scene, "captured", lambda name: list(A) if name == "overlook" else real(name))


def old_goal(arm, bowl_xy=None):
    """scene.overlook_goal before overlook_tilt_deg (0.8.23), verbatim but for its error."""
    _, R = arm.tool(scene.captured("overlook"))
    ws = scene.workspace()
    h = float(cfg.workspace.overlook_camera_height_m)
    cam, a = R @ scene.cam_in_tool(), R @ scene.cam_rot()[:, 2]
    off = cam[:2] + a[:2] * h / -a[2]
    bx, by = ws["bowl_xy"] if bowl_xy is None else (float(bowl_xy[0]), float(bowl_xy[1]))
    return np.array([bx - off[0], by - off[1], ws["table_z"] + h - cam[2]]), R


def old_joints(arm, bowl_xy=None):
    T1, R = old_goal(arm, bowl_xy)
    seed = scene.captured("overlook")
    T0, _ = arm.tool(seed)
    n = max(4, int(math.ceil(np.linalg.norm(T1 - T0) / 0.015)))
    path, why = arm.homotopy(seed, lambda s: (T0 + (T1 - T0) * s, R), n)
    return path[-1]


class Tilt(unittest.TestCase):
    def setUp(self):
        for ctx in (setting(DAY), captured_a()):
            ctx.__enter__()
            self.addCleanup(ctx.__exit__, None, None, None)
        scene._RESOLVED.clear()
        scene._SEARCHED.clear()
        read_at(BOWL)

    def test_zero_tilt_is_as_before(self):
        robot, arm = an_arm()
        with setting({"workspace.overlook_tilt_deg": 0.0}):
            T, R = scene.overlook_goal(arm)
            T0, R0 = old_goal(arm)
            np.testing.assert_array_equal(T, T0)
            np.testing.assert_array_equal(R, R0)
            q = scene.overlook_joints(arm)
            self.assertEqual(q, list(old_joints(arm)))
            self.assertEqual(scene.rise_top(arm), float(T0[2]))
            xy = (BOWL[0] + 0.02, BOWL[1] - 0.01)
            tip, Tq = arm.tip(q), arm.tool(q)[0]
            self.assertEqual(scene.target_goal(arm, q, xy),
                             {"tool_goal": [float(Tq[0] + xy[0] - tip[0]), float(Tq[1] + xy[1] - tip[1]), float(Tq[2])]})

    def test_tilted_look(self):
        robot, arm = an_arm()
        with setting({"workspace.overlook_tilt_deg": 25.0}):
            q = scene.overlook_joints(arm)
            o, Rc = scene.camera_pose(arm, q)
            ax = Rc[:, 2]
            self.assertAlmostEqual(math.degrees(math.acos(-ax[2])), 25.0, delta=0.5)
            aim = np.array([*BOWL, TABLE])
            d = aim - o
            self.assertAlmostEqual(float(np.linalg.norm(d)), 0.35, delta=0.002)
            self.assertLess(float(np.linalg.norm(np.cross(d, ax))), 0.002)          # the bowl's centre on the axis
            need = math.degrees(float(cfg.planner.joint_limit_margin_rad))
            self.assertGreaterEqual(arm.margin(q), need)
            tip = arm.tip(q)
            self.assertGreater(tip[2], scene.tip_floor(tip[0], tip[1]))
            scene.at_food_detect_start(arm, q)
            self.assertTrue(scene.is_at_food_detect_start(arm, q))
            found = scene.overlook_search(arm)
            self.assertIn(found["azimuth_deg"], [float(v) for v in range(0, 360, 30)])
            self.assertEqual(scene.overlook_goal(arm)[0].tolist(), arm.tool(q)[0].tolist())

    def test_over_turns_back_to_straight_down(self):
        robot, arm = an_arm()
        with setting({"workspace.overlook_tilt_deg": 25.0}):
            q = scene.overlook_joints(arm)
            robot.raw = np.radians(q)
            xy = (BOWL[0] + 0.02, BOWL[1] + 0.015)
            tgt = dict(scene.target_goal(arm, q, xy))
            self.assertIn("tool_goal_rot", tgt)
            acquire.over(arm, tgt)
            T, R = arm.tool()
            _, Rv = scene.vertical_goal(arm)
            self.assertLess(arm.tilt(R), 1.0)                                          # straight down
            self.assertLess(math.degrees(float(np.linalg.norm(
                __import__("rammp_feeding.geometry", fromlist=["rot_log"]).rot_log(Rv @ R.T)))), 0.5)
            tip = arm.tip()
            self.assertLess(math.hypot(tip[0] - xy[0], tip[1] - xy[1]), 0.002)
            self.assertAlmostEqual(float(T[2]), scene.rise_top(arm), delta=0.002)

    def test_chain_goes_tilted_and_keeps_the_stab_in_its_arm_shape(self):
        robot, arm = an_arm()
        with setting({"workspace.overlook_tilt_deg": 25.0}):
            self.assertIsNone(reach.chain(arm, BOWL))
            q = scene.overlook_joints(arm)
            self.assertTrue(all(np.sign(q[j]) == np.sign(A[j]) for j in (3, 5)), q)
        with setting({"workspace.overlook_tilt_deg": 25.0, "workspace.overlook_keep_shape": False}):
            scene._SEARCHED.clear()
            self.assertGreaterEqual(scene.overlook_search(arm)["chain_margin_deg"], 2.0)

    def test_the_move_to_over_keeps_the_tip_over_the_floor(self):
        robot, arm = an_arm()
        with setting({"workspace.overlook_tilt_deg": 25.0}):
            q = scene.overlook_joints(arm)
            tg = scene.target_goal(arm, q, BOWL)
            path, why, _ = arm.line(q, np.array(tg["tool_goal"]), np.array(tg["tool_goal_rot"]))
            self.assertIsNotNone(path, why)
            for p in densify(path, 1.0):
                t = arm.tip(list(p))
                self.assertGreater(t[2], scene.tip_floor(t[0], t[1]) - 1e-6)


if __name__ == "__main__":
    unittest.main()
