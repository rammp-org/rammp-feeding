"""Snorlax's scoop against its holder, offline (RAMMP_TEST_SITE=snorlax: its arm model with the sensor puck, its captured
poses and wrist mount from config/machines/snorlax/, site-t18's table, bowl and holder outline; the holder where the
twin's 2026-12-04 runs have it: its opening at (0.6255, 0.0633), the rim 0.261, the long side 81 deg from x, the
notch toward -x). The engine's own plan from food_detect_start over the bowl's centre: OVER, the plunge, the scoop.
  - the -90 deg scoop at acquisition.scoop.lift_m 0.04 and 0.08: refused before the plunge, joint 6 at its limit near
    the scoop's end (the continuous IK, as before #22)
  - where the scoop does reach (lift_m 0 and 0.02): its lift does not, joint 6 again -- refused before the plunge
    (#22's pre-check; before it, after the scoop with food on the fork); and the plunge and the scoop with
    acquisition.precheck.arm_links and site-t18's outline and holder padding: the wrist or the gripper in the holder
The wrist mount's tip pixel is the 28.5 cm fork's (calibrated 2026-11-13), the fjork's tip is not calibrated: the
scoop's end, and joint 6's margin there, may differ by a few degrees on the robot.
(RAMMP_TEST_SITE=snorlax python3 tests/unit_snorlax.py)"""

from __future__ import annotations

import json
import math
import os
import time
import unittest

assert os.environ.get("RAMMP_TEST_SITE") == "snorlax", "RAMMP_TEST_SITE=snorlax python3 tests/unit_snorlax.py"
import fixture  # noqa: F401,E402  (the test site: before rammp_feeding is imported)
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from unittest import mock  # noqa: E402

from fake_robot import FakeRobot, Scene  # noqa: E402
from rammp_feeding import acquire as acq, scene  # noqa: E402
from rammp_feeding.arm import Arm, MoveError  # noqa: E402
from rammp_feeding.config import state_dir  # noqa: E402
from rammp_feeding.fork import Hole  # noqa: E402
from unit_motion import setting  # noqa: E402

T18 = yaml.safe_load((fixture.ROOT / "config" / "kit" / "presets" / "site-t18.yaml").read_text())["set"]
OUTLINE = {k: T18[k] for k in ("utensil.pick.holder_outline_m", "utensil.pick.holder_padding_m")}


def holder() -> Hole:
    a = math.radians(81.0)
    h = Hole(np.array([0.6255, 0.0633, 0.261]), np.array([math.cos(a), math.sin(a), 0.0]), (0.031, 0.058), 0.046)
    n = np.cross([0.0, 0.0, 1.0], h.long_axis)
    h.notch = n if n[0] < 0 else -n                                   # (toward -x, the arm's base)
    return h


def over_the_bowl():
    """The arm at OVER above the bowl's centre (a 20 mm piece there), and the depth under the tip."""
    sc = Scene(table_z=0.145, bowl_xy=(0.60, -0.15), bowl_radius=0.045, rim_height=0.08, piece_xy=(0.60, -0.15),
               hole_at=(0.6255, 0.0633, 0.261), hole_yaw_deg=81.0)
    (state_dir() / "scene_state.json").write_text(json.dumps(dict(
        bowl_xy=list(sc.bowl_xy), table_z=sc.table_z, bowl_top_z=sc.table_z + sc.rim_height, rim_radius_m=sc.bowl_radius,
        t=time.time(), source="site", refined_by="wrist")))
    robot = FakeRobot(sc, scene.captured("home"))
    scene.measured_mouth(None)
    arm = Arm(robot)
    robot.raw = np.radians(scene.overlook_joints(arm))
    T, tip = arm.tool()[0], arm.tip()
    acq.over(arm, dict(tool_goal=[float(T[0] + sc.piece_xy[0] - tip[0]), float(T[1] + sc.piece_xy[1] - tip[1]),
                                  float(T[2])]))
    H = arm.tip()[2] - sc.table_z
    return robot, arm, dict(top_z=sc.table_z + 0.02, gap_top=H - 0.02, floor_z=sc.table_z, gap_floor=H, height=0.02)


class SnorlaxScoop(unittest.TestCase):
    def test_site_t18_carries_the_outline_and_its_padding(self):
        self.assertEqual(OUTLINE["utensil.pick.holder_padding_m"], 0.0)
        self.assertEqual(set(OUTLINE["utensil.pick.holder_outline_m"]), {"notch_side_m", "far_side_m", "along_m", "down_m"})

    def test_lift_004_and_008_refused_before_the_plunge_for_joint_6(self):
        for lift in (0.04, 0.08):
            robot, arm, u = over_the_bowl()
            n = len(robot.moves)
            with setting({"acquisition.scoop.lift_m": lift}):
                with self.assertRaisesRegex(MoveError, r"no continuous scoop path .*IK fails at 9\d%|100% \(joint 6 "):
                    acq.plunge(arm, u, None)
            self.assertEqual(len(robot.moves), n, "lift_m %.2f: the plunge moved" % lift)

    def test_where_the_scoop_reaches_its_lift_is_refused_before_the_plunge_for_joint_6(self):
        """lift_m 0 and 0.02: the scoop's IK reaches its end, the lift straight up from there does not -- refused
        before the plunge (#22; before it, the lift was planned only once the scoop had run, food on the fork)."""
        for lift in (0.0, 0.02):
            robot, arm, u = over_the_bowl()
            n = len(robot.moves)
            with setting({"acquisition.scoop.lift_m": lift}):
                with self.assertRaisesRegex(MoveError, r"no continuous lift .*joint 6"):
                    acq.plunge(arm, u, None)
            self.assertEqual(len(robot.moves), n)

    def test_where_the_scoop_reaches_the_wrist_is_in_the_holder(self):
        """The plunge and the scoop to lift_m 0.02 checked as the pre-check checks them, with arm_links and site-t18's
        outline and padding: the wrist or the gripper in the holder, refused naming it."""
        robot, arm, u = over_the_bowl()
        q0 = arm.q()
        T0, R0 = arm.tool(q0)
        with setting({"acquisition.scoop.lift_m": 0.02}):
            down, food = acq.plunge_depth(u, float((T0 + R0 @ arm.tip_tool)[2]))
            k = int(np.ceil(down / 0.006))
            path, _ = arm.homotopy(q0, lambda s: (T0 - np.array([0, 0, down * s]), R0), k)
            scoop = acq.plan_scoop(arm, path[-1], T0 - np.array([0, 0, down]), R0, food)["path"]
        h = holder()
        with setting(dict(OUTLINE, **{"acquisition.precheck.arm_links": True})), \
                mock.patch.object(scene, "stand_box", lambda: scene.stand_outline(h)):
            with self.assertRaisesRegex(MoveError, r"before the plunge starts: the arm's arm_(bracelet|robotiq_85_base)"
                                                   r"_link \d+ mm into fork_stand, the scoop"):
                acq.precheck(arm, [("plunge", path), ("scoop", scoop)], "the plunge")

if __name__ == "__main__":
    unittest.main()
