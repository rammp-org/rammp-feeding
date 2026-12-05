"""Snorlax's scoop against its holder, offline (RAMMP_TEST_SITE=snorlax: its arm model with the sensor puck, its captured
poses and wrist mount from config/machines/snorlax/, site-t18's table, bowl and holder outline; the holder where the
twin's 2026-12-04 runs have it: its opening at (0.6255, 0.0633), the rim 0.261, the long side 81 deg from x, the
notch toward -x). The engine's own plan from food_detect_start over the bowl's centre: OVER, the plunge, the scoop.
  - the -90 deg scoop at acquisition.scoop.lift_m 0.04 and 0.08: refused before the plunge, joint 6 at its limit near
    the scoop's end (the continuous IK, as before #22)
  - where the scoop does reach (lift_m 0 and 0.02): its lift does not, joint 6 again -- refused before the plunge
    (#22's pre-check; before it, after the scoop with food on the fork); and the plunge and the scoop with
    acquisition.precheck.arm_links and site-t18's outline and holder padding: the wrist or the gripper in the holder
  - from the twin's overlook (the saved one's tool pose, the other arm shape; test-only) with the twin's fjork tip: the
    fitted wrist and gripper's nearest to the stand at lift_m 0.04 / 0.06 / 0.07 / 0.08 as the twin's table has them,
    the scoop-precheck preset refusing 0.04 naming the holder and passing 0.08, and fingers open past the spheres refused
  - the stab preset (a 3 deg break in place about the tips and back, straight up until the tips are 50 mm over the
    bowl, rolled 180 deg there, the -90 turn to level over it, curved side up): from the saved overlook the turn planned instead (plan_level) and the
    stand-in planner's path refused before the plunge; from the twin's, for the piece at the centre and 30 mm off it,
    followed, checked against the holder and run, joint 6's margin printed
The wrist mount's tip pixel is the 28.5 cm fork's (calibrated 2026-11-13), the fjork's tip is not calibrated: the
scoop's end, and joint 6's margin there, may differ by a few degrees on the robot.
(RAMMP_TEST_SITE=snorlax python3 tests/unit_snorlax.py)"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import unittest

assert os.environ.get("RAMMP_TEST_SITE") == "snorlax", "RAMMP_TEST_SITE=snorlax python3 tests/unit_snorlax.py"
import fixture  # noqa: F401,E402  (the test site: before rammp_feeding is imported)
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from unittest import mock  # noqa: E402

from fake_robot import FakeRobot, Scene  # noqa: E402
from rammp_feeding import acquire as acq, record, scene  # noqa: E402
from rammp_feeding.arm import Arm, MoveError  # noqa: E402
from rammp_feeding.config import state_dir  # noqa: E402
from rammp_feeding.fork import Hole  # noqa: E402
from rammp_feeding.geometry import densify  # noqa: E402
from unit_motion import setting  # noqa: E402

T18 = yaml.safe_load((fixture.ROOT / "config" / "kit" / "presets" / "site-t18.yaml").read_text())["set"]
OUTLINE = {k: T18[k] for k in ("utensil.pick.holder_outline_m", "utensil.pick.holder_padding_m")}


def holder() -> Hole:
    a = math.radians(81.0)
    h = Hole(np.array([0.6255, 0.0633, 0.261]), np.array([math.cos(a), math.sin(a), 0.0]), (0.031, 0.058), 0.046)
    n = np.cross([0.0, 0.0, 1.0], h.long_axis)
    h.notch = n if n[0] < 0 else -n                                   # (toward -x, the arm's base)
    return h


def over_the_bowl(overlook=None, tip=None):
    """The arm at OVER above the bowl's centre (a 20 mm piece there), and the depth under the tip. overlook: joints
    (deg) standing in for the captured overlook's (the same tool pose, another arm shape), else the saved ones; tip:
    the tines in the tool frame, else the wrist mount's (the 28.5 cm fork's tip_px)."""
    sc = Scene(table_z=0.145, bowl_xy=(0.60, -0.15), bowl_radius=0.045, rim_height=0.08, piece_xy=(0.60, -0.15),
               hole_at=(0.6255, 0.0633, 0.261), hole_yaw_deg=81.0)
    (state_dir() / "scene_state.json").write_text(json.dumps(dict(
        bowl_xy=list(sc.bowl_xy), table_z=sc.table_z, bowl_top_z=sc.table_z + sc.rim_height, rim_radius_m=sc.bowl_radius,
        t=time.time(), source="site", refined_by="wrist")))
    robot = FakeRobot(sc, scene.captured("home"))
    robot.fingers = 0.6                                               # (the fork held: the block's opening stops them)
    scene.measured_mouth(None)
    arm = Arm(robot)
    if tip is not None:
        arm.tip_tool = np.asarray(tip, float)
    if overlook is not None:
        real = scene.captured
        with mock.patch.object(scene, "captured", lambda name: list(overlook) if name == "overlook" else real(name)):
            robot.raw = np.radians(scene.overlook_joints(arm))
    else:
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

# TEST ONLY (not config/machines/snorlax/overlook.json): the twin's overlook, the saved one's tool pose on the other arm
# shape (joint 1 near 60 deg, not 179), from which the -90 deg scoop and its lift stay clear of joint 6's limit; and the
# fjork's tip as the twin has it (on the tool's axis), not the 28.5 cm fork's tip_px
TWIN_OVERLOOK = [59.702, 2.689, 154.039, -48.173, -15.888, -103.064, 26.769]
TWIN_TIP = [-0.0005, 0.0030, 0.1222]
PRESET = yaml.safe_load((fixture.ROOT / "config" / "kit" / "presets" / "scoop-precheck.yaml").read_text())["set"]


def scoop_parts(lift: float):
    """From the twin's overlook: the plunge, the scoop and the lift at lift_m, as plunge plans them."""
    robot, arm, u = over_the_bowl(TWIN_OVERLOOK, TWIN_TIP)
    q0 = arm.q()
    T0, R0 = arm.tool(q0)
    with setting({"acquisition.scoop.lift_m": lift}):
        down, food = acq.plunge_depth(u, float((T0 + R0 @ arm.tip_tool)[2]))
        path, _ = arm.homotopy(q0, lambda s: (T0 - np.array([0, 0, down * s]), R0), int(np.ceil(down / 0.006)))
        scoop = acq.plan_scoop(arm, path[-1], T0 - np.array([0, 0, down]), R0, food)["path"]
        lift_path = acq.lift_path(arm, scoop[-1])
    return robot, arm, [("plunge", path), ("scoop", scoop), ("lift", lift_path)]


def nearest_stand(arm, parts, padding: float = 0.0):
    """The arm's links' nearest to the fork's stand over the parts (m, link), site-t18's outline, padding the arm's."""
    with setting(dict(OUTLINE, **{"acquisition.precheck.holder_padding_m": padding})), \
            mock.patch.object(scene, "stand_box", lambda: scene.stand_outline(holder())):
        out = (math.inf, "")
        for name, path in parts:
            boxes = arm.world_boxes(("bowl",), carrying=name != "plunge")
            gap, names, _ = arm.link_gaps(path, boxes)
            g = gap[:, :, list(boxes[3]).index("fork_stand")]
            k, s = np.unravel_index(int(np.argmin(g)), g.shape)
            out = min(out, (float(g[k, s]), names[s]))
        return out


class SnorlaxWristSpheres(unittest.TestCase):
    """planner.arm_spheres' fitted wrist and gripper at the twin's fixture (the bowl at (0.60, -0.15), the holder as
    holder() has it, the fork held): the engine's nearest gap to the stand at each lift against the twin's table for the
    same spheres (-18.4, +1.6, +11.6, +21.6 mm; its true distances -10.8, +9.2, +19.2, +29.2), padding 0."""
    TWIN = {0.04: -0.0184, 0.06: 0.0016, 0.07: 0.0116, 0.08: 0.0216}

    def test_the_gaps_match_the_twins(self):
        for lift, want in self.TWIN.items():
            robot, arm, parts = scoop_parts(lift)
            g, link = nearest_stand(arm, parts)
            print("  lift_m %.2f: nearest the stand %+.1f mm (%s; the twin's %+.1f)" % (lift, 1000 * g, link, 1000 * want),
                  file=sys.stderr, flush=True)
            self.assertAlmostEqual(g, want, delta=0.001)
            self.assertIn(link, ("arm_robotiq_85_base_link", "arm_bracelet_link"))

    def test_scoop_precheck_refuses_lift_004_naming_the_holder_and_passes_008(self):
        pad = PRESET["acquisition.precheck.holder_padding_m"]
        self.assertGreaterEqual(pad, 0.010)
        self.assertLessEqual(pad, 0.012)
        on = dict(OUTLINE, **{k: v for k, v in PRESET.items() if k.startswith("acquisition.precheck")})
        for lift, ok in ((0.04, False), (0.08, True)):
            robot, arm, parts = scoop_parts(lift)
            n = len(robot.moves)
            with setting(on), mock.patch.object(scene, "stand_box", lambda: scene.stand_outline(holder())):
                if ok:
                    acq.precheck(arm, parts, "the plunge")
                else:
                    with self.assertRaisesRegex(MoveError, r"REFUSED before the plunge starts: the arm's "
                                                           r"arm_(robotiq_85_base|bracelet)_link \d+ mm into fork_stand"):
                        acq.precheck(arm, parts, "the plunge")
            self.assertEqual(len(robot.moves), n)

    def test_fingers_open_past_the_spheres_refused_not_checked_as_if_held(self):
        robot, arm, parts = scoop_parts(0.08)
        robot.fingers = 0.0                                           # (the fork lost: the fingers sprang open)
        with setting(dict(OUTLINE, **{"acquisition.precheck.arm_links": True})), \
                mock.patch.object(scene, "stand_box", lambda: scene.stand_outline(holder())):
            with self.assertRaisesRegex(MoveError, r"REFUSED .*the fingers at 0.00, outside 0.50..1.00"):
                acq.precheck(arm, parts, "the plunge")
            with self.assertRaisesRegex(MoveError, r"the fingers at 0.00"):
                arm.check_links(parts[2][1], arm.world_boxes(("bowl",), carrying=True))
            robot.fingers = None                                      # (no position served: checked, logged)
            acq.precheck(arm, parts, "the plunge")


STAB = yaml.safe_load((fixture.ROOT / "config" / "kit" / "presets" / "stab.yaml").read_text())["set"]


class SnorlaxStab(unittest.TestCase):
    """The stab preset: the break in place, straight up until the tips are 50 mm over the bowl, rolled 180 deg there,
    the -90 turn to level over the bowl's centre (planned where the arm cannot follow it), lift_m 0.12, scoop-precheck's
    arm_links."""
    ON = {k: v for k, v in STAB.items() if k != "record.enabled"}

    def run_stab(self, piece=(0.0, 0.0)):
        """From the twin's overlook with its fjork tip, a piece offset from the bowl's centre: (robot, arm, parts as the
        pre-check got them, the break event)."""
        real_scene = Scene
        with mock.patch(__name__ + ".Scene", lambda **k: real_scene(**dict(k, piece_xy=(0.60 + piece[0],
                                                                                         -0.15 + piece[1])))):
            robot, arm, u = over_the_bowl(TWIN_OVERLOOK, TWIN_TIP)
        parts, real = [], acq.precheck

        def spy(arm_, parts_, before):
            parts.extend(parts_)
            return real(arm_, parts_, before)
        with setting(dict(OUTLINE, **self.ON)), mock.patch.object(scene, "stand_box",
                                                                  lambda: scene.stand_outline(holder())), \
                mock.patch.object(acq, "precheck", spy), mock.patch.object(record, "event", wraps=record.event) as event:
            acq.plunge(arm, u, None)
        self.assertEqual([c.kwargs for c in event.call_args_list if c.args[0] == "scoop_route"][-1]["route"],
                         "continuation")
        self.roll = [c.kwargs for c in event.call_args_list if c.args[0] == "scoop_roll"]
        return robot, arm, parts, [c.kwargs for c in event.call_args_list if c.args[0] == "break"][-1]

    def test_from_the_saved_overlook_the_turn_is_planned_and_checked_before_the_plunge(self):
        """From the saved overlook [179.029, -3.652, 48.475, -47.829, -25.678, -106.066, 34.491] the arm cannot follow
        the -90 turn (joint 6 at its limit near the end): without plan_level refused for joint 6; with it (the preset)
        the turn is planned instead (event scoop_route planned) and the planned path pre-checked before the plunge --
        here the stand-in planner's straight joint line to another arm shape takes the tip under the floor, so refused,
        nothing moved (cuRobo's own path: untested until the robot)."""
        self.assertEqual(json.loads((state_dir() / "overlook.json").read_text())["joints_deg"],
                         [179.029, -3.652, 48.475, -47.829, -25.678, -106.066, 34.491])
        for plan_level in (False, True):
            robot, arm, u = over_the_bowl()
            n = len(robot.moves)
            with setting(dict(OUTLINE, **dict(self.ON, **{"acquisition.scoop.plan_level": plan_level}))), \
                    mock.patch.object(scene, "stand_box", lambda: scene.stand_outline(holder())), \
                    mock.patch.object(record, "event", wraps=record.event) as event:
                with self.assertRaisesRegex(MoveError, r"the planner's turn to level: the path takes the utensil tip "
                                                       r".*under the floor .*nothing moved" if plan_level else
                                            r"joint 6 at -?[\d.]+ deg, [\d.]+ deg from its limit|no continuous scoop "
                                            r"path .*joint 6"):
                    acq.plunge(arm, u, None)
            self.assertEqual(len(robot.moves), n)
            route = [c.kwargs for c in event.call_args_list if c.args[0] == "scoop_route"]
            if plan_level:
                self.assertEqual(route[-1]["route"], "planned")
                self.assertRegex(route[-1]["why"], r"joint 6|a joint [\d.]+ deg from its limit")

    def test_from_the_proposed_overlook_upright_until_50_mm_over_rolled_then_level_curved_side_up(self):
        """From [59.702, 2.689, 154.039, -48.173, -15.888, -103.064, 26.769], the piece at the bowl's centre and 30 mm
        off it each way: the arm follows the turn (scoop_route continuation), checked (holder included) and run; the
        fork upright (within 0.5 deg) until its tips are 50 mm over the bowl's top, rolled 180 deg there (joint 7), level
        at the scoop's end over the bowl's centre, tines toward the user and the neck's bend up; joint 6 at least 10 deg
        from its limit."""
        rim = 0.145 + 0.08
        for piece in ((0.0, 0.0), (0.03, 0.0), (-0.03, 0.0), (0.0, 0.03), (0.0, -0.03)):
            robot, arm, parts, ev = self.run_stab(piece)
            self.assertEqual([n for n, _ in parts], ["plunge", "break", "scoop", "lift"])
            self.assertEqual(len(robot.moves), 6)                     # OVER, the plunge, out, back, the scoop, the lift
            self.assertEqual((ev["outcome"], ev["planned_deg"], ev["pivot"]), ("done", -3.0, "tip"))
            self.assertAlmostEqual(ev["reached_deg"], -3.0, delta=0.1)
            self.assertAlmostEqual(ev["back_deg"], 0.0, delta=0.1)
            R0 = arm.tool(parts[0][1][0])[1]
            for q in densify(parts[2][1], 0.25):                       # (as the arm runs it: straight between waypoints)
                T, R = arm.tool(q)
                if (T + R @ arm.tip_tool)[2] <= rim + 0.050:            # upright: the tines' axis as the plunge held it
                    self.assertLess(np.degrees(np.arccos(min(1.0, R[:, 2] @ R0[:, 2]))), 0.5, piece)
            T, R = arm.tool(parts[2][1][-1])
            np.testing.assert_allclose(R[:, 2], [0.0, -1.0, 0.0], atol=0.02)     # level, the tines toward the user (-y)
            bend = R @ R0.T @ np.array([0.0, 1.0, 0.0])               # (the neck's bend: toward +y while pointing down)
            self.assertGreater(bend[2], 0.99, piece)                   # rolled: the curved side up
            self.assertAlmostEqual(abs(self.roll[-1]["roll_deg"]), 180.0)
            self.assertLess(self.roll[-1]["j7_travel_deg"], 185.0)
            self.assertLess(np.hypot(*(T + R @ arm.tip_tool - np.array([0.60, -0.15, 0.0]))[:2]), 0.130)
            j6 = {n: min(arm.limits[5] - abs(q[5]) for q in p) for n, p in parts}
            print("  stab, the piece at %+.2f, %+.2f: joint 6 at least %.1f deg from its limit (%s)" % (
                *piece, min(j6.values()), ", ".join("%s %.1f" % kv for kv in j6.items())), file=sys.stderr, flush=True)
            self.assertGreaterEqual(min(j6.values()), 10.0)



if __name__ == "__main__":
    unittest.main()
