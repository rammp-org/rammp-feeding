"""The chair lined up with the bowl (rammp_feeding/reach.py: box opening's line-up), offline, on Snorlax's arm model
(RAMMP_TEST_SITE=snorlax: its URDF with the sensor puck, its wrist mount, the 0.145 m table) with 2026-12-05's scene:
the container's rim fit at (0.674, -0.192), rim radius 0.055, its floor 6 mm over the table, the tips 5 mm over it; one
of that day's overlook candidates ("T2", the camera over the container, from rammp-demo-evidence 2026-12-05-robot
analysis/overlook/cands_today.json) as the captured overlook, and the fjork's tip 130 mm out (that analysis' own).
  - the chain (food_detect_start, OVER, the plunge, the lift) refused at the measured place for joint 6 at the
    overlook camera heights 0.35, 0.40 and 0.45, and going at (0.60, -0.17) at 0.35 (the offline analysis' own
    finding); the user told "Move closer, about 5 cm" at 0.35, and the place said reached by the same chain
  - from another candidate ("T5", over the fork's stand: another arm shape) the same place goes: the boundary is the
    captured pose's, computed on the robot, not a region typed in
  - box opening's words (guide.instruction / words): closer, back, left, right, "a little", 5 cm steps; a mostly
    sideways miss said sideways; none within reach.max_m said as such
  - a check that cannot run says so and lets the meal go on (judge None)
  - the line-up's loop with a stand-in panel: told, looked at again, held, asked, Start; the bowl out of view; the axis
    kept; no UI (refused at once, nothing looked at); out of time (the last instruction carried)
  - rammp detect on the fake robot: refused at the first look with the instruction, never on to food_detect_start
(RAMMP_TEST_SITE=snorlax python3 tests/unit_reach.py)"""

from __future__ import annotations

import json
import math
import os
import time
import unittest
from unittest import mock

assert os.environ.get("RAMMP_TEST_SITE") == "snorlax", "RAMMP_TEST_SITE=snorlax python3 tests/unit_reach.py"
import fixture  # noqa: F401,E402  (the test site: before rammp_feeding is imported)
import numpy as np  # noqa: E402

from fake_robot import FakeRobot, Scene  # noqa: E402
from rammp_feeding import reach, scene  # noqa: E402
from rammp_feeding.arm import Arm, MoveError  # noqa: E402
from rammp_feeding.config import state_dir  # noqa: E402
from unit_motion import setting  # noqa: E402

MEASURED = (0.674, -0.192)                    # 2026-12-05: the container's rim fit (arm_mount)
TABLE, RIM_R, RIM_H = 0.145, 0.055, 0.056
T2 = [18.27, -3.35, -148.94, -42.57, -23.45, -117.84, 126.51]   # that day's "camera over container" overlook candidate
T5 = [0.101, -55.1, 176.6, -97.506, -1.699, -77.502, 86.599]  # ... and its "fork_look" one
FJORK_TIP = [0.006, -0.012, 0.130]
DAY = {"bowl.floor_above_table_m": 0.006, "utensil.punch_floor_margin_m": 0.005, "bowl.rim_radius_m": RIM_R,
       "workspace.overlook_camera_height_m": 0.35}


def read_at(xy):
    """scene_state.json as the wrist camera leaves it with the bowl at xy."""
    (state_dir() / "scene_state.json").write_text(json.dumps(dict(
        bowl_xy=list(xy), table_z=TABLE, bowl_top_z=TABLE + RIM_H, rim_radius_m=RIM_R, t=time.time(), source="site",
        refined_by="the wrist camera")))


def an_arm(tip=FJORK_TIP):
    robot = FakeRobot(Scene(table_z=TABLE, bowl_xy=MEASURED, bowl_radius=RIM_R, rim_height=RIM_H, piece_xy=MEASURED),
                      scene.captured("home"))
    arm = Arm(robot)
    if tip is not None:
        arm.tip_tool = np.asarray(tip, float)
    return robot, arm


def overlook(q):
    real = scene.captured
    return mock.patch.object(scene, "captured", lambda name: list(q) if name == "overlook" else real(name))


class Chain(unittest.TestCase):
    def setUp(self):
        self._day = setting(DAY)
        self._day.__enter__()
        self.addCleanup(self._day.__exit__, None, None, None)
        scene._RESOLVED.clear()

    def test_the_measured_place_is_not_lined_up_for_joint_6_and_closer_is_said(self):
        _, arm = an_arm()
        read_at(MEASURED)
        with overlook(T2):
            short = reach.judge(arm)
            self.assertIsNotNone(short)
            self.assertRegex(short.why, r"joint 6")
            self.assertEqual(short.message, "Move closer, about 5 cm")
            dx, dy = short.to_zone
            self.assertLess(dx, -0.03)
            self.assertLess(abs(dy), abs(dx))
            self.assertEqual(scene._RESOLVED, {}, "the places tried are not kept as food_detect_start")
            # where the user is sent, the same chain goes (the bowl comes nearer as the chair drives in)
            self.assertIsNone(reach.chain(arm, (MEASURED[0] + dx, MEASURED[1] + dy)))

    def test_not_lined_up_there_at_every_camera_height_tried(self):
        _, arm = an_arm()
        read_at(MEASURED)
        with overlook(T2):
            for h in (0.35, 0.40, 0.45):
                with setting({"workspace.overlook_camera_height_m": h}):
                    scene._RESOLVED.clear()
                    self.assertIsNotNone(reach.chain(arm, MEASURED), h)

    def test_the_analysis_place_goes(self):
        _, arm = an_arm()
        read_at((0.60, -0.17))
        with overlook(T2):
            self.assertIsNone(reach.chain(arm, (0.60, -0.17)))
            self.assertIsNone(reach.judge(arm))

    def test_the_boundary_is_the_captured_overlooks(self):
        """From another of that day's candidates (T5, captured over the fork's stand: another arm shape) the measured
        place goes: the boundary is the captured overlook's, nothing here is a region typed in."""
        _, arm = an_arm()
        read_at(MEASURED)
        with overlook(T5):
            self.assertIsNone(reach.chain(arm, MEASURED))
            self.assertIsNone(reach.judge(arm))

    def test_food_detect_start_inside_the_planners_margin_is_out_of_reach(self):
        """Snorlax 2026-12-05: the bowl found, food_detect_start's joint 6 0.097 rad from its limit, inside the
        planner's joint_limit_margin_rad 0.100: the planner refused it (GOAL_IN_LIMIT_MARGIN). The chain holds the goal
        to the same margin (planner.joint_limit_margin_rad), so the check refuses what the planner would: before, it
        kept only the limit itself there and passed it."""
        import math
        _, arm = an_arm()
        xy = (0.60, -0.17)
        read_at(xy)
        with overlook(T2):
            q = scene.overlook_joints(arm, xy)
            j = 5                                        # (joint 6 put 0.097 rad from its limit, as on the robot)
            q[j] = math.copysign(arm.limits[j] - math.degrees(0.097), q[j])
            with mock.patch.object(scene, "overlook_joints", lambda arm_, bowl_xy=None: list(q)):
                why = reach.chain(arm, xy)
                self.assertIsNotNone(why)
                self.assertIn("planner's joint-limit margin", why)
                self.assertRegex(why, r"joint 6 .* 5\.56 deg from its limit")
                with setting({"planner.joint_limit_margin_rad": 0.0}):   # (the old rule: the limit itself)
                    self.assertNotIn("planner's joint-limit margin", reach.chain(arm, xy) or "")
                short = reach.judge(arm)
                self.assertIsNotNone(short)
                self.assertIn("planner's joint-limit margin", short.why)

    def test_a_move_over_the_found_bowl_refused_says_its_reach(self):
        """The bowl found, then the planner refuses the move over it (cli.detect): reach.NoWayOver with the chain's
        instruction (out of the chain's reach) or "Move the chair a little nearer the bowl" (the chain goes, the
        planner still refuses) -- the engine's bowl_out_of_reach, never bowl_not_found."""
        from rammp_feeding import cli
        from rammp_feeding.arm import PlanError
        robot, arm = an_arm()
        read_at((0.60, -0.17))
        refused = PlanError("to food_detect_start: cuRobo found no collision-free path: GOAL_IN_LIMIT_MARGIN")
        real = Arm.travel

        def travel(arm_, goal, label, *a, **k):
            if label == "to food_detect_start":
                raise refused
            return real(arm_, goal, label, *a, **k)
        with overlook(T2), setting({"workspace.bowl_centre_m": [0.60, -0.17]}), \
                mock.patch.object(Arm, "travel", autospec=True, side_effect=travel), \
                mock.patch("rammp_feeding.scene_camera.refine", lambda robot_, arm_: None):
            with self.assertRaises(reach.NoWayOver) as e:
                cli.detect(robot, arm)
            self.assertEqual(e.exception.told, reach.MOVE_A_LITTLE)          # (the chain goes there)
            self.assertIn("GOAL_IN_LIMIT_MARGIN", str(e.exception))
            read_at(MEASURED)                                                # (out of the chain's reach: its words)
            scene._RESOLVED.clear()
            got = reach.no_way_over(arm, refused)
            self.assertEqual(got.told, "Move closer, about 5 cm")

    def test_a_check_that_cannot_run_lets_the_meal_go_on(self):
        _, arm = an_arm()
        (state_dir() / "scene_state.json").unlink(missing_ok=True)
        with self.assertLogs("rammp", "WARNING") as logs:
            self.assertIsNone(reach.judge(arm))
        self.assertTrue(any("not checked" in m and "the meal goes on" in m for m in logs.output), logs.output)

    def test_rammp_detect_refuses_at_the_first_look_with_the_instruction(self):
        """rammp detect on the fake robot, the bowl where it was measured: to the first look, the wrist camera's
        reading, then refused with what to do -- never on to food_detect_start."""
        from rammp_feeding import cli
        robot, arm = an_arm()
        read_at(MEASURED)
        with overlook(T2), setting({"workspace.bowl_centre_m": list(MEASURED)}):
            with self.assertRaises(reach.OutOfReach) as e:
                cli.detect(robot, arm)
            self.assertIn("Move closer, about 5 cm", str(e.exception))
            self.assertEqual(e.exception.told, "Move closer, about 5 cm")
            first = scene.overlook_joints(arm)          # (where the first look left it)
        self.assertLess(max(abs(a - b) for a, b in zip(arm.q(), first)), 0.5)
        with overlook(T2), setting({"workspace.bowl_centre_m": list(MEASURED), "reach.use": False}):
            read_at(MEASURED)
            scene._RESOLVED.clear()
            cli.detect(robot, arm)                      # (off: on to food_detect_start, as before)


class Words(unittest.TestCase):
    def test_box_openings_words(self):
        self.assertEqual(reach.instruction((-0.23, 0.02))[:2], ("closer", 0.23))
        self.assertEqual(reach.instruction((0.10, 0.0))[0], "back")
        self.assertEqual(reach.instruction((0.0, -0.10))[0], "left")    # the bowl must go right: the chair goes left
        self.assertEqual(reach.instruction((0.0, 0.10))[0], "right")
        self.assertEqual(reach.instruction((-0.15, 0.11), axis="y")[0], "closer")   # (x 4 cm the larger: switched)
        self.assertEqual(reach.instruction((-0.12, 0.11), axis="y")[0], "right")    # (not 3 cm: y kept)
        self.assertEqual(reach.words("closer", 0.23), "Move closer, about 25 cm")
        self.assertEqual(reach.words("closer", 0.05), "Move closer, about 5 cm")
        self.assertEqual(reach.words("left", 0.03), "Move left a little")

    def test_a_sideways_miss_is_said_sideways(self):
        """A boundary only the bowl's moving 10 cm to the arm's left reaches: the chair goes right."""
        def goes(arm, xy):
            return None if xy[1] >= -0.0925 else "too far right"
        move = reach.nearest(None, (0.60, -0.192), goes)
        self.assertAlmostEqual(move[0], 0.0, places=6)
        self.assertGreater(move[1], 0.09)
        short = reach.advise((0.60, -0.192), "too far right", move)
        self.assertEqual(short.message, "Move right, about 15 cm")

    def test_nothing_within_max_m(self):
        self.assertIsNone(reach.nearest(None, (0.6, -0.2), lambda arm, xy: "never"))
        self.assertEqual(reach.advise((0.6, -0.2), "never", None).message, reach.NO_ZONE)


class FakeUI:
    """RunUI's ask() and connected, the panel's messages kept; taps scripted by message."""

    def __init__(self, taps=None, connected=True):
        self.said, self.taps, self.connected = [], dict(taps or {}), connected

    def ask(self, message, buttons, timeout_s=None):
        self.said.append((message, [b["button_id"] for b in buttons]))
        return self.taps.get(message) if self.connected else None


def short_at(dx, dy=0.0):
    return reach.advise((0.674, -0.192), "joint 6", (dx, dy))


class LineUp(unittest.TestCase):
    def test_told_looked_again_held_asked_and_start(self):
        looks = iter([((0.65, -0.19), short_at(-0.01)), ((0.62, -0.19), None), ((0.621, -0.19), None)])
        ui = FakeUI({reach.ASK: "start"})
        progress = []
        reach.line_up(short_at(-0.05), lambda: next(looks), ui, progress.append)
        self.assertEqual([m for m, _ in ui.said], ["Move closer, about 10 cm", "Move closer, about 5 cm", reach.HOLD,
                                                   reach.ASK])
        self.assertEqual(ui.said[-1][1], ["start"])            # (Stop: RunUI.ask adds it to every question)
        self.assertEqual(ui.said[0][1], [])
        self.assertEqual(progress, ["Move closer, about 5 cm", reach.HOLD, reach.ASK])

    def test_moved_between_two_in_reach_looks_holds_again(self):
        looks = iter([((0.62, -0.19), None), ((0.58, -0.19), None), ((0.58, -0.19), None)])
        ui = FakeUI({reach.ASK: "start"})
        reach.line_up(short_at(-0.05), lambda: next(looks), ui)
        self.assertEqual([m for m, _ in ui.said][1:], [reach.HOLD, reach.HOLD, reach.ASK])

    def test_the_bowl_out_of_view(self):
        def unseen():
            raise RuntimeError("the wrist camera sees no bowl (0 candidates: none)")
        looks = iter([unseen, lambda: ((0.62, -0.19), None), lambda: ((0.62, -0.19), None)])
        ui = FakeUI({reach.ASK: "start"})
        reach.line_up(short_at(-0.05), lambda: next(looks)(), ui)
        self.assertEqual(ui.said[1][0], reach.UNSEEN)

    def test_the_axis_named_is_kept_until_the_other_is_clearly_larger(self):
        looks = iter([((0.65, -0.19), short_at(-0.06, 0.07)), ((0.62, -0.19), short_at(-0.02, 0.09)),
                      ((0.62, -0.10), None), ((0.62, -0.10), None)])
        ui = FakeUI({reach.ASK: "start"})
        reach.line_up(short_at(-0.10, 0.02), lambda: next(looks), ui)
        said = [m for m, _ in ui.said]
        self.assertTrue(said[1].startswith("Move closer"), said)    # (closer named first: y not 3 cm larger)
        self.assertTrue(said[2].startswith("Move right"), said)

    def test_no_ui_is_refused_at_once_and_nothing_looked_at(self):
        ui = FakeUI(connected=False)
        with self.assertRaises(reach.OutOfReach) as e:
            reach.line_up(short_at(-0.05), lambda: self.fail("looked"), ui)
        self.assertEqual(e.exception.told, "Move closer, about 10 cm")
        self.assertIn("REFUSED", str(e.exception))

    def test_out_of_time_carries_the_last_instruction(self):
        t = [0.0]

        def clock():
            t[0] += 100.0
            return t[0]
        ui = FakeUI()
        with self.assertRaises(reach.OutOfReach) as e:
            reach.line_up(short_at(-0.05), lambda: ((0.70, -0.19), short_at(-0.12)), ui, clock=clock)
        self.assertEqual(e.exception.told, "Move closer, about 15 cm")
        self.assertIn("not in reach within 300 s (last told: Move closer, about 15 cm)", str(e.exception))


class HolderReach(unittest.TestCase):
    """The fork's holder checked before the way in's search (fork.holder_reach), from fork_look on Snorlax's arm
    model, with 2026-12-07's pick (the kit: above_m 0.04, insert_m 0.04, lift_m 0.14) and its recorded openings:
    0.50-0.61 m out (picked, 10-17 deg kept) go at once; 0.649 m out (picked, but its lift ends 4.7 deg off joint 6's
    limit, inside the planner's 5.73 deg: the next move refused START_IN_LIMIT_MARGIN, as on Snorlax 2026-12-07 03:32
    and in the 2026-12-07 campaign) and 0.678 m out (the search 20-22 s to 2.5-2.6 deg, a lift stopped by joint 2's
    torque guard) are refused at once with the chair's move, nothing moved; the search's cap."""

    PICK = {"utensil.pick.above_m": 0.04, "utensil.pick.insert_m": 0.04, "utensil.pick.lift_m": 0.14}

    def hole(self, x, y, z, lx):
        from rammp_feeding.fork import Hole
        return Hole(np.array([x, y, z]), np.array([lx, math.sqrt(1 - lx * lx), 0.0]), (0.0311, 0.0578), 0.046)

    def an_arm_at_fork_look(self):
        robot = FakeRobot(Scene(table_z=TABLE, bowl_xy=MEASURED, bowl_radius=RIM_R, rim_height=RIM_H,
                                piece_xy=MEASURED), scene.captured("fork_look"))
        return Arm(robot)

    def test_near_holders_go_and_a_far_one_is_refused_with_the_move(self):
        from rammp_feeding import fork
        arm = self.an_arm_at_fork_look()
        with setting(self.PICK):
            for x, y, z, lx in ((0.502, 0.040, 0.285, 0.072), (0.584, 0.016, 0.274, 0.138),
                                (0.612, 0.060, 0.282, 0.115)):
                t0 = time.monotonic()
                fork.holder_reach(arm, self.hole(x, y, z, lx))           # (goes: no exception)
                self.assertLess(time.monotonic() - t0, 0.5)
            t0 = time.monotonic()
            with self.assertRaisesRegex(fork.HolderOutOfReach, "its ends 5.8 deg from every joint's limit"):
                fork.holder_reach(arm, self.hole(0.649, 0.028, 0.286, 0.089))   # (its lift ends 4.7 deg off joint 6)
            with self.assertRaises(fork.HolderOutOfReach) as got:
                fork.holder_reach(arm, self.hole(0.678, 0.021, 0.273, 0.123))
            self.assertLess(time.monotonic() - t0, 0.5)                 # (~14x on the Jetson: under 2 s)
        e = got.exception
        self.assertRegex(e.told, r"^Move closer, about \d+ cm$")
        self.assertIn("nothing moved", str(e))

    def test_the_way_in_search_stops_at_its_cap(self):
        from rammp_feeding import fork
        arm = self.an_arm_at_fork_look()
        h = self.hole(0.678, 0.021, 0.273, 0.123)
        a = np.array([1.0, 0.0, 0.0])
        with setting(dict(self.PICK, **{"utensil.pick.quick_margin_deg": 30.0, "utensil.pick.way_in_search_s": 0.05})):
            t0 = time.monotonic()
            try:
                fork._quick_way_in(arm, a, h, 0)
            except MoveError:
                pass
            capped = time.monotonic() - t0
        with setting(dict(self.PICK, **{"utensil.pick.quick_margin_deg": 30.0, "utensil.pick.way_in_search_s": 0.0})):
            t0 = time.monotonic()
            try:
                fork._quick_way_in(arm, a, h, 0)
            except MoveError:
                pass
            whole = time.monotonic() - t0
        self.assertLess(capped, whole / 3)


if __name__ == "__main__":
    unittest.main()
