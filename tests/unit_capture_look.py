"""The look from a captured pose (workspace.overlook_from_capture, scene.capture_look), offline on Snorlax's arm model
and wrist mount (RAMMP_TEST_SITE=snorlax), from the pose posed by hand on 2026-12-07 (the bowl at (0.534, -0.174), the
table 0.168, the holder's opening at (0.612, 0.060, 0.282)):
  - that pose's view: the camera 24.7 deg off vertical, looking from azimuth 112 deg, 0.33 m from the bowl's centre
  - the view moved with the bowl at three positions: the same arm family by continuous IK, the bowl on the same pixel,
    no fallback, under a second together (the search it replaces: 68 s on the robot)
  - OVER turns the fork straight down, the least from the look (its roll kept); OVER, the plunge, the break, the scoop
    and the lift pass acquire.precheck with the arm's links against the fork's stand, at the centre and by the wall;
    the reach check goes
  - a view that does not go: turned about the bowl to the nearest azimuth that does, logged (event overlook_fallback)
  - off (the default): food_detect_start as before; the tilted search (overlook_tilt_deg) kept on disk and the bowl
    read again 15 mm away slid onto, not searched again
(RAMMP_TEST_SITE=snorlax python3 tests/unit_capture_look.py)"""

from __future__ import annotations

import json
import math
import os
import time
import unittest
from unittest import mock

assert os.environ.get("RAMMP_TEST_SITE") == "snorlax", "RAMMP_TEST_SITE=snorlax python3 tests/unit_capture_look.py"
import fixture  # noqa: F401,E402
import numpy as np  # noqa: E402

from unit_tilt import DAY, an_arm, captured_a  # noqa: E402
from rammp_feeding import acquire as acq, reach, record, scene  # noqa: E402
from rammp_feeding.arm import MoveError  # noqa: E402
from rammp_feeding.config import cfg, state_dir  # noqa: E402
from rammp_feeding.fork import Hole  # noqa: E402
from unit_motion import setting  # noqa: E402

ALEX = [26.3, -36.21, 176.27, -99.17, 3.4, -72.14, 64.85]
BOWL, TABLE = (0.534, -0.174), 0.168
HOLE = Hole(np.array([0.6123, 0.0597, 0.2822]), np.array([0.1152, 0.9933, 0.0]), (0.0311, 0.0578), 0.046)
ON = dict(DAY, **{"workspace.table_height_m": TABLE, "workspace.overlook_from_capture": True,
                  "workspace.overlook_tilt_deg": 0.0, "utensil.pick.use": True,
                  "acquisition.break.use": True, "acquisition.break.turn_deg": -3.0,
                  "acquisition.scoop.turn_deg": -90.0, "acquisition.scoop.turn_after_tip_clears_m": 0.09,
                  "acquisition.scoop.lift_m": 0.17, "acquisition.scoop.end_over": "bowl_centre",
                  "acquisition.scoop.rot_exp": 1.0, "acquisition.scoop.waypoints": 80,
                  "acquisition.scoop.plan_level": True, "acquisition.plunge.bite_m": 0.030,
                  "acquisition.precheck.arm_links": True, "acquisition.precheck.holder_padding_m": 0.01})
PLACES = [BOWL, (0.58, -0.13), (0.49, -0.22)]


def bowl_at(xy):
    (state_dir() / "scene_state.json").write_text(json.dumps(dict(
        bowl_xy=list(xy), table_z=TABLE, bowl_top_z=TABLE + 0.056, rim_radius_m=0.055, t=time.time(), source="site",
        refined_by="the wrist camera")))


class Captured(unittest.TestCase):
    def setUp(self):
        f = state_dir() / "overlook.json"
        old = f.read_text()
        self.addCleanup(f.write_text, old)
        f.write_text(json.dumps(dict(joints_deg=ALEX, bowl_xy=list(BOWL), table_z=TABLE)))
        self._s = setting(ON)
        self._s.__enter__()
        self.addCleanup(self._s.__exit__, None, None, None)
        self._b = mock.patch.object(scene, "stand_box", lambda: scene.stand_outline(HOLE))
        self._b.__enter__()
        self.addCleanup(self._b.__exit__, None, None, None)
        for c in (scene._CAPTURED, scene._RESOLVED):
            c.clear()
        bowl_at(BOWL)
        record.session("test")
        self.robot, self.arm = an_arm()
        self.robot.fingers = 0.6
        self.arm.fingers = lambda: 0.6

    def test_the_posed_view(self):
        o, Rc = scene.camera_pose(self.arm, ALEX)
        ax = Rc[:, 2]
        self.assertAlmostEqual(math.degrees(math.acos(-ax[2])), 24.7, delta=0.3)
        b = np.array([*BOWL, TABLE])
        self.assertAlmostEqual(math.degrees(math.atan2(o[1] - b[1], o[0] - b[0])), 111.8, delta=0.5)
        self.assertAlmostEqual(float(np.linalg.norm(o - b)), 0.330, delta=0.003)
        u, v = self.arm.cam.pixel(Rc.T @ (b - o))
        self.assertLess(abs(float(u) - 320), 25)                          # (the still: the bowl low in the middle)
        self.assertGreater(float(v), 200)

    def test_three_bowl_positions_same_pixel_same_family_fast(self):
        o0, R0 = scene.camera_pose(self.arm, ALEX)
        px0 = np.array(self.arm.cam.pixel(R0.T @ (np.array([*BOWL, TABLE]) - o0)), float)
        t0 = time.monotonic()
        for xy in PLACES:
            bowl_at(xy)
            got = scene.capture_look(self.arm, xy)
            self.assertEqual(got["azimuth_deg"], 0.0)
            q = got["q"]
            self.assertTrue(all(np.sign(q[j]) == np.sign(ALEX[j]) for j in (3, 5)), q)
            o, Rc = scene.camera_pose(self.arm, q)
            px = np.array(self.arm.cam.pixel(Rc.T @ (np.array([*xy, TABLE]) - o)), float)
            self.assertLess(float(np.linalg.norm(px - px0)), 2.0, (xy, px, px0))
            self.assertIsNone(reach.chain(self.arm, xy))
        self.assertLess(time.monotonic() - t0, 1.5)
        self.assertEqual(scene.overlook_joints(self.arm, PLACES[-1]), q)          # (cached: the same look)

    def test_over_turns_down_keeping_the_roll_and_the_chain_passes_the_precheck_with_the_stand(self):
        routes = []
        for xy in PLACES:
            bowl_at(xy)
            q = scene.overlook_joints(self.arm)
            self.robot.raw = np.radians(q)
            _, Rl = self.arm.tool(q)
            r = 0.04
            for at in (xy, (xy[0] + r, xy[1]), (xy[0], xy[1] - r)):
                self.robot.raw = np.radians(q)
                tg = scene.target_goal(self.arm, q, at)
                Rg = np.array(tg["tool_goal_rot"])
                self.assertLess(self.arm.tilt(Rg), 0.5)
                self.assertAlmostEqual(float(np.degrees(np.linalg.norm(
                    __import__("rammp_feeding.geometry", fromlist=["rot_log"]).rot_log(Rg @ Rl.T)))),
                    self.arm.tilt(Rl), delta=0.5)                                 # (the least turn: its roll kept)
                acq.over(self.arm, tg)
                tip = self.arm.tip()
                self.assertLess(math.hypot(tip[0] - at[0], tip[1] - at[1]), 0.002)
                T0, R0 = self.arm.tool()
                floor = TABLE + float(cfg.bowl.floor_above_table_m) + float(cfg.utensil.punch_floor_margin_m)
                down = float((T0 + R0 @ self.arm.tip_tool)[2]) - floor
                plunge, why = self.arm.homotopy(self.arm.q(), lambda s: (T0 - np.array([0, 0, down * s]), R0),
                                                int(math.ceil(down / 0.006)))
                self.assertIsNotNone(plunge, why)
                brk, sc = acq.after_plunge(self.arm, plunge[-1], T0 - np.array([0, 0, down]), R0, acq.Food(0.03, 0.0))
                routes.append("planned" if "goal" in sc else "continuation")
                with self.assertLogs("rammp", "INFO") as logs:
                    acq.precheck(self.arm, [("plunge", plunge)] + acq.after_parts(self.arm, brk, sc), "the plunge")
                line = [m for m in logs.output if "checked before the plunge" in m][-1]
                self.assertRegex(line, r"the wrist and gripper \d+ mm from fork_stand")
                self.assertGreater(int(line.split(" mm from fork_stand")[0].rsplit(" ", 1)[1]), 30)
        self.assertEqual(routes[:3], ["continuation"] * 3)                # (today's bowl: the scoop as it runs)

    def test_a_view_that_does_not_go_turns_to_the_nearest_azimuth_that_does(self):
        real = scene.captured_goal

        def blocked(arm, xy=None, az=0.0):                      # (straight on: out of reach -- a stand in the way)
            T, R = real(arm, xy, az)
            return (T + np.array([0.0, 0.0, 2.0]), R) if az == 0.0 else (T, R)
        events = []
        with mock.patch.object(scene, "captured_goal", blocked), \
                mock.patch.object(record, "event", lambda kind, **kw: events.append((kind, kw))), \
                self.assertLogs("rammp", "WARNING") as logs:
            got = scene.capture_look(self.arm, BOWL)
        self.assertEqual(abs(got["azimuth_deg"]), 15.0)
        self.assertRegex("\n".join(logs.output), r"turned [+-]15 deg about the bowl instead")
        self.assertEqual([k for k, _ in events], ["overlook_fallback"])

    def test_the_fork_held_and_a_fork_look_reading_each_look_lifted_and_found_fast(self):
        """2026-12-07 02:16 on the robot: the bowl read from fork_look (its error 0.03 m: the floor over the bowl 0.269)
        with the fork held put the tines at 0.257, "the tip under our floor" at every azimuth, and the sweep and the
        reach search took 60 s to refuse. Now: backed off along the camera's line of sight to the bowl, each in well under a second."""
        o0, R0 = scene.camera_pose(self.arm, ALEX)
        px0 = np.array(self.arm.cam.pixel(R0.T @ (np.array([*BOWL, TABLE]) - o0)), float)
        for xy in ((0.545, -0.077), BOWL, (0.48, -0.18)):
            (state_dir() / "scene_state.json").write_text(json.dumps(dict(
                bowl_xy=list(xy), table_z=TABLE, bowl_top_z=TABLE + 0.056, rim_radius_m=0.055, t=time.time(),
                source="fork_look")))
            self.assertAlmostEqual(scene.workspace()["error_m"], 0.03)
            scene._CAPTURED.clear()
            T, R = scene.captured_goal(self.arm, xy)
            tip = T + R @ self.arm.tip_tool
            self.assertLess(tip[2], scene.tip_floor(tip[0], tip[1]))                # (as posed: under our floor)
            t0 = time.monotonic()
            with self.assertLogs("rammp", "INFO") as logs:
                got = scene.capture_look(self.arm, xy)
            self.assertLess(time.monotonic() - t0, 0.3)
            self.assertEqual(got["azimuth_deg"], 0.0)
            self.assertGreater(got["lifted_m"], 0.005)
            self.assertLess(got["lifted_m"], 0.03)
            self.assertRegex("\n".join(logs.output), r"\d+ mm further back from it")
            tip = self.arm.tip(got["q"])
            self.assertGreaterEqual(tip[2], scene.tip_floor(tip[0], tip[1]))
            o, Rc = scene.camera_pose(self.arm, got["q"])
            px = np.array(self.arm.cam.pixel(Rc.T @ (np.array([*xy, TABLE]) - o)), float)
            self.assertLess(float(np.linalg.norm(px - px0)), 1.0)                   # (backed off along its sight line)
            t0 = time.monotonic()
            self.assertIsNone(reach.chain(self.arm, xy))
            self.assertLess(time.monotonic() - t0, 0.5)

    def test_the_offset_is_the_bowls_and_the_tables_move(self):
        T0, R0 = self.arm.tool(ALEX)
        for xy, tz in (((0.545, -0.077), TABLE), ((0.48, -0.18), TABLE), ((0.60, -0.10), TABLE + 0.015)):
            with setting({"workspace.table_height_m": tz}):
                T, R = scene.captured_goal(self.arm, xy)
            np.testing.assert_allclose(T - T0, [xy[0] - BOWL[0], xy[1] - BOWL[1], tz - TABLE], atol=1e-12)
            np.testing.assert_allclose(R, R0, atol=1e-12)

    def test_the_reach_search_stops_within_its_budget(self):
        def slow(arm, xy):
            time.sleep(0.05)
            return "no"
        t0 = time.monotonic()
        with setting({"reach.search_s": 0.5}), self.assertLogs("rammp", "WARNING") as logs:
            self.assertIsNone(reach.nearest(self.arm, BOWL, goes=slow))
        tries = int(round(float(reach.cfg.reach.max_m) / float(reach.cfg.reach.step_m)))
        self.assertLess(time.monotonic() - t0, 0.8 + 0.05 * tries)   # (then the bowl straight nearer, one try a step)
        self.assertRegex("\n".join(logs.output), "straight nearer tried on")

    def test_out_of_time_the_bowl_straight_nearer_is_still_found(self):
        """2026-12-08 02:24: the rings ran out of time at 4 cm and the user was told no move within 30 cm; the bowl
        straight nearer, tried on, finds the move the next start found in 1.8 s."""
        def slow(arm, xy):
            time.sleep(0.05)
            return None if xy[0] <= BOWL[0] - 0.079 else "no"
        with setting({"reach.search_s": 0.2}), self.assertLogs("rammp", "WARNING"):
            move = reach.nearest(self.arm, BOWL, goes=slow)
        self.assertIsNotNone(move)
        self.assertAlmostEqual(move[1], 0.0)
        self.assertLess(move[0], -0.079)

    def test_a_reading_whose_look_does_not_go_is_read_again_from_where_the_view_was_posed(self):
        from rammp_feeding import cli
        far = (0.95, -0.40)
        bowl_at(far)
        goals = []
        self.arm.travel = lambda goal, label, **k: goals.append((label, list(goal)))

        def refine(robot, arm):                                    # (the wrist camera: the bowl where it really is)
            bowl_at(BOWL)
        with mock.patch("rammp_feeding.scene_camera.refine", refine), \
                mock.patch("rammp_feeding.scene_camera.skip_wrist_look", lambda: None), \
                self.assertLogs("rammp", "WARNING") as logs:
            cli.detect(self.robot, self.arm)
        self.assertRegex("\n".join(logs.output), r"looking from where the view was posed")
        self.assertEqual([g[0] for g in goals], ["to look at the bowl", "to food_detect_start"])
        np.testing.assert_allclose(goals[0][1], scene.overlook_joints(self.arm, BOWL), atol=1e-9)

    def test_no_reference_in_the_capture_is_said(self):
        (state_dir() / "overlook.json").write_text(json.dumps(dict(joints_deg=ALEX)))
        with self.assertRaisesRegex(RuntimeError, "overlook.json has no bowl_xy and table_z"):
            scene.capture_look(self.arm, BOWL)


class Off(unittest.TestCase):
    """from_capture off: food_detect_start as before; the tilted search kept on disk, a re-read bowl slid onto."""

    def setUp(self):
        self._s = setting(dict(DAY, **{"workspace.overlook_from_capture": False}))
        self._s.__enter__()
        self.addCleanup(self._s.__exit__, None, None, None)
        self._c = captured_a()
        self._c.__enter__()
        self.addCleanup(self._c.__exit__, None, None, None)
        for c in (scene._SEARCHED, scene._RESOLVED, scene._LAST_LOOK):
            c.clear()
        f = scene._search_file()
        if f.exists():
            f.unlink()
        bowl_at((0.558, -0.171))
        self.robot, self.arm = an_arm()

    def test_straight_down_unchanged(self):
        from unit_tilt import old_goal
        with setting({"workspace.overlook_tilt_deg": 0.0}):
            T, R = scene.overlook_goal(self.arm)
            T0, R0 = old_goal(self.arm)
            self.assertLess(float(np.abs(T - T0).max()), 1e-9)
            self.assertLess(float(np.abs(R - R0).max()), 1e-9)
            self.assertFalse(scene.tilted_look())

    def test_the_search_kept_on_disk_and_a_reread_bowl_slid_onto(self):
        xy = (0.558, -0.171)
        with setting({"workspace.overlook_tilt_deg": 25.0}):
            first = scene.overlook_search(self.arm, xy)
            self.assertTrue(scene._search_file().exists())
            scene._SEARCHED.clear()
            with mock.patch.object(scene, "look_seeds", side_effect=AssertionError("searched again")):
                again = scene.overlook_search_at(self.arm, xy)                    # (a restart: from the file)
            self.assertEqual(again["azimuth_deg"], first["azimuth_deg"])
            self.assertLess(float(np.abs(np.subtract(again["q"], first["q"])).max()), 1e-6)
            with mock.patch.object(scene, "overlook_search_at", side_effect=AssertionError("searched again")):
                slid = scene.overlook_search(self.arm, (xy[0] + 0.012, xy[1] - 0.009))   # (read again 15 mm off)
            self.assertEqual(slid["azimuth_deg"], first["azimuth_deg"])
            self.assertTrue(slid["slid"])


if __name__ == "__main__":
    unittest.main()
