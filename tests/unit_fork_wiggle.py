"""Food on the fork right after the pick-up (rammp_feeding/fork_wiggle.py, food_check.wiggle), offline on Snorlax's
model and real wrist frames (tests/data/fork_wiggle, no faces):

  - the 2026-12-05 bags' stretches (grey crops round the tips, 10 fps): each empty approach scored against the other
    bag's -- empty (0 px); each cube's transit -- food (hundreds of px); an empty fork's 4-5 px move over the bowl,
    cubes behind -- unsure (too few moving pairs: the gate)
  - a seated meal's lift and swing start (2 Hz crops, the room behind): the two empty stabs 0 px against each other;
    a piece sitting low on the tines and a firm one over empty_max_px against either -- never empty
  - the turn from the lift's end of that meal (its joints): about the vertical (the camera within 45 deg of level),
    out and back to the same joints, the camera's centre held, every joint under max_dps and the arm's acceleration
    cap, the food's acceleration under 0.05 g, the joints' margin kept; from food_detect_start: the level axis; near
    a joint's limit refused, nothing moved, and check says unsure
  - the frames meanwhile: every frame of a 15 fps stand-in camera, a late one counted
  - check end to end with the turn's frames stood in by the bags': the verdict, the log line, the run record's
    wiggle.json and strip, food_check.LAST
(RAMMP_TEST_SITE=snorlax python3 tests/unit_fork_wiggle.py)"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

assert os.environ.get("RAMMP_TEST_SITE") == "snorlax", "RAMMP_TEST_SITE=snorlax python3 tests/unit_fork_wiggle.py"
import fixture  # noqa: F401,E402  (the test site: before rammp_feeding is imported)
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from fake_robot import FakeRobot, Scene  # noqa: E402
from rammp_feeding import food_check, fork_wiggle as fw, record, scene  # noqa: E402
from rammp_feeding.arm import Arm  # noqa: E402
from rammp_feeding.config import cfg, state_dir  # noqa: E402
from unit_motion import setting  # noqa: E402

DATA = Path(__file__).resolve().parent / "data" / "fork_wiggle"
INDEX = json.loads((DATA / "index.json").read_text())
TIP = np.array(INDEX["tip_px"]) - np.array(INDEX["origin"])            # (the bags' crops)
MEAL_TIP = np.array([82.0, 110.0])                                     # (the meal's crops: box 248, 230)
LIFT = [90.045, -76.325, 142.454, -102.311, 8.986, -66.97, 169.77]     # 20261206_224934_meal, the swing's start
W = cfg.food_check.wiggle


def frames(name: str) -> list:
    return [np.asarray(Image.open(p)) for p in sorted((DATA / name).glob("*.jpg"))]


def bag(name: str, ref=None) -> dict:
    return fw.analyse(frames(name), INDEX["stretches"][name]["t"], None, tip_px=TIP, ref_rigid=ref)


def robot_at(q):
    sc = Scene(table_z=0.145, bowl_xy=(0.60, -0.15), bowl_radius=0.045, rim_height=0.08, piece_xy=(0.60, -0.15))
    (state_dir() / "scene_state.json").write_text(json.dumps(dict(
        bowl_xy=list(sc.bowl_xy), table_z=sc.table_z, bowl_top_z=sc.table_z + sc.rim_height,
        rim_radius_m=sc.bowl_radius, t=time.time())))
    robot = FakeRobot(sc, q)
    return robot, Arm(robot)


class Frames(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = {"stab2": bag("stab3_empty_approach")["rigid"], "stab3": bag("stab2_empty_approach")["rigid"]}

    def verdict(self, name):
        a = bag(name, self.ref[name[:5]])
        return fw.judge(a["excess"] or 0, a["n_moving"], True)[0], a

    def test_empty_approaches_are_empty(self):
        for name in ("stab2_empty_approach", "stab3_empty_approach"):
            v, a = self.verdict(name)
            self.assertEqual(v, fw.EMPTY, name)
            self.assertEqual(a["excess"], 0, name)
            self.assertGreaterEqual(a["n_moving"], 10, name)

    def test_cubes_in_transit_are_food(self):
        for name in ("stab2_cube_transit", "stab3_cube_transit"):
            v, a = self.verdict(name)
            self.assertEqual(v, fw.FOOD, name)
            self.assertGreater(a["excess"], 300, name)

    def test_too_little_motion_is_unsure(self):
        v, a = self.verdict("stab3_empty_small_move")
        self.assertEqual(v, fw.UNSURE)
        self.assertLess(a["n_moving"], int(W.min_pairs))
        self.assertGreater(a["excess"], int(W.empty_max_px))      # (the score alone would have said food: the gate)

    def test_the_background_motion_read_from_the_image(self):
        a = bag("stab2_cube_transit")
        got = [d for d in a["px"] if d is not None]
        self.assertGreater(len(got), 14)
        self.assertTrue(6.0 <= float(np.median(got)) <= 12.0, got)  # (LK on the same frames: 7.7 px/frame median)

    def test_a_meal_lift_low_piece_is_never_empty(self):
        roi = fw.roi_box((160, 160), MEAL_TIP, [int(v) for v in W.box_px])
        rig = {}
        for name in INDEX["meal"]["stretches"]:
            g = [fw.gray(f) for f in frames(name)]
            rig[name] = fw.rigid_map(g, [(i, i + 1) for i in range(len(g) - 1)], roi, float(W.gmin),
                                     float(W.rigid_px_per_frame))
        n = lambda a, b: fw.excess(rig[a], rig[b], roi, int(W.ref_dilate_px))[0]   # noqa: E731
        self.assertEqual(n("meal_empty_a", "meal_empty_b"), 0)
        self.assertEqual(n("meal_empty_b", "meal_empty_a"), 0)
        for piece in ("meal_piece_low", "meal_piece_firm"):
            for ref in ("meal_empty_a", "meal_empty_b"):
                self.assertGreater(n(piece, ref), 3 * int(W.empty_max_px), (piece, ref))
        self.assertGreater(n("meal_piece_firm", "meal_empty_a"), int(W.small_max_px))

    def test_judge(self):
        self.assertEqual(fw.judge(0, 9, True)[0], fw.EMPTY)
        self.assertEqual(fw.judge(int(W.empty_max_px) + 1, 9, True)[0], fw.SMALL)
        self.assertEqual(fw.judge(int(W.small_max_px), 9, True)[0], fw.FOOD)
        self.assertEqual(fw.judge(500, int(W.min_pairs) - 1, True)[0], fw.UNSURE)
        self.assertEqual(fw.judge(0, 9, False)[0], fw.UNSURE)


class Turn(unittest.TestCase):
    def test_from_the_lift_end_about_the_vertical(self):
        robot, arm = robot_at(LIFT)
        p = fw.plan(arm)
        self.assertEqual([round(v, 3) for v in p["axis"]], [0.0, 0.0, 1.0])
        P = np.array(p["path"])
        self.assertLess(np.abs(P[-1] - P[0]).max(), 1e-3)          # (back where it started: the swing plans from there)
        centre = [scene.camera_pose(arm, q)[0] for q in P]
        self.assertLess(max(np.linalg.norm(c - centre[0]) for c in centre), 0.001)
        R0 = scene.camera_pose(arm, P[0])[1]
        turned = max(math.degrees(math.acos(min(1.0, (np.trace(R0.T @ scene.camera_pose(arm, q)[1]) - 1) / 2)))
                     for q in P)
        self.assertAlmostEqual(turned, float(W.amplitude_deg), delta=0.1)
        h = p["durations"][0]
        V = np.diff(P, axis=0) / h
        A = np.diff(np.vstack([np.zeros(7), V, np.zeros(7)]), axis=0) / h
        self.assertLessEqual(np.abs(V).max(), float(W.max_dps) + 1e-6)
        self.assertLessEqual(np.abs(A).max(), float(cfg.motion.joint_accel_dps2) + 1e-6)
        self.assertLess(p["tip_accel_g"], 0.05)
        self.assertGreaterEqual(p["margin_deg"], float(W.joint_margin_deg))
        self.assertLess(p["period"] * p["cycles"], 2.0)
        sys.stderr.write("\n  the lift's end: %.2f s, joints moved %s deg, the food %.3f g, %.1f deg from a limit"
              % (p["period"] * p["cycles"], p["joints_moved_deg"], p["tip_accel_g"], p["margin_deg"]) + "\n")
        arm.run(p["path"], "the wiggle", durations=p["durations"])
        self.assertLess(np.abs(np.array(arm.q()) - np.array(LIFT)).max(), 0.05)

    def test_from_food_detect_start_about_the_level(self):
        robot, arm = robot_at(LIFT)
        robot, arm = robot_at(scene.overlook_joints(arm))
        p = fw.plan(arm)
        self.assertAlmostEqual(p["axis"][2], 0.0, places=6)
        sys.stderr.write("\n  food_detect_start: %.2f s, joints moved %s deg\n"
                         % (p["period"] * p["cycles"], p["joints_moved_deg"]))

    def test_near_a_limit_refused_nothing_moved_and_unsure(self):
        q = list(LIFT)
        q[5] = math.copysign(arm_limit(5) - 2.0, q[5])               # (joint 6 two degrees from its limit)
        robot, arm = robot_at(q)
        with self.assertRaises(fw.Refused):
            fw.plan(arm)
        fw._ref.update(rigid=np.zeros((400, 640), bool), tip_px=[330.0, 340.0], t=0)
        try:
            with setting({"food_check.wiggle.use": True}), self.assertLogs("rammp", "INFO") as logs:
                v, n, why = fw.check(robot, arm)
        finally:
            fw.forget()
        self.assertEqual(v, fw.UNSURE)
        self.assertEqual(robot.moves, [])
        self.assertIn("UNSURE", "\n".join(logs.output))


def arm_limit(j: int) -> float:
    robot, arm = robot_at(LIFT)
    return float(arm.limits[j])


class Capture(unittest.TestCase):
    def test_every_frame_at_15_fps_and_a_late_one_counted(self):
        class Cam:
            def __init__(self):
                self.k, self.t0 = 0, time.time()

            def frame(self, after=0.0, wait_s=3.0):
                while True:                                  # (a frame every 1/15 s; the 6th 0.2 s late)
                    t = self.t0 + self.k / 15.0 + (0.2 if self.k >= 6 else 0.0)
                    if t > after:
                        break
                    self.k += 1
                time.sleep(max(0.0, t - time.time()))
                self.k += 1
                return t, np.full((4, 4, 3), self.k, np.uint8)
        c = fw.Capture(Cam()).start()
        time.sleep(1.0)
        got = c.stop()
        times = [t for t, _ in got]
        self.assertGreaterEqual(len(got), 10)
        self.assertEqual(len(set(times)), len(times))                # (no frame twice)
        self.assertEqual(fw._gaps(times, 15.0), 1)


class Check(unittest.TestCase):
    def test_end_to_end_with_the_bags_frames(self):
        robot, arm = robot_at(LIFT)
        plan = fw.plan(arm)
        offset = np.array(INDEX["origin"])

        def full(name):                                        # (the crops back at their place in a 640 x 400 frame)
            out = []
            for f in frames(name):
                im = np.zeros((400, 640, 3), np.uint8)
                im[offset[1]:offset[1] + f.shape[0], offset[0]:offset[0] + f.shape[1]] = f[..., None]
                out.append(im)
            return out

        def served(name):
            def run(robot_, arm_, label):
                return dict(frames=full(name), times=[1000.0 + t for t in INDEX["stretches"][name]["t"]], plan=plan,
                            t0=1000.0, error=None)
            return run
        tip = [float(v) for v in INDEX["tip_px"]]
        with setting({"food_check.wiggle.use": True, "food_check.use": True, "utensil.tip_px": tip}):
            record.session("meal")
            with mock.patch.object(fw, "run", served("stab3_empty_approach")):
                self.assertTrue(fw.take_reference(robot, arm))
            for name, want in (("stab2_empty_approach", fw.EMPTY), ("stab2_cube_transit", fw.FOOD)):
                with mock.patch.object(fw, "run", served(name)), self.assertLogs("rammp", "INFO") as logs:
                    v, n, why = fw.check(robot, arm)
                self.assertEqual(v, want, (name, n, why))
                line = [m for m in logs.output if "fork food after the lift (wiggle)" in m]
                self.assertEqual(len(line), 1)
                self.assertIn(want.upper(), line[0])
                self.assertEqual(food_check.LAST["verdict"], want)
            d = sorted(Path(record.here()).glob("wiggle_*_check"))[-1]
            saved = json.loads((d / "wiggle.json").read_text())
            self.assertEqual(saved["verdict"], fw.FOOD)
            self.assertGreater(saved["excess_px"], 300)
            self.assertGreaterEqual(saved["moving_pairs"], int(W.min_pairs))
            self.assertTrue((d / "strip.jpg").exists() and (d / "rigid.png").exists() and (d / "frame_00.jpg").exists())
            food_check.forget()
            self.assertFalse(fw.has_reference())


class Avoid(unittest.TestCase):
    """perception.avoid: the pieces near where a stab came up empty ranked after every other, said so in the "pieces
    ranked" lines; still taken when nothing else is left; forgotten once a piece comes up near there, and with age."""

    def ranked(self, *xys):
        import types
        from rammp_feeding import perception
        d = types.SimpleNamespace(score=0.9, box=[0, 0, 1, 1])
        return perception._kept_clear([dict(d=d, g=dict(xy=list(xy), top_z=0.2, height_z=0.2), score=10.0 - i,
                                            height_mm=0.0, wall_m=0.03, size_m=0.02, why="")
                                       for i, xy in enumerate(xys)])

    def test_kept_clear_then_forgotten(self):
        from rammp_feeding import perception
        perception.avoid_clear()
        self.assertEqual([r["g"]["xy"] for r in self.ranked((0.60, -0.15), (0.63, -0.15))],
                         [[0.60, -0.15], [0.63, -0.15]])
        perception.avoid((0.601, -0.149))
        got = self.ranked((0.60, -0.15), (0.63, -0.15))
        self.assertEqual([r["g"]["xy"] for r in got], [[0.63, -0.15], [0.60, -0.15]])
        self.assertIn("tried at", got[1]["why"])
        self.assertIn("skipped", got[1]["why"])
        self.assertEqual(got[1]["score"], 10.0 - float(cfg.perception.avoid_penalty))
        with self.assertLogs("rammp", "INFO") as logs:
            perception.log_ranked(got, {})
        self.assertIn("tried at", "\n".join(logs.output))
        only = self.ranked((0.605, -0.15))                         # (nothing else: still taken, the penalty kept)
        self.assertEqual(len(only), 1)
        perception.picked_near((0.61, -0.15))                      # (a piece came up from near there: clear)
        self.assertEqual(self.ranked((0.60, -0.15), (0.63, -0.15))[0]["g"]["xy"], [0.60, -0.15])
        perception.avoid((0.60, -0.15))
        for _ in range(int(cfg.perception.avoid_stabs)):
            perception.picked_bite()
        self.assertTrue(perception._AVOID)
        perception.picked_bite()                                   # (older than avoid_stabs stabs: the food moves)
        self.assertFalse(perception._AVOID)


if __name__ == "__main__":
    unittest.main()
