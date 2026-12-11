"""The poke (acquisition.sequence poke, rammp_feeding/poke.py), offline on Snorlax's arm model (RAMMP_TEST_SITE=snorlax):
  - planned from food_detect_start: one straight poke to the floor bound, fast_mps then slow_mps; rise ends upright
  - floor met early ends the poke and persists the floor; force above food stops it; stale force refuses before OVER
  - stopped mid-poke: Feeding._out_of_bowl rises straight out of the bowl first
  - through Feeding._feed_loop: planned ahead while the question is up and run at the press with no new look
(RAMMP_TEST_SITE=snorlax python3 tests/unit_poke.py)"""

from __future__ import annotations

import json
import math
import os
import threading
import time
import types
import unittest
from unittest import mock

assert os.environ.get("RAMMP_TEST_SITE") == "snorlax", "RAMMP_TEST_SITE=snorlax python3 tests/unit_poke.py"
import fixture  # noqa: F401,E402
import numpy as np  # noqa: E402

import unit_engine  # noqa: F401,E402
from fake_robot import FakeRobot, Scene  # noqa: E402
from rammp_feeding import engine, poke, record, scene, sensing  # noqa: E402
from rammp_feeding.arm import Arm, MoveError  # noqa: E402
from rammp_feeding.config import read_json, state_dir  # noqa: E402
from unit_motion import setting  # noqa: E402

BOWL = (0.558, -0.171)
TABLE, RIM_R, RIM_H = 0.168, 0.055, 0.056
A = [60.0, 2.587, -179.87, -53.151, -26.87, -106.363, -161.678]
TIP = [0.0087, 0.0014, 0.1211]
DAY = {"workspace.table_height_m": TABLE, "bowl.floor_above_table_m": 0.01, "utensil.punch_floor_margin_m": 0.004,
       "bowl.rim_radius_m": RIM_R, "bowl.height_m": RIM_H, "workspace.overlook_camera_height_m": 0.35}
POKE = dict(DAY, **{"acquisition.sequence": "poke", "acquisition.scoop.use": True,
                    "acquisition.scoop.turn_after_tip_clears_m": 0.09, "acquisition.scoop.turn_deg": -90.0,
                    "acquisition.break.turn_deg": -3.0, "acquisition.scoop.lift_m": 0.17,
                    "acquisition.scoop.end_over": "bowl_centre"})
BOUND = TABLE + 0.01 + 0.004
UP = np.r_[0.0, 0.0, 1.0, 0, 0, 0]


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


def target(arm, q, xy=BOWL, top=TABLE + 0.03):
    t = dict(scene.target_goal(arm, q, xy))
    t["piece"] = dict(xy=list(xy), top_z=top)
    return t


class Site(unittest.TestCase):
    def setUp(self):
        self._s = setting(POKE)
        self._s.__enter__()
        self.addCleanup(self._s.__exit__, None, None, None)
        self._c = captured_a()
        self._c.__enter__()
        self.addCleanup(self._c.__exit__, None, None, None)
        read_at(BOWL)
        scene._RESOLVED.clear()
        record.session("test")
        self.robot, self.arm = an_arm()
        self.q = scene.overlook_joints(self.arm)
        self.robot.raw = np.radians(self.q)

    def tips(self, since: int = 0) -> np.ndarray:
        out = []
        for g in self.robot.goals[since:]:
            for p in g["positions"]:
                q = list(np.degrees(p))
                out.append([*self.arm.tip(q), self.arm.tilt(self.arm.tool(q)[1])])
        return np.array(out)


class Plan(Site):
    def test_one_straight_poke_to_the_floor_bound_and_the_rise_to_the_top_pose(self):
        p = poke.plan(self.robot, self.arm, target(self.arm, self.q))
        self.assertAlmostEqual(p["bound"], BOUND, places=6)
        end = self.arm.tip(p["poke"][-1])
        self.assertAlmostEqual(float(end[2]), BOUND, delta=0.001)
        tops = [float(self.arm.tip(q)[2]) for q in p["poke"]]
        self.assertTrue(all(b <= a + 1e-6 for a, b in zip(tops, tops[1:])), "not straight down")
        xy = np.array([self.arm.tip(q)[:2] for q in p["poke"]])
        self.assertLess(float(np.abs(xy - xy[0]).max()), 0.001)
        dz = -np.diff(tops)
        v = dz / np.asarray(p["durations"])
        self.assertAlmostEqual(float(v.max()), 0.12, delta=0.005)
        last = np.cumsum(dz[::-1])[::-1] <= 0.015
        self.assertLess(float(v[last].max()), float(poke.K("slow_mps", 0.08)) + 0.001)
        top = self.arm.tip(p["rise"][-1])
        self.assertAlmostEqual(float(top[2]), TABLE + RIM_H + 0.09, delta=0.001)
        self.assertLess(self.arm.tilt(self.arm.tool(p["rise"][-1])[1]), 0.5)
        tilts = [math.degrees(math.acos(min(1.0, abs(float(self.arm.tool(q)[1][2, 2]))))) for q in p["rise"]]
        self.assertAlmostEqual(max(tilts), 3.0, delta=0.4)

    def test_the_poke_runs_without_an_under_tip_read(self):
        p = poke.plan(self.robot, self.arm, target(self.arm, self.q))
        with mock.patch("rammp_feeding.acquire.measure", side_effect=AssertionError("an under-tip read")):
            got = poke.run(self.robot, self.arm, p)
        self.assertFalse(got["floor_met"])
        self.assertAlmostEqual(float(self.arm.tip()[2]), TABLE + RIM_H + 0.09, delta=0.002)
        self.assertAlmostEqual(float(self.tips()[:, 2].min()), BOUND, delta=0.001)

    def test_the_floor_met_early_ends_the_poke_and_is_kept(self):
        floor = BOUND + 0.015
        self.robot.wrench_fn = lambda r: (float(poke.K("in_food_n", 20.0)) + 4.0) * UP if self.arm.tip(r.joints())[2] < floor else np.zeros(6)
        p = poke.plan(self.robot, self.arm, target(self.arm, self.q, top=floor + 0.012))
        got = poke.run(self.robot, self.arm, p)
        self.assertTrue(got["floor_met"])
        kept = read_json(state_dir() / "scene_state.json")["bowl_floor_touched"]["z"]
        self.assertAlmostEqual(kept, floor, delta=0.004)
        self.assertAlmostEqual(poke.floor_bound(), kept + 0.004, places=6)

    def test_a_force_above_the_food_stops_it(self):
        over_food = TABLE + 0.06
        self.robot.wrench_fn = lambda r: 5.0 * UP if self.arm.tip(r.joints())[2] < over_food else np.zeros(6)
        p = poke.plan(self.robot, self.arm, target(self.arm, self.q))
        with self.assertRaisesRegex(MoveError, "back against the way it goes.*above the food"):
            poke.run(self.robot, self.arm, p)

    def test_a_stale_force_estimate_refuses_before_over(self):
        p = poke.plan(self.robot, self.arm, target(self.arm, self.q))
        self.robot.wrench_fn = lambda r: np.full(6, np.nan)
        with self.assertRaises(MoveError):
            poke.run(self.robot, self.arm, p)
        self.assertEqual(self.robot.goals, [])


class OutOfBowl(Site):
    def test_stopped_mid_poke_the_put_back_rises_out_of_the_bowl_first(self):
        p = poke.plan(self.robot, self.arm, target(self.arm, self.q))
        self.robot.raw = np.radians(p["poke"][2 * len(p["poke"]) // 3])
        tip0 = self.arm.tip()
        self.assertLess(float(tip0[2]), scene.tip_floor(float(tip0[0]), float(tip0[1])))
        engine.Feeding._out_of_bowl(self.arm)
        tip = self.arm.tip()
        self.assertGreaterEqual(float(tip[2]), scene.tip_floor(float(tip[0]), float(tip[1])) - 1e-3)
        self.assertLess(float(np.hypot(*(tip[:2] - tip0[:2]))), 0.003)

    def test_clear_of_the_bowl_nothing_moves(self):
        n = len(self.robot.goals)
        engine.Feeding._out_of_bowl(self.arm)
        self.assertEqual(len(self.robot.goals), n)


class Loop(Site):
    def test_planned_before_the_press_then_poked_with_no_new_look(self):
        e = engine.Feeding.__new__(engine.Feeding)
        e._meal, e._holding, e._run_ui = True, False, None
        e.arm = types.SimpleNamespace(gripper_state=lambda: types.SimpleNamespace(position=0.6, present=True))
        looks, asked, events, level_at = [], [], [], []
        real = sensing.configured()

        def look(robot, arm, out):
            looks.append(threading.current_thread().name)
            return target(arm, arm.q())
        s = sensing.Sensing(**dict(real.__dict__, target=look,
                                   under=mock.Mock(side_effect=AssertionError("an under-tip read"))))

        def ask(message, buttons, timeout_s):
            asked.append(message)
            if len(asked) > 1:
                return "finish"
            prep = getattr(e, "_prep", None)
            t0 = time.time()
            while prep is not None and prep.plans == 0 and time.time() - t0 < 10:
                time.sleep(0.01)
            return "feed"
        ui = types.SimpleNamespace(ask=ask, connected=True)
        ctx = types.SimpleNamespace(checkpoint=lambda: None, progress=lambda *a, **k: None)
        rec = record.event
        real_level = poke.level

        def level(arm):
            level_at.append(len(self.robot.goals))
            return real_level(arm)

        with mock.patch.object(sensing, "now", lambda: s), \
                mock.patch.object(poke, "level", level), \
                mock.patch.object(record, "event", lambda k, **kw: (events.append((k, kw)), rec(k, **kw))[1]), \
                mock.patch.object(engine.Feeding, "_deliver", return_value=0), \
                mock.patch.object(engine.Feeding, "_after_delivery", return_value={"bite_taken": True}), \
                mock.patch.object(engine.Feeding, "_ask_label", return_value=None):
            got = e._feed_loop(self.robot, self.arm, ctx, lambda *a: None, ui)
        self.assertEqual(got["bites"], 1)
        self.assertEqual(looks, ["poke_prepare"])
        ready = [kw for k, kw in events if k == "poke_ready"]
        self.assertEqual([r["ahead"] for r in ready], [True])
        self.assertEqual(len(level_at), 1)
        self.assertAlmostEqual(float(self.tips()[:, 2].min()), BOUND, delta=0.001)


if __name__ == "__main__":
    unittest.main()
