"""The poke (acquisition.sequence poke, rammp_feeding/poke.py), offline on Snorlax's arm model and 2026-12-06's
overlook (RAMMP_TEST_SITE=snorlax, as tests/unit_tilt.py), with workspace.overlook_tilt_deg 0 and 25:
  - planned from food_detect_start: one straight poke to the floor bound (table + floor_above_table_m +
    punch_floor_margin_m), fast_mps to slow_zone_m above it then slow_mps; the rise ends with the fork straight down,
    the tips turn_after_tip_clears_m over the bowl's top, tilted tilt_deg on the way about the tips (no break, no
    under-tip depth read)
  - the floor met early (a table higher than the site's) ends the poke there (event poke_floor), the floor kept for the
    meal, and the rise goes on from there; a force above the food stops it; a stale force estimate refuses it before
    OVER, nothing moved
  - through the real bite loop (Feeding._feed_loop -> _feed -> _pick_checked -> _poke_up): planned while the question
    is up and run at the press with no new look; a plan gone stale (the view changed) looked at and planned again at
    the press; the wiggle's empty verdicts retried (fork_wiggle's own loop) with the fork kept straight down over the
    bowl until the food verdict, then turned level
(RAMMP_TEST_SITE=snorlax python3 tests/unit_poke.py)"""

from __future__ import annotations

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

import unit_engine  # noqa: F401,E402  (its stubs of the engine library, before rammp_feeding.engine)
from unit_tilt import BOWL, DAY, RIM_H, TABLE, an_arm, captured_a, read_at  # noqa: E402
from rammp_feeding import engine, poke, record, scene, sensing  # noqa: E402
from rammp_feeding.arm import MoveError  # noqa: E402
from rammp_feeding.config import cfg, read_json, state_dir  # noqa: E402
from unit_motion import setting  # noqa: E402

POKE = dict(DAY, **{"acquisition.sequence": "poke", "acquisition.scoop.turn_after_tip_clears_m": 0.09,
                    "acquisition.scoop.turn_deg": -90.0, "acquisition.break.turn_deg": -3.0,
                    "acquisition.scoop.lift_m": 0.17, "acquisition.scoop.end_over": "bowl_centre"})
BOUND = TABLE + 0.01 + 0.004
UP = np.r_[0.0, 0.0, 1.0, 0, 0, 0]


def target(arm, q, xy=BOWL, top=TABLE + 0.03):
    t = dict(scene.target_goal(arm, q, xy))
    t["piece"] = dict(xy=list(xy), top_z=top)
    return t


class Site(unittest.TestCase):
    tilt = 0.0

    def setUp(self):
        self._s = setting(dict(POKE, **{"workspace.overlook_tilt_deg": self.tilt}))
        self._s.__enter__()
        self.addCleanup(self._s.__exit__, None, None, None)
        self._c = captured_a()
        self._c.__enter__()
        self.addCleanup(self._c.__exit__, None, None, None)
        read_at(BOWL)
        scene._RESOLVED.clear()
        getattr(scene, "_SEARCHED", {}).clear()
        record.session("test")
        self.robot, self.arm = an_arm()
        self.q = scene.overlook_joints(self.arm)
        self.robot.raw = np.radians(self.q)

    def tips(self, since: int = 0) -> np.ndarray:
        """Every commanded waypoint's tip and the fork's tilt off straight down (deg), from goal `since` on."""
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
        self.assertAlmostEqual(float(v.max()), 0.12, delta=0.005)                 # fast_mps
        last = np.cumsum(dz[::-1])[::-1] <= 0.015                                  # (the last 15 mm)
        self.assertLess(float(v[last].max()), 0.0305)                              # slow_mps there
        top = self.arm.tip(p["rise"][-1])
        self.assertAlmostEqual(float(top[2]), TABLE + RIM_H + 0.09, delta=0.001)
        self.assertLess(self.arm.tilt(self.arm.tool(p["rise"][-1])[1]), 0.5)       # straight down at the top
        tilts = [math.degrees(math.acos(min(1.0, abs(float(self.arm.tool(q)[1][2, 2]))))) for q in p["rise"]]
        self.assertAlmostEqual(max(tilts), 3.0, delta=0.4)                         # the break's 3 deg, in the rise
        self.assertLess(sum(p["durations"]), 2.0)
        self.assertLess(sum(p["rise_durations"]), 2.2)

    def test_the_poke_runs_without_an_under_tip_read(self):
        p = poke.plan(self.robot, self.arm, target(self.arm, self.q))
        with mock.patch("rammp_feeding.acquire.measure", side_effect=AssertionError("an under-tip read")):
            got = poke.run(self.robot, self.arm, p)
        self.assertFalse(got["floor_met"])
        tip = self.arm.tip()
        self.assertAlmostEqual(float(tip[2]), TABLE + RIM_H + 0.09, delta=0.002)
        self.assertLess(self.arm.tilt(self.arm.tool()[1]), 0.5)
        t = self.tips()
        self.assertAlmostEqual(float(t[:, 2].min()), BOUND, delta=0.001)

    def test_the_floor_met_early_ends_the_poke_and_is_kept(self):
        floor = BOUND + 0.015                                                     # the table 15 mm higher than set
        self.robot.wrench_fn = lambda r: 12.0 * UP if self.arm.tip(r.joints())[2] < floor else np.zeros(6)
        p = poke.plan(self.robot, self.arm, target(self.arm, self.q, top=floor + 0.012))   # (its top read by depth)
        got = poke.run(self.robot, self.arm, p)
        self.assertTrue(got["floor_met"])
        low = float(self.arm.tip(list(np.degrees(self.robot.goals[-1]["positions"][0])))[2])   # (the rise's start)
        self.assertGreater(low, floor - 0.004)                                     # stopped within ~4 mm (0.03 m/s)
        self.assertLess(low, floor)
        kept = read_json(state_dir() / "scene_state.json")["bowl_floor_touched"]["z"]
        self.assertAlmostEqual(kept, floor, delta=0.004)
        self.assertAlmostEqual(float(self.arm.tip()[2]), TABLE + RIM_H + 0.09, delta=0.002)   # the rise went on
        self.assertAlmostEqual(poke.floor_bound(), kept + 0.004, places=6)         # the next poke's bound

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
        self.assertEqual(self.robot.goals, [])                                     # nothing moved

    def test_the_view_compared_without_sam3(self):
        a = np.full((480, 640, 3), 120, np.uint8)
        b = a.copy()
        b[200:224, 300:324] = 220                                                  # a 20 mm piece moved
        noisy = np.clip(a + np.random.default_rng(1).normal(0, 3, a.shape), 0, 255)
        self.assertLess(poke.changed(poke.thumb(a), poke.thumb(noisy)), 1.0)
        self.assertGreater(poke.changed(poke.thumb(a), poke.thumb(b)), float(cfg.acquisition.poke.stale_grey))


class OutOfBowl(Site):
    """finish_feeding after Stop mid-poke (the 2026-12-07 Stop campaign): the tines in the bowl, every way back over
    the holder planned from there took the tip under our floor and the fork stayed held. The put-back now rises
    straight out of the bowl first (Feeding._out_of_bowl)."""

    def test_stopped_mid_poke_the_put_back_rises_out_of_the_bowl_first(self):
        p = poke.plan(self.robot, self.arm, target(self.arm, self.q))
        self.robot.raw = np.radians(p["poke"][2 * len(p["poke"]) // 3])
        tip0 = self.arm.tip()
        self.assertLess(float(tip0[2]), scene.tip_floor(float(tip0[0]), float(tip0[1])))
        engine.Feeding._out_of_bowl(self.arm)
        tip = self.arm.tip()
        self.assertGreaterEqual(float(tip[2]), scene.tip_floor(float(tip[0]), float(tip[1])) - 1e-3)
        self.assertLess(float(np.hypot(*(tip[:2] - tip0[:2]))), 0.003)        # (straight up)

    def test_clear_of_the_bowl_nothing_moves(self):
        n = len(self.robot.goals)
        engine.Feeding._out_of_bowl(self.arm)                                  # (at food_detect_start)
        self.assertEqual(len(self.robot.goals), n)


class PlanTilted(Plan):
    tilt = 25.0


class FakeUI:
    """RunUI's ask: the press once the poke is planned ahead (or at once with wait False), then Done eating."""

    def __init__(self, e, wait=True, before_press=None):
        self.e, self.wait, self.before, self.asked, self.connected = e, wait, before_press, [], True

    def ask(self, message, buttons, timeout_s):
        self.asked.append(message)
        if len(self.asked) > 1:
            return "finish"
        prep = getattr(self.e, "_prep", None)
        t0 = time.time()
        while self.wait and prep is not None and prep.plans == 0 and time.time() - t0 < 20:
            time.sleep(0.01)
        if self.before:
            self.before()
        return "feed"


class Loop(Site):
    """Through the real bite loop; the delivery stubbed (the swing on: not this test's)."""

    def run_meal(self, wait=True, before_press=None, verdicts=None, nn=None):
        e = engine.Feeding.__new__(engine.Feeding)
        e._meal, e._holding, e._run_ui = True, False, None
        e.arm = types.SimpleNamespace(gripper_state=lambda: types.SimpleNamespace(position=0.6, present=True))
        looks = []
        real = sensing.configured()

        def look(robot, arm, out):
            looks.append(threading.current_thread().name)
            return target(arm, arm.q())
        s = sensing.Sensing(**dict(real.__dict__, target=look,
                                   under=mock.Mock(side_effect=AssertionError("an under-tip read"))))
        ui = FakeUI(e, wait, before_press)
        ctx = types.SimpleNamespace(checkpoint=lambda: None, progress=lambda *a, **k: None)
        events = []
        rec = record.event

        def ev(kind, **kw):
            events.append((kind, kw))
            return rec(kind, **kw)
        verdicts = [v if isinstance(v, tuple) else (v, 0, v) for v in verdicts or []]
        W = {"food_check.wiggle.use": bool(verdicts), "food_check.use": True} if verdicts else {}
        W["food_check.nn.use"] = nn is not None
        from rammp_feeding import food_check
        nets = [food_check.ForkFood(v, {"food": 0.95, "empty": 0.05}.get(v), "p(food) (nn)") for v in nn or []]
        level_at = []
        real_level = poke.level

        def level(arm):
            level_at.append(len(self.robot.goals))
            return real_level(arm)
        with setting(W), mock.patch.object(sensing, "now", lambda: s), \
                mock.patch("rammp_feeding.fork_wiggle.check", side_effect=verdicts), \
                mock.patch("rammp_feeding.food_check.check", side_effect=nets), \
                mock.patch.object(poke, "level", level), \
                mock.patch.object(record, "event", ev), \
                mock.patch.object(engine.Feeding, "_deliver", return_value=0), \
                mock.patch.object(engine.Feeding, "_after_delivery", return_value={"bite_taken": True}), \
                mock.patch.object(engine.Feeding, "_ask_label", return_value=None):
            got = e._feed_loop(self.robot, self.arm, ctx, lambda *a: None, ui)
        return got, looks, events, level_at

    def test_planned_before_the_press_then_poked_with_no_new_look(self):
        got, looks, events, level_at = self.run_meal()
        self.assertEqual(got["bites"], 1)
        self.assertEqual(looks, ["poke_prepare"])                                  # the one look: before the press
        ready = [kw for k, kw in events if k == "poke_ready"]
        self.assertEqual([r["ahead"] for r in ready], [True])
        self.assertEqual(len(level_at), 1)                                          # turned level after the rise
        t = self.tips()
        self.assertAlmostEqual(float(t[:, 2].min()), BOUND, delta=0.001)

    def test_a_stale_plan_is_looked_at_and_planned_again_at_the_press(self):
        def moved():                                                               # (a piece moved in the bowl)
            self.e_changed = mock.patch.object(poke, "changed", return_value=99.0)
            self.e_changed.start()
            self.addCleanup(self.e_changed.stop)
        got, looks, events, _ = self.run_meal(before_press=moved)
        ready = [kw for k, kw in events if k == "poke_ready"]
        self.assertEqual(ready[0]["ahead"], False)
        self.assertRegex(ready[0]["why"], "the view over the bowl changed")
        self.assertEqual(looks[0], "poke_prepare")
        self.assertEqual(looks[-1], threading.main_thread().name)                  # looked again, at the press
        self.assertEqual(got["bites"], 1)

    def test_the_wiggle_retries_stay_over_the_bowl_straight_down(self):
        got, looks, events, level_at = self.run_meal(verdicts=["empty", "empty", "food"])
        self.assertEqual(got["bites"], 1)
        self.assertEqual(len(looks), 3)                                            # a new piece each empty stab
        self.assertEqual(len(level_at), 1)
        t = self.tips()[: self._goal_index(level_at[0])]
        self.assertLess(float(t[:, 3].max()), 30.0)                                # never turned level before the food
        r = np.hypot(t[:, 0] - BOWL[0], t[:, 1] - BOWL[1])
        self.assertLess(float(r.max()), 0.055 + float(cfg.motion.free_space.bowl_margin_m))   # never left the bowl
        self.assertEqual(sum(1 for k, _ in events if k == "poke_plan"), 3)

    REFUSED = ("unsure", None, "the wiggle did not run or was not read (Refused: the wiggle: a limited joint 4.4 deg "
               "from its limit (at least 5.0) -- nothing moved)")          # (Snorlax 2026-12-07 20:41:05)

    def test_the_wiggle_refused_at_the_lift_falls_back_to_the_net(self):
        """Snorlax 2026-12-07 20:41-20:44: the wiggle refused at 4 of 6 lifts, the lift's verdict unsure with
        food_check.nn.use on and the net never asked. Now the net's verdict at the lift stands in: empty -> another
        piece stabbed (as the wiggle's empty), food -> on to the user (event food_check_fallback)."""
        got, looks, events, level_at = self.run_meal(verdicts=[self.REFUSED, self.REFUSED], nn=["empty", "food"])
        self.assertEqual(got["bites"], 1)
        self.assertEqual(len(looks), 2)                                            # the net's empty: another piece
        fb = [kw for k, kw in events if k == "food_check_fallback"]
        self.assertEqual([f["verdict"] for f in fb], ["empty", "food"])
        self.assertRegex(fb[0]["wiggle_why"], "4.4 deg from its limit")
        self.assertEqual([kw["verdict"] for k, kw in events if k == "food_check" and kw.get("after") == "lift"],
                         ["empty", "food"])
        self.assertEqual(len(level_at), 1)

    def test_without_the_net_an_unsure_wiggle_goes_on_as_before(self):
        got, looks, events, level_at = self.run_meal(verdicts=[self.REFUSED])
        self.assertEqual(got["bites"], 1)
        self.assertEqual(len(looks), 1)
        self.assertEqual([kw for k, kw in events if k == "food_check_fallback"], [])

    def _goal_index(self, n_goals: int) -> int:
        return sum(len(g["positions"]) for g in self.robot.goals[:n_goals])


class LoopTilted(Loop):
    tilt = 25.0


class EndMargin(Site):
    """Snorlax 2026-12-07 20:41-20:44: the rise ended the fork straight down with J6 2.9-4.4 deg from its limit; the
    wiggle (at least 5.0) was refused at 4 of 6 lifts and, after Stop there, the planner (0.100 rad = 5.7 deg) four
    times. On this site a piece 30 mm +x, 30 mm -y of the bowl's centre does the same: straight down, J6 3.6 deg."""
    FAR = (BOWL[0] + 0.03, BOWL[1] - 0.03)

    def test_the_rise_ends_turned_toward_the_scoop_clear_of_the_planners_margin(self):
        from rammp_feeding import fork_wiggle
        from rammp_feeding.acquire import end_margin_deg
        need = end_margin_deg()
        self.assertAlmostEqual(need, math.degrees(0.1) + 0.5, places=6)        # (the planner's margin, + 0.5)
        with setting({"food_check.use": True, "food_check.wiggle.use": True}):
            p = poke.plan(self.robot, self.arm, target(self.arm, self.q, self.FAR))
            straight, _, _ = poke.rise_path(self.arm, p["poke"][-1], 0.0)
            self.assertLess(self.arm.margin(straight[-1]), 5.0)                # (as on the robot: inside both)
            with self.assertRaises(fork_wiggle.Refused):
                fork_wiggle.plan(self.arm, straight[-1])
            self.assertLess(p["end_tilt"], 0.0)                                # toward the scoop's -90
            self.assertGreaterEqual(p["end_tilt"], -float(cfg.acquisition.poke.end_tilt_max_deg))
            end = p["rise"][-1]
            self.assertGreaterEqual(self.arm.margin(end), need)
            fork_wiggle.plan(self.arm, end)                                    # (the wiggle runs there)
            tilt = math.degrees(math.acos(min(1.0, abs(float(self.arm.tool(end)[1][2, 2])))))
            self.assertAlmostEqual(tilt, abs(p["end_tilt"]), delta=0.3)
            self.assertAlmostEqual(float(self.arm.tip(end)[2]), TABLE + RIM_H + 0.09, delta=0.001)

    def test_the_turn_to_level_goes_on_from_the_end_tilt_and_ends_level(self):
        from rammp_feeding import acquire as acq
        p = poke.plan(self.robot, self.arm, target(self.arm, self.q, self.FAR))
        end = p["rise"][-1]
        T, R = self.arm.tool(end)
        _, sc = acq.after_plunge(self.arm, end, T, R, acq.Food(0.0, 0.0), with_break=False, pre_deg=p["end_tilt"])
        _, R_end = self.arm.tool(sc["path"][-1] if "goal" not in sc else sc["goal"])
        _, R_look = self.arm.tool(self.q)
        self.assertAlmostEqual(acq.turned_deg(R_end, R_look), -90.0, delta=0.5)   # turn_deg from straight down

    def test_a_motion_ending_inside_the_planners_margin_is_refused(self):
        from rammp_feeding import acquire as acq
        p = poke.plan(self.robot, self.arm, target(self.arm, self.q, self.FAR))
        straight, _, _ = poke.rise_path(self.arm, p["poke"][-1], 0.0)
        with self.assertRaisesRegex(MoveError, "joint 6 ends at .* from its limit: at least 6.2 wanted"):
            acq.precheck(self.arm, [("plunge", p["poke"]), ("rise", straight)], "the poke")

    def test_no_end_tilt_within_the_cap_refuses_before_anything_moves(self):
        with setting({"acquisition.poke.end_tilt_max_deg": 1.0}):
            with self.assertRaisesRegex(MoveError, "the rise cannot end clear of the joints' limits"):
                poke.plan(self.robot, self.arm, target(self.arm, self.q, self.FAR))
        self.assertEqual(self.robot.goals, [])


if __name__ == "__main__":
    unittest.main()
