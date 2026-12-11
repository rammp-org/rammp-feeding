"""meal_mode's motion, offline (no ROS, no arm): the fork's way in found fast (the last pick's way in first where the
holder has not moved; the first shape past quick_accept_deg taken), the put-back's way down fast to a clearance and
slow for its last part, the pick's close look over the holder as the meal's look placed it, and rammp capture's warning
for a joint near its limit. (python3 tests/unit_meal_motion.py)"""

from __future__ import annotations

import json
import types
import unittest
from unittest import mock

import fixture  # noqa: F401  (the test site: before rammp_feeding is imported)
import numpy as np

from rammp_feeding import fork
from rammp_feeding.config import state_dir
from unit_motion import setting

HOLE = fork.Hole(np.array([0.61, -0.016, 0.281]), np.array([0.062, 0.998, 0.0]), (0.031, 0.057), 0.046)


class FakeArm:
    """IK that answers each seed with the seed itself (an arm shape per seed), margins as given per seed."""

    def __init__(self, margins: dict, q_now=(0.0,) * 7):
        self.margins, self._q = margins, list(q_now)
        self.asked = []

    def q(self):
        return list(self._q)

    def ik(self, T, R, seed):
        self.asked.append(list(seed))
        return list(seed)

    def margin(self, q):
        return self.margins.get(round(float(q[0]), 3), 50.0)


class WayIn(unittest.TestCase):
    def setUp(self):
        self.addCleanup((state_dir() / fork.WAY_IN_FILE).unlink, missing_ok=True)
        (state_dir() / fork.WAY_IN_FILE).unlink(missing_ok=True)

    def search(self, way_margins: dict, seeds: list, **keys):
        """_quick_way_in over seeds (each a shape; its way's margin from way_margins by its first joint)."""
        arm = FakeArm({})
        tried = []

        def way_in(arm_, h, R, over, ends=None, step_m=0.005):
            tried.append(round(float(over[0]), 3))
            return way_margins.get(round(float(over[0]), 3))
        a = np.array([HOLE.long_axis[0], HOLE.long_axis[1], 0.0])
        with setting(dict({"utensil.pick.quick_margin_deg": 6.0, "utensil.pick.quick_accept_deg": 3.0,
                           "utensil.pick.near_shape_deg": 90.0, "utensil.pick.way_in_search_s": 0.0}, **keys)), \
                mock.patch.object(fork, "_seeds", lambda arm_, hole=None: [list(s) for s in seeds]), \
                mock.patch.object(fork, "_way_in", side_effect=way_in), \
                mock.patch.object(fork.record, "event", lambda *a, **k: None):
            R, over = fork._quick_way_in(arm, a, HOLE, 0)
        return over, tried

    def test_the_first_shape_past_quick_accept_is_taken_not_the_cap(self):
        # Snorlax 2026-12-10: no shape keeps quick_margin_deg 6 (the lift's end sets ~3-5 deg), so before every pick
        # ran to way_in_search_s; now the first near shape past quick_accept_deg ends the search
        seeds = [[1.0] + [0.0] * 6, [2.0] + [0.0] * 6, [3.0] + [0.0] * 6]
        over, tried = self.search({1.0: 3.1, 2.0: 5.0, 3.0: 5.2}, seeds)
        self.assertEqual(over[0], 1.0)
        self.assertEqual(tried, [1.0])

    def test_without_quick_accept_the_full_search_as_before(self):
        seeds = [[1.0] + [0.0] * 6, [2.0] + [0.0] * 6, [3.0] + [0.0] * 6]
        over, tried = self.search({1.0: 3.1, 2.0: 5.0, 3.0: 5.2}, seeds, **{"utensil.pick.quick_accept_deg": None})
        self.assertEqual(over[0], 3.0)                                 # (the best (near, margin) of every seed)

    def test_under_quick_accept_the_search_goes_on_to_a_better_one(self):
        seeds = [[1.0] + [0.0] * 6, [2.0] + [0.0] * 6]
        over, tried = self.search({1.0: 2.2, 2.0: 4.0}, seeds)
        self.assertEqual(over[0], 2.0)

    def test_a_far_shape_is_never_the_first_fit(self):
        seeds = [[120.0] + [0.0] * 6, [2.0] + [0.0] * 6]               # (120 deg from the arm's joints: not near)
        over, _ = self.search({120.0: 20.0, 2.0: 3.5}, seeds)
        self.assertEqual(over[0], 2.0)

    def test_the_last_picks_way_in_is_tried_first_while_the_holder_is_where_it_was(self):
        R = fork._down(HOLE.long_axis, 0)
        fork.remember_way_in(HOLE, R, [7.0] + [0.0] * 6, 4.6)
        seeds = [[1.0] + [0.0] * 6]
        moved = fork.Hole(HOLE.centre + np.array([0.008, -0.006, 0.0]), HOLE.long_axis, HOLE.size_m, HOLE.depth_m)
        with mock.patch.object(fork, "way_in_seed", wraps=fork.way_in_seed):
            over, tried = self.search({7.0: 4.0, 1.0: 5.0}, seeds)
        self.assertEqual(over[0], 7.0)                                 # (4.0 >= 4.6 - 1: taken, one tried)
        self.assertEqual(tried, [7.0])
        self.assertIsNotNone(fork.way_in_seed(moved))                  # 10 mm off: still the same holder
        far = fork.Hole(HOLE.centre + np.array([0.03, 0.0, 0.0]), HOLE.long_axis, HOLE.size_m, HOLE.depth_m)
        self.assertIsNone(fork.way_in_seed(far))                       # 30 mm: moved, searched afresh
        turned = fork.Hole(HOLE.centre, fork._turn(HOLE.long_axis, 15.0), HOLE.size_m, HOLE.depth_m)
        self.assertIsNone(fork.way_in_seed(turned))
        flipped = fork.Hole(HOLE.centre, -HOLE.long_axis, HOLE.size_m, HOLE.depth_m)
        self.assertIsNotNone(fork.way_in_seed(flipped))                # (the long side either way along it)
        with setting({"utensil.pick.way_in_reuse": False}):
            self.assertIsNone(fork.way_in_seed(HOLE))

    def test_the_last_way_in_now_much_worse_is_not_taken(self):
        R = fork._down(HOLE.long_axis, 0)
        fork.remember_way_in(HOLE, R, [7.0] + [0.0] * 6, 4.6)
        over, tried = self.search({7.0: 2.1, 1.0: 3.3}, [[1.0] + [0.0] * 6])
        self.assertEqual(over[0], 1.0)
        self.assertEqual(tried, [7.0, 1.0])

    def test_an_unreadable_memory_is_none(self):
        (state_dir() / fork.WAY_IN_FILE).write_text("not json")
        self.assertIsNone(fork.way_in_seed(HOLE))
        (state_dir() / fork.WAY_IN_FILE).write_text(json.dumps({"centre": [0.61, -0.016, 0.281]}))
        self.assertIsNone(fork.way_in_seed(HOLE))


class Lowering(unittest.TestCase):
    """The put-back's way down: fast to lower_slow_last_m over the seat's depth, insert_mps for the last part."""

    def test_the_split(self):
        # Snorlax 2026-12-10: lifted 0.165 over the seat's depth, insert_mps 0.025, lift_mps 0.06
        parts = fork.lowering(0.50, 0.335, 0.025, 0.06, 0.04, 0.02)
        self.assertEqual(len(parts), 2)
        self.assertAlmostEqual(parts[0][0], 0.375)
        self.assertEqual(parts[0][1], 0.06)
        self.assertEqual(parts[1], (0.335, 0.025))
        before = 0.165 / 0.025
        after = 0.125 / 0.06 + 0.04 / 0.025
        self.assertLess(after, before - 2.5)                           # (6.6 s -> 3.7 s at cruise)

    def test_the_slow_part_never_shorter_than_seated_plus_5_mm(self):
        parts = fork.lowering(0.50, 0.335, 0.025, 0.06, 0.0, 0.02)
        self.assertAlmostEqual(parts[0][0], 0.335 + 0.025)

    def test_off_or_short_is_one_slow_part_as_before(self):
        self.assertEqual(fork.lowering(0.50, 0.335, 0.025, 0.0, 0.04, 0.02), [(0.335, 0.025)])
        self.assertEqual(fork.lowering(0.50, 0.335, 0.025, None, 0.04, 0.02), [(0.335, 0.025)])
        self.assertEqual(fork.lowering(0.50, 0.335, 0.025, 0.02, 0.04, 0.02), [(0.335, 0.025)])
        self.assertEqual(fork.lowering(0.37, 0.335, 0.025, 0.06, 0.04, 0.02), [(0.335, 0.025)])

    def run_lower(self, stop_in_fast=False, **keys):
        """lower_step on a fake arm: each straight move recorded (its target z, speed, whether "seated" may end it)."""
        moves, T = [], [np.array([0.61, -0.016, 0.50])]
        arm = types.SimpleNamespace(tool=lambda: (T[0], np.eye(3)))
        r = types.SimpleNamespace(arm=arm, h=HOLE, R=fork._down(HOLE.long_axis, 0), save=lambda **k: None)

        def into(arm_, Tg, R, label, check, within_m, done, mps=None):
            moves.append((round(float(Tg[2]), 4), mps, within_m >= 0))
            if stop_in_fast and within_m < 0:
                raise fork.MoveError("%s STOPPED: joint 4 torque stepped 9.0 -> 5.0 N.m" % label)
            T[0] = np.array(Tg, float)
            return False
        with setting(dict({"utensil.pick.insert_mps": 0.025, "utensil.pick.lift_mps": 0.06,
                           "utensil.pick.insert_m": 0.04, "utensil.pick.seat_tol_m": 0.02}, **keys)), \
                mock.patch.object(fork, "_into", side_effect=into), \
                mock.patch.object(fork, "fingertips_in_tool", lambda: np.array([0.0, 0.0, 0.2])):
            fork.lower_step(r)
        return moves

    def test_lower_step_fast_then_slow_with_the_seat_rule_only_in_the_slow_part(self):
        moves = self.run_lower()
        seat_z = HOLE.centre[2] - 0.04 + 0.2
        self.assertEqual(len(moves), 2)
        self.assertAlmostEqual(moves[0][0], seat_z + 0.04, places=4)
        self.assertEqual(moves[0][1:], (0.06, False))                  # (fast: a stop up here is a miss)
        self.assertAlmostEqual(moves[1][0], seat_z, places=4)
        self.assertEqual(moves[1][1:], (None, True))                   # (insert_mps, seated within seat_tol_m)

    def test_a_stop_in_the_fast_part_is_a_failure_not_seated(self):
        with self.assertRaisesRegex(fork.MoveError, "STOPPED"):
            self.run_lower(stop_in_fast=True)

    def test_off_as_before(self):
        moves = self.run_lower(**{"utensil.pick.lower_fast_mps": 0.0})
        self.assertEqual([m[1:] for m in moves], [(None, True)])


def _tilted(deg: float) -> np.ndarray:
    """A tool frame pointing down, tilted deg about base y (fork_look's ~30 deg)."""
    a = np.radians(deg)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    return Ry @ np.diag([1.0, -1.0, -1.0])


class NearLook(unittest.TestCase):
    """The meal's pick (utensil.pick.near_look, meal.pick_direct): from meal_look straight to a close look over the
    holder the look saw; fork_look as before where it is out of reach, refused, or no opening is found there."""

    CAM = np.array([0.0, 0.06, 0.02])

    def cams(self):
        return mock.patch.multiple(fork.scene, cam_in_tool=lambda: self.CAM, cam_rot=lambda: np.eye(3))

    def test_the_pose_puts_the_holder_on_the_cameras_axis_at_the_height(self):
        R = _tilted(30.0)
        tgt = np.array([0.59, -0.016, 0.278])
        with self.cams():
            T = fork.near_look_pose(R, tgt, 0.30)
        o, ray = T + R @ self.CAM, R[:, 2]
        self.assertAlmostEqual(o[2], tgt[2] + 0.30, places=6)
        t = (tgt[2] - o[2]) / ray[2]
        np.testing.assert_allclose(o + t * ray, tgt, atol=1e-9)

    def test_a_camera_not_looking_down_is_refused(self):
        with self.cams(), self.assertRaises(fork.MoveError):
            fork.near_look_pose(_tilted(85.0), np.zeros(3), 0.3)

    def test_aimed_at_the_last_picks_opening_when_the_look_is_near_it(self):
        look = np.array([0.591, -0.016, 0.278])                        # (Snorlax 2026-12-10: 19 mm off the opening)
        with mock.patch.object(fork, "state", lambda: {"stand": {"centre": [0.6098, -0.0164, 0.2813]}}):
            np.testing.assert_allclose(fork.near_target(look), [0.6098, -0.0164, 0.2813])
            np.testing.assert_allclose(fork.near_target(look + [0.12, 0, 0]), look + [0.12, 0, 0])
        with mock.patch.object(fork, "state", lambda: {}):
            np.testing.assert_allclose(fork.near_target(look), look)

    def run_step(self, margins, refuse=False, use=True):
        travels = []

        def travel(q, label, **k):
            if refuse:
                from rammp_feeding.arm import PlanError
                raise PlanError("GOAL_IN_COLLISION")
            travels.append((q[0], label))
        arm = types.SimpleNamespace(q=lambda: [9.0] + [0.0] * 6, tool=lambda q=None: (np.zeros(3), _tilted(30.0)),
                                    ik=lambda T, R, sd: list(sd), margin=lambda q: margins.get(q[0], 0.0),
                                    travel=travel)
        r = types.SimpleNamespace(arm=arm, near=np.array([0.59, -0.016, 0.278]), near_ok=False)
        with self.cams(), setting({"utensil.pick.near_look.use": use}), \
                mock.patch.object(fork.scene, "captured", lambda name: [1.0] + [0.0] * 6), \
                mock.patch.object(fork, "_teacher_holder_seeds", lambda h, k=6: [[2.0] + [0.0] * 6]), \
                mock.patch.object(fork, "state", lambda: {}), \
                mock.patch.object(fork.record, "event", lambda *a, **k: None):
            ok = fork.near_look_step(r)
        return ok, r.near_ok, travels

    def test_the_clearest_shape_is_taken(self):
        ok, near_ok, travels = self.run_step({1.0: 28.0, 9.0: 8.8, 2.0: 12.0})
        self.assertTrue(ok and near_ok)
        self.assertEqual(travels, [(1.0, "to look over the fork's holder")])

    def test_no_shape_clear_of_the_planners_margin_is_fork_look(self):
        ok, near_ok, travels = self.run_step({1.0: 6.0, 9.0: 2.0, 2.0: 5.0})   # (need 0.1 rad + 1 deg = 6.7)
        self.assertFalse(ok or near_ok)
        self.assertEqual(travels, [])

    def test_a_refused_plan_is_fork_look(self):
        ok, near_ok, _ = self.run_step({1.0: 28.0}, refuse=True)
        self.assertFalse(ok or near_ok)

    def test_off_is_fork_look(self):
        self.assertFalse(self.run_step({1.0: 28.0}, use=False)[0])

    def look(self, near, near_ok):
        travels = []
        r = types.SimpleNamespace(arm=types.SimpleNamespace(hold=lambda h: None, travel=lambda q, l, **k: travels.append(l)),
                                  g=None, near=near, step=lambda *a: None)
        with mock.patch.object(fork, "_close_fingers", lambda g: None), \
                mock.patch.object(fork.scene, "captured", lambda name: [0.0] * 7), \
                mock.patch.object(fork, "near_look_step", lambda r_: near_ok):
            fork.look_step(r)
        return travels

    def test_look_step(self):
        self.assertEqual(self.look(None, True), ["to fork_look"])               # (outside a meal: as before)
        self.assertEqual(self.look(np.zeros(3), False), ["to fork_look"])       # (the close look failed)
        self.assertEqual(self.look(np.zeros(3), True), [])                      # (there: no fork_look)

    def hover(self, found, near=None, near_ok=True, bowl_from_look=True, wider=False):
        travels, over, bowls = [], [], []
        arm = types.SimpleNamespace(travel=lambda q, l, **k: travels.append(l), tool=lambda: (np.zeros(3), np.eye(3)),
                                    q=lambda: [0.0] * 7)
        r = types.SimpleNamespace(arm=arm, near_ok=near_ok, near=near, step=lambda *a: None, robot=None, out=None,
                                  h=None)
        sens = types.SimpleNamespace(opening=lambda *a: HOLE)
        with setting({"fakes.holder": True, "meal.bowl_from_look": bowl_from_look}), \
                mock.patch.object(fork, "_near_find", lambda r_: found), \
                mock.patch.object(fork, "_wider_look", lambda r_: travels.append("wider look") or wider), \
                mock.patch.object(fork, "_over_the_fork", lambda r_: over.append(r_.h)), \
                mock.patch.object(fork.scene, "captured", lambda name: [0.0] * 7), \
                mock.patch.object(fork, "bowl_look_started", lambda *a: bowls.append("started")), \
                mock.patch.object(fork, "bowl_from_here", lambda *a, **k: bowls.append("read") or {"bowl_xy": [0, 0]}), \
                mock.patch.object(fork.sensing, "now", lambda: sens):
            fork.hover_step(r)
        self.bowls = bowls
        return travels, over, r

    def test_the_meals_fallback_to_fork_look_reads_no_bowl_there(self):
        # eat.json note 13(a, d): the meal look has the bowl and its reach was checked on the menu
        travels, over, r = self.hover(False, near=np.zeros(3))
        self.assertEqual(travels, ["wider look", "to fork_look"])
        self.assertEqual(self.bowls, [])
        self.assertIsNone(r.bowl)                                      # (check_bowl(None): no pre-pick reach check)
        travels, over, r = self.hover(None, near=None, near_ok=False)  # (plain start_meal: as before)
        self.assertEqual(self.bowls, ["started", "read"])
        travels, over, r = self.hover(False, near=np.zeros(3), bowl_from_look=False)
        self.assertEqual(self.bowls, ["started", "read"])

    def test_hover_from_the_close_look_or_fork_look_when_not_found_there(self):
        travels, over, r = self.hover(True)
        self.assertEqual(travels, [])
        self.assertEqual(len(over), 1)
        travels, over, r = self.hover(False)
        self.assertEqual(travels, ["wider look", "to fork_look"])      # (the aimed wider look first, then as before)
        self.assertIs(over[0], HOLE)
        self.assertFalse(r.near_ok)
        travels, over, r = self.hover(False, wider=True)               # (found from the wider look aimed at its place:
        self.assertEqual(travels, ["wider look"])                      # the captured fork_look is never gone to)
        self.assertEqual(len(over), 1)

    def near_find(self, results):
        frames, centred = [], []
        it = iter(results)

        def opening(*a):
            frames.append(fork._depth_frames())
            got = next(it)
            if isinstance(got, Exception):
                raise got
            return got
        r = types.SimpleNamespace(arm=types.SimpleNamespace(tool=lambda: (np.zeros(3), np.eye(3))), robot=None,
                                  out=None, h=None)
        with mock.patch.object(fork.sensing, "now", lambda: types.SimpleNamespace(opening=opening)), \
                mock.patch.object(fork, "_center_camera_over", lambda *a, **k: centred.append(a[1]) or True), \
                mock.patch.object(fork.record, "event", lambda *a, **k: None):
            ok = fork._near_find(r)
        return ok, frames, centred, r

    def test_near_find_few_frames_one_recentre(self):
        miss = RuntimeError("no opening")
        miss.hint_xy = np.array([0.6, 0.0])
        ok, frames, centred, r = self.near_find([miss, HOLE])
        self.assertTrue(ok)
        self.assertIs(r.h, HOLE)
        self.assertEqual(frames, [3, 3])
        self.assertEqual(len(centred), 1)
        self.assertIsNone(fork._FRAMES["n"])                           # (the usual depth_frames again after)
        ok, _, centred, r = self.near_find([RuntimeError("nothing")])
        self.assertFalse(ok)
        self.assertEqual(centred, [])                                  # (no hint: straight to fork_look)

    def test_the_fingers_not_closed_again_when_closed(self):
        moved = []
        for at, key, want in ((fork.closed() - 0.01, True, 0), (0.0, True, 1), (None, True, 1),
                              (fork.closed(), False, 1)):
            moved.clear()
            g = fork.Gripper(lambda *a: moved.append(a), lambda: at)
            with setting({"utensil.pick.skip_close_when_closed": key, "utensil.pick.settle_s": 0.0}):
                fork._close_fingers(g)
            self.assertEqual(len(moved), want, (at, key))


class PutDownHome(unittest.TestCase):
    def run_put(self, home):
        homes = []
        with mock.patch.object(fork, "need", lambda: None), mock.patch.object(fork, "holding", lambda: True), \
                mock.patch.object(fork, "check_held", lambda *a, **k: None), \
                mock.patch.object(fork, "recover", lambda *a: None), \
                mock.patch.object(fork, "_steps", lambda *a: "up"), \
                mock.patch.object(fork, "_home", lambda *a: homes.append(1)):
            got = fork.put_down(None, None, fork.Gripper(lambda *a: None, lambda: None), home=home)
        return got, homes

    def test_the_meals_put_back_ends_over_the_holder(self):
        got, homes = self.run_put(False)
        self.assertEqual((got, homes), ({"put_down": True, "home": False}, []))
        got, homes = self.run_put(True)
        self.assertEqual((got, homes), ({"put_down": True}, [1]))


class CaptureLimits(unittest.TestCase):
    """rammp capture warns, by joint, of a captured joint within motion.capture_limit_warn_deg of its limit."""

    LIMITS = {1: 128.9, 3: 147.8, 5: 119.75}                           # (Arm.limits: J2, J4, J6 either way)

    def test_snorlaxs_meal_look_is_warned_about_joint_6(self):
        from rammp_feeding.setup_steps import limit_warnings
        meal_look = [0.0, 20.0, 180.0, 90.0, 0.0, -116.997, 90.0]      # (2026-12-10: J6 2.75 deg from 119.75)
        got = limit_warnings(meal_look, self.LIMITS, 8.0)
        self.assertEqual(len(got), 1)
        self.assertTrue(got[0].startswith("joint 6 at -117.0 deg is 2.8 deg from its limit"))
        self.assertEqual(limit_warnings([0.0, 20.0, 0.0, 90.0, 0.0, -110.0, 0.0], self.LIMITS, 8.0), [])
        self.assertEqual(len(limit_warnings([0.0, -125.0, 0.0, 145.0, 0.0, 0.0, 0.0], self.LIMITS, 8.0)), 2)

    def test_capture_logs_it_and_still_captures(self):
        from rammp_feeding import setup_steps
        q = [0.0, 20.0, 180.0, 90.0, 0.0, -116.997, 90.0]
        arm = types.SimpleNamespace(q=lambda: list(q), limits=self.LIMITS)
        self.addCleanup((state_dir() / "unit_capture.json").unlink, missing_ok=True)
        with mock.patch.object(setup_steps.time, "sleep", lambda s: None), self.assertLogs("rammp", "WARNING") as logs:
            got = setup_steps.capture(arm, "unit_capture")
        self.assertAlmostEqual(got[5], -116.997)
        self.assertTrue((state_dir() / "unit_capture.json").exists())
        self.assertTrue(any("unit_capture: joint 6" in m for m in logs.output))
        with setting({"motion.capture_limit_warn_deg": None}), \
                mock.patch.object(setup_steps.time, "sleep", lambda s: None), \
                mock.patch.object(setup_steps.log, "warning", side_effect=AssertionError("warned")):
            setup_steps.capture(arm, "unit_capture")


class HandRelease(unittest.TestCase):
    def test_release_by_hand_keeps_the_fingers_in_the_block_for_recover(self):
        # eat.json note 5: a release with the fingers still in the block's opening kept nothing, so the meal look's
        # fork.recover did nothing and the planned move to meal_look started inside the block
        saved = []
        g = fork.Gripper(lambda *a: None, lambda: fork.closed())
        st = {"holding": True, "in_holder": True, "hole": HOLE.to_json(), "R": np.eye(3).tolist(), "stand": {}}
        with setting({"utensil.pick.settle_s": 0.0}), mock.patch.object(fork, "state", lambda: dict(st)), \
                mock.patch.object(fork, "save_state", saved.append), \
                mock.patch.object(fork.record, "event", lambda *a, **k: None):
            fork.release_by_hand(g)
            st["in_holder"] = False
            fork.release_by_hand(g)
        self.assertEqual(saved[0], {"holding": False, "in_holder": True, "hole": st["hole"], "R": st["R"]})
        self.assertEqual(saved[1], {"holding": False})                 # (out of the holder: cleared, as before)


class Detect(unittest.TestCase):
    """cli.detect: a trusted reading (skip_wrist_look) is one planned move, not two (note 15); remeasure (Re-scan
    bowl) always runs the wrist camera's look (note 14)."""

    def detect(self, trusted, remeasure=False):
        from rammp_feeding import cli, scene_camera
        travels, refined = [], []
        arm = types.SimpleNamespace(travel=lambda q, l, **k: travels.append(l), q=lambda: [0.0] * 7)
        with mock.patch.object(cli.scene, "workspace", lambda: dict(bowl_xy=[0.5, -0.2], table_z=0.155,
                                                                    source="meal_look", when="now")), \
                mock.patch.object(cli.scene, "overlook_joints", lambda arm: [0.0] * 7), \
                mock.patch.object(cli, "home_tilt_cap", lambda *a: None), \
                mock.patch.object(scene_camera, "skip_wrist_look", lambda: trusted), \
                mock.patch.object(scene_camera, "refine", lambda robot, arm: refined.append(1)):
            cli.detect(None, arm, remeasure=remeasure)
        return travels, refined

    def test_trusted_one_move(self):
        self.assertEqual(self.detect("meal_look (wrist look skipped)"), (["to look at the bowl"], []))

    def test_not_trusted_refined_then_centred(self):
        self.assertEqual(self.detect(None), (["to look at the bowl", "to food_detect_start"], [1]))

    def test_remeasure_refines_a_trusted_reading(self):
        self.assertEqual(self.detect("meal_look (wrist look skipped)", remeasure=True),
                         (["to look at the bowl", "to food_detect_start"], [1]))


if __name__ == "__main__":
    unittest.main()
