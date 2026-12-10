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


if __name__ == "__main__":
    unittest.main()
