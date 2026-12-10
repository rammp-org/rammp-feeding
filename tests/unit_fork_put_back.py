"""The visual put-back's move over the empty holder (fork.back_step, r.visual): the arm shape it plans to.

Snorlax 2026-12-10 23:12, "Retry put back" three times: the shape with the most joint-limit margin over the holder (one
of the fixed spread's, 8.2 deg) was taken over the arm's own (8.0 deg, 40 deg away): 139 deg of joint 1 away, every
planned path to it tilted the held fork 83-91 deg (cap 60) and the put-back failed with the fork in the fingers.
  - the shapes nearest the arm's joints first, among those keeping quick_accept_deg, whatever the others' margin
  - one refused for its tilt: the next one tried
  - all refused: the last refusal raised
(python3 tests/unit_fork_put_back.py)"""

from __future__ import annotations

import types
import unittest
from unittest import mock

from fixture import WORK  # noqa: E402,F401  (the test site: before rammp_feeding is imported)
import numpy as np  # noqa: E402

from rammp_feeding import fork  # noqa: E402
from rammp_feeding.arm import PlanError  # noqa: E402

DOWN_R = np.diag([1.0, -1.0, -1.0])
NOW = (0.0, -20.0, -150.0, -70.0, 0.0, -110.0, 100.0)
NEAR = (-10.0, -10.0, -145.0, -50.0, -6.0, -112.0, 112.0)       # 40 deg from NOW
MID = (30.0, -7.0, -169.0, -49.0, -21.0, -114.0, 123.0)         # 50 deg
FAR = (134.0, 15.0, 51.0, -48.0, 9.0, -112.0, 103.0)            # 201 deg
TIGHT = (1.0, -19.0, -149.0, -69.0, 1.0, -109.0, 101.0)         # 1 deg, but inside quick_accept_deg
MARGIN = {NEAR: 7.0, MID: 6.0, FAR: 8.0, TIGHT: 1.0}
HOLE = fork.Hole(np.array([0.5586, -0.1217, 0.2750]), np.array([0.0, 1.0, 0.0]), (0.115, 0.124), 0.046)


class FakeArm:
    """IK from a seed gives the seed itself (when it is one of MARGIN's shapes); travel over the holder refused for
    the tilt to the goals in refuse."""

    def __init__(self, refuse=()):
        self.refuse, self.over = set(refuse), []

    def q(self):
        return list(NOW)

    def ik(self, T, R, seed):
        return list(seed) if tuple(seed) in MARGIN else None

    def margin(self, q):
        return MARGIN[tuple(q)]

    def hold(self, held):
        pass

    def tool(self, q=None):
        return np.zeros(3), DOWN_R

    def travel(self, goal, label, **kw):
        if label != "over the empty holder":
            return
        self.over.append(tuple(goal))
        if tuple(goal) in self.refuse:
            raise PlanError("over the empty holder: the path tilts the fork %.1f deg off vertical (limit 60) -- not "
                            "moving" % (80.0 + len(self.over)))


def put_back(arm, seeds):
    r = types.SimpleNamespace(robot=None, arm=arm, g=None, out=None, step=lambda *a: None, h=None, R=None,
                              visual=True, save=lambda **kw: None)
    with mock.patch.object(fork, "state", return_value={}), \
            mock.patch.object(fork, "top", return_value=True), \
            mock.patch.object(fork, "visual_put_back_on", return_value=True), \
            mock.patch.object(fork, "find_empty_holder", return_value=HOLE), \
            mock.patch.object(fork, "insertion", return_value=(DOWN_R, None)), \
            mock.patch.object(fork, "_seeds", return_value=[list(s) for s in seeds]), \
            mock.patch.object(fork, "_fork", return_value=None), \
            mock.patch.object(fork, "_grip"), \
            mock.patch.object(fork, "record_dir", return_value=None), \
            mock.patch.object(fork.scene, "captured", return_value=list(NOW)), \
            mock.patch("rammp_feeding.cli.home_tilt_cap", return_value=None):
        fork.back_step(r)
    return arm.over


class OverTheEmptyHolder(unittest.TestCase):
    def test_the_near_shape_first_though_the_far_has_more_margin(self):
        self.assertEqual(put_back(FakeArm(), [FAR, NOW, NEAR, FAR])[0], NEAR)

    def test_a_shape_inside_quick_accept_deg_after_the_ones_that_keep_it(self):
        self.assertEqual(put_back(FakeArm(), [TIGHT, MID, NEAR])[0], NEAR)

    def test_a_tilt_refusal_moves_on_to_the_next_shape(self):
        self.assertEqual(put_back(FakeArm(refuse={NEAR}), [FAR, MID, NEAR]), [NEAR, MID])

    def test_all_refused_raises_the_last_refusal(self):
        arm = FakeArm(refuse={NEAR, MID, FAR})
        with self.assertRaises(PlanError) as e:
            put_back(arm, [FAR, MID, NEAR, NEAR])
        self.assertEqual(arm.over, [NEAR, MID, FAR])
        self.assertIn("83.0 deg", str(e.exception))


if __name__ == "__main__":
    unittest.main()
