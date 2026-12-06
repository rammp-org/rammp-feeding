"""Which of SAM3's bowl masks is the bowl (perception.choose_bowl, perception.bowl_mask), and "no food" said only when
it is so -- Snorlax 2026-12-06 22:31, 0.8.22: five pieces in the tub, "0 piece(s) of 16 detections", "no food in the
bowl", the fork put back: the smallest bowl-labelled mask covering the bowl's centre was a patch of bare tub floor
between the pieces, and every piece failed "inside the bowl". On the test site's fake robot (level), SAM3's answer made
the same way: that floor patch labelled "bowl" at the centre, the lid's ring round the tub labelled "plate", the tub
itself, and five pieces round the patch:
  - the tub's mask is taken (IoU with the rim reading), the pieces found and one targeted
  - with no plausible bowl mask (only the patch, and a mask the size of the table): the rim reading, and the pieces
  - a bowl mask that leaves every piece "outside" (the rim reading's area, shifted): retried with the rim reading
  - an empty tub stays "no food in the bowl" (exit 3), its message with each filter's count
  - every detection of the look in perceive/detections.npz with its fate, and detections_all.jpg drawn
(python3 tests/unit_bowl_mask.py)"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import fixture  # noqa: F401  (the test site: before rammp_feeding is imported)
import numpy as np

from fake_robot import FakeRobot, Scene
from rammp_feeding import perception, scene
from rammp_feeding.arm import Arm
from rammp_feeding.config import cfg
from rammp_feeding.ros import Detection
from unit_test import WORK, site


def box(m):
    v, u = np.nonzero(m)
    return [float(u.min()), float(v.min()), float(u.max()), float(v.max())]


class Tub(unittest.TestCase):
    def setUp(self):
        self.sc = sc = Scene()
        site(sc)
        self.robot = FakeRobot(sc, scene.captured("home"))
        self.arm = Arm(self.robot)
        self.robot.raw = np.radians(scene.overlook_joints(self.arm))
        r, z = self.robot, sc.table_z + sc.piece_height
        bx, by = sc.bowl_xy
        self.patch = r._disc(sc.bowl_xy, 0.010, sc.table_z + 0.005)                     # bare floor between pieces
        self.tub = r._disc(sc.bowl_xy, sc.bowl_radius, sc.table_z + sc.rim_height)
        self.lid = r._disc(sc.bowl_xy, sc.bowl_radius + 0.04, sc.table_z) & ~self.tub   # the blue lid's ring
        self.pieces = [r._disc((bx + 0.032 * np.cos(a), by + 0.032 * np.sin(a)), 0.014, z) & ~self.patch
                       for a in np.linspace(0, 2 * np.pi, 5, endpoint=False)]

    def answer(self, bowls, pieces=True):
        food = [Detection(cfg.food.prompt, 0.8, box(m), m) for m in self.pieces] if pieces else []
        self.robot.detect = lambda role, prompts, t: bowls + food

    def perceive(self):
        out = Path(tempfile.mkdtemp(dir=WORK))
        return perception.perceive(self.robot, self.arm, out), out

    def test_the_tub_not_the_floor_patch(self):
        B = cfg.perception.bowl_prompts
        self.answer([Detection(B[0], 0.6, box(self.patch), self.patch),
                     Detection(B[-1], 0.5, box(self.lid | self.tub), self.lid | self.tub),
                     Detection(B[0], 0.7, box(self.tub), self.tub & ~np.logical_or.reduce(self.pieces))])
        with self.assertLogs("rammp", "INFO") as logs:
            tgt, out = self.perceive()
        self.assertTrue(any("the bowl's mask: SAM3's" in m for m in logs.output))
        self.assertTrue(any("5 piece(s)" in m and "dropped:" in m for m in logs.output))
        bx, by = self.sc.bowl_xy
        self.assertAlmostEqual(np.hypot(tgt["piece"]["xy"][0] - bx, tgt["piece"]["xy"][1] - by), 0.032, delta=0.006)
        z = np.load(out / "detections.npz")
        self.assertEqual(len(z["labels"]), 8)
        self.assertEqual(sorted(z["fates"].tolist()), sorted(["kept"] * 5 + ["bowl", "bowl", "bowl_chosen"]))
        self.assertEqual(z["fates"].tolist()[2], "bowl_chosen")
        self.assertTrue((out / "detections_all.jpg").exists())
        with self.assertRaises(AssertionError):                     # (0.8.22's rule: the patch, every piece outside)
            m = min([self.patch, self.lid | self.tub, self.tub], key=lambda m: int(m.sum()))
            self.assertTrue(perception.food(np.zeros((*m.shape, 3), np.uint8),
                                            [Detection("f", 0.8, box(p), p) for p in self.pieces], m))

    def test_no_plausible_mask_the_rim_reading(self):
        B = cfg.perception.bowl_prompts
        table = np.ones_like(self.tub)
        self.answer([Detection(B[0], 0.6, box(self.patch), self.patch), Detection(B[1], 0.4, box(table), table)])
        with self.assertLogs("rammp", "INFO") as logs:
            tgt, out = self.perceive()
        self.assertTrue(any("this meal's rim reading" in m and "x the rim disc" in m for m in logs.output))
        self.assertIn("piece", tgt)
        self.assertEqual(sorted(np.load(out / "detections.npz")["fates"].tolist()), ["bowl", "bowl"] + ["kept"] * 5)

    def test_all_outside_retried_with_the_rim_reading(self):
        shifted = np.roll(self.tub, 150, axis=1)                   # the right size, in the wrong place
        shifted[self.patch] = True
        self.answer([Detection(cfg.perception.bowl_prompts[0], 0.7, box(shifted), shifted)])
        with self.assertLogs("rammp", "INFO") as logs:
            tgt, out = self.perceive()
        self.assertTrue(any("with this meal's rim reading, 5 piece(s)" in m for m in logs.output))
        self.assertIn("piece", tgt)

    def test_empty_tub_is_still_empty(self):
        self.robot.sc.piece_xy = (5.0, 5.0)                        # (the fake's own piece off the table)
        self.answer([Detection(cfg.perception.bowl_prompts[0], 0.7, box(self.tub), self.tub)], pieces=False)
        with self.assertRaises(perception.NoTarget) as e:
            self.perceive()
        self.assertEqual(e.exception.rc, 3)
        self.assertIn("dropped: size 0", str(e.exception))


if __name__ == "__main__":
    unittest.main(verbosity=1)
