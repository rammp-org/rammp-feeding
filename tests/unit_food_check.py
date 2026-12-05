"""Food on the fork (rammp_feeding/food_check.py) on Snorlax's real wrist frames, 2026-12-05: crops round the tine tips
(tests/data/fork_food, tip_px at (70.5, 65) in each) from a meal's food_detect_start (its first bite's frame the
empty reference, its third's empty, its second's with the first cube still on the fork) and from the pose after a
stab (stab4's empty fork the reference; an empty fork with a scrap torn off a tine, two cubes on, a scrap of cheese
left on). The scores and verdicts at the config's thresholds; then food_on_fork end to end with a stand-in camera and
arm: True / False / None, None with no reference, the arm off the reference's joints, the camera failing, or the
switch off. (python3 tests/unit_food_check.py)"""

from __future__ import annotations

import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

import fixture  # noqa: F401  (the test site: before rammp_feeding is imported)
from rammp_feeding import food_check as fc
from rammp_feeding.config import cfg
from unit_motion import setting

DATA = Path(__file__).resolve().parent / "data" / "fork_food"
TIP = (70.5, 65.0)


def frame(name: str) -> np.ndarray:
    return np.asarray(Image.open(DATA / ("%s.png" % name)).convert("RGB"))


def score(name: str, ref: str) -> float:
    F = cfg.food_check
    return fc.changed(frame(name), frame(ref), TIP, [int(v) for v in F.box_px], float(F.pixel_delta),
                      int(F.shift_px))[0]


class Cam:
    def __init__(self, img):
        self.img = img

    def frame(self, after=0.0, wait_s=3.0):
        if isinstance(self.img, Exception):
            raise self.img
        return time.time(), self.img


class Robot:
    def __init__(self, img):
        self.cameras = {"camera": Cam(img)}


class Arm:
    def __init__(self, q):
        self._q = q

    def q(self):
        return list(self._q)


Q = [66.41, -4.84, -173.37, -67.3, -29.23, -105.84, -147.98]       # Snorlax's food_detect_start, 2026-12-05


class Scores(unittest.TestCase):
    def test_same_pose_frames_separate(self):
        """Empty at most empty_max, a cube at least food_min, a scrap between: unsure."""
        F = cfg.food_check
        for name, ref, want in (("meal_empty", "meal_reference", fc.EMPTY),
                                ("meal_food", "meal_reference", fc.FOOD),
                                ("stab_empty", "stab_reference", fc.EMPTY), ("stab_food_a", "stab_reference", fc.FOOD),
                                ("stab_food_b", "stab_reference", fc.FOOD), ("stab_scrap", "stab_reference", fc.UNSURE)):
            s = score(name, ref)
            self.assertEqual(fc.judge(s), want, "%s: score %.4f (food >= %s, empty <= %s)"
                             % (name, s, F.food_min, F.empty_max))
        self.assertLess(score("meal_empty", "meal_reference"), 0.005)
        self.assertGreater(score("meal_food", "meal_reference"), 0.15)

    def test_a_brightness_change_alone_is_not_food(self):
        """The whole frame 25 % brighter or darker (the room's light, the camera's exposure): still empty."""
        ref = frame("meal_reference")
        for k in (0.8, 1.25):
            img = np.clip(frame("meal_empty").astype(float) * k, 0, 255).astype(np.uint8)
            s = fc.changed(img, ref, TIP, [60, 55, 60, 6], float(cfg.food_check.pixel_delta), 3)[0]
            self.assertLessEqual(s, float(cfg.food_check.empty_max), "x%.2f: %.4f" % (k, s))

    def test_a_shift_of_two_pixels_is_taken_up(self):
        ref = frame("meal_reference")
        img = np.roll(frame("meal_empty"), (2, -2), (0, 1))
        s = fc.changed(img, ref, TIP, [60, 55, 60, 6], float(cfg.food_check.pixel_delta), 3)[0]
        self.assertLessEqual(s, float(cfg.food_check.empty_max))


class FoodOnFork(unittest.TestCase):
    def setUp(self):
        fc.forget()
        self.tip = mock.patch.object(fc, "_tip_px", lambda: list(TIP))
        self.tip.start()

    def tearDown(self):
        self.tip.stop()
        fc.forget()

    def answer(self, img, q=Q, use=True, ref="meal_reference", after="no_bite"):
        with setting({"food_check.use": use}):
            if ref:
                fc.take_reference(Robot(frame(ref)), Arm(Q))
            t = time.time()
            got = fc.food_on_fork(Robot(img), Arm(q), after)
            self.assertLess(time.time() - t, 0.5)                   # (fast: one frame's arithmetic)
            return got

    def test_true_false_none(self):
        self.assertIs(self.answer(frame("meal_food")), True)
        self.assertIs(self.answer(frame("meal_empty")), False)
        self.assertIsNone(self.answer(frame("stab_scrap"), ref="stab_reference"))

    def test_not_known_without_its_conditions(self):
        self.assertIsNone(self.answer(frame("meal_food"), ref=None), "no reference this meal")
        off = list(Q)
        off[0] += 1.0
        self.assertIsNone(self.answer(frame("meal_food"), q=off), "the arm off food_detect_start")
        self.assertIsNone(self.answer(RuntimeError("no colour frame in 3 s")), "the camera not answering")
        self.assertIsNone(self.answer(frame("meal_food"), use=False), "the switch off")

    def test_a_camera_down_at_the_reference_leaves_none(self):
        with setting({"food_check.use": True}):
            self.assertFalse(fc.take_reference(Robot(RuntimeError("no frame")), Arm(Q)))
            self.assertFalse(fc.has_reference())
            self.assertIsNone(fc.food_on_fork(Robot(frame("meal_food")), Arm(Q), "early_bite"))


if __name__ == "__main__":
    unittest.main()
