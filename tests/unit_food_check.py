"""Food on the fork (rammp_feeding/food_check.py) on Snorlax's real wrist frames, 2026-12-05: crops round the tine tips
(tests/data/fork_food, tip_px at (90.5, 70) in each) from a meal's food_detect_start (its first bite's frame the
empty reference, its third's empty, its second's with the first cube still on the fork) and from the pose after a
stab (stab4's empty fork the reference; an empty fork with a scrap torn off a tine, two cubes on, a scrap of cheese
left on). The scores and verdicts at the config's thresholds; then food_on_fork end to end with a stand-in camera and
arm: True / False / None, None with no reference, the arm off the reference's joints, the camera failing, or the
switch off. The tines' mask (food_check.mask): found in each reference (four tines), the score on the tines and round
them separating the same frames further, a fork slid in the fingers still empty, a loose cube behind the tines left
out where the box's score takes it for food, and the box used when no tines are found.
(python3 tests/unit_food_check.py)"""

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
TIP = (90.5, 70.0)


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


def mask_of(ref: str):
    M = cfg.food_check.mask
    return fc.tine_mask(frame(ref), TIP, float(M.blackhat), int(M.min_px), int(M.ring_px))


def mask_score(name: str, ref: str, img=None) -> float:
    F = cfg.food_check
    return fc.changed_in(frame(name) if img is None else img, frame(ref), mask_of(ref)[1], float(F.pixel_delta),
                         int(F.mask.shift_px))[0]


class Mask(unittest.TestCase):
    def judge(self, s):
        M = cfg.food_check.mask
        return fc.judge(s, float(M.food_min), float(M.empty_max))

    def test_the_tines_found_in_each_reference(self):
        from scipy import ndimage as ndi
        for ref in ("meal_reference", "stab_reference"):
            T, R, block = mask_of(ref)
            self.assertEqual(ndi.label(T)[1], 4, ref)                      # (the fjork's four tines)
            self.assertTrue(200 < T.sum() < 800 and R.sum() > 4 * T.sum(), (ref, T.sum(), R.sum()))
            self.assertFalse(R[block:].any())

    def test_same_pose_frames_separate_on_and_round_the_tines(self):
        """Empty (one after the fork slid a few px in the fingers) at most empty_max, a cube at least food_min, a
        scrap between."""
        for name, ref, want in (("meal_empty", "meal_reference", fc.EMPTY), ("meal_food", "meal_reference", fc.FOOD),
                                ("stab_empty", "stab_reference", fc.EMPTY), ("stab_food_a", "stab_reference", fc.FOOD),
                                ("stab_food_b", "stab_reference", fc.FOOD), ("stab_scrap", "stab_reference", fc.UNSURE)):
            s = mask_score(name, ref)
            self.assertEqual(self.judge(s), want, "%s: %.4f" % (name, s))

    def test_a_loose_cube_behind_the_tines_is_left_out(self):
        """A cheese cube pasted 20 px past the tips (food moved in the bowl behind the fork): the mask's score stays
        empty; the box's takes it for food."""
        T = mask_of("stab_reference")[0]
        img = frame("stab_empty").copy()
        y2 = int(np.where(T.any(1))[0].min()) - 20
        img[y2 - 28:y2, 76:104] = frame("meal_food")[30:58, 112:140]         # (the cube on the meal's fork)
        self.assertEqual(self.judge(mask_score("stab_empty", "stab_reference", img)), fc.EMPTY)
        F = cfg.food_check
        box = fc.changed(img, frame("stab_reference"), TIP, [int(v) for v in F.box_px], float(F.pixel_delta),
                         int(F.shift_px))[0]
        self.assertGreaterEqual(box, 0.08)

    def test_no_tines_no_mask(self):
        """A dark background behind the tines: no mask (the box's score is used)."""
        M = cfg.food_check.mask
        dark = np.full_like(frame("meal_reference"), 20)
        self.assertIsNone(fc.tine_mask(dark, TIP, float(M.blackhat), int(M.min_px), int(M.ring_px)))


class FoodOnFork(unittest.TestCase):
    def setUp(self):
        fc.forget()
        self.tip = mock.patch.object(fc, "_tip_px", lambda: list(TIP))
        self.tip.start()

    def tearDown(self):
        self.tip.stop()
        fc.forget()

    def answer(self, img, q=Q, use=True, ref="meal_reference", after="no_bite", mask=True):
        with setting({"food_check.use": use, "food_check.mask.use": mask}):
            if ref:
                fc.take_reference(Robot(frame(ref)), Arm(Q))
            t = time.time()
            got = fc.food_on_fork(Robot(img), Arm(q), after)
            self.assertLess(time.time() - t, 0.5)                   # (fast: one frame's arithmetic)
            return got

    def test_true_false_none(self):
        for mask in (True, False):                                  # (the tines' mask, and the box without it)
            self.assertIs(self.answer(frame("meal_food"), mask=mask), True, mask)
            self.assertIs(self.answer(frame("meal_empty"), mask=mask), False, mask)
            self.assertIsNone(self.answer(frame("stab_scrap"), ref="stab_reference", mask=mask), mask)
        self.answer(frame("meal_food"))
        self.assertIn("region", fc._ref)                            # (the mask taken with the reference)

    def test_the_mask_and_the_masked_crop_saved(self):
        import tempfile
        d = Path(tempfile.mkdtemp())
        with setting({"food_check.use": True, "food_check.mask.use": True}):
            fc.take_reference(Robot(frame("meal_reference")), Arm(Q), out=d)
            r = fc.check(Robot(frame("meal_food")), Arm(Q), out=d, after="no_bite")
        self.assertEqual(r.verdict, fc.FOOD)
        self.assertTrue(r.why.endswith("(mask)"))
        names = {p.name for p in d.iterdir()}
        self.assertTrue({"fork_food_reference.jpg", "fork_food_mask.png"} <= names, names)
        self.assertTrue(any(n.startswith("fork_food_") and n.endswith("_frame.jpg") for n in names), names)
        import re
        strip = [n for n in names if re.fullmatch(r"fork_food_\d+\.jpg", n)]
        self.assertEqual(len(strip), 1, names)                     # (reference | now | the masked crop)
        w, h = Image.open(d / strip[0]).size
        self.assertGreater(w, 2.5 * h)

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


class FrameCam:
    """A stand-in camera with a fresh frame every 20 ms (a count of frames served)."""
    def __init__(self, img, fail_every=0):
        self.img, self.served, self.fail_every = img, 0, fail_every

    def frame(self, after=0.0, wait_s=3.0):
        time.sleep(0.02)
        self.served += 1
        if self.fail_every and self.served % self.fail_every == 0:
            raise RuntimeError("a camera gap")
        return time.time(), self.img


class CropLog(unittest.TestCase):
    """food_check.log_crops: the tines' crops through a meal, their lines with the step and holding, the cap, off."""

    def run_log(self, seconds, img, settings=None, holding=lambda: False, fail_every=0, d=None):
        import tempfile
        d = d or Path(tempfile.mkdtemp())
        robot = Robot(img)
        robot.cameras["camera"] = FrameCam(img, fail_every)
        log = fc.CropLog()
        with setting(dict({"food_check.log_crops": True, "food_check.log_crops_hz": 10.0}, **(settings or {}))), \
                mock.patch.object(fc, "_tip_px", lambda: [320.0, 200.0]):
            started = log.start(robot, Arm(Q), holding, d)
            fc.note_phase("deliver.bite", "Waiting for the bite")
            time.sleep(seconds)
            log.stop()
        return started, log, d

    def test_crops_and_their_lines(self):
        import json
        img = np.random.default_rng(0).integers(0, 255, (400, 640, 3), dtype=np.uint8)
        t0 = time.time()
        started, log, d = self.run_log(0.65, img, holding=lambda: True)
        self.assertTrue(started)
        self.assertFalse(log.running())
        self.assertLess(time.time() - t0, 1.5)                       # (stop() is prompt)
        crops = sorted((d / "fork_crops").glob("*.jpg"))
        self.assertTrue(4 <= len(crops) <= 9, len(crops))            # (10 Hz for 0.65 s)
        self.assertEqual(Image.open(crops[0]).size, (160, 160))      # (log_crops_box: 80 + 80 by 110 + 50)
        lines = [json.loads(x) for x in (d / "fork_crops.jsonl").read_text().splitlines()]
        self.assertEqual([x["file"] for x in lines], [p.name for p in crops])
        last = lines[-1]
        self.assertEqual(last["box"], [240, 90, 400, 250])
        self.assertEqual(last["q"], list(Q))
        self.assertEqual((last["step"], last["holding"]), ("deliver.bite", True))
        self.assertGreater(last["t"], t0)

    def test_the_cap_a_camera_gap_and_the_switch(self):
        img = np.zeros((400, 640, 3), np.uint8)
        _, log, d = self.run_log(0.6, img, {"food_check.log_crops_max": 3})
        self.assertEqual(len(list((d / "fork_crops").glob("*.jpg"))), 3)    # (at most log_crops_max a meal)
        _, log, d = self.run_log(0.6, img, fail_every=2, holding=lambda: 1 / 0)
        self.assertGreater(len(list((d / "fork_crops").glob("*.jpg"))), 1)  # (gaps and a failing holding: on)
        started, log, d = self.run_log(0.2, img, {"food_check.log_crops": False})
        self.assertFalse(started)
        self.assertFalse((d / "fork_crops").exists())
        started, _, _ = self.run_log(0.0, img)
        self.assertTrue(started)
        self.assertFalse(fc.CropLog().start(Robot(img), Arm(Q), lambda: None, None))   # (the record off)


class LearnedCheck(unittest.TestCase):
    """food_check.nn: the packaged ONNX model through cv2.dnn on the fixtures' crops; the verdict at any pose; the
    mask's cross-check at food_detect_start (agree, the net unsure, disagree); no model: the reference's check."""

    def setUp(self):
        fc.forget()
        self.tip = mock.patch.object(fc, "_tip_px", lambda: list(TIP))
        self.tip.start()

    def tearDown(self):
        self.tip.stop()
        fc.forget()

    def test_the_packaged_model_runs_through_cv2_dnn(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("no cv2 here")
        self.assertTrue(fc._nn_path().exists(), fc._nn_path())
        t = time.time()
        for name in ("meal_reference", "meal_food", "stab_scrap"):
            p, crop = fc.nn_score(frame(name))
            self.assertEqual(crop.shape, (160, 160, 3))
            self.assertTrue(0.0 <= p <= 1.0, p)
        self.assertLess(time.time() - t, 3.0)

    def nn(self, p, img="meal_food", q=Q, ref=True):
        with setting({"food_check.use": True, "food_check.nn.use": True, "food_check.mask.use": True}), \
                mock.patch.object(fc, "nn_score", lambda rgb, tip_px=None: (p, np.zeros((160, 160, 3), np.uint8))):
            if ref:
                fc.take_reference(Robot(frame("meal_reference")), Arm(Q))
            else:
                fc.forget()
            return fc.check(Robot(frame(img)), Arm(q), after="no_bite")

    def test_any_pose_and_the_cross_check(self):
        off = list(Q)
        off[0] += 20.0
        self.assertEqual(self.nn(0.95, q=off).verdict, fc.FOOD)            # (the delivery look: the net alone)
        self.assertEqual(self.nn(0.05, q=off).verdict, fc.EMPTY)
        self.assertEqual(self.nn(0.5, q=off).verdict, fc.UNSURE)
        self.assertEqual(self.nn(0.05, ref=False).verdict, fc.EMPTY)       # (no reference this meal: the net alone)
        r = self.nn(0.95)                                                  # (food_detect_start: the mask agrees)
        self.assertEqual(r.verdict, fc.FOOD)
        self.assertIn("agrees", r.why)
        self.assertEqual(self.nn(0.5).verdict, fc.FOOD)                    # (the net unsure: the mask's)
        r = self.nn(0.05)                                                  # (the net says empty, the mask food)
        self.assertEqual(r.verdict, fc.UNSURE)
        self.assertIn("disagree", r.why)
        self.assertEqual(self.nn(0.05, img="meal_empty").verdict, fc.EMPTY)

    def test_no_model_falls_back_to_the_reference(self):
        with setting({"food_check.use": True, "food_check.nn.use": True, "food_check.nn.model": "/nonexistent.onnx"}):
            fc._nn.clear()
            fc.take_reference(Robot(frame("meal_reference")), Arm(Q))
            r = fc.check(Robot(frame("meal_food")), Arm(Q), after="no_bite")
        fc._nn.clear()
        self.assertEqual(r.verdict, fc.FOOD)
        self.assertFalse(r.why.endswith("(nn)"))

    def test_the_crop_saved_on_every_call(self):
        import tempfile
        d = Path(tempfile.mkdtemp())
        off = list(Q)
        off[0] += 20.0
        with setting({"food_check.use": True, "food_check.nn.use": True}), \
                mock.patch.object(fc, "nn_score", lambda rgb, tip_px=None: (0.9, np.zeros((160, 160, 3), np.uint8))):
            fc.check(Robot(frame("meal_food")), Arm(off), out=d, after="early_bite")
        names = {p.name for p in d.iterdir()}
        self.assertTrue(any(n.endswith("_nn.jpg") for n in names), names)


if __name__ == "__main__":
    unittest.main()
