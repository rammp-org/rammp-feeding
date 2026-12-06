"""Which piece is stabbed (perception.rank), on two of Snorlax's 2026-12-06 frames (tests/data/rank: the wrist camera's
colour and depth at food_detect_start, the arm's joints there, the bowl's mask, the pieces' boxes as SAM3 drew them),
on Snorlax's arm model and wrist mount (RAMMP_TEST_SITE=snorlax):
  - the old rule (rank.use false: nearest the meal's bowl centre) picks the piece the robot logged that bite
  - the new rule picks a piece standing higher (median depth) than the old one, with room from the wall, and the
    highest of the clear pieces
  - a few stray high depth readings on a low piece do not make it win (the median, not the max)
  - a higher piece hard against the wall is ranked after a clear one; with none clear, still ranked (best score)
  - a mask several pieces wide (bigger than size_m) loses its height lead
(RAMMP_TEST_SITE=snorlax python3 tests/unit_rank.py)"""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

assert os.environ.get("RAMMP_TEST_SITE") == "snorlax", "RAMMP_TEST_SITE=snorlax python3 tests/unit_rank.py"
import fixture  # noqa: F401,E402  (the test site: before rammp_feeding is imported)
import numpy as np  # noqa: E402

from fake_robot import CAM, MODEL  # noqa: E402
from rammp_feeding import perception  # noqa: E402
from rammp_feeding.arm import Arm  # noqa: E402
from rammp_feeding.ros import Detection  # noqa: E402
from unit_motion import setting  # noqa: E402

DATA = Path(__file__).resolve().parent / "data" / "rank"


class _Robot:
    def __init__(self, q):
        self.q = q

    def robot_description(self, wait_s=3.0):
        return MODEL

    def camera_model(self, role, wait_s=5.0):
        return CAM

    def joints(self):
        return self.q


def load(name):
    d = DATA / name
    z = np.load(d / "frame.npz")
    meta = json.loads((d / "meta.json").read_text())
    shape = tuple(int(v) for v in z["shape"])
    bowl = np.unpackbits(z["bowl"], axis=-1)[:, :shape[1]].astype(bool)
    arm = Arm(_Robot(z["q"]))
    W, uv, zc = perception.world_points(arm.cam, arm, z["depth"], z["q"])
    dets = []
    for b in meta["boxes"]:
        m = np.zeros(shape, bool)
        m[b[1]:b[3], b[0]:b[2]] = True
        dets.append(Detection("piece of food", 0.9, [float(v) for v in b], m & bowl))
    ws = dict(bowl_xy=meta["bowl_xy"], bowl_radius=meta["rim_radius_m"])
    return arm, W, uv, zc, bowl, dets, ws, meta


def ranked(arm, W, uv, zc, bowl, dets, ws):
    geo = [(d, perception.piece_geometry(W, uv, d.mask, zc)) for d in dets]
    geo = [(d, g) for d, g in geo if g is not None]
    return perception.rank(geo, bowl, float(arm.cam.colour.fx), ws)


class RealFrames(unittest.TestCase):
    NAMES = sorted(p.name for p in DATA.iterdir() if (p / "meta.json").exists())

    def test_frames_present(self):
        self.assertGreaterEqual(len(self.NAMES), 2)

    def test_old_rule_reproduces_the_logged_choice(self):
        for name in self.NAMES:
            arm, W, uv, zc, bowl, dets, ws, meta = load(name)
            with setting({"perception.rank.use": False}):
                r = ranked(arm, W, uv, zc, bowl, dets, ws)
            self.assertEqual(r[0]["d"].box, [float(v) for v in meta["logged_target"]["box"]], name)
            self.assertLess(np.hypot(*np.subtract(r[0]["g"]["xy"], meta["logged_target"]["xy"])), 0.004, name)

    def test_new_rule_takes_a_higher_clear_piece(self):
        for name in self.NAMES:
            arm, W, uv, zc, bowl, dets, ws, meta = load(name)
            with setting({"perception.rank.use": False}):
                old = ranked(arm, W, uv, zc, bowl, dets, ws)[0]
            r = ranked(arm, W, uv, zc, bowl, dets, ws)
            new = r[0]
            self.assertNotEqual(new["d"].box, old["d"].box, name)
            self.assertGreater(new["g"]["height_z"] - old["g"]["height_z"], 0.005, name)
            self.assertGreaterEqual(new["wall_m"], 0.012, name)
            clear = [x for x in r if not x["why"]]
            self.assertAlmostEqual(new["g"]["height_z"], max(x["g"]["height_z"] for x in clear
                                                             if x["size_m"] <= 0.040), delta=0.003, msg=name)


def _synthetic(heights, walls_px, sizes_px, stray=None):
    """Square pieces on a flat floor, seen straight down from 0.3 m (fx 400: 0.75 mm a pixel); the bowl's mask a disc of
    radius 120 px round (320, 200). heights in mm; walls_px: each piece's centre this far inside the disc's edge."""
    H, Wd = 400, 640
    vv, uu = np.mgrid[:H, :Wd]
    bowl = (uu - 320) ** 2 + (vv - 200) ** 2 < 120 ** 2
    z = np.zeros((H, Wd))
    dets, ang = [], np.linspace(0, 2 * np.pi, len(heights), endpoint=False)
    for h, w, s, a in zip(heights, walls_px, sizes_px, ang):
        cu, cv = 320 + (120 - w) * np.cos(a), 200 + (120 - w) * np.sin(a)
        m = (abs(uu - cu) <= s / 2) & (abs(vv - cv) <= s / 2)
        z[m] = h / 1000.0
        dets.append(Detection("piece of food", 0.9, [cu - s / 2, cv - s / 2, cu + s / 2, cv + s / 2], m & bowl))
    if stray is not None:                                 # a few stray high readings on piece `stray`
        v, u = np.nonzero(dets[stray].mask)
        z[v[::12], u[::12]] += 0.06
    inside = bowl.ravel()
    W = np.stack([uu.ravel() * 0.00075, vv.ravel() * 0.00075, z.ravel()], 1)[inside]
    uv = np.stack([uu.ravel(), vv.ravel()], 1)[inside]
    zc = np.full(len(W), 0.3)
    geo = [(d, perception.piece_geometry(W, uv, d.mask, zc)) for d in dets]
    return perception.rank(geo, bowl, 400.0, dict(bowl_xy=[0.24, 0.15], bowl_radius=0.09))


class Synthetic(unittest.TestCase):
    def test_highest_clear_piece_wins(self):
        r = _synthetic([20, 35, 25], [60, 60, 60], [28, 28, 28])
        self.assertAlmostEqual(r[0]["g"]["height_z"], 0.035, places=4)

    def test_stray_readings_do_not_win(self):
        r = _synthetic([20, 30], [60, 60], [28, 28], stray=0)    # piece 0's max reads 80 mm, its median 20
        self.assertAlmostEqual(r[0]["g"]["height_z"], 0.030, places=4)
        self.assertGreater(r[1]["g"]["top_z"], r[0]["g"]["top_z"])  # the old top (p95) would have put it first

    def test_wall(self):
        r = _synthetic([40, 25], [8, 60], [24, 24])               # the higher one 6 mm from the wall
        self.assertAlmostEqual(r[0]["g"]["height_z"], 0.025, places=4)
        self.assertEqual(r[1]["why"], "too near the wall")
        r = _synthetic([40, 25], [8, 10], [24, 24])               # none clear: still ranked, the best score first
        self.assertEqual(len(r), 2)
        self.assertAlmostEqual(r[0]["g"]["height_z"], 0.040, places=4)

    def test_soft_wall(self):
        r = _synthetic([30, 26], [20, 60], [24, 24])              # 15 mm from the wall: 7 mm short of 22 -> -7
        self.assertAlmostEqual(r[0]["g"]["height_z"], 0.026, places=4)

    def test_several_pieces_in_one_mask(self):
        r = _synthetic([30, 26], [70, 60], [80, 28])              # 60 mm "piece": 20 mm over size_m -> -10
        self.assertAlmostEqual(r[0]["g"]["height_z"], 0.026, places=4)


if __name__ == "__main__":
    unittest.main(verbosity=1)
