"""The food container's brim by grab_container's brim model (bowl.rim_finder brim_model, rammp_feeding/brim.py), offline
on numbers and renders only (no real frame in the tree):
  - the YOLO-seg post-processing on a made-up network output: the letterbox, boxes back in the frame's pixels, the
    confidence cut, per-class NMS, each mask from the prototypes cropped to the letterbox and to its box
  - the circle fit on a rendered brim (a ring on a plane, its depth and a pinhole camera, straight down and tilted): its
    centre, radius, height and the table round it, a broken ring and half of one too; and the node's gates: a radius
    that is not the brim's, something else in its mask, no brim (a lid only), no depth on it, no table round it
  - the shipped ONNX file: loads in OpenCV's DNN module, its outputs' shapes, its SHA-256 the README's, and a blank
    frame has no brim
  - wired into refine: off by default (the engine's fit, the model never run); on, the bowl's centre and table from
    the fake robot's rendered rim with SAM3 not called; refused (no brim, the profile's rim radius unset), the
    engine's fit and the log says why; any other value refused
(python3 tests/unit_brim.py)"""

from __future__ import annotations

import hashlib
import json
import re
import unittest
from pathlib import Path
from unittest import mock

import fixture  # noqa: F401  (the test site: before rammp_feeding is imported)
import numpy as np

from fake_robot import FakeRobot, Scene
from rammp_feeding import brim, scene, scene_camera
from rammp_feeding.arm import Arm
from rammp_feeding.camera import CameraModel, Intrinsics
from rammp_feeding.config import cfg
from unit_motion import setting
from unit_test import site

HW = (416, 640)


def fake_output(anchors, protos):
    """out0 (1, 4 + 2 + 32, N) from rows (cx, cy, w, h, grabber, lid, coefs...), out1 (1, 32, mh, mw)."""
    a = np.zeros((len(anchors), 4 + 2 + 32), np.float32)
    for i, row in enumerate(anchors):
        a[i, :len(row)] = row
    return a.T[None], protos[None].astype(np.float32)


class PostProcess(unittest.TestCase):
    def test_letterbox(self):
        im, r, pad = brim.letterbox(np.full((400, 640, 3), 7, np.uint8), HW)
        self.assertEqual((im.shape, r, pad), ((416, 640, 3), 1.0, (0, 8)))
        self.assertTrue((im[:8] == 114).all() and (im[-8:] == 114).all() and (im[8:-8] == 7).all())
        im, r, pad = brim.letterbox(np.zeros((480, 848, 3), np.uint8), HW)
        self.assertEqual(im.shape, (416, 640, 3))
        self.assertAlmostEqual(r, 640 / 848)
        self.assertEqual(pad, (0, (416 - round(480 * 640 / 848)) // 2))

    def test_boxes_confidence_nms_and_masks(self):
        """A 640 x 400 frame (8 px pads top and bottom): a grabber at 0.9 whose prototype is a rectangle, a copy of it
        5 px off at 0.8 (NMS), a far grabber at 0.7, a lid at 0.6 overlapping the first (another class: kept), a
        grabber at 0.3 (under conf)."""
        protos = -np.ones((32, 104, 160))
        protos[0, 27:52, 50:100] = 1.0                 # input rows 108-208, cols 200-400: frame rows 100-200
        c1 = [1.0] + [0.0] * 31
        anchors = [(300, 158, 240, 140, 0.9, 0.0, *c1), (305, 158, 240, 140, 0.8, 0.0, *c1),
                   (560, 350, 40, 40, 0.7, 0.0), (300, 158, 200, 120, 0.1, 0.6), (100, 100, 20, 20, 0.3, 0.0)]
        dets = brim.postprocess(*fake_output(anchors, protos), (400, 640), 1.0, (0, 8), 0.5, 0.7, HW)
        self.assertEqual([(d["name"], round(d["conf"], 2)) for d in dets],
                         [("grabber", 0.9), ("grabber", 0.7), ("lid", 0.6)])
        self.assertTrue(np.allclose(dets[0]["box"], [180, 80, 420, 220]))
        self.assertTrue(np.allclose(dets[2]["box"], [200, 90, 400, 210]))
        want = np.zeros((400, 640), bool)
        want[100:200, 200:400] = True
        got = dets[0]["mask"]
        self.assertEqual(got.shape, (400, 640))
        self.assertGreater((got & want).sum() / (got | want).sum(), 0.97)
        self.assertFalse(dets[1]["mask"].any())        # the far one: its box holds none of the rectangle
        self.assertFalse(dets[2]["mask"].any())        # zero coefficients: no pixel over 0

    def test_mask_cropped_to_its_box_and_boxes_scaled_back(self):
        """An 848 x 480 frame (scaled by 640/848): the box back in the frame's pixels, the mask cut at the box."""
        r = 640 / 848
        top = (416 - round(480 * r)) // 2
        protos = np.ones((32, 104, 160))               # every prototype pixel on: the mask is the box
        box = np.array([100.0, 50.0, 300.0, 250.0])    # the frame's pixels
        cx, cy = (box[0] + box[2]) / 2 * r, (box[1] + box[3]) / 2 * r + top
        w, h = (box[2] - box[0]) * r, (box[3] - box[1]) * r
        dets = brim.postprocess(*fake_output([(cx, cy, w, h, 0.95, 0.0, 1.0)], protos), (480, 848), r, (0, top),
                                0.5, 0.7, HW)
        self.assertEqual(len(dets), 1)
        self.assertTrue(np.allclose(dets[0]["box"], box, atol=1e-3))
        v, u = np.nonzero(dets[0]["mask"])
        self.assertTrue(np.allclose((u.min(), u.max(), v.min(), v.max()), (100, 299, 50, 249), atol=1), (u, v))

    def test_nothing_over_conf(self):
        out = fake_output([(300, 158, 240, 140, 0.49, 0.2)], np.ones((32, 104, 160)))
        self.assertEqual(brim.postprocess(*out, (400, 640), 1.0, (0, 8), 0.5, 0.7, HW), [])


# ------------------------------------------------------------------ the ring on a rendered brim
K = Intrinsics(400.0, 400.0, 320.0, 200.0, 640, 400)
CAM = CameraModel(K, K, np.eye(4))
TABLE, BRIM_Z, CENTRE, R_OUT = 0.10, 0.16, (0.52, 0.03), 0.0843


def looking_down(tilt_deg=0.0):
    """The colour camera 0.45 m over the table, straight down (optical x along base -y, y along base -x), tilted about
    base x by tilt_deg, its axis through the brim's centre."""
    Rc = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    a = np.radians(tilt_deg)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(a), -np.sin(a)], [0.0, np.sin(a), np.cos(a)]])
    Rc = Rx @ Rc
    h = TABLE + 0.45 - BRIM_Z
    o = np.array([*CENTRE, BRIM_Z]) - Rc[:, 2] * h / -Rc[2, 2]
    return o, Rc


def render(o, Rc, inner=R_OUT - 0.013, noise_mm=1.0, seed=0):
    """The brim's mask (a ring at BRIM_Z, R_OUT out, `inner` in) and depth (mm): the brim where it is, the table
    elsewhere (the container's inside reads as the table: its floor's height does not matter here)."""
    v, u = np.mgrid[0:K.height, 0:K.width]
    d = np.stack([(u - K.cx) / K.fx, (v - K.cy) / K.fy, np.ones_like(u, float)], -1) @ Rc.T
    t_brim, t_tab = (BRIM_Z - o[2]) / d[..., 2], (TABLE - o[2]) / d[..., 2]
    p = o[:2] + t_brim[..., None] * d[..., :2]
    dist = np.hypot(p[..., 0] - CENTRE[0], p[..., 1] - CENTRE[1])
    mask = (dist < R_OUT) & (dist > inner)
    z = np.where(mask, t_brim, t_tab) + np.random.default_rng(seed).normal(0, noise_mm / 1000, t_tab.shape)
    return mask, np.round(1000 * z).astype(np.uint16)


def read(mask, D, o, Rc, **kw):
    s = dict(brim.DEFAULTS, **kw)
    return brim.read(np.zeros((K.height, K.width, 3), np.uint8), D, CAM, o, Rc, s=s,
                     detections=[dict(name="grabber", conf=0.9, mask=mask, box=[0, 0, 1, 1])])


class Ring(unittest.TestCase):
    def test_centre_radius_height_and_table(self):
        for tilt in (0.0, 15.0, 30.0):
            o, Rc = looking_down(tilt)
            mask, D = render(o, Rc)
            r = read(mask, D, o, Rc)
            self.assertTrue(r["ok"], (tilt, r))
            self.assertLess(np.hypot(*np.subtract(r["centre_xy"], CENTRE)), 0.0015, (tilt, r))
            self.assertLess(abs(r["radius_m"] - R_OUT), 0.0015, (tilt, r))
            self.assertLess(abs(r["brim_z"] - BRIM_Z), 0.001, (tilt, r))
            self.assertLess(abs(r["table_z"] - TABLE), 0.002, (tilt, r))
            self.assertLess(r["rms_m"], 0.001, (tilt, r))

    def test_a_broken_ring_is_its_hull(self):
        """The mask's ring broken (a third of its inner part missing): the convex hull still gives the outer edge."""
        o, Rc = looking_down()
        mask, D = render(o, Rc)
        cut = mask.copy()
        cut[:, 300:360] = False                         # a gap across the ring's near and far sides
        r = read(cut, D, o, Rc)
        self.assertTrue(r["ok"], r)
        self.assertLess(np.hypot(*np.subtract(r["centre_xy"], CENTRE)), 0.002, r)

    def test_gates(self):
        o, Rc = looking_down()
        mask, D = render(o, Rc)
        r = read(mask, D, o, Rc, radius_m=0.060)
        self.assertFalse(r["ok"])
        self.assertRegex(r["why"], r"its radius 8\d\.\d mm is not the brim's 60\.0")
        half = mask.copy()
        half[:200] = False                              # half the ring: the hull's straight side ends on the circle
        r = read(half, D, o, Rc)
        self.assertTrue(r["ok"], r)
        self.assertLess(np.hypot(*np.subtract(r["centre_xy"], CENTRE)), 0.002, r)
        merged = mask.copy()
        merged[180:220, 400:560] = True                 # something beside it in the same mask: its hull no circle
        r = read(merged, D, o, Rc)
        self.assertFalse(r["ok"])
        self.assertRegex(r["why"], r"its outline is \d+\.\d mm off a circle")
        r = brim.read(None, D, CAM, o, Rc, s=dict(brim.DEFAULTS),
                      detections=[dict(name="lid", conf=0.8, mask=mask, box=[0, 0, 1, 1])])
        self.assertEqual((r["ok"], r["why"]), (False, "no brim over conf 0.50 (a lid at 0.80)"))
        r = read(mask, np.where(mask, 0, D).astype(np.uint16), o, Rc)
        self.assertFalse(r["ok"])
        self.assertRegex(r["why"], r"^0 brim pixels with depth")
        r = read(mask, np.where(mask, D, 0).astype(np.uint16), o, Rc)
        self.assertEqual((r["ok"], r["why"]), (False, "too little table in depth round the brim"))

    def test_the_utensils_pixels_are_neither_brim_nor_table(self):
        """The fork's region over part of the ring and the table, its depth a fork's (25 cm from the camera): left out,
        the reading is unchanged; not left out, the brim's height is not the fork's either (the median)."""
        o, Rc = looking_down()
        mask, D = render(o, Rc)
        ute = np.zeros(mask.shape, bool)
        ute[300:, 250:400] = True
        D2 = np.where(ute, 250, D).astype(np.uint16)
        r = brim.read(None, D2, CAM, o, Rc, leave_out_px=ute, s=dict(brim.DEFAULTS),
                      detections=[dict(name="grabber", conf=0.9, mask=mask, box=[0, 0, 1, 1])])
        self.assertTrue(r["ok"], r)
        self.assertLess(abs(r["table_z"] - TABLE), 0.002, r)
        self.assertLess(abs(r["brim_z"] - BRIM_Z), 0.001, r)

    def test_a_model_that_does_not_run_is_a_refusal(self):
        o, Rc = looking_down()
        _, D = render(o, Rc)
        r = brim.read(np.zeros((400, 640, 3), np.uint8), D, CAM, o, Rc,
                      s=dict(brim.DEFAULTS, model="/nonexistent.onnx"))
        self.assertFalse(r["ok"])
        self.assertIn("the brim model did not run", r["why"])


class ShippedModel(unittest.TestCase):
    def test_loads_in_opencv_its_outputs_and_its_hash(self):
        p = brim.model_path(brim.DEFAULTS["model"])
        readme = (p.parent / "README.md").read_text()
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        self.assertIn(sha, re.findall(r"[0-9a-f]{64}", readme))
        import cv2
        n = brim.net(p)
        im, _, _ = brim.letterbox(np.full((400, 640, 3), 128, np.uint8), HW)
        n.setInput(cv2.dnn.blobFromImage(im, 1 / 255.0, swapRB=False))
        out0, out1 = n.forward(n.getUnconnectedOutLayersNames())
        self.assertEqual((out0.shape, out1.shape), ((1, 38, 5460), (1, 32, 104, 160)))
        blank = brim.detect(np.full((400, 640, 3), 128, np.uint8), p)
        self.assertEqual([d for d in blank if d["name"] == "grabber"], [])


# ------------------------------------------------------------------ refine
class Refine(unittest.TestCase):
    def setUp(self):
        self.sc = sc = Scene()
        site(sc)
        self.robot = FakeRobot(sc, scene.captured("home"))
        self.arm = Arm(self.robot)
        self.robot.raw = np.radians(scene.overlook_joints(self.arm))
        r, z = self.robot, sc.table_z + sc.rim_height
        self.ring = r._disc(sc.bowl_xy, sc.bowl_radius, z) & ~r._disc(sc.bowl_xy, sc.bowl_radius - 0.006, z)
        self.assertGreater(self.ring.sum(), 500)

    def state(self):
        return json.loads((Path(cfg.deployment.state_dir) / "scene_state.json").read_text())

    def test_off_by_default(self):
        self.assertEqual(cfg.get("bowl.rim_finder"), "engine")
        self.assertEqual(scene_camera.rim_finder(), "engine")
        self.assertEqual(dict(cfg.get("bowl.brim_model")), brim.DEFAULTS)          # the profile's and the code's agree
        with mock.patch.object(brim, "read", side_effect=AssertionError("the brim model ran")):
            st = scene_camera.refine(self.robot, self.arm)
        self.assertEqual(st["rim_finder"], "engine")
        self.assertLess(np.hypot(*np.subtract(st["bowl_xy"], self.sc.bowl_xy)), 0.005)

    def on(self, **more):
        return setting({"bowl.rim_finder": "brim_model", "bowl.brim_model.radius_m": self.sc.bowl_radius,
                        "bowl.rim_radius_m": 0.05, **more})

    def test_the_brim_model_reads_the_bowl_and_sam3_is_not_asked(self):
        found = [dict(name="grabber", conf=0.93, mask=self.ring, box=[0, 0, 1, 1])]
        with self.on(), mock.patch.object(brim, "detect", return_value=found), \
                mock.patch.object(self.robot, "detect", side_effect=AssertionError("SAM3 asked")), \
                self.assertLogs("rammp", "INFO") as logs:
            st = scene_camera.refine(self.robot, self.arm)
        self.assertEqual(st["rim_finder"], "brim_model")
        self.assertLess(np.hypot(*np.subtract(st["bowl_xy"], self.sc.bowl_xy)), 0.002, st)
        self.assertLess(abs(st["table_z"] - self.sc.table_z), 0.003, st)
        self.assertEqual(st["rim_radius_m"], 0.05)                                  # the profile's, not the flange's
        self.assertEqual(self.state()["rim_finder"], "brim_model")
        text = "\n".join(logs.output)
        self.assertRegex(text, r"the brim model: the brim at .*radius (69|70)\.\d mm")
        self.assertIn("found by brim_model", text)

    def test_refused_the_engines_fit_and_why(self):
        with self.on(), mock.patch.object(brim, "detect", return_value=[]), self.assertLogs("rammp", "INFO") as logs:
            st = scene_camera.refine(self.robot, self.arm)
        self.assertEqual(st["rim_finder"], "engine (the brim model refused: no brim over conf 0.50)")
        self.assertLess(np.hypot(*np.subtract(st["bowl_xy"], self.sc.bowl_xy)), 0.005)
        text = "\n".join(logs.output)
        self.assertIn("the brim model refused (no brim over conf 0.50): the engine's rim fit instead", text)
        self.assertIn("found by engine (the brim model refused", text)
        found = [dict(name="grabber", conf=0.93, mask=self.ring, box=[0, 0, 1, 1])]
        with self.on(**{"bowl.rim_radius_m": None}), mock.patch.object(brim, "detect", return_value=found):
            st = scene_camera.refine(self.robot, self.arm)
        self.assertEqual(st["rim_finder"], "engine (the brim model refused: bowl.rim_radius_m unset (the brim model "
                                           "reads the flange))")

    def test_any_other_value_is_refused(self):
        with setting({"bowl.rim_finder": "yolo"}), self.assertRaisesRegex(ValueError, "engine or brim_model"):
            scene_camera.refine(self.robot, self.arm)


if __name__ == "__main__":
    unittest.main(verbosity=1)
