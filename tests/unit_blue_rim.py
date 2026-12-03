"""The blue finder (rammp_feeding/blue_rim.py) on synthetic renders of the fjork CAD's blue parts and on three committed
frames (python3 tests/unit_blue_rim.py):

  synthetic  a pinhole camera over a grey table, the block's blue top round its dark opening with the holder's lip 1.5 mm
             under it (the fork in its holder), or the empty holder's lip ring with its notch round a dark pocket; depth
             along the optical axis; 3 x 3 rays a pixel. Heights 254 and 339 mm, tilts up to 25 deg, off the image's
             middle; the OAK's colour shift (hue, saturation, value) on the whole frame; a blue plate and blue tape
             beside it or alone; the part cut by the image's edge, or under the rows the held block hides.
  frames     tests/data/blue_rim (meta.json): c000 the wrist OAK-D Pro at fork_look on the robot (the blue plate in view;
             no independent truth: the finder's own result on the lossless frame, the JPEG within 1 mm of it); seated_b
             and empty_b2, renders of the fork-holder splat (B b000, B2 b000) with their splat depth and CAD truth.

What it cannot show: the real OAK's depth at 339 mm, the lab's light, the held block in the image at the put-back's look.
"""

from __future__ import annotations

import json
import math
import unittest

from fixture import ROOT  # noqa: E402  (the test site: before rammp_feeding is imported)
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from rammp_feeding import blue_rim as B  # noqa: E402

DATA = ROOT / "tests" / "data" / "blue_rim"
K = np.array([[398.443, 0.0, 337.992], [0.0, 398.35, 203.154], [0.0, 0.0, 1.0]])     # the OAK-D Pro's 640 x 400 colour
W, H = 640, 400
BLUE, LIP, DARK, GREY = (30, 80, 190), (35, 90, 200), (15, 15, 20), (120, 118, 112)


def look(height, tilt_deg=0.0, az_deg=0.0, at=(0.0, 0.0), yaw_deg=0.0):
    """A camera height over the part's top looking at the point `at` (m, from the opening's centre) on it, its axis
    tilt_deg from straight down toward azimuth az_deg, turned yaw_deg about its axis: (o, Rc) world <- camera."""
    t, a, y = (math.radians(v) for v in (tilt_deg, az_deg, yaw_deg))
    z = np.array([math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), -math.cos(t)])   # the optical axis
    x0 = np.cross(z, [0.0, 0.0, 1.0]) if abs(z[2]) < 0.999 else np.array([1.0, 0.0, 0.0])
    x0 = x0 / np.linalg.norm(x0)
    x = math.cos(y) * x0 + math.sin(y) * np.cross(z, x0)
    Rc = np.stack([x, np.cross(z, x), z], 1)
    o = np.array([at[0], at[1], 0.0]) - z * height / math.cos(t)
    return o, Rc


def render(o, Rc, empty=False, part_at=(0.0, 0.0), part_yaw=0.0, plate=None, tape=None, ss=3):
    """(rgb uint8, depth m, up in the camera's frame): the block's top at z 0 (its opening's centre at part_at, its long
    side part_yaw deg from x), the lip RIM_Z under it; plate: (x, y, r) a blue disc on the table 0.11 m down; tape: (x,
    y, length, width) a blue strip on it."""
    c, s_ = math.cos(math.radians(part_yaw)), math.sin(math.radians(part_yaw))
    ex, ey = np.array([c, s_]), np.array([-s_, c])
    vv, uu = np.mgrid[0:H, 0:W].astype(float)
    acc = np.zeros((H, W, 3))
    offs = [(i + 0.5) / ss - 0.5 for i in range(ss)]
    depth = None
    for du in offs:
        for dv in offs:
            d = np.stack([(uu + du - K[0, 2]) / K[0, 0], (vv + dv - K[1, 2]) / K[1, 1], np.ones_like(uu)], -1) @ Rc.T

            def at(z):
                t = (z - o[2]) / d[..., 2]
                p = (o + t[..., None] * d)[..., :2]
                return t, p

            def local(p):
                q = p - np.asarray(part_at)
                return q @ ex, q @ ey - B.RIM_Y

            def box(x, y, L, Wd):
                return (np.abs(x) <= L / 2) & (np.abs(y) <= Wd / 2)

            col = np.empty((H, W, 3))
            col[:] = GREY
            t_tab, p_tab = at(-0.11)
            t = t_tab.copy()
            if plate is not None:
                on = np.hypot(p_tab[..., 0] - plate[0], p_tab[..., 1] - plate[1]) < plate[2]
                col[on] = BLUE
            if tape is not None:
                q = p_tab - np.array(tape[:2])
                on = (np.abs(q[..., 0]) < tape[2] / 2) & (np.abs(q[..., 1]) < tape[3] / 2)
                col[on] = LIP
            t_l, p_l = at(B.RIM_Z)
            xl, yl = local(p_l)
            if empty:
                ring = box(xl, yl, *B.LIP_OUT) & ~box(xl, yl, *B.LIP_IN) & ~((yl > 0) & (np.abs(xl) < B.NOTCH_HALF))
                pocket = box(xl, yl, *B.LIP_OUT) & ~ring
                col[pocket], col[ring] = DARK, LIP
                t = np.where(ring, t_l, np.where(pocket, t_l * (o[2] - B.RIM_Z + B.SOCKET_DEPTH) / (o[2] - B.RIM_Z), t))
            else:
                t_t, p_t = at(0.0)
                xt, yt = local(p_t)
                lip, top, mouth = box(xl, yl, *B.LIP_OUT_SEATED), box(xt, yt, 0.0841, 0.0606), box(xt, yt + B.RIM_Y, *B.MOUTH)
                col[lip], col[top], col[mouth] = LIP, BLUE, DARK
                t = np.where(mouth, t_t * (o[2] + B.SOCKET_DEPTH) / o[2], np.where(top, t_t, np.where(lip, t_l, t)))
            acc += col
            if depth is None and du == offs[len(offs) // 2] and dv == offs[len(offs) // 2]:
                depth = t
    rng = np.random.default_rng(0)
    rgb = np.clip(acc / len(offs) ** 2 + rng.normal(0, 2.0, (H, W, 3)), 0, 255).astype(np.uint8)
    return rgb, depth, Rc.T @ np.array([0.0, 0.0, 1.0])


def truth(o, Rc, empty=False, part_at=(0.0, 0.0), part_yaw=0.0):
    """The part's centre (the opening's at the block's top; the lip's at its top), long side and +y (toward the notch),
    camera frame."""
    c, s_ = math.cos(math.radians(part_yaw)), math.sin(math.radians(part_yaw))
    ex, ey = np.array([c, s_, 0.0]), np.array([-s_, c, 0.0])
    p = np.array([part_at[0], part_at[1], 0.0]) + ((B.RIM_Y * ey + [0.0, 0.0, B.RIM_Z]) if empty else 0.0)
    return Rc.T @ (p - o), Rc.T @ ex, Rc.T @ ey


def shift(rgb, hue=-7, sat=1.3, val=0.5):
    """The OAK's colour shift (fork-holder-splat README: hue -5 OpenCV units = -7 of PIL's 256, saturation x1.3, value
    x0.5) on the whole frame."""
    hsv = np.array(Image.fromarray(rgb).convert("HSV")).astype(float)
    hsv[..., 0] = (hsv[..., 0] + hue) % 256
    hsv[..., 1] = np.clip(hsv[..., 1] * sat, 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * val, 0, 255)
    return np.array(Image.fromarray(hsv.astype(np.uint8), "HSV").convert("RGB"))


def errors(f, c, a, n):
    """(sideways mm: across the line of sight; along it, mm; yaw deg)."""
    e = f.centre - c
    los = c / np.linalg.norm(c)
    along = float(e @ los)
    yaw = math.degrees(math.acos(min(1.0, abs(float(f.long_axis @ a)))))
    return 1000 * float(np.linalg.norm(e - along * los)), 1000 * along, yaw


class Synthetic(unittest.TestCase):
    def check(self, f, o, Rc, empty=False, side_mm=1.05, along_mm=2.0, **kw):
        self.assertTrue(f.ok, f.why)
        c, a, y = truth(o, Rc, empty, **kw)
        side, along, yaw = errors(f, c, a, None)
        self.assertLess(side, side_mm, "sideways %.2f mm" % side)
        self.assertLess(abs(along), along_mm, "along the view %.2f mm" % along)
        self.assertLess(yaw, 1.0, "yaw %.2f deg" % yaw)
        return y

    def test_opening_at_both_heights(self):
        for h in (0.254, 0.339):
            for tilt, az, at in ((0, 0, (0, 0)), (15, 40, (0.01, -0.02)), (25, 200, (-0.03, 0.01))):
                o, Rc = look(h, tilt, az, at, yaw_deg=30)
                rgb, D, up = render(o, Rc, part_yaw=64)
                f = B.find_opening(rgb, D, K, up)
                with self.subTest(h=h, tilt=tilt):
                    y = self.check(f, o, Rc, part_yaw=64)
                    self.assertEqual(f.height_from, "depth")
                    self.assertTrue(f.direction_known and float(f.y_axis @ y) > 0, "the notch's side")

    def test_rim_and_notch(self):
        for h in (0.254, 0.339):
            for tilt, az, yaw in ((0, 0, 10), (20, 120, -50), (12, 300, 170)):
                o, Rc = look(h, tilt, az, (0.0, 0.012), yaw_deg=yaw)
                rgb, D, up = render(o, Rc, empty=True, part_yaw=20)
                f = B.find_rim(rgb, D, K, up)
                with self.subTest(h=h, tilt=tilt):
                    y = self.check(f, o, Rc, empty=True, part_yaw=20)
                    self.assertTrue(f.direction_known, "the notch not seen")
                    self.assertGreater(float(f.y_axis @ y), 0, "the notch's side the wrong way round")

    def test_opening_by_size_without_depth(self):
        o, Rc = look(0.254, 10, 30, (0.0, 0.0))
        rgb, _, up = render(o, Rc, part_yaw=-30)
        f = B.find_opening(rgb, None, K, up)
        self.assertEqual(f.height_from, "size")
        self.check(f, o, Rc, along_mm=5.0, part_yaw=-30)

    def test_rim_needs_depth(self):
        o, Rc = look(0.254, 10, 30, (0.0, 0.012))
        rgb, _, up = render(o, Rc, empty=True)
        f = B.find_rim(rgb, None, K, up)
        self.assertFalse(f.ok)
        self.assertIn("depth", f.why)

    def test_colour_shift(self):
        for hue, sat, val in ((-7, 1.3, 0.5), (-14, 1.3, 0.4), (7, 0.8, 0.6), (-11, 1.5, 0.35)):
            with self.subTest(hue=hue, sat=sat, val=val):
                o, Rc = look(0.30, 12, 75, (0.0, 0.0))
                rgb, D, up = render(o, Rc, part_yaw=64)
                self.check(B.find_opening(shift(rgb, hue, sat, val), D, K, up), o, Rc, part_yaw=64)
                rgb, D, up = render(o, Rc, empty=True, part_yaw=64)
                self.check(B.find_rim(shift(rgb, hue, sat, val), D, K, up), o, Rc, empty=True, part_yaw=64)

    def test_blue_plate_and_tape_beside_it(self):
        o, Rc = look(0.30, 10, 0, (0.0, 0.0))
        things = dict(plate=(0.0, -0.16, 0.10), tape=(0.15, 0.02, 0.12, 0.02))
        rgb, D, up = render(o, Rc, part_yaw=10, **things)
        self.check(B.find_opening(rgb, D, K, up), o, Rc, part_yaw=10)
        rgb, D, up = render(o, Rc, empty=True, part_yaw=10, **things)
        self.check(B.find_rim(rgb, D, K, up), o, Rc, empty=True, part_yaw=10)

    def test_blue_tape_touching_the_lip_never_misplaced(self):
        o, Rc = look(0.30, 10, 0, (0.0, 0.0))           # (in the image the tape runs into the lip: one blue region --
        rgb, D, up = render(o, Rc, empty=True, part_yaw=10, tape=(0.11, 0.05, 0.12, 0.02))    # refused, or right)
        f = B.find_rim(rgb, D, K, up)
        if f.ok:
            self.check(f, o, Rc, empty=True, part_yaw=10)

    def test_blue_plate_and_tape_alone_refused(self):
        o, Rc = look(0.30, 10, 0, (0.0, 0.0))             # (the part far out of view: the table, a plate, tape)
        for plate in ((0.02, 0.0, 0.07), (0.02, 0.0, 0.045)):     # (the second about the lip's size in the image)
            rgb, D, up = render(o, Rc, part_at=(5.0, 5.0), plate=plate, tape=(-0.06, 0.07, 0.10, 0.03))
            for fn in (B.find_opening, B.find_rim):
                with self.subTest(fn=fn.__name__, plate=plate):
                    f = fn(rgb, D, K, up)
                    self.assertFalse(f.ok, "a blue plate or tape taken for the part")

    def test_cut_by_the_image_edge_refused(self):
        for empty in (False, True):
            o, Rc = look(0.254, 0, 0, (0.0, 0.0))
            o = o + Rc @ np.array([0.205 if empty else 0.215, 0.0, 0.0])    # (the part at the image's left edge)
            rgb, D, up = render(o, Rc, empty=empty)
            f = (B.find_rim if empty else B.find_opening)(rgb, D, K, up)
            with self.subTest(empty=empty):
                self.assertFalse(f.ok, "a part cut by the image's edge accepted")

    def test_rows_the_held_block_hides(self):
        o, Rc = look(0.30, 8, 90, (0.0, 0.012))
        rgb, D, up = render(o, Rc, empty=True)
        v = B.find_rim(rgb, D, K, up)
        self.assertTrue(v.ok, v.why)
        low = int(max(p[1] for p in v.corners_px))                 # (the lip's lowest corner's row)
        f = B.find_rim(rgb, D, K, up, occluded_rows=H - low + 10)   # the hidden rows over the lip's lower part
        self.assertFalse(f.ok)
        hidden = rgb.copy()
        hidden[low - 10:] = 0                                      # (as the B2 set's masked frames: black)
        self.assertFalse(B.find_rim(hidden, D, K, up).ok)
        self.assertTrue(B.find_rim(rgb, D, K, up, occluded_rows=H - low - 20).ok)   # (rows clear of the lip)


class Frames(unittest.TestCase):
    def frame(self, name):
        m = json.loads((DATA / "meta.json").read_text())[name]
        rgb = np.array(Image.open(DATA / (name + ".jpg")).convert("RGB"))
        D = np.array(Image.open(DATA / (name + "_depth.png"))).astype(float) / 1000.0
        D[D <= 0] = np.nan
        return rgb, D, np.array(m["K"], float), np.array(m["up"], float), m

    def test_robot_oak_frame_with_the_blue_plate(self):
        rgb, D, K_, up, m = self.frame("c000")
        f = B.find_opening(rgb, D, K_, up)
        self.assertTrue(f.ok, f.why)
        self.assertLess(1000 * np.linalg.norm(f.centre - m["centre"]), 1.0)
        self.assertLess(abs(1000 * f.height_depth_m - 253.6), 1.5)
        self.assertLess(abs(f.scale - 1.0), 0.03)
        self.assertLess(f.rms_mm, 0.8)

    def test_renders(self):
        for name, fn in (("seated_b", B.find_opening), ("empty_b2", B.find_rim)):
            rgb, D, K_, up, m = self.frame(name)
            f = fn(rgb, D, K_, up)
            with self.subTest(name=name):
                self.assertTrue(f.ok, f.why)
                side, along, yaw = errors(f, np.array(m["centre"]), np.array(m["long_axis"]), None)
                self.assertLess(side, 1.05)
                self.assertLess(abs(along), 2.0)
                self.assertLess(yaw, 1.0)
                if f.direction_known:
                    self.assertGreater(float(f.y_axis @ m["y_axis"]), 0)


if __name__ == "__main__":
    unittest.main()
