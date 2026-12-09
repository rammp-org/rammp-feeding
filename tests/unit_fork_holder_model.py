"""The learned fork-holder detector (rammp_feeding/fork_holder_model.py): the weights are the ones models/README.md
describes; an engine's file name changes with the weights and the TensorRT and Ultralytics versions; the best mask per
class is kept; and, where Ultralytics is installed (the image), the weights on two held-out wrist frames from Snorlax,
2026-12-09: a fork look (the opening, the Fjork's top and the holder found, the opening within the top's ring and the top
inside the holder) and a delivery view with no holder (nothing found).
(python3 tests/unit_fork_holder_model.py)"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rammp_feeding import fork_holder_model as fh  # noqa: E402

DATA = Path(__file__).resolve().parent / "data" / "fork_holder"
SHA256 = "b937689402954962f1b4f298a120986441ccd7abc9ab72fdb1f7c9ec322a9a30"


def versions(trt, ul):
    return mock.patch.dict(sys.modules, {"tensorrt": types.SimpleNamespace(__version__=trt),
                                         "ultralytics": types.SimpleNamespace(__version__=ul)})


class Offline(unittest.TestCase):
    def test_weights(self):
        self.assertEqual(hashlib.sha256(fh.WEIGHTS.read_bytes()).hexdigest(), SHA256)

    def test_engine_name(self):
        with tempfile.TemporaryDirectory() as d:
            other = Path(d) / "fork_holder_seg.pt"
            other.write_bytes(b"other weights")
            with versions("10.3.0", "8.4.174"):
                a = fh.engine_path("/e", fh.WEIGHTS)
                b = fh.engine_path("/e", other)
            with versions("10.4.0", "8.4.174"):
                c = fh.engine_path("/e", fh.WEIGHTS)
            with versions("10.3.0", "8.4.175"):
                d_ = fh.engine_path("/e", fh.WEIGHTS)
        self.assertEqual(a.parent, Path("/e"))
        self.assertTrue(a.name.startswith("fork_holder_seg-gpu-416x640-fp16-") and a.suffix == ".engine")
        self.assertEqual(len({a, b, c, d_}), 4)

    def test_no_tensorrt(self):
        with mock.patch.dict(sys.modules, {"tensorrt": None}), self.assertRaises(ImportError):
            fh.engine_path("/e", fh.WEIGHTS)

    def test_best_per_class(self):
        def m(n):
            a = np.zeros((10, 10), bool)
            a.flat[:n] = True
            return a

        found = fh.best([(0, 0.5, m(60)), (0, 0.9, m(70)), (0, 0.95, m(10)), (2, 0.4, m(80))])
        self.assertEqual(sorted(found), ["holder", "opening"])
        self.assertEqual(found["opening"][0], 0.9)  # the 0.95 one is below MIN_PIXELS
        self.assertEqual(int(found["opening"][1].sum()), 70)


@unittest.skipUnless(importlib.util.find_spec("ultralytics"), "no Ultralytics (outside the image)")
class OnFrames(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cv2

        cls.model = fh.load(engine_dir="")  # the weights on torch: no GPU needed
        cls.frames = {f.stem.split("_")[0]: cv2.imread(str(f))[..., ::-1] for f in sorted(DATA.glob("*.jpg"))}

    def test_look(self):
        found, said = fh.masks(self.frames["look"], self.model)
        print("look:", said)
        self.assertEqual(sorted(found), sorted(fh.NAMES))
        opening, top, holder = (found[n][1] for n in fh.NAMES)
        self.assertGreater(found["opening"][0], 0.8)
        # the top's mask is the blue ring round the mouth: the opening lies in the ring's box, not on the ring
        ys, xs = np.nonzero(top)
        inside = opening[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        self.assertGreater(np.count_nonzero(inside) / np.count_nonzero(opening), 0.95)
        self.assertGreater(np.count_nonzero(top & holder) / np.count_nonzero(top), 0.9)
        self.assertLess(np.count_nonzero(opening), np.count_nonzero(top))
        self.assertLess(np.count_nonzero(top), np.count_nonzero(holder))

    def test_no_holder(self):
        found, said = fh.masks(self.frames["no"], self.model)
        print("no holder:", said)
        self.assertEqual(found, {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
